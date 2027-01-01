// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Declarative LoopGraph IR & Looped/Hybrid Execution Primitives (Zen 5 AVX-512 / FP32).
// Compiles all 9 Flash & Looped MoE roster families (YOCO, 2-pass/3-pass looped, Mamba-2, GDN,
// RelPos SWA/Global) into validated VisitNode schedules and SlotAliasMaps, plus hot-path AVX-512
// kernels for BlockAttnRes, CrossPassMessageBus, loop damp gates, VarLoop, softcaps, L2 clip,
// and No-RoPE relative positional bias with log-length attention scaling.
#pragma once

#include "kv_arena.h"
#include "model_spec.h"
#include "roster_specs.h"

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace moduqb2 {

// =============================================================================
// 1. Declarative LoopGraph IR
// =============================================================================

struct VisitNode {
    uint32_t visit_idx = 0u;
    uint32_t physical_layer = 0u;
    uint32_t pass_idx = 0u;              // 0 .. num_passes - 1
    uint32_t kv_logical_slot = 0u;
    uint32_t kv_physical_slot = 0u;
    uint16_t kv_codebook_slice = 0u;
    uint32_t index_owner_visit = 0u;
    uint32_t attn_res_block_id = 0u;
    bool     is_swa = false;
    bool     is_global = false;
    bool     is_recurrent = false;
    bool     is_dense_ffn = false;
    bool     has_shortconv = false;
    bool     has_engram = false;
    bool     has_index_share = false;
    bool     has_loop_damp_gate = false;
    bool     has_cross_pass_message = false;
};

class LoopGraph {
public:
    LoopGraph() = default;

    static LoopGraph compile(const ModelSpec &spec) {
        return compile(spec, get_model_extra_spec(spec.family));
    }

    static LoopGraph compile(const ModelSpec &spec, const ModelExtraSpec &extra) {
        LoopGraph g;
        g.spec_ = spec;
        g.extra_ = extra;

        const bool looped = spec.loop.is_looped();
        const uint32_t total_visits = spec.loop.logical_layers(spec.n_layers);
        g.visits_.reserve(total_visits);

        // 1. Build logical-to-physical KV SlotAliasMap matching the family topology.
        if (looped) {
            const uint32_t epilogue =
                (spec.n_layers > spec.loop.core_end) ? (spec.n_layers - spec.loop.core_end) : 0u;
            g.kv_alias_map_ = SlotAliasMap::make_looped(
                spec.loop.prelude_layers,
                spec.loop.core_layers(),
                spec.loop.num_passes,
                epilogue,
                /*share_physical_across_passes=*/true,
                KvTier::HostRam,
                KvFormat::LoopVqSub1Bit);
        } else if (spec.seq_mixer == SeqMixerKind::MlaSparseYoco && spec.yoco_split_layer > 0u) {
            if (spec.family == ModelFamily::DeepSeekV41Flash &&
                spec.n_layers == 40u && spec.yoco_split_layer == 20u) {
                g.kv_alias_map_ = SlotAliasMap::make_ds41_yoco(
                    spec.n_layers, KvTier::HostRam, KvFormat::Fp4Latent);
            } else {
                std::vector<uint32_t> owners(spec.n_layers, 0u);
                std::vector<uint8_t> ratios(spec.n_layers, 1u);
                for (uint32_t l = 0u; l < spec.n_layers; ++l) {
                    owners[l] = (l < spec.yoco_split_layer) ? l : spec.yoco_split_layer;
                    ratios[l] = (l >= spec.yoco_split_layer) ? 2u : 1u;
                }
                g.kv_alias_map_ = SlotAliasMap::make_yoco(
                    owners, ratios, KvTier::HostRam, KvFormat::Fp4Latent);
            }
        } else {
            const KvFormat default_fmt =
                (spec.seq_mixer == SeqMixerKind::MlaDsaIndexShare) ? KvFormat::TaSqVq8 : KvFormat::Bf16;
            g.kv_alias_map_ = SlotAliasMap::make_identity(spec.n_layers, KvTier::HostRam, default_fmt);
        }

        // Helper to emit a single VisitNode at the next visit index.
        auto emit_visit = [&](uint32_t phys, uint32_t pass, bool in_core) {
            const uint32_t v_idx = static_cast<uint32_t>(g.visits_.size());
            VisitNode n{};
            n.visit_idx = v_idx;
            n.physical_layer = phys;
            n.pass_idx = pass;
            n.kv_logical_slot = v_idx;

            if (v_idx < g.kv_alias_map_.num_logical_slots()) {
                const PhysicalKvRef &kv_ref = g.kv_alias_map_.resolve(v_idx);
                n.kv_physical_slot = kv_ref.physical_row_slot;
                n.kv_codebook_slice = kv_ref.codebook_slice;
            } else {
                n.kv_physical_slot = phys;
                n.kv_codebook_slice = static_cast<uint16_t>(pass);
            }

            n.attn_res_block_id =
                (extra.attn_res_block_size > 0u) ? (v_idx / extra.attn_res_block_size) : 0u;
            n.is_dense_ffn = (spec.n_experts == 0u) || (phys < extra.first_k_dense);
            n.has_engram = spec.has_engram && (phys == extra.engram_layer0 || phys == extra.engram_layer1);
            n.has_loop_damp_gate = in_core && spec.loop.has_damp_gates;
            n.has_cross_pass_message = in_core && spec.loop.has_cross_pass_messages;

            // Default index ownership: self.
            n.index_owner_visit = v_idx;
            n.has_index_share = false;

            // Sequence mixer classification per family / mixer kind.
            switch (spec.seq_mixer) {
                case SeqMixerKind::MlaSparseYoco:
                    n.is_swa = (spec.window_size > 0u);
                    n.is_global = true;
                    n.is_recurrent = false;
                    n.has_shortconv = false;
                    n.index_owner_visit = n.kv_physical_slot;
                    n.has_index_share = (n.index_owner_visit != v_idx);
                    break;

                case SeqMixerKind::MlaDsaIndexShare:
                    n.is_recurrent = false;
                    n.has_shortconv = false;
                    if (in_core && pass >= 1u && extra.pass2_swa) {
                        n.is_swa = true;
                        n.is_global = false;
                    } else {
                        n.is_swa = false;
                        n.is_global = true;
                    }
                    if (in_core && spec.loop.index_share) {
                        n.has_index_share = true;
                        if (pass == 0u) {
                            n.index_owner_visit = v_idx;
                        } else {
                            // Share Pass-0 visit index for the identical physical core layer.
                            n.index_owner_visit =
                                spec.loop.prelude_layers + (phys - spec.loop.core_start);
                        }
                    }
                    break;

                case SeqMixerKind::RelPosSwaGlobalConv: {
                    const bool glob = (extra.global_layer_period > 0u) &&
                                      (((phys + 1u) % extra.global_layer_period) == 0u);
                    n.is_global = glob;
                    n.is_swa = !glob;
                    n.is_recurrent = false;
                    n.has_shortconv = (extra.shortconv_k > 0u);
                    break;
                }

                case SeqMixerKind::GqaSwaFull: {
                    bool glob = false;
                    if (spec.family == ModelFamily::Hy4Flash) {
                        // 42L -> 6 groups of 7 layers (2 Sparse + 5 SWA per group) = 12 Sparse + 30 SWA.
                        const uint32_t g7 = phys % 7u;
                        glob = (g7 == 3u || g7 == 6u || (phys + 1u == spec.n_layers));
                    } else if (extra.global_layer_period > 0u) {
                        glob = (((phys + 1u) % extra.global_layer_period) == 0u);
                    } else {
                        glob = true;
                    }
                    n.is_global = glob;
                    n.is_swa = !glob;
                    n.is_recurrent = false;
                    n.has_shortconv = false;
                    if (!looped && v_idx < g.kv_alias_map_.num_logical_slots()) {
                        PhysicalKvRef ref = g.kv_alias_map_.resolve(v_idx);
                        ref.format = glob ? KvFormat::OptRInt2 : KvFormat::Bf16;
                        g.kv_alias_map_.set(v_idx, ref);
                    }
                    break;
                }

                case SeqMixerKind::Mamba2Hybrid: {
                    const uint32_t period = (extra.global_layer_period > 0u) ? extra.global_layer_period : 5u;
                    const bool is_attn = (((phys + 1u) % period) == 0u);
                    n.is_global = is_attn;
                    n.is_recurrent = !is_attn;
                    n.is_swa = false;
                    n.has_shortconv = n.is_recurrent && (extra.shortconv_k > 0u);
                    if (!looped && is_attn && v_idx < g.kv_alias_map_.num_logical_slots()) {
                        PhysicalKvRef ref = g.kv_alias_map_.resolve(v_idx);
                        ref.format = KvFormat::OptRInt2;
                        g.kv_alias_map_.set(v_idx, ref);
                    }
                    break;
                }

                case SeqMixerKind::GdnQsaHybrid: {
                    const uint32_t period = (extra.global_layer_period > 0u) ? extra.global_layer_period : 4u;
                    const bool is_qsa = (((phys + 1u) % period) == 0u);
                    n.is_global = is_qsa;
                    n.is_recurrent = !is_qsa;
                    n.is_swa = false;
                    n.has_shortconv = n.is_recurrent && (extra.shortconv_k > 0u);
                    if (!looped && is_qsa && v_idx < g.kv_alias_map_.num_logical_slots()) {
                        PhysicalKvRef ref = g.kv_alias_map_.resolve(v_idx);
                        ref.format = KvFormat::OptRInt2;
                        g.kv_alias_map_.set(v_idx, ref);
                    }
                    break;
                }
            }

            g.visits_.push_back(n);
        };

        // 2. Materialize the ordered VisitNode schedule.
        if (!looped) {
            for (uint32_t l = 0u; l < spec.n_layers; ++l) {
                emit_visit(l, 0u, false);
            }
        } else {
            const uint32_t prelude_end = std::min(spec.loop.prelude_layers, spec.n_layers);
            const uint32_t core_begin = std::min(spec.loop.core_start, spec.n_layers);
            const uint32_t core_end = std::min(spec.loop.core_end, spec.n_layers);

            for (uint32_t l = 0u; l < prelude_end; ++l) {
                emit_visit(l, 0u, false);
            }
            for (uint32_t p = 0u; p < spec.loop.num_passes; ++p) {
                for (uint32_t l = core_begin; l < core_end; ++l) {
                    emit_visit(l, p, true);
                }
            }
            for (uint32_t l = core_end; l < spec.n_layers; ++l) {
                emit_visit(l, 0u, false);
            }
        }

        return g;
    }

    // Checks all topological, causal, loop-structure, and KV slot-aliasing invariants.
    bool validate(std::string *err_out = nullptr) const noexcept {
        auto fail = [&](const char *msg) -> bool {
            if (err_out) *err_out = msg;
            return false;
        };

        if (spec_.n_layers == 0u || spec_.n_embd == 0u || spec_.n_vocab == 0u || spec_.n_heads == 0u) {
            return fail("invalid ModelSpec geometry (zero layers/embd/vocab/heads)");
        }
        if (visits_.empty()) {
            return fail("LoopGraph has zero visits");
        }
        const uint32_t expected_visits = spec_.loop.logical_layers(spec_.n_layers);
        if (visits_.size() != expected_visits) {
            return fail("visit count disagrees with LoopSpec::logical_layers");
        }

        const bool looped = spec_.loop.is_looped();
        if (looped) {
            if (spec_.loop.prelude_layers != spec_.loop.core_start) {
                return fail("looped spec requires prelude_layers == core_start");
            }
            if (spec_.loop.core_start >= spec_.loop.core_end || spec_.loop.core_end > spec_.n_layers) {
                return fail("looped spec core_start/core_end out of physical layer range");
            }
            if (spec_.loop.num_passes < 2u) {
                return fail("looped spec requires num_passes >= 2");
            }
        }

        if (kv_alias_map_.num_logical_slots() != visits_.size()) {
            return fail("kv_alias_map logical slot count disagrees with visit count");
        }

        const uint32_t max_passes = std::max<uint32_t>(1u, spec_.loop.num_passes);
        std::vector<uint32_t> phys_counts(spec_.n_layers, 0u);

        for (uint32_t i = 0u; i < visits_.size(); ++i) {
            const VisitNode &v = visits_[i];
            if (v.visit_idx != i) return fail("non-sequential visit_idx");
            if (v.physical_layer >= spec_.n_layers) return fail("physical_layer out of bounds");
            if (v.pass_idx >= max_passes) return fail("pass_idx exceeds num_passes");
            if (v.kv_logical_slot != i) return fail("kv_logical_slot != visit_idx");

            const PhysicalKvRef &kv_ref = kv_alias_map_.resolve(v.kv_logical_slot);
            if (kv_ref.physical_row_slot != v.kv_physical_slot ||
                kv_ref.codebook_slice != v.kv_codebook_slice) {
                return fail("VisitNode KV ref disagrees with SlotAliasMap");
            }
            if (v.kv_physical_slot >= kv_alias_map_.num_physical_slots()) {
                return fail("kv_physical_slot out of range");
            }
            if (v.index_owner_visit > i) {
                return fail("non-causal index_owner_visit > visit_idx");
            }
            if (v.has_index_share && v.pass_idx > 0u) {
                const VisitNode &owner = visits_[v.index_owner_visit];
                if (owner.physical_layer != v.physical_layer || owner.pass_idx != 0u) {
                    return fail("looped IndexShare owner must be pass-0 visit of the same physical layer");
                }
            }
            if (!v.is_swa && !v.is_global && !v.is_recurrent) {
                return fail("VisitNode has no active sequence mixer mode");
            }
            if (v.is_recurrent && (v.is_swa || v.is_global)) {
                return fail("VisitNode cannot be both recurrent and attention (SWA/global)");
            }
            if (i > 0u && v.attn_res_block_id < visits_[i - 1u].attn_res_block_id) {
                return fail("attn_res_block_id must be monotonically non-decreasing");
            }
            ++phys_counts[v.physical_layer];
        }

        for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
            const bool in_core = looped && (l >= spec_.loop.core_start && l < spec_.loop.core_end);
            const uint32_t expect_cnt = in_core ? spec_.loop.num_passes : 1u;
            if (phys_counts[l] != expect_cnt) {
                return fail("physical layer visit multiplicity disagrees with LoopSpec");
            }
        }

        return true;
    }

    const ModelSpec &spec() const noexcept { return spec_; }
    const ModelExtraSpec &extra() const noexcept { return extra_; }
    const std::vector<VisitNode> &visits() const noexcept { return visits_; }
    const VisitNode &visit(uint32_t idx) const { return visits_.at(idx); }
    uint32_t num_visits() const noexcept { return static_cast<uint32_t>(visits_.size()); }
    uint32_t num_physical_layers() const noexcept { return spec_.n_layers; }
    const SlotAliasMap &kv_alias_map() const noexcept { return kv_alias_map_; }

    uint32_t num_swa_visits() const noexcept {
        uint32_t c = 0u;
        for (const auto &v : visits_) if (v.is_swa) ++c;
        return c;
    }
    uint32_t num_global_visits() const noexcept {
        uint32_t c = 0u;
        for (const auto &v : visits_) if (v.is_global) ++c;
        return c;
    }
    uint32_t num_recurrent_visits() const noexcept {
        uint32_t c = 0u;
        for (const auto &v : visits_) if (v.is_recurrent) ++c;
        return c;
    }
    uint32_t num_dense_ffn_visits() const noexcept {
        uint32_t c = 0u;
        for (const auto &v : visits_) if (v.is_dense_ffn) ++c;
        return c;
    }
    uint32_t num_moe_visits() const noexcept {
        uint32_t c = 0u;
        for (const auto &v : visits_) if (!v.is_dense_ffn) ++c;
        return c;
    }
    uint32_t visit_count_for_physical_layer(uint32_t phys_layer) const noexcept {
        uint32_t c = 0u;
        for (const auto &v : visits_) if (v.physical_layer == phys_layer) ++c;
        return c;
    }

private:
    ModelSpec spec_{};
    ModelExtraSpec extra_{};
    std::vector<VisitNode> visits_;
    SlotAliasMap kv_alias_map_{};
};

// =============================================================================
// 2. Looped & Hybrid Execution Primitives (Zen 5 AVX-512 / FP32)
// =============================================================================

namespace detail {

static inline float dot_f32_vec(const float *__restrict__ a, const float *__restrict__ b, uint32_t n) noexcept {
    uint32_t i = 0u;
    float s = 0.0f;
#if defined(__AVX512F__)
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    for (; i + 32u <= n; i += 32u) {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16u), _mm512_loadu_ps(b + i + 16u), a1);
    }
    for (; i + 16u <= n; i += 16u) {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), a0);
    }
    s = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
#endif
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

static inline float sum_sq_f32_vec(const float *__restrict__ x, uint32_t n) noexcept {
    uint32_t i = 0u;
    float s = 0.0f;
#if defined(__AVX512F__)
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    for (; i + 32u <= n; i += 32u) {
        const __m512 v0 = _mm512_loadu_ps(x + i);
        const __m512 v1 = _mm512_loadu_ps(x + i + 16u);
        a0 = _mm512_fmadd_ps(v0, v0, a0);
        a1 = _mm512_fmadd_ps(v1, v1, a1);
    }
    for (; i + 16u <= n; i += 16u) {
        const __m512 v0 = _mm512_loadu_ps(x + i);
        a0 = _mm512_fmadd_ps(v0, v0, a0);
    }
    s = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
#endif
    for (; i < n; ++i) s += x[i] * x[i];
    return s;
}

#if defined(__AVX512F__)
// Accurate 16-wide FP32 exp(z) for z in [-87.3, 0.0] using Cody-Waite range reduction
// and degree-7 Horner polynomial (< 1 ULP error across the full non-positive domain).
static inline __m512 exp_nonpos_avx512(__m512 vz) noexcept {
    const __m512 vmin = _mm512_set1_ps(-87.3f);
    const __m512 vzero = _mm512_setzero_ps();
    const __mmask16 underflow = _mm512_cmp_ps_mask(vz, vmin, _CMP_LT_OQ);
    vz = _mm512_max_ps(_mm512_min_ps(vz, vzero), vmin);

    const __m512 vlog2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 vln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 vln2_lo = _mm512_set1_ps(1.42860676533018705e-6f);

    const __m512 vf = _mm512_roundscale_ps(
        _mm512_mul_ps(vz, vlog2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 vr = _mm512_fnmadd_ps(vf, vln2_lo, _mm512_fnmadd_ps(vf, vln2_hi, vz));

    const __m512 c7 = _mm512_set1_ps(1.9841269841269841e-4f);  // 1/5040
    const __m512 c6 = _mm512_set1_ps(1.3888888888888889e-3f);  // 1/720
    const __m512 c5 = _mm512_set1_ps(8.3333333333333332e-3f);  // 1/120
    const __m512 c4 = _mm512_set1_ps(4.1666666666666664e-2f);  // 1/24
    const __m512 c3 = _mm512_set1_ps(1.6666666666666666e-1f);  // 1/6
    const __m512 c2 = _mm512_set1_ps(0.5f);                    // 1/2
    const __m512 c1 = _mm512_set1_ps(1.0f);

    __m512 vp = _mm512_fmadd_ps(c7, vr, c6);
    vp = _mm512_fmadd_ps(vp, vr, c5);
    vp = _mm512_fmadd_ps(vp, vr, c4);
    vp = _mm512_fmadd_ps(vp, vr, c3);
    vp = _mm512_fmadd_ps(vp, vr, c2);
    vp = _mm512_fmadd_ps(vp, vr, c1);
    vp = _mm512_fmadd_ps(vp, vr, c1);

    const __m512i v127 = _mm512_set1_epi32(127);
    const __m512i vi = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(vf), v127), 23);
    const __m512 ve = _mm512_mul_ps(vp, _mm512_castsi512_ps(vi));
    return _mm512_mask_mov_ps(ve, underflow, vzero);
}

// Overflow-free 16-wide FP32 sigmoid(x) = 1 / (1 + exp(-x)) across all finite & +/-inf x.
static inline __m512 sigmoid_avx512(__m512 vx) noexcept {
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vone = _mm512_set1_ps(1.0f);
    const __m512 vneg_abs = _mm512_sub_ps(vzero, _mm512_and_ps(vx, vabs_mask));
    const __m512 ve = exp_nonpos_avx512(vneg_abs);
    const __m512 vinv = _mm512_div_ps(vone, _mm512_add_ps(vone, ve));
    const __mmask16 is_neg = _mm512_cmp_ps_mask(vx, vzero, _CMP_LT_OQ);
    return _mm512_mask_mul_ps(vinv, is_neg, ve, vinv);
}
#endif

static inline float sigmoid_scalar(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

} // namespace detail

// -----------------------------------------------------------------------------
// GLM-5.4 Per-Channel Loop Damping Gate:
//   h_out[i] = h_in[i] + sigmoid(gate_logit[i]) * delta[i]
// Note: h_out may safely alias h_in.
// -----------------------------------------------------------------------------
static inline void apply_loop_damp_gate_avx512(const float *h_in,
                                               const float *__restrict__ delta,
                                               const float *__restrict__ gate_logit,
                                               float *h_out,
                                               uint32_t dim) noexcept {
    uint32_t i = 0u;
#if defined(__AVX512F__)
    for (; i + 16u <= dim; i += 16u) {
        const __m512 vh = _mm512_loadu_ps(h_in + i);
        const __m512 vd = _mm512_loadu_ps(delta + i);
        const __m512 vg = _mm512_loadu_ps(gate_logit + i);
        const __m512 vs = detail::sigmoid_avx512(vg);
        _mm512_storeu_ps(h_out + i, _mm512_fmadd_ps(vs, vd, vh));
    }
#endif
    for (; i < dim; ++i) {
        h_out[i] = h_in[i] + detail::sigmoid_scalar(gate_logit[i]) * delta[i];
    }
}

// -----------------------------------------------------------------------------
// Inkling-2-Mini Softcap:
//   x[i] = cap * tanh(x[i] / cap)
// Used for gate_softcap=4.0, up_softcap=25.0, final_logit_softcap=30.0.
// Hybrid Pade-[7/6] (|z| <= 0.75) + Cody-Waite exp(-2|z|) (|z| > 0.75) gives < 1e-6 error.
// -----------------------------------------------------------------------------
static inline void inkling_softcap_avx512(float *__restrict__ x, uint32_t n, float cap) noexcept {
    if (cap <= 0.0f || n == 0u) return;
    const float inv_cap = 1.0f / cap;
    uint32_t i = 0u;
#if defined(__AVX512F__)
    const __m512 vcap = _mm512_set1_ps(cap);
    const __m512 vinv_cap = _mm512_set1_ps(inv_cap);
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 vsign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(int32_t(0x80000000u)));
    const __m512 vsplit = _mm512_set1_ps(0.75f);
    const __m512 vclamp = _mm512_set1_ps(9.5f);
    const __m512 vneg2 = _mm512_set1_ps(-2.0f);
    const __m512 vone = _mm512_set1_ps(1.0f);
    // Pade [7/6] rational coefficients for tanh(z) on |z| <= 0.75
    const __m512 p0 = _mm512_set1_ps(135135.0f);
    const __m512 p1 = _mm512_set1_ps(17325.0f);
    const __m512 p2 = _mm512_set1_ps(378.0f);
    const __m512 q1 = _mm512_set1_ps(62370.0f);
    const __m512 q2 = _mm512_set1_ps(3150.0f);
    const __m512 q3 = _mm512_set1_ps(28.0f);

    for (; i + 16u <= n; i += 16u) {
        const __m512 vx = _mm512_loadu_ps(x + i);
        const __m512 vz = _mm512_mul_ps(vx, vinv_cap);
        const __m512 vsign = _mm512_and_ps(vz, vsign_mask);
        const __m512 va = _mm512_and_ps(vz, vabs_mask);
        const __mmask16 is_large = _mm512_cmp_ps_mask(va, vsplit, _CMP_GT_OQ);

        // Small branch: Pade [7/6] exact to < 1e-11 on |z| <= 0.75
        const __m512 va2 = _mm512_mul_ps(va, va);
        const __m512 vnum = _mm512_mul_ps(
            va, _mm512_fmadd_ps(va2, _mm512_fmadd_ps(va2, _mm512_add_ps(va2, p2), p1), p0));
        const __m512 vden = _mm512_fmadd_ps(
            va2, _mm512_fmadd_ps(va2, _mm512_fmadd_ps(va2, q3, q2), q1), p0);
        const __m512 vt_small = _mm512_div_ps(vnum, vden);

        // Large branch: tanh(|z|) = (1 - exp(-2|z|)) / (1 + exp(-2|z|))
        const __m512 va_clamped = _mm512_min_ps(va, vclamp);
        const __m512 ve = detail::exp_nonpos_avx512(_mm512_mul_ps(vneg2, va_clamped));
        const __m512 vt_large = _mm512_div_ps(_mm512_sub_ps(vone, ve), _mm512_add_ps(vone, ve));

        const __m512 vt_abs = _mm512_mask_blend_ps(is_large, vt_small, vt_large);
        const __m512 vt = _mm512_xor_ps(vt_abs, vsign);
        _mm512_storeu_ps(x + i, _mm512_mul_ps(vcap, vt));
    }
#endif
    for (; i < n; ++i) {
        x[i] = cap * std::tanh(x[i] * inv_cap);
    }
}

// -----------------------------------------------------------------------------
// Exact L2 Norm Clipping (qk_l2_clip_threshold, rel_l2_clip_threshold):
//   If ||x||_2 > max_norm > 0, rescales x in-place so ||x||_2 == max_norm.
//   Returns the applied scale factor (1.0f if unclipped).
// -----------------------------------------------------------------------------
static inline float l2_clip_vec_avx512(float *__restrict__ x, uint32_t n, float max_norm) noexcept {
    if (max_norm <= 0.0f || n == 0u) return 1.0f;

    float norm2 = detail::sum_sq_f32_vec(x, n);
    float norm = 0.0f;
    if (!std::isfinite(norm2)) {
        // Overflow-safe fallback via max-abs scaling for extreme inputs.
        float amax = 0.0f;
        for (uint32_t i = 0u; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
        if (amax <= 0.0f || !std::isfinite(amax)) return 1.0f;
        double acc = 0.0;
        const double inv_a = 1.0 / double(amax);
        for (uint32_t i = 0u; i < n; ++i) {
            const double v = double(x[i]) * inv_a;
            acc += v * v;
        }
        norm = static_cast<float>(double(amax) * std::sqrt(acc));
    } else {
        norm = std::sqrt(norm2);
    }

    if (norm <= max_norm) return 1.0f;
    const float scale = max_norm / norm;
    uint32_t i = 0u;
#if defined(__AVX512F__)
    const __m512 vs = _mm512_set1_ps(scale);
    for (; i + 16u <= n; i += 16u) {
        _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vs));
    }
#endif
    for (; i < n; ++i) x[i] *= scale;
    return scale;
}

// -----------------------------------------------------------------------------
// Inkling-2-Mini No-RoPE Relative Positional Bias (d_rel=16, rel_extent=1024)
// + Log-Length Attention Scaling: 1 + alpha * log(max(n, floor) / floor)
// -----------------------------------------------------------------------------
static inline float log_length_attn_scale(uint32_t seq_len, float alpha, float floor = 1024.0f) noexcept {
    if (alpha == 0.0f || floor <= 0.0f) return 1.0f;
    const float n = std::max(static_cast<float>(seq_len), floor);
    return 1.0f + alpha * std::log(n / floor);
}

static inline float relpos_bias_dot_avx512(const float *__restrict__ q_rel,
                                           const float *__restrict__ rel_table,
                                           uint32_t q_pos,
                                           uint32_t k_pos,
                                           uint32_t d_rel = 16u,
                                           uint32_t rel_extent = 1024u) noexcept {
    if (!q_rel || !rel_table || d_rel == 0u || rel_extent == 0u) return 0.0f;
    const uint32_t dist = (q_pos >= k_pos)
                              ? std::min<uint32_t>(q_pos - k_pos, rel_extent - 1u)
                              : 0u;
    const float *r = rel_table + size_t(dist) * d_rel;
#if defined(__AVX512F__)
    if (d_rel == 16u) {
        return _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_loadu_ps(q_rel), _mm512_loadu_ps(r)));
    }
#endif
    return detail::dot_f32_vec(q_rel, r, d_rel);
}

static inline float relpos_bias_score(float qk_dot,
                                      float attn_scale,
                                      const float *__restrict__ q_rel,
                                      const float *__restrict__ rel_table,
                                      uint32_t q_pos,
                                      uint32_t k_pos,
                                      uint32_t seq_len,
                                      float log_alpha,
                                      float log_floor = 1024.0f,
                                      uint32_t d_rel = 16u,
                                      uint32_t rel_extent = 1024u) noexcept {
    const float bias = relpos_bias_dot_avx512(q_rel, rel_table, q_pos, k_pos, d_rel, rel_extent);
    const float log_scale = log_length_attn_scale(seq_len, log_alpha, log_floor);
    return (qk_dot * attn_scale + bias) * log_scale;
}

static inline void relpos_bias_score_batch_avx512(const float *__restrict__ qk_dots,
                                                  const uint32_t *__restrict__ k_positions,
                                                  uint32_t n_keys,
                                                  float attn_scale,
                                                  const float *__restrict__ q_rel,
                                                  const float *__restrict__ rel_table,
                                                  uint32_t q_pos,
                                                  uint32_t seq_len,
                                                  float log_alpha,
                                                  float log_floor,
                                                  float *__restrict__ scores_out,
                                                  uint32_t d_rel = 16u,
                                                  uint32_t rel_extent = 1024u) noexcept {
    const float log_scale = log_length_attn_scale(seq_len, log_alpha, log_floor);
    for (uint32_t i = 0u; i < n_keys; ++i) {
        const float bias =
            relpos_bias_dot_avx512(q_rel, rel_table, q_pos, k_positions[i], d_rel, rel_extent);
        scores_out[i] = (qk_dots[i] * attn_scale + bias) * log_scale;
    }
}

// -----------------------------------------------------------------------------
// BlockAttnRes (Inkling-2-Mini 6L/block):
//   Maintains completed block summaries V[0..M-1] plus current partial block P.
//   Given learned layer query q_l, computes optional RMSNorm(V_b) -> k_b,
//   softmax weights w_b = softmax(q_l . k_b * logit_scale), and
//   h_out = sum_b w_b * V_b with zero per-token heap allocations.
// -----------------------------------------------------------------------------
class BlockAttnRes {
public:
    BlockAttnRes() = default;

    void init(uint32_t dim, uint32_t max_blocks = 16u) {
        dim_ = dim;
        max_blocks_ = std::max<uint32_t>(1u, max_blocks);
        blocks_.assign(size_t(max_blocks_) * dim_, 0.0f);
        partial_.assign(dim_, 0.0f);
        key_scratch_.assign(dim_, 0.0f);
        scores_scratch_.assign(size_t(max_blocks_) + 1u, 0.0f);
        num_blocks_ = 0u;
        has_partial_ = false;
    }

    void reset(const float *initial_block = nullptr) noexcept {
        num_blocks_ = 0u;
        has_partial_ = false;
        if (initial_block && dim_ > 0u && max_blocks_ > 0u) {
            std::memcpy(blocks_.data(), initial_block, size_t(dim_) * sizeof(float));
            num_blocks_ = 1u;
        }
    }

    void push_completed_block(const float *block_vec) {
        if (num_blocks_ >= max_blocks_) {
            throw std::overflow_error("moduqb2::BlockAttnRes: exceeded max_blocks capacity");
        }
        std::memcpy(blocks_.data() + size_t(num_blocks_) * dim_, block_vec, size_t(dim_) * sizeof(float));
        ++num_blocks_;
    }

    void accumulate_partial(const float *__restrict__ delta) noexcept {
        if (!has_partial_) {
            std::memcpy(partial_.data(), delta, size_t(dim_) * sizeof(float));
            has_partial_ = true;
            return;
        }
        float *dst = partial_.data();
        uint32_t i = 0u;
#if defined(__AVX512F__)
        for (; i + 16u <= dim_; i += 16u) {
            _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(delta + i)));
        }
#endif
        for (; i < dim_; ++i) dst[i] += delta[i];
    }

    void commit_block() {
        if (!has_partial_) return;
        push_completed_block(partial_.data());
        has_partial_ = false;
    }

    // Depth-wise attention aggregation over all completed blocks + active partial block.
    // Returns the number of attended candidates N = num_completed_blocks + (has_partial ? 1 : 0).
    uint32_t aggregate(const float *__restrict__ query,
                       float *__restrict__ h_out,
                       bool use_rms_norm = true,
                       const float *__restrict__ rms_weight = nullptr,
                       float rms_eps = 1e-6f,
                       float logit_scale = 1.0f,
                       float *__restrict__ weights_out = nullptr) const noexcept {
        const uint32_t n_cand = num_blocks_ + (has_partial_ ? 1u : 0u);
        if (n_cand == 0u || dim_ == 0u) {
            if (h_out && dim_ > 0u) std::memset(h_out, 0, size_t(dim_) * sizeof(float));
            return 0u;
        }

        auto cand_ptr = [&](uint32_t idx) noexcept -> const float * {
            return (idx < num_blocks_) ? (blocks_.data() + size_t(idx) * dim_) : partial_.data();
        };

        float max_s = -1e30f;
        for (uint32_t b = 0u; b < n_cand; ++b) {
            const float *vb = cand_ptr(b);
            const float *kb = vb;
            if (use_rms_norm) {
                const float ss = detail::sum_sq_f32_vec(vb, dim_);
                const float inv_rms = 1.0f / std::sqrt(ss / float(dim_) + rms_eps);
                float *ks = key_scratch_.data();
                uint32_t i = 0u;
#if defined(__AVX512F__)
                const __m512 vinv = _mm512_set1_ps(inv_rms);
                if (rms_weight) {
                    for (; i + 16u <= dim_; i += 16u) {
                        const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(vb + i), vinv);
                        _mm512_storeu_ps(ks + i, _mm512_mul_ps(v, _mm512_loadu_ps(rms_weight + i)));
                    }
                } else {
                    for (; i + 16u <= dim_; i += 16u) {
                        _mm512_storeu_ps(ks + i, _mm512_mul_ps(_mm512_loadu_ps(vb + i), vinv));
                    }
                }
#endif
                if (rms_weight) {
                    for (; i < dim_; ++i) ks[i] = vb[i] * inv_rms * rms_weight[i];
                } else {
                    for (; i < dim_; ++i) ks[i] = vb[i] * inv_rms;
                }
                kb = ks;
            }
            const float s = detail::dot_f32_vec(query, kb, dim_) * logit_scale;
            scores_scratch_[b] = s;
            if (s > max_s) max_s = s;
        }

        // Numerically stable softmax across blocks.
        float sum_e = 0.0f;
        for (uint32_t b = 0u; b < n_cand; ++b) {
            const float e = std::exp(scores_scratch_[b] - max_s);
            scores_scratch_[b] = e;
            sum_e += e;
        }
        const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / float(n_cand));
        for (uint32_t b = 0u; b < n_cand; ++b) {
            scores_scratch_[b] *= inv_sum;
            if (weights_out) weights_out[b] = scores_scratch_[b];
        }

        // Weighted sum of unnormalized block values V_b.
        {
            const float w0 = scores_scratch_[0];
            const float *v0 = cand_ptr(0u);
            uint32_t i = 0u;
#if defined(__AVX512F__)
            const __m512 vw0 = _mm512_set1_ps(w0);
            for (; i + 16u <= dim_; i += 16u) {
                _mm512_storeu_ps(h_out + i, _mm512_mul_ps(vw0, _mm512_loadu_ps(v0 + i)));
            }
#endif
            for (; i < dim_; ++i) h_out[i] = w0 * v0[i];
        }
        for (uint32_t b = 1u; b < n_cand; ++b) {
            const float wb = scores_scratch_[b];
            const float *vb = cand_ptr(b);
            uint32_t i = 0u;
#if defined(__AVX512F__)
            const __m512 vwb = _mm512_set1_ps(wb);
            for (; i + 16u <= dim_; i += 16u) {
                const __m512 acc = _mm512_loadu_ps(h_out + i);
                _mm512_storeu_ps(h_out + i, _mm512_fmadd_ps(vwb, _mm512_loadu_ps(vb + i), acc));
            }
#endif
            for (; i < dim_; ++i) h_out[i] += wb * vb[i];
        }
        return n_cand;
    }

    uint32_t dim() const noexcept { return dim_; }
    uint32_t num_completed_blocks() const noexcept { return num_blocks_; }
    bool has_partial() const noexcept { return has_partial_; }
    uint32_t num_candidates() const noexcept { return num_blocks_ + (has_partial_ ? 1u : 0u); }

private:
    uint32_t dim_ = 0u;
    uint32_t max_blocks_ = 0u;
    uint32_t num_blocks_ = 0u;
    bool has_partial_ = false;
    std::vector<float> blocks_;
    std::vector<float> partial_;
    mutable std::vector<float> key_scratch_;
    mutable std::vector<float> scores_scratch_;
};

// -----------------------------------------------------------------------------
// CrossPassMessageBus (Inkling-2-Mini rank-64 cross-pass bottleneck):
//   m_out  = W_up @ SiLU(W_down @ h)   (W_down: [rank, dim], W_up: [dim, rank])
//   h_next = h + g * m_prev            (scalar gate g or per-channel gate vector)
// Double-buffered pass handoff via O(1) advance_pass(), zero hot-path allocations.
// -----------------------------------------------------------------------------
class CrossPassMessageBus {
public:
    CrossPassMessageBus() = default;

    void init(uint32_t dim, uint32_t rank = 64u, uint32_t num_slots = 1u) {
        dim_ = dim;
        rank_ = rank;
        num_slots_ = std::max<uint32_t>(1u, num_slots);
        prev_msgs_.assign(size_t(num_slots_) * dim_, 0.0f);
        next_msgs_.assign(size_t(num_slots_) * dim_, 0.0f);
        prev_valid_.assign(num_slots_, 0u);
        next_valid_.assign(num_slots_, 0u);
        bottleneck_.assign(rank_, 0.0f);
    }

    void reset() noexcept {
        std::fill(prev_valid_.begin(), prev_valid_.end(), uint8_t(0u));
        std::fill(next_valid_.begin(), next_valid_.end(), uint8_t(0u));
    }

    // Computes m_out = W_up @ SiLU(W_down @ h) and stages it in next_msgs_[slot].
    void produce(const float *__restrict__ h,
                 const float *__restrict__ w_down,
                 const float *__restrict__ w_up,
                 uint32_t slot = 0u,
                 const float *__restrict__ b_down = nullptr,
                 const float *__restrict__ b_up = nullptr,
                 float *__restrict__ m_out_copy = nullptr) {
        if (slot >= num_slots_) {
            throw std::out_of_range("moduqb2::CrossPassMessageBus::produce: slot out of range");
        }
        // Step 1: z = W_down @ h + b_down  (length = rank_)
        for (uint32_t r = 0u; r < rank_; ++r) {
            const float z = detail::dot_f32_vec(w_down + size_t(r) * dim_, h, dim_) +
                            (b_down ? b_down[r] : 0.0f);
            bottleneck_[r] = z;
        }
        // Step 2: a = SiLU(z) = z * sigmoid(z) (AVX-512 vectorized)
        {
            float *bn = bottleneck_.data();
            uint32_t r = 0u;
#if defined(__AVX512F__)
            for (; r + 16u <= rank_; r += 16u) {
                const __m512 vz = _mm512_loadu_ps(bn + r);
                _mm512_storeu_ps(bn + r, _mm512_mul_ps(vz, detail::sigmoid_avx512(vz)));
            }
#endif
            for (; r < rank_; ++r) {
                bn[r] = bn[r] * detail::sigmoid_scalar(bn[r]);
            }
        }
        // Step 3: m_out = W_up @ a + b_up  (length = dim_)
        float *dst = next_msgs_.data() + size_t(slot) * dim_;
        const float *bn = bottleneck_.data();
        for (uint32_t d = 0u; d < dim_; ++d) {
            dst[d] = detail::dot_f32_vec(w_up + size_t(d) * rank_, bn, rank_) +
                     (b_up ? b_up[d] : 0.0f);
        }
        next_valid_[slot] = 1u;
        if (m_out_copy) {
            std::memcpy(m_out_copy, dst, size_t(dim_) * sizeof(float));
        }
    }

    // Promotes staged next-pass messages into active previous-pass messages in O(1).
    void advance_pass() noexcept {
        prev_msgs_.swap(next_msgs_);
        prev_valid_.swap(next_valid_);
        std::fill(next_valid_.begin(), next_valid_.end(), uint8_t(0u));
    }

    // Injects staged previous-pass message with scalar gate g: h_next = h + g * m_prev.
    // On pass 0 (when no previous message exists), copies h -> h_next cleanly.
    void inject(const float *h, float gate_scalar, float *h_next, uint32_t slot = 0u) const {
        if (slot >= num_slots_) {
            throw std::out_of_range("moduqb2::CrossPassMessageBus::inject: slot out of range");
        }
        if (!prev_valid_[slot]) {
            if (h_next != h) std::memcpy(h_next, h, size_t(dim_) * sizeof(float));
            return;
        }
        const float *mp = prev_msgs_.data() + size_t(slot) * dim_;
        uint32_t i = 0u;
#if defined(__AVX512F__)
        const __m512 vg = _mm512_set1_ps(gate_scalar);
        for (; i + 16u <= dim_; i += 16u) {
            const __m512 vh = _mm512_loadu_ps(h + i);
            const __m512 vm = _mm512_loadu_ps(mp + i);
            _mm512_storeu_ps(h_next + i, _mm512_fmadd_ps(vg, vm, vh));
        }
#endif
        for (; i < dim_; ++i) h_next[i] = h[i] + gate_scalar * mp[i];
    }

    // Injects staged previous-pass message with per-channel gate vector (raw or sigmoid-logit).
    void inject_gated(const float *h,
                      const float *__restrict__ gate_vec,
                      float *h_next,
                      uint32_t slot = 0u,
                      bool apply_sigmoid = false) const {
        if (slot >= num_slots_) {
            throw std::out_of_range("moduqb2::CrossPassMessageBus::inject_gated: slot out of range");
        }
        if (!prev_valid_[slot]) {
            if (h_next != h) std::memcpy(h_next, h, size_t(dim_) * sizeof(float));
            return;
        }
        const float *mp = prev_msgs_.data() + size_t(slot) * dim_;
        if (apply_sigmoid) {
            apply_loop_damp_gate_avx512(h, mp, gate_vec, h_next, dim_);
            return;
        }
        uint32_t i = 0u;
#if defined(__AVX512F__)
        for (; i + 16u <= dim_; i += 16u) {
            const __m512 vh = _mm512_loadu_ps(h + i);
            const __m512 vg = _mm512_loadu_ps(gate_vec + i);
            const __m512 vm = _mm512_loadu_ps(mp + i);
            _mm512_storeu_ps(h_next + i, _mm512_fmadd_ps(vg, vm, vh));
        }
#endif
        for (; i < dim_; ++i) h_next[i] = h[i] + gate_vec[i] * mp[i];
    }

    uint32_t dim() const noexcept { return dim_; }
    uint32_t rank() const noexcept { return rank_; }
    uint32_t num_slots() const noexcept { return num_slots_; }
    bool has_prev_message(uint32_t slot = 0u) const noexcept {
        return slot < num_slots_ && prev_valid_[slot] != 0u;
    }
    const float *prev_message(uint32_t slot = 0u) const {
        if (slot >= num_slots_) throw std::out_of_range("CrossPassMessageBus::prev_message");
        return prev_msgs_.data() + size_t(slot) * dim_;
    }
    const float *next_message(uint32_t slot = 0u) const {
        if (slot >= num_slots_) throw std::out_of_range("CrossPassMessageBus::next_message");
        return next_msgs_.data() + size_t(slot) * dim_;
    }

private:
    uint32_t dim_ = 0u;
    uint32_t rank_ = 64u;
    uint32_t num_slots_ = 1u;
    std::vector<float> prev_msgs_;
    std::vector<float> next_msgs_;
    std::vector<uint8_t> prev_valid_;
    std::vector<uint8_t> next_valid_;
    std::vector<float> bottleneck_;
};

// -----------------------------------------------------------------------------
// VarLoopController:
//   Adaptive test-time compute early-exit halting when normalized pass delta
//     ||h_p - h_{p-1}||_2 / (||h_p||_2 + norm_eps) < halt_eps
//   Always honors min_passes <= executed_passes <= max_passes.
// -----------------------------------------------------------------------------
struct VarLoopConfig {
    uint32_t min_passes = 1u;
    uint32_t max_passes = 3u;
    float    halt_eps = 1e-2f;
    float    norm_eps = 1e-6f;
    bool     enabled = true;
};

struct VarLoopDecision {
    uint32_t completed_passes = 0u;
    float    rel_delta = 0.0f;
    float    diff_norm = 0.0f;
    float    cur_norm = 0.0f;
    bool     should_halt = false;
};

class VarLoopController {
public:
    explicit VarLoopController(VarLoopConfig cfg = {}) noexcept : cfg_(cfg) {}

    // Single-pass fused AVX-512 computation of ||h_cur - h_prev||_2 / (||h_cur||_2 + norm_eps).
    static float normalized_pass_delta_avx512(const float *__restrict__ h_prev,
                                              const float *__restrict__ h_cur,
                                              uint32_t dim,
                                              float norm_eps = 1e-6f,
                                              float *diff_norm_out = nullptr,
                                              float *cur_norm_out = nullptr) noexcept {
        uint32_t i = 0u;
        float diff_sq = 0.0f;
        float cur_sq = 0.0f;
#if defined(__AVX512F__)
        __m512 vd0 = _mm512_setzero_ps(), vd1 = _mm512_setzero_ps();
        __m512 vc0 = _mm512_setzero_ps(), vc1 = _mm512_setzero_ps();
        for (; i + 32u <= dim; i += 32u) {
            const __m512 c0 = _mm512_loadu_ps(h_cur + i);
            const __m512 c1 = _mm512_loadu_ps(h_cur + i + 16u);
            const __m512 d0 = _mm512_sub_ps(c0, _mm512_loadu_ps(h_prev + i));
            const __m512 d1 = _mm512_sub_ps(c1, _mm512_loadu_ps(h_prev + i + 16u));
            vd0 = _mm512_fmadd_ps(d0, d0, vd0);
            vd1 = _mm512_fmadd_ps(d1, d1, vd1);
            vc0 = _mm512_fmadd_ps(c0, c0, vc0);
            vc1 = _mm512_fmadd_ps(c1, c1, vc1);
        }
        for (; i + 16u <= dim; i += 16u) {
            const __m512 c0 = _mm512_loadu_ps(h_cur + i);
            const __m512 d0 = _mm512_sub_ps(c0, _mm512_loadu_ps(h_prev + i));
            vd0 = _mm512_fmadd_ps(d0, d0, vd0);
            vc0 = _mm512_fmadd_ps(c0, c0, vc0);
        }
        diff_sq = _mm512_reduce_add_ps(_mm512_add_ps(vd0, vd1));
        cur_sq = _mm512_reduce_add_ps(_mm512_add_ps(vc0, vc1));
#endif
        for (; i < dim; ++i) {
            const float c = h_cur[i];
            const float d = c - h_prev[i];
            diff_sq += d * d;
            cur_sq += c * c;
        }
        const float dn = std::sqrt(diff_sq);
        const float cn = std::sqrt(cur_sq);
        if (diff_norm_out) *diff_norm_out = dn;
        if (cur_norm_out) *cur_norm_out = cn;
        return dn / (cn + norm_eps);
    }

    VarLoopDecision evaluate(uint32_t completed_passes,
                             const float *__restrict__ h_prev,
                             const float *__restrict__ h_cur,
                             uint32_t dim) const noexcept {
        VarLoopDecision dec{};
        dec.completed_passes = completed_passes;
        dec.rel_delta = normalized_pass_delta_avx512(
            h_prev, h_cur, dim, cfg_.norm_eps, &dec.diff_norm, &dec.cur_norm);

        const uint32_t eff_max = std::max<uint32_t>(1u, cfg_.max_passes);
        const uint32_t eff_min = std::max<uint32_t>(1u, std::min(cfg_.min_passes, eff_max));

        if (completed_passes < eff_min) {
            dec.should_halt = false;
        } else if (completed_passes >= eff_max) {
            dec.should_halt = true;
        } else {
            dec.should_halt = cfg_.enabled && (dec.rel_delta < cfg_.halt_eps);
        }
        return dec;
    }

    bool should_halt(uint32_t completed_passes,
                     const float *__restrict__ h_prev,
                     const float *__restrict__ h_cur,
                     uint32_t dim,
                     float *rel_delta_out = nullptr) const noexcept {
        const VarLoopDecision dec = evaluate(completed_passes, h_prev, h_cur, dim);
        if (rel_delta_out) *rel_delta_out = dec.rel_delta;
        return dec.should_halt;
    }

    const VarLoopConfig &config() const noexcept { return cfg_; }

private:
    VarLoopConfig cfg_{};
};

} // namespace moduqb2
