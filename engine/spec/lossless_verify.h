// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Lossless T > 0 Speculative Verification & Compact Sparse Logits:
//   1. TopKLogits64      : e^-7 sparse logits / Top-64 (512 B payload) with AVX-512 extraction
//   2. LeviathanVerifier : Exact rejection-sampling residual verification (chain & SpecTree)
//   3. GumbelMaxVerifier : Deterministic SplitMix64 Shared-Gumbel-Max lossless coupled verifier
#pragma once

#include "cpu_simd.h"
#include "spec_api.h"
#include "spec_tree.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace moduqb2 {

// =============================================================================
// Deterministic SplitMix64 PRNG & Stateless Gumbel(0, 1) Hash Primitives
// =============================================================================
static inline uint64_t spec_splitmix64(uint64_t &state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// Uniform double in [0, 1) with full 53-bit significand precision.
static inline double spec_uniform_f64(uint64_t &state) noexcept {
    return double(spec_splitmix64(state) >> 11) * 0x1.0p-53;
}

static inline uint64_t spec_mix64(uint64_t x) noexcept {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Full-avalanche stateless 64-bit hash of (seed, pos, tok) for shared Gumbel fields.
static inline uint64_t spec_hash_gumbel(uint64_t seed, uint64_t pos, uint32_t tok) noexcept {
    uint64_t h = spec_mix64(seed ^ 0x9E3779B97F4A7C15ull);
    h = spec_mix64(h ^ (pos * 0xBF58476D1CE4E5B9ull + 0x94D049BB133111EBull));
    h = spec_mix64(h ^ (uint64_t(tok) * 0xD6E8FEB86659FD93ull + 0xA0761D6478BD642Full));
    return h;
}

// Exact standard Gumbel(0, 1) sample g = -log(-log(u)) with u strictly in (0, 1).
static inline double spec_gumbel_noise(uint64_t seed, uint64_t pos, uint32_t tok) noexcept {
    const uint64_t h = spec_hash_gumbel(seed, pos, tok);
    const double u = (double(h >> 11) + 0.5) * 0x1.0p-53;
    return -std::log(-std::log(u));
}

#if defined(__AVX512F__)
// Fast AVX-512 16-wide exp(x) for x <= 0 (< 1.5e-7 relative error across [-87, 0]).
static inline __m512 spec_fast_exp_nonpos_avx512(__m512 vx) noexcept {
    const __m512 vmin   = _mm512_set1_ps(-87.0f);
    const __m512 vlog2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 vln2h  = _mm512_set1_ps(0.693145751953125f);
    const __m512 vln2l  = _mm512_set1_ps(1.428606765330187e-6f);
    const __m512 c1     = _mm512_set1_ps(1.0f);
    const __m512 c2     = _mm512_set1_ps(0.5f);
    const __m512 c3     = _mm512_set1_ps(1.0f / 6.0f);
    const __m512 c4     = _mm512_set1_ps(1.0f / 24.0f);
    const __m512 c5     = _mm512_set1_ps(1.0f / 120.0f);
    const __m512 c6     = _mm512_set1_ps(1.0f / 720.0f);
    const __m512i v127  = _mm512_set1_epi32(127);

    __m512 x = _mm512_max_ps(vx, vmin);
    x = _mm512_min_ps(x, _mm512_setzero_ps());

    __m512 vf = _mm512_roundscale_ps(_mm512_mul_ps(x, vlog2e),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 vr = _mm512_fnmadd_ps(vf, vln2l, _mm512_fnmadd_ps(vf, vln2h, x));

    __m512 vp = _mm512_fmadd_ps(c6, vr, c5);
    vp = _mm512_fmadd_ps(vp, vr, c4);
    vp = _mm512_fmadd_ps(vp, vr, c3);
    vp = _mm512_fmadd_ps(vp, vr, c2);
    vp = _mm512_fmadd_ps(vp, vr, c1);
    vp = _mm512_fmadd_ps(vp, vr, c1);

    __m512i vi = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(vf), v127), 23);
    return _mm512_mul_ps(vp, _mm512_castsi512_ps(vi));
}
#endif

// =============================================================================
// 1. TopKLogits64: e^-7 Sparse Logits / Top-64 Compact Payload (512 B ids+probs)
// =============================================================================
struct alignas(64) TopKLogits64 {
    static constexpr uint32_t kMaxK      = 64u;
    static constexpr float    kLogCutoff = -7.0f; // exp(-7) ~= 9.1188196e-4

    alignas(64) uint32_t ids[kMaxK]{};   // 256 B token IDs (descending probability, ascending ID tie-break)
    alignas(64) float    probs[kMaxK]{}; // 256 B renormalized probabilities (512 B compact payload)
    uint32_t count         = 0u;
    float    log_z         = 0.0f;       // log-sum-exp over scaled vocabulary logits
    float    residual_mass = 0.0f;       // tail mass excluded outside retained support in [0, 1]
    uint32_t reserved_pad  = 0u;

    void clear() noexcept {
        count         = 0u;
        log_z         = 0.0f;
        residual_mass = 0.0f;
        reserved_pad  = 0u;
        std::memset(ids, 0, sizeof(ids));
        std::memset(probs, 0, sizeof(probs));
    }

    // O(1) / O(count) lookup (<= 4 AVX-512 compares for up to 64 entries).
    float prob_of(uint32_t token_id) const noexcept {
#if defined(__AVX512F__)
        if (count >= 16u) {
            const __m512i vkey = _mm512_set1_epi32(int32_t(token_id));
            uint32_t i = 0u;
            for (; i + 16u <= count; i += 16u) {
                const __m512i vids = _mm512_load_si512(reinterpret_cast<const __m512i *>(ids + i));
                const __mmask16 m = _mm512_cmpeq_epi32_mask(vids, vkey);
                if (m != 0u) {
                    return probs[i + uint32_t(__builtin_ctz(m))];
                }
            }
            for (; i < count; ++i) {
                if (ids[i] == token_id) return probs[i];
            }
            return 0.0f;
        }
#endif
        for (uint32_t i = 0u; i < count; ++i) {
            if (ids[i] == token_id) return probs[i];
        }
        return 0.0f;
    }

    // Exact double-precision categorical draw from `probs[0..count-1]`.
    uint32_t sample(uint64_t &rng_state) const noexcept {
        if (count == 0u) return 0u;
        if (count == 1u) return ids[0];
        double total = 0.0;
        for (uint32_t i = 0u; i < count; ++i) {
            total += double(probs[i]);
        }
        if (total <= 0.0) return ids[0];
        double target = spec_uniform_f64(rng_state) * total;
        for (uint32_t i = 0u; i + 1u < count; ++i) {
            target -= double(probs[i]);
            if (target < 0.0) return ids[i];
        }
        return ids[count - 1u];
    }

    // Populates TopKLogits64 directly from an already-normalized dense probability vector.
    void from_dense_probs(const float *dense_probs, uint32_t vocab) noexcept {
        clear();
        if (vocab == 0u || dense_probs == nullptr) {
            residual_mass = 1.0f;
            return;
        }
        struct Entry {
            uint32_t id;
            float    p;
        };
        constexpr uint32_t kBufCap = 512u;
        Entry buf[kBufCap];
        uint32_t n = 0u;
        auto cmp = [](const Entry &a, const Entry &b) noexcept {
            return (a.p > b.p) || (a.p == b.p && a.id < b.id);
        };
        double total_all = 0.0;
        for (uint32_t i = 0u; i < vocab; ++i) {
            const float p = (std::isfinite(dense_probs[i]) && dense_probs[i] > 0.0f) ? dense_probs[i] : 0.0f;
            total_all += double(p);
            if (p <= 0.0f) continue;
            if (n == kBufCap) {
                std::nth_element(buf, buf + kMaxK, buf + kBufCap, cmp);
                n = kMaxK;
            }
            buf[n++] = {i, p};
        }
        if (n == 0u || total_all <= 0.0) {
            count = 1u;
            ids[0] = 0u;
            probs[0] = 1.0f;
            residual_mass = 0.0f;
            return;
        }
        const uint32_t kept = std::min(n, kMaxK);
        if (n > kMaxK) {
            std::partial_sort(buf, buf + kept, buf + n, cmp);
        } else {
            std::sort(buf, buf + n, cmp);
        }
        double kept_sum = 0.0;
        for (uint32_t i = 0u; i < kept; ++i) kept_sum += double(buf[i].p);
        const double inv = (kept_sum > 0.0) ? (1.0 / kept_sum) : 0.0;
        for (uint32_t i = 0u; i < kept; ++i) {
            ids[i]   = buf[i].id;
            probs[i] = float(double(buf[i].p) * inv);
        }
        count         = kept;
        log_z         = float(std::log(total_all));
        residual_mass = float(std::clamp((total_all - kept_sum) / total_all, 0.0, 1.0));
    }

    // Fast AVX-512 O(V) max-scan + e^-7 threshold filter (with Top-64 fallback) +
    // exact temperature / top_k / min_p / top_p renormalization on BF16 logits.
    void extract_top64_from_bf16(const uint16_t *logits_bf16,
                                 uint32_t vocab,
                                 float temperature = 1.0f,
                                 float top_p = 1.0f,
                                 uint32_t top_k = 0u,
                                 float min_p = 0.0f) noexcept {
        extract_impl<true>(logits_bf16, nullptr, vocab, temperature, top_p, top_k, min_p);
    }

    // Fast AVX-512 O(V) max-scan + e^-7 threshold filter (with Top-64 fallback) +
    // exact temperature / top_k / min_p / top_p renormalization on FP32 logits.
    void extract_top64_from_f32(const float *logits_f32,
                                uint32_t vocab,
                                float temperature = 1.0f,
                                float top_p = 1.0f,
                                uint32_t top_k = 0u,
                                float min_p = 0.0f) noexcept {
        extract_impl<false>(nullptr, logits_f32, vocab, temperature, top_p, top_k, min_p);
    }

private:
    struct Cand {
        uint32_t id;
        float    logit;
    };

    static inline float load_scalar_bf16(const uint16_t *p, uint32_t i) noexcept {
        return bf16_to_f32_scalar(p[i]);
    }

    template <bool IsBf16>
    static inline float read_logit(const uint16_t *bf16, const float *f32, uint32_t i) noexcept {
        if constexpr (IsBf16) {
            return load_scalar_bf16(bf16, i);
        } else {
            return f32[i];
        }
    }

#if defined(__AVX512F__)
    template <bool IsBf16>
    static inline __m512 load16_avx512(const uint16_t *bf16, const float *f32, uint32_t i) noexcept {
        if constexpr (IsBf16) {
            const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bf16 + i));
            return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
        } else {
            return _mm512_loadu_ps(f32 + i);
        }
    }
#endif

    template <bool IsBf16>
    void extract_impl(const uint16_t *bf16,
                      const float *f32,
                      uint32_t vocab,
                      float temperature,
                      float top_p,
                      uint32_t top_k,
                      float min_p) noexcept {
        clear();
        if (vocab == 0u || (IsBf16 ? (bf16 == nullptr) : (f32 == nullptr))) {
            log_z         = -std::numeric_limits<float>::infinity();
            residual_mass = 1.0f;
            return;
        }

        // Greedy fast path (T <= 0): exact argmax Dirac distribution.
        if (temperature <= 1e-6f) {
            float best_val = -std::numeric_limits<float>::infinity();
            uint32_t best_idx = 0u;
            if constexpr (IsBf16) {
                best_idx = argmax_bf16_avx512(bf16, vocab, best_val);
            } else {
                best_idx = argmax_f32_avx512(f32, vocab, best_val);
            }
            count         = 1u;
            ids[0]        = best_idx;
            probs[0]      = 1.0f;
            log_z         = best_val;
            residual_mass = 0.0f;
            return;
        }

        // ---------------------------------------------------------------------
        // Pass 1: 4-way unrolled AVX-512 max-scan over full vocabulary.
        // ---------------------------------------------------------------------
        float max_logit = -std::numeric_limits<float>::infinity();
        uint32_t i = 0u;
#if defined(__AVX512F__)
        {
            __m512 m0 = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
            __m512 m1 = m0, m2 = m0, m3 = m0;
            for (; i + 64u <= vocab; i += 64u) {
                __m512 v0 = load16_avx512<IsBf16>(bf16, f32, i + 0u);
                __m512 v1 = load16_avx512<IsBf16>(bf16, f32, i + 16u);
                __m512 v2 = load16_avx512<IsBf16>(bf16, f32, i + 32u);
                __m512 v3 = load16_avx512<IsBf16>(bf16, f32, i + 48u);
                // Put accumulator as 2nd arg so x86 vmaxps silently ignores NaN lanes in v0..v3.
                m0 = _mm512_max_ps(v0, m0);
                m1 = _mm512_max_ps(v1, m1);
                m2 = _mm512_max_ps(v2, m2);
                m3 = _mm512_max_ps(v3, m3);
            }
            for (; i + 16u <= vocab; i += 16u) {
                __m512 v0 = load16_avx512<IsBf16>(bf16, f32, i);
                m0 = _mm512_max_ps(v0, m0);
            }
            __m512 mf = _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3));
            max_logit = _mm512_reduce_max_ps(mf);
        }
#endif
        for (; i < vocab; ++i) {
            const float v = read_logit<IsBf16>(bf16, f32, i);
            if (v > max_logit) max_logit = v;
        }

        if (!std::isfinite(max_logit)) {
            count         = 1u;
            ids[0]        = 0u;
            probs[0]      = 1.0f;
            log_z         = 0.0f;
            residual_mass = 0.0f;
            return;
        }

        // ---------------------------------------------------------------------
        // Pass 2: Fused AVX-512 e^-7 threshold filter + block-summed exact Z_full.
        //   Scaled logit z_j = (logit_j - max_logit) / temperature.
        //   Threshold exp(z_j) >= exp(kLogCutoff) <=> logit_j >= max_logit + kLogCutoff * temperature.
        //   For small vocab (<= 64), retain all finite tokens directly (zero truncation error).
        // ---------------------------------------------------------------------
        const float inv_temp = 1.0f / temperature;
        float eff_cutoff = kLogCutoff;
        if (min_p > 0.0f && min_p < 1.0f) {
            const float mp_log = std::log(min_p);
            if (mp_log > eff_cutoff) eff_cutoff = mp_log;
        }
        float thresh = (vocab <= kMaxK)
                           ? -std::numeric_limits<float>::infinity()
                           : (max_logit + eff_cutoff * temperature);

        constexpr uint32_t kCandCap = 512u;
        Cand cands[kCandCap];
        uint32_t n_cand = 0u;
        bool tightened = false;

        auto cmp_cand = [](const Cand &a, const Cand &b) noexcept {
            return (a.logit > b.logit) || (a.logit == b.logit && a.id < b.id);
        };

#if defined(__AVX512F__)
        __m512 vthresh = _mm512_set1_ps(thresh);
#endif
        auto push_cand = [&](uint32_t id, float val) noexcept {
            if (n_cand == kCandCap) {
                std::nth_element(cands, cands + kMaxK, cands + kCandCap, cmp_cand);
                n_cand = kMaxK;
                float kth = cands[0].logit;
                for (uint32_t j = 1u; j < kMaxK; ++j) {
                    if (cands[j].logit < kth) kth = cands[j].logit;
                }
                if (kth >= thresh) {
                    thresh    = kth;
                    tightened = true;
#if defined(__AVX512F__)
                    vthresh = _mm512_set1_ps(thresh);
#endif
                }
                if (tightened ? !(val > thresh) : (val < thresh)) return;
            }
            cands[n_cand++] = {id, val};
        };

        double z_full = 0.0;
        uint32_t idx = 0u;
#if defined(__AVX512F__)
        {
            const __m512 vmax     = _mm512_set1_ps(max_logit);
            const __m512 vinvt    = _mm512_set1_ps(inv_temp);
            const __m512 vneg36   = _mm512_set1_ps(-36.0f); // exp(-36) ~= 2.3e-16 -> negligible over 129K vocab
            __m512 vsum           = _mm512_setzero_ps();
            uint32_t blk_vecs     = 0u;

            for (; idx + 16u <= vocab; idx += 16u) {
                const __m512 v = load16_avx512<IsBf16>(bf16, f32, idx);
                __mmask16 cmask = tightened
                                      ? _mm512_cmp_ps_mask(v, vthresh, _CMP_GT_OQ)
                                      : _mm512_cmp_ps_mask(v, vthresh, _CMP_GE_OQ);
                if (__builtin_expect(cmask != 0u, 0)) {
                    alignas(64) float lane_vals[16];
                    _mm512_store_ps(lane_vals, v);
                    while (cmask != 0u) {
                        const uint32_t lane = uint32_t(__builtin_ctz(cmask));
                        cmask &= __mmask16(cmask - 1u);
                        push_cand(idx + lane, lane_vals[lane]);
                    }
                }

                const __m512 vz = _mm512_mul_ps(_mm512_sub_ps(v, vmax), vinvt);
                const __mmask16 alive = _mm512_cmp_ps_mask(vz, vneg36, _CMP_GT_OQ);
                if (alive != 0u) {
                    const __m512 ve = _mm512_maskz_mov_ps(alive, spec_fast_exp_nonpos_avx512(vz));
                    vsum = _mm512_add_ps(vsum, ve);
                }

                if (++blk_vecs == 16u) {
                    z_full  += double(_mm512_reduce_add_ps(vsum));
                    vsum     = _mm512_setzero_ps();
                    blk_vecs = 0u;
                }
            }
            if (blk_vecs != 0u) {
                z_full += double(_mm512_reduce_add_ps(vsum));
            }
        }
#endif
        for (; idx < vocab; ++idx) {
            const float v = read_logit<IsBf16>(bf16, f32, idx);
            if (!std::isfinite(v)) continue;
            if (tightened ? (v > thresh) : (v >= thresh)) {
                push_cand(idx, v);
            }
            const double z = double(v - max_logit) * double(inv_temp);
            if (z > -80.0) {
                z_full += std::exp(z);
            }
        }

        if (n_cand == 0u) {
            float best_val = -std::numeric_limits<float>::infinity();
            uint32_t best_idx = 0u;
            if constexpr (IsBf16) {
                best_idx = argmax_bf16_avx512(bf16, vocab, best_val);
            } else {
                best_idx = argmax_f32_avx512(f32, vocab, best_val);
            }
            count         = 1u;
            ids[0]        = best_idx;
            probs[0]      = 1.0f;
            log_z         = float(double(max_logit) * double(inv_temp));
            residual_mass = 0.0f;
            return;
        }

        // ---------------------------------------------------------------------
        // Post-process: exact Top-64 sort + exact double-precision renormalization
        //               with top_k, min_p, and top_p filtering.
        // ---------------------------------------------------------------------
        const uint32_t n_top = std::min(n_cand, kMaxK);
        if (n_cand > kMaxK) {
            std::partial_sort(cands, cands + n_top, cands + n_cand, cmp_cand);
        } else {
            std::sort(cands, cands + n_top, cmp_cand);
        }

        double w[kMaxK];
        double sum_top = 0.0;
        const double d_max  = double(max_logit);
        const double d_invt = double(inv_temp);
        for (uint32_t j = 0u; j < n_top; ++j) {
            w[j] = std::exp((double(cands[j].logit) - d_max) * d_invt);
            sum_top += w[j];
        }

        if (z_full < sum_top) z_full = sum_top;
        log_z = float(d_max * d_invt + std::log(z_full));

        uint32_t kept = n_top;
        if (top_k > 0u && top_k < kept) {
            kept = top_k;
        }
        if (min_p > 0.0f) {
            const double floor_w = double(min_p) * w[0];
            uint32_t mp_kept = 1u;
            while (mp_kept < kept && w[mp_kept] >= floor_w) {
                ++mp_kept;
            }
            kept = mp_kept;
        }

        double sum_kept = 0.0;
        for (uint32_t j = 0u; j < kept; ++j) {
            sum_kept += w[j];
        }

        if (top_p > 0.0f && top_p < 1.0f) {
            const double base_total  = (top_k > 0u || min_p > 0.0f) ? sum_kept : z_full;
            const double cutoff_mass = double(top_p) * base_total;
            double acc = 0.0;
            uint32_t nuc = 0u;
            while (nuc < kept) {
                acc += w[nuc];
                ++nuc;
                if (acc >= cutoff_mass) break;
            }
            kept     = std::max(1u, nuc);
            sum_kept = acc;
        }

        const double inv_kept = (sum_kept > 0.0) ? (1.0 / sum_kept) : 0.0;
        for (uint32_t j = 0u; j < kept; ++j) {
            ids[j]   = cands[j].id;
            probs[j] = float(w[j] * inv_kept);
        }
        count         = kept;
        residual_mass = float(std::clamp((z_full - sum_kept) / z_full, 0.0, 1.0));
    }
};

static_assert(sizeof(TopKLogits64::ids) + sizeof(TopKLogits64::probs) == 512u,
              "TopKLogits64 ids+probs compact payload must be exactly 512 bytes");
static_assert(std::is_trivially_copyable_v<TopKLogits64>,
              "TopKLogits64 must be trivially copyable for PCIe DMA / Q2Queue transfer");

// Free-function convenience wrappers returning a populated TopKLogits64.
static inline TopKLogits64 extract_top64_from_bf16(const uint16_t *logits_bf16,
                                                   uint32_t vocab,
                                                   float temperature = 1.0f,
                                                   float top_p = 1.0f,
                                                   uint32_t top_k = 0u,
                                                   float min_p = 0.0f) noexcept {
    TopKLogits64 out;
    out.extract_top64_from_bf16(logits_bf16, vocab, temperature, top_p, top_k, min_p);
    return out;
}

static inline TopKLogits64 extract_top64_from_f32(const float *logits_f32,
                                                  uint32_t vocab,
                                                  float temperature = 1.0f,
                                                  float top_p = 1.0f,
                                                  uint32_t top_k = 0u,
                                                  float min_p = 0.0f) noexcept {
    TopKLogits64 out;
    out.extract_top64_from_f32(logits_f32, vocab, temperature, top_p, top_k, min_p);
    return out;
}

// =============================================================================
// 2. LeviathanVerifier: Lossless T > 0 Speculative Rejection Sampling
// =============================================================================
struct SpecVerifyResult {
    uint32_t n_accepted_drafts = 0u; // Accepted draft tokens (excluding final bonus/correction token)
    uint32_t n_emitted         = 0u; // Total emitted tokens (= n_accepted_drafts + 1)
    uint32_t tokens[SpecTree::kMaxNodes + 1u]{};
    uint32_t kept_nodes[SpecTree::kMaxNodes]{}; // Sequential KV compaction indices (starts at 0)
    uint32_t n_kept_nodes      = 0u;
};

class LeviathanVerifier {
public:
    using VerifyResult = SpecVerifyResult;

    // Exact double-precision draw from a dense probability vector p[0..vocab-1].
    static inline uint32_t sample_dense(const float *p, uint32_t vocab, uint64_t &rng) noexcept {
        if (vocab == 0u || p == nullptr) return 0u;
        double total = 0.0;
        for (uint32_t x = 0u; x < vocab; ++x) {
            if (p[x] > 0.0f) total += double(p[x]);
        }
        if (total <= 0.0) return 0u;
        double target = spec_uniform_f64(rng) * total;
        uint32_t last_pos = 0u;
        for (uint32_t x = 0u; x < vocab; ++x) {
            if (p[x] <= 0.0f) continue;
            last_pos = x;
            target -= double(p[x]);
            if (target < 0.0) return x;
        }
        return last_pos;
    }

    // Zero-allocation exact draw from normalized residual r(x) = max(0, p(x) - q(x)) / Z_r.
    static inline uint32_t sample_residual_dense(const float *p,
                                                 const float *q,
                                                 uint32_t vocab,
                                                 uint64_t &rng) noexcept {
        if (vocab == 0u || p == nullptr) return 0u;
        if (q == nullptr) return sample_dense(p, vocab, rng);

        double z_r = 0.0;
        for (uint32_t x = 0u; x < vocab; ++x) {
            const double diff = double(p[x]) - double(q[x]);
            if (diff > 0.0) z_r += diff;
        }
        if (z_r <= 1e-30) {
            return sample_dense(p, vocab, rng);
        }

        double target = spec_uniform_f64(rng) * z_r;
        uint32_t last_pos = 0u;
        for (uint32_t x = 0u; x < vocab; ++x) {
            const double diff = double(p[x]) - double(q[x]);
            if (diff <= 0.0) continue;
            last_pos = x;
            target -= diff;
            if (target < 0.0) return x;
        }
        return last_pos;
    }

    // Zero-allocation exact draw from TopKLogits64 normalized residual r(x) = max(0, p(x) - q(x)) / Z_r.
    static inline uint32_t sample_residual_top64(const TopKLogits64 &p,
                                                 const TopKLogits64 &q,
                                                 uint64_t &rng) noexcept {
        if (p.count == 0u) return 0u;
        double diff[TopKLogits64::kMaxK];
        double z_r = 0.0;
        for (uint32_t j = 0u; j < p.count; ++j) {
            const double d = double(p.probs[j]) - double(q.prob_of(p.ids[j]));
            diff[j] = (d > 0.0) ? d : 0.0;
            z_r += diff[j];
        }
        if (z_r <= 1e-30) {
            return p.sample(rng);
        }

        double target = spec_uniform_f64(rng) * z_r;
        uint32_t last_pos = p.ids[0];
        for (uint32_t j = 0u; j < p.count; ++j) {
            if (diff[j] <= 0.0) continue;
            last_pos = p.ids[j];
            target -= diff[j];
            if (target < 0.0) return p.ids[j];
        }
        return last_pos;
    }

    // Chain Leviathan lossless verification on dense probability vectors:
    //   p[0..n_draft]     : target distributions (n_draft + 1 pointers, each length `vocab`)
    //   q[0..n_draft - 1] : draft distributions (n_draft pointers, each length `vocab`)
    //   d[0..n_draft - 1] : drafted token IDs
    static inline VerifyResult verify_chain_dense(const float *const *p,
                                                  const float *const *q,
                                                  uint32_t vocab,
                                                  const uint32_t *d,
                                                  uint32_t n_draft,
                                                  uint64_t &rng) noexcept {
        VerifyResult res;
        if (p == nullptr || vocab == 0u) return res;
        const uint32_t max_d = std::min(n_draft, SpecTree::kMaxNodes);

        res.kept_nodes[0] = 0u;
        res.n_kept_nodes  = 1u;

        for (uint32_t i = 0u; i < max_d; ++i) {
            const uint32_t tok = d[i];
            const double pi = (tok < vocab) ? double(p[i][tok]) : 0.0;
            const double qi = (tok < vocab) ? double(q[i][tok]) : 0.0;
            const double alpha = std::min(1.0, pi / std::max(qi, 1e-30));
            const double u = spec_uniform_f64(rng);

            if (u < alpha) {
                res.tokens[res.n_emitted++] = tok;
                ++res.n_accepted_drafts;
                if (res.n_kept_nodes < SpecTree::kMaxNodes) {
                    res.kept_nodes[res.n_kept_nodes++] = i + 1u;
                }
            } else {
                res.tokens[res.n_emitted++] = sample_residual_dense(p[i], q[i], vocab, rng);
                return res;
            }
        }

        // All `max_d` drafts accepted -> draw exact bonus token from p[max_d].
        res.tokens[res.n_emitted++] = sample_dense(p[max_d], vocab, rng);
        return res;
    }

    // Chain Leviathan lossless verification on contiguous dense buffers p[(n_draft+1)*vocab], q[n_draft*vocab].
    static inline VerifyResult verify_chain_dense_flat(const float *p_flat,
                                                       const float *q_flat,
                                                       uint32_t vocab,
                                                       const uint32_t *d,
                                                       uint32_t n_draft,
                                                       uint64_t &rng) noexcept {
        const uint32_t max_d = std::min(n_draft, SpecTree::kMaxNodes);
        const float *p_ptrs[SpecTree::kMaxNodes + 1u];
        const float *q_ptrs[SpecTree::kMaxNodes];
        for (uint32_t i = 0u; i <= max_d; ++i) p_ptrs[i] = p_flat + size_t(i) * vocab;
        for (uint32_t i = 0u; i < max_d; ++i)  q_ptrs[i] = q_flat + size_t(i) * vocab;
        return verify_chain_dense(p_ptrs, q_ptrs, vocab, d, max_d, rng);
    }

    // Chain Leviathan lossless verification on compact TopKLogits64 distributions:
    //   p[0..n_draft]     : target TopKLogits64 distributions (n_draft + 1 entries)
    //   q[0..n_draft - 1] : draft TopKLogits64 distributions (n_draft entries)
    //   d[0..n_draft - 1] : drafted token IDs
    static inline VerifyResult verify_chain_top64(const TopKLogits64 *p,
                                                  const TopKLogits64 *q,
                                                  const uint32_t *d,
                                                  uint32_t n_draft,
                                                  uint64_t &rng) noexcept {
        VerifyResult res;
        if (p == nullptr) return res;
        const uint32_t max_d = std::min(n_draft, SpecTree::kMaxNodes);

        res.kept_nodes[0] = 0u;
        res.n_kept_nodes  = 1u;

        for (uint32_t i = 0u; i < max_d; ++i) {
            const uint32_t tok = d[i];
            const double pi = double(p[i].prob_of(tok));
            const double qi = double(q[i].prob_of(tok));
            const double alpha = std::min(1.0, pi / std::max(qi, 1e-30));
            const double u = spec_uniform_f64(rng);

            if (u < alpha) {
                res.tokens[res.n_emitted++] = tok;
                ++res.n_accepted_drafts;
                if (res.n_kept_nodes < SpecTree::kMaxNodes) {
                    res.kept_nodes[res.n_kept_nodes++] = i + 1u;
                }
            } else {
                res.tokens[res.n_emitted++] = sample_residual_top64(p[i], q[i], rng);
                return res;
            }
        }

        // All `max_d` drafts accepted -> draw exact bonus token from p[max_d].
        res.tokens[res.n_emitted++] = p[max_d].sample(rng);
        return res;
    }

    // Tree-aware lossless Leviathan verification on a SpecTree (exact multi-child residual walk):
    //   - `target_p[0..tree.n_nodes-1]`: target TopKLogits64 distribution at each tree node.
    //   - `draft_q_per_node`:
    //       * If non-null: `draft_q_per_node[u]` is the drafter's next-token distribution at node `u`,
    //         and siblings under `u` were sampled sequentially without replacement from `draft_q_per_node[u]`.
    //       * If nullptr: deterministic candidate tree (e.g., top-1 spine + top-2 comb teeth), where each
    //         child `v` acts as a point-mass proposal accepted with probability `p_cur(tok_v)` and removed
    //         from `p_cur` upon rejection.
    // Both modes preserve the exact target marginal & joint distribution at every depth!
    static inline VerifyResult verify_tree_leviathan(const SpecTree &tree,
                                                     const TopKLogits64 *target_p,
                                                     const TopKLogits64 *draft_q_per_node,
                                                     uint64_t &rng) noexcept {
        VerifyResult res;
        if (tree.n_nodes == 0u || target_p == nullptr) return res;

        res.kept_nodes[0] = 0u;
        res.n_kept_nodes  = 1u;
        uint32_t u = 0u;

        for (uint32_t step = 0u; step < SpecTree::kMaxNodes; ++step) {
            const TopKLogits64 &pu = target_p[u];
            const uint32_t K = pu.count;
            if (K == 0u) {
                res.tokens[res.n_emitted++] = 0u;
                return res;
            }

            // Initialize residual target distribution p_cur from target_p[u].
            double p_cur[TopKLogits64::kMaxK];
            double p_sum = 0.0;
            for (uint32_t j = 0u; j < K; ++j) {
                p_cur[j] = (pu.probs[j] > 0.0f) ? double(pu.probs[j]) : 0.0;
                p_sum += p_cur[j];
            }
            if (p_sum > 0.0) {
                const double inv_p = 1.0 / p_sum;
                for (uint32_t j = 0u; j < K; ++j) p_cur[j] *= inv_p;
            }

            uint32_t children[SpecTree::kMaxNodes];
            const uint32_t nc = tree.children_of(u, children);

            uint32_t prev_sibs[SpecTree::kMaxNodes];
            uint32_t n_prev = 0u;
            double q_excl_mass = 0.0;
            bool advanced = false;

            for (uint32_t c = 0u; c < nc; ++c) {
                const uint32_t v = children[c];
                if (tree.tokens[v] < 0) continue;
                const uint32_t d = uint32_t(tree.tokens[v]);

                bool dup_sib = false;
                for (uint32_t s = 0u; s < n_prev; ++s) {
                    if (prev_sibs[s] == d) {
                        dup_sib = true;
                        break;
                    }
                }
                if (dup_sib) continue;

                double p_d = 0.0;
                for (uint32_t j = 0u; j < K; ++j) {
                    if (pu.ids[j] == d) {
                        p_d = p_cur[j];
                        break;
                    }
                }

                const bool use_point_mass = (draft_q_per_node == nullptr);
                double q_rem = 1.0 - q_excl_mass;
                double q_raw = 0.0;
                double q_d   = 1.0;
                bool degenerate_q = use_point_mass;

                if (!use_point_mass) {
                    q_raw = double(draft_q_per_node[u].prob_of(d));
                    if (q_rem > 1e-12 && q_raw > 0.0) {
                        q_d = q_raw / q_rem;
                    } else {
                        degenerate_q = true;
                        q_d = 1.0;
                    }
                }

                const double alpha = std::min(1.0, p_d / std::max(q_d, 1e-30));
                const double u_rand = spec_uniform_f64(rng);

                if (u_rand < alpha) {
                    res.tokens[res.n_emitted++] = d;
                    ++res.n_accepted_drafts;
                    if (res.n_kept_nodes < SpecTree::kMaxNodes) {
                        res.kept_nodes[res.n_kept_nodes++] = v;
                    }
                    u = v;
                    advanced = true;
                    break;
                }

                // Rejected child `v`: update p_cur <- normalize(max(0, p_cur - q_v)).
                double z_r = 0.0;
                if (degenerate_q) {
                    for (uint32_t j = 0u; j < K; ++j) {
                        if (pu.ids[j] == d) p_cur[j] = 0.0;
                        z_r += p_cur[j];
                    }
                } else {
                    const TopKLogits64 &qu = draft_q_per_node[u];
                    const double inv_qrem = 1.0 / q_rem;
                    for (uint32_t j = 0u; j < K; ++j) {
                        const uint32_t tok_j = pu.ids[j];
                        bool excluded = false;
                        for (uint32_t s = 0u; s < n_prev; ++s) {
                            if (prev_sibs[s] == tok_j) {
                                excluded = true;
                                break;
                            }
                        }
                        const double q_xj = excluded ? 0.0 : (double(qu.prob_of(tok_j)) * inv_qrem);
                        const double diff = p_cur[j] - q_xj;
                        p_cur[j] = (diff > 0.0) ? diff : 0.0;
                        z_r += p_cur[j];
                    }
                }

                prev_sibs[n_prev++] = d;
                if (!use_point_mass) {
                    q_excl_mass += q_raw;
                }

                if (z_r > 1e-30) {
                    const double inv_zr = 1.0 / z_r;
                    for (uint32_t j = 0u; j < K; ++j) p_cur[j] *= inv_zr;
                } else {
                    // Numerical boundary guard (p_cur == q_v): reset and sample directly from pu.
                    for (uint32_t j = 0u; j < K; ++j) {
                        p_cur[j] = (pu.probs[j] > 0.0f) ? double(pu.probs[j]) : 0.0;
                    }
                    break;
                }
            }

            if (!advanced) {
                // Draw bonus (leaf) or exact residual correction token from p_cur.
                double total = 0.0;
                for (uint32_t j = 0u; j < K; ++j) total += p_cur[j];
                uint32_t picked = pu.ids[0];
                if (total > 0.0) {
                    double target = spec_uniform_f64(rng) * total;
                    for (uint32_t j = 0u; j < K; ++j) {
                        if (p_cur[j] <= 0.0) continue;
                        picked = pu.ids[j];
                        target -= p_cur[j];
                        if (target < 0.0) break;
                    }
                }
                res.tokens[res.n_emitted++] = picked;
                return res;
            }
        }
        return res;
    }

    // Convenience overload writing accepted tokens & KV compaction node indices to std::vector.
    static inline uint32_t verify_tree_leviathan(const SpecTree &tree,
                                                 const TopKLogits64 *target_p,
                                                 const TopKLogits64 *draft_q_per_node,
                                                 uint64_t &rng,
                                                 std::vector<int32_t> &accepted_tokens,
                                                 std::vector<uint32_t> &kept_node_indices) {
        const VerifyResult res = verify_tree_leviathan(tree, target_p, draft_q_per_node, rng);
        accepted_tokens.clear();
        kept_node_indices.clear();
        accepted_tokens.reserve(res.n_emitted);
        kept_node_indices.reserve(res.n_kept_nodes);
        for (uint32_t i = 0u; i < res.n_emitted; ++i) {
            accepted_tokens.push_back(int32_t(res.tokens[i]));
        }
        for (uint32_t i = 0u; i < res.n_kept_nodes; ++i) {
            kept_node_indices.push_back(res.kept_nodes[i]);
        }
        return res.n_emitted;
    }
};

// =============================================================================
// 3. GumbelMaxVerifier: Shared-Gumbel-Max Lossless Coupled Verification
// =============================================================================
class GumbelMaxVerifier {
public:
    using VerifyResult = SpecVerifyResult;

    // Exact deterministic Gumbel(0, 1) noise g(pos, tok) = -log(-log(u)) via SplitMix64 hash.
    static inline double gumbel_noise(uint64_t seed, uint64_t pos, uint32_t tok) noexcept {
        return spec_gumbel_noise(seed, pos, tok);
    }

    // Exact Gumbel-Max draw from FP32 logits: argmax_k (logits[k] / temperature + g(seed, pos, k)).
    static inline uint32_t sample_gumbel_max(const float *logits,
                                             uint32_t V,
                                             float temperature,
                                             uint64_t seed,
                                             uint64_t pos) noexcept {
        if (V == 0u || logits == nullptr) return 0u;
        if (temperature <= 1e-6f) {
            float best_val = 0.0f;
            return argmax_f32_avx512(logits, V, best_val);
        }
        const double inv_temp = 1.0 / double(temperature);
        double best_score = -std::numeric_limits<double>::infinity();
        uint32_t best_tok = 0u;
        for (uint32_t tok = 0u; tok < V; ++tok) {
            const float lv = logits[tok];
            if (!std::isfinite(lv)) continue;
            const double score = double(lv) * inv_temp + gumbel_noise(seed, pos, tok);
            if (score > best_score) {
                best_score = score;
                best_tok   = tok;
            }
        }
        return best_tok;
    }

    // Exact Gumbel-Max draw from BF16 logits.
    static inline uint32_t sample_gumbel_max_bf16(const uint16_t *logits_bf16,
                                                  uint32_t V,
                                                  float temperature,
                                                  uint64_t seed,
                                                  uint64_t pos) noexcept {
        if (V == 0u || logits_bf16 == nullptr) return 0u;
        if (temperature <= 1e-6f) {
            float best_val = 0.0f;
            return argmax_bf16_avx512(logits_bf16, V, best_val);
        }
        const double inv_temp = 1.0 / double(temperature);
        double best_score = -std::numeric_limits<double>::infinity();
        uint32_t best_tok = 0u;
        for (uint32_t tok = 0u; tok < V; ++tok) {
            const float lv = bf16_to_f32_scalar(logits_bf16[tok]);
            if (!std::isfinite(lv)) continue;
            const double score = double(lv) * inv_temp + gumbel_noise(seed, pos, tok);
            if (score > best_score) {
                best_score = score;
                best_tok   = tok;
            }
        }
        return best_tok;
    }

    // Exact Gumbel-Max draw over compact TopKLogits64: argmax_j (log(probs[j]) + g(seed, pos, ids[j])).
    static inline uint32_t sample_gumbel_max_top64(const TopKLogits64 &dist,
                                                   uint64_t seed,
                                                   uint64_t pos) noexcept {
        if (dist.count == 0u) return 0u;
        if (dist.count == 1u) return dist.ids[0];
        double best_score = -std::numeric_limits<double>::infinity();
        uint32_t best_tok = dist.ids[0];
        for (uint32_t j = 0u; j < dist.count; ++j) {
            if (dist.probs[j] <= 0.0f) continue;
            const uint32_t tok = dist.ids[j];
            const double score = std::log(double(dist.probs[j])) + gumbel_noise(seed, pos, tok);
            if (score > best_score) {
                best_score = score;
                best_tok   = tok;
            }
        }
        return best_tok;
    }

    // Coupled lossless chain verification:
    //   Drafter produced `draft_tokens[i] = sample_gumbel_max(draft_logits[i], V, T, seed, base_pos + i)`.
    //   Target evaluates `sample_gumbel_max(target_logits[i], V, T, seed, base_pos + i)` using the
    //   EXACT same shared Gumbel field and accepts the matching prefix + target correction/bonus token.
    //   Emitted sequence is bit-identical to non-speculative target Gumbel-Max sampling!
    static inline VerifyResult verify_chain_gumbel(const float *const *target_logits,
                                                   uint32_t V,
                                                   float temperature,
                                                   const uint32_t *draft_tokens,
                                                   uint32_t n_draft,
                                                   uint64_t seed,
                                                   uint64_t base_pos) noexcept {
        VerifyResult res;
        if (target_logits == nullptr || V == 0u) return res;
        const uint32_t max_d = std::min(n_draft, SpecTree::kMaxNodes);

        res.kept_nodes[0] = 0u;
        res.n_kept_nodes  = 1u;

        for (uint32_t i = 0u; i < max_d; ++i) {
            const uint32_t t_tok = sample_gumbel_max(target_logits[i], V, temperature, seed, base_pos + i);
            res.tokens[res.n_emitted++] = t_tok;
            if (t_tok == draft_tokens[i]) {
                ++res.n_accepted_drafts;
                if (res.n_kept_nodes < SpecTree::kMaxNodes) {
                    res.kept_nodes[res.n_kept_nodes++] = i + 1u;
                }
            } else {
                return res;
            }
        }

        // All drafts matched -> emit coupled bonus token at position `base_pos + max_d`.
        res.tokens[res.n_emitted++] =
            sample_gumbel_max(target_logits[max_d], V, temperature, seed, base_pos + max_d);
        return res;
    }

    // Coupled lossless chain verification on compact TopKLogits64 target distributions.
    static inline VerifyResult verify_chain_gumbel_top64(const TopKLogits64 *target_dist,
                                                         const uint32_t *draft_tokens,
                                                         uint32_t n_draft,
                                                         uint64_t seed,
                                                         uint64_t base_pos) noexcept {
        VerifyResult res;
        if (target_dist == nullptr) return res;
        const uint32_t max_d = std::min(n_draft, SpecTree::kMaxNodes);

        res.kept_nodes[0] = 0u;
        res.n_kept_nodes  = 1u;

        for (uint32_t i = 0u; i < max_d; ++i) {
            const uint32_t t_tok = sample_gumbel_max_top64(target_dist[i], seed, base_pos + i);
            res.tokens[res.n_emitted++] = t_tok;
            if (t_tok == draft_tokens[i]) {
                ++res.n_accepted_drafts;
                if (res.n_kept_nodes < SpecTree::kMaxNodes) {
                    res.kept_nodes[res.n_kept_nodes++] = i + 1u;
                }
            } else {
                return res;
            }
        }

        res.tokens[res.n_emitted++] = sample_gumbel_max_top64(target_dist[max_d], seed, base_pos + max_d);
        return res;
    }

    // Coupled lossless SpecTree verification via Shared-Gumbel-Max:
    //   Computes target coupled argmax at each node `u` using `pos = base_pos + tree.depth[u]`,
    //   then walks down `tree` accepting matching spine OR comb-tooth children identically to
    //   `SpecTree::accept_tree_greedy`, yielding the exact target softmax distribution!
    static inline VerifyResult verify_tree_gumbel(const SpecTree &tree,
                                                  const float *const *target_logits,
                                                  uint32_t V,
                                                  float temperature,
                                                  uint64_t seed,
                                                  uint64_t base_pos) noexcept {
        VerifyResult res;
        if (tree.n_nodes == 0u || target_logits == nullptr || V == 0u) return res;

        res.kept_nodes[0] = 0u;
        res.n_kept_nodes  = 1u;
        uint32_t u = 0u;

        for (uint32_t step = 0u; step < SpecTree::kMaxNodes; ++step) {
            const uint32_t pred =
                sample_gumbel_max(target_logits[u], V, temperature, seed, base_pos + tree.depth[u]);
            res.tokens[res.n_emitted++] = pred;

            int32_t matched = -1;
            for (uint32_t v = 1u; v < tree.n_nodes; ++v) {
                if (tree.parent[v] == int8_t(u) && tree.tokens[v] >= 0 && uint32_t(tree.tokens[v]) == pred) {
                    matched = int32_t(v);
                    break;
                }
            }
            if (matched >= 0) {
                ++res.n_accepted_drafts;
                const uint32_t next_u = uint32_t(matched);
                if (res.n_kept_nodes < SpecTree::kMaxNodes) {
                    res.kept_nodes[res.n_kept_nodes++] = next_u;
                }
                u = next_u;
            } else {
                break;
            }
        }
        return res;
    }

    // Coupled lossless SpecTree verification over compact TopKLogits64 target distributions.
    static inline VerifyResult verify_tree_gumbel_top64(const SpecTree &tree,
                                                        const TopKLogits64 *target_dist,
                                                        uint64_t seed,
                                                        uint64_t base_pos) noexcept {
        VerifyResult res;
        if (tree.n_nodes == 0u || target_dist == nullptr) return res;

        res.kept_nodes[0] = 0u;
        res.n_kept_nodes  = 1u;
        uint32_t u = 0u;

        for (uint32_t step = 0u; step < SpecTree::kMaxNodes; ++step) {
            const uint32_t pred = sample_gumbel_max_top64(target_dist[u], seed, base_pos + tree.depth[u]);
            res.tokens[res.n_emitted++] = pred;

            int32_t matched = -1;
            for (uint32_t v = 1u; v < tree.n_nodes; ++v) {
                if (tree.parent[v] == int8_t(u) && tree.tokens[v] >= 0 && uint32_t(tree.tokens[v]) == pred) {
                    matched = int32_t(v);
                    break;
                }
            }
            if (matched >= 0) {
                ++res.n_accepted_drafts;
                const uint32_t next_u = uint32_t(matched);
                if (res.n_kept_nodes < SpecTree::kMaxNodes) {
                    res.kept_nodes[res.n_kept_nodes++] = next_u;
                }
                u = next_u;
            } else {
                break;
            }
        }
        return res;
    }
};

} // namespace moduqb2
