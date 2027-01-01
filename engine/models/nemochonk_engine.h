// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Full E2E Engine for NemoChonk-Nano-95B-A7B-Preview (40L hybrid: 32 GDP Householder-3 + 8 Sparse NoPE MQA,
// 3-stream Wide Residual, 4 Dense Squared-ReLU FFN + 28 Latent MoE 512E top-10 + 1 Shared, 8 Attention-only layers).
// 100% exact forward math matching ggml-org/llama.cpp nemochonk.cpp + ggml ops.cpp:
//   - 3-stream Wide Residual (hc_*_read + RMSNorm, hc_*_mix + hc_*_write; MoE shortcut read BEFORE attn write)
//   - GDP Householder-3 (k_conv=4 causal depthwise conv1d + SiLU, L2-norm Q/K, compact 64x128 register-resident state,
//     exp(g0) decay on step 0, 3 rank-1 Householder updates, read on step 2 scaled by 1/sqrt(128), SiLU gate + per-head RMSNorm)
//   - Sparse NoPE MQA (16Q / 1KV, HD=256, 1/sqrt(256) scale, 4-head HD=128 LayerNorm Lightning Indexer top-2048)
//   - 100% GDDR6-resident 4x Blackhole TP=4 dense (BFP8_b) + 14,336 routed experts (single_up=true, BH_MOE_FLAG_ACT_RELU2)
//   - Native B = 1..16 Multi-Sequence Continuous Batching + single-sequence chunked prefill + streaming generate()
#pragma once

#include "cpu_lane.h"
#include "cpu_simd.h"
#include "gguf.h"
#include "lossless_verify.h"
#include "sampling.h"
#include "tp4_pool.h"

#include <omp.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace moduqb2 {

struct NemoChonkOptions {
    std::string pack_path;       // GGUF file path OR directory containing *nemochonk*.gguf
    std::string cache_dir;       // Optional persistent NVMe TP=4 weight cache dir
    uint32_t dense_fmt = BH_FMT_BFP8;
    uint32_t exp_fmt   = BH_FMT_BFP4;
    bool     gsq_opt   = false;
    uint32_t max_ctx   = 32768u;
    bool     profile   = false;
};

class NemoChonkTp4Engine {
public:
    static constexpr uint32_t kLayers        = 40u;
    static constexpr uint32_t kDim           = 3072u;
    static constexpr uint32_t kStreams       = 3u;
    static constexpr uint32_t kVocab         = 262144u;
    static constexpr uint32_t kVocabChip     = kVocab / kChips; // 65536

    // GDP Householder-3 recurrent layer dimensions (32 layers)
    static constexpr uint32_t kGdpLayers     = 32u;
    static constexpr uint32_t kGdpHeads      = 24u;
    static constexpr uint32_t kGdpDState     = 128u;
    static constexpr uint32_t kGdpVHead      = 64u;
    static constexpr uint32_t kGdpDInner     = kGdpHeads * kGdpVHead;   // 1536
    static constexpr uint32_t kGdpSteps      = 3u;
    static constexpr uint32_t kGdpConvK      = 4u;
    static constexpr uint32_t kGdpQDim       = kGdpHeads * kGdpDState;  // 3072
    static constexpr uint32_t kGdpKDim       = kGdpQDim * kGdpSteps;    // 9216
    static constexpr uint32_t kGdpVDim       = kGdpDInner * kGdpSteps;  // 4608
    static constexpr uint32_t kGdpChannels   = kGdpQDim + kGdpKDim + kGdpVDim; // 16896
    static constexpr uint32_t kGdpQkvgChip   = (kGdpChannels + kGdpDInner) / kChips; // 4608

    // Sparse NoPE MQA + 4-head Lightning Indexer dimensions (8 layers)
    static constexpr uint32_t kMqaLayers     = 8u;
    static constexpr uint32_t kMqaHeads      = 16u;
    static constexpr uint32_t kMqaKvHeads    = 1u;
    static constexpr uint32_t kMqaHeadDim    = 256u;
    static constexpr uint32_t kMqaQDim       = kMqaHeads * kMqaHeadDim; // 4096
    static constexpr uint32_t kMqaQkvChip    = (kMqaQDim + 2u * kMqaHeadDim) / kChips; // 1152
    static constexpr uint32_t kIdxHeads      = 4u;
    static constexpr uint32_t kIdxDim        = 128u;
    static constexpr uint32_t kIdxTopK       = 2048u;

    // FFN & Latent MoE dimensions
    static constexpr uint32_t kDenseInter    = 12288u;
    static constexpr uint32_t kDenseInterChip = kDenseInter / kChips;   // 3072
    static constexpr uint32_t kMoELatent     = 768u;
    static constexpr uint32_t kExperts       = 512u;
    static constexpr uint32_t kTopK          = 10u;
    static constexpr uint32_t kExpInter      = 4096u;
    static constexpr uint32_t kExpInterChip  = kExpInter / kChips;      // 1024
    static constexpr uint32_t kRtrLdnChip    = (kExperts + kMoELatent) / kChips; // 320
    static constexpr float    kReluClamp     = 16.0f;

    static constexpr uint32_t kMaxBatchSlots = 16u;

    struct GenStats {
        std::vector<int32_t> generated;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        uint32_t reused_tokens = 0u;
        bool hit_eos = false;
    };

    struct BatchBenchResult {
        uint32_t B = 0u;
        uint32_t total_gen_tokens = 0u;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        double agg_tok_s = 0.0;
        double user_tok_s = 0.0;
        std::vector<std::vector<int32_t>> generated;
    };

    struct ProfileStats {
        double bh_dense_ms = 0.0, bh_moe_ms = 0.0, bh_head_ms = 0.0;
        double cpu_attn_ms = 0.0, cpu_misc_ms = 0.0, total_ms = 0.0;
        uint32_t rounds = 0u, tokens = 0u;
        void reset() { *this = ProfileStats{}; }
        void print(const char *tag) const {
            if (!rounds) return;
            const double inv = 1.0 / double(rounds);
            const double tps = total_ms > 0.0 ? (1000.0 * double(tokens) / total_ms) : 0.0;
            std::fprintf(stderr,
                         "[nemochonk-prof] %s: rnd=%u tok=%u | total=%.2f ms/rnd (%.1f tok/s) | "
                         "bh_dense=%.2f bh_moe=%.2f bh_head=%.2f cpu_attn=%.2f cpu_misc=%.2f ms/rnd\n",
                         tag, rounds, tokens, total_ms * inv, tps,
                         bh_dense_ms * inv, bh_moe_ms * inv, bh_head_ms * inv,
                         cpu_attn_ms * inv, cpu_misc_ms * inv);
        }
    };

    NemoChonkTp4Engine() = default;
    ~NemoChonkTp4Engine() { close(); }

    void close() { tp4_.close(); }
    uint32_t max_ctx() const { return opt_.max_ctx; }
    int32_t eos_token() const { return int32_t(eos_); }
    ProfileStats &prof() { return prof_; }

    // -------------------------------------------------------------------------
    // Public Static Exact Math Primitives (shared between engine & unit tests)
    // -------------------------------------------------------------------------

    // 3-stream Wide Residual read: sum[d] = sum_s read_w[s] * streams[s][d], then RMSNorm(sum, norm_w, rms_eps).
    // `streams` layout is [3][dim] contiguous per stream.
    static void wide_res_read(const float *streams, const float *read_w, const float *norm_w,
                              float *out, uint32_t dim, float rms_eps) {
        const float *s0 = streams;
        const float *s1 = streams + dim;
        const float *s2 = streams + 2u * dim;
        const float w0 = read_w[0], w1 = read_w[1], w2 = read_w[2];
        uint32_t d = 0u;
        float ss = 0.0f;
#if defined(__AVX512F__)
        const __m512 vw0 = _mm512_set1_ps(w0);
        const __m512 vw1 = _mm512_set1_ps(w1);
        const __m512 vw2 = _mm512_set1_ps(w2);
        __m512 vss = _mm512_setzero_ps();
        for (; d + 16u <= dim; d += 16u) {
            __m512 v = _mm512_fmadd_ps(vw2, _mm512_loadu_ps(s2 + d),
                       _mm512_fmadd_ps(vw1, _mm512_loadu_ps(s1 + d),
                                       _mm512_mul_ps(vw0, _mm512_loadu_ps(s0 + d))));
            _mm512_storeu_ps(out + d, v);
            vss = _mm512_fmadd_ps(v, v, vss);
        }
        ss = _mm512_reduce_add_ps(vss);
#endif
        for (; d < dim; ++d) {
            const float v = w0 * s0[d] + w1 * s1[d] + w2 * s2[d];
            out[d] = v;
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(ss / float(dim) + rms_eps);
        uint32_t i = 0u;
#if defined(__AVX512F__)
        const __m512 vinv = _mm512_set1_ps(inv);
        for (; i + 16u <= dim; i += 16u) {
            __m512 vx = _mm512_loadu_ps(out + i);
            __m512 vw = _mm512_loadu_ps(norm_w + i);
            _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vw));
        }
#endif
        for (; i < dim; ++i) {
            out[i] = out[i] * inv * norm_w[i];
        }
    }

    // 3-stream Wide Residual write: new_s[dst][d] = sum_src mix[dst*3 + src] * old_s[src][d] + write_w[dst] * update[d].
    // Matches ggml_add(ggml_mul_mat(mix, streams), ggml_mul_mat(reshape(write_w, 1, 3), reshape(update, 1, dim))).
    static void wide_res_write(float *streams, const float *mix_3x3, const float *write_w,
                               const float *update, uint32_t dim) {
        float *s0 = streams;
        float *s1 = streams + dim;
        float *s2 = streams + 2u * dim;
        const float m00 = mix_3x3[0], m01 = mix_3x3[1], m02 = mix_3x3[2];
        const float m10 = mix_3x3[3], m11 = mix_3x3[4], m12 = mix_3x3[5];
        const float m20 = mix_3x3[6], m21 = mix_3x3[7], m22 = mix_3x3[8];
        const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
        uint32_t d = 0u;
#if defined(__AVX512F__)
        const __m512 vm00 = _mm512_set1_ps(m00), vm01 = _mm512_set1_ps(m01), vm02 = _mm512_set1_ps(m02);
        const __m512 vm10 = _mm512_set1_ps(m10), vm11 = _mm512_set1_ps(m11), vm12 = _mm512_set1_ps(m12);
        const __m512 vm20 = _mm512_set1_ps(m20), vm21 = _mm512_set1_ps(m21), vm22 = _mm512_set1_ps(m22);
        const __m512 vw0  = _mm512_set1_ps(w0),  vw1  = _mm512_set1_ps(w1),  vw2  = _mm512_set1_ps(w2);
        for (; d + 16u <= dim; d += 16u) {
            const __m512 o0 = _mm512_loadu_ps(s0 + d);
            const __m512 o1 = _mm512_loadu_ps(s1 + d);
            const __m512 o2 = _mm512_loadu_ps(s2 + d);
            const __m512 vu = _mm512_loadu_ps(update + d);
            const __m512 n0 = _mm512_fmadd_ps(vw0, vu, _mm512_fmadd_ps(vm02, o2, _mm512_fmadd_ps(vm01, o1, _mm512_mul_ps(vm00, o0))));
            const __m512 n1 = _mm512_fmadd_ps(vw1, vu, _mm512_fmadd_ps(vm12, o2, _mm512_fmadd_ps(vm11, o1, _mm512_mul_ps(vm10, o0))));
            const __m512 n2 = _mm512_fmadd_ps(vw2, vu, _mm512_fmadd_ps(vm22, o2, _mm512_fmadd_ps(vm21, o1, _mm512_mul_ps(vm20, o0))));
            _mm512_storeu_ps(s0 + d, n0);
            _mm512_storeu_ps(s1 + d, n1);
            _mm512_storeu_ps(s2 + d, n2);
        }
#endif
        for (; d < dim; ++d) {
            const float o0 = s0[d], o1 = s1[d], o2 = s2[d], u = update[d];
            s0[d] = m00 * o0 + m01 * o1 + m02 * o2 + w0 * u;
            s1[d] = m10 * o0 + m11 * o1 + m12 * o2 + w1 * u;
            s2[d] = m20 * o0 + m21 * o1 + m22 * o2 + w2 * u;
        }
    }

    // NemoChonk clamped Squared-ReLU: relu(clamp * tanh(x / clamp))^2.
    static inline float act_relu2_clamp16(float x, float clamp = kReluClamp) noexcept {
        if (x <= 0.0f) return 0.0f;
        const float r = (clamp > 0.0f) ? (clamp * std::tanh(x / clamp)) : x;
        return r * r;
    }

    // Standard LayerNorm with weight & bias (matching ggml_norm + mul + add).
    static void layer_norm_f32(const float *x, const float *w, const float *b,
                               float *out, uint32_t n, float eps) {
        float sum = 0.0f;
        uint32_t i = 0u;
#if defined(__AVX512F__)
        __m512 vs = _mm512_setzero_ps();
        for (; i + 16u <= n; i += 16u) vs = _mm512_add_ps(vs, _mm512_loadu_ps(x + i));
        sum = _mm512_reduce_add_ps(vs);
#endif
        for (; i < n; ++i) sum += x[i];
        const float mean = sum / float(n);

        float var = 0.0f;
        i = 0u;
#if defined(__AVX512F__)
        const __m512 vmean = _mm512_set1_ps(mean);
        __m512 vv = _mm512_setzero_ps();
        for (; i + 16u <= n; i += 16u) {
            const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(x + i), vmean);
            _mm512_storeu_ps(out + i, d);
            vv = _mm512_fmadd_ps(d, d, vv);
        }
        var = _mm512_reduce_add_ps(vv);
#endif
        for (; i < n; ++i) {
            const float d = x[i] - mean;
            out[i] = d;
            var += d * d;
        }
        const float inv = 1.0f / std::sqrt(var / float(n) + eps);
        i = 0u;
#if defined(__AVX512F__)
        const __m512 vinv = _mm512_set1_ps(inv);
        for (; i + 16u <= n; i += 16u) {
            __m512 y = _mm512_mul_ps(_mm512_loadu_ps(out + i), vinv);
            if (w) y = _mm512_mul_ps(y, _mm512_loadu_ps(w + i));
            if (b) y = _mm512_add_ps(y, _mm512_loadu_ps(b + i));
            _mm512_storeu_ps(out + i, y);
        }
#endif
        for (; i < n; ++i) {
            float y = out[i] * inv;
            if (w) y *= w[i];
            if (b) y += b[i];
            out[i] = y;
        }
    }

    // L2 norm matching ggml_compute_forward_l2_norm_f32: x /= max(sqrt(sum(x^2)), eps).
    static inline void l2_norm_inplace(float *x, uint32_t n, float eps = 1e-6f) {
        const float ss = sum_sq_f32_avx512(x, n);
        const float inv = 1.0f / std::max(std::sqrt(ss), eps);
        uint32_t i = 0u;
#if defined(__AVX512F__)
        const __m512 vinv = _mm512_set1_ps(inv);
        for (; i + 16u <= n; i += 16u) {
            _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv));
        }
#endif
        for (; i < n; ++i) x[i] *= inv;
    }

    // Causal 4-tap depthwise conv1d + SiLU (matching ggml_silu(ggml_ssm_conv(conv_state, ssm_conv1d))).
    // conv_hist[c*3 + 0..2] holds [x_{t-3}, x_{t-2}, x_{t-1}]; conv_w[c*4 + 0..3] holds kernel taps.
    static void gdp_conv_silu_step(const float *qkv, const float *conv_w, float *conv_hist,
                                   float *mixed_out, uint32_t n_ch) {
        for (uint32_t c = 0u; c < n_ch; ++c) {
            float *h = conv_hist + size_t(c) * 3u;
            const float *w = conv_w + size_t(c) * 4u;
            const float x0 = h[0], x1 = h[1], x2 = h[2], x3 = qkv[c];
            const float val = x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3];
            mixed_out[c] = val / (1.0f + std::exp(-val));
            h[0] = x1;
            h[1] = x2;
            h[2] = x3;
        }
    }

    // GDP decay scalar g0[h] = clamp(softplus(alpha[h] + dt_b[h]) * ssm_a[h], decay_min, 0) if decay_min < 0.
    static inline float gdp_decay_gate(float alpha_val, float dt_bias, float ssm_a, float decay_min) noexcept {
        float g = softplus_f32(alpha_val + dt_bias) * ssm_a;
        if (decay_min < 0.0f) g = std::clamp(g, decay_min, 0.0f);
        return g;
    }

    // Exact GDP Householder-3 recurrence for ONE head on compact S[64][128] state (rows 64..127 stay identically 0).
    // Exploits row independence across j=0..63 so each 128-float row stays resident in 8 ZMM registers across
    // decay(step 0) -> update 0 -> update 1 -> update 2 -> read(q) * (1/sqrt(128)) (8x less L1D traffic!).
    static void gdp_householder3_head_step(float *state_64x128,
                                           const float *q_128,
                                           const float *k0_128, const float *k1_128, const float *k2_128,
                                           const float *v0_64, const float *v1_64, const float *v2_64,
                                           float g0, float beta0, float beta1, float beta2,
                                           float *out_64) {
        const float decay = std::exp(g0);
        constexpr float kScale = 0.08838834764831844f; // 1.0f / sqrtf(128.0f)

#if defined(__AVX512F__)
        const __m512 vdec = _mm512_set1_ps(decay);
        const __m512 k0_0 = _mm512_loadu_ps(k0_128 +   0), k0_1 = _mm512_loadu_ps(k0_128 +  16);
        const __m512 k0_2 = _mm512_loadu_ps(k0_128 +  32), k0_3 = _mm512_loadu_ps(k0_128 +  48);
        const __m512 k0_4 = _mm512_loadu_ps(k0_128 +  64), k0_5 = _mm512_loadu_ps(k0_128 +  80);
        const __m512 k0_6 = _mm512_loadu_ps(k0_128 +  96), k0_7 = _mm512_loadu_ps(k0_128 + 112);

        const __m512 k1_0 = _mm512_loadu_ps(k1_128 +   0), k1_1 = _mm512_loadu_ps(k1_128 +  16);
        const __m512 k1_2 = _mm512_loadu_ps(k1_128 +  32), k1_3 = _mm512_loadu_ps(k1_128 +  48);
        const __m512 k1_4 = _mm512_loadu_ps(k1_128 +  64), k1_5 = _mm512_loadu_ps(k1_128 +  80);
        const __m512 k1_6 = _mm512_loadu_ps(k1_128 +  96), k1_7 = _mm512_loadu_ps(k1_128 + 112);

        const __m512 k2_0 = _mm512_loadu_ps(k2_128 +   0), k2_1 = _mm512_loadu_ps(k2_128 +  16);
        const __m512 k2_2 = _mm512_loadu_ps(k2_128 +  32), k2_3 = _mm512_loadu_ps(k2_128 +  48);
        const __m512 k2_4 = _mm512_loadu_ps(k2_128 +  64), k2_5 = _mm512_loadu_ps(k2_128 +  80);
        const __m512 k2_6 = _mm512_loadu_ps(k2_128 +  96), k2_7 = _mm512_loadu_ps(k2_128 + 112);

        const __m512 q_0 = _mm512_loadu_ps(q_128 +   0), q_1 = _mm512_loadu_ps(q_128 +  16);
        const __m512 q_2 = _mm512_loadu_ps(q_128 +  32), q_3 = _mm512_loadu_ps(q_128 +  48);
        const __m512 q_4 = _mm512_loadu_ps(q_128 +  64), q_5 = _mm512_loadu_ps(q_128 +  80);
        const __m512 q_6 = _mm512_loadu_ps(q_128 +  96), q_7 = _mm512_loadu_ps(q_128 + 112);

        auto dot8 = [](__m512 r0, __m512 r1, __m512 r2, __m512 r3,
                       __m512 r4, __m512 r5, __m512 r6, __m512 r7,
                       __m512 a0, __m512 a1, __m512 a2, __m512 a3,
                       __m512 a4, __m512 a5, __m512 a6, __m512 a7) noexcept -> float {
            __m512 s0 = _mm512_fmadd_ps(r4, a4, _mm512_mul_ps(r0, a0));
            __m512 s1 = _mm512_fmadd_ps(r5, a5, _mm512_mul_ps(r1, a1));
            __m512 s2 = _mm512_fmadd_ps(r6, a6, _mm512_mul_ps(r2, a2));
            __m512 s3 = _mm512_fmadd_ps(r7, a7, _mm512_mul_ps(r3, a3));
            return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
        };

        for (uint32_t j = 0u; j < kGdpVHead; ++j) {
            float *row = state_64x128 + size_t(j) * kGdpDState;
            // Load row j and apply step-0 decay exp(g0)
            __m512 r0 = _mm512_mul_ps(_mm512_loadu_ps(row +   0), vdec);
            __m512 r1 = _mm512_mul_ps(_mm512_loadu_ps(row +  16), vdec);
            __m512 r2 = _mm512_mul_ps(_mm512_loadu_ps(row +  32), vdec);
            __m512 r3 = _mm512_mul_ps(_mm512_loadu_ps(row +  48), vdec);
            __m512 r4 = _mm512_mul_ps(_mm512_loadu_ps(row +  64), vdec);
            __m512 r5 = _mm512_mul_ps(_mm512_loadu_ps(row +  80), vdec);
            __m512 r6 = _mm512_mul_ps(_mm512_loadu_ps(row +  96), vdec);
            __m512 r7 = _mm512_mul_ps(_mm512_loadu_ps(row + 112), vdec);

            // Step 0 Householder update
            {
                const float d0 = (v0_64[j] - dot8(r0, r1, r2, r3, r4, r5, r6, r7,
                                                  k0_0, k0_1, k0_2, k0_3, k0_4, k0_5, k0_6, k0_7)) * beta0;
                const __m512 vd = _mm512_set1_ps(d0);
                r0 = _mm512_fmadd_ps(vd, k0_0, r0); r1 = _mm512_fmadd_ps(vd, k0_1, r1);
                r2 = _mm512_fmadd_ps(vd, k0_2, r2); r3 = _mm512_fmadd_ps(vd, k0_3, r3);
                r4 = _mm512_fmadd_ps(vd, k0_4, r4); r5 = _mm512_fmadd_ps(vd, k0_5, r5);
                r6 = _mm512_fmadd_ps(vd, k0_6, r6); r7 = _mm512_fmadd_ps(vd, k0_7, r7);
            }
            // Step 1 Householder update (g = 0 -> exp(0) = 1)
            {
                const float d1 = (v1_64[j] - dot8(r0, r1, r2, r3, r4, r5, r6, r7,
                                                  k1_0, k1_1, k1_2, k1_3, k1_4, k1_5, k1_6, k1_7)) * beta1;
                const __m512 vd = _mm512_set1_ps(d1);
                r0 = _mm512_fmadd_ps(vd, k1_0, r0); r1 = _mm512_fmadd_ps(vd, k1_1, r1);
                r2 = _mm512_fmadd_ps(vd, k1_2, r2); r3 = _mm512_fmadd_ps(vd, k1_3, r3);
                r4 = _mm512_fmadd_ps(vd, k1_4, r4); r5 = _mm512_fmadd_ps(vd, k1_5, r5);
                r6 = _mm512_fmadd_ps(vd, k1_6, r6); r7 = _mm512_fmadd_ps(vd, k1_7, r7);
            }
            // Step 2 Householder update (g = 0 -> exp(0) = 1)
            {
                const float d2 = (v2_64[j] - dot8(r0, r1, r2, r3, r4, r5, r6, r7,
                                                  k2_0, k2_1, k2_2, k2_3, k2_4, k2_5, k2_6, k2_7)) * beta2;
                const __m512 vd = _mm512_set1_ps(d2);
                r0 = _mm512_fmadd_ps(vd, k2_0, r0); r1 = _mm512_fmadd_ps(vd, k2_1, r1);
                r2 = _mm512_fmadd_ps(vd, k2_2, r2); r3 = _mm512_fmadd_ps(vd, k2_3, r3);
                r4 = _mm512_fmadd_ps(vd, k2_4, r4); r5 = _mm512_fmadd_ps(vd, k2_5, r5);
                r6 = _mm512_fmadd_ps(vd, k2_6, r6); r7 = _mm512_fmadd_ps(vd, k2_7, r7);
            }
            // Read after step 2 scaled by 1/sqrt(128)
            out_64[j] = dot8(r0, r1, r2, r3, r4, r5, r6, r7,
                             q_0, q_1, q_2, q_3, q_4, q_5, q_6, q_7) * kScale;

            // Store updated row j back to S[h][j]
            _mm512_storeu_ps(row +   0, r0); _mm512_storeu_ps(row +  16, r1);
            _mm512_storeu_ps(row +  32, r2); _mm512_storeu_ps(row +  48, r3);
            _mm512_storeu_ps(row +  64, r4); _mm512_storeu_ps(row +  80, r5);
            _mm512_storeu_ps(row +  96, r6); _mm512_storeu_ps(row + 112, r7);
        }
#else
        const float *ks[3] = {k0_128, k1_128, k2_128};
        const float *vs[3] = {v0_64, v1_64, v2_64};
        const float betas[3] = {beta0, beta1, beta2};
        for (uint32_t j = 0u; j < kGdpVHead; ++j) {
            float *row = state_64x128 + size_t(j) * kGdpDState;
            for (uint32_t i = 0u; i < kGdpDState; ++i) row[i] *= decay;
            for (uint32_t s = 0u; s < 3u; ++s) {
                float dot = 0.0f;
                for (uint32_t i = 0u; i < kGdpDState; ++i) dot += row[i] * ks[s][i];
                const float delta = (vs[s][j] - dot) * betas[s];
                for (uint32_t i = 0u; i < kGdpDState; ++i) row[i] += delta * ks[s][i];
            }
            float sum = 0.0f;
            for (uint32_t i = 0u; i < kGdpDState; ++i) sum += row[i] * q_128[i];
            out_64[j] = sum * kScale;
        }
#endif
    }

    // GDP post-recurrence: out *= silu(gate), per-head weightless RMSNorm(v_head, rms_eps), out *= ssm_norm.
    static void gdp_post_gate_norm(float *out, const float *gate, const float *ssm_norm,
                                   uint32_t n_heads, uint32_t v_head, float rms_eps) {
        for (uint32_t h = 0u; h < n_heads; ++h) {
            float *oh = out + size_t(h) * v_head;
            const float *gh = gate + size_t(h) * v_head;
            const float *nh = ssm_norm + size_t(h) * v_head;
            float ss = 0.0f;
            for (uint32_t j = 0u; j < v_head; ++j) {
                const float gv = gh[j];
                const float v = oh[j] * (gv / (1.0f + std::exp(-gv)));
                oh[j] = v;
                ss += v * v;
            }
            const float sc = 1.0f / std::sqrt(ss / float(v_head) + rms_eps);
            for (uint32_t j = 0u; j < v_head; ++j) {
                oh[j] = oh[j] * sc * nh[j];
            }
        }
    }

    // 4-head Lightning Indexer scoring over BF16 cached index keys [n_kv][128] + Top-K ascending selection.
    // score[p] = sum_{h=0..3} max(dot(q[h], idx_k[p]), 0.0f) * w[h].
    static uint32_t indexer_score_topk_bf16(const float *q_4x128, const float *w_4,
                                            const uint16_t *idx_k_bf16, uint32_t n_kv, uint32_t top_k,
                                            uint32_t *sel_out) {
        if (n_kv <= top_k) {
            for (uint32_t p = 0u; p < n_kv; ++p) sel_out[p] = p;
            return n_kv;
        }
        std::vector<float> scores(n_kv);
        const float w0 = w_4[0], w1 = w_4[1], w2 = w_4[2], w3 = w_4[3];
        const float *q0 = q_4x128 + 0u * kIdxDim;
        const float *q1 = q_4x128 + 1u * kIdxDim;
        const float *q2 = q_4x128 + 2u * kIdxDim;
        const float *q3 = q_4x128 + 3u * kIdxDim;

        #pragma omp parallel for schedule(static) if (n_kv >= 1024u)
        for (uint32_t p = 0u; p < n_kv; ++p) {
            const uint16_t *kp = idx_k_bf16 + size_t(p) * kIdxDim;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__AVX512F__)
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (uint32_t d = 0u; d < kIdxDim; d += 16u) {
                const __m512 vk = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp + d))), 16));
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d), vk, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + d), vk, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + d), vk, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + d), vk, a3);
            }
            d0 = _mm512_reduce_add_ps(a0);
            d1 = _mm512_reduce_add_ps(a1);
            d2 = _mm512_reduce_add_ps(a2);
            d3 = _mm512_reduce_add_ps(a3);
#else
            for (uint32_t d = 0u; d < kIdxDim; ++d) {
                const float kv = bf16_to_f32_scalar(kp[d]);
                d0 += q0[d] * kv; d1 += q1[d] * kv; d2 += q2[d] * kv; d3 += q3[d] * kv;
            }
#endif
            float s = 0.0f;
            if (d0 > 0.0f) s += d0 * w0;
            if (d1 > 0.0f) s += d1 * w1;
            if (d2 > 0.0f) s += d2 * w2;
            if (d3 > 0.0f) s += d3 * w3;
            scores[p] = s;
        }

        struct Item { uint32_t key; uint32_t row; };
        std::vector<Item> items(n_kv);
        for (uint32_t p = 0u; p < n_kv; ++p) items[p] = {float_order_key(scores[p]), p};
        std::nth_element(items.begin(), items.begin() + top_k, items.end(),
                         [](const Item &a, const Item &b) {
                             return a.key > b.key || (a.key == b.key && a.row < b.row);
                         });
        for (uint32_t i = 0u; i < top_k; ++i) sel_out[i] = items[i].row;
        std::sort(sel_out, sel_out + top_k);
        return top_k;
    }

    // NemoChonk sigmoid router: score-space bias (sigmoid(logits) + bias -> top-K -> normalize * scale).
    static void route_topk_sigmoid_score(const float *logits, const float *bias,
                                         uint32_t n_exp, uint32_t topk,
                                         float scale, bool normalize, bool bias_on_logits,
                                         uint32_t *out_ids, float *out_wts) {
        if (n_exp > kExperts || topk == 0u || topk > n_exp) {
            throw std::invalid_argument("route_topk_sigmoid_score: invalid n_exp or topk");
        }
        std::array<float, kExperts> probs{};
        std::array<float, kExperts> sel{};
        std::array<uint32_t, kExperts> order{};
        for (uint32_t e = 0u; e < n_exp; ++e) {
            const float b = bias ? bias[e] : 0.0f;
            if (bias_on_logits) {
                const float p = 1.0f / (1.0f + std::exp(-(logits[e] + b)));
                probs[e] = p;
                sel[e] = p;
            } else {
                const float p = 1.0f / (1.0f + std::exp(-logits[e]));
                probs[e] = p;
                sel[e] = p + b;
            }
            order[e] = e;
        }
        std::partial_sort(order.begin(), order.begin() + topk, order.begin() + n_exp,
                          [&](uint32_t a, uint32_t b) {
                              return (sel[a] != sel[b]) ? (sel[a] > sel[b]) : (a < b);
                          });
        float sum = 0.0f;
        for (uint32_t q = 0u; q < topk; ++q) {
            out_ids[q] = order[q];
            out_wts[q] = probs[order[q]];
            sum += out_wts[q];
        }
        const float factor = normalize ? (scale / (sum + 1e-20f)) : scale;
        for (uint32_t q = 0u; q < topk; ++q) {
            out_wts[q] *= factor;
        }
    }

    static std::string resolve_gguf_path(const std::string &path) {
        namespace fs = std::filesystem;
        if (fs::is_regular_file(path)) return path;
        if (fs::is_directory(path)) {
            std::vector<std::string> cand;
            for (const auto &e : fs::directory_iterator(path)) {
                if (!e.is_regular_file()) continue;
                const std::string fn = e.path().filename().string();
                std::string lo = fn;
                for (char &ch : lo) ch = char(std::tolower(static_cast<unsigned char>(ch)));
                if (lo.size() > 5u && lo.substr(lo.size() - 5u) == ".gguf" &&
                    lo.find("dspark") == std::string::npos &&
                    lo.find("mmproj") == std::string::npos &&
                    lo.find("imatrix") == std::string::npos) {
                    cand.push_back(e.path().string());
                }
            }
            std::sort(cand.begin(), cand.end());
            if (!cand.empty()) return cand[0];
        }
        throw std::runtime_error("NemoChonkTp4Engine: no model GGUF found at " + path);
    }

    // -------------------------------------------------------------------------
    // Model Load & 4x Blackhole TP=4 Weight Upload (100% GDDR6-Resident)
    // -------------------------------------------------------------------------
    void open(const uint8_t *fw_bytes, size_t fw_size, const NemoChonkOptions &opt) {
        const auto t0 = std::chrono::steady_clock::now();
        opt_ = opt;
        if (omp_get_max_threads() > 8) omp_set_num_threads(8);

        const std::string gguf_path = resolve_gguf_path(opt_.pack_path);
        gguf_ = std::make_unique<GgufFile>(gguf_path.c_str());
        const std::string arch(gguf_->string("general.architecture"));
        if (arch != "nemochonk") {
            throw std::runtime_error("NemoChonkTp4Engine: expected nemochonk GGUF, got " + arch);
        }

        const uint32_t n_layers = uint32_t(gguf_->integer("nemochonk.block_count"));
        const uint32_t n_embd   = uint32_t(gguf_->integer("nemochonk.embedding_length"));
        const uint32_t vocab    = uint32_t(gguf_->integer("nemochonk.vocab_size"));
        if (n_layers != kLayers || n_embd != kDim || vocab != kVocab) {
            throw std::runtime_error("NemoChonkTp4Engine: unsupported dimensions in GGUF");
        }

        eos_          = uint32_t(gguf_->integer("tokenizer.ggml.eos_token_id"));
        rms_eps_      = float(gguf_->number("nemochonk.attention.layer_norm_rms_epsilon"));
        ln_eps_       = float(gguf_->number("nemochonk.attention.layer_norm_epsilon"));
        routed_scale_ = float(gguf_->number("nemochonk.expert_weights_scale"));
        routed_norm_  = gguf_->boolean("nemochonk.expert_weights_norm");
        decay_min_    = gguf_->find("nemochonk.ssm.decay_min")
                            ? float(gguf_->number("nemochonk.ssm.decay_min"))
                            : 0.0f;
        if (gguf_->find("nemochonk.router_bias_space")) {
            const std::string bs(gguf_->string("nemochonk.router_bias_space"));
            if (bs != "score" && bs != "logit") {
                throw std::runtime_error("NemoChonkTp4Engine: unsupported router_bias_space " + bs);
            }
            router_bias_on_logits_ = (bs == "logit");
        }

        auto read_u32_arr = [&](const char *key, uint32_t count) -> std::vector<uint32_t> {
            const GgufValue *v = gguf_->find(key);
            if (!v) throw std::runtime_error(std::string("NemoChonkTp4Engine: missing key ") + key);
            std::vector<uint32_t> out(count, 0u);
            auto read_elem = [&](GgufType t, const std::byte *p) -> uint32_t {
                switch (t) {
                    case GgufType::u8:  { uint8_t  x; std::memcpy(&x, p, 1); return x; }
                    case GgufType::i8:  { int8_t   x; std::memcpy(&x, p, 1); return uint32_t(x); }
                    case GgufType::u16: { uint16_t x; std::memcpy(&x, p, 2); return x; }
                    case GgufType::i16: { int16_t  x; std::memcpy(&x, p, 2); return uint32_t(x); }
                    case GgufType::u32: { uint32_t x; std::memcpy(&x, p, 4); return x; }
                    case GgufType::i32: { int32_t  x; std::memcpy(&x, p, 4); return uint32_t(x); }
                    case GgufType::u64: { uint64_t x; std::memcpy(&x, p, 8); return uint32_t(x); }
                    case GgufType::i64: { int64_t  x; std::memcpy(&x, p, 8); return uint32_t(x); }
                    default: throw std::runtime_error(std::string("NemoChonkTp4Engine: non-integer key ") + key);
                }
            };
            auto elem_size = [](GgufType t) -> size_t {
                switch (t) {
                    case GgufType::u8: case GgufType::i8: return 1u;
                    case GgufType::u16: case GgufType::i16: return 2u;
                    case GgufType::u32: case GgufType::i32: return 4u;
                    case GgufType::u64: case GgufType::i64: return 8u;
                    default: return 0u;
                }
            };
            if (v->type == GgufType::array) {
                const size_t w = elem_size(v->element_type);
                for (uint32_t i = 0u; i < count && i < v->count; ++i) {
                    out[i] = read_elem(v->element_type, v->data + size_t(i) * w);
                }
            } else {
                const uint32_t val = read_elem(v->type, v->data);
                std::fill(out.begin(), out.end(), val);
            }
            return out;
        };

        const auto head_kv_arr = read_u32_arr("nemochonk.attention.head_count_kv", kLayers);
        const auto n_ff_arr    = read_u32_arr("nemochonk.feed_forward_length", kLayers);
        const auto n_ff_exp_arr = read_u32_arr("nemochonk.expert_feed_forward_length", kLayers);

        // Generous dense limit (~140 MiB/ch actual in BFP8_b); expert pool starts at max_dense_dram_per_ch()
        // leaving ~3.9 GiB/ch for 14,336 single_up experts (~1.51 GiB/ch in BFP4_b or ~2.86 GiB/ch in BFP8_b)!
        tp4_.open(fw_bytes, fw_size, /*dense_lim_mib=*/1200ull);

        auto req_t = [&](const std::string &name) -> const GgufTensor & {
            const GgufTensor *t = gguf_->tensor(name);
            if (!t) throw std::runtime_error("NemoChonkTp4Engine: missing tensor " + name);
            return *t;
        };
        auto to_f32_1d = [&](const GgufTensor &t, size_t n) -> std::vector<float> {
            std::vector<float> out(n);
            if (t.type == 0u) std::memcpy(out.data(), t.data, n * sizeof(float));
            else ds41_dequant(t.type, t.data, out.data(), int64_t(n));
            return out;
        };
        auto to_f32_2d = [&](const GgufTensor &t, uint32_t rows, uint32_t cols) -> std::vector<float> {
            std::vector<float> out(size_t(rows) * cols);
            const size_t rb = ds41_ggml_row_bytes(t.type, cols);
            const auto *base = reinterpret_cast<const uint8_t *>(t.data);
            for (uint32_t r = 0u; r < rows; ++r) {
                ds41_dequant(t.type, base + size_t(r) * rb, out.data() + size_t(r) * cols, cols);
            }
            return out;
        };

        embd_ = &req_t("token_embd.weight");
        embd_rb_ = ds41_ggml_row_bytes(embd_->type, kDim);
        out_norm_ = to_f32_1d(req_t("output_norm.weight"), kDim);
        hc_head_read_ = to_f32_1d(req_t("hc_head_read.weight"), kStreams);

        auto pack_rows = [&](const GgufTensor &t, uint32_t row0, uint32_t n_rows, uint32_t k, uint32_t fmt) {
            const uint32_t n_strips = n_rows / 16u;
            const uint32_t sbytes = bh_strip_bytes(fmt, k);
            const size_t rb = ds41_ggml_row_bytes(t.type, k);
            std::vector<uint8_t> out(size_t(n_strips) * sbytes);
            const auto *base = reinterpret_cast<const uint8_t *>(t.data);
            #pragma omp parallel for schedule(static)
            for (uint32_t s = 0u; s < n_strips; ++s) {
                std::vector<float> w16(16u * k);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    ds41_dequant(t.type, base + size_t(row0 + s * 16u + r) * rb, w16.data() + size_t(r) * k, k);
                }
                auto sp = pack_strip_fmt(w16.data(), k, fmt, opt_.gsq_opt && fmt == BH_FMT_BFP4, &tp4_.iq3_codebook());
                std::memcpy(out.data() + size_t(s) * sbytes, sp.data(), sbytes);
            }
            return out;
        };

        auto pack_kshard = [&](const GgufTensor &t, uint32_t out_rows, uint32_t full_k,
                               uint32_t k0, uint32_t k_chip, uint32_t fmt) {
            const uint32_t n_strips = out_rows / 16u;
            const uint32_t sbytes = bh_strip_bytes(fmt, k_chip);
            const size_t rb = ds41_ggml_row_bytes(t.type, full_k);
            std::vector<uint8_t> out(size_t(n_strips) * sbytes);
            const auto *base = reinterpret_cast<const uint8_t *>(t.data);
            #pragma omp parallel for schedule(static)
            for (uint32_t s = 0u; s < n_strips; ++s) {
                std::vector<float> full(full_k), w16(16u * k_chip);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    ds41_dequant(t.type, base + size_t(s * 16u + r) * rb, full.data(), full_k);
                    std::memcpy(w16.data() + size_t(r) * k_chip, full.data() + k0, k_chip * sizeof(float));
                }
                auto sp = pack_strip_fmt(w16.data(), k_chip, fmt, opt_.gsq_opt && fmt == BH_FMT_BFP4, &tp4_.iq3_codebook());
                std::memcpy(out.data() + size_t(s) * sbytes, sp.data(), sbytes);
            }
            return out;
        };

        auto upload_dense_4 = [&](uint32_t out_rows_c, uint32_t k_c, uint32_t fmt,
                                  const std::function<std::vector<uint8_t>(uint32_t)> &fn) -> uint32_t {
            std::array<std::vector<uint8_t>, kChips> bufs;
            for (uint32_t c = 0u; c < kChips; ++c) bufs[c] = fn(c);
            const uint8_t *ptrs[4] = {bufs[0].data(), bufs[1].data(), bufs[2].data(), bufs[3].data()};
            return tp4_.register_dense(out_rows_c, k_c, fmt, ptrs, 0u);
        };

        layers_.clear();
        layers_.resize(kLayers);
        moe_layer_ids_.clear();
        n_gdp_layers_ = 0u;
        n_mqa_layers_ = 0u;

        for (uint32_t l = 0u; l < kLayers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            LayerW &lw = layers_[l];
            lw.is_gdp    = (head_kv_arr[l] == 0u);
            lw.has_ffn   = (n_ff_arr[l] > 0u || n_ff_exp_arr[l] > 0u);
            lw.has_moe   = (n_ff_exp_arr[l] > 0u);

            lw.attn_norm     = to_f32_1d(req_t(p + "attn_norm.weight"), kDim);
            lw.hc_attn_read  = to_f32_1d(req_t(p + "hc_attn_read.weight"), kStreams);
            lw.hc_attn_write = to_f32_1d(req_t(p + "hc_attn_write.weight"), kStreams);
            lw.hc_attn_mix   = to_f32_1d(req_t(p + "hc_attn_mix.weight"), kStreams * kStreams);

            if (lw.is_gdp) {
                lw.gdp_idx = n_gdp_layers_++;
                // Fused [Q(768) + K(2304) + V(1152) + Gate(384)] = 4608 rows/chip (1 doorbell!)
                const GgufTensor &tq = req_t(p + "attn_q.weight");
                const GgufTensor &tk = req_t(p + "attn_k.weight");
                const GgufTensor &tv = req_t(p + "attn_v.weight");
                const GgufTensor &tg = req_t(p + "attn_gate.weight");
                lw.run_qkvg = upload_dense_4(kGdpQkvgChip, kDim, opt_.dense_fmt, [&](uint32_t c) {
                    auto pq = pack_rows(tq, c * (kGdpQDim / kChips),   kGdpQDim / kChips,   kDim, opt_.dense_fmt);
                    auto pk = pack_rows(tk, c * (kGdpKDim / kChips),   kGdpKDim / kChips,   kDim, opt_.dense_fmt);
                    auto pv = pack_rows(tv, c * (kGdpVDim / kChips),   kGdpVDim / kChips,   kDim, opt_.dense_fmt);
                    auto pg = pack_rows(tg, c * (kGdpDInner / kChips), kGdpDInner / kChips, kDim, opt_.dense_fmt);
                    pq.reserve(pq.size() + pk.size() + pv.size() + pg.size());
                    pq.insert(pq.end(), pk.begin(), pk.end());
                    pq.insert(pq.end(), pv.begin(), pv.end());
                    pq.insert(pq.end(), pg.begin(), pg.end());
                    return pq;
                });
                const GgufTensor &two = req_t(p + "attn_output.weight");
                lw.run_wo = upload_dense_4(kDim, kGdpDInner / kChips, opt_.dense_fmt, [&](uint32_t c) {
                    return pack_kshard(two, kDim, kGdpDInner, c * (kGdpDInner / kChips), kGdpDInner / kChips, opt_.dense_fmt);
                });

                lw.ssm_conv1d = to_f32_2d(req_t(p + "ssm_conv1d.weight"), kGdpChannels, kGdpConvK);
                lw.ssm_alpha  = to_f32_2d(req_t(p + "ssm_alpha.weight"), kGdpHeads, kDim);
                lw.ssm_beta   = to_f32_2d(req_t(p + "ssm_beta.weight"), kGdpHeads * kGdpSteps, kDim);
                lw.ssm_a      = to_f32_1d(req_t(p + "ssm_a.weight"), kGdpHeads);
                lw.ssm_dt_b   = to_f32_1d(req_t(p + "ssm_dt.bias"), kGdpHeads);
                lw.ssm_norm   = to_f32_1d(req_t(p + "ssm_norm.weight"), kGdpDInner);
            } else {
                lw.mqa_idx = n_mqa_layers_++;
                // Fused [Q(1024) + K(64) + V(64)] = 1152 rows/chip (1 doorbell!)
                const GgufTensor &tq = req_t(p + "attn_q.weight");
                const GgufTensor &tk = req_t(p + "attn_k.weight");
                const GgufTensor &tv = req_t(p + "attn_v.weight");
                lw.run_qkv = upload_dense_4(kMqaQkvChip, kDim, opt_.dense_fmt, [&](uint32_t c) {
                    auto pq = pack_rows(tq, c * (kMqaQDim / kChips),    kMqaQDim / kChips,    kDim, opt_.dense_fmt);
                    auto pk = pack_rows(tk, c * (kMqaHeadDim / kChips), kMqaHeadDim / kChips, kDim, opt_.dense_fmt);
                    auto pv = pack_rows(tv, c * (kMqaHeadDim / kChips), kMqaHeadDim / kChips, kDim, opt_.dense_fmt);
                    pq.reserve(pq.size() + pk.size() + pv.size());
                    pq.insert(pq.end(), pk.begin(), pk.end());
                    pq.insert(pq.end(), pv.begin(), pv.end());
                    return pq;
                });
                const GgufTensor &two = req_t(p + "attn_output.weight");
                lw.run_wo = upload_dense_4(kDim, kMqaQDim / kChips, opt_.dense_fmt, [&](uint32_t c) {
                    return pack_kshard(two, kDim, kMqaQDim, c * (kMqaQDim / kChips), kMqaQDim / kChips, opt_.dense_fmt);
                });

                lw.idx_q_norm   = to_f32_1d(req_t(p + "indexer.q_norm.weight"), kDim);
                lw.idx_q_norm_b = to_f32_1d(req_t(p + "indexer.q_norm.bias"), kDim);
                lw.idx_k_norm   = to_f32_1d(req_t(p + "indexer.k_norm.weight"), kIdxDim);
                lw.idx_k_norm_b = to_f32_1d(req_t(p + "indexer.k_norm.bias"), kIdxDim);
                lw.idx_q_w      = to_f32_2d(req_t(p + "indexer.attn_q_b.weight"), kIdxHeads * kIdxDim, kDim);
                lw.idx_k_w      = to_f32_2d(req_t(p + "indexer.attn_k.weight"), kIdxDim, kDim);
                lw.idx_proj_w   = to_f32_2d(req_t(p + "indexer.proj.weight"), kIdxHeads, kDim);
            }

            if (lw.has_ffn) {
                lw.ffn_norm     = to_f32_1d(req_t(p + "ffn_norm.weight"), kDim);
                lw.hc_ffn_read  = to_f32_1d(req_t(p + "hc_ffn_read.weight"), kStreams);
                lw.hc_ffn_write = to_f32_1d(req_t(p + "hc_ffn_write.weight"), kStreams);
                lw.hc_ffn_mix   = to_f32_1d(req_t(p + "hc_ffn_mix.weight"), kStreams * kStreams);

                if (lw.has_moe) {
                    lw.moe_idx = uint32_t(moe_layer_ids_.size());
                    moe_layer_ids_.push_back(l);

                    lw.hc_moe_read      = to_f32_1d(req_t(p + "hc_moe_read.weight"), kStreams);
                    lw.ffn_pre_exp_norm = to_f32_1d(req_t(p + "ffn_pre_exp_norm.weight"), kDim);
                    lw.ffn_routed_norm  = to_f32_1d(req_t(p + "ffn_routed_norm.weight"), kMoELatent);
                    lw.router_bias      = to_f32_1d(req_t(p + "exp_probs_b.bias"), kExperts);

                    // Fused [ffn_gate_inp(128/ch) + ffn_latent_down(192/ch)] = 320 rows/chip in BFP8_b (1 doorbell!)
                    const GgufTensor &trtr = req_t(p + "ffn_gate_inp.weight");
                    const GgufTensor &tldn = req_t(p + "ffn_latent_down.weight");
                    lw.run_rtr_ldn = upload_dense_4(kRtrLdnChip, kDim, BH_FMT_BFP8, [&](uint32_t c) {
                        auto pr = pack_rows(trtr, c * (kExperts / kChips),   kExperts / kChips,   kDim, BH_FMT_BFP8);
                        auto pl = pack_rows(tldn, c * (kMoELatent / kChips), kMoELatent / kChips, kDim, BH_FMT_BFP8);
                        pr.insert(pr.end(), pl.begin(), pl.end());
                        return pr;
                    });
                    const GgufTensor &tlup = req_t(p + "ffn_latent_up.weight");
                    lw.run_latent_up = upload_dense_4(kDim / kChips, kMoELatent, opt_.dense_fmt, [&](uint32_t c) {
                        return pack_rows(tlup, c * (kDim / kChips), kDim / kChips, kMoELatent, opt_.dense_fmt);
                    });
                    const GgufTensor &tsu = req_t(p + "ffn_up_shexp.weight");
                    lw.run_sh_up = upload_dense_4(kExpInterChip, kDim, opt_.dense_fmt, [&](uint32_t c) {
                        return pack_rows(tsu, c * kExpInterChip, kExpInterChip, kDim, opt_.dense_fmt);
                    });
                    const GgufTensor &tsd = req_t(p + "ffn_down_shexp.weight");
                    lw.run_sh_dn = upload_dense_4(kDim, kExpInterChip, opt_.dense_fmt, [&](uint32_t c) {
                        return pack_kshard(tsd, kDim, kExpInter, c * kExpInterChip, kExpInterChip, opt_.dense_fmt);
                    });

                    lw.t_up_exps = &req_t(p + "ffn_up_exps.weight");
                    lw.t_dn_exps = &req_t(p + "ffn_down_exps.weight");
                } else {
                    const GgufTensor &tfu = req_t(p + "ffn_up.weight");
                    lw.run_ffn_up = upload_dense_4(kDenseInterChip, kDim, opt_.dense_fmt, [&](uint32_t c) {
                        return pack_rows(tfu, c * kDenseInterChip, kDenseInterChip, kDim, opt_.dense_fmt);
                    });
                    const GgufTensor &tfd = req_t(p + "ffn_down.weight");
                    lw.run_ffn_dn = upload_dense_4(kDim, kDenseInterChip, opt_.dense_fmt, [&](uint32_t c) {
                        return pack_kshard(tfd, kDim, kDenseInter, c * kDenseInterChip, kDenseInterChip, opt_.dense_fmt);
                    });
                }
            }
        }

        // LM Head (262144 / 4 = 65536 rows/chip, exact multiple of 16)
        const GgufTensor &tout = req_t("output.weight");
        run_lm_head_ = upload_dense_4(kVocabChip, kDim, opt_.dense_fmt, [&](uint32_t c) {
            return pack_rows(tout, c * kVocabChip, kVocabChip, kDim, opt_.dense_fmt);
        });

        // 100% GDDR6-resident expert pool for all 28 x 512 = 14,336 routed experts (single_up=true!)
        const uint32_t total_exp = uint32_t(moe_layer_ids_.size()) * kExperts;
        uint32_t n_hot = 0u, n_cold = 0u;
        tp4_.init_expert_pools(total_exp, kExpInterChip, kMoELatent, opt_.exp_fmt, opt_.exp_fmt,
                               100u, n_hot, n_cold, /*single_up=*/true);
        if (n_hot + n_cold < total_exp) {
            throw std::runtime_error("NemoChonkTp4Engine: insufficient GDDR6 for all routed experts");
        }
        n_hot_ = n_hot;

        const uint32_t s_up = bh_strip_bytes(opt_.exp_fmt, kMoELatent);
        const uint32_t s_dn = bh_strip_bytes(opt_.exp_fmt, kExpInterChip);
        const uint32_t up_strips_c = kExpInterChip / 16u; // 64 strips (single_up!)
        const uint32_t dn_strips_c = kMoELatent / 16u;    // 48 strips
        const bool use_gsq = opt_.gsq_opt && (opt_.exp_fmt == BH_FMT_BFP4 || opt_.exp_fmt == BH_FMT_BFP2);

        struct PackedExp {
            uint32_t slot = 0u;
            std::array<std::vector<uint8_t>, kChips> up, dn;
        };
        constexpr uint32_t kBatch = 64u;
        std::vector<PackedExp> batch(kBatch);
        for (uint32_t e0 = 0u; e0 < total_exp; e0 += kBatch) {
            const uint32_t bn = std::min(kBatch, total_exp - e0);
            #pragma omp parallel for schedule(dynamic, 1)
            for (uint32_t bi = 0u; bi < bn; ++bi) {
                const uint32_t gid = e0 + bi;
                const uint32_t mi  = gid / kExperts;
                const uint32_t e   = gid % kExperts;
                const LayerW &lw = layers_[moe_layer_ids_[mi]];
                const size_t rb_up = ds41_ggml_row_bytes(lw.t_up_exps->type, kMoELatent);
                const size_t rb_dn = ds41_ggml_row_bytes(lw.t_dn_exps->type, kExpInter);
                const uint8_t *up_ptr = reinterpret_cast<const uint8_t *>(lw.t_up_exps->data) +
                                        size_t(e) * kExpInter * rb_up;
                const uint8_t *dn_ptr = reinterpret_cast<const uint8_t *>(lw.t_dn_exps->data) +
                                        size_t(e) * kMoELatent * rb_dn;

                batch[bi].slot = gid;
                for (uint32_t c = 0u; c < kChips; ++c) {
                    batch[bi].up[c].resize(size_t(up_strips_c) * s_up);
                    batch[bi].dn[c].resize(size_t(dn_strips_c) * s_dn);
                }

                // Pack single_up [4096 x 768] column-sharded as 1024 rows/chip (64 strips/chip)
                std::vector<float> w16(16u * kMoELatent);
                for (uint32_t c = 0u; c < kChips; ++c) {
                    const uint32_t row_base = c * kExpInterChip;
                    for (uint32_t s = 0u; s < up_strips_c; ++s) {
                        for (uint32_t r = 0u; r < 16u; ++r) {
                            ds41_dequant(lw.t_up_exps->type, up_ptr + size_t(row_base + s * 16u + r) * rb_up,
                                         w16.data() + size_t(r) * kMoELatent, kMoELatent);
                        }
                        auto sp = pack_strip_fmt(w16.data(), kMoELatent, opt_.exp_fmt, use_gsq, &tp4_.iq3_codebook());
                        std::memcpy(batch[bi].up[c].data() + size_t(s) * s_up, sp.data(), s_up);
                    }
                }

                // Pack down [768 x 4096] K-sharded as 768 x 1024/chip (48 strips/chip)
                std::vector<float> row_f(kExpInter);
                std::array<std::vector<float>, kChips> d16;
                for (uint32_t c = 0u; c < kChips; ++c) d16[c].resize(16u * kExpInterChip);
                for (uint32_t s = 0u; s < dn_strips_c; ++s) {
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        ds41_dequant(lw.t_dn_exps->type, dn_ptr + size_t(s * 16u + r) * rb_dn,
                                     row_f.data(), kExpInter);
                        for (uint32_t c = 0u; c < kChips; ++c) {
                            std::memcpy(d16[c].data() + size_t(r) * kExpInterChip,
                                        row_f.data() + size_t(c) * kExpInterChip, kExpInterChip * sizeof(float));
                        }
                    }
                    for (uint32_t c = 0u; c < kChips; ++c) {
                        auto sp = pack_strip_fmt(d16[c].data(), kExpInterChip, opt_.exp_fmt, use_gsq, &tp4_.iq3_codebook());
                        std::memcpy(batch[bi].dn[c].data() + size_t(s) * s_dn, sp.data(), s_dn);
                    }
                }
            }
            tp4_.pool().run([&](uint32_t c) {
                for (uint32_t bi = 0u; bi < bn; ++bi) {
                    const uint32_t slot = batch[bi].slot;
                    if (slot < n_hot) {
                        tp4_.dev(c).write_expert_slot(tp4_.hot_pool(c), slot, batch[bi].up[c].data(), batch[bi].dn[c].data());
                    } else {
                        tp4_.dev(c).write_expert_slot(tp4_.cold_pool(c), slot - n_hot, batch[bi].up[c].data(), batch[bi].dn[c].data());
                    }
                }
            });
        }

        // Release expert weight pages from host page cache (100% resident in GDDR6)
        for (uint32_t l : moe_layer_ids_) {
            const LayerW &lw = layers_[l];
            const size_t rb_up = ds41_ggml_row_bytes(lw.t_up_exps->type, kMoELatent);
            const size_t rb_dn = ds41_ggml_row_bytes(lw.t_dn_exps->type, kExpInter);
            gguf_->drop_range(lw.t_up_exps->data, size_t(kExperts) * kExpInter * rb_up);
            gguf_->drop_range(lw.t_dn_exps->data, size_t(kExperts) * kMoELatent * rb_dn);
        }

        // Pre-open slot 0 for single-sequence CLI generate()
        slot_open(0u);

        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
                     "[nemochonk] READY in %.1f s | 40L (%u GDP + %u MQA, %zu MoE x 512E top-10) | "
                     "dense=%s (%.1f MiB/chip) exp=%s (%u/%u GDDR6) | vocab=%u eos=%u\n",
                     load_s, n_gdp_layers_, n_mqa_layers_, moe_layer_ids_.size(),
                     bh_gsq::fmt_name(opt_.dense_fmt),
                     double(tp4_.dev(0).dram_used_bytes()) / (1024.0 * 1024.0),
                     bh_gsq::fmt_name(opt_.exp_fmt), n_hot + n_cold, total_exp,
                     kVocab, eos_);
    }

    // -------------------------------------------------------------------------
    // Per-Sequence State Management (Lazy heap allocation -> tiny sizeof(engine))
    // -------------------------------------------------------------------------
    void slot_open(uint32_t sid) {
        if (sid >= kMaxBatchSlots) throw std::out_of_range("nemochonk slot_open: sid >= 16");
        if (!seqs_[sid]) seqs_[sid] = std::make_unique<SeqState>();
        SeqState &st = *seqs_[sid];
        const uint32_t ng = n_gdp_layers_ ? n_gdp_layers_ : kGdpLayers;
        const uint32_t nm = n_mqa_layers_ ? n_mqa_layers_ : kMqaLayers;
        if (!st.initialized) {
            st.gdp_state.assign(size_t(ng) * kGdpHeads * kGdpVHead * kGdpDState, 0.0f);
            st.conv_hist.assign(size_t(ng) * kGdpChannels * (kGdpConvK - 1u), 0.0f);
            const uint32_t init_cap = std::min(opt_.max_ctx, 2048u);
            for (uint32_t mi = 0u; mi < nm; ++mi) {
                st.k_cache[mi].assign(size_t(init_cap) * kMqaHeadDim, 0u);
                st.v_cache[mi].assign(size_t(init_cap) * kMqaHeadDim, 0u);
                st.idx_k_cache[mi].assign(size_t(init_cap) * kIdxDim, 0u);
                st.kv_cap[mi] = init_cap;
            }
            st.initialized = true;
        } else {
            std::fill(st.gdp_state.begin(), st.gdp_state.end(), 0.0f);
            std::fill(st.conv_hist.begin(), st.conv_hist.end(), 0.0f);
        }
        st.seq_len = 0u;
        st.active = true;
    }

    void slot_free(uint32_t sid) {
        if (sid >= kMaxBatchSlots || !seqs_[sid]) return;
        seqs_[sid]->active = false;
        seqs_[sid]->seq_len = 0u;
    }

    void reset_kv() { slot_open(0u); }

    // -------------------------------------------------------------------------
    // Unified Multi-Sequence Forward Pass (B = 1..16 tokens across ANY slots!)
    // Handles both distinct-slot continuous batch decode AND same-slot causal prefill chunks.
    // -------------------------------------------------------------------------
    void forward_multi_seq(const uint32_t *slot_ids, const int32_t *toks, uint32_t B,
                           bool compute_head, uint32_t *greedy_out,
                           TopKLogits64 *top64_out = nullptr,
                           float sample_temp = 0.0f, float sample_top_p = 1.0f,
                           uint32_t sample_top_k = 0u, float sample_min_p = 0.0f) {
        using Clock = std::chrono::steady_clock;
        if (B == 0u || B > kMaxBatchSlots) throw std::invalid_argument("nemochonk forward_multi_seq: B in 1..16");
        const auto t_all0 = Clock::now();

        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sid = slot_ids[b];
            if (sid >= kMaxBatchSlots || !seqs_[sid] || !seqs_[sid]->initialized) {
                throw std::runtime_error("nemochonk forward_multi_seq: slot not opened");
            }
        }

        // Check whether all items belong to distinct slots (multi-seq decode) or share a slot (causal prefill)
        bool all_distinct = true;
        for (uint32_t i = 0u; i < B && all_distinct; ++i) {
            for (uint32_t j = i + 1u; j < B; ++j) {
                if (slot_ids[i] == slot_ids[j]) { all_distinct = false; break; }
            }
        }
        uint32_t pos_arr[kMaxBatchSlots]{};
        if (all_distinct) {
            for (uint32_t b = 0u; b < B; ++b) pos_arr[b] = seqs_[slot_ids[b]]->seq_len;
        } else {
            uint32_t cur_pos[kMaxBatchSlots]{};
            for (uint32_t s = 0u; s < kMaxBatchSlots; ++s) {
                cur_pos[s] = seqs_[s] ? seqs_[s]->seq_len : 0u;
            }
            for (uint32_t b = 0u; b < B; ++b) pos_arr[b] = cur_pos[slot_ids[b]]++;
        }

        // Build per-unique-slot token lists for causal GDP parallelism on repeated-slot chunks
        uint32_t uniq_sids[kMaxBatchSlots]{};
        uint32_t uniq_cnt = 0u;
        uint32_t slot_b_list[kMaxBatchSlots][kMaxBatchSlots]{};
        uint32_t slot_b_len[kMaxBatchSlots]{};
        if (!all_distinct) {
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t sid = slot_ids[b];
                uint32_t u = 0u;
                while (u < uniq_cnt && uniq_sids[u] != sid) ++u;
                if (u == uniq_cnt) uniq_sids[uniq_cnt++] = sid;
                slot_b_list[u][slot_b_len[u]++] = b;
            }
        }

        // 1. Token embeddings -> replicated across 3 Wide Residual streams: streams[B][3][kDim]
        std::vector<float> streams(size_t(B) * kStreams * kDim);
        {
            const auto tc = Clock::now();
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t tok = uint32_t(toks[b]);
                float *sb = streams.data() + size_t(b) * kStreams * kDim;
                ds41_dequant(embd_->type, reinterpret_cast<const uint8_t *>(embd_->data) + size_t(tok) * embd_rb_,
                             sb, kDim);
                std::memcpy(sb + kDim, sb, kDim * sizeof(float));
                std::memcpy(sb + 2u * kDim, sb, kDim * sizeof(float));
            }
            prof_.cpu_misc_ms += ms_since(tc);
        }

        // Reusable per-forward work buffers (allocated once per forward call)
        std::vector<float> cur(size_t(B) * kDim);
        std::vector<float> shortcut(size_t(B) * kDim);
        std::vector<uint16_t> cur_bf16(size_t(B) * kDim);
        std::vector<uint16_t> sc_bf16(size_t(B) * kDim);
        std::vector<float> attn_out(size_t(B) * kDim);
        std::vector<float> ffn_out(size_t(B) * kDim);

        // GDP scratch
        std::vector<float> gdp_qkvg(size_t(B) * kChips * kGdpQkvgChip);
        std::vector<float> gdp_qkv(size_t(B) * kGdpChannels);
        std::vector<float> gdp_gate(size_t(B) * kGdpDInner);
        std::vector<float> gdp_mixed(size_t(B) * kGdpChannels);
        std::vector<float> gdp_out_f32(size_t(B) * kGdpDInner);
        std::vector<uint16_t> gdp_out_bf16(size_t(B) * kGdpDInner);

        // MQA scratch
        std::vector<float> mqa_qkv(size_t(B) * kChips * kMqaQkvChip);
        std::vector<float> mqa_q(size_t(B) * kMqaQDim);
        std::vector<uint16_t> mqa_o_bf16(size_t(B) * kMqaQDim);

        // FFN / MoE scratch
        std::vector<float> dense_h(size_t(B) * kDenseInter);
        std::vector<uint16_t> dense_h_bf16(size_t(B) * kDenseInter);
        std::vector<float> rtr_ldn_out(size_t(B) * kChips * kRtrLdnChip);
        std::vector<float> rtr_lg(size_t(B) * kExperts);
        std::vector<float> latent_f32(size_t(B) * kMoELatent);
        std::vector<uint16_t> latent_bf16(size_t(B) * kMoELatent);
        std::vector<float> routed_lat(size_t(B) * kMoELatent);
        std::vector<uint16_t> routed_lat_bf16(size_t(B) * kMoELatent);
        std::vector<float> routed_out(size_t(B) * kDim);
        std::vector<float> sh_h(size_t(B) * kExpInter);
        std::vector<uint16_t> sh_h_bf16(size_t(B) * kExpInter);

        const uint32_t hot_st  = tp4_.hot_pool(0).slot_stride;
        const uint32_t cold_st = tp4_.n_cold_slots() ? tp4_.cold_pool(0).slot_stride : 0u;

        // 2. Execute all 40 layers
        for (uint32_t l = 0u; l < kLayers; ++l) {
            const LayerW &lw = layers_[l];

            // 2a. Read cur (attn_norm) AND, for MoE layers, read shortcut (ffn_pre_exp_norm) BEFORE attn write!
            {
                const auto tc = Clock::now();
                for (uint32_t b = 0u; b < B; ++b) {
                    const float *sb = streams.data() + size_t(b) * kStreams * kDim;
                    float *cb = cur.data() + size_t(b) * kDim;
                    wide_res_read(sb, lw.hc_attn_read.data(), lw.attn_norm.data(), cb, kDim, rms_eps_);
                    f32_to_bf16_avx512(cb, cur_bf16.data() + size_t(b) * kDim, kDim);
                    if (lw.has_moe) {
                        float *scb = shortcut.data() + size_t(b) * kDim;
                        wide_res_read(sb, lw.hc_moe_read.data(), lw.ffn_pre_exp_norm.data(), scb, kDim, rms_eps_);
                        f32_to_bf16_avx512(scb, sc_bf16.data() + size_t(b) * kDim, kDim);
                    }
                }
                prof_.cpu_misc_ms += ms_since(tc);
            }

            // 2b. Attention / Recurrent Sub-block (GDP or Sparse NoPE MQA)
            if (lw.is_gdp) {
                // 4x Blackhole TP=4: fused Q + K + V + Gate (4608 rows/chip, 1 doorbell!)
                {
                    const auto td = Clock::now();
                    tp4_.exec_col_to_f32(lw.run_qkvg, cur_bf16.data(), kDim, kGdpQkvgChip, B, gdp_qkvg.data());
                    prof_.bh_dense_ms += ms_since(td);
                }

                // CPU: Unpack QKV+Gate, alpha/beta gates, causal conv1d+SiLU, L2-norm Q/K, Householder-3, post-gate+RMSNorm
                {
                    const auto ta = Clock::now();
                    alignas(64) float g0_all[kMaxBatchSlots][kGdpHeads]{};
                    alignas(64) float beta_all[kMaxBatchSlots][kGdpSteps * kGdpHeads]{};

                    for (uint32_t b = 0u; b < B; ++b) {
                        // Reassemble contiguous [Q(3072), K(9216), V(4608)] and Gate(1536) from 4 chips
                        float *qb = gdp_qkv.data() + size_t(b) * kGdpChannels;
                        float *gb = gdp_gate.data() + size_t(b) * kGdpDInner;
                        for (uint32_t c = 0u; c < kChips; ++c) {
                            const float *sc = gdp_qkvg.data() + (size_t(b) * kChips + c) * kGdpQkvgChip;
                            std::memcpy(qb + c * (kGdpQDim / kChips),                   sc,             (kGdpQDim / kChips) * sizeof(float));
                            std::memcpy(qb + kGdpQDim + c * (kGdpKDim / kChips),        sc + 768u,      (kGdpKDim / kChips) * sizeof(float));
                            std::memcpy(qb + kGdpQDim + kGdpKDim + c * (kGdpVDim / kChips), sc + 3072u, (kGdpVDim / kChips) * sizeof(float));
                            std::memcpy(gb + c * (kGdpDInner / kChips),                 sc + 4224u,     (kGdpDInner / kChips) * sizeof(float));
                        }

                        // Alpha (24) & Beta (72) projections from cur[b]
                        const float *xb = cur.data() + size_t(b) * kDim;
                        for (uint32_t h = 0u; h < kGdpHeads; ++h) {
                            const float a = dot_f32_avx512(lw.ssm_alpha.data() + size_t(h) * kDim, xb, kDim);
                            g0_all[b][h] = gdp_decay_gate(a, lw.ssm_dt_b[h], lw.ssm_a[h], decay_min_);
                        }
                        for (uint32_t idx = 0u; idx < kGdpSteps * kGdpHeads; ++idx) {
                            const float bv = dot_f32_avx512(lw.ssm_beta.data() + size_t(idx) * kDim, xb, kDim);
                            beta_all[b][idx] = fast_sigmoid(bv);
                        }
                    }

                    const size_t conv_layer_off  = size_t(lw.gdp_idx) * kGdpChannels * (kGdpConvK - 1u);
                    const size_t state_layer_off = size_t(lw.gdp_idx) * kGdpHeads * kGdpVHead * kGdpDState;

                    // Causal conv1d + SiLU (strictly causal per slot)
                    if (all_distinct) {
                        #pragma omp parallel for schedule(static) if (B >= 2u)
                        for (uint32_t b = 0u; b < B; ++b) {
                            SeqState &st = *seqs_[slot_ids[b]];
                            gdp_conv_silu_step(gdp_qkv.data() + size_t(b) * kGdpChannels,
                                               lw.ssm_conv1d.data(),
                                               st.conv_hist.data() + conv_layer_off,
                                               gdp_mixed.data() + size_t(b) * kGdpChannels,
                                               kGdpChannels);
                        }
                    } else {
                        for (uint32_t b = 0u; b < B; ++b) {
                            SeqState &st = *seqs_[slot_ids[b]];
                            float *hist = st.conv_hist.data() + conv_layer_off;
                            const float *qkv_b = gdp_qkv.data() + size_t(b) * kGdpChannels;
                            float *mix_b = gdp_mixed.data() + size_t(b) * kGdpChannels;
                            #pragma omp parallel for schedule(static)
                            for (uint32_t c = 0u; c < kGdpChannels; ++c) {
                                float *hc = hist + size_t(c) * 3u;
                                const float *wc = lw.ssm_conv1d.data() + size_t(c) * 4u;
                                const float x0 = hc[0], x1 = hc[1], x2 = hc[2], x3 = qkv_b[c];
                                const float val = x0 * wc[0] + x1 * wc[1] + x2 * wc[2] + x3 * wc[3];
                                mix_b[c] = val / (1.0f + std::exp(-val));
                                hc[0] = x1; hc[1] = x2; hc[2] = x3;
                            }
                        }
                    }

                    // L2-norm Q[h] and K[step][h] + Householder-3 recurrence on compact S[h][64][128]
                    if (all_distinct) {
                        const uint32_t total_jobs = B * kGdpHeads;
                        #pragma omp parallel for schedule(static)
                        for (uint32_t job = 0u; job < total_jobs; ++job) {
                            const uint32_t b = job / kGdpHeads;
                            const uint32_t h = job % kGdpHeads;
                            SeqState &st = *seqs_[slot_ids[b]];
                            float *mb = gdp_mixed.data() + size_t(b) * kGdpChannels;

                            float *qh  = mb + size_t(h) * kGdpDState;
                            float *k0h = mb + kGdpQDim + (0u * kGdpHeads + h) * kGdpDState;
                            float *k1h = mb + kGdpQDim + (1u * kGdpHeads + h) * kGdpDState;
                            float *k2h = mb + kGdpQDim + (2u * kGdpHeads + h) * kGdpDState;
                            const float *v0h = mb + kGdpQDim + kGdpKDim + (0u * kGdpHeads + h) * kGdpVHead;
                            const float *v1h = mb + kGdpQDim + kGdpKDim + (1u * kGdpHeads + h) * kGdpVHead;
                            const float *v2h = mb + kGdpQDim + kGdpKDim + (2u * kGdpHeads + h) * kGdpVHead;

                            l2_norm_inplace(qh,  kGdpDState, 1e-6f);
                            l2_norm_inplace(k0h, kGdpDState, 1e-6f);
                            l2_norm_inplace(k1h, kGdpDState, 1e-6f);
                            l2_norm_inplace(k2h, kGdpDState, 1e-6f);

                            float *sh = st.gdp_state.data() + state_layer_off + size_t(h) * kGdpVHead * kGdpDState;
                            float *oh = gdp_out_f32.data() + size_t(b) * kGdpDInner + size_t(h) * kGdpVHead;
                            gdp_householder3_head_step(
                                sh, qh, k0h, k1h, k2h, v0h, v1h, v2h,
                                g0_all[b][h],
                                beta_all[b][0u * kGdpHeads + h],
                                beta_all[b][1u * kGdpHeads + h],
                                beta_all[b][2u * kGdpHeads + h],
                                oh);
                        }
                    } else {
                        // Parallelize across (unique_slot, head), running each slot's tokens causally with S[h] L1D-hot!
                        const uint32_t total_jobs = uniq_cnt * kGdpHeads;
                        #pragma omp parallel for schedule(static)
                        for (uint32_t job = 0u; job < total_jobs; ++job) {
                            const uint32_t u = job / kGdpHeads;
                            const uint32_t h = job % kGdpHeads;
                            SeqState &st = *seqs_[uniq_sids[u]];
                            float *sh = st.gdp_state.data() + state_layer_off + size_t(h) * kGdpVHead * kGdpDState;
                            for (uint32_t idx = 0u; idx < slot_b_len[u]; ++idx) {
                                const uint32_t b = slot_b_list[u][idx];
                                float *mb = gdp_mixed.data() + size_t(b) * kGdpChannels;

                                float *qh  = mb + size_t(h) * kGdpDState;
                                float *k0h = mb + kGdpQDim + (0u * kGdpHeads + h) * kGdpDState;
                                float *k1h = mb + kGdpQDim + (1u * kGdpHeads + h) * kGdpDState;
                                float *k2h = mb + kGdpQDim + (2u * kGdpHeads + h) * kGdpDState;
                                const float *v0h = mb + kGdpQDim + kGdpKDim + (0u * kGdpHeads + h) * kGdpVHead;
                                const float *v1h = mb + kGdpQDim + kGdpKDim + (1u * kGdpHeads + h) * kGdpVHead;
                                const float *v2h = mb + kGdpQDim + kGdpKDim + (2u * kGdpHeads + h) * kGdpVHead;

                                l2_norm_inplace(qh,  kGdpDState, 1e-6f);
                                l2_norm_inplace(k0h, kGdpDState, 1e-6f);
                                l2_norm_inplace(k1h, kGdpDState, 1e-6f);
                                l2_norm_inplace(k2h, kGdpDState, 1e-6f);

                                float *oh = gdp_out_f32.data() + size_t(b) * kGdpDInner + size_t(h) * kGdpVHead;
                                gdp_householder3_head_step(
                                    sh, qh, k0h, k1h, k2h, v0h, v1h, v2h,
                                    g0_all[b][h],
                                    beta_all[b][0u * kGdpHeads + h],
                                    beta_all[b][1u * kGdpHeads + h],
                                    beta_all[b][2u * kGdpHeads + h],
                                    oh);
                            }
                        }
                    }

                    // Post-gate (SiLU(wg @ x)) + per-head weightless RMSNorm + ssm_norm -> BF16
                    for (uint32_t b = 0u; b < B; ++b) {
                        float *ob = gdp_out_f32.data() + size_t(b) * kGdpDInner;
                        gdp_post_gate_norm(ob, gdp_gate.data() + size_t(b) * kGdpDInner,
                                           lw.ssm_norm.data(), kGdpHeads, kGdpVHead, rms_eps_);
                        f32_to_bf16_avx512(ob, gdp_out_bf16.data() + size_t(b) * kGdpDInner, kGdpDInner);
                    }
                    prof_.cpu_attn_ms += ms_since(ta);
                }

                // 4x Blackhole TP=4: K-sharded attn_output [3072 x 384/ch]
                {
                    const auto td = Clock::now();
                    tp4_.exec_kshard_to_f32(lw.run_wo, gdp_out_bf16.data(), kGdpDInner, kDim, B, attn_out.data());
                    prof_.bh_dense_ms += ms_since(td);
                }
            } else {
                // Sparse NoPE MQA + 4-head Lightning Indexer
                {
                    const auto td = Clock::now();
                    tp4_.exec_col_to_f32(lw.run_qkv, cur_bf16.data(), kDim, kMqaQkvChip, B, mqa_qkv.data());
                    prof_.bh_dense_ms += ms_since(td);
                }

                {
                    const auto ta = Clock::now();
                    const uint32_t mi = lw.mqa_idx;
                    std::array<std::vector<uint32_t>, kMaxBatchSlots> sel_lists;
                    std::array<bool, kMaxBatchSlots> use_sparse{};

                    // 1. Unpack Q, store K & V and Indexer K into per-slot caches (distinct positions -> causal-safe)
                    for (uint32_t b = 0u; b < B; ++b) {
                        const uint32_t sid = slot_ids[b];
                        const uint32_t pos = pos_arr[b];
                        SeqState &st = *seqs_[sid];
                        ensure_slot_kv_cap(st, mi, pos + 1u);

                        float *qb = mqa_q.data() + size_t(b) * kMqaQDim;
                        alignas(64) float kf[kMqaHeadDim], vf[kMqaHeadDim];
                        for (uint32_t c = 0u; c < kChips; ++c) {
                            const float *sc = mqa_qkv.data() + (size_t(b) * kChips + c) * kMqaQkvChip;
                            std::memcpy(qb + c * (kMqaQDim / kChips),    sc,          (kMqaQDim / kChips) * sizeof(float));
                            std::memcpy(kf + c * (kMqaHeadDim / kChips), sc + 1024u,  (kMqaHeadDim / kChips) * sizeof(float));
                            std::memcpy(vf + c * (kMqaHeadDim / kChips), sc + 1088u,  (kMqaHeadDim / kChips) * sizeof(float));
                        }
                        f32_to_bf16_avx512(kf, st.k_cache[mi].data() + size_t(pos) * kMqaHeadDim, kMqaHeadDim);
                        f32_to_bf16_avx512(vf, st.v_cache[mi].data() + size_t(pos) * kMqaHeadDim, kMqaHeadDim);

                        // Always compute & store Indexer K = LayerNorm(indexer.attn_k @ x)
                        const float *xb = cur.data() + size_t(b) * kDim;
                        alignas(64) float ik_raw[kIdxDim], ik_ln[kIdxDim];
                        for (uint32_t r = 0u; r < kIdxDim; ++r) {
                            ik_raw[r] = dot_f32_avx512(lw.idx_k_w.data() + size_t(r) * kDim, xb, kDim);
                        }
                        layer_norm_f32(ik_raw, lw.idx_k_norm.data(), lw.idx_k_norm_b.data(), ik_ln, kIdxDim, ln_eps_);
                        f32_to_bf16_avx512(ik_ln, st.idx_k_cache[mi].data() + size_t(pos) * kIdxDim, kIdxDim);
                    }

                    // 2. Run 4-head Lightning Indexer for any token with causal n_kv = pos + 1 > 2048
                    const float idx_w_scale = 1.0f / std::sqrt(float(kIdxHeads * kIdxDim));
                    for (uint32_t b = 0u; b < B; ++b) {
                        const uint32_t pos = pos_arr[b];
                        const uint32_t n_kv = pos + 1u;
                        if (n_kv <= kIdxTopK) {
                            use_sparse[b] = false;
                            continue;
                        }
                        use_sparse[b] = true;
                        const SeqState &st = *seqs_[slot_ids[b]];
                        const float *xb = cur.data() + size_t(b) * kDim;
                        alignas(64) float xq_ln[kDim];
                        layer_norm_f32(xb, lw.idx_q_norm.data(), lw.idx_q_norm_b.data(), xq_ln, kDim, ln_eps_);

                        alignas(64) float iq[kIdxHeads * kIdxDim];
                        #pragma omp parallel for schedule(static)
                        for (uint32_t r = 0u; r < kIdxHeads * kIdxDim; ++r) {
                            iq[r] = dot_f32_avx512(lw.idx_q_w.data() + size_t(r) * kDim, xq_ln, kDim);
                        }
                        float iw[kIdxHeads];
                        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                            iw[h] = dot_f32_avx512(lw.idx_proj_w.data() + size_t(h) * kDim, xb, kDim) * idx_w_scale;
                        }
                        sel_lists[b].resize(kIdxTopK);
                        indexer_score_topk_bf16(iq, iw, st.idx_k_cache[mi].data(), n_kv, kIdxTopK, sel_lists[b].data());
                    }

                    // 3. Parallel NoPE MQA Attention across B x 8 groups of 2 heads (shares K/V across 2 Q heads!)
                    constexpr uint32_t kHg = 2u;
                    constexpr uint32_t kGroups = kMqaHeads / kHg; // 8 groups/token -> 8..128 parallel jobs!
                    const float attn_scale = 1.0f / std::sqrt(float(kMqaHeadDim)); // 0.0625f
                    const uint32_t total_jobs = B * kGroups;
                    #pragma omp parallel for schedule(static)
                    for (uint32_t job = 0u; job < total_jobs; ++job) {
                        const uint32_t b = job / kGroups;
                        const uint32_t g = job % kGroups;
                        const uint32_t h0 = g * kHg;
                        const uint32_t pos_q = pos_arr[b];
                        const SeqState &st = *seqs_[slot_ids[b]];
                        const uint16_t *kc = st.k_cache[mi].data();
                        const uint16_t *vc = st.v_cache[mi].data();

                        const float *q0 = mqa_q.data() + size_t(b) * kMqaQDim + size_t(h0 + 0u) * kMqaHeadDim;
                        const float *q1 = mqa_q.data() + size_t(b) * kMqaQDim + size_t(h0 + 1u) * kMqaHeadDim;

                        const bool sparse = use_sparse[b];
                        const uint32_t n_sel = sparse ? uint32_t(sel_lists[b].size()) : (pos_q + 1u);
                        const uint32_t *sel_ptr = sparse ? sel_lists[b].data() : nullptr;

                        alignas(64) float sc0[kIdxTopK], sc1[kIdxTopK];
                        alignas(64) float pw0[kIdxTopK], pw1[kIdxTopK];
                        float mx0 = -1e30f, mx1 = -1e30f;

                        // Pass 1: Q·K^T sharing each BF16 K row across both Q heads
                        for (uint32_t i = 0u; i < n_sel; ++i) {
                            const uint32_t p = sparse ? sel_ptr[i] : i;
                            const uint16_t *kp = kc + size_t(p) * kMqaHeadDim;
                            float d0 = 0.0f, d1 = 0.0f;
#if defined(__AVX512F__)
                            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                            for (uint32_t d = 0u; d < kMqaHeadDim; d += 16u) {
                                const __m512 vk = _mm512_castsi512_ps(_mm512_slli_epi32(
                                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kp + d))), 16));
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d), vk, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + d), vk, a1);
                            }
                            d0 = _mm512_reduce_add_ps(a0) * attn_scale;
                            d1 = _mm512_reduce_add_ps(a1) * attn_scale;
#else
                            for (uint32_t d = 0u; d < kMqaHeadDim; ++d) {
                                const float kv = bf16_to_f32_scalar(kp[d]);
                                d0 += q0[d] * kv;
                                d1 += q1[d] * kv;
                            }
                            d0 *= attn_scale;
                            d1 *= attn_scale;
#endif
                            sc0[i] = d0; if (d0 > mx0) mx0 = d0;
                            sc1[i] = d1; if (d1 > mx1) mx1 = d1;
                        }

                        // Pass 2: Vectorized Softmax
                        float sum0 = 0.0f, sum1 = 0.0f;
                        exp_sub_max_avx512(sc0, mx0, pw0, n_sel, sum0);
                        exp_sub_max_avx512(sc1, mx1, pw1, n_sel, sum1);
                        const float inv0 = 1.0f / sum0, inv1 = 1.0f / sum1;
                        for (uint32_t i = 0u; i < n_sel; ++i) { pw0[i] *= inv0; pw1[i] *= inv1; }

                        // Pass 3: P·V sharing each BF16 V row across both Q heads
                        alignas(64) float acc0[kMqaHeadDim]{}, acc1[kMqaHeadDim]{};
#if defined(__AVX512F__)
                        for (uint32_t i = 0u; i < n_sel; ++i) {
                            const uint32_t p = sparse ? sel_ptr[i] : i;
                            const uint16_t *vp = vc + size_t(p) * kMqaHeadDim;
                            const __m512 vp0 = _mm512_set1_ps(pw0[i]);
                            const __m512 vp1 = _mm512_set1_ps(pw1[i]);
                            for (uint32_t d = 0u; d < kMqaHeadDim; d += 16u) {
                                const __m512 vv = _mm512_castsi512_ps(_mm512_slli_epi32(
                                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(vp + d))), 16));
                                _mm512_store_ps(acc0 + d, _mm512_fmadd_ps(vp0, vv, _mm512_load_ps(acc0 + d)));
                                _mm512_store_ps(acc1 + d, _mm512_fmadd_ps(vp1, vv, _mm512_load_ps(acc1 + d)));
                            }
                        }
#else
                        for (uint32_t i = 0u; i < n_sel; ++i) {
                            const uint32_t p = sparse ? sel_ptr[i] : i;
                            const uint16_t *vp = vc + size_t(p) * kMqaHeadDim;
                            const float w0 = pw0[i], w1 = pw1[i];
                            for (uint32_t d = 0u; d < kMqaHeadDim; ++d) {
                                const float vv = bf16_to_f32_scalar(vp[d]);
                                acc0[d] += w0 * vv;
                                acc1[d] += w1 * vv;
                            }
                        }
#endif
                        f32_to_bf16_avx512(acc0, mqa_o_bf16.data() + (size_t(b) * kMqaHeads + h0 + 0u) * kMqaHeadDim, kMqaHeadDim);
                        f32_to_bf16_avx512(acc1, mqa_o_bf16.data() + (size_t(b) * kMqaHeads + h0 + 1u) * kMqaHeadDim, kMqaHeadDim);
                    }
                    prof_.cpu_attn_ms += ms_since(ta);
                }

                // 4x Blackhole TP=4: K-sharded attn_output [3072 x 1024/ch]
                {
                    const auto td = Clock::now();
                    tp4_.exec_kshard_to_f32(lw.run_wo, mqa_o_bf16.data(), kMqaQDim, kDim, B, attn_out.data());
                    prof_.bh_dense_ms += ms_since(td);
                }
            }

            // 2c. Write attn_out into 3-stream Wide Residual
            {
                const auto tc = Clock::now();
                for (uint32_t b = 0u; b < B; ++b) {
                    wide_res_write(streams.data() + size_t(b) * kStreams * kDim,
                                   lw.hc_attn_mix.data(), lw.hc_attn_write.data(),
                                   attn_out.data() + size_t(b) * kDim, kDim);
                }
                prof_.cpu_misc_ms += ms_since(tc);
            }

            // 2d. FFN Sub-block (skipped on the 8 attention-only layers)
            if (!lw.has_ffn) continue;

            // Read cur = read(hc_ffn_read, ffn_norm) from UPDATED streams
            {
                const auto tc = Clock::now();
                for (uint32_t b = 0u; b < B; ++b) {
                    float *cb = cur.data() + size_t(b) * kDim;
                    wide_res_read(streams.data() + size_t(b) * kStreams * kDim,
                                  lw.hc_ffn_read.data(), lw.ffn_norm.data(), cb, kDim, rms_eps_);
                    f32_to_bf16_avx512(cb, cur_bf16.data() + size_t(b) * kDim, kDim);
                }
                prof_.cpu_misc_ms += ms_since(tc);
            }

            if (lw.has_moe) {
                // Fused Router (128/ch) + Latent Down (192/ch) from `shortcut` (1 doorbell!)
                {
                    const auto td = Clock::now();
                    tp4_.exec_col_to_f32(lw.run_rtr_ldn, sc_bf16.data(), kDim, kRtrLdnChip, B, rtr_ldn_out.data());
                    prof_.bh_dense_ms += ms_since(td);
                }

                // Build deduplicated BhMoeExpertEntry list across B tokens (max 16 * 10 = 160 entries!)
                BhMoeExpertEntry ment[kMaxBatchSlots * kTopK];
                uint32_t n_ment = 0u;
                {
                    const auto tc = Clock::now();
                    int16_t gmap[kExperts];
                    std::memset(gmap, 0xFF, sizeof(gmap));
                    uint32_t ids[kTopK];
                    float wts[kTopK];
                    for (uint32_t b = 0u; b < B; ++b) {
                        float *rb = rtr_lg.data() + size_t(b) * kExperts;
                        float *lb = latent_f32.data() + size_t(b) * kMoELatent;
                        for (uint32_t c = 0u; c < kChips; ++c) {
                            const float *sc = rtr_ldn_out.data() + (size_t(b) * kChips + c) * kRtrLdnChip;
                            std::memcpy(rb + c * (kExperts / kChips),   sc,          (kExperts / kChips) * sizeof(float));
                            std::memcpy(lb + c * (kMoELatent / kChips), sc + 128u,   (kMoELatent / kChips) * sizeof(float));
                        }
                        f32_to_bf16_avx512(lb, latent_bf16.data() + size_t(b) * kMoELatent, kMoELatent);

                        route_topk_sigmoid_score(rb, lw.router_bias.data(), kExperts, kTopK,
                                                 routed_scale_, routed_norm_, router_bias_on_logits_, ids, wts);
                        for (uint32_t q = 0u; q < kTopK; ++q) {
                            const uint32_t e = ids[q];
                            const uint32_t gid = lw.moe_idx * kExperts + e;
                            int16_t idx = gmap[e];
                            if (idx < 0) {
                                idx = int16_t(n_ment++);
                                gmap[e] = idx;
                                auto &en = ment[idx];
                                en = BhMoeExpertEntry{};
                                const bool is_hot = (gid < n_hot_);
                                en.run_gu = is_hot ? Tp4Accel::kRunHotGu : Tp4Accel::kRunColdGu;
                                en.run_dn = is_hot ? Tp4Accel::kRunHotDn : Tp4Accel::kRunColdDn;
                                const uint32_t sl_e = is_hot ? gid : (gid - n_hot_);
                                const uint32_t st_e = is_hot ? hot_st : cold_st;
                                en.dram_delta_gu = uint32_t(uint64_t(sl_e) * st_e);
                                en.dram_delta_dn = uint32_t(uint64_t(sl_e) * st_e);
                            }
                            auto &en = ment[idx];
                            en.tok_idx[en.n_tok] = uint8_t(b);
                            en.weight[en.n_tok] = wts[q];
                            ++en.n_tok;
                        }
                    }
                    prof_.cpu_misc_ms += ms_since(tc);
                }

                // 4x Blackhole TP=4 Hardware-SFPU Squared-ReLU Clamp16 MoE (single_up=true, dim=768!)
                {
                    const auto tm = Clock::now();
                    tp4_.exec_moe_layer_tp4(latent_bf16.data(), B, ment, n_ment, routed_lat.data(),
                                            0.0f, nullptr, kMoELatent, BH_MOE_FLAG_ACT_RELU2);
                    prof_.bh_moe_ms += ms_since(tm);
                }

                // RMSNorm(ffn_routed_norm) on routed latent [B, 768] -> BF16
                {
                    const auto tc = Clock::now();
                    for (uint32_t b = 0u; b < B; ++b) {
                        rms_norm_f32_to_bf16_avx512(routed_lat.data() + size_t(b) * kMoELatent,
                                                    lw.ffn_routed_norm.data(),
                                                    routed_lat_bf16.data() + size_t(b) * kMoELatent,
                                                    kMoELatent, rms_eps_);
                    }
                    prof_.cpu_misc_ms += ms_since(tc);
                }

                // 4x Blackhole TP=4: ffn_latent_up [768 -> 3072] + Shared Expert [3072 -> 4096 -> 3072]
                {
                    const auto td = Clock::now();
                    tp4_.exec_col_to_f32(lw.run_latent_up, routed_lat_bf16.data(), kMoELatent, kDim / kChips, B, routed_out.data());
                    tp4_.exec_col_to_f32(lw.run_sh_up, cur_bf16.data(), kDim, kExpInterChip, B, sh_h.data());
                    prof_.bh_dense_ms += ms_since(td);
                }
                {
                    const auto tc = Clock::now();
                    const size_t n_sh = size_t(B) * kExpInter;
                    #pragma omp parallel for schedule(static) if (n_sh >= 8192u)
                    for (size_t i = 0u; i < n_sh; ++i) {
                        sh_h_bf16[i] = f32_to_bf16_scalar(act_relu2_clamp16(sh_h[i]));
                    }
                    prof_.cpu_misc_ms += ms_since(tc);
                }
                {
                    const auto td = Clock::now();
                    tp4_.exec_kshard_to_f32(lw.run_sh_dn, sh_h_bf16.data(), kExpInter, kDim, B, ffn_out.data());
                    prof_.bh_dense_ms += ms_since(td);
                }
                {
                    const auto tc = Clock::now();
                    add_f32_inplace_avx512(ffn_out.data(), routed_out.data(), size_t(B) * kDim);
                    prof_.cpu_misc_ms += ms_since(tc);
                }
            } else {
                // Dense Squared-ReLU Clamp16 FFN (layers 0, 1, 38, 39: 3072 -> 12288 -> 3072)
                {
                    const auto td = Clock::now();
                    tp4_.exec_col_to_f32(lw.run_ffn_up, cur_bf16.data(), kDim, kDenseInterChip, B, dense_h.data());
                    prof_.bh_dense_ms += ms_since(td);
                }
                {
                    const auto tc = Clock::now();
                    const size_t n_dn = size_t(B) * kDenseInter;
                    #pragma omp parallel for schedule(static) if (n_dn >= 8192u)
                    for (size_t i = 0u; i < n_dn; ++i) {
                        dense_h_bf16[i] = f32_to_bf16_scalar(act_relu2_clamp16(dense_h[i]));
                    }
                    prof_.cpu_misc_ms += ms_since(tc);
                }
                {
                    const auto td = Clock::now();
                    tp4_.exec_kshard_to_f32(lw.run_ffn_dn, dense_h_bf16.data(), kDenseInter, kDim, B, ffn_out.data());
                    prof_.bh_dense_ms += ms_since(td);
                }
            }

            // Write ffn_out into 3-stream Wide Residual
            {
                const auto tc = Clock::now();
                for (uint32_t b = 0u; b < B; ++b) {
                    wide_res_write(streams.data() + size_t(b) * kStreams * kDim,
                                   lw.hc_ffn_mix.data(), lw.hc_ffn_write.data(),
                                   ffn_out.data() + size_t(b) * kDim, kDim);
                }
                prof_.cpu_misc_ms += ms_since(tc);
            }
        }

        // Advance seq_len for all touched slots
        if (all_distinct) {
            for (uint32_t b = 0u; b < B; ++b) seqs_[slot_ids[b]]->seq_len = pos_arr[b] + 1u;
        } else {
            for (uint32_t b = 0u; b < B; ++b) {
                SeqState &st = *seqs_[slot_ids[b]];
                if (pos_arr[b] + 1u > st.seq_len) st.seq_len = pos_arr[b] + 1u;
            }
        }

        // 3. Final Head Read (hc_head_read + output_norm) + 4-chip LM Head (65536 rows/chip)
        if (compute_head) {
            const auto th = Clock::now();
            for (uint32_t b = 0u; b < B; ++b) {
                float *cb = cur.data() + size_t(b) * kDim;
                wide_res_read(streams.data() + size_t(b) * kStreams * kDim,
                              hc_head_read_.data(), out_norm_.data(), cb, kDim, rms_eps_);
                f32_to_bf16_avx512(cb, cur_bf16.data() + size_t(b) * kDim, kDim);
            }
            if (sample_temp > 0.0f && top64_out != nullptr) {
                tp4_.exec_head_top64_tp4(run_lm_head_, cur_bf16.data(), kDim, kVocabChip, B,
                                         sample_temp, sample_top_p, sample_top_k, sample_min_p, top64_out);
                if (greedy_out != nullptr) {
                    for (uint32_t b = 0u; b < B; ++b) {
                        greedy_out[b] = (top64_out[b].count > 0u) ? top64_out[b].ids[0] : 0u;
                    }
                }
            } else if (greedy_out != nullptr) {
                tp4_.exec_head_argmax_tp4(run_lm_head_, cur_bf16.data(), kDim, kVocabChip, B, nullptr, greedy_out);
            }
            prof_.bh_head_ms += ms_since(th);
        }

        prof_.total_ms += ms_since(t_all0);
        prof_.rounds++;
        prof_.tokens += B;
    }

    // -------------------------------------------------------------------------
    // Single-Sequence Prefill + Autoregressive generate() (CLI & --serve GEN)
    // -------------------------------------------------------------------------
    GenStats generate(const std::vector<int32_t> &prompt_ids, uint32_t max_new,
                      const SamplingParams &sp = SamplingParams{},
                      const std::function<bool(int32_t)> &on_token = nullptr,
                      const std::vector<int32_t> &stop_ids = {}) {
        using Clock = std::chrono::steady_clock;
        GenStats st{};
        if (prompt_ids.empty() || max_new == 0u) return st;

        auto is_stop = [&](int32_t tok) {
            if (tok == int32_t(eos_)) return true;
            for (int32_t s : stop_ids) if (tok == s) return true;
            return false;
        };

        slot_open(0u);
        uint64_t rng = sp.seeded ? sp.seed : 0x9E3779B97F4A7C15ull;

        const auto tp0 = Clock::now();
        uint32_t first_tok = 0u;
        TopKLogits64 top64[8]{};
        const uint32_t n_p = uint32_t(prompt_ids.size());
        constexpr uint32_t kPfChunk = 8u;
        for (uint32_t p = 0u; p < n_p; p += kPfChunk) {
            const uint32_t ch = std::min(kPfChunk, n_p - p);
            const bool last = (p + ch == n_p);
            uint32_t sids[8]{};
            uint32_t g_arr[8]{};
            forward_multi_seq(sids, prompt_ids.data() + p, ch, last, last ? g_arr : nullptr,
                              (last && sp.temperature > 0.0) ? top64 : nullptr,
                              float(sp.temperature), float(sp.top_p), uint32_t(sp.top_k), float(sp.min_p));
            if (last) {
                first_tok = (sp.temperature > 0.0 && top64[ch - 1u].count > 0u)
                                ? top64[ch - 1u].sample(rng)
                                : g_arr[ch - 1u];
            }
        }
        st.prefill_ms = ms_since(tp0);

        if (is_stop(int32_t(first_tok))) {
            st.hit_eos = true;
            return st;
        }
        st.generated.push_back(int32_t(first_tok));
        if (on_token && !on_token(int32_t(first_tok))) return st;

        const auto td0 = Clock::now();
        int32_t cur_tok = int32_t(first_tok);
        for (uint32_t step = 1u; step < max_new; ++step) {
            uint32_t sid = 0u, g = 0u;
            TopKLogits64 t64{};
            forward_multi_seq(&sid, &cur_tok, 1u, true, &g,
                              sp.temperature > 0.0 ? &t64 : nullptr,
                              float(sp.temperature), float(sp.top_p), uint32_t(sp.top_k), float(sp.min_p));
            const int32_t nt = (sp.temperature > 0.0 && t64.count > 0u) ? int32_t(t64.sample(rng)) : int32_t(g);
            if (is_stop(nt)) {
                st.hit_eos = true;
                break;
            }
            st.generated.push_back(nt);
            cur_tok = nt;
            if (on_token && !on_token(nt)) break;
        }
        st.decode_ms = ms_since(td0);
        return st;
    }

    // -------------------------------------------------------------------------
    // Continuous Batching Benchmark (B = 1..16 concurrent requests)
    // -------------------------------------------------------------------------
    BatchBenchResult run_continuous_batch_bench(const std::vector<std::vector<int32_t>> &prompts,
                                                uint32_t B, uint32_t max_new) {
        using Clock = std::chrono::steady_clock;
        if (B == 0u || B > kMaxBatchSlots) throw std::invalid_argument("nemochonk batch_bench: B in 1..16");
        if (prompts.empty()) throw std::invalid_argument("nemochonk batch_bench: empty prompts");
        BatchBenchResult res{};
        res.B = B;
        res.generated.resize(B);
        std::vector<int32_t> cur_toks(B, 0);
        std::vector<bool> done(B, false);

        const auto tp0 = Clock::now();
        for (uint32_t b = 0u; b < B; ++b) {
            slot_open(b);
            const auto &pr = prompts[b % prompts.size()];
            const uint32_t n_p = uint32_t(pr.size());
            uint32_t first_tok = 0u;
            for (uint32_t p = 0u; p < n_p; p += 8u) {
                const uint32_t ch = std::min(8u, n_p - p);
                const bool last = (p + ch == n_p);
                uint32_t sids[8];
                for (uint32_t i = 0u; i < ch; ++i) sids[i] = b;
                uint32_t g_arr[8]{};
                forward_multi_seq(sids, pr.data() + p, ch, last, last ? g_arr : nullptr);
                if (last) first_tok = g_arr[ch - 1u];
            }
            if (int32_t(first_tok) == int32_t(eos_)) {
                done[b] = true;
            } else {
                res.generated[b].push_back(int32_t(first_tok));
                cur_toks[b] = int32_t(first_tok);
                ++res.total_gen_tokens;
            }
        }
        res.prefill_ms = ms_since(tp0);

        const auto td0 = Clock::now();
        uint32_t dec_toks = 0u;
        for (uint32_t step = 1u; step < max_new; ++step) {
            uint32_t sids[kMaxBatchSlots]{}, map[kMaxBatchSlots]{};
            int32_t toks[kMaxBatchSlots]{};
            uint32_t n_act = 0u;
            for (uint32_t b = 0u; b < B; ++b) {
                if (!done[b]) { sids[n_act] = b; toks[n_act] = cur_toks[b]; map[n_act] = b; ++n_act; }
            }
            if (n_act == 0u) break;
            uint32_t g_out[kMaxBatchSlots]{};
            forward_multi_seq(sids, toks, n_act, true, g_out);
            for (uint32_t i = 0u; i < n_act; ++i) {
                const uint32_t b = map[i];
                const int32_t nt = int32_t(g_out[i]);
                ++dec_toks;
                if (nt == int32_t(eos_)) {
                    done[b] = true;
                    slot_free(b);
                } else {
                    res.generated[b].push_back(nt);
                    cur_toks[b] = nt;
                    ++res.total_gen_tokens;
                }
            }
        }
        res.decode_ms = ms_since(td0);
        for (uint32_t b = 0u; b < B; ++b) slot_free(b);
        res.agg_tok_s = (res.decode_ms > 0.0) ? (1000.0 * double(dec_toks) / res.decode_ms) : 0.0;
        res.user_tok_s = res.agg_tok_s / double(B);
        return res;
    }

private:
    static double ms_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    struct LayerW {
        bool is_gdp = true;
        bool has_ffn = false;
        bool has_moe = false;
        uint32_t gdp_idx = 0u;
        uint32_t mqa_idx = 0u;
        uint32_t moe_idx = 0u;

        // Blackhole TP=4 dense run IDs
        uint32_t run_qkvg = 0u, run_qkv = 0u, run_wo = 0u;
        uint32_t run_ffn_up = 0u, run_ffn_dn = 0u;
        uint32_t run_rtr_ldn = 0u, run_latent_up = 0u, run_sh_up = 0u, run_sh_dn = 0u;

        // Wide Residual & Norms
        std::vector<float> attn_norm, hc_attn_read, hc_attn_write, hc_attn_mix;
        std::vector<float> ffn_norm, hc_ffn_read, hc_ffn_write, hc_ffn_mix;
        std::vector<float> hc_moe_read, ffn_pre_exp_norm, ffn_routed_norm, router_bias;

        // GDP CPU weights
        std::vector<float> ssm_conv1d, ssm_alpha, ssm_beta, ssm_a, ssm_dt_b, ssm_norm;

        // Sparse MQA Indexer CPU weights
        std::vector<float> idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b;
        std::vector<float> idx_q_w, idx_k_w, idx_proj_w;

        // GGUF expert tensor handles (only read during open())
        const GgufTensor *t_up_exps = nullptr, *t_dn_exps = nullptr;
    };

    struct SeqState {
        bool initialized = false;
        bool active = false;
        uint32_t seq_len = 0u;
        // Flat GDP state: [32 GDP layers][24 heads][64 v_head][128 d_state]
        std::vector<float> gdp_state;
        // Flat causal conv1d history: [32 GDP layers][16896 channels][3]
        std::vector<float> conv_hist;
        // Per-MQA-layer BF16 KV & Indexer K caches
        std::array<std::vector<uint16_t>, kMqaLayers> k_cache, v_cache, idx_k_cache;
        std::array<uint32_t, kMqaLayers> kv_cap{};
    };

    void ensure_slot_kv_cap(SeqState &st, uint32_t mi, uint32_t need) {
        if (st.kv_cap[mi] >= need) return;
        uint32_t nxt = std::max(st.kv_cap[mi] * 2u, 2048u);
        while (nxt < need) nxt *= 2u;
        st.k_cache[mi].resize(size_t(nxt) * kMqaHeadDim, 0u);
        st.v_cache[mi].resize(size_t(nxt) * kMqaHeadDim, 0u);
        st.idx_k_cache[mi].resize(size_t(nxt) * kIdxDim, 0u);
        st.kv_cap[mi] = nxt;
    }

    NemoChonkOptions opt_{};
    std::unique_ptr<GgufFile> gguf_;
    Tp4Accel tp4_;
    ProfileStats prof_{};

    uint32_t eos_ = 2u;
    float rms_eps_ = 1e-5f;
    float ln_eps_ = 1e-6f;
    float routed_scale_ = 3.16f;
    float decay_min_ = 0.0f;
    bool routed_norm_ = true;
    bool router_bias_on_logits_ = false;

    uint32_t n_gdp_layers_ = 0u;
    uint32_t n_mqa_layers_ = 0u;
    std::vector<uint32_t> moe_layer_ids_;

    const GgufTensor *embd_ = nullptr;
    size_t embd_rb_ = 0u;
    std::vector<float> out_norm_, hc_head_read_;
    std::vector<LayerW> layers_;
    uint32_t run_lm_head_ = 0u;
    uint32_t n_hot_ = 0u;

    // Heap-allocated per-slot state -> sizeof(NemoChonkTp4Engine) stays tiny (< 4 KiB!)
    std::array<std::unique_ptr<SeqState>, kMaxBatchSlots> seqs_{};
};

} // namespace moduqb2
