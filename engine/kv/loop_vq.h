// SPDX-License-Identifier: Apache-2.0
// ModuQB2 LoopVQ KV Engine (arXiv:2611.05304):
//   - Loop-axis coupled Product Quantization across T_c recurrent depth passes (0.50 / 0.25 BPE; 32x-64x compression)
//   - STE-free exact-gradient Output-KL codebook fine-tuning (exact dKL/ds = p_vq - p_ref & dMSE/dC_V + Adam)
//   - Direct No-RoPE Q·C LUT + Subspace Histogram P·V decode attention (O(M*K*g) value contraction independent of L)
//   - Multi-request SharedCosSinRoPE AVX-512 kernel (register-pinned VFMADDSUB across B=1..16, H=1..64)
#pragma once

#include "cpu_simd.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace moduqb2 {

namespace loopvq_detail {

// 64B-aligned thread-local FP32 scratch buffer (zero heap allocations inside decode loops).
struct AlignedF32Scratch {
    float *ptr = nullptr;
    size_t cap = 0u;

    ~AlignedF32Scratch() {
        std::free(ptr);
    }

    float *ensure(size_t count) {
        if (count > cap) {
            void *p = nullptr;
            const size_t bytes = ((count * sizeof(float)) + 63u) & ~size_t(63u);
            if (::posix_memalign(&p, 64u, bytes) == 0 && p != nullptr) {
                std::free(ptr);
                ptr = static_cast<float *>(p);
                cap = bytes / sizeof(float);
            }
        }
        return ptr;
    }
};

static inline uint32_t exact_log2_pow2(uint32_t k) {
    if (k < 2u || k > 256u || (k & (k - 1u)) != 0u) {
        throw std::invalid_argument("LoopVqIndex: K must be a power of 2 in [2, 256]");
    }
    return static_cast<uint32_t>(std::countr_zero(k));
}

static inline float dot_small_f32(const float *__restrict__ a, const float *__restrict__ b, uint32_t n) noexcept {
    if (n == 4u) {
        return (a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3]);
    }
    if (n == 8u) {
        return ((a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3])) +
               ((a[4] * b[4] + a[5] * b[5]) + (a[6] * b[6] + a[7] * b[7]));
    }
    return dot_f32_avx512(a, b, n);
}

static inline float dist2_f32(const float *__restrict__ a, const float *__restrict__ b, uint32_t n) noexcept {
    uint32_t i = 0u;
    float s = 0.0f;
#if defined(__AVX512F__)
    if (n >= 16u) {
        __m512 acc = _mm512_setzero_ps();
        for (; i + 16u <= n; i += 16u) {
            const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
            acc = _mm512_fmadd_ps(d, d, acc);
        }
        s = _mm512_reduce_add_ps(acc);
    }
#endif
    for (; i < n; ++i) {
        const float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

} // namespace loopvq_detail

// -----------------------------------------------------------------------------
// Configuration & Metrics for STE-Free Output-KL Codebook Fine-Tuning
// -----------------------------------------------------------------------------
struct LoopVqFinetuneConfig {
    uint32_t n_steps = 80u;
    float lr_k       = 4e-2f;
    float lr_v       = 4e-2f;
    float beta1      = 0.9f;
    float beta2      = 0.999f;
    float eps        = 1e-8f;
    float attn_scale = 0.0f; // <= 0 -> defaults to 1.0f / sqrt(head_dim)
};

struct LoopVqFinetuneStats {
    double kl_before  = 0.0;
    double kl_after   = 0.0;
    double mse_before = 0.0;
    double mse_after  = 0.0;
    uint32_t steps_run = 0u;
};

// -----------------------------------------------------------------------------
// LoopVqIndex:
//   Couples T_c recurrent depth passes (e.g. T_c=2 GLM-5.4, T_c=3 Inkling-2-Mini) jointly
//   along the loop axis into M = head_dim / g_chan subspaces of joint dim G_sub = T_c * g_chan
//   with K centroids (log2(K) bits/code).
//
//   Canonical 32x (0.50 BPE) & 64x (0.25 BPE) presets vs BF16 (16 bpe):
//     - Inkling-2-Mini (T_c=3, d=128): g_chan=4, K=64  -> M=32, G_sub=12, 6b/12 = 0.50 BPE (32x)
//     - Inkling-2-Mini (T_c=3, d=128): g_chan=8, K=64  -> M=16, G_sub=24, 6b/24 = 0.25 BPE (64x)
//     - GLM-5.4        (T_c=2, d=128): g_chan=8, K=256 -> M=16, G_sub=16, 8b/16 = 0.50 BPE (32x)
//     - GLM-5.4        (T_c=2, d=128): g_chan=8, K=16  -> M=16, G_sub=16, 4b/16 = 0.25 BPE (64x)
// -----------------------------------------------------------------------------
class LoopVqIndex {
public:
    LoopVqIndex(uint32_t T_c = 3u, uint32_t head_dim = 128u, uint32_t g_chan = 4u, uint32_t K = 64u)
        : T_c_(T_c),
          head_dim_(head_dim),
          g_chan_(g_chan),
          K_(K),
          bits_(loopvq_detail::exact_log2_pow2(K)) {
        if (T_c_ == 0u || head_dim_ == 0u || g_chan_ == 0u || (head_dim_ % g_chan_) != 0u) {
            throw std::invalid_argument("LoopVqIndex: T_c, head_dim, g_chan must be > 0 and g_chan must divide head_dim");
        }
        M_ = head_dim_ / g_chan_;
        G_sub_ = T_c_ * g_chan_;
        const size_t cb_elems = size_t(T_c_) * M_ * K_ * g_chan_;
        ck_.assign(cb_elems, 0.0f);
        cv_.assign(cb_elems, 0.0f);
    }

    // Production model presets (exact 32x / 64x compression vs BF16)
    static LoopVqIndex make_inkling2_mini_050bpe(uint32_t head_dim = 128u) {
        return LoopVqIndex(3u, head_dim, 4u, 64u);   // G_sub=12, 6b -> 0.50 BPE (32x)
    }
    static LoopVqIndex make_inkling2_mini_025bpe(uint32_t head_dim = 128u) {
        return LoopVqIndex(3u, head_dim, 8u, 64u);   // G_sub=24, 6b -> 0.25 BPE (64x)
    }
    static LoopVqIndex make_glm54_050bpe(uint32_t head_dim = 128u) {
        return LoopVqIndex(2u, head_dim, 8u, 256u);  // G_sub=16, 8b -> 0.50 BPE (32x)
    }
    static LoopVqIndex make_glm54_025bpe(uint32_t head_dim = 128u) {
        return LoopVqIndex(2u, head_dim, 8u, 16u);   // G_sub=16, 4b -> 0.25 BPE (64x)
    }

    uint32_t num_passes()     const noexcept { return T_c_; }
    uint32_t head_dim()       const noexcept { return head_dim_; }
    uint32_t chan_group_dim() const noexcept { return g_chan_; }
    uint32_t subspace_dim()   const noexcept { return G_sub_; }
    uint32_t num_subspaces()  const noexcept { return M_; }
    uint32_t num_centroids()  const noexcept { return K_; }
    uint32_t bits_per_code()  const noexcept { return bits_; }
    bool     is_fitted()      const noexcept { return fitted_; }

    float    bpe() const noexcept { return float(bits_) / float(G_sub_); }
    uint32_t packed_row_bytes() const noexcept { return (M_ * bits_ + 7u) / 8u; }
    uint32_t bf16_row_bytes()   const noexcept { return T_c_ * head_dim_ * 2u; }
    float    compression_ratio_vs_bf16() const noexcept {
        return float(bf16_row_bytes()) / float(packed_row_bytes());
    }
    size_t   lut_bytes() const noexcept { return size_t(M_) * K_ * sizeof(float); }
    size_t   codebook_elems() const noexcept { return ck_.size(); }

    size_t cb_offset(uint32_t p, uint32_t m, uint32_t k) const noexcept {
        return (((size_t(p) * M_ + m) * K_) + k) * g_chan_;
    }
    const float *ck_ptr(uint32_t p, uint32_t m, uint32_t k) const noexcept { return ck_.data() + cb_offset(p, m, k); }
    float       *ck_ptr(uint32_t p, uint32_t m, uint32_t k)       noexcept { return ck_.data() + cb_offset(p, m, k); }
    const float *cv_ptr(uint32_t p, uint32_t m, uint32_t k) const noexcept { return cv_.data() + cb_offset(p, m, k); }
    float       *cv_ptr(uint32_t p, uint32_t m, uint32_t k)       noexcept { return cv_.data() + cb_offset(p, m, k); }

    const float *codebook_k_data() const noexcept { return ck_.data(); }
    float       *codebook_k_data()       noexcept { return ck_.data(); }
    const float *codebook_v_data() const noexcept { return cv_.data(); }
    float       *codebook_v_data()       noexcept { return cv_.data(); }

    // -------------------------------------------------------------------------
    // 1. Deterministic k-means++ + Lloyd Codebook Fitting along the Loop Axis
    //    keys_tc: [n_tokens][T_c][head_dim] multi-pass K calibration tokens
    //    vals_tc: [n_tokens][T_c][head_dim] multi-pass V calibration tokens (optional if nullptr)
    // -------------------------------------------------------------------------
    void fit_codebook_kmeans(const float *keys_tc,
                             const float *vals_tc,
                             uint32_t n_tokens,
                             int iters = 15) {
        if (keys_tc == nullptr || n_tokens == 0u) {
            throw std::invalid_argument("LoopVqIndex::fit_codebook_kmeans: empty calibration keys");
        }
        fit_one_codebook(keys_tc, n_tokens, iters, 0x4C56514B9E3779B9ull, ck_);
        if (vals_tc != nullptr) {
            fit_one_codebook(vals_tc, n_tokens, iters, 0x4C5651569E3779B9ull, cv_);
        }
        fitted_ = true;
    }

    // -------------------------------------------------------------------------
    // 2. Encode / Decode & Exact Bit-Packing (4b / 6b / 8b -> 0.25 / 0.50 BPE)
    // -------------------------------------------------------------------------
    void encode_k_token(const float *__restrict__ token_k_tc, uint8_t *__restrict__ codes_m_out) const noexcept {
        encode_token_impl(token_k_tc, ck_, codes_m_out);
    }

    void encode_v_token(const float *__restrict__ token_v_tc, uint8_t *__restrict__ codes_m_out) const noexcept {
        encode_token_impl(token_v_tc, cv_, codes_m_out);
    }

    void encode_k_batch(const float *keys_tc, uint32_t n_tokens, uint8_t *codes_out) const noexcept {
        const size_t tok_stride = size_t(T_c_) * head_dim_;
        #pragma omp parallel for schedule(static) if (n_tokens >= 128u)
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            encode_k_token(keys_tc + size_t(t) * tok_stride, codes_out + size_t(t) * M_);
        }
    }

    void encode_v_batch(const float *vals_tc, uint32_t n_tokens, uint8_t *codes_out) const noexcept {
        const size_t tok_stride = size_t(T_c_) * head_dim_;
        #pragma omp parallel for schedule(static) if (n_tokens >= 128u)
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            encode_v_token(vals_tc + size_t(t) * tok_stride, codes_out + size_t(t) * M_);
        }
    }

    void decode_k_pass_token(uint32_t pass, const uint8_t *__restrict__ codes_m,
                             float *__restrict__ dst_head_dim) const noexcept {
        for (uint32_t m = 0u; m < M_; ++m) {
            std::memcpy(dst_head_dim + size_t(m) * g_chan_,
                        ck_ptr(pass, m, codes_m[m]),
                        size_t(g_chan_) * sizeof(float));
        }
    }

    void decode_v_pass_token(uint32_t pass, const uint8_t *__restrict__ codes_m,
                             float *__restrict__ dst_head_dim) const noexcept {
        for (uint32_t m = 0u; m < M_; ++m) {
            std::memcpy(dst_head_dim + size_t(m) * g_chan_,
                        cv_ptr(pass, m, codes_m[m]),
                        size_t(g_chan_) * sizeof(float));
        }
    }

    void decode_k_token_all_passes(const uint8_t *__restrict__ codes_m,
                                   float *__restrict__ dst_tc_head_dim) const noexcept {
        for (uint32_t p = 0u; p < T_c_; ++p) {
            decode_k_pass_token(p, codes_m, dst_tc_head_dim + size_t(p) * head_dim_);
        }
    }

    void decode_v_token_all_passes(const uint8_t *__restrict__ codes_m,
                                   float *__restrict__ dst_tc_head_dim) const noexcept {
        for (uint32_t p = 0u; p < T_c_; ++p) {
            decode_v_pass_token(p, codes_m, dst_tc_head_dim + size_t(p) * head_dim_);
        }
    }

    // Exact bit-packing into packed_row_bytes() achieving true 32x-64x storage footprint.
    void pack_codes_row(const uint8_t *__restrict__ codes_m, uint8_t *__restrict__ packed_out) const noexcept {
        const uint32_t pbytes = packed_row_bytes();
        if (bits_ == 8u) {
            std::memcpy(packed_out, codes_m, M_);
            return;
        }
        if (bits_ == 4u) {
            for (uint32_t i = 0u; i < pbytes; ++i) {
                const uint8_t c0 = codes_m[2u * i] & 0x0Fu;
                const uint8_t c1 = (2u * i + 1u < M_) ? uint8_t(codes_m[2u * i + 1u] & 0x0Fu) : 0u;
                packed_out[i] = uint8_t(c0 | (c1 << 4));
            }
            return;
        }
        if (bits_ == 6u && (M_ % 4u) == 0u) {
            for (uint32_t m = 0u, o = 0u; m < M_; m += 4u, o += 3u) {
                const uint32_t w = (uint32_t(codes_m[m + 0u] & 0x3Fu) << 0)  |
                                   (uint32_t(codes_m[m + 1u] & 0x3Fu) << 6)  |
                                   (uint32_t(codes_m[m + 2u] & 0x3Fu) << 12) |
                                   (uint32_t(codes_m[m + 3u] & 0x3Fu) << 18);
                packed_out[o + 0u] = uint8_t(w & 0xFFu);
                packed_out[o + 1u] = uint8_t((w >> 8) & 0xFFu);
                packed_out[o + 2u] = uint8_t((w >> 16) & 0xFFu);
            }
            return;
        }
        std::memset(packed_out, 0, pbytes);
        uint32_t bit_pos = 0u;
        const uint32_t mask = K_ - 1u;
        for (uint32_t m = 0u; m < M_; ++m) {
            const uint32_t val = uint32_t(codes_m[m]) & mask;
            const uint32_t byte_idx = bit_pos >> 3;
            const uint32_t shift = bit_pos & 7u;
            packed_out[byte_idx] |= uint8_t((val << shift) & 0xFFu);
            if (shift + bits_ > 8u) {
                packed_out[byte_idx + 1u] |= uint8_t(val >> (8u - shift));
            }
            bit_pos += bits_;
        }
    }

    void unpack_codes_row(const uint8_t *__restrict__ packed_in, uint8_t *__restrict__ codes_m_out) const noexcept {
        if (bits_ == 8u) {
            std::memcpy(codes_m_out, packed_in, M_);
            return;
        }
        if (bits_ == 4u) {
            const uint32_t pbytes = packed_row_bytes();
            for (uint32_t i = 0u; i < pbytes; ++i) {
                const uint8_t b = packed_in[i];
                codes_m_out[2u * i] = b & 0x0Fu;
                if (2u * i + 1u < M_) codes_m_out[2u * i + 1u] = b >> 4;
            }
            return;
        }
        if (bits_ == 6u && (M_ % 4u) == 0u) {
            for (uint32_t m = 0u, o = 0u; m < M_; m += 4u, o += 3u) {
                const uint32_t w = uint32_t(packed_in[o + 0u]) |
                                   (uint32_t(packed_in[o + 1u]) << 8) |
                                   (uint32_t(packed_in[o + 2u]) << 16);
                codes_m_out[m + 0u] = uint8_t((w >> 0)  & 0x3Fu);
                codes_m_out[m + 1u] = uint8_t((w >> 6)  & 0x3Fu);
                codes_m_out[m + 2u] = uint8_t((w >> 12) & 0x3Fu);
                codes_m_out[m + 3u] = uint8_t((w >> 18) & 0x3Fu);
            }
            return;
        }
        uint32_t bit_pos = 0u;
        const uint32_t mask = K_ - 1u;
        for (uint32_t m = 0u; m < M_; ++m) {
            const uint32_t byte_idx = bit_pos >> 3;
            const uint32_t shift = bit_pos & 7u;
            uint32_t val = uint32_t(packed_in[byte_idx]) >> shift;
            if (shift + bits_ > 8u) {
                val |= uint32_t(packed_in[byte_idx + 1u]) << (8u - shift);
            }
            codes_m_out[m] = uint8_t(val & mask);
            bit_pos += bits_;
        }
    }

    // -------------------------------------------------------------------------
    // 3. STE-Free Exact Analytical Gradients & Output-KL Codebook Fine-Tuning
    //    Q     : [T_c][n_queries][head_dim] calibration queries
    //    P_ref : [T_c][n_queries][L]        reference attention distributions
    //    O_ref : [T_c][n_queries][head_dim] reference attention outputs
    //    codes_k, codes_v : [L][M]          fixed VQ code assignments (zero STE bias!)
    //
    //    Exact gradients:
    //      dKL(P_ref || P_vq) / ds_t = p_vq[t] - p_ref[t]
    //      dKL / dC_K[p, m, k]       = (scale / (T_c * n_queries)) * sum_i (sum_{t: cK[t,m]==k} (p_vq - p_ref)) * q_{p,i,m}
    //      dMSE / dC_V[p, m, k]      = (2 / (T_c * n_queries * head_dim)) * sum_i H_V[p,i,m,k] * (O_vq - O_ref)_{p,i,m}
    // -------------------------------------------------------------------------
    void compute_exact_output_kl_gradients(const float *Q,
                                           uint32_t n_queries,
                                           const uint8_t *codes_k,
                                           const uint8_t *codes_v,
                                           uint32_t L,
                                           const float *P_ref,
                                           const float *O_ref,
                                           float attn_scale,
                                           std::vector<float> &grad_ck_out,
                                           std::vector<float> &grad_cv_out,
                                           double &kl_out,
                                           double &mse_out) const {
        if (n_queries == 0u || L == 0u) {
            throw std::invalid_argument("LoopVqIndex::compute_exact_output_kl_gradients: empty queries or keys");
        }
        const float scale = (attn_scale > 0.0f) ? attn_scale : (1.0f / std::sqrt(float(head_dim_)));
        grad_ck_out.assign(ck_.size(), 0.0f);
        grad_cv_out.assign(cv_.size(), 0.0f);

        const double n_tot = double(T_c_) * double(n_queries);
        const double kl_norm = 1.0 / n_tot;
        const double mse_norm = 1.0 / (n_tot * double(head_dim_));

        double kl_total = 0.0;
        double mse_total = 0.0;

        #pragma omp parallel for schedule(static) reduction(+:kl_total, mse_total) if (T_c_ > 1u)
        for (uint32_t p = 0u; p < T_c_; ++p) {
            std::vector<double> lut(size_t(M_) * K_);
            std::vector<double> scores(L);
            std::vector<double> p_vq(L);
            std::vector<double> D_k(size_t(M_) * K_);
            std::vector<double> H_v(size_t(M_) * K_);
            std::vector<double> ovq(g_chan_);
            std::vector<double> err_m(g_chan_);

            for (uint32_t qi = 0u; qi < n_queries; ++qi) {
                const float *q = Q + (size_t(p) * n_queries + qi) * head_dim_;
                const float *pref = P_ref + (size_t(p) * n_queries + qi) * L;
                const float *oref = O_ref + (size_t(p) * n_queries + qi) * head_dim_;

                // Build Q·C_K LUT for pass p
                for (uint32_t m = 0u; m < M_; ++m) {
                    const float *qm = q + size_t(m) * g_chan_;
                    for (uint32_t k = 0u; k < K_; ++k) {
                        const float *ck = ck_ptr(p, m, k);
                        double d = 0.0;
                        for (uint32_t r = 0u; r < g_chan_; ++r) d += double(qm[r]) * double(ck[r]);
                        lut[size_t(m) * K_ + k] = d;
                    }
                }

                // Logits & numerically stable softmax in FP64
                double s_max = -std::numeric_limits<double>::infinity();
                for (uint32_t t = 0u; t < L; ++t) {
                    const uint8_t *ck_row = codes_k + size_t(t) * M_;
                    double s = 0.0;
                    for (uint32_t m = 0u; m < M_; ++m) s += lut[size_t(m) * K_ + ck_row[m]];
                    s *= double(scale);
                    scores[t] = s;
                    if (s > s_max) s_max = s;
                }
                double z = 0.0;
                for (uint32_t t = 0u; t < L; ++t) {
                    const double e = std::exp(scores[t] - s_max);
                    p_vq[t] = e;
                    z += e;
                }
                const double inv_z = 1.0 / std::max(z, 1e-30);
                const double log_z = std::log(std::max(z, 1e-30));

                double kl_q = 0.0;
                std::fill(D_k.begin(), D_k.end(), 0.0);
                std::fill(H_v.begin(), H_v.end(), 0.0);

                for (uint32_t t = 0u; t < L; ++t) {
                    const double pv = p_vq[t] * inv_z;
                    const double pr = double(pref[t]);
                    if (pr > 1e-30) {
                        const double log_pv = (scores[t] - s_max) - log_z;
                        kl_q += pr * (std::log(pr) - log_pv);
                    }
                    const double diff = pv - pr;
                    const uint8_t *ck_row = codes_k + size_t(t) * M_;
                    const uint8_t *cv_row = codes_v + size_t(t) * M_;
                    for (uint32_t m = 0u; m < M_; ++m) {
                        D_k[size_t(m) * K_ + ck_row[m]] += diff;
                        H_v[size_t(m) * K_ + cv_row[m]] += pv;
                    }
                }
                kl_total += std::max(0.0, kl_q);

                // Exact dKL / dC_K[p, m, k]
                const double scale_k = double(scale) * kl_norm;
                for (uint32_t m = 0u; m < M_; ++m) {
                    const float *qm = q + size_t(m) * g_chan_;
                    for (uint32_t k = 0u; k < K_; ++k) {
                        const double dk = D_k[size_t(m) * K_ + k];
                        if (dk == 0.0) continue;
                        const double coeff = dk * scale_k;
                        float *g = grad_ck_out.data() + cb_offset(p, m, k);
                        for (uint32_t r = 0u; r < g_chan_; ++r) {
                            g[r] += static_cast<float>(coeff * double(qm[r]));
                        }
                    }
                }

                // Exact O_vq via H_v + exact dMSE / dC_V[p, m, k]
                const double scale_v = 2.0 * mse_norm;
                for (uint32_t m = 0u; m < M_; ++m) {
                    std::fill(ovq.begin(), ovq.end(), 0.0);
                    for (uint32_t k = 0u; k < K_; ++k) {
                        const double hk = H_v[size_t(m) * K_ + k];
                        if (hk == 0.0) continue;
                        const float *cv = cv_ptr(p, m, k);
                        for (uint32_t r = 0u; r < g_chan_; ++r) ovq[r] += hk * double(cv[r]);
                    }
                    const float *om_ref = oref + size_t(m) * g_chan_;
                    for (uint32_t r = 0u; r < g_chan_; ++r) {
                        const double e = ovq[r] - double(om_ref[r]);
                        err_m[r] = e;
                        mse_total += e * e;
                    }
                    for (uint32_t k = 0u; k < K_; ++k) {
                        const double hk = H_v[size_t(m) * K_ + k];
                        if (hk == 0.0) continue;
                        const double coeff = hk * scale_v;
                        float *g = grad_cv_out.data() + cb_offset(p, m, k);
                        for (uint32_t r = 0u; r < g_chan_; ++r) {
                            g[r] += static_cast<float>(coeff * err_m[r]);
                        }
                    }
                }
            }
        }

        kl_out  = kl_total * kl_norm;
        mse_out = mse_total * mse_norm;
    }

    LoopVqFinetuneStats finetune_codebook_output_kl(const float *Q,
                                                    uint32_t n_queries,
                                                    const uint8_t *codes_k,
                                                    const uint8_t *codes_v,
                                                    uint32_t L,
                                                    const float *P_ref,
                                                    const float *O_ref,
                                                    const LoopVqFinetuneConfig &cfg = {}) {
        const size_t n_cb = ck_.size();
        std::vector<float> grad_ck(n_cb, 0.0f), grad_cv(n_cb, 0.0f);
        std::vector<double> mk(n_cb, 0.0), vk(n_cb, 0.0);
        std::vector<double> mv(n_cb, 0.0), vv(n_cb, 0.0);

        LoopVqFinetuneStats stats{};
        double kl_cur = 0.0, mse_cur = 0.0;
        const float scale = (cfg.attn_scale > 0.0f) ? cfg.attn_scale : (1.0f / std::sqrt(float(head_dim_)));

        const double b1 = double(cfg.beta1);
        const double b2 = double(cfg.beta2);
        const double eps = double(cfg.eps);
        double b1_pow = 1.0;
        double b2_pow = 1.0;

        for (uint32_t step = 0u; step < cfg.n_steps; ++step) {
            compute_exact_output_kl_gradients(Q, n_queries, codes_k, codes_v, L,
                                              P_ref, O_ref, scale,
                                              grad_ck, grad_cv, kl_cur, mse_cur);
            if (step == 0u) {
                stats.kl_before = kl_cur;
                stats.mse_before = mse_cur;
            }
            b1_pow *= b1;
            b2_pow *= b2;
            const double inv_bc1 = 1.0 / (1.0 - b1_pow);
            const double inv_bc2 = 1.0 / (1.0 - b2_pow);
            const double step_k = double(cfg.lr_k);
            const double step_v = double(cfg.lr_v);

            for (size_t i = 0u; i < n_cb; ++i) {
                const double gk = double(grad_ck[i]);
                mk[i] = b1 * mk[i] + (1.0 - b1) * gk;
                vk[i] = b2 * vk[i] + (1.0 - b2) * (gk * gk);
                const double mhat_k = mk[i] * inv_bc1;
                const double vhat_k = vk[i] * inv_bc2;
                ck_[i] -= static_cast<float>(step_k * mhat_k / (std::sqrt(vhat_k) + eps));

                const double gv = double(grad_cv[i]);
                mv[i] = b1 * mv[i] + (1.0 - b1) * gv;
                vv[i] = b2 * vv[i] + (1.0 - b2) * (gv * gv);
                const double mhat_v = mv[i] * inv_bc1;
                const double vhat_v = vv[i] * inv_bc2;
                cv_[i] -= static_cast<float>(step_v * mhat_v / (std::sqrt(vhat_v) + eps));
            }
        }

        // Final post-update evaluation
        compute_exact_output_kl_gradients(Q, n_queries, codes_k, codes_v, L,
                                          P_ref, O_ref, scale,
                                          grad_ck, grad_cv, kl_cur, mse_cur);
        if (cfg.n_steps == 0u) {
            stats.kl_before = kl_cur;
            stats.mse_before = mse_cur;
        }
        stats.kl_after = kl_cur;
        stats.mse_after = mse_cur;
        stats.steps_run = cfg.n_steps;
        return stats;
    }

    // -------------------------------------------------------------------------
    // 4. Direct Inkling-2-Mini No-RoPE Decode Attention:
    //    Step 1: Precompute Q·C_K LUT (M x K floats, L1D-resident, zero RoPE!)
    //    Step 2: Pure LUT gather scoring s[t] = scale * sum_m LUT[m][code_k[t][m]] + stable softmax
    //    Step 3: Accumulate subspace centroid probability histograms H[m][k] = sum_{t: code_v[t][m]==k} p[t]
    //    Step 4: Contract O[m*g .. (m+1)*g-1] = sum_k H[m][k] * C_V[pass][m][k] in O(M*K*g) independent of L!
    // -------------------------------------------------------------------------
    void attn_norope_qc_lut_hist_pv(uint32_t pass,
                                    const float *__restrict__ q,
                                    const uint8_t *__restrict__ codes_k,
                                    const uint8_t *__restrict__ codes_v,
                                    uint32_t L,
                                    float attn_scale,
                                    float *__restrict__ out_head_dim) const {
        if (L == 0u) {
            std::memset(out_head_dim, 0, size_t(head_dim_) * sizeof(float));
            return;
        }
        const float scale = (attn_scale > 0.0f) ? attn_scale : (1.0f / std::sqrt(float(head_dim_)));
        const uint32_t M = M_;
        const uint32_t K = K_;
        const uint32_t g = g_chan_;
        const size_t mk = size_t(M) * K;

        // Thread-local 64B-aligned scratch (zero heap allocations inside decode loops).
        static thread_local loopvq_detail::AlignedF32Scratch tl_lut;
        static thread_local loopvq_detail::AlignedF32Scratch tl_scores;
        static thread_local loopvq_detail::AlignedF32Scratch tl_hist;

        float *const lut    = tl_lut.ensure(mk);
        float *const scores = tl_scores.ensure(L);
        float *const hist   = tl_hist.ensure(mk);

        // Step 1: Precompute Q·C_K LUT (M x K floats, e.g. 8-16 KiB -> 100% L1D resident!).
        for (uint32_t m = 0u; m < M; ++m) {
            const float *qm = q + size_t(m) * g;
            float *lm = lut + size_t(m) * K;
            const float *cm_base = ck_ptr(pass, m, 0u);
            for (uint32_t k = 0u; k < K; ++k) {
                lm[k] = loopvq_detail::dot_small_f32(qm, cm_base + size_t(k) * g, g);
            }
        }

        // Helper for 4-way unrolled L1D LUT gather scoring of one range [t0, t1).
        auto score_range = [&](uint32_t t0, uint32_t t1) noexcept -> float {
            float mx = -std::numeric_limits<float>::infinity();
            uint32_t t = t0;
            for (; t + 4u <= t1; t += 4u) {
                const uint8_t *r0 = codes_k + size_t(t + 0u) * M;
                const uint8_t *r1 = codes_k + size_t(t + 1u) * M;
                const uint8_t *r2 = codes_k + size_t(t + 2u) * M;
                const uint8_t *r3 = codes_k + size_t(t + 3u) * M;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                const float *lm = lut;
                for (uint32_t m = 0u; m < M; ++m, lm += K) {
                    s0 += lm[r0[m]];
                    s1 += lm[r1[m]];
                    s2 += lm[r2[m]];
                    s3 += lm[r3[m]];
                }
                s0 *= scale; s1 *= scale; s2 *= scale; s3 *= scale;
                scores[t + 0u] = s0; scores[t + 1u] = s1;
                scores[t + 2u] = s2; scores[t + 3u] = s3;
                if (s0 > mx) mx = s0;
                if (s1 > mx) mx = s1;
                if (s2 > mx) mx = s2;
                if (s3 > mx) mx = s3;
            }
            for (; t < t1; ++t) {
                const uint8_t *r = codes_k + size_t(t) * M;
                float s = 0.0f;
                const float *lm = lut;
                for (uint32_t m = 0u; m < M; ++m, lm += K) s += lm[r[m]];
                s *= scale;
                scores[t] = s;
                if (s > mx) mx = s;
            }
            return mx;
        };

        // Helper for fused exp(s - max_s) + L1D-hot histogram scatter over [t0, t1).
        auto fused_exp_hist_range = [&](uint32_t t0, uint32_t t1, float global_max,
                                        float *__restrict__ h_dst) noexcept -> float {
            constexpr uint32_t kChunk = 256u;
            alignas(64) float ebuf[kChunk];
            float sum_e = 0.0f;
            for (uint32_t b = t0; b < t1; b += kChunk) {
                const uint32_t bn = std::min(kChunk, t1 - b);
                float csum = 0.0f;
                exp_sub_max_avx512(scores + b, global_max, ebuf, bn, csum);
                sum_e += csum;
                for (uint32_t j = 0u; j < bn; ++j) {
                    const float ej = ebuf[j];
                    if (ej == 0.0f) continue;
                    const uint8_t *cv_row = codes_v + size_t(b + j) * M;
                    float *hm = h_dst;
                    uint32_t m = 0u;
                    for (; m + 4u <= M; m += 4u, hm += 4u * K) {
                        hm[0u * K + cv_row[m + 0u]] += ej;
                        hm[1u * K + cv_row[m + 1u]] += ej;
                        hm[2u * K + cv_row[m + 2u]] += ej;
                        hm[3u * K + cv_row[m + 3u]] += ej;
                    }
                    for (; m < M; ++m, hm += K) {
                        hm[cv_row[m]] += ej;
                    }
                }
            }
            return sum_e;
        };

        // Step 2 & Step 3: LUT scoring + stable softmax + subspace probability histograms.
        if (L < 4096u || omp_in_parallel()) {
            std::memset(hist, 0, mk * sizeof(float));
            const float global_max = score_range(0u, L);
            const float sum_e = fused_exp_hist_range(0u, L, global_max, hist);
            const float inv_z = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            size_t i = 0u;
#if defined(__AVX512F__)
            const __m512 vinv = _mm512_set1_ps(inv_z);
            for (; i + 16u <= mk; i += 16u) {
                _mm512_storeu_ps(hist + i, _mm512_mul_ps(_mm512_loadu_ps(hist + i), vinv));
            }
#endif
            for (; i < mk; ++i) hist[i] *= inv_z;
        } else {
            // Single OpenMP parallel region: each thread keeps an L1D-hot local histogram (8-16 KiB).
            constexpr int kMaxThreads = 64;
            float t_max[kMaxThreads];
            float t_sum[kMaxThreads];
            float *t_hists[kMaxThreads];
            int n_threads = 1;
            float global_max = -std::numeric_limits<float>::infinity();
            float inv_z = 0.0f;

            #pragma omp parallel
            {
                const int tid = omp_get_thread_num();
                const int nt = std::min(omp_get_num_threads(), kMaxThreads);
                #pragma omp single
                {
                    n_threads = nt;
                }
                static thread_local loopvq_detail::AlignedF32Scratch tl_local_h;
                float *lh = (tid < kMaxThreads) ? tl_local_h.ensure(mk) : nullptr;
                if (tid < nt) {
                    t_hists[tid] = lh;
                    std::memset(lh, 0, mk * sizeof(float));
                    const uint32_t t0 = uint32_t((size_t(L) * size_t(tid)) / size_t(nt));
                    const uint32_t t1 = uint32_t((size_t(L) * size_t(tid + 1)) / size_t(nt));
                    t_max[tid] = (t0 < t1) ? score_range(t0, t1) : -std::numeric_limits<float>::infinity();
                }

                #pragma omp barrier
                #pragma omp single
                {
                    for (int r = 0; r < n_threads; ++r) {
                        if (t_max[r] > global_max) global_max = t_max[r];
                    }
                }

                if (tid < nt) {
                    const uint32_t t0 = uint32_t((size_t(L) * size_t(tid)) / size_t(nt));
                    const uint32_t t1 = uint32_t((size_t(L) * size_t(tid + 1)) / size_t(nt));
                    t_sum[tid] = (t0 < t1) ? fused_exp_hist_range(t0, t1, global_max, lh) : 0.0f;
                }

                #pragma omp barrier
                #pragma omp single
                {
                    float total_sum = 0.0f;
                    for (int r = 0; r < n_threads; ++r) total_sum += t_sum[r];
                    inv_z = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
                }

                // Parallel AVX-512 reduction of thread-local histograms -> normalized global hist[M][K]
                #pragma omp for schedule(static)
                for (uint32_t m = 0u; m < M; ++m) {
                    const size_t off = size_t(m) * K;
                    float *dst = hist + off;
                    uint32_t k = 0u;
#if defined(__AVX512F__)
                    const __m512 vinv = _mm512_set1_ps(inv_z);
                    for (; k + 16u <= K; k += 16u) {
                        __m512 acc = _mm512_loadu_ps(t_hists[0] + off + k);
                        for (int r = 1; r < n_threads; ++r) {
                            acc = _mm512_add_ps(acc, _mm512_loadu_ps(t_hists[r] + off + k));
                        }
                        _mm512_storeu_ps(dst + k, _mm512_mul_ps(acc, vinv));
                    }
#endif
                    for (; k < K; ++k) {
                        float acc = t_hists[0][off + k];
                        for (int r = 1; r < n_threads; ++r) acc += t_hists[r][off + k];
                        dst[k] = acc * inv_z;
                    }
                }
            }
        }

        // Step 4: Final value contraction O[m*g .. (m+1)*g - 1] = sum_{k=0..K-1} H[m][k] * C_V[pass][m][k]
        // Complexity O(M * K * g) = O(K * head_dim) — completely independent of context length L!
        for (uint32_t m = 0u; m < M; ++m) {
            const float *hm = hist + size_t(m) * K;
            const float *cm_base = cv_ptr(pass, m, 0u);
            float *om = out_head_dim + size_t(m) * g;
            std::memset(om, 0, size_t(g) * sizeof(float));
            if (g == 4u) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) {
                    const float hk = hm[k];
                    if (hk == 0.0f) continue;
                    const float *ck = cm_base + size_t(k) * 4u;
                    a0 += hk * ck[0]; a1 += hk * ck[1];
                    a2 += hk * ck[2]; a3 += hk * ck[3];
                }
                om[0] = a0; om[1] = a1; om[2] = a2; om[3] = a3;
            } else if (g == 8u) {
#if defined(__AVX2__) && defined(__FMA__)
                __m256 acc = _mm256_setzero_ps();
                for (uint32_t k = 0u; k < K; ++k) {
                    const float hk = hm[k];
                    if (hk == 0.0f) continue;
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(hk), _mm256_loadu_ps(cm_base + size_t(k) * 8u), acc);
                }
                _mm256_storeu_ps(om, acc);
#else
                for (uint32_t k = 0u; k < K; ++k) {
                    const float hk = hm[k];
                    if (hk == 0.0f) continue;
                    const float *ck = cm_base + size_t(k) * 8u;
                    for (uint32_t r = 0u; r < 8u; ++r) om[r] += hk * ck[r];
                }
#endif
            } else {
                for (uint32_t k = 0u; k < K; ++k) {
                    const float hk = hm[k];
                    if (hk == 0.0f) continue;
                    const float *ck = cm_base + size_t(k) * g;
                    uint32_t r = 0u;
#if defined(__AVX512F__)
                    const __m512 vhk = _mm512_set1_ps(hk);
                    for (; r + 16u <= g; r += 16u) {
                        _mm512_storeu_ps(om + r, _mm512_fmadd_ps(vhk, _mm512_loadu_ps(ck + r), _mm512_loadu_ps(om + r)));
                    }
#endif
                    for (; r < g; ++r) om[r] += hk * ck[r];
                }
            }
        }
    }

    // Histogram P·V stage only (given precomputed attention probabilities p[0..L-1])
    // for isolated P·V latency microbenchmarking vs dense BF16 P·V!
    void hist_pv_only(uint32_t pass,
                      const float *__restrict__ probs,
                      const uint8_t *__restrict__ codes_v,
                      uint32_t L,
                      float *__restrict__ out_head_dim) const {
        if (L == 0u) {
            std::memset(out_head_dim, 0, size_t(head_dim_) * sizeof(float));
            return;
        }
        const uint32_t M = M_;
        const uint32_t K = K_;
        const uint32_t g = g_chan_;
        const size_t mk = size_t(M) * K;

        static thread_local loopvq_detail::AlignedF32Scratch tl_hist;
        float *const hist = tl_hist.ensure(mk);

        if (L < 4096u || omp_in_parallel()) {
            std::memset(hist, 0, mk * sizeof(float));
            for (uint32_t t = 0u; t < L; ++t) {
                const float pt = probs[t];
                if (pt == 0.0f) continue;
                const uint8_t *cv_row = codes_v + size_t(t) * M;
                float *hm = hist;
                uint32_t m = 0u;
                for (; m + 8u <= M; m += 8u, hm += 8u * K) {
                    uint64_t cw = 0ull;
                    std::memcpy(&cw, cv_row + m, sizeof(uint64_t));
                    hm[0u * K + ((cw >> 0)  & 0xFFu)] += pt;
                    hm[1u * K + ((cw >> 8)  & 0xFFu)] += pt;
                    hm[2u * K + ((cw >> 16) & 0xFFu)] += pt;
                    hm[3u * K + ((cw >> 24) & 0xFFu)] += pt;
                    hm[4u * K + ((cw >> 32) & 0xFFu)] += pt;
                    hm[5u * K + ((cw >> 40) & 0xFFu)] += pt;
                    hm[6u * K + ((cw >> 48) & 0xFFu)] += pt;
                    hm[7u * K + ((cw >> 56) & 0xFFu)] += pt;
                }
                for (; m < M; ++m, hm += K) hm[cv_row[m]] += pt;
            }
        } else {
            constexpr int kMaxThreads = 64;
            float *t_hists[kMaxThreads];
            int n_threads = 1;
            #pragma omp parallel
            {
                const int tid = omp_get_thread_num();
                const int nt = std::min(omp_get_num_threads(), kMaxThreads);
                if (tid == 0) n_threads = nt;
                static thread_local loopvq_detail::AlignedF32Scratch tl_lh;
                float *lh = (tid < kMaxThreads) ? tl_lh.ensure(mk) : nullptr;
                if (tid < nt) {
                    t_hists[tid] = lh;
                    std::memset(lh, 0, mk * sizeof(float));
                    const uint32_t t0 = uint32_t((size_t(L) * size_t(tid)) / size_t(nt));
                    const uint32_t t1 = uint32_t((size_t(L) * size_t(tid + 1)) / size_t(nt));
                    for (uint32_t t = t0; t < t1; ++t) {
                        const float pt = probs[t];
                        if (pt == 0.0f) continue;
                        const uint8_t *cv_row = codes_v + size_t(t) * M;
                        float *hm = lh;
                        uint32_t m = 0u;
                        for (; m + 8u <= M; m += 8u, hm += 8u * K) {
                            uint64_t cw = 0ull;
                            std::memcpy(&cw, cv_row + m, sizeof(uint64_t));
                            hm[0u * K + ((cw >> 0)  & 0xFFu)] += pt;
                            hm[1u * K + ((cw >> 8)  & 0xFFu)] += pt;
                            hm[2u * K + ((cw >> 16) & 0xFFu)] += pt;
                            hm[3u * K + ((cw >> 24) & 0xFFu)] += pt;
                            hm[4u * K + ((cw >> 32) & 0xFFu)] += pt;
                            hm[5u * K + ((cw >> 40) & 0xFFu)] += pt;
                            hm[6u * K + ((cw >> 48) & 0xFFu)] += pt;
                            hm[7u * K + ((cw >> 56) & 0xFFu)] += pt;
                        }
                        for (; m < M; ++m, hm += K) hm[cv_row[m]] += pt;
                    }
                }
            }
            // Fast AVX-512 reduction of thread-local L1D histograms (zero inner OpenMP barrier!)
            size_t i = 0u;
#if defined(__AVX512F__)
            for (; i + 16u <= mk; i += 16u) {
                __m512 acc = _mm512_loadu_ps(t_hists[0] + i);
                for (int r = 1; r < n_threads; ++r) {
                    acc = _mm512_add_ps(acc, _mm512_loadu_ps(t_hists[r] + i));
                }
                _mm512_storeu_ps(hist + i, acc);
            }
#endif
            for (; i < mk; ++i) {
                float acc = t_hists[0][i];
                for (int r = 1; r < n_threads; ++r) acc += t_hists[r][i];
                hist[i] = acc;
            }
        }

        for (uint32_t m = 0u; m < M; ++m) {
            const float *hm = hist + size_t(m) * K;
            const float *cm_base = cv_ptr(pass, m, 0u);
            float *om = out_head_dim + size_t(m) * g;
            std::memset(om, 0, size_t(g) * sizeof(float));
            if (g == 4u) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) {
                    const float hk = hm[k];
                    if (hk == 0.0f) continue;
                    const float *ck = cm_base + size_t(k) * 4u;
                    a0 += hk * ck[0]; a1 += hk * ck[1];
                    a2 += hk * ck[2]; a3 += hk * ck[3];
                }
                om[0] = a0; om[1] = a1; om[2] = a2; om[3] = a3;
            } else if (g == 8u) {
#if defined(__AVX2__) && defined(__FMA__)
                __m256 acc = _mm256_setzero_ps();
                for (uint32_t k = 0u; k < K; ++k) {
                    const float hk = hm[k];
                    if (hk == 0.0f) continue;
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(hk), _mm256_loadu_ps(cm_base + size_t(k) * 8u), acc);
                }
                _mm256_storeu_ps(om, acc);
#else
                for (uint32_t k = 0u; k < K; ++k) {
                    const float hk = hm[k];
                    if (hk == 0.0f) continue;
                    const float *ck = cm_base + size_t(k) * 8u;
                    for (uint32_t r = 0u; r < 8u; ++r) om[r] += hk * ck[r];
                }
#endif
            } else {
                for (uint32_t k = 0u; k < K; ++k) {
                    const float hk = hm[k];
                    if (hk == 0.0f) continue;
                    const float *ck = cm_base + size_t(k) * g;
                    for (uint32_t r = 0u; r < g; ++r) om[r] += hk * ck[r];
                }
            }
        }
    }

private:
    void fit_one_codebook(const float *tokens_tc, uint32_t n_tokens, int iters,
                          uint64_t seed_salt, std::vector<float> &cb_out) const {
        const size_t tok_stride = size_t(T_c_) * head_dim_;

        #pragma omp parallel for schedule(static)
        for (uint32_t m = 0u; m < M_; ++m) {
            // Pack contiguous [n_tokens][G_sub] coupled vectors along loop axis for L1/L2 locality.
            std::vector<float> sub(size_t(n_tokens) * G_sub_);
            for (uint32_t n = 0u; n < n_tokens; ++n) {
                const float *src_tok = tokens_tc + size_t(n) * tok_stride;
                float *dst = sub.data() + size_t(n) * G_sub_;
                for (uint32_t p = 0u; p < T_c_; ++p) {
                    std::memcpy(dst + size_t(p) * g_chan_,
                                src_tok + size_t(p) * head_dim_ + size_t(m) * g_chan_,
                                size_t(g_chan_) * sizeof(float));
                }
            }

            std::vector<float> cent(size_t(K_) * G_sub_, 0.0f);
            uint64_t rng = seed_salt ^ (uint64_t(m) * 0xBF58476D1CE4E5B9ull);
            auto next_u64 = [&]() noexcept -> uint64_t {
                rng += 0x9E3779B97F4A7C15ull;
                uint64_t z = rng;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                return z ^ (z >> 31);
            };

            // Deterministic k-means++ initialization
            if (n_tokens <= K_) {
                for (uint32_t k = 0u; k < K_; ++k) {
                    std::memcpy(cent.data() + size_t(k) * G_sub_,
                                sub.data() + size_t(k % n_tokens) * G_sub_,
                                size_t(G_sub_) * sizeof(float));
                }
            } else {
                const uint32_t c0 = uint32_t(next_u64() % n_tokens);
                std::memcpy(cent.data(), sub.data() + size_t(c0) * G_sub_, size_t(G_sub_) * sizeof(float));
                std::vector<float> min_d2(n_tokens, std::numeric_limits<float>::max());
                for (uint32_t k = 1u; k < K_; ++k) {
                    const float *prev = cent.data() + size_t(k - 1u) * G_sub_;
                    double total = 0.0;
                    for (uint32_t n = 0u; n < n_tokens; ++n) {
                        const float d2 = loopvq_detail::dist2_f32(sub.data() + size_t(n) * G_sub_, prev, G_sub_);
                        if (d2 < min_d2[n]) min_d2[n] = d2;
                        total += double(min_d2[n]);
                    }
                    uint32_t chosen = uint32_t(next_u64() % n_tokens);
                    if (total > 0.0) {
                        const double target = (double(next_u64() >> 11) * (1.0 / 9007199254740992.0)) * total;
                        double acc = 0.0;
                        chosen = n_tokens - 1u;
                        for (uint32_t n = 0u; n < n_tokens; ++n) {
                            acc += double(min_d2[n]);
                            if (acc >= target) {
                                chosen = n;
                                break;
                            }
                        }
                    }
                    std::memcpy(cent.data() + size_t(k) * G_sub_,
                                sub.data() + size_t(chosen) * G_sub_,
                                size_t(G_sub_) * sizeof(float));
                }
            }

            // Lloyd refinement with dead-centroid re-seeding
            std::vector<float> sum(size_t(K_) * G_sub_, 0.0f);
            std::vector<uint32_t> cnt(K_, 0u);
            std::vector<float> pt_err(n_tokens, 0.0f);

            const int n_iters = std::max(0, iters);
            for (int it = 0; it < n_iters; ++it) {
                std::fill(sum.begin(), sum.end(), 0.0f);
                std::fill(cnt.begin(), cnt.end(), 0u);
                for (uint32_t n = 0u; n < n_tokens; ++n) {
                    const float *xn = sub.data() + size_t(n) * G_sub_;
                    float best_d = std::numeric_limits<float>::max();
                    uint32_t best_k = 0u;
                    for (uint32_t k = 0u; k < K_; ++k) {
                        const float d = loopvq_detail::dist2_f32(xn, cent.data() + size_t(k) * G_sub_, G_sub_);
                        if (d < best_d) {
                            best_d = d;
                            best_k = k;
                        }
                    }
                    pt_err[n] = best_d;
                    cnt[best_k] += 1u;
                    float *sk = sum.data() + size_t(best_k) * G_sub_;
                    for (uint32_t r = 0u; r < G_sub_; ++r) sk[r] += xn[r];
                }
                for (uint32_t k = 0u; k < K_; ++k) {
                    if (cnt[k] > 0u) {
                        const float inv = 1.0f / float(cnt[k]);
                        const float *sk = sum.data() + size_t(k) * G_sub_;
                        float *ck = cent.data() + size_t(k) * G_sub_;
                        for (uint32_t r = 0u; r < G_sub_; ++r) ck[r] = sk[r] * inv;
                    } else if (n_tokens >= K_) {
                        uint32_t worst_n = 0u;
                        float worst_e = -1.0f;
                        for (uint32_t n = 0u; n < n_tokens; ++n) {
                            if (pt_err[n] > worst_e) {
                                worst_e = pt_err[n];
                                worst_n = n;
                            }
                        }
                        std::memcpy(cent.data() + size_t(k) * G_sub_,
                                    sub.data() + size_t(worst_n) * G_sub_,
                                    size_t(G_sub_) * sizeof(float));
                        pt_err[worst_n] = -1.0f;
                    }
                }
            }

            // Scatter joint centroids into pass-sliced layout [T_c][M][K][g_chan]
            for (uint32_t p = 0u; p < T_c_; ++p) {
                for (uint32_t k = 0u; k < K_; ++k) {
                    std::memcpy(cb_out.data() + cb_offset(p, m, k),
                                cent.data() + size_t(k) * G_sub_ + size_t(p) * g_chan_,
                                size_t(g_chan_) * sizeof(float));
                }
            }
        }
    }

    void encode_token_impl(const float *__restrict__ token_tc,
                           const std::vector<float> &cb,
                           uint8_t *__restrict__ codes_m_out) const noexcept {
        for (uint32_t m = 0u; m < M_; ++m) {
            float best_d = std::numeric_limits<float>::max();
            uint32_t best_k = 0u;
            for (uint32_t k = 0u; k < K_; ++k) {
                float d2 = 0.0f;
                for (uint32_t p = 0u; p < T_c_; ++p) {
                    const float *xp = token_tc + size_t(p) * head_dim_ + size_t(m) * g_chan_;
                    const float *cp = cb.data() + cb_offset(p, m, k);
                    for (uint32_t r = 0u; r < g_chan_; ++r) {
                        const float df = xp[r] - cp[r];
                        d2 += df * df;
                    }
                }
                if (d2 < best_d) {
                    best_d = d2;
                    best_k = k;
                }
            }
            codes_m_out[m] = uint8_t(best_k);
        }
    }

    uint32_t T_c_      = 3u;
    uint32_t head_dim_ = 128u;
    uint32_t g_chan_   = 4u;
    uint32_t M_        = 32u;
    uint32_t G_sub_    = 12u;
    uint32_t K_        = 64u;
    uint32_t bits_     = 6u;
    bool     fitted_   = false;
    std::vector<float> ck_; // [T_c][M][K][g_chan]
    std::vector<float> cv_; // [T_c][M][K][g_chan]
};

// -----------------------------------------------------------------------------
// SharedCosSinRoPE:
//   Multi-request batched CosSin RoPE kernel sharing pre-gathered cos/sin pointers across
//   batched requests B=1..16 and heads H=1..64.
//   Pins vcos & vsin into AVX-512 ZMM registers ONCE per request and rotates all H heads via
//   VFMADDSUB231PS / VFMSUBADD231PS — bit-exact (0 ULP) vs FMA scalar reference!
// -----------------------------------------------------------------------------
class SharedCosSinRoPE {
public:
    static constexpr uint32_t kPageShift = 10u; // 1024 positions per page
    static constexpr uint32_t kPageSize  = 1u << kPageShift;
    static constexpr uint32_t kMaxPos    = 1048576u + 4096u;
    static constexpr uint32_t kNumPages  = (kMaxPos + kPageSize - 1u) >> kPageShift;

    SharedCosSinRoPE() = default;

    void init(uint32_t rope_dim = 64u, double theta = 10000.0) {
        if (rope_dim == 0u || (rope_dim & 1u) != 0u) {
            throw std::invalid_argument("SharedCosSinRoPE::init: rope_dim must be a positive even integer");
        }
        rope_dim_ = rope_dim;
        inv_freq_.resize(rope_dim_ / 2u);
        for (uint32_t i = 0u; i < rope_dim_ / 2u; ++i) {
            inv_freq_[i] = 1.0 / std::pow(theta, double(2u * i) / double(rope_dim_));
        }
        pages_.clear();
        pages_.resize(kNumPages);
        // Eagerly populate first 16 pages (16,384 positions) for zero cold latency.
        for (uint32_t pg = 0u; pg < 16u; ++pg) ensure_page(pg);
    }

    uint32_t rope_dim() const noexcept { return rope_dim_; }
    const double *inv_freq() const noexcept { return inv_freq_.data(); }

    const float *row(uint32_t pos) {
        const uint32_t pg = pos >> kPageShift;
        if (pg >= pages_.size()) {
            throw std::out_of_range("SharedCosSinRoPE::row: position exceeds cache capacity");
        }
        const float *base = pages_[pg].get();
        if (__builtin_expect(base == nullptr, 0)) base = ensure_page(pg);
        return base + size_t(pos & (kPageSize - 1u)) * rope_dim_;
    }

    // Resolve and deduplicate shared cos/sin pointers once for a batch of B requests.
    void gather_batch_ptrs(const uint32_t *positions, uint32_t B, const float **cs_ptrs_out) {
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t pos = positions[b];
            const float *found = nullptr;
            for (uint32_t prev = 0u; prev < b; ++prev) {
                if (positions[prev] == pos) {
                    found = cs_ptrs_out[prev];
                    break;
                }
            }
            cs_ptrs_out[b] = found ? found : row(pos);
        }
    }

    // Batched register-pinned AVX-512 Shared CosSin RoPE across B requests x H heads.
    //   x_bh        : [B][H][head_dim] FP32 tensor modified in-place
    //   rope_offset : starting channel within head_dim (0 for full-head, head_dim-rope_dim for MLA tail)
    //   cs_ptrs     : [B] pre-gathered shared pointers to [rope_dim] interleaved [c0, s0, c1, s1, ...]
    static inline void apply_shared_cossin_batch_avx512(float *__restrict__ x_bh,
                                                        uint32_t B,
                                                        uint32_t H,
                                                        uint32_t head_dim,
                                                        uint32_t rope_dim,
                                                        uint32_t rope_offset,
                                                        const float *const *__restrict__ cs_ptrs,
                                                        bool inverse = false) noexcept {
        if (B == 0u || H == 0u || rope_dim == 0u) return;

#if defined(__AVX512F__)
        // Fast path 1: rope_dim == 64 (pins 4 vcos + 4 vsin = 8 ZMMs ONCE per request across all H heads!)
        if (rope_dim == 64u) {
            for (uint32_t b = 0u; b < B; ++b) {
                const float *cs = cs_ptrs[b];
                const __m512 vcs0 = _mm512_loadu_ps(cs + 0u);
                const __m512 vcs1 = _mm512_loadu_ps(cs + 16u);
                const __m512 vcs2 = _mm512_loadu_ps(cs + 32u);
                const __m512 vcs3 = _mm512_loadu_ps(cs + 48u);
                const __m512 c0 = _mm512_moveldup_ps(vcs0), s0 = _mm512_movehdup_ps(vcs0);
                const __m512 c1 = _mm512_moveldup_ps(vcs1), s1 = _mm512_movehdup_ps(vcs1);
                const __m512 c2 = _mm512_moveldup_ps(vcs2), s2 = _mm512_movehdup_ps(vcs2);
                const __m512 c3 = _mm512_moveldup_ps(vcs3), s3 = _mm512_movehdup_ps(vcs3);

                float *req_base = x_bh + size_t(b) * H * head_dim + rope_offset;
                if (!inverse) {
                    for (uint32_t h = 0u; h < H; ++h) {
                        float *xh = req_base + size_t(h) * head_dim;
                        const __m512 x0 = _mm512_loadu_ps(xh + 0u);
                        const __m512 x1 = _mm512_loadu_ps(xh + 16u);
                        const __m512 x2 = _mm512_loadu_ps(xh + 32u);
                        const __m512 x3 = _mm512_loadu_ps(xh + 48u);
                        _mm512_storeu_ps(xh + 0u,  _mm512_fmaddsub_ps(x0, c0, _mm512_mul_ps(_mm512_permute_ps(x0, 0xB1), s0)));
                        _mm512_storeu_ps(xh + 16u, _mm512_fmaddsub_ps(x1, c1, _mm512_mul_ps(_mm512_permute_ps(x1, 0xB1), s1)));
                        _mm512_storeu_ps(xh + 32u, _mm512_fmaddsub_ps(x2, c2, _mm512_mul_ps(_mm512_permute_ps(x2, 0xB1), s2)));
                        _mm512_storeu_ps(xh + 48u, _mm512_fmaddsub_ps(x3, c3, _mm512_mul_ps(_mm512_permute_ps(x3, 0xB1), s3)));
                    }
                } else {
                    for (uint32_t h = 0u; h < H; ++h) {
                        float *xh = req_base + size_t(h) * head_dim;
                        const __m512 x0 = _mm512_loadu_ps(xh + 0u);
                        const __m512 x1 = _mm512_loadu_ps(xh + 16u);
                        const __m512 x2 = _mm512_loadu_ps(xh + 32u);
                        const __m512 x3 = _mm512_loadu_ps(xh + 48u);
                        _mm512_storeu_ps(xh + 0u,  _mm512_fmsubadd_ps(x0, c0, _mm512_mul_ps(_mm512_permute_ps(x0, 0xB1), s0)));
                        _mm512_storeu_ps(xh + 16u, _mm512_fmsubadd_ps(x1, c1, _mm512_mul_ps(_mm512_permute_ps(x1, 0xB1), s1)));
                        _mm512_storeu_ps(xh + 32u, _mm512_fmsubadd_ps(x2, c2, _mm512_mul_ps(_mm512_permute_ps(x2, 0xB1), s2)));
                        _mm512_storeu_ps(xh + 48u, _mm512_fmsubadd_ps(x3, c3, _mm512_mul_ps(_mm512_permute_ps(x3, 0xB1), s3)));
                    }
                }
            }
            return;
        }

        // Fast path 2: rope_dim == 128 (pins 8 vcos + 8 vsin = 16 ZMMs ONCE per request across all H heads!)
        if (rope_dim == 128u) {
            for (uint32_t b = 0u; b < B; ++b) {
                const float *cs = cs_ptrs[b];
                const __m512 vcs0 = _mm512_loadu_ps(cs + 0u),  vcs1 = _mm512_loadu_ps(cs + 16u);
                const __m512 vcs2 = _mm512_loadu_ps(cs + 32u), vcs3 = _mm512_loadu_ps(cs + 48u);
                const __m512 vcs4 = _mm512_loadu_ps(cs + 64u), vcs5 = _mm512_loadu_ps(cs + 80u);
                const __m512 vcs6 = _mm512_loadu_ps(cs + 96u), vcs7 = _mm512_loadu_ps(cs + 112u);
                const __m512 c0 = _mm512_moveldup_ps(vcs0), s0 = _mm512_movehdup_ps(vcs0);
                const __m512 c1 = _mm512_moveldup_ps(vcs1), s1 = _mm512_movehdup_ps(vcs1);
                const __m512 c2 = _mm512_moveldup_ps(vcs2), s2 = _mm512_movehdup_ps(vcs2);
                const __m512 c3 = _mm512_moveldup_ps(vcs3), s3 = _mm512_movehdup_ps(vcs3);
                const __m512 c4 = _mm512_moveldup_ps(vcs4), s4 = _mm512_movehdup_ps(vcs4);
                const __m512 c5 = _mm512_moveldup_ps(vcs5), s5 = _mm512_movehdup_ps(vcs5);
                const __m512 c6 = _mm512_moveldup_ps(vcs6), s6 = _mm512_movehdup_ps(vcs6);
                const __m512 c7 = _mm512_moveldup_ps(vcs7), s7 = _mm512_movehdup_ps(vcs7);

                float *req_base = x_bh + size_t(b) * H * head_dim + rope_offset;
                if (!inverse) {
                    for (uint32_t h = 0u; h < H; ++h) {
                        float *xh = req_base + size_t(h) * head_dim;
                        const __m512 x0 = _mm512_loadu_ps(xh + 0u),  x1 = _mm512_loadu_ps(xh + 16u);
                        const __m512 x2 = _mm512_loadu_ps(xh + 32u), x3 = _mm512_loadu_ps(xh + 48u);
                        const __m512 x4 = _mm512_loadu_ps(xh + 64u), x5 = _mm512_loadu_ps(xh + 80u);
                        const __m512 x6 = _mm512_loadu_ps(xh + 96u), x7 = _mm512_loadu_ps(xh + 112u);
                        _mm512_storeu_ps(xh + 0u,   _mm512_fmaddsub_ps(x0, c0, _mm512_mul_ps(_mm512_permute_ps(x0, 0xB1), s0)));
                        _mm512_storeu_ps(xh + 16u,  _mm512_fmaddsub_ps(x1, c1, _mm512_mul_ps(_mm512_permute_ps(x1, 0xB1), s1)));
                        _mm512_storeu_ps(xh + 32u,  _mm512_fmaddsub_ps(x2, c2, _mm512_mul_ps(_mm512_permute_ps(x2, 0xB1), s2)));
                        _mm512_storeu_ps(xh + 48u,  _mm512_fmaddsub_ps(x3, c3, _mm512_mul_ps(_mm512_permute_ps(x3, 0xB1), s3)));
                        _mm512_storeu_ps(xh + 64u,  _mm512_fmaddsub_ps(x4, c4, _mm512_mul_ps(_mm512_permute_ps(x4, 0xB1), s4)));
                        _mm512_storeu_ps(xh + 80u,  _mm512_fmaddsub_ps(x5, c5, _mm512_mul_ps(_mm512_permute_ps(x5, 0xB1), s5)));
                        _mm512_storeu_ps(xh + 96u,  _mm512_fmaddsub_ps(x6, c6, _mm512_mul_ps(_mm512_permute_ps(x6, 0xB1), s6)));
                        _mm512_storeu_ps(xh + 112u, _mm512_fmaddsub_ps(x7, c7, _mm512_mul_ps(_mm512_permute_ps(x7, 0xB1), s7)));
                    }
                } else {
                    for (uint32_t h = 0u; h < H; ++h) {
                        float *xh = req_base + size_t(h) * head_dim;
                        const __m512 x0 = _mm512_loadu_ps(xh + 0u),  x1 = _mm512_loadu_ps(xh + 16u);
                        const __m512 x2 = _mm512_loadu_ps(xh + 32u), x3 = _mm512_loadu_ps(xh + 48u);
                        const __m512 x4 = _mm512_loadu_ps(xh + 64u), x5 = _mm512_loadu_ps(xh + 80u);
                        const __m512 x6 = _mm512_loadu_ps(xh + 96u), x7 = _mm512_loadu_ps(xh + 112u);
                        _mm512_storeu_ps(xh + 0u,   _mm512_fmsubadd_ps(x0, c0, _mm512_mul_ps(_mm512_permute_ps(x0, 0xB1), s0)));
                        _mm512_storeu_ps(xh + 16u,  _mm512_fmsubadd_ps(x1, c1, _mm512_mul_ps(_mm512_permute_ps(x1, 0xB1), s1)));
                        _mm512_storeu_ps(xh + 32u,  _mm512_fmsubadd_ps(x2, c2, _mm512_mul_ps(_mm512_permute_ps(x2, 0xB1), s2)));
                        _mm512_storeu_ps(xh + 48u,  _mm512_fmsubadd_ps(x3, c3, _mm512_mul_ps(_mm512_permute_ps(x3, 0xB1), s3)));
                        _mm512_storeu_ps(xh + 64u,  _mm512_fmsubadd_ps(x4, c4, _mm512_mul_ps(_mm512_permute_ps(x4, 0xB1), s4)));
                        _mm512_storeu_ps(xh + 80u,  _mm512_fmsubadd_ps(x5, c5, _mm512_mul_ps(_mm512_permute_ps(x5, 0xB1), s5)));
                        _mm512_storeu_ps(xh + 96u,  _mm512_fmsubadd_ps(x6, c6, _mm512_mul_ps(_mm512_permute_ps(x6, 0xB1), s6)));
                        _mm512_storeu_ps(xh + 112u, _mm512_fmsubadd_ps(x7, c7, _mm512_mul_ps(_mm512_permute_ps(x7, 0xB1), s7)));
                    }
                }
            }
            return;
        }

        // General AVX-512 path for arbitrary even rope_dim
        for (uint32_t b = 0u; b < B; ++b) {
            const float *cs = cs_ptrs[b];
            float *req_base = x_bh + size_t(b) * H * head_dim + rope_offset;
            uint32_t d = 0u;
            for (; d + 16u <= rope_dim; d += 16u) {
                const __m512 vcs = _mm512_loadu_ps(cs + d);
                const __m512 vc = _mm512_moveldup_ps(vcs);
                const __m512 vs = _mm512_movehdup_ps(vcs);
                if (!inverse) {
                    for (uint32_t h = 0u; h < H; ++h) {
                        float *xh = req_base + size_t(h) * head_dim + d;
                        const __m512 vx = _mm512_loadu_ps(xh);
                        _mm512_storeu_ps(xh, _mm512_fmaddsub_ps(vx, vc, _mm512_mul_ps(_mm512_permute_ps(vx, 0xB1), vs)));
                    }
                } else {
                    for (uint32_t h = 0u; h < H; ++h) {
                        float *xh = req_base + size_t(h) * head_dim + d;
                        const __m512 vx = _mm512_loadu_ps(xh);
                        _mm512_storeu_ps(xh, _mm512_fmsubadd_ps(vx, vc, _mm512_mul_ps(_mm512_permute_ps(vx, 0xB1), vs)));
                    }
                }
            }
            for (; d < rope_dim; d += 2u) {
                const float c = cs[d], s = cs[d + 1u];
                for (uint32_t h = 0u; h < H; ++h) {
                    float *xh = req_base + size_t(h) * head_dim + d;
                    const float a = xh[0], bv = xh[1];
                    if (!inverse) {
                        xh[0] = std::fmaf(a, c, -(bv * s));
                        xh[1] = std::fmaf(bv, c,  (a * s));
                    } else {
                        xh[0] = std::fmaf(a, c,  (bv * s));
                        xh[1] = std::fmaf(bv, c, -(a * s));
                    }
                }
            }
        }
#else
        apply_per_request_scalar(x_bh, B, H, head_dim, rope_dim, rope_offset, cs_ptrs, inverse);
#endif
    }

    // Convenience batch apply resolving shared pointers directly from positions[B].
    void apply_batch_avx512(float *__restrict__ x_bh,
                            uint32_t B,
                            uint32_t H,
                            uint32_t head_dim,
                            uint32_t rope_offset,
                            const uint32_t *positions,
                            bool inverse = false) {
        const float *ptrs_stack[32];
        std::vector<const float *> ptrs_heap;
        const float **ptrs = ptrs_stack;
        if (B > 32u) {
            ptrs_heap.resize(B);
            ptrs = ptrs_heap.data();
        }
        gather_batch_ptrs(positions, B, ptrs);
        apply_shared_cossin_batch_avx512(x_bh, B, H, head_dim, rope_dim_, rope_offset, ptrs, inverse);
    }

    // Bit-exact scalar reference (unshared per-head table loads) for verification & speedup comparison.
    static inline void apply_per_request_scalar(float *__restrict__ x_bh,
                                                uint32_t B,
                                                uint32_t H,
                                                uint32_t head_dim,
                                                uint32_t rope_dim,
                                                uint32_t rope_offset,
                                                const float *const *__restrict__ cs_ptrs,
                                                bool inverse = false) noexcept {
        for (uint32_t b = 0u; b < B; ++b) {
            const float *cs = cs_ptrs[b];
            for (uint32_t h = 0u; h < H; ++h) {
                float *xh = x_bh + (size_t(b) * H + h) * head_dim + rope_offset;
                for (uint32_t i = 0u; i < rope_dim / 2u; ++i) {
                    const float a = xh[2u * i + 0u];
                    const float bv = xh[2u * i + 1u];
                    const float c = cs[2u * i + 0u];
                    const float s = cs[2u * i + 1u];
                    if (!inverse) {
                        xh[2u * i + 0u] = std::fmaf(a, c, -(bv * s));
                        xh[2u * i + 1u] = std::fmaf(bv, c,  (a * s));
                    } else {
                        xh[2u * i + 0u] = std::fmaf(a, c,  (bv * s));
                        xh[2u * i + 1u] = std::fmaf(bv, c, -(a * s));
                    }
                }
            }
        }
    }

    // Bit-exact naive per-request trig RoPE reference (computes cos/sin per head).
    void apply_per_request_trig_scalar(float *__restrict__ x_bh,
                                       uint32_t B,
                                       uint32_t H,
                                       uint32_t head_dim,
                                       uint32_t rope_offset,
                                       const uint32_t *positions,
                                       bool inverse = false) const noexcept {
        for (uint32_t b = 0u; b < B; ++b) {
            const double pos_d = double(positions[b]);
            for (uint32_t h = 0u; h < H; ++h) {
                float *xh = x_bh + (size_t(b) * H + h) * head_dim + rope_offset;
                for (uint32_t i = 0u; i < rope_dim_ / 2u; ++i) {
                    const double ang = pos_d * inv_freq_[i];
                    const float c = static_cast<float>(std::cos(ang));
                    const float s = static_cast<float>(std::sin(ang));
                    const float a = xh[2u * i + 0u];
                    const float bv = xh[2u * i + 1u];
                    if (!inverse) {
                        xh[2u * i + 0u] = std::fmaf(a, c, -(bv * s));
                        xh[2u * i + 1u] = std::fmaf(bv, c,  (a * s));
                    } else {
                        xh[2u * i + 0u] = std::fmaf(a, c,  (bv * s));
                        xh[2u * i + 1u] = std::fmaf(bv, c, -(a * s));
                    }
                }
            }
        }
    }

private:
    const float *ensure_page(uint32_t pg) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!pages_[pg]) {
            auto buf = std::make_unique<float[]>(size_t(kPageSize) * rope_dim_);
            const uint32_t p0 = pg << kPageShift;
            for (uint32_t off = 0u; off < kPageSize; ++off) {
                float *dst = buf.get() + size_t(off) * rope_dim_;
                const double pos_d = double(p0 + off);
                for (uint32_t i = 0u; i < rope_dim_ / 2u; ++i) {
                    const double ang = pos_d * inv_freq_[i];
                    dst[2u * i + 0u] = static_cast<float>(std::cos(ang));
                    dst[2u * i + 1u] = static_cast<float>(std::sin(ang));
                }
            }
            pages_[pg] = std::move(buf);
        }
        return pages_[pg].get();
    }

    uint32_t rope_dim_ = 64u;
    std::vector<double> inv_freq_;
    std::vector<std::unique_ptr<float[]>> pages_;
    std::mutex mu_;
};

// Free-function alias for SharedCosSinRoPE::apply_shared_cossin_batch_avx512.
static inline void apply_shared_cossin_batch_avx512(float *__restrict__ x_bh,
                                                    uint32_t B,
                                                    uint32_t H,
                                                    uint32_t head_dim,
                                                    uint32_t rope_dim,
                                                    uint32_t rope_offset,
                                                    const float *const *__restrict__ cs_ptrs,
                                                    bool inverse = false) noexcept {
    SharedCosSinRoPE::apply_shared_cossin_batch_avx512(
        x_bh, B, H, head_dim, rope_dim, rope_offset, cs_ptrs, inverse);
}

} // namespace moduqb2
