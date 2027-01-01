// SPDX-License-Identifier: Apache-2.0
// ModuQB2 TaSQ-VQ8 1M Sparse Indexer (K=256, g=8, 18 B/row, 64 KiB L1 codebook; ICLR 2027 arXiv:2610.03027)
// and Zen 5 AVX-512 Stage-1 L3-Resident Pilot (NoPE-64 Binary VPOPCNTDQ + K=64 VBMI vpermi2b/vpermb LUT).
#pragma once

#include "cpu_simd.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace moduqb2 {

// -----------------------------------------------------------------------------
// IEEE-754 Binary16 (FP16) scalar helpers for TaSQ-VQ8 per-row RMS scale (2 B)
// -----------------------------------------------------------------------------
static inline uint16_t f32_to_fp16_scalar(float v) noexcept {
#if defined(__F16C__)
    return static_cast<uint16_t>(_cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    const uint32_t x = std::bit_cast<uint32_t>(v);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x >= 0x47800000u) { // Inf or NaN or overflow
        if (abs_x > 0x7F800000u) return uint16_t(sign | 0x7E00u | ((abs_x >> 13) & 0x01FFu));
        return uint16_t(sign | 0x7C00u);
    }
    if (abs_x < 0x38800000u) { // Subnormal or zero
        if (abs_x < 0x33000000u) return uint16_t(sign);
        const uint32_t exp = abs_x >> 23;
        const uint32_t mant = (abs_x & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 126u - exp;
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t q = (mant + round_bit - 1u + ((mant >> shift) & 1u)) >> shift;
        return uint16_t(sign | q);
    }
    const uint32_t shifted = abs_x - 0x38000000u;
    const uint32_t lsb = (shifted >> 13) & 1u;
    return uint16_t(sign | ((shifted + 0x0FFFu + lsb) >> 13));
#endif
}

static inline float fp16_to_f32_scalar(uint16_t h) noexcept {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        float v = std::ldexp(float(mant), -24);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}

// -----------------------------------------------------------------------------
// TaSqVq8Index: Pre-RoPE Coupled Product VQ (K=256, g=8, 18 B/row, 64 KiB L1 codebook)
//   - Key shape: H_K = 1, d = 128 = 64 NoPE (subspaces 0..7) + 64 RoPE (subspaces 8..15).
//   - Per-row layout (18 B):
//       [0..15] : uint8_t codes[16]  (subspaces 0..7 NoPE, 8..15 RoPE)
//       [16..17]: uint16_t rms_fp16  (little-endian FP16 cross-head RMS scale s_p)
//   - Codebook: 16 x 256 x 8 BF16 = 65,536 B (exact 64 KiB L1-resident!).
//   - Exact inner-product invariance with diagonal sensitivity W^{1/2} and split NoPE/RoPE perm P:
//       k_tilde[j] = (w_sqrt[P[j]] * k[P[j]]) / s_p
//       q_tilde[j] = q[P[j]] / w_sqrt[P[j]]
//       dot(q, k_hat) = s_p * sum_m dot(q_tilde_m, C[m][code[m]])
// -----------------------------------------------------------------------------
class TaSqVq8Index {
public:
    static constexpr uint32_t kDim           = 128u;
    static constexpr uint32_t kNopeDim       = 64u;
    static constexpr uint32_t kRopeDim       = 64u;
    static constexpr uint32_t kGroupDim      = 8u;
    static constexpr uint32_t kSubspaces     = kDim / kGroupDim;     // 16
    static constexpr uint32_t kNopeSubspaces = kNopeDim / kGroupDim; // 8
    static constexpr uint32_t kCentroids     = 256u;
    static constexpr uint32_t kRowBytes      = 18u;                  // 16 B codes + 2 B FP16 RMS
    static constexpr uint32_t kCodebookBytes = kSubspaces * kCentroids * kGroupDim * sizeof(uint16_t); // 65,536 B

    TaSqVq8Index() noexcept {
        for (uint32_t i = 0u; i < kDim; ++i) {
            perm_[i] = uint8_t(i);
            inv_perm_[i] = uint8_t(i);
            w_sqrt_[i] = 1.0f;
            inv_w_sqrt_[i] = 1.0f;
        }
        std::memset(codebook_bf16_, 0, sizeof(codebook_bf16_));
        std::memset(codebook_f32_, 0, sizeof(codebook_f32_));
    }

    static constexpr uint32_t row_bytes() noexcept { return kRowBytes; }
    static constexpr uint32_t codebook_bytes() noexcept { return sizeof(codebook_bf16_); }
    bool is_fitted() const noexcept { return fitted_; }
    const uint8_t *perm() const noexcept { return perm_; }
    const float *w_sqrt() const noexcept { return w_sqrt_; }
    const uint16_t *codebook_bf16_data() const noexcept { return &codebook_bf16_[0][0][0]; }

    // Offline/calibration codebook trainer:
    //   - sens_w128: optional diagonal sensitivity W (uses W^{1/2}; nullptr -> uniform 1.0)
    //   - perm128  : optional split NoPE/RoPE permutation P (nullptr -> identity 0..127)
    //   - iters    : Lloyd k-means refinement iterations
    void fit_codebook_kmeans(const float *keys, uint32_t n_keys,
                             const float *sens_w128 = nullptr,
                             const uint8_t *perm128 = nullptr,
                             int iters = 12) {
        if (keys == nullptr || n_keys == 0u) {
            throw std::invalid_argument("TaSqVq8Index::fit_codebook_kmeans: empty keys");
        }
        set_transform(sens_w128, perm128);

        // Pre-transform all calibration keys into permuted, sensitivity-weighted, RMS-normalized space.
        std::vector<float> xnorm(size_t(n_keys) * kDim, 0.0f);
        #pragma omp parallel for schedule(static) if (n_keys >= 256u)
        for (uint32_t n = 0u; n < n_keys; ++n) {
            const float *src = keys + size_t(n) * kDim;
            float *dst = xnorm.data() + size_t(n) * kDim;
            float sum_sq = 0.0f;
            for (uint32_t j = 0u; j < kDim; ++j) {
                const uint32_t orig = perm_[j];
                const float v = src[orig] * w_sqrt_[orig];
                dst[j] = v;
                sum_sq += v * v;
            }
            const float rms = std::sqrt(sum_sq * (1.0f / float(kDim)));
            if (rms > 1e-12f) {
                const float inv_rms = 1.0f / rms;
                for (uint32_t j = 0u; j < kDim; ++j) dst[j] *= inv_rms;
            }
        }

        // Fit each 8-dim subspace independently in parallel across all 16 subspaces.
        #pragma omp parallel for schedule(static)
        for (uint32_t m = 0u; m < kSubspaces; ++m) {
            alignas(64) float cent[kCentroids][kGroupDim];
            std::memset(cent, 0, sizeof(cent));

            // Pack contiguous [n_keys][8] slice for L1/L2 locality during Lloyd iterations.
            std::vector<float> sub(size_t(n_keys) * kGroupDim);
            for (uint32_t n = 0u; n < n_keys; ++n) {
                std::memcpy(sub.data() + size_t(n) * kGroupDim,
                            xnorm.data() + size_t(n) * kDim + m * kGroupDim,
                            kGroupDim * sizeof(float));
            }

            // Deterministic k-means++ initialization (SplitMix64 PRNG per subspace).
            uint64_t rng = 0x544153519E3779B9ull ^ (uint64_t(m) * 0xBF58476D1CE4E5B9ull);
            auto next_u64 = [&]() noexcept -> uint64_t {
                rng += 0x9E3779B97F4A7C15ull;
                uint64_t z = rng;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                return z ^ (z >> 31);
            };
            auto dist2_8 = [](const float *a, const float *b) noexcept -> float {
                float s = 0.0f;
                for (uint32_t r = 0u; r < kGroupDim; ++r) {
                    const float d = a[r] - b[r];
                    s += d * d;
                }
                return s;
            };

            if (n_keys <= kCentroids) {
                for (uint32_t k = 0u; k < kCentroids; ++k) {
                    std::memcpy(cent[k], sub.data() + size_t(k % n_keys) * kGroupDim, kGroupDim * sizeof(float));
                }
            } else {
                const uint32_t c0 = uint32_t(next_u64() % n_keys);
                std::memcpy(cent[0], sub.data() + size_t(c0) * kGroupDim, kGroupDim * sizeof(float));
                std::vector<float> min_d2(n_keys, std::numeric_limits<float>::max());
                for (uint32_t k = 1u; k < kCentroids; ++k) {
                    const float *prev = cent[k - 1u];
                    double total = 0.0;
                    for (uint32_t n = 0u; n < n_keys; ++n) {
                        const float d2 = dist2_8(sub.data() + size_t(n) * kGroupDim, prev);
                        if (d2 < min_d2[n]) min_d2[n] = d2;
                        total += double(min_d2[n]);
                    }
                    uint32_t chosen = uint32_t(next_u64() % n_keys);
                    if (total > 0.0) {
                        const double target = (double(next_u64() >> 11) * (1.0 / 9007199254740992.0)) * total;
                        double acc = 0.0;
                        chosen = n_keys - 1u;
                        for (uint32_t n = 0u; n < n_keys; ++n) {
                            acc += double(min_d2[n]);
                            if (acc >= target) {
                                chosen = n;
                                break;
                            }
                        }
                    }
                    std::memcpy(cent[k], sub.data() + size_t(chosen) * kGroupDim, kGroupDim * sizeof(float));
                }
            }

            // Lloyd k-means refinement with dead-centroid re-seeding.
            std::vector<uint8_t> assign(n_keys, 0u);
            std::vector<float> pt_err(n_keys, 0.0f);
            alignas(64) float sum[kCentroids][kGroupDim];
            uint32_t cnt[kCentroids];

            const int n_iters = std::max(0, iters);
            for (int it = 0; it < n_iters; ++it) {
                std::memset(sum, 0, sizeof(sum));
                std::memset(cnt, 0, sizeof(cnt));
                for (uint32_t n = 0u; n < n_keys; ++n) {
                    const float *xn = sub.data() + size_t(n) * kGroupDim;
                    float best_d = std::numeric_limits<float>::max();
                    uint32_t best_k = find_nearest_centroid(xn, cent, best_d);
                    assign[n] = uint8_t(best_k);
                    pt_err[n] = best_d;
                    cnt[best_k] += 1u;
                    for (uint32_t r = 0u; r < kGroupDim; ++r) sum[best_k][r] += xn[r];
                }
                for (uint32_t k = 0u; k < kCentroids; ++k) {
                    if (cnt[k] > 0u) {
                        const float inv = 1.0f / float(cnt[k]);
                        for (uint32_t r = 0u; r < kGroupDim; ++r) cent[k][r] = sum[k][r] * inv;
                    } else if (n_keys >= kCentroids) {
                        // Re-seed empty cluster to current worst-error sample.
                        uint32_t worst_n = 0u;
                        float worst_e = -1.0f;
                        for (uint32_t n = 0u; n < n_keys; ++n) {
                            if (pt_err[n] > worst_e) {
                                worst_e = pt_err[n];
                                worst_n = n;
                            }
                        }
                        std::memcpy(cent[k], sub.data() + size_t(worst_n) * kGroupDim, kGroupDim * sizeof(float));
                        pt_err[worst_n] = -1.0f;
                    }
                }
            }

            // Store canonical 64 KiB BF16 codebook and sync FP32 mirror from exact BF16 values.
            for (uint32_t k = 0u; k < kCentroids; ++k) {
                for (uint32_t r = 0u; r < kGroupDim; ++r) {
                    const uint16_t bf = f32_to_bf16_scalar(cent[k][r]);
                    codebook_bf16_[m][k][r] = bf;
                    codebook_f32_[m][k][r] = bf16_to_f32_scalar(bf);
                }
            }
        }
        fitted_ = true;
    }

    // Encode one 128-dim pre-RoPE key into 18 bytes (16 B uint8 codes + 2 B FP16 RMS scale).
    void encode_row(const float *__restrict__ k128, uint8_t *__restrict__ dst18) const noexcept {
        alignas(64) float xw[kDim];
        float sum_sq = 0.0f;
        for (uint32_t j = 0u; j < kDim; ++j) {
            const uint32_t orig = perm_[j];
            const float v = k128[orig] * w_sqrt_[orig];
            xw[j] = v;
            sum_sq += v * v;
        }
        const float rms = std::sqrt(sum_sq * (1.0f / float(kDim)));
        const uint16_t rms_h = f32_to_fp16_scalar(rms);
        std::memcpy(dst18 + 16u, &rms_h, sizeof(uint16_t));
        const float rms_q = fp16_to_f32_scalar(rms_h);
        if (!(rms_q > 0.0f)) {
            std::memset(dst18, 0, kSubspaces);
            return;
        }
        const float inv_rms = 1.0f / rms_q;
        for (uint32_t j = 0u; j < kDim; ++j) xw[j] *= inv_rms;

        for (uint32_t m = 0u; m < kSubspaces; ++m) {
            float best_d = 0.0f;
            dst18[m] = uint8_t(find_nearest_centroid(xw + m * kGroupDim, codebook_f32_[m], best_d));
        }
    }

    void encode_batch(const float *keys, uint32_t n_rows, uint8_t *dst_18b) const noexcept {
        #pragma omp parallel for schedule(static) if (n_rows >= 128u)
        for (uint32_t r = 0u; r < n_rows; ++r) {
            encode_row(keys + size_t(r) * kDim, dst_18b + size_t(r) * kRowBytes);
        }
    }

    // Reconstruct one 128-dim key from its 18-byte TaSQ-VQ8 code.
    void decode_row(const uint8_t *__restrict__ src18, float *__restrict__ dst128) const noexcept {
        uint16_t rms_h = 0u;
        std::memcpy(&rms_h, src18 + 16u, sizeof(uint16_t));
        const float rms = fp16_to_f32_scalar(rms_h);
        if (!(rms > 0.0f)) {
            std::memset(dst128, 0, kDim * sizeof(float));
            return;
        }
        for (uint32_t m = 0u; m < kSubspaces; ++m) {
            const float *c = codebook_f32_[m][src18[m]];
            for (uint32_t r = 0u; r < kGroupDim; ++r) {
                const uint32_t orig = perm_[m * kGroupDim + r];
                dst128[orig] = rms * c[r] * inv_w_sqrt_[orig];
            }
        }
    }

    // Zero-RoPE Asymmetric Distance Computation (ADC) LUT scoring on the 64 NoPE dims:
    //   q_32h_64 : [32][64] FP32 indexer queries (NoPE 64 dims)
    //   w32      : [32] FP32 head weights (if nullptr, defaults to 1.0f per head)
    //   codes_18b: [n_rows][18] TaSQ-VQ8 encoded keys
    //   scores_out[p] = sum_{h=0..31} w[h] * ReLU(dot(q[h][0..63], k_hat_p[0..63]))
    //                 = s_p * sum_{h=0..31} w[h] * ReLU(sum_{m=0..7} LUT[m][code_p[m]][h])
    void score_nope64_lut(const float *__restrict__ q_32h_64,
                          const float *__restrict__ w32,
                          const uint8_t *__restrict__ codes_18b,
                          uint32_t n_rows,
                          float *__restrict__ scores_out) const {
        if (n_rows == 0u) return;

        // 1. Build transposed L2-resident ADC LUT: lut[m=0..7][c=0..255][h=0..31] (256 KiB).
        alignas(64) float q_tilde[kIdxHeads][kNopeDim];
        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
            const float *qh = q_32h_64 + size_t(h) * kNopeDim;
            for (uint32_t j = 0u; j < kNopeDim; ++j) {
                const uint32_t orig = perm_[j]; // Split NoPE/RoPE invariant: orig < 64
                q_tilde[h][j] = (orig < kNopeDim) ? (qh[orig] * inv_w_sqrt_[orig]) : 0.0f;
            }
        }

        // Allocate aligned 256 KiB LUT on heap-free stack/vector (256 KiB fits in Zen 5's 1 MiB L2).
        alignas(64) float lut[kNopeSubspaces][kCentroids][kIdxHeads];
        for (uint32_t m = 0u; m < kNopeSubspaces; ++m) {
            const uint32_t j0 = m * kGroupDim;
            for (uint32_t c = 0u; c < kCentroids; ++c) {
                const float *cm = codebook_f32_[m][c];
                float *dst = lut[m][c];
                for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                    const float *qm = q_tilde[h] + j0;
                    dst[h] = ((qm[0] * cm[0] + qm[1] * cm[1]) + (qm[2] * cm[2] + qm[3] * cm[3])) +
                             ((qm[4] * cm[4] + qm[5] * cm[5]) + (qm[6] * cm[6] + qm[7] * cm[7]));
                }
            }
        }

        alignas(64) float weights[kIdxHeads];
        for (uint32_t h = 0u; h < kIdxHeads; ++h) weights[h] = w32 ? w32[h] : 1.0f;

        // 2. Score all rows: 32 heads processed simultaneously in 2 ZMM registers per row!
        #pragma omp parallel for schedule(static) if (n_rows >= 4096u)
        for (uint32_t p = 0u; p < n_rows; ++p) {
            const uint8_t *row = codes_18b + size_t(p) * kRowBytes;
            uint16_t rms_h = 0u;
            std::memcpy(&rms_h, row + 16u, sizeof(uint16_t));
            const float sp = fp16_to_f32_scalar(rms_h);
            if (!(sp > 0.0f)) {
                scores_out[p] = 0.0f;
                continue;
            }
#if defined(__AVX512F__)
            const __m512 vzero = _mm512_setzero_ps();
            const __m512 vw0 = _mm512_load_ps(weights + 0u);
            const __m512 vw1 = _mm512_load_ps(weights + 16u);
            __m512 a0 = _mm512_load_ps(lut[0][row[0]] + 0u);
            __m512 a1 = _mm512_load_ps(lut[0][row[0]] + 16u);
            a0 = _mm512_add_ps(a0, _mm512_load_ps(lut[1][row[1]] + 0u));
            a1 = _mm512_add_ps(a1, _mm512_load_ps(lut[1][row[1]] + 16u));
            a0 = _mm512_add_ps(a0, _mm512_load_ps(lut[2][row[2]] + 0u));
            a1 = _mm512_add_ps(a1, _mm512_load_ps(lut[2][row[2]] + 16u));
            a0 = _mm512_add_ps(a0, _mm512_load_ps(lut[3][row[3]] + 0u));
            a1 = _mm512_add_ps(a1, _mm512_load_ps(lut[3][row[3]] + 16u));
            a0 = _mm512_add_ps(a0, _mm512_load_ps(lut[4][row[4]] + 0u));
            a1 = _mm512_add_ps(a1, _mm512_load_ps(lut[4][row[4]] + 16u));
            a0 = _mm512_add_ps(a0, _mm512_load_ps(lut[5][row[5]] + 0u));
            a1 = _mm512_add_ps(a1, _mm512_load_ps(lut[5][row[5]] + 16u));
            a0 = _mm512_add_ps(a0, _mm512_load_ps(lut[6][row[6]] + 0u));
            a1 = _mm512_add_ps(a1, _mm512_load_ps(lut[6][row[6]] + 16u));
            a0 = _mm512_add_ps(a0, _mm512_load_ps(lut[7][row[7]] + 0u));
            a1 = _mm512_add_ps(a1, _mm512_load_ps(lut[7][row[7]] + 16u));
            a0 = _mm512_max_ps(a0, vzero);
            a1 = _mm512_max_ps(a1, vzero);
            const __m512 ws = _mm512_fmadd_ps(a0, vw0, _mm512_mul_ps(a1, vw1));
            scores_out[p] = sp * _mm512_reduce_add_ps(ws);
#else
            float total = 0.0f;
            for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                float d = 0.0f;
                for (uint32_t m = 0u; m < kNopeSubspaces; ++m) d += lut[m][row[m]][h];
                if (d > 0.0f) total += d * weights[h];
            }
            scores_out[p] = sp * total;
#endif
        }
    }

private:
    void set_transform(const float *sens_w128, const uint8_t *perm128) {
        if (perm128 != nullptr) {
            bool seen[kDim] = {};
            for (uint32_t j = 0u; j < kDim; ++j) {
                const uint8_t p = perm128[j];
                if (p >= kDim || seen[p]) {
                    throw std::invalid_argument("TaSqVq8Index: perm128 is not a valid bijection on 0..127");
                }
                seen[p] = true;
                perm_[j] = p;
                inv_perm_[p] = uint8_t(j);
            }
        } else {
            for (uint32_t j = 0u; j < kDim; ++j) {
                perm_[j] = uint8_t(j);
                inv_perm_[j] = uint8_t(j);
            }
        }
        for (uint32_t i = 0u; i < kDim; ++i) {
            const float w = sens_w128 ? std::max(sens_w128[i], 1e-12f) : 1.0f;
            w_sqrt_[i] = std::sqrt(w);
            inv_w_sqrt_[i] = 1.0f / w_sqrt_[i];
        }
    }

    static inline uint32_t find_nearest_centroid(const float *__restrict__ x8,
                                                 const float (&cent)[kCentroids][kGroupDim],
                                                 float &best_d2_out) noexcept {
        float best_d = std::numeric_limits<float>::max();
        uint32_t best_k = 0u;
#if defined(__AVX512F__)
        const __m256 vx8 = _mm256_loadu_ps(x8);
        const __m512 vx16 = _mm512_insertf32x8(_mm512_castps256_ps512(vx8), vx8, 1);
        for (uint32_t k = 0u; k < kCentroids; k += 2u) {
            const __m512 vc = _mm512_load_ps(cent[k]);
            const __m512 diff = _mm512_sub_ps(vx16, vc);
            const __m512 sq = _mm512_mul_ps(diff, diff);
            const __m256 lo = _mm512_castps512_ps256(sq);
            const __m256 hi = _mm512_extractf32x8_ps(sq, 1);
            // Horizontal sum of each 8-float lane pair
            const __m128 l0 = _mm_add_ps(_mm256_castps256_ps128(lo), _mm256_extractf128_ps(lo, 1));
            const __m128 l1 = _mm_add_ps(l0, _mm_movehl_ps(l0, l0));
            const float d0 = _mm_cvtss_f32(_mm_add_ss(l1, _mm_shuffle_ps(l1, l1, 1)));
            if (d0 < best_d) { best_d = d0; best_k = k; }

            const __m128 h0 = _mm_add_ps(_mm256_castps256_ps128(hi), _mm256_extractf128_ps(hi, 1));
            const __m128 h1 = _mm_add_ps(h0, _mm_movehl_ps(h0, h0));
            const float d1 = _mm_cvtss_f32(_mm_add_ss(h1, _mm_shuffle_ps(h1, h1, 1)));
            if (d1 < best_d) { best_d = d1; best_k = k + 1u; }
        }
#else
        for (uint32_t k = 0u; k < kCentroids; ++k) {
            float d = 0.0f;
            for (uint32_t r = 0u; r < kGroupDim; ++r) {
                const float df = x8[r] - cent[k][r];
                d += df * df;
            }
            if (d < best_d) { best_d = d; best_k = k; }
        }
#endif
        best_d2_out = best_d;
        return best_k;
    }

    alignas(64) uint16_t codebook_bf16_[kSubspaces][kCentroids][kGroupDim]; // Exact 64 KiB L1-resident codebook
    alignas(64) float    codebook_f32_[kSubspaces][kCentroids][kGroupDim];
    uint8_t perm_[kDim];
    uint8_t inv_perm_[kDim];
    float   w_sqrt_[kDim];
    float   inv_w_sqrt_[kDim];
    bool    fitted_ = false;
};

static_assert(TaSqVq8Index::kCodebookBytes == 65536u, "TaSqVq8Index L1 codebook must be exactly 64 KiB");

// -----------------------------------------------------------------------------
// Zen5Stage1Pilot: L3-Resident Coarse Filter for 1M-Token Context on Ryzen 7 9700X (32 MiB L3)
//   1. NoPE-64 Binary Sketch (8 B/row = 8 MiB / 1M tokens) using AVX512F vpternlogq (0x99 XNOR)
//      + AVX512_VPOPCNTDQ (_mm512_popcnt_epi64).
//   2. K=64 In-Register ADC LUT using AVX512_VBMI (_mm512_permutexvar_epi8) holding a full
//      64-entry int8 LUT in 1 ZMM register for 64 parallel lookups/insn.
// -----------------------------------------------------------------------------
struct Zen5Stage1Pilot {
    static constexpr uint32_t kVq6Centroids = 64u;
    static constexpr uint32_t kVq6BlockRows = 64u;

    // 1a. Encode 64 NoPE FP32 dimensions into a 64-bit sign sketch (bit i = 1 iff k64[i] >= 0.0f).
    static inline uint64_t encode_binary_nope64(const float *__restrict__ k64) noexcept {
#if defined(__AVX512F__)
        const __m512 z = _mm512_setzero_ps();
        const uint64_t m0 = uint64_t(_mm512_cmp_ps_mask(_mm512_loadu_ps(k64 + 0u),  z, _CMP_GE_OQ));
        const uint64_t m1 = uint64_t(_mm512_cmp_ps_mask(_mm512_loadu_ps(k64 + 16u), z, _CMP_GE_OQ));
        const uint64_t m2 = uint64_t(_mm512_cmp_ps_mask(_mm512_loadu_ps(k64 + 32u), z, _CMP_GE_OQ));
        const uint64_t m3 = uint64_t(_mm512_cmp_ps_mask(_mm512_loadu_ps(k64 + 48u), z, _CMP_GE_OQ));
        return m0 | (m1 << 16) | (m2 << 32) | (m3 << 48);
#else
        uint64_t bits = 0ull;
        for (uint32_t i = 0u; i < 64u; ++i) {
            if (k64[i] >= 0.0f) bits |= (1ull << i);
        }
        return bits;
#endif
    }

    static inline void encode_binary_nope64_batch(const float *keys, uint32_t n_rows,
                                                  uint32_t row_stride, uint64_t *bits_out) noexcept {
        #pragma omp parallel for schedule(static) if (n_rows >= 4096u)
        for (uint32_t r = 0u; r < n_rows; ++r) {
            bits_out[r] = encode_binary_nope64(keys + size_t(r) * row_stride);
        }
    }

    // 1b. Score n_rows 64-bit binary sketches against q_bits -> Hamming similarity in [0..64].
    //     Uses vpternlogq (imm8=0x99: B XNOR C) + AVX512_VPOPCNTDQ (_mm512_popcnt_epi64).
    static inline void score_binary_nope64_avx512(uint64_t q_bits,
                                                  const uint64_t *__restrict__ k_bits,
                                                  uint32_t n_rows,
                                                  uint8_t *__restrict__ hamming_sim_out) noexcept {
        if (n_rows == 0u) return;
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
        const uint32_t n_blocks = n_rows >> 6; // Full 64-row blocks
        const __m512i vq = _mm512_set1_epi64(static_cast<long long>(q_bits));

        #pragma omp parallel for schedule(static) if (n_blocks >= 512u)
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint64_t *src = k_bits + size_t(b) * 64u;
            uint8_t *dst = hamming_sim_out + size_t(b) * 64u;

            // Imm8 = 0x99 computes (B XNOR C); with (vq, vq, vk, 0x99) -> vq XNOR vk.
            const __m512i p0 = _mm512_popcnt_epi64(_mm512_ternarylogic_epi64(
                vq, vq, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(src + 0u)), 0x99));
            const __m512i p1 = _mm512_popcnt_epi64(_mm512_ternarylogic_epi64(
                vq, vq, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(src + 8u)), 0x99));
            const __m512i p2 = _mm512_popcnt_epi64(_mm512_ternarylogic_epi64(
                vq, vq, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(src + 16u)), 0x99));
            const __m512i p3 = _mm512_popcnt_epi64(_mm512_ternarylogic_epi64(
                vq, vq, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(src + 24u)), 0x99));
            const __m512i p4 = _mm512_popcnt_epi64(_mm512_ternarylogic_epi64(
                vq, vq, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(src + 32u)), 0x99));
            const __m512i p5 = _mm512_popcnt_epi64(_mm512_ternarylogic_epi64(
                vq, vq, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(src + 40u)), 0x99));
            const __m512i p6 = _mm512_popcnt_epi64(_mm512_ternarylogic_epi64(
                vq, vq, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(src + 48u)), 0x99));
            const __m512i p7 = _mm512_popcnt_epi64(_mm512_ternarylogic_epi64(
                vq, vq, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(src + 56u)), 0x99));

            const __m128i b01 = _mm_unpacklo_epi64(_mm512_cvtepi64_epi8(p0), _mm512_cvtepi64_epi8(p1));
            const __m128i b23 = _mm_unpacklo_epi64(_mm512_cvtepi64_epi8(p2), _mm512_cvtepi64_epi8(p3));
            const __m128i b45 = _mm_unpacklo_epi64(_mm512_cvtepi64_epi8(p4), _mm512_cvtepi64_epi8(p5));
            const __m128i b67 = _mm_unpacklo_epi64(_mm512_cvtepi64_epi8(p6), _mm512_cvtepi64_epi8(p7));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 0u),  b01);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 16u), b23);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 32u), b45);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 48u), b67);
        }

        uint32_t i = n_blocks << 6;
        for (; i + 8u <= n_rows; i += 8u) {
            const __m512i p = _mm512_popcnt_epi64(_mm512_ternarylogic_epi64(
                vq, vq, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(k_bits + i)), 0x99));
            _mm_storel_epi64(reinterpret_cast<__m128i *>(hamming_sim_out + i), _mm512_cvtepi64_epi8(p));
        }
        for (; i < n_rows; ++i) {
            hamming_sim_out[i] = uint8_t(std::popcount(~(q_bits ^ k_bits[i])));
        }
#else
        #pragma omp parallel for schedule(static) if (n_rows >= 32768u)
        for (uint32_t i = 0u; i < n_rows; ++i) {
            hamming_sim_out[i] = uint8_t(std::popcount(~(q_bits ^ k_bits[i])));
        }
#endif
    }

    // 2a. Pack row-major [n_rows][n_subspaces] K=64 uint8 codes into 64-row FastScan blocks:
    //     blk64_out[(blk * n_subspaces + m) * 64 + lane] = code(row = blk*64 + lane, subspace = m) & 63.
    static inline size_t vq6_blk64_bytes(uint32_t n_rows, uint32_t n_subspaces) noexcept {
        const size_t n_blocks = (size_t(n_rows) + kVq6BlockRows - 1u) / kVq6BlockRows;
        return n_blocks * size_t(n_subspaces) * kVq6BlockRows;
    }

    static inline void pack_vq6_codes_blk64(const uint8_t *row_major_codes, uint32_t n_rows,
                                            uint32_t n_subspaces, uint8_t *blk64_out) noexcept {
        const uint32_t n_blocks = (n_rows + kVq6BlockRows - 1u) / kVq6BlockRows;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint32_t r0 = b * kVq6BlockRows;
            const uint32_t rn = std::min(kVq6BlockRows, n_rows - r0);
            uint8_t *dst_blk = blk64_out + size_t(b) * n_subspaces * kVq6BlockRows;
            for (uint32_t m = 0u; m < n_subspaces; ++m) {
                uint8_t *dst_m = dst_blk + size_t(m) * kVq6BlockRows;
                for (uint32_t lane = 0u; lane < rn; ++lane) {
                    dst_m[lane] = uint8_t(row_major_codes[size_t(r0 + lane) * n_subspaces + m] & 0x3Fu);
                }
                if (rn < kVq6BlockRows) std::memset(dst_m + rn, 0, kVq6BlockRows - rn);
            }
        }
    }

    // Quantize an FP32 ADC LUT [n_subspaces][K] to symmetric int8 [-127, 127].
    static inline void quantize_adc_lut_i8(const float *lut_f32, uint32_t n_subspaces, uint32_t K,
                                           int8_t *lut_i8, float &scale_out) noexcept {
        const size_t total = size_t(n_subspaces) * K;
        float amax = 0.0f;
        for (size_t i = 0u; i < total; ++i) amax = std::max(amax, std::fabs(lut_f32[i]));
        if (!(amax > 0.0f)) {
            scale_out = 0.0f;
            std::memset(lut_i8, 0, total);
            return;
        }
        scale_out = amax / 127.0f;
        const float inv = 127.0f / amax;
        for (size_t i = 0u; i < total; ++i) {
            const int q = int(std::lrint(lut_f32[i] * inv));
            lut_i8[i] = int8_t(std::clamp(q, -127, 127));
        }
    }

    // 2b. K=64 In-Register VBMI LUT scoring (64 parallel int8 lookups/insn in 1 ZMM!).
    //     lut_m_x_64  : [n_subspaces][64] int8 ADC LUTs
    //     codes_blk64 : [ceil(n_rows/64)][n_subspaces][64] packed 6-bit codes (values 0..63)
    //     scores_out  : [n_rows] exact int16 sum over m=0..n_subspaces-1 of lut[m][code[row][m]]
    static inline void score_vq6_vpermi2b_avx512(const int8_t *__restrict__ lut_m_x_64,
                                                 uint32_t n_subspaces,
                                                 const uint8_t *__restrict__ codes_blk64,
                                                 uint32_t n_rows,
                                                 int16_t *__restrict__ scores_out) noexcept {
        if (n_rows == 0u || n_subspaces == 0u) return;
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512F__)
        const uint32_t n_blocks = (n_rows + kVq6BlockRows - 1u) / kVq6BlockRows;
        const uint32_t full_blocks = n_rows / kVq6BlockRows;
        const uint32_t rem = n_rows - full_blocks * kVq6BlockRows;

        #pragma omp parallel for schedule(static) if (full_blocks >= 512u)
        for (uint32_t b = 0u; b < full_blocks; ++b) {
            const uint8_t *blk = codes_blk64 + size_t(b) * n_subspaces * kVq6BlockRows;
            __m512i acc_lo = _mm512_setzero_si512(); // 32 int16 sums for lanes 0..31
            __m512i acc_hi = _mm512_setzero_si512(); // 32 int16 sums for lanes 32..63
            for (uint32_t m = 0u; m < n_subspaces; ++m) {
                const __m512i vlut = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(lut_m_x_64 + size_t(m) * 64u));
                const __m512i vidx = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(blk + size_t(m) * 64u));
                // 64 parallel int8 lookups from 1-ZMM K=64 LUT via AVX512_VBMI vpermb!
                const __m512i vval = _mm512_permutexvar_epi8(vidx, vlut);
                acc_lo = _mm512_add_epi16(acc_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(vval)));
                acc_hi = _mm512_add_epi16(acc_hi, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(vval, 1)));
            }
            int16_t *dst = scores_out + size_t(b) * kVq6BlockRows;
            _mm512_storeu_si512(reinterpret_cast<__m512i *>(dst + 0u),  acc_lo);
            _mm512_storeu_si512(reinterpret_cast<__m512i *>(dst + 32u), acc_hi);
        }

        if (rem > 0u && full_blocks < n_blocks) {
            const uint8_t *blk = codes_blk64 + size_t(full_blocks) * n_subspaces * kVq6BlockRows;
            __m512i acc_lo = _mm512_setzero_si512();
            __m512i acc_hi = _mm512_setzero_si512();
            for (uint32_t m = 0u; m < n_subspaces; ++m) {
                const __m512i vlut = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(lut_m_x_64 + size_t(m) * 64u));
                const __m512i vidx = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(blk + size_t(m) * 64u));
                const __m512i vval = _mm512_permutexvar_epi8(vidx, vlut);
                acc_lo = _mm512_add_epi16(acc_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(vval)));
                acc_hi = _mm512_add_epi16(acc_hi, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(vval, 1)));
            }
            alignas(64) int16_t tail[kVq6BlockRows];
            _mm512_store_si512(reinterpret_cast<__m512i *>(tail + 0u),  acc_lo);
            _mm512_store_si512(reinterpret_cast<__m512i *>(tail + 32u), acc_hi);
            std::memcpy(scores_out + size_t(full_blocks) * kVq6BlockRows, tail, size_t(rem) * sizeof(int16_t));
        }
#else
        score_vq6_scalar(lut_m_x_64, n_subspaces, codes_blk64, n_rows, scores_out);
#endif
    }

    static inline void score_vq6_scalar(const int8_t *lut_m_x_64, uint32_t n_subspaces,
                                        const uint8_t *codes_blk64, uint32_t n_rows,
                                        int16_t *scores_out) noexcept {
        const uint32_t n_blocks = (n_rows + kVq6BlockRows - 1u) / kVq6BlockRows;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint32_t r0 = b * kVq6BlockRows;
            const uint32_t rn = std::min(kVq6BlockRows, n_rows - r0);
            const uint8_t *blk = codes_blk64 + size_t(b) * n_subspaces * kVq6BlockRows;
            for (uint32_t lane = 0u; lane < rn; ++lane) {
                int32_t s = 0;
                for (uint32_t m = 0u; m < n_subspaces; ++m) {
                    const uint8_t c = blk[size_t(m) * kVq6BlockRows + lane] & 0x3Fu;
                    s += int32_t(lut_m_x_64[size_t(m) * 64u + c]);
                }
                scores_out[r0 + lane] = int16_t(s);
            }
        }
    }
};

} // namespace moduqb2
