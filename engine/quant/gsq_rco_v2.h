// SPDX-License-Identifier: Apache-2.0
// ModuQB2 M5.1 Blackhole-Native GSQ-RCO v2 Quantization Engine:
//   1. H32 Walsh-Hadamard Incoherence Rotation (Zen 5 AVX-512, exact self-inverse, zero storage overhead)
//   2. Block-16 LDLQ Hessian-Aware Quantizer (FP64 stabilized LDL^T Cholesky + backward error-feedback)
//   3. TB1920 (1.875 bpw) Block-16 Ternary Codebook Format (60 B / 16x16 tile, base-3 SFPU-native + Lloyd search)
//   4. Asymmetric (GU, DN) Lagrange RCO Bit-Allocation Solver (exact convex-hull bisection + residual polish)
//   5. Native MXFP4 (1.375B-0.375A) & Along-K Tile Packer (17 B / 32 elems = 4.25 bpw, FPU-native proxy)
#pragma once

#include "bh_gsq_quant.h"
#include "cpu_simd.h"
#include "quant_api.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace moduqb2 {

// =============================================================================
// 1. H32 Walsh-Hadamard Incoherence Rotation (Zen 5 AVX-512)
//    Exact normalized 32-point transform: y = (1 / sqrt(32)) * H_32 * x
//    Symmetric & orthogonal: H_32^T = H_32, H_32(H_32(x)) = x, ||H_32 x||_2 = ||x||_2
// =============================================================================

namespace gsq_v2_detail {

inline constexpr float kInvSqrt32 = 0.17677669529663688110f; // 1 / sqrt(32)

static inline void hadamard_32_inplace_scalar(float *__restrict__ x) noexcept {
    // 5-stage Sylvester Walsh-Hadamard butterfly (strides 16, 8, 4, 2, 1)
    for (uint32_t stride = 16u; stride >= 1u; stride >>= 1u) {
        const uint32_t step = stride << 1u;
        for (uint32_t base = 0u; base < 32u; base += step) {
            for (uint32_t j = 0u; j < stride; ++j) {
                const float a = x[base + j];
                const float b = x[base + j + stride];
                x[base + j]          = a + b;
                x[base + j + stride] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 32u; ++i) {
        x[i] *= kInvSqrt32;
    }
}

#if defined(__AVX512F__)
// Perform 4 in-register WHT butterfly stages (strides 8, 4, 2, 1) on a 16-float ZMM vector.
static inline __m512 wht16_zmm(__m512 v,
                               __m512i sign_s8,
                               __m512i sign_s4,
                               __m512i sign_s2,
                               __m512i sign_s1) noexcept {
    // Stage stride 8: lanes [0..7] += [8..15], lanes [8..15] = [0..7] - [8..15]
    {
        const __m512 sw = _mm512_shuffle_f32x4(v, v, 0x4E);
        const __m512 sg = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), sign_s8));
        v = _mm512_add_ps(sw, sg);
    }
    // Stage stride 4
    {
        const __m512 sw = _mm512_shuffle_f32x4(v, v, 0xB1);
        const __m512 sg = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), sign_s4));
        v = _mm512_add_ps(sw, sg);
    }
    // Stage stride 2
    {
        const __m512 sw = _mm512_permute_ps(v, 0x4E);
        const __m512 sg = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), sign_s2));
        v = _mm512_add_ps(sw, sg);
    }
    // Stage stride 1
    {
        const __m512 sw = _mm512_permute_ps(v, 0xB1);
        const __m512 sg = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), sign_s1));
        v = _mm512_add_ps(sw, sg);
    }
    return v;
}
#endif

} // namespace gsq_v2_detail

// Exact normalized 32-point in-place Walsh-Hadamard transform on Zen 5 AVX-512.
static inline void hadamard_32_inplace_avx512(float *__restrict__ x) noexcept {
#if defined(__AVX512F__)
    constexpr int kS = static_cast<int>(0x80000000u);
    const __m512i sign_s8 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, kS, kS, kS, kS, kS, kS, kS, kS);
    const __m512i sign_s4 = _mm512_setr_epi32(0, 0, 0, 0, kS, kS, kS, kS, 0, 0, 0, 0, kS, kS, kS, kS);
    const __m512i sign_s2 = _mm512_setr_epi32(0, 0, kS, kS, 0, 0, kS, kS, 0, 0, kS, kS, 0, 0, kS, kS);
    const __m512i sign_s1 = _mm512_setr_epi32(0, kS, 0, kS, 0, kS, 0, kS, 0, kS, 0, kS, 0, kS, 0, kS);
    const __m512 vscale   = _mm512_set1_ps(gsq_v2_detail::kInvSqrt32);

    const __m512 v0 = _mm512_loadu_ps(x + 0u);
    const __m512 v1 = _mm512_loadu_ps(x + 16u);
    // Stage stride 16
    __m512 a = _mm512_add_ps(v0, v1);
    __m512 b = _mm512_sub_ps(v0, v1);
    a = gsq_v2_detail::wht16_zmm(a, sign_s8, sign_s4, sign_s2, sign_s1);
    b = gsq_v2_detail::wht16_zmm(b, sign_s8, sign_s4, sign_s2, sign_s1);
    _mm512_storeu_ps(x + 0u,  _mm512_mul_ps(a, vscale));
    _mm512_storeu_ps(x + 16u, _mm512_mul_ps(b, vscale));
#else
    gsq_v2_detail::hadamard_32_inplace_scalar(x);
#endif
}

// Apply block-32 H32 transform across a contiguous vector of length `n` (`n % 32 == 0`).
static inline void hadamard_vec_32_avx512(float *__restrict__ x, uint32_t n) noexcept {
#if defined(__AVX512F__)
    constexpr int kS = static_cast<int>(0x80000000u);
    const __m512i sign_s8 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, kS, kS, kS, kS, kS, kS, kS, kS);
    const __m512i sign_s4 = _mm512_setr_epi32(0, 0, 0, 0, kS, kS, kS, kS, 0, 0, 0, 0, kS, kS, kS, kS);
    const __m512i sign_s2 = _mm512_setr_epi32(0, 0, kS, kS, 0, 0, kS, kS, 0, 0, kS, kS, 0, 0, kS, kS);
    const __m512i sign_s1 = _mm512_setr_epi32(0, kS, 0, kS, 0, kS, 0, kS, 0, kS, 0, kS, 0, kS, 0, kS);
    const __m512 vscale   = _mm512_set1_ps(gsq_v2_detail::kInvSqrt32);

    uint32_t i = 0u;
    // Unroll 2x (64 floats = 4 ZMMs) per iteration to hide butterfly latency
    for (; i + 64u <= n; i += 64u) {
        const __m512 v0 = _mm512_loadu_ps(x + i + 0u);
        const __m512 v1 = _mm512_loadu_ps(x + i + 16u);
        const __m512 v2 = _mm512_loadu_ps(x + i + 32u);
        const __m512 v3 = _mm512_loadu_ps(x + i + 48u);
        __m512 a0 = _mm512_add_ps(v0, v1);
        __m512 b0 = _mm512_sub_ps(v0, v1);
        __m512 a1 = _mm512_add_ps(v2, v3);
        __m512 b1 = _mm512_sub_ps(v2, v3);
        a0 = gsq_v2_detail::wht16_zmm(a0, sign_s8, sign_s4, sign_s2, sign_s1);
        b0 = gsq_v2_detail::wht16_zmm(b0, sign_s8, sign_s4, sign_s2, sign_s1);
        a1 = gsq_v2_detail::wht16_zmm(a1, sign_s8, sign_s4, sign_s2, sign_s1);
        b1 = gsq_v2_detail::wht16_zmm(b1, sign_s8, sign_s4, sign_s2, sign_s1);
        _mm512_storeu_ps(x + i + 0u,  _mm512_mul_ps(a0, vscale));
        _mm512_storeu_ps(x + i + 16u, _mm512_mul_ps(b0, vscale));
        _mm512_storeu_ps(x + i + 32u, _mm512_mul_ps(a1, vscale));
        _mm512_storeu_ps(x + i + 48u, _mm512_mul_ps(b1, vscale));
    }
    for (; i + 32u <= n; i += 32u) {
        const __m512 v0 = _mm512_loadu_ps(x + i + 0u);
        const __m512 v1 = _mm512_loadu_ps(x + i + 16u);
        __m512 a0 = gsq_v2_detail::wht16_zmm(_mm512_add_ps(v0, v1), sign_s8, sign_s4, sign_s2, sign_s1);
        __m512 b0 = gsq_v2_detail::wht16_zmm(_mm512_sub_ps(v0, v1), sign_s8, sign_s4, sign_s2, sign_s1);
        _mm512_storeu_ps(x + i + 0u,  _mm512_mul_ps(a0, vscale));
        _mm512_storeu_ps(x + i + 16u, _mm512_mul_ps(b0, vscale));
    }
#else
    for (uint32_t i = 0u; i + 32u <= n; i += 32u) {
        gsq_v2_detail::hadamard_32_inplace_scalar(x + i);
    }
#endif
}

// Apply block-32 H32 transform in-place along every row of a [rows, cols] row-major matrix (`cols % 32 == 0`).
static inline void hadamard_rows_32_avx512(float *__restrict__ mat, uint32_t rows, uint32_t cols) {
    if ((cols & 31u) != 0u) {
        throw std::invalid_argument("moduqb2::hadamard_rows_32_avx512: cols must be a multiple of 32");
    }
    if (rows == 0u || cols == 0u) return;
    const size_t total = size_t(rows) * size_t(cols);
    #pragma omp parallel for schedule(static) if (total >= 65536u && !omp_in_parallel())
    for (uint32_t r = 0u; r < rows; ++r) {
        hadamard_vec_32_avx512(mat + size_t(r) * cols, cols);
    }
}

// Transform a 32x32 calibration Hessian H into H32-rotated space: H' = H_32 * H * H_32,
// and extract its two 16x16 diagonal blocks [0..15] and [16..31] for Block-16 LDLQ.
static inline void rotate_hessian_32(const float H32[32][32],
                                     float H_rot_lo[16][16],
                                     float H_rot_hi[16][16]) noexcept {
    alignas(64) float tmp[32][32];
    alignas(64) float rot[32][32];
    for (uint32_t r = 0u; r < 32u; ++r) {
        std::memcpy(tmp[r], H32[r], 32u * sizeof(float));
        hadamard_32_inplace_avx512(tmp[r]); // tmp = H * H_32
    }
    for (uint32_t r = 0u; r < 32u; ++r) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            rot[r][c] = tmp[c][r]; // transpose
        }
        hadamard_32_inplace_avx512(rot[r]); // rot = (H_32 * H * H_32)^T = H'
    }
    for (uint32_t r = 0u; r < 16u; ++r) {
        for (uint32_t c = 0u; c < 16u; ++c) {
            H_rot_lo[r][c] = 0.5f * (rot[r][c] + rot[c][r]);
            H_rot_hi[r][c] = 0.5f * (rot[r + 16u][c + 16u] + rot[c + 16u][r + 16u]);
        }
    }
}

// =============================================================================
// 2. Block-16 LDLQ Hessian-Aware Quantizer
//    Stabilized FP64 Cholesky LDL^T: H + damp * I = L * D * L^T, U = L^T - I
//    Backward sequential error-feedback (i = 15 .. 0):
//      w_tilde[i] = w[i] + sum_{j=i+1}^{15} U[i][j] * (w[j] - w_q[j])
//      (w - w_q)^T (H + damp * I) (w - w_q) == sum_{i=0}^{15} D[i] * (w_tilde[i] - w_q[i])^2
// =============================================================================

static inline bool cholesky_ldlt_16(const float H[16][16],
                                    float U[16][16],
                                    float damp = 1e-4f,
                                    float *D_out = nullptr) noexcept {
    double L[16][16] = {};
    double D[16]     = {};
    double A[16][16] = {};

    for (uint32_t i = 0u; i < 16u; ++i) {
        for (uint32_t j = 0u; j < 16u; ++j) {
            A[i][j] = 0.5 * (double(H[i][j]) + double(H[j][i]));
        }
        A[i][i] += double(damp);
    }

    bool ok = true;
    for (uint32_t j = 0u; j < 16u; ++j) {
        double sum_d = A[j][j];
        for (uint32_t k = 0u; k < j; ++k) {
            sum_d -= L[j][k] * L[j][k] * D[k];
        }
        if (!(sum_d > 1e-15)) {
            ok = false;
            sum_d = 1e-12;
        }
        D[j] = sum_d;
        L[j][j] = 1.0;
        const double inv_d = 1.0 / sum_d;
        for (uint32_t i = j + 1u; i < 16u; ++i) {
            double s = A[i][j];
            for (uint32_t k = 0u; k < j; ++k) {
                s -= L[i][k] * L[j][k] * D[k];
            }
            L[i][j] = s * inv_d;
        }
    }

    // U = L^T - I (strictly upper triangular: U[i][j] = L[j][i] for j > i, 0 for j <= i)
    for (uint32_t i = 0u; i < 16u; ++i) {
        for (uint32_t j = 0u; j < 16u; ++j) {
            U[i][j] = (j > i) ? static_cast<float>(L[j][i]) : 0.0f;
        }
        if (D_out != nullptr) {
            D_out[i] = static_cast<float>(D[i]);
        }
    }
    return ok;
}

// Compute exact Hessian quadratic reconstruction error (w - w_q)^T H (w - w_q) in FP64.
static inline double hessian_quad_error_16(const float w[16],
                                           const float w_q[16],
                                           const float H[16][16]) noexcept {
    double e[16];
    for (uint32_t i = 0u; i < 16u; ++i) {
        e[i] = double(w[i]) - double(w_q[i]);
    }
    double total = 0.0;
    for (uint32_t i = 0u; i < 16u; ++i) {
        double row_dot = 0.0;
        for (uint32_t j = 0u; j < 16u; ++j) {
            row_dot += double(H[i][j]) * e[j];
        }
        total += e[i] * row_dot;
    }
    return total;
}

// Backward LDLQ sequential error-feedback on a single 16-element weight block.
// ScalarQuantFn signature: either `float(float target)` or `float(float target, uint32_t idx)`.
// Returns the exact D-weighted quadratic error sum_i D[i] * (w_tilde[i] - q_out[i])^2 if D != nullptr, else MSE.
template <typename ScalarQuantFn>
static inline double ldlq_quantize_block16(const float w_in[16],
                                           const float U[16][16],
                                           float q_out[16],
                                           ScalarQuantFn &&qfn,
                                           const float *D_opt = nullptr) noexcept {
    double err_buf[16] = {};
    double quad_err = 0.0;
    for (int i = 15; i >= 0; --i) {
        double fb = 0.0;
        for (int j = i + 1; j < 16; ++j) {
            fb += double(U[i][j]) * err_buf[j];
        }
        const float target = static_cast<float>(double(w_in[i]) + fb);
        float q = 0.0f;
        if constexpr (std::is_invocable_r_v<float, ScalarQuantFn, float, uint32_t>) {
            q = qfn(target, static_cast<uint32_t>(i));
        } else {
            q = qfn(target);
        }
        q_out[i] = q;
        err_buf[i] = double(w_in[i]) - double(q);
        const double lte_i = double(target) - double(q);
        const double di = (D_opt != nullptr) ? double(D_opt[i]) : 1.0;
        quad_err += di * lte_i * lte_i;
    }
    return quad_err;
}

// Quantize a full weight row of length `K` (`K % 16 == 0`) over 16x16 Hessian blocks using precomputed U/D.
// Supports ANY callback signature:
//   - Block callback:  `void(const float w_blk[16], const float U[16][16], const float D[16], float q_blk[16], uint32_t blk_idx)`
//   - Block callback:  `void(const float w_blk[16], const float U[16][16], float q_blk[16], uint32_t blk_idx)`
//   - Scalar callback: `float(float target, uint32_t blk_idx, uint32_t elem_idx)`
//   - Scalar callback: `float(float target)`
template <typename QuantFn>
static inline void ldlq_quantize_row_block16_precomp(const float *w_row,
                                                     uint32_t K,
                                                     const float *U_blocks_16x16,
                                                     const float *D_blocks_16,
                                                     float *w_q_out,
                                                     QuantFn &&qfn) {
    if ((K & 15u) != 0u) {
        throw std::invalid_argument("moduqb2::ldlq_quantize_row_block16: K must be a multiple of 16");
    }
    const uint32_t n_blocks = K >> 4u;
    alignas(64) float zero_U[16][16] = {};
    alignas(64) float unit_D[16];
    for (uint32_t i = 0u; i < 16u; ++i) unit_D[i] = 1.0f;

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const float *w_blk = w_row + size_t(b) * 16u;
        float *q_blk = w_q_out + size_t(b) * 16u;
        const float (*U_ptr)[16] = U_blocks_16x16
            ? reinterpret_cast<const float (*)[16]>(U_blocks_16x16 + size_t(b) * 256u)
            : zero_U;
        const float *D_ptr = D_blocks_16 ? (D_blocks_16 + size_t(b) * 16u) : unit_D;

        if constexpr (std::is_invocable_v<QuantFn, const float *, const float (*)[16], const float *, float *, uint32_t>) {
            qfn(w_blk, U_ptr, D_ptr, q_blk, b);
        } else if constexpr (std::is_invocable_v<QuantFn, const float *, const float (*)[16], float *, uint32_t>) {
            qfn(w_blk, U_ptr, q_blk, b);
        } else if constexpr (std::is_invocable_r_v<float, QuantFn, float, uint32_t, uint32_t>) {
            ldlq_quantize_block16(
                w_blk, U_ptr, q_blk,
                [&](float target, uint32_t idx) noexcept -> float { return qfn(target, b, idx); },
                D_ptr);
        } else {
            static_assert(std::is_invocable_r_v<float, QuantFn, float>,
                          "ldlq_quantize_row_block16 callback must match a supported scalar or block signature");
            ldlq_quantize_block16(
                w_blk, U_ptr, q_blk,
                [&](float target, uint32_t) noexcept -> float { return qfn(target); },
                D_ptr);
        }
    }
}

// Quantize a weight row of length `K` (`K % 16 == 0`) directly from raw 16x16 Hessian blocks (size (K/16)*256 floats).
// If `H_blocks_16x16 == nullptr`, falls back cleanly to isotropic identity Hessian (U = 0, D = 1).
template <typename QuantFn>
static inline void ldlq_quantize_row_block16(const float *w_row,
                                             uint32_t K,
                                             const float *H_blocks_16x16,
                                             float *w_q_out,
                                             QuantFn &&qfn,
                                             float damp = 1e-4f) {
    if ((K & 15u) != 0u) {
        throw std::invalid_argument("moduqb2::ldlq_quantize_row_block16: K must be a multiple of 16");
    }
    if (H_blocks_16x16 == nullptr) {
        ldlq_quantize_row_block16_precomp(w_row, K, nullptr, nullptr, w_q_out, std::forward<QuantFn>(qfn));
        return;
    }
    const uint32_t n_blocks = K >> 4u;
    std::vector<float> U_all(size_t(n_blocks) * 256u, 0.0f);
    std::vector<float> D_all(size_t(n_blocks) * 16u, 1.0f);
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const auto *Hb = reinterpret_cast<const float (*)[16]>(H_blocks_16x16 + size_t(b) * 256u);
        auto *Ub       = reinterpret_cast<float (*)[16]>(U_all.data() + size_t(b) * 256u);
        cholesky_ldlt_16(Hb, Ub, damp, D_all.data() + size_t(b) * 16u);
    }
    ldlq_quantize_row_block16_precomp(w_row, K, U_all.data(), D_all.data(), w_q_out, std::forward<QuantFn>(qfn));
}

// =============================================================================
// 3. TB1920 (1.875 bpw) Block-16 Ternary Codebook Format
//    Geometry: 16x16 weight tile (256 weights) packed into EXACTLY 60 bytes!
//      60 B * 8 bits / 256 weights = 1.875 bpw exact.
//
//    Bit-exact hardware/SFPU layout (`Tb1920Tile16`, 60 B):
//      [0]      uint8_t meta0:
//                 bits [5:0] = exp6 (0 => exact zero tile; 1..63 => tile_base = 2^(exp6 - 40))
//                 bits [7:6] = trit255 (2-bit code for weight[15][15]: 0->0, 1->+1, 2->-1)
//      [1..8]   uint8_t scales[8]:
//                 16 x 4-bit unsigned per-row fine scales fs[0..15] in [0..15]
//                 scales[r >> 1]: low nibble = row (r & ~1), high nibble = row (r | 1)
//                 effective row scale s[r] = ldexp(float(fs[r]), int(exp6) - 43) = (fs[r] / 8.0) * 2^(exp6 - 40)
//      [9..59]  uint8_t codes[51]:
//                 51 base-3 packed bytes = 255 trits (weights 0..254 in row-major idx = r*16 + c)
//                 each byte b in [0..242] = t0 + 3*t1 + 9*t2 + 27*t3 + 81*t4, t_k in {0->0, 1->+1, 2->-1}
//                 Unpacks on Blackhole SFPU with zero hardware divider via exact multiply-shift:
//                   q = (b * 171u) >> 9u;  rem = b - 3u * q;   // 100% exact for all b in [0..511]!
// =============================================================================

static constexpr uint32_t kTb1920TileBytes = 60u;
static constexpr double   kTb1920Bpw       = 1.875; // 60 * 8 / 256
static constexpr int      kTb1920ExpBias   = 40;    // exp6 in [1..63] => 2^[-39..+23], with fs/8 => [2^-42 .. 15*2^20]

struct Tb1920Tile16 {
    uint8_t meta0;      // [5:0] exp6, [7:6] trit255
    uint8_t scales[8];  // 16 x 4-bit per-row fine scales
    uint8_t codes[51];  // 51 x 5-trit base-3 bytes (255 trits)
};
static_assert(sizeof(Tb1920Tile16) == kTb1920TileBytes, "Tb1920Tile16 must be exactly 60 bytes (1.875 bpw)");

static inline constexpr uint32_t tb1920_strip_bytes(uint32_t k) noexcept {
    return (k >> 4u) * kTb1920TileBytes;
}

static inline constexpr uint32_t tb1920_strip_dram_stride(uint32_t k) noexcept {
    return (tb1920_strip_bytes(k) + 63u) & ~63u; // 64-byte GDDR6 NoC alignment
}

static inline uint8_t tb1920_pack_5trits(const uint8_t t[5]) noexcept {
    return static_cast<uint8_t>(t[0] + 3u * t[1] + 9u * t[2] + 27u * t[3] + 81u * t[4]);
}

// Blackhole SFPU-compatible zero-divider base-3 unpack: (b * 171u) >> 9u == b / 3u for all b in [0..511].
static inline void tb1920_unpack_5trits(uint8_t byte_val, uint8_t t[5]) noexcept {
    uint32_t b = byte_val;
    for (uint32_t j = 0u; j < 5u; ++j) {
        const uint32_t q = (b * 171u) >> 9u;
        t[j] = static_cast<uint8_t>(b - 3u * q);
        b = q;
    }
}

static inline float tb1920_row_scale(uint8_t exp6, uint8_t fs4) noexcept {
    if (exp6 == 0u || fs4 == 0u) return 0.0f;
    return std::ldexp(static_cast<float>(fs4), int(exp6) - (kTb1920ExpBias + 3));
}

// Exact globally-optimal continuous ternary scale alpha* > 0 for 16 weights minimizing MSE(w, {-a, 0, +a}).
// Proof: Optimal nonzero support is a top-m prefix of |w|_{(0)} >= ... >= |w|_{(15)}, with alpha_m = mean of top m.
static inline float tb1920_lloyd_optimal_scale16(const float w[16]) noexcept {
    float mags[16];
    for (uint32_t i = 0u; i < 16u; ++i) {
        mags[i] = std::fabs(w[i]);
    }
    std::sort(mags, mags + 16, [](float a, float b) { return a > b; });
    if (!(mags[0] > 0.0f)) return 0.0f;

    double prefix_sum = 0.0;
    double best_gain = -1.0;
    double best_alpha = double(mags[0]);
    for (uint32_t m = 1u; m <= 16u; ++m) {
        prefix_sum += double(mags[m - 1u]);
        // MSE(m) = sum(w^2) - (prefix_sum^2) / m => maximizing (prefix_sum^2) / m minimizes MSE globally!
        const double gain = (prefix_sum * prefix_sum) / double(m);
        if (gain > best_gain) {
            best_gain = gain;
            best_alpha = prefix_sum / double(m);
        }
    }
    return static_cast<float>(best_alpha);
}

// Pack one 16x16 FP32 tile (rows separated by `row_stride` floats) into 60-byte TB1920 format.
// Uses exact Lloyd-optimal scale search across candidate tile exponents and 4-bit per-row fine scales,
// optionally guided by Block-16 LDLQ error-feedback (U_opt, D_opt).
static inline void pack_tb1920_tile16(const float *w_tile,
                                      uint32_t row_stride,
                                      Tb1920Tile16 &out,
                                      const float (*U_opt)[16] = nullptr,
                                      const float *D_opt = nullptr) noexcept {
    std::memset(&out, 0, sizeof(out));

    float opt_alpha[16];
    float max_alpha = 0.0f;
    for (uint32_t r = 0u; r < 16u; ++r) {
        opt_alpha[r] = tb1920_lloyd_optimal_scale16(w_tile + size_t(r) * row_stride);
        if (opt_alpha[r] > max_alpha) max_alpha = opt_alpha[r];
    }
    if (!(max_alpha > 0.0f)) {
        return; // Exact zero tile (meta0 = 0)
    }

    // Ideal tile exponent places max_alpha near (15/8) * 2^(exp6 - 40) = 1.875 * 2^(exp6 - 40)
    const int e_center = static_cast<int>(std::ceil(std::log2(double(max_alpha) / 1.875))) + kTb1920ExpBias;
    const int e_lo = std::clamp(e_center - 2, 1, 63);
    const int e_hi = std::clamp(e_center + 1, 1, 63);

    uint8_t best_exp6 = static_cast<uint8_t>(std::clamp(e_center, 1, 63));
    uint8_t best_fs[16] = {};
    uint8_t best_trits[256] = {};
    double  best_tile_err = std::numeric_limits<double>::infinity();

    for (int cand_e = e_lo; cand_e <= e_hi; ++cand_e) {
        const double step = std::ldexp(1.0, cand_e - (kTb1920ExpBias + 3)); // 2^(cand_e - 43)
        double tile_err = 0.0;
        uint8_t cand_fs[16] = {};
        uint8_t cand_trits[256] = {};

        for (uint32_t r = 0u; r < 16u; ++r) {
            const float *wr = w_tile + size_t(r) * row_stride;
            double best_row_err = std::numeric_limits<double>::infinity();
            uint8_t best_r_fs = 0u;
            uint8_t best_r_t[16] = {};

            // Evaluate fs = 0 (all-zero row) plus window around continuous Lloyd-optimal scale
            const int fs_est = std::clamp(static_cast<int>(std::lrint(double(opt_alpha[r]) / step)), 1, 15);
            const int fs_lo = std::max(1, fs_est - 2);
            const int fs_hi = std::min(15, fs_est + 2);

            // Check fs = 0 baseline
            {
                double e0 = 0.0;
                if (U_opt != nullptr) {
                    float q_zero[16];
                    e0 = ldlq_quantize_block16(
                        wr, U_opt, q_zero,
                        [](float, uint32_t) noexcept -> float { return 0.0f; },
                        D_opt);
                } else {
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        const double v = double(wr[c]);
                        e0 += v * v;
                    }
                }
                best_row_err = e0;
                best_r_fs = 0u;
                std::memset(best_r_t, 0, 16u);
            }

            for (int fs = fs_lo; fs <= fs_hi; ++fs) {
                const float sc = static_cast<float>(double(fs) * step);
                const float thr = 0.5f * sc;
                uint8_t rt[16];
                double r_err = 0.0;

                if (U_opt != nullptr) {
                    float q_tmp[16];
                    r_err = ldlq_quantize_block16(
                        wr, U_opt, q_tmp,
                        [&](float target, uint32_t idx) noexcept -> float {
                            if (target >= thr) {
                                rt[idx] = 1u;
                                return sc;
                            }
                            if (target <= -thr) {
                                rt[idx] = 2u;
                                return -sc;
                            }
                            rt[idx] = 0u;
                            return 0.0f;
                        },
                        D_opt);
                } else {
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        const float v = wr[c];
                        float q = 0.0f;
                        if (v >= thr) {
                            rt[c] = 1u;
                            q = sc;
                        } else if (v <= -thr) {
                            rt[c] = 2u;
                            q = -sc;
                        } else {
                            rt[c] = 0u;
                            q = 0.0f;
                        }
                        const double d = double(v) - double(q);
                        r_err += d * d;
                    }
                }

                if (r_err < best_row_err) {
                    best_row_err = r_err;
                    best_r_fs = static_cast<uint8_t>(fs);
                    std::memcpy(best_r_t, rt, 16u);
                }
            }

            cand_fs[r] = best_r_fs;
            std::memcpy(cand_trits + r * 16u, best_r_t, 16u);
            tile_err += best_row_err;
        }

        if (tile_err < best_tile_err) {
            best_tile_err = tile_err;
            best_exp6 = static_cast<uint8_t>(cand_e);
            std::memcpy(best_fs, cand_fs, 16u);
            std::memcpy(best_trits, cand_trits, 256u);
        }
    }

    out.meta0 = static_cast<uint8_t>((best_exp6 & 0x3Fu) | ((best_trits[255] & 0x03u) << 6u));
    for (uint32_t p = 0u; p < 8u; ++p) {
        out.scales[p] = static_cast<uint8_t>((best_fs[2u * p] & 0x0Fu) | ((best_fs[2u * p + 1u] & 0x0Fu) << 4u));
    }
    for (uint32_t b = 0u; b < 51u; ++b) {
        out.codes[b] = tb1920_pack_5trits(best_trits + b * 5u);
    }
}

// Unpack one 60-byte TB1920 tile back into a 16x16 FP32 tile (rows separated by `row_stride`).
static inline void unpack_tb1920_tile16(const Tb1920Tile16 &in,
                                        float *out_tile,
                                        uint32_t row_stride) noexcept {
    const uint8_t exp6 = in.meta0 & 0x3Fu;
    if (exp6 == 0u) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            std::memset(out_tile + size_t(r) * row_stride, 0, 16u * sizeof(float));
        }
        return;
    }

    float r_scale[16];
    for (uint32_t p = 0u; p < 8u; ++p) {
        r_scale[2u * p]      = tb1920_row_scale(exp6, in.scales[p] & 0x0Fu);
        r_scale[2u * p + 1u] = tb1920_row_scale(exp6, (in.scales[p] >> 4u) & 0x0Fu);
    }

    uint8_t trits[256];
    for (uint32_t b = 0u; b < 51u; ++b) {
        tb1920_unpack_5trits(in.codes[b], trits + b * 5u);
    }
    trits[255] = static_cast<uint8_t>((in.meta0 >> 6u) & 0x03u);

    for (uint32_t r = 0u; r < 16u; ++r) {
        const float sc = r_scale[r];
        const float lut[4] = {0.0f, sc, -sc, 0.0f};
        float *dst = out_tile + size_t(r) * row_stride;
        const uint8_t *tr = trits + r * 16u;
        for (uint32_t c = 0u; c < 16u; ++c) {
            dst[c] = lut[tr[c] & 3u];
        }
    }
}

// Pack a 16-row strip [16, k] (`k % 16 == 0`) into contiguous TB1920 bytes ((k/16) * 60 B).
// Optional `U_blocks_16x16` ((k/16)*256 floats) and `D_blocks_16` ((k/16)*16 floats) enable LDLQ.
static inline std::vector<uint8_t> pack_tb1920_strip(const float *w16,
                                                     uint32_t k,
                                                     const float *U_blocks_16x16 = nullptr,
                                                     const float *D_blocks_16 = nullptr) {
    if ((k & 15u) != 0u) {
        throw std::invalid_argument("moduqb2::pack_tb1920_strip: k must be a multiple of 16");
    }
    const uint32_t k_tiles = k >> 4u;
    std::vector<uint8_t> out(size_t(k_tiles) * kTb1920TileBytes, 0u);
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        Tb1920Tile16 tile{};
        const float (*U_ptr)[16] = U_blocks_16x16
            ? reinterpret_cast<const float (*)[16]>(U_blocks_16x16 + size_t(kt) * 256u)
            : nullptr;
        const float *D_ptr = D_blocks_16 ? (D_blocks_16 + size_t(kt) * 16u) : nullptr;
        pack_tb1920_tile16(w16 + size_t(kt) * 16u, k, tile, U_ptr, D_ptr);
        std::memcpy(out.data() + size_t(kt) * kTb1920TileBytes, &tile, kTb1920TileBytes);
    }
    return out;
}

// Unpack a TB1920 strip back into [16, k] row-major FP32.
static inline void unpack_tb1920_strip(const uint8_t *packed, uint32_t k, float *out16) noexcept {
    const uint32_t k_tiles = k >> 4u;
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        Tb1920Tile16 tile{};
        std::memcpy(&tile, packed + size_t(kt) * kTb1920TileBytes, kTb1920TileBytes);
        unpack_tb1920_tile16(tile, out16 + size_t(kt) * 16u, k);
    }
}

// Built-in Block-16 LDLQ quantizer functors for all 4 Blackhole formats (TB1920, BH-TQ1_75, BFP2_b, MXFP4).
namespace ldlq_quantizers {

// Continuous/4-bit-scale TB1920 block-16 LDLQ quantizer.
static inline void block16_tb1920(const float w_blk[16],
                                  const float U[16][16],
                                  const float D[16],
                                  float q_blk[16],
                                  uint32_t) noexcept {
    const float alpha = tb1920_lloyd_optimal_scale16(w_blk);
    if (!(alpha > 0.0f)) {
        std::memset(q_blk, 0, 16u * sizeof(float));
        return;
    }
    double best_err = std::numeric_limits<double>::infinity();
    float best_q[16] = {};
    // Fine 9-point scale sweep around continuous Lloyd scale under exact Hessian objective
    for (int k = -4; k <= 4; ++k) {
        const float sc = alpha * (1.0f + 0.075f * float(k));
        if (!(sc > 0.0f)) continue;
        const float thr = 0.5f * sc;
        float q_tmp[16];
        const double err = ldlq_quantize_block16(
            w_blk, U, q_tmp,
            [&](float target, uint32_t) noexcept -> float {
                if (target >= thr) return sc;
                if (target <= -thr) return -sc;
                return 0.0f;
            },
            D);
        if (err < best_err) {
            best_err = err;
            std::memcpy(best_q, q_tmp, 16u * sizeof(float));
        }
    }
    std::memcpy(q_blk, best_q, 16u * sizeof(float));
}

// Power-of-2 ternary (BH-TQ1_75 / BFP2_b) block-16 LDLQ quantizer.
static inline void block16_pow2_ternary(const float w_blk[16],
                                        const float U[16][16],
                                        const float D[16],
                                        float q_blk[16],
                                        uint32_t) noexcept {
    float max_abs = 0.0f;
    for (uint32_t i = 0u; i < 16u; ++i) max_abs = std::max(max_abs, std::fabs(w_blk[i]));
    if (!(max_abs > 0.0f)) {
        std::memset(q_blk, 0, 16u * sizeof(float));
        return;
    }
    const int e0 = int((std::bit_cast<uint32_t>(max_abs) >> 23u) & 0xFFu);
    const int lo = std::max(7, e0 - 3);
    const int hi = std::min(254, e0 + 1);
    double best_err = std::numeric_limits<double>::infinity();
    float best_q[16] = {};
    for (int ce = lo; ce <= hi; ++ce) {
        const float sc = std::ldexp(1.0f, ce - 127);
        const float thr = 0.5f * sc;
        float q_tmp[16];
        const double err = ldlq_quantize_block16(
            w_blk, U, q_tmp,
            [&](float target, uint32_t) noexcept -> float {
                if (target >= thr) return sc;
                if (target <= -thr) return -sc;
                return 0.0f;
            },
            D);
        if (err < best_err) {
            best_err = err;
            std::memcpy(best_q, q_tmp, 16u * sizeof(float));
        }
    }
    std::memcpy(q_blk, best_q, 16u * sizeof(float));
}

// OCP MXFP4 (UE8M0 + E2M1) block-16 LDLQ quantizer.
static inline void block16_mxfp4(const float w_blk[16],
                                 const float U[16][16],
                                 const float D[16],
                                 float q_blk[16],
                                 uint32_t) noexcept {
    static constexpr float kE2m1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float max_abs = 0.0f;
    for (uint32_t i = 0u; i < 16u; ++i) max_abs = std::max(max_abs, std::fabs(w_blk[i]));
    if (!(max_abs > 0.0f)) {
        std::memset(q_blk, 0, 16u * sizeof(float));
        return;
    }
    const int e0 = std::clamp(static_cast<int>(std::ceil(std::log2(double(max_abs) / 6.0))) + 127, 1, 254);
    const int lo = std::max(1, e0 - 2);
    const int hi = std::min(254, e0 + 1);
    double best_err = std::numeric_limits<double>::infinity();
    float best_q[16] = {};
    for (int ce = lo; ce <= hi; ++ce) {
        const float sc = std::ldexp(1.0f, ce - 127);
        const float inv_sc = std::ldexp(1.0f, 127 - ce);
        float q_tmp[16];
        const double err = ldlq_quantize_block16(
            w_blk, U, q_tmp,
            [&](float target, uint32_t) noexcept -> float {
                const float ax = std::fabs(target) * inv_sc;
                uint32_t mag = 0u;
                if (ax >= 0.25f) {
                    if (ax < 0.75f)      mag = 1u;
                    else if (ax < 1.25f) mag = 2u;
                    else if (ax < 1.75f) mag = 3u;
                    else if (ax < 2.50f) mag = 4u;
                    else if (ax < 3.50f) mag = 5u;
                    else if (ax < 5.00f) mag = 6u;
                    else                 mag = 7u;
                }
                const float val = kE2m1Mag[mag] * sc;
                return (target < 0.0f && mag != 0u) ? -val : val;
            },
            D);
        if (err < best_err) {
            best_err = err;
            std::memcpy(best_q, q_tmp, 16u * sizeof(float));
        }
    }
    std::memcpy(q_blk, best_q, 16u * sizeof(float));
}

} // namespace ldlq_quantizers

// End-to-end H32 + Block-16 LDLQ + TB1920 matrix quantization result & entry points.
struct H32LdlqTb1920Matrix {
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t strip_bytes = 0u;
    uint32_t strip_dram_stride = 0u; // 64-byte GDDR6-aligned stride
    double   bpw = kTb1920Bpw;
    std::vector<uint8_t> packed;     // (rows / 16) * strip_bytes contiguous packed TB1920 tiles
};

// Quantize a [rows, cols] FP32 matrix (`rows % 16 == 0`, `cols % 32 == 0`) with:
//   1. H32 Hadamard incoherence rotation along K
//   2. Optional Block-16 LDLQ Hessian error-feedback (`H_blocks_16x16` of size `(cols/16)*256` floats, already in H32 space)
//   3. Lloyd-optimal TB1920 (60 B / 16x16 tile = 1.875 bpw exact) packing
static inline H32LdlqTb1920Matrix quantize_matrix_h32_ldlq_tb1920(const float *w,
                                                                  uint32_t rows,
                                                                  uint32_t cols,
                                                                  const float *H_rot_blocks_16x16 = nullptr,
                                                                  float damp = 1e-4f) {
    if ((rows & 15u) != 0u || (cols & 31u) != 0u) {
        throw std::invalid_argument("moduqb2::quantize_matrix_h32_ldlq_tb1920: rows%16==0 and cols%32==0 required");
    }
    const uint32_t n_strips = rows >> 4u;
    const uint32_t k_tiles  = cols >> 4u;
    const uint32_t sbytes   = tb1920_strip_bytes(cols);

    // Step 1: H32 incoherence rotation along K
    std::vector<float> w_rot(w, w + size_t(rows) * size_t(cols));
    hadamard_rows_32_avx512(w_rot.data(), rows, cols);

    // Step 2: Precompute Block-16 LDL^T Cholesky factors once across all rows
    std::vector<float> U_all;
    std::vector<float> D_all;
    const float *U_ptr = nullptr;
    const float *D_ptr = nullptr;
    if (H_rot_blocks_16x16 != nullptr) {
        U_all.assign(size_t(k_tiles) * 256u, 0.0f);
        D_all.assign(size_t(k_tiles) * 16u, 1.0f);
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const auto *Hb = reinterpret_cast<const float (*)[16]>(H_rot_blocks_16x16 + size_t(kt) * 256u);
            auto *Ub       = reinterpret_cast<float (*)[16]>(U_all.data() + size_t(kt) * 256u);
            cholesky_ldlt_16(Hb, Ub, damp, D_all.data() + size_t(kt) * 16u);
        }
        U_ptr = U_all.data();
        D_ptr = D_all.data();
    }

    // Step 3: Pack all 16-row strips in parallel into TB1920 (60 B / 16x16 tile)
    H32LdlqTb1920Matrix res{};
    res.rows              = rows;
    res.cols              = cols;
    res.strip_bytes       = sbytes;
    res.strip_dram_stride = tb1920_strip_dram_stride(cols);
    res.packed.resize(size_t(n_strips) * size_t(sbytes), 0u);
    res.bpw               = (double(res.packed.size()) * 8.0) / (double(rows) * double(cols));

    #pragma omp parallel for schedule(static) if (n_strips >= 4u && !omp_in_parallel())
    for (uint32_t s = 0u; s < n_strips; ++s) {
        const float *strip_w = w_rot.data() + size_t(s) * 16u * size_t(cols);
        uint8_t *dst_strip   = res.packed.data() + size_t(s) * size_t(sbytes);
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            Tb1920Tile16 tile{};
            const float (*Ut)[16] = U_ptr ? reinterpret_cast<const float (*)[16]>(U_ptr + size_t(kt) * 256u) : nullptr;
            const float *Dt       = D_ptr ? (D_ptr + size_t(kt) * 16u) : nullptr;
            pack_tb1920_tile16(strip_w + size_t(kt) * 16u, cols, tile, Ut, Dt);
            std::memcpy(dst_strip + size_t(kt) * kTb1920TileBytes, &tile, kTb1920TileBytes);
        }
    }
    return res;
}

// Reconstruct an H32+TB1920 matrix back to original weight space (unpack + inverse H32).
static inline void dequantize_matrix_h32_tb1920(const H32LdlqTb1920Matrix &q, float *w_out) {
    const uint32_t n_strips = q.rows >> 4u;
    #pragma omp parallel for schedule(static) if (n_strips >= 4u && !omp_in_parallel())
    for (uint32_t s = 0u; s < n_strips; ++s) {
        unpack_tb1920_strip(q.packed.data() + size_t(s) * size_t(q.strip_bytes),
                            q.cols,
                            w_out + size_t(s) * 16u * size_t(q.cols));
    }
    // H32 is exact self-inverse: W_hat = W_rot_hat * H_32
    hadamard_rows_32_avx512(w_out, q.rows, q.cols);
}

// Direct apples-to-apples metric evaluator compatible with bh_gsq::QuantMetrics.
static inline bh_gsq::QuantMetrics evaluate_matrix_h32_ldlq_tb1920(const float *w,
                                                                   uint32_t rows,
                                                                   uint32_t cols,
                                                                   const float *H_rot_blocks_16x16 = nullptr,
                                                                   float damp = 1e-4f) {
    const H32LdlqTb1920Matrix q = quantize_matrix_h32_ldlq_tb1920(w, rows, cols, H_rot_blocks_16x16, damp);
    std::vector<float> dec(size_t(rows) * size_t(cols), 0.0f);
    dequantize_matrix_h32_tb1920(q, dec.data());

    double sig_sq = 0.0, rec_sq = 0.0, dot = 0.0, err_sq = 0.0, max_err = 0.0;
    const size_t n = size_t(rows) * size_t(cols);
    for (size_t i = 0u; i < n; ++i) {
        const double a = double(w[i]);
        const double b = double(dec[i]);
        const double d = a - b;
        sig_sq += a * a;
        rec_sq += b * b;
        dot    += a * b;
        err_sq += d * d;
        max_err = std::max(max_err, std::fabs(d));
    }

    bh_gsq::QuantMetrics m{};
    m.packed_bytes = q.packed.size();
    m.bpw          = q.bpw;
    m.rmse         = std::sqrt(err_sq / double(n));
    m.max_abs_err  = max_err;
    m.sqnr_db      = (err_sq > 0.0) ? (10.0 * std::log10(sig_sq / err_sq)) : 99.0;
    m.cosine_sim   = (sig_sq > 0.0 && rec_sq > 0.0) ? (dot / std::sqrt(sig_sq * rec_sq)) : 1.0;
    return m;
}

// =============================================================================
// 4. Asymmetric (GU, DN) Lagrange RCO Bit-Allocation Solver
//    Candidate Blackhole formats:
//      0: BH_TQ1_75 (1.750 bpw,  56 B / 256)
//      1: TB1920    (1.875 bpw,  60 B / 256)
//      2: BFP2_b    (2.500 bpw,  80 B / 256)
//      3: BH_IQ3    (3.750 bpw, 120 B / 256)
//      4: BFP4_b    (4.500 bpw, 144 B / 256)
//      5: BFP8_b    (8.500 bpw, 272 B / 256) [optional]
//
//    Solves discrete convex-hull Lagrange RCO:
//      min_{f} sum_i w_i * D_i(f_i) + lambda * sum_i B_i(f_i)
//      s.t.    sum_i B_i(f_i) <= budget_bytes
//    where w_i = heat_weight_i * (is_down_proj ? down_proj_mult : gate_up_mult)
//    and   D_i(f) = n_params_i * mse_by_fmt[f] (additive total squared error).
// =============================================================================

enum class RcoFormatIdx : uint8_t {
    BhTq1_75 = 0u,
    Tb1920   = 1u,
    Bfp2     = 2u,
    BhIq3    = 3u,
    Bfp4     = 4u,
    Bfp8     = 5u,
};

static constexpr uint32_t kRcoBaseFormats = 5u;
static constexpr uint32_t kRcoMaxFormats  = 6u;

inline constexpr std::array<uint32_t, kRcoMaxFormats> kRcoTileBytes = {
    56u, 60u, 80u, 120u, 144u, 272u
};

inline constexpr std::array<double, kRcoMaxFormats> kRcoFormatBpw = {
    1.750, 1.875, 2.500, 3.750, 4.500, 8.500
};

inline constexpr std::array<const char *, kRcoMaxFormats> kRcoFormatNames = {
    "BH-TQ1_75", "TB1920", "BFP2_b", "BH-IQ3", "BFP4_b", "BFP8_b"
};

static inline constexpr uint64_t rco_tensor_bytes(uint64_t n_params, uint32_t fmt_idx) noexcept {
    // Exact integer tile-byte ceiling: ceil(n_params * tile_bytes / 256)
    const uint64_t tb = kRcoTileBytes[fmt_idx];
    return (n_params / 256ull) * tb + (((n_params % 256ull) * tb + 255ull) / 256ull);
}

struct RcoTensorJob {
    uint32_t id = 0u;
    bool is_down_proj = false;
    double heat_weight = 1.0;
    uint64_t n_params = 0ull;
    std::array<double, kRcoBaseFormats> mse_by_fmt = {}; // {BH_TQ1_75, TB1920, BFP2_b, BH_IQ3, BFP4_b}
    double mse_bfp8 = -1.0;                              // Optional 6th format BFP8_b (active if >= 0.0 & allow_bfp8)
};

struct AsymmetricRcoConfig {
    double gate_up_mult = 1.0;
    double down_proj_mult = 2.0;    // Must satisfy down_proj_mult > gate_up_mult > 0
    bool allow_bfp8 = false;
    uint32_t bisection_iters = 64u;
};

struct AsymmetricRcoResult {
    bool feasible = true;
    double lambda = 0.0;
    uint64_t budget_bytes = 0ull;
    uint64_t used_bytes = 0ull;
    uint64_t total_params = 0ull;
    double avg_bpw = 0.0;
    double total_weighted_distortion = 0.0;
    double avg_bpw_down = 0.0;
    double avg_bpw_gate_up = 0.0;
    std::array<uint32_t, kRcoMaxFormats> count_by_fmt = {};
    std::array<uint32_t, kRcoMaxFormats> down_count_by_fmt = {};
    std::array<uint32_t, kRcoMaxFormats> gu_count_by_fmt = {};
    std::vector<uint8_t> assigned_fmt;
};

class AsymmetricRcoSolver {
public:
    static inline double effective_weight(const RcoTensorJob &job, const AsymmetricRcoConfig &cfg) noexcept {
        return job.heat_weight * (job.is_down_proj ? cfg.down_proj_mult : cfg.gate_up_mult);
    }

    static inline double job_distortion(const RcoTensorJob &job, uint32_t fmt_idx, const AsymmetricRcoConfig &cfg) noexcept {
        const double mse = (fmt_idx < kRcoBaseFormats) ? job.mse_by_fmt[fmt_idx] : job.mse_bfp8;
        return effective_weight(job, cfg) * double(job.n_params) * mse;
    }

    // Evaluate total weighted distortion & bytes if every job is uniformly quantized to `fmt_idx`.
    static inline std::pair<double, uint64_t> evaluate_uniform(const std::vector<RcoTensorJob> &jobs,
                                                               uint32_t fmt_idx,
                                                               const AsymmetricRcoConfig &cfg = {}) noexcept {
        double total_dist = 0.0;
        uint64_t total_bytes = 0ull;
        for (const auto &j : jobs) {
            total_dist  += job_distortion(j, fmt_idx, cfg);
            total_bytes += rco_tensor_bytes(j.n_params, fmt_idx);
        }
        return {total_dist, total_bytes};
    }

    // Solve the exact discrete convex-hull Lagrange RCO problem via bisection on lambda + residual greedy polish.
    static inline AsymmetricRcoResult solve(const std::vector<RcoTensorJob> &jobs,
                                            uint64_t budget_bytes,
                                            const AsymmetricRcoConfig &cfg = {}) {
        if (!(cfg.gate_up_mult > 0.0) || !(cfg.down_proj_mult > cfg.gate_up_mult)) {
            throw std::invalid_argument("moduqb2::AsymmetricRcoSolver: require down_proj_mult > gate_up_mult > 0");
        }

        const size_t N = jobs.size();
        AsymmetricRcoResult res{};
        res.budget_bytes = budget_bytes;
        res.assigned_fmt.assign(N, 0u);
        if (N == 0u) return res;

        // Precompute flat per-job (bytes, weighted_distortion) arrays & lower convex hull vertices
        struct JobHull {
            uint8_t  nf = 0u;
            uint8_t  nhull = 0u;
            uint8_t  hull_idx[kRcoMaxFormats] = {};
            uint64_t bytes[kRcoMaxFormats] = {};
            double   dist[kRcoMaxFormats] = {};
        };

        std::vector<JobHull> hulls(N);
        uint64_t min_bytes_total = 0ull;
        uint64_t opt_dist_bytes  = 0ull;
        double   max_slope       = 0.0;

        for (size_t i = 0u; i < N; ++i) {
            const RcoTensorJob &j = jobs[i];
            JobHull &h = hulls[i];
            const uint8_t nf = (cfg.allow_bfp8 && j.mse_bfp8 >= 0.0) ? uint8_t(kRcoMaxFormats) : uint8_t(kRcoBaseFormats);
            h.nf = nf;
            const double w_eff = effective_weight(j, cfg) * double(j.n_params);
            for (uint8_t f = 0u; f < nf; ++f) {
                h.bytes[f] = rco_tensor_bytes(j.n_params, f);
                const double mse = (f < kRcoBaseFormats) ? j.mse_by_fmt[f] : j.mse_bfp8;
                h.dist[f] = w_eff * mse;
            }
            min_bytes_total += h.bytes[0];

            // Build lower convex hull of (bytes[f], dist[f]) keeping strictly decreasing distortion points
            uint8_t stk[kRcoMaxFormats];
            uint8_t top = 0u;
            for (uint8_t f = 0u; f < nf; ++f) {
                // Skip strictly dominated higher-byte point with >= distortion
                if (top > 0u && h.dist[f] >= h.dist[stk[top - 1u]]) continue;
                if (top > 0u && h.bytes[f] == h.bytes[stk[top - 1u]]) {
                    stk[top - 1u] = f;
                    continue;
                }
                while (top >= 2u) {
                    const uint8_t a = stk[top - 2u];
                    const uint8_t b = stk[top - 1u];
                    const double db_ab = double(h.bytes[b] - h.bytes[a]);
                    const double db_bc = double(h.bytes[f] - h.bytes[b]);
                    if (!(db_ab > 0.0) || !(db_bc > 0.0)) break;
                    const double slope_ab = (h.dist[a] - h.dist[b]) / db_ab;
                    const double slope_bc = (h.dist[b] - h.dist[f]) / db_bc;
                    if (slope_bc >= slope_ab) {
                        --top; // b is above the chord (a, f) -> not on lower convex hull
                    } else {
                        break;
                    }
                }
                stk[top++] = f;
            }
            h.nhull = top;
            for (uint8_t k = 0u; k < top; ++k) {
                h.hull_idx[k] = stk[k];
            }
            opt_dist_bytes += h.bytes[stk[top - 1u]];
            if (top >= 2u) {
                const uint8_t f0 = stk[0];
                const uint8_t f1 = stk[1];
                const double db0 = double(h.bytes[f1] - h.bytes[f0]);
                if (db0 > 0.0) {
                    const double s0 = (h.dist[f0] - h.dist[f1]) / db0;
                    if (s0 > max_slope) max_slope = s0;
                }
            }
        }

        auto finalize_stats = [&](double lam) {
            res.lambda = lam;
            res.used_bytes = 0ull;
            res.total_params = 0ull;
            res.total_weighted_distortion = 0.0;
            res.count_by_fmt.fill(0u);
            res.down_count_by_fmt.fill(0u);
            res.gu_count_by_fmt.fill(0u);

            uint64_t dn_bytes = 0ull, dn_params = 0ull;
            uint64_t gu_bytes = 0ull, gu_params = 0ull;
            for (size_t i = 0u; i < N; ++i) {
                const uint8_t f = res.assigned_fmt[i];
                const uint64_t b = hulls[i].bytes[f];
                res.used_bytes                += b;
                res.total_params              += jobs[i].n_params;
                res.total_weighted_distortion += hulls[i].dist[f];
                res.count_by_fmt[f]           += 1u;
                if (jobs[i].is_down_proj) {
                    res.down_count_by_fmt[f] += 1u;
                    dn_bytes  += b;
                    dn_params += jobs[i].n_params;
                } else {
                    res.gu_count_by_fmt[f] += 1u;
                    gu_bytes  += b;
                    gu_params += jobs[i].n_params;
                }
            }
            res.avg_bpw         = (res.total_params > 0ull) ? (double(res.used_bytes) * 8.0 / double(res.total_params)) : 0.0;
            res.avg_bpw_down    = (dn_params > 0ull) ? (double(dn_bytes) * 8.0 / double(dn_params)) : 0.0;
            res.avg_bpw_gate_up = (gu_params > 0ull) ? (double(gu_bytes) * 8.0 / double(gu_params)) : 0.0;
        };

        // Edge case 1: budget cannot fit minimum format
        if (min_bytes_total > budget_bytes) {
            res.feasible = false;
            std::fill(res.assigned_fmt.begin(), res.assigned_fmt.end(), uint8_t(0u));
            finalize_stats(std::numeric_limits<double>::infinity());
            return res;
        }

        // Edge case 2: budget fits every job at its distortion-optimal format
        if (opt_dist_bytes <= budget_bytes || max_slope <= 0.0) {
            res.feasible = true;
            for (size_t i = 0u; i < N; ++i) {
                res.assigned_fmt[i] = hulls[i].hull_idx[hulls[i].nhull - 1u];
            }
            finalize_stats(0.0);
            return res;
        }

        // Evaluate Lagrangian minimizer for a given lambda (breaking ties toward smaller bytes)
        auto eval_lambda = [&](double lam, uint8_t *out_fmt) -> uint64_t {
            uint64_t total_b = 0ull;
            for (size_t i = 0u; i < N; ++i) {
                const JobHull &h = hulls[i];
                uint8_t best_f = h.hull_idx[0];
                double best_obj = h.dist[best_f] + lam * double(h.bytes[best_f]);
                for (uint8_t k = 1u; k < h.nhull; ++k) {
                    const uint8_t f = h.hull_idx[k];
                    const double obj = h.dist[f] + lam * double(h.bytes[f]);
                    if (obj < best_obj) {
                        best_obj = obj;
                        best_f = f;
                    }
                }
                if (out_fmt != nullptr) out_fmt[i] = best_f;
                total_b += h.bytes[best_f];
            }
            return total_b;
        };

        double lo = 0.0;
        double hi = max_slope * 1.0001 + 1e-18;
        // Ensure hi is strictly feasible
        while (eval_lambda(hi, nullptr) > budget_bytes) {
            hi *= 2.0;
        }

        for (uint32_t it = 0u; it < cfg.bisection_iters; ++it) {
            const double mid = 0.5 * (lo + hi);
            const uint64_t used = eval_lambda(mid, nullptr);
            if (used > budget_bytes) {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        // Materialize guaranteed-feasible solution at lambda = hi
        uint64_t used = eval_lambda(hi, res.assigned_fmt.data());

        // Residual knapsack polish: fill any discrete duality gap (e.g. tied critical slopes at lambda*)
        // by upgrading jobs with highest marginal -Delta(D) / Delta(B) while staying <= budget_bytes.
        uint64_t rem = (budget_bytes > used) ? (budget_bytes - used) : 0ull;
        if (rem > 0ull) {
            struct UpgradeCand {
                uint32_t job_idx;
                uint8_t  target_fmt;
                uint64_t delta_bytes;
                double   slope;
            };
            std::vector<UpgradeCand> cands;
            cands.reserve(N);
            for (size_t i = 0u; i < N; ++i) {
                const JobHull &h = hulls[i];
                const uint8_t cur_f = res.assigned_fmt[i];
                const uint64_t cur_b = h.bytes[cur_f];
                const double cur_d = h.dist[cur_f];
                // Best next higher-byte format that fits inside `rem`
                uint8_t best_nf = cur_f;
                double best_s = 0.0;
                uint64_t best_db = 0ull;
                for (uint8_t f = static_cast<uint8_t>(cur_f + 1u); f < h.nf; ++f) {
                    if (h.bytes[f] <= cur_b || h.dist[f] >= cur_d) continue;
                    const uint64_t db = h.bytes[f] - cur_b;
                    if (db > rem) continue;
                    const double s = (cur_d - h.dist[f]) / double(db);
                    if (s > best_s) {
                        best_s = s;
                        best_nf = f;
                        best_db = db;
                    }
                }
                if (best_nf != cur_f) {
                    cands.push_back(UpgradeCand{static_cast<uint32_t>(i), best_nf, best_db, best_s});
                }
            }
            if (!cands.empty()) {
                std::sort(cands.begin(), cands.end(), [](const UpgradeCand &a, const UpgradeCand &b) {
                    if (a.slope != b.slope) return a.slope > b.slope;
                    return a.job_idx < b.job_idx;
                });
                for (const auto &c : cands) {
                    if (c.delta_bytes <= rem) {
                        res.assigned_fmt[c.job_idx] = c.target_fmt;
                        rem -= c.delta_bytes;
                        if (rem == 0ull) break;
                    }
                }
            }
        }

        res.feasible = true;
        finalize_stats(hi);
        return res;
    }
};

// =============================================================================
// 5. Native MXFP4 (1.375B-0.375A) & Along-K Tile Packer
//    OCP MXFP4: 32-element block along K = 1 B UE8M0 shared exponent + 16 B E2M1 nibbles = 17 B / 32 elems (4.25 bpw)
//    Blackhole Along-K 16x32 tile (512 weights = 16 rows x 32 K):
//      [  0.. 15] uint8_t ue8m0_scales[16]  : 1 B UE8M0 per row r (shared across all 32 K elems!)
//      [ 16..143] uint8_t face_k0[16][8]    : K in [ 0..15], 16 rows x 8 B (low nib = even c, high nib = odd c)
//      [144..271] uint8_t face_k1[16][8]    : K in [16..31], 16 rows x 8 B (low nib = even c, high nib = odd c)
//    Total = 272 bytes exact (16 * 17 B = 4.25 bpw), enabling FPU-native Along-K reduction where UE8M0
//    factors outside the 32-element K dot product under the 1.375B SrcB / 0.375A SrcA hardware split!
// =============================================================================

static constexpr uint32_t kMxfp4BlockElems   = 32u;
static constexpr uint32_t kMxfp4BlockBytes   = 17u;   // 1 B UE8M0 + 16 B E2M1 nibbles
static constexpr uint32_t kMxfp4TileRows     = 16u;
static constexpr uint32_t kMxfp4TileK        = 32u;
static constexpr uint32_t kMxfp4TileBytes    = 272u;  // 16 * 17 B = 16 B scales + 256 B nibbles
static constexpr double   kMxfp4Bpw          = 4.25;  // 17 * 8 / 32 = 272 * 8 / 512

struct Mxfp4FpuSplitMeta {
    float    srcb_operand_share = 1.375f; // 1.375B SrcB share (BF16/activation + Along-K UE8M0 exponent path)
    float    srca_operand_share = 0.375f; // 0.375A SrcA share (packed E2M1 mantissa nibble path)
    uint32_t tile_rows          = kMxfp4TileRows;
    uint32_t tile_k             = kMxfp4TileK;
    uint32_t block_k            = kMxfp4BlockElems;
    uint32_t block_bytes        = kMxfp4BlockBytes;
    uint32_t tile_bytes         = kMxfp4TileBytes;
    uint32_t scales_offset      = 0u;
    uint32_t face_k0_offset     = 16u;
    uint32_t face_k1_offset     = 144u;
};

struct Mxfp4AlongKTile16x32 {
    uint8_t ue8m0_scales[16];  // 1 B UE8M0 exponent per row, shared across all 32 K elements
    uint8_t face_k0[16][8];    // K in [0..15]:  16 rows x 16 E2M1 nibbles
    uint8_t face_k1[16][8];    // K in [16..31]: 16 rows x 16 E2M1 nibbles
};
static_assert(sizeof(Mxfp4AlongKTile16x32) == kMxfp4TileBytes,
              "Mxfp4AlongKTile16x32 must be exactly 272 bytes (17 B / 32 elems = 4.25 bpw)");
static_assert(offsetof(Mxfp4AlongKTile16x32, ue8m0_scales) == 0u, "scales offset must be 0");
static_assert(offsetof(Mxfp4AlongKTile16x32, face_k0) == 16u, "face_k0 offset must be 16");
static_assert(offsetof(Mxfp4AlongKTile16x32, face_k1) == 144u, "face_k1 offset must be 144");

static inline constexpr uint32_t mxfp4_along_k_strip_bytes(uint32_t k) noexcept {
    return (k >> 5u) * kMxfp4TileBytes;
}

static inline constexpr uint32_t mxfp4_along_k_strip_dram_stride(uint32_t k) noexcept {
    return (mxfp4_along_k_strip_bytes(k) + 63u) & ~63u;
}

static inline constexpr Mxfp4FpuSplitMeta mxfp4_fpu_split_meta() noexcept {
    return Mxfp4FpuSplitMeta{};
}

namespace mxfp4_detail {

inline constexpr float kE2m1Table[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline uint8_t quantize_e2m1_nib(float x, float inv_scale) noexcept {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = std::fabs(x) * inv_scale;
    uint8_t mag = 0u;
    if (ax >= 0.25f) {
        if (ax < 0.75f)      mag = 1u;
        else if (ax < 1.25f) mag = 2u;
        else if (ax < 1.75f) mag = 3u;
        else if (ax < 2.50f) mag = 4u;
        else if (ax < 3.50f) mag = 5u;
        else if (ax < 5.00f) mag = 6u;
        else                 mag = 7u;
    }
    return (mag == 0u) ? 0u : static_cast<uint8_t>(sign | mag);
}

static inline float ue8m0_to_scale(uint8_t exp_byte) noexcept {
    if (exp_byte == 0u || exp_byte == 255u) return 0.0f;
    return std::ldexp(1.0f, int(exp_byte) - 127);
}

} // namespace mxfp4_detail

// Pack one 16x32 FP32 tile (16 rows x 32 cols along K, rows separated by `row_stride`) into Along-K MXFP4 (272 B).
static inline void pack_mxfp4_along_k_tile16x32(const float *w_tile,
                                                uint32_t row_stride,
                                                Mxfp4AlongKTile16x32 &out,
                                                bool gsq_opt = true) noexcept {
    std::memset(&out, 0, sizeof(out));

    for (uint32_t r = 0u; r < 16u; ++r) {
        const float *wr = w_tile + size_t(r) * row_stride;
        float max_abs = 0.0f;
        for (uint32_t c = 0u; c < 32u; ++c) {
            max_abs = std::max(max_abs, std::fabs(wr[c]));
        }
        if (!(max_abs > 0.0f)) {
            out.ue8m0_scales[r] = 0u;
            continue;
        }

        const int e0 = std::clamp(static_cast<int>(std::ceil(std::log2(double(max_abs) / 6.0))) + 127, 1, 254);
        uint8_t best_e = static_cast<uint8_t>(e0);
        uint8_t best_q[32] = {};

        if (!gsq_opt) {
            const float inv_sc = std::ldexp(1.0f, 127 - e0);
            for (uint32_t c = 0u; c < 32u; ++c) {
                best_q[c] = mxfp4_detail::quantize_e2m1_nib(wr[c], inv_sc);
            }
        } else {
            const int lo = std::max(1, e0 - 2);
            const int hi = std::min(254, e0 + 1);
            double best_err = std::numeric_limits<double>::infinity();
            for (int ce = lo; ce <= hi; ++ce) {
                const float sc     = std::ldexp(1.0f, ce - 127);
                const float inv_sc = std::ldexp(1.0f, 127 - ce);
                double err = 0.0;
                uint8_t qtmp[32];
                for (uint32_t c = 0u; c < 32u; ++c) {
                    const uint8_t nib = mxfp4_detail::quantize_e2m1_nib(wr[c], inv_sc);
                    qtmp[c] = nib;
                    const double rec = double(mxfp4_detail::kE2m1Table[nib]) * double(sc);
                    const double d   = double(wr[c]) - rec;
                    err += d * d;
                }
                if (err < best_err) {
                    best_err = err;
                    best_e = static_cast<uint8_t>(ce);
                    std::memcpy(best_q, qtmp, 32u);
                }
            }
        }

        out.ue8m0_scales[r] = best_e;
        // Pack Face 0 (K in [0..15]) and Face 1 (K in [16..31]) in hardware nibble order
        for (uint32_t p = 0u; p < 8u; ++p) {
            out.face_k0[r][p] = static_cast<uint8_t>((best_q[2u * p] & 0x0Fu) |
                                                     ((best_q[2u * p + 1u] & 0x0Fu) << 4u));
            out.face_k1[r][p] = static_cast<uint8_t>((best_q[16u + 2u * p] & 0x0Fu) |
                                                     ((best_q[16u + 2u * p + 1u] & 0x0Fu) << 4u));
        }
    }
}

// Unpack one 272-byte Along-K MXFP4 tile back into a 16x32 FP32 tile (rows separated by `row_stride`).
static inline void unpack_mxfp4_along_k_tile16x32(const Mxfp4AlongKTile16x32 &in,
                                                  float *out_tile,
                                                  uint32_t row_stride) noexcept {
    for (uint32_t r = 0u; r < 16u; ++r) {
        const float sc = mxfp4_detail::ue8m0_to_scale(in.ue8m0_scales[r]);
        float *dst = out_tile + size_t(r) * row_stride;
        if (sc == 0.0f) {
            std::memset(dst, 0, 32u * sizeof(float));
            continue;
        }
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint8_t b0 = in.face_k0[r][p];
            dst[2u * p]      = mxfp4_detail::kE2m1Table[b0 & 0x0Fu] * sc;
            dst[2u * p + 1u] = mxfp4_detail::kE2m1Table[b0 >> 4u]   * sc;

            const uint8_t b1 = in.face_k1[r][p];
            dst[16u + 2u * p]      = mxfp4_detail::kE2m1Table[b1 & 0x0Fu] * sc;
            dst[16u + 2u * p + 1u] = mxfp4_detail::kE2m1Table[b1 >> 4u]   * sc;
        }
    }
}

// Pack a 16-row strip [16, k] (`k % 32 == 0`) into Along-K MXFP4 bytes ((k/32) * 272 B).
static inline std::vector<uint8_t> pack_mxfp4_along_k_strip(const float *w16, uint32_t k, bool gsq_opt = true) {
    if ((k & 31u) != 0u) {
        throw std::invalid_argument("moduqb2::pack_mxfp4_along_k_strip: k must be a multiple of 32");
    }
    const uint32_t k_tiles32 = k >> 5u;
    std::vector<uint8_t> out(size_t(k_tiles32) * kMxfp4TileBytes, 0u);
    for (uint32_t kt = 0u; kt < k_tiles32; ++kt) {
        Mxfp4AlongKTile16x32 tile{};
        pack_mxfp4_along_k_tile16x32(w16 + size_t(kt) * 32u, k, tile, gsq_opt);
        std::memcpy(out.data() + size_t(kt) * kMxfp4TileBytes, &tile, kMxfp4TileBytes);
    }
    return out;
}

static inline void unpack_mxfp4_along_k_strip(const uint8_t *packed, uint32_t k, float *out16) noexcept {
    const uint32_t k_tiles32 = k >> 5u;
    for (uint32_t kt = 0u; kt < k_tiles32; ++kt) {
        Mxfp4AlongKTile16x32 tile{};
        std::memcpy(&tile, packed + size_t(kt) * kMxfp4TileBytes, kMxfp4TileBytes);
        unpack_mxfp4_along_k_tile16x32(tile, out16 + size_t(kt) * 32u, k);
    }
}

static inline std::vector<uint8_t> pack_mxfp4_along_k_matrix(const float *w,
                                                             uint32_t rows,
                                                             uint32_t k,
                                                             bool gsq_opt = true) {
    if ((rows & 15u) != 0u || (k & 31u) != 0u) {
        throw std::invalid_argument("moduqb2::pack_mxfp4_along_k_matrix: rows%16==0 and k%32==0 required");
    }
    const uint32_t n_strips = rows >> 4u;
    const uint32_t sbytes   = mxfp4_along_k_strip_bytes(k);
    std::vector<uint8_t> out(size_t(n_strips) * size_t(sbytes), 0u);
    #pragma omp parallel for schedule(static) if (n_strips >= 4u && !omp_in_parallel())
    for (uint32_t s = 0u; s < n_strips; ++s) {
        const uint32_t k_tiles32 = k >> 5u;
        const float *w16 = w + size_t(s) * 16u * size_t(k);
        uint8_t *dst = out.data() + size_t(s) * size_t(sbytes);
        for (uint32_t kt = 0u; kt < k_tiles32; ++kt) {
            Mxfp4AlongKTile16x32 tile{};
            pack_mxfp4_along_k_tile16x32(w16 + size_t(kt) * 32u, k, tile, gsq_opt);
            std::memcpy(dst + size_t(kt) * kMxfp4TileBytes, &tile, kMxfp4TileBytes);
        }
    }
    return out;
}

static inline void unpack_mxfp4_along_k_matrix(const uint8_t *packed,
                                               uint32_t rows,
                                               uint32_t k,
                                               float *w_out) noexcept {
    const uint32_t n_strips = rows >> 4u;
    const uint32_t sbytes   = mxfp4_along_k_strip_bytes(k);
    #pragma omp parallel for schedule(static) if (n_strips >= 4u && !omp_in_parallel())
    for (uint32_t s = 0u; s < n_strips; ++s) {
        unpack_mxfp4_along_k_strip(packed + size_t(s) * size_t(sbytes),
                                   k,
                                   w_out + size_t(s) * 16u * size_t(k));
    }
}

// Exact bit-level Blackhole FPU-native Along-K MXFP4 MatVec proxy: y[rows] = W_mxfp4[rows, k] @ x[k].
// Models hardware Along-K accumulation: for each 32-element K-block, computes Face 0 (K0..15) + Face 1 (K16..31)
// in unscaled E2M1 mantissas, applies the single UE8M0 power-of-2 scale outside the 32-element reduction,
// and accumulates into FP32 Dst chains (matching Blackhole HiFi2/FPU datapath).
static inline void matvec_mxfp4_along_k(const uint8_t *packed,
                                        uint32_t rows,
                                        uint32_t k,
                                        const float *x_f32,
                                        float *y_out,
                                        bool bf16_act = false) noexcept {
    const uint32_t n_strips  = rows >> 4u;
    const uint32_t k_tiles32 = k >> 5u;
    const uint32_t sbytes    = mxfp4_along_k_strip_bytes(k);

    #pragma omp parallel for schedule(static) if (n_strips >= 4u && !omp_in_parallel())
    for (uint32_t s = 0u; s < n_strips; ++s) {
        const uint8_t *strip = packed + size_t(s) * size_t(sbytes);
        float chain0[16] = {};
        float chain1[16] = {};

        for (uint32_t kt = 0u; kt < k_tiles32; ++kt) {
            Mxfp4AlongKTile16x32 tile{};
            std::memcpy(&tile, strip + size_t(kt) * kMxfp4TileBytes, kMxfp4TileBytes);

            float x_blk[32];
            const float *xs = x_f32 + size_t(kt) * 32u;
            if (bf16_act) {
                for (uint32_t c = 0u; c < 32u; ++c) {
                    x_blk[c] = bf16_to_f32_scalar(f32_to_bf16_scalar(xs[c]));
                }
            } else {
                std::memcpy(x_blk, xs, 32u * sizeof(float));
            }

            float *acc = (kt & 1u) ? chain1 : chain0;
            for (uint32_t r = 0u; r < 16u; ++r) {
                const float sc = mxfp4_detail::ue8m0_to_scale(tile.ue8m0_scales[r]);
                if (sc == 0.0f) continue;

                // Face 0 (K in [0..15]) and Face 1 (K in [16..31]) unscaled E2M1 x SrcB dot
                float dot_k0 = 0.0f;
                float dot_k1 = 0.0f;
                for (uint32_t p = 0u; p < 8u; ++p) {
                    const uint8_t b0 = tile.face_k0[r][p];
                    dot_k0 += mxfp4_detail::kE2m1Table[b0 & 0x0Fu] * x_blk[2u * p];
                    dot_k0 += mxfp4_detail::kE2m1Table[b0 >> 4u]   * x_blk[2u * p + 1u];

                    const uint8_t b1 = tile.face_k1[r][p];
                    dot_k1 += mxfp4_detail::kE2m1Table[b1 & 0x0Fu] * x_blk[16u + 2u * p];
                    dot_k1 += mxfp4_detail::kE2m1Table[b1 >> 4u]   * x_blk[16u + 2u * p + 1u];
                }
                // Single Along-K UE8M0 power-of-2 scale factored outside the 32-element reduction
                acc[r] += sc * (dot_k0 + dot_k1);
            }
        }

        float *yr = y_out + size_t(s) * 16u;
        for (uint32_t r = 0u; r < 16u; ++r) {
            yr[r] = chain0[r] + chain1[r];
        }
    }
}

// Overload accepting BF16 activation vector directly (matching bh_gsq::matvec_strip_proxy convention).
static inline void matvec_mxfp4_along_k_bf16(const uint8_t *packed,
                                             uint32_t rows,
                                             uint32_t k,
                                             const uint16_t *x_bf16,
                                             float *y_out) {
    std::vector<float> x_f32(k);
    bf16_to_f32_avx512(x_bf16, x_f32.data(), k);
    matvec_mxfp4_along_k(packed, rows, k, x_f32.data(), y_out, false);
}

} // namespace moduqb2
