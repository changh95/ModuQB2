// SPDX-License-Identifier: Apache-2.0
// ModuQB2 OptR KV Engine (AAAI 2027, arXiv:2608.02691):
//   - Post-RoPE key centering (k_mean) + per-head Cayley Lie-algebra orthogonal rotations (R_K, R_V)
//   - Zero-overhead offline R_V absorption into W_V / W_O (W_V' = R_V W_V, W_O' = W_O R_V^T)
//   - Asymmetric INT2 (2.25 BPE at g=128; 2.50 BPE at g=64) + best_held INT4 (4.25 BPE) protection
//   - Zero-dequantization AVX-512 (s, m) algebraic shortcut dot kernel + OptR-BFP2_b (2.50 bpw) bake-off kernel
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
#include <numeric>
#include <stdexcept>
#include <vector>

namespace moduqb2 {

namespace optr_detail {

// IEEE-754 Binary16 (FP16) conversion helpers scoped privately to avoid header collisions.
static inline uint16_t f32_to_fp16(float v) noexcept {
#if defined(__F16C__)
    return static_cast<uint16_t>(_cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    const uint32_t x = std::bit_cast<uint32_t>(v);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x >= 0x47800000u) {
        if (abs_x > 0x7F800000u) return uint16_t(sign | 0x7E00u | ((abs_x >> 13) & 0x01FFu));
        return uint16_t(sign | 0x7C00u);
    }
    if (abs_x < 0x38800000u) {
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

static inline float fp16_to_f32(uint16_t h) noexcept {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        const float v = std::ldexp(float(mant), -24);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}

// Double-precision Gaussian elimination with partial pivoting solving A * X = B for d x d matrices.
// Overwrites A in-place and stores the exact solution X into B.
static inline void solve_linear_fp64(std::vector<double> &A, std::vector<double> &B, uint32_t d) {
    for (uint32_t k = 0u; k < d; ++k) {
        uint32_t piv = k;
        double max_abs = std::fabs(A[size_t(k) * d + k]);
        for (uint32_t r = k + 1u; r < d; ++r) {
            const double v = std::fabs(A[size_t(r) * d + k]);
            if (v > max_abs) {
                max_abs = v;
                piv = r;
            }
        }
        if (!(max_abs > 1e-15)) {
            throw std::runtime_error("moduqb2::cayley_orthogonal: singular linear system");
        }
        if (piv != k) {
            double *ak = A.data() + size_t(k) * d;
            double *ap = A.data() + size_t(piv) * d;
            for (uint32_t j = k; j < d; ++j) std::swap(ak[j], ap[j]);
            double *bk = B.data() + size_t(k) * d;
            double *bp = B.data() + size_t(piv) * d;
            for (uint32_t j = 0u; j < d; ++j) std::swap(bk[j], bp[j]);
        }

        const double *ak = A.data() + size_t(k) * d;
        const double *bk = B.data() + size_t(k) * d;
        const double inv_piv = 1.0 / ak[k];
        for (uint32_t i = k + 1u; i < d; ++i) {
            double *ai = A.data() + size_t(i) * d;
            const double factor = ai[k] * inv_piv;
            ai[k] = 0.0;
            for (uint32_t j = k + 1u; j < d; ++j) {
                ai[j] -= factor * ak[j];
            }
            double *bi = B.data() + size_t(i) * d;
            for (uint32_t j = 0u; j < d; ++j) {
                bi[j] -= factor * bk[j];
            }
        }
    }

    // Cache-friendly row-major back substitution.
    for (uint32_t rev = 0u; rev < d; ++rev) {
        const uint32_t i = d - 1u - rev;
        const double *ai = A.data() + size_t(i) * d;
        double *bi = B.data() + size_t(i) * d;
        for (uint32_t k = i + 1u; k < d; ++k) {
            const double aik = ai[k];
            const double *bk = B.data() + size_t(k) * d;
            for (uint32_t j = 0u; j < d; ++j) {
                bi[j] -= aik * bk[j];
            }
        }
        const double inv_diag = 1.0 / ai[i];
        for (uint32_t j = 0u; j < d; ++j) {
            bi[j] *= inv_diag;
        }
    }
}

static inline float sum_f32_avx512(const float *__restrict__ x, uint32_t n) noexcept {
    uint32_t i = 0u;
    float s = 0.0f;
#if defined(__AVX512F__)
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    for (; i + 32u <= n; i += 32u) {
        a0 = _mm512_add_ps(a0, _mm512_loadu_ps(x + i));
        a1 = _mm512_add_ps(a1, _mm512_loadu_ps(x + i + 16u));
    }
    for (; i + 16u <= n; i += 16u) {
        a0 = _mm512_add_ps(a0, _mm512_loadu_ps(x + i));
    }
    s = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
#endif
    for (; i < n; ++i) s += x[i];
    return s;
}

// Compute exact dot(q[0..n-1], u[0..n-1]) where u[i] in {0, 1, 2, 3} is packed 4 vals/byte,
// WITHOUT materializing FP32/BF16 keys! Uses BMI2 PEXT + AVX-512 masked add (bit0 + 2*bit1).
static inline float dot_u2_group_avx512(const float *__restrict__ q,
                                        const uint8_t *__restrict__ packed_codes,
                                        uint32_t n) noexcept {
#if defined(__AVX512F__) && defined(__BMI2__)
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    __m512 b0 = _mm512_setzero_ps();
    __m512 b1 = _mm512_setzero_ps();
    uint32_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        uint64_t w = 0ull;
        std::memcpy(&w, packed_codes + (i >> 2), sizeof(uint64_t));
        const uint64_t p0 = _pext_u64(w, 0x5555555555555555ull);
        const uint64_t p1 = _pext_u64(w, 0xAAAAAAAAAAAAAAAAull);
        const __m512 vq0 = _mm512_loadu_ps(q + i);
        const __m512 vq1 = _mm512_loadu_ps(q + i + 16u);
        a0 = _mm512_mask_add_ps(a0, static_cast<__mmask16>(p0 & 0xFFFFu), a0, vq0);
        a1 = _mm512_mask_add_ps(a1, static_cast<__mmask16>(p1 & 0xFFFFu), a1, vq0);
        b0 = _mm512_mask_add_ps(b0, static_cast<__mmask16>(p0 >> 16),     b0, vq1);
        b1 = _mm512_mask_add_ps(b1, static_cast<__mmask16>(p1 >> 16),     b1, vq1);
    }
    for (; i + 16u <= n; i += 16u) {
        uint32_t w = 0u;
        std::memcpy(&w, packed_codes + (i >> 2), sizeof(uint32_t));
        const __mmask16 m0 = static_cast<__mmask16>(_pext_u32(w, 0x55555555u));
        const __mmask16 m1 = static_cast<__mmask16>(_pext_u32(w, 0xAAAAAAAAu));
        const __m512 vq = _mm512_loadu_ps(q + i);
        a0 = _mm512_mask_add_ps(a0, m0, a0, vq);
        a1 = _mm512_mask_add_ps(a1, m1, a1, vq);
    }
    const __m512 s0 = _mm512_add_ps(a0, b0);
    const __m512 s1 = _mm512_add_ps(a1, b1);
    float total = _mm512_reduce_add_ps(_mm512_fmadd_ps(_mm512_set1_ps(2.0f), s1, s0));
    for (; i < n; ++i) {
        const uint8_t u = (packed_codes[i >> 2] >> ((i & 3u) << 1)) & 3u;
        total += q[i] * float(u);
    }
    return total;
#else
    float total = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        const uint8_t u = (packed_codes[i >> 2] >> ((i & 3u) << 1)) & 3u;
        total += q[i] * float(u);
    }
    return total;
#endif
}

// Compute exact dot(q[0..n-1], u[0..n-1]) where u[i] in [0..15] is packed 2 vals/byte,
// WITHOUT materializing dequantized FP32/BF16 keys!
static inline float dot_u4_group_avx512(const float *__restrict__ q,
                                        const uint8_t *__restrict__ packed_codes,
                                        uint32_t n) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    uint32_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(packed_codes + (i >> 1)));
        const __m128i lo = _mm_and_si128(raw16, mask_0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_0f);
        const __m128i n0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i n1 = _mm_unpackhi_epi8(lo, hi);
        const __m512 u0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(n0));
        const __m512 u1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(n1));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i),       u0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 16u), u1, acc1);
    }
    for (; i + 16u <= n; i += 16u) {
        const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(packed_codes + (i >> 1)));
        const __m128i lo = _mm_and_si128(raw8, mask_0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask_0f);
        const __m128i n0 = _mm_unpacklo_epi8(lo, hi);
        const __m512 u0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(n0));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i), u0, acc0);
    }
    float total = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; ++i) {
        const uint8_t b = packed_codes[i >> 1];
        const uint8_t u = (i & 1u) ? uint8_t(b >> 4) : uint8_t(b & 0x0Fu);
        total += q[i] * float(u);
    }
    return total;
#else
    float total = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        const uint8_t b = packed_codes[i >> 1];
        const uint8_t u = (i & 1u) ? uint8_t(b >> 4) : uint8_t(b & 0x0Fu);
        total += q[i] * float(u);
    }
    return total;
#endif
}

// Compute exact asymmetric linear quantization (scale s, offset m) with alternating least-squares
// refinement for kLevels in {4 (INT2), 16 (INT4)}. Snaps (s, m) to FP16 before final rounding.
template <uint32_t kMaxCode>
static inline void fit_asymmetric_sm_group(const float *__restrict__ x, uint32_t n,
                                           uint16_t &s_fp16_out, uint16_t &m_fp16_out,
                                           uint8_t *__restrict__ codes_out) noexcept {
    float xmin = x[0], xmax = x[0];
    double sum_x = 0.0, sum_x2 = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        const float v = x[i];
        if (v < xmin) xmin = v;
        if (v > xmax) xmax = v;
        sum_x += double(v);
        sum_x2 += double(v) * double(v);
    }

    if (!(xmax > xmin + 1e-12f)) {
        s_fp16_out = 0u;
        m_fp16_out = f32_to_fp16(xmin);
        std::memset(codes_out, 0, n);
        return;
    }

    const double mean = sum_x / double(n);
    const double var = std::max(0.0, sum_x2 / double(n) - mean * mean);
    const double std_dev = std::sqrt(var);
    constexpr double kMaxCodeD = double(kMaxCode);

    auto eval_candidate = [&](double s_init, double m_init, int als_iters,
                              double &s_best, double &m_best) noexcept -> double {
        double s = std::max(s_init, 1e-9);
        double m = m_init;
        for (int it = 0; it < als_iters; ++it) {
            const double inv_s = 1.0 / s;
            double su = 0.0, suu = 0.0, sux = 0.0;
            for (uint32_t i = 0u; i < n; ++i) {
                const double q = std::clamp(std::rint((double(x[i]) - m) * inv_s), 0.0, kMaxCodeD);
                su += q;
                suu += q * q;
                sux += q * double(x[i]);
            }
            const double denom = double(n) * suu - su * su;
            if (denom > 1e-12) {
                const double s_new = (double(n) * sux - su * sum_x) / denom;
                if (s_new > 1e-9) {
                    s = s_new;
                    m = (sum_x - s * su) / double(n);
                }
            }
        }
        const uint16_t sh = f32_to_fp16(float(s));
        const uint16_t mh = f32_to_fp16(float(m));
        const double sq = double(fp16_to_f32(sh));
        const double mq = double(fp16_to_f32(mh));
        double mse = 0.0;
        if (sq > 0.0) {
            const double inv_sq = 1.0 / sq;
            for (uint32_t i = 0u; i < n; ++i) {
                const double q = std::clamp(std::rint((double(x[i]) - mq) * inv_sq), 0.0, kMaxCodeD);
                const double err = double(x[i]) - (sq * q + mq);
                mse += err * err;
            }
        } else {
            for (uint32_t i = 0u; i < n; ++i) {
                const double err = double(x[i]) - mq;
                mse += err * err;
            }
        }
        s_best = sq;
        m_best = mq;
        return mse;
    };

    // Candidate 0: standard min-max range + ALS refinement
    double s0 = 0.0, m0 = 0.0;
    const double mse0 = eval_candidate(double(xmax - xmin) / kMaxCodeD, double(xmin), 3, s0, m0);

    // Candidate 1: Gaussian Lloyd-optimal initialization + ALS refinement (ideal for rotated keys!)
    const double half_span = (kMaxCode == 3u) ? (1.5 * std_dev) : (2.6 * std_dev);
    const double s1_init = std::max((2.0 * half_span) / kMaxCodeD, 1e-9);
    const double m1_init = mean - half_span;
    double s1 = 0.0, m1 = 0.0;
    const double mse1 = eval_candidate(s1_init, m1_init, 3, s1, m1);

    const double s_final = (mse1 < mse0) ? s1 : s0;
    const double m_final = (mse1 < mse0) ? m1 : m0;
    s_fp16_out = f32_to_fp16(float(s_final));
    m_fp16_out = f32_to_fp16(float(m_final));

    const float sq = fp16_to_f32(s_fp16_out);
    const float mq = fp16_to_f32(m_fp16_out);
    if (!(sq > 0.0f)) {
        std::memset(codes_out, 0, n);
        return;
    }
    const float inv_sq = 1.0f / sq;
    for (uint32_t i = 0u; i < n; ++i) {
        const long q = std::lrint(double((x[i] - mq) * inv_sq));
        codes_out[i] = uint8_t(std::clamp<long>(q, 0L, long(kMaxCode)));
    }
}

} // namespace optr_detail

// -----------------------------------------------------------------------------
// Free functions matching the OptR API:
//   1. cayley_orthogonal: exact R = (I - A)(I + A)^{-1} from skew-symmetric Lie-algebra params A = -A^T
//   2. absorb_rv_into_wv_wo: offline zero-overhead absorption W_V' = R_V W_V, W_O' = W_O R_V^T
// -----------------------------------------------------------------------------
static inline void cayley_orthogonal(const float *skew_params, float *R, uint32_t d) {
    if (d == 0u || R == nullptr) {
        throw std::invalid_argument("moduqb2::cayley_orthogonal: invalid dimension or null output");
    }
    if (skew_params == nullptr) {
        std::memset(R, 0, size_t(d) * d * sizeof(float));
        for (uint32_t i = 0u; i < d; ++i) R[size_t(i) * d + i] = 1.0f;
        return;
    }

    // Build M_lhs = (I + A) and M_rhs = (I - A) in FP64 from d*(d-1)/2 upper-triangular skew params.
    // Because (I - A) and (I + A) commute, solving (I + A) R = (I - A) yields exact R = (I - A)(I + A)^{-1} in SO(d).
    std::vector<double> lhs(size_t(d) * d, 0.0);
    std::vector<double> rhs(size_t(d) * d, 0.0);
    for (uint32_t i = 0u; i < d; ++i) {
        lhs[size_t(i) * d + i] = 1.0;
        rhs[size_t(i) * d + i] = 1.0;
    }
    size_t idx = 0u;
    for (uint32_t i = 0u; i < d; ++i) {
        for (uint32_t j = i + 1u; j < d; ++j) {
            const double a = double(skew_params[idx++]);
            lhs[size_t(i) * d + j] =  a;
            lhs[size_t(j) * d + i] = -a;
            rhs[size_t(i) * d + j] = -a;
            rhs[size_t(j) * d + i] =  a;
        }
    }

    optr_detail::solve_linear_fp64(lhs, rhs, d);
    const size_t n = size_t(d) * d;
    for (size_t i = 0u; i < n; ++i) {
        R[i] = static_cast<float>(rhs[i]);
    }
}

// Offline zero-overhead value rotation absorption:
//   W_V           : [d_head][d_model]  -> W_V_absorbed = R_V * W_V     ([d_head][d_model])
//   W_O           : [d_model][d_head]  -> W_O_absorbed = W_O * R_V^T   ([d_model][d_head])
// Runtime invariance: (W_O R_V^T) (R_V W_V x) == W_O (R_V^T R_V) W_V x == W_O W_V x.
static inline void absorb_rv_into_wv_wo(const float *R_V,
                                        const float *W_V,
                                        const float *W_O,
                                        float *W_V_absorbed,
                                        float *W_O_absorbed,
                                        uint32_t d_model,
                                        uint32_t d_head) {
    if (R_V == nullptr || W_V == nullptr || W_O == nullptr ||
        W_V_absorbed == nullptr || W_O_absorbed == nullptr ||
        d_model == 0u || d_head == 0u) {
        throw std::invalid_argument("moduqb2::absorb_rv_into_wv_wo: invalid argument");
    }

    // Handle optional in-place aliasing safely.
    std::vector<float> wv_tmp, wo_tmp;
    const float *wv_src = W_V;
    const float *wo_src = W_O;
    if (W_V_absorbed == W_V) {
        wv_tmp.assign(W_V, W_V + size_t(d_head) * d_model);
        wv_src = wv_tmp.data();
    }
    if (W_O_absorbed == W_O) {
        wo_tmp.assign(W_O, W_O + size_t(d_model) * d_head);
        wo_src = wo_tmp.data();
    }

    // W_V' = R_V * W_V : [d_head][d_model]
    #pragma omp parallel for schedule(static) if (size_t(d_head) * d_model >= 65536u)
    for (uint32_t r = 0u; r < d_head; ++r) {
        std::vector<double> acc(d_model, 0.0);
        const float *rv_row = R_V + size_t(r) * d_head;
        for (uint32_t k = 0u; k < d_head; ++k) {
            const double rk = double(rv_row[k]);
            const float *wv_row = wv_src + size_t(k) * d_model;
            for (uint32_t c = 0u; c < d_model; ++c) {
                acc[c] += rk * double(wv_row[c]);
            }
        }
        float *dst = W_V_absorbed + size_t(r) * d_model;
        for (uint32_t c = 0u; c < d_model; ++c) {
            dst[c] = static_cast<float>(acc[c]);
        }
    }

    // W_O' = W_O * R_V^T : [d_model][d_head], where (W_O R_V^T)[r, c] = dot(W_O[r, :], R_V[c, :])
    #pragma omp parallel for schedule(static) if (size_t(d_model) * d_head >= 65536u)
    for (uint32_t r = 0u; r < d_model; ++r) {
        const float *wo_row = wo_src + size_t(r) * d_head;
        float *dst = W_O_absorbed + size_t(r) * d_head;
        for (uint32_t c = 0u; c < d_head; ++c) {
            const float *rv_row = R_V + size_t(c) * d_head;
            double s = 0.0;
            for (uint32_t k = 0u; k < d_head; ++k) {
                s += double(wo_row[k]) * double(rv_row[k]);
            }
            dst[c] = static_cast<float>(s);
        }
    }
}

// -----------------------------------------------------------------------------
// OptRHeadParams: Per-head post-RoPE key center k_mean and orthogonal rotations (R_K, R_V)
// Supports head_dim in {64, 128, 512} (and any positive multiple of 64).
// -----------------------------------------------------------------------------
struct OptRHeadParams {
    uint32_t head_dim = 128u;
    std::vector<float> k_mean; // [head_dim]
    std::vector<float> R_K;    // [head_dim * head_dim] row-major orthogonal matrix
    std::vector<float> R_V;    // [head_dim * head_dim] row-major orthogonal matrix

    OptRHeadParams() { init_identity(128u); }
    explicit OptRHeadParams(uint32_t d) { init_identity(d); }

    static constexpr size_t skew_param_count(uint32_t d) noexcept {
        return (size_t(d) * (size_t(d) - 1u)) / 2u;
    }

    static inline void cayley_orthogonal(const float *skew_params, float *R, uint32_t d) {
        moduqb2::cayley_orthogonal(skew_params, R, d);
    }

    static inline void absorb_rv_into_wv_wo(const float *R_V_in,
                                            const float *W_V,
                                            const float *W_O,
                                            float *W_V_absorbed,
                                            float *W_O_absorbed,
                                            uint32_t d_model,
                                            uint32_t d_head) {
        moduqb2::absorb_rv_into_wv_wo(R_V_in, W_V, W_O, W_V_absorbed, W_O_absorbed, d_model, d_head);
    }

    void init_identity(uint32_t d) {
        if (d == 0u || (d % 64u) != 0u) {
            throw std::invalid_argument("OptRHeadParams: head_dim must be a positive multiple of 64 (64, 128, 512)");
        }
        head_dim = d;
        k_mean.assign(d, 0.0f);
        R_K.assign(size_t(d) * d, 0.0f);
        R_V.assign(size_t(d) * d, 0.0f);
        for (uint32_t i = 0u; i < d; ++i) {
            R_K[size_t(i) * d + i] = 1.0f;
            R_V[size_t(i) * d + i] = 1.0f;
        }
    }

    void set_rotations_from_skew(const float *skew_k, const float *skew_v) {
        moduqb2::cayley_orthogonal(skew_k, R_K.data(), head_dim);
        moduqb2::cayley_orthogonal(skew_v, R_V.data(), head_dim);
    }

    void fit_k_mean(const float *keys_post_rope, uint32_t n_keys) {
        if (keys_post_rope == nullptr || n_keys == 0u) {
            k_mean.assign(head_dim, 0.0f);
            return;
        }
        std::vector<double> acc(head_dim, 0.0);
        for (uint32_t t = 0u; t < n_keys; ++t) {
            const float *kt = keys_post_rope + size_t(t) * head_dim;
            for (uint32_t j = 0u; j < head_dim; ++j) acc[j] += double(kt[j]);
        }
        const double inv = 1.0 / double(n_keys);
        k_mean.resize(head_dim);
        for (uint32_t j = 0u; j < head_dim; ++j) k_mean[j] = static_cast<float>(acc[j] * inv);
    }

    // k_rot = R_K * (k_in - k_mean)
    void center_and_rotate_key(const float *__restrict__ k_in, float *__restrict__ k_rot_out) const noexcept {
        alignas(64) float centered_stack[512];
        std::vector<float> centered_heap;
        float *centered = centered_stack;
        if (head_dim > 512u) {
            centered_heap.resize(head_dim);
            centered = centered_heap.data();
        }
        for (uint32_t j = 0u; j < head_dim; ++j) centered[j] = k_in[j] - k_mean[j];
        for (uint32_t r = 0u; r < head_dim; ++r) {
            k_rot_out[r] = dot_f32_avx512(R_K.data() + size_t(r) * head_dim, centered, head_dim);
        }
    }

    // k_out = R_K^T * k_rot + k_mean
    void unrotate_and_uncenter_key(const float *__restrict__ k_rot, float *__restrict__ k_out) const noexcept {
        std::memset(k_out, 0, size_t(head_dim) * sizeof(float));
        for (uint32_t r = 0u; r < head_dim; ++r) {
            const float kr = k_rot[r];
            const float *rk_row = R_K.data() + size_t(r) * head_dim;
            uint32_t j = 0u;
#if defined(__AVX512F__)
            const __m512 vkr = _mm512_set1_ps(kr);
            for (; j + 16u <= head_dim; j += 16u) {
                _mm512_storeu_ps(k_out + j, _mm512_fmadd_ps(vkr, _mm512_loadu_ps(rk_row + j), _mm512_loadu_ps(k_out + j)));
            }
#endif
            for (; j < head_dim; ++j) k_out[j] += kr * rk_row[j];
        }
        add_f32_inplace_avx512(k_out, k_mean.data(), head_dim);
    }

    // q_rot = R_K * q_in
    void rotate_query(const float *__restrict__ q_in, float *__restrict__ q_rot_out) const noexcept {
        for (uint32_t r = 0u; r < head_dim; ++r) {
            q_rot_out[r] = dot_f32_avx512(R_K.data() + size_t(r) * head_dim, q_in, head_dim);
        }
    }

    // v_rot = R_V * v_in
    void rotate_value(const float *__restrict__ v_in, float *__restrict__ v_rot_out) const noexcept {
        for (uint32_t r = 0u; r < head_dim; ++r) {
            v_rot_out[r] = dot_f32_avx512(R_V.data() + size_t(r) * head_dim, v_in, head_dim);
        }
    }
};

// -----------------------------------------------------------------------------
// OptRInt2Quantizer:
//   - Asymmetric INT2 (2.0 bpw packed 4 vals/byte + FP16 (s, m) per group):
//       * group_size=128 (default for head_dim=128, 512): 2.25 BPE (36 B/row for d=128, 144 B/row for d=512)
//       * group_size=64  (default for head_dim=64)      : 2.50 BPE (20 B/row for d=64, 40 B/row for d=128)
//   - best_held INT4 protection (4.0 bpw packed 2 vals/byte + FP16 (s, m) per group):
//       * group_size=128: 4.25 BPE (68 B/row for d=128, 272 B/row for d=512)
//       * With h_keep/H retrieval heads in INT4 (e.g. 1/32 or 1/28): ~2.31-2.32 BPE aggregate!
//   - OptR-BFP2_b (Blackhole exact 2.50 bpw): 16-elem groups, 1B shared exponent + 4B 2-bit sign-magnitude
// -----------------------------------------------------------------------------
class OptRInt2Quantizer {
public:
    static constexpr uint32_t kBfp2GroupDim = 16u;

    explicit OptRInt2Quantizer(uint32_t head_dim = 128u, uint32_t group_size = 0u)
        : head_dim_(head_dim) {
        if (head_dim == 0u || (head_dim % 64u) != 0u) {
            throw std::invalid_argument("OptRInt2Quantizer: head_dim must be a positive multiple of 64");
        }
        if (group_size == 0u) {
            group_size_ = ((head_dim % 128u) == 0u) ? 128u : 64u;
        } else {
            group_size_ = group_size;
        }
        if (group_size_ == 0u || (group_size_ % 64u) != 0u || (head_dim_ % group_size_) != 0u) {
            throw std::invalid_argument("OptRInt2Quantizer: group_size must be a multiple of 64 dividing head_dim");
        }
        n_groups_ = head_dim_ / group_size_;
    }

    uint32_t head_dim()   const noexcept { return head_dim_; }
    uint32_t group_size() const noexcept { return group_size_; }
    uint32_t num_groups() const noexcept { return n_groups_; }

    // Row byte sizes
    uint32_t int2_payload_bytes() const noexcept { return head_dim_ / 4u; }
    uint32_t int4_payload_bytes() const noexcept { return head_dim_ / 2u; }
    uint32_t meta_bytes()         const noexcept { return n_groups_ * 4u; } // FP16 (s, m) = 4 B/group
    uint32_t int2_row_bytes()     const noexcept { return int2_payload_bytes() + meta_bytes(); }
    uint32_t int4_row_bytes()     const noexcept { return int4_payload_bytes() + meta_bytes(); }
    uint32_t bfp2_row_bytes()     const noexcept { return (head_dim_ / kBfp2GroupDim) * 5u; } // 2.50 bpw exact

    // Exact bits per element
    float int2_bpe() const noexcept { return float(int2_row_bytes() * 8u) / float(head_dim_); }
    float int4_bpe() const noexcept { return float(int4_row_bytes() * 8u) / float(head_dim_); }
    float bfp2_bpe() const noexcept { return float(bfp2_row_bytes() * 8u) / float(head_dim_); }

    float effective_bpe(uint32_t n_heads, uint32_t h_keep) const noexcept {
        if (n_heads == 0u) return int2_bpe();
        const uint32_t keep = std::min(h_keep, n_heads);
        return (float(n_heads - keep) * int2_bpe() + float(keep) * int4_bpe()) / float(n_heads);
    }

    // -------------------------------------------------------------------------
    // 1. Asymmetric INT2 quantize / dequantize (4 vals/byte + FP16 (s, m) per group)
    // -------------------------------------------------------------------------
    void quantize_int2_row(const float *__restrict__ k_rot, uint8_t *__restrict__ dst) const noexcept {
        const uint32_t pay_bytes = int2_payload_bytes();
        uint16_t *meta = reinterpret_cast<uint16_t *>(dst + pay_bytes);
        alignas(64) uint8_t qbuf[512];
        std::vector<uint8_t> qheap;
        uint8_t *qptr = qbuf;
        if (group_size_ > 512u) {
            qheap.resize(group_size_);
            qptr = qheap.data();
        }

        for (uint32_t g = 0u; g < n_groups_; ++g) {
            uint16_t s_h = 0u, m_h = 0u;
            optr_detail::fit_asymmetric_sm_group<3u>(k_rot + size_t(g) * group_size_, group_size_, s_h, m_h, qptr);
            meta[2u * g + 0u] = s_h;
            meta[2u * g + 1u] = m_h;
            uint8_t *out = dst + size_t(g) * (group_size_ / 4u);
            for (uint32_t i = 0u; i < group_size_; i += 4u) {
                out[i >> 2] = uint8_t((qptr[i + 0u] & 3u) |
                                      ((qptr[i + 1u] & 3u) << 2) |
                                      ((qptr[i + 2u] & 3u) << 4) |
                                      ((qptr[i + 3u] & 3u) << 6));
            }
        }
    }

    void dequantize_int2_row(const uint8_t *__restrict__ src, float *__restrict__ k_rot_out) const noexcept {
        const uint32_t pay_bytes = int2_payload_bytes();
        for (uint32_t g = 0u; g < n_groups_; ++g) {
            uint16_t s_h = 0u, m_h = 0u;
            std::memcpy(&s_h, src + pay_bytes + size_t(g) * 4u + 0u, sizeof(uint16_t));
            std::memcpy(&m_h, src + pay_bytes + size_t(g) * 4u + 2u, sizeof(uint16_t));
            const float s = optr_detail::fp16_to_f32(s_h);
            const float m = optr_detail::fp16_to_f32(m_h);
            const uint8_t *pb = src + size_t(g) * (group_size_ / 4u);
            float *out = k_rot_out + size_t(g) * group_size_;
            for (uint32_t i = 0u; i < group_size_; i += 4u) {
                const uint8_t b = pb[i >> 2];
                out[i + 0u] = s * float((b >> 0) & 3u) + m;
                out[i + 1u] = s * float((b >> 2) & 3u) + m;
                out[i + 2u] = s * float((b >> 4) & 3u) + m;
                out[i + 3u] = s * float((b >> 6) & 3u) + m;
            }
        }
    }

    void quantize_int2_batch(const float *k_rot_rows, uint32_t n_tokens, uint8_t *dst) const noexcept {
        const size_t stride = int2_row_bytes();
        #pragma omp parallel for schedule(static) if (n_tokens >= 256u)
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            quantize_int2_row(k_rot_rows + size_t(t) * head_dim_, dst + size_t(t) * stride);
        }
    }

    // -------------------------------------------------------------------------
    // 2. Asymmetric INT4 (best_held protection) quantize / dequantize (2 vals/byte + FP16 (s, m))
    // -------------------------------------------------------------------------
    void quantize_int4_row(const float *__restrict__ k_rot, uint8_t *__restrict__ dst) const noexcept {
        const uint32_t pay_bytes = int4_payload_bytes();
        uint16_t *meta = reinterpret_cast<uint16_t *>(dst + pay_bytes);
        alignas(64) uint8_t qbuf[512];
        std::vector<uint8_t> qheap;
        uint8_t *qptr = qbuf;
        if (group_size_ > 512u) {
            qheap.resize(group_size_);
            qptr = qheap.data();
        }

        for (uint32_t g = 0u; g < n_groups_; ++g) {
            uint16_t s_h = 0u, m_h = 0u;
            optr_detail::fit_asymmetric_sm_group<15u>(k_rot + size_t(g) * group_size_, group_size_, s_h, m_h, qptr);
            meta[2u * g + 0u] = s_h;
            meta[2u * g + 1u] = m_h;
            uint8_t *out = dst + size_t(g) * (group_size_ / 2u);
            for (uint32_t i = 0u; i < group_size_; i += 2u) {
                out[i >> 1] = uint8_t((qptr[i + 0u] & 0x0Fu) | ((qptr[i + 1u] & 0x0Fu) << 4));
            }
        }
    }

    void dequantize_int4_row(const uint8_t *__restrict__ src, float *__restrict__ k_rot_out) const noexcept {
        const uint32_t pay_bytes = int4_payload_bytes();
        for (uint32_t g = 0u; g < n_groups_; ++g) {
            uint16_t s_h = 0u, m_h = 0u;
            std::memcpy(&s_h, src + pay_bytes + size_t(g) * 4u + 0u, sizeof(uint16_t));
            std::memcpy(&m_h, src + pay_bytes + size_t(g) * 4u + 2u, sizeof(uint16_t));
            const float s = optr_detail::fp16_to_f32(s_h);
            const float m = optr_detail::fp16_to_f32(m_h);
            const uint8_t *pb = src + size_t(g) * (group_size_ / 2u);
            float *out = k_rot_out + size_t(g) * group_size_;
            for (uint32_t i = 0u; i < group_size_; i += 2u) {
                const uint8_t b = pb[i >> 1];
                out[i + 0u] = s * float(b & 0x0Fu) + m;
                out[i + 1u] = s * float(b >> 4)    + m;
            }
        }
    }

    void quantize_int4_batch(const float *k_rot_rows, uint32_t n_tokens, uint8_t *dst) const noexcept {
        const size_t stride = int4_row_bytes();
        #pragma omp parallel for schedule(static) if (n_tokens >= 256u)
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            quantize_int4_row(k_rot_rows + size_t(t) * head_dim_, dst + size_t(t) * stride);
        }
    }

    // -------------------------------------------------------------------------
    // 3. Exact Blackhole OptR-BFP2_b (2.50 bpw) comparison quantizer / dequantizer
    //    Layout per row: [head_dim/4 bytes 2-bit sign-magnitude codes][head_dim/16 bytes shared exponents]
    //    Codes: 0b00 -> 0, 0b01 -> +2^(e-127), 0b11 -> -2^(e-127) (exact Blackhole BFP2_b encoding)
    // -------------------------------------------------------------------------
    void quantize_bfp2_row(const float *__restrict__ k_rot, uint8_t *__restrict__ dst,
                           bool gsq_opt = true) const noexcept {
        const uint32_t n_blk = head_dim_ / kBfp2GroupDim;
        uint8_t *exps = dst + (head_dim_ / 4u);
        for (uint32_t b = 0u; b < n_blk; ++b) {
            const float *x = k_rot + size_t(b) * kBfp2GroupDim;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < kBfp2GroupDim; ++i) amax = std::max(amax, std::fabs(x[i]));
            if (!(amax > 0.0f)) {
                exps[b] = 0u;
                std::memset(dst + size_t(b) * 4u, 0, 4u);
                continue;
            }
            const uint32_t e0 = std::clamp<uint32_t>((std::bit_cast<uint32_t>(amax) >> 23) & 0xFFu, 1u, 254u);
            uint8_t best_e = uint8_t(e0);
            uint8_t best_q[kBfp2GroupDim] = {};

            if (!gsq_opt) {
                const float thresh = std::ldexp(1.0f, int(e0) - 128);
                for (uint32_t i = 0u; i < kBfp2GroupDim; ++i) {
                    if (std::fabs(x[i]) >= thresh) {
                        const uint8_t sgn = (std::bit_cast<uint32_t>(x[i]) >> 31) & 1u;
                        best_q[i] = uint8_t((sgn << 1) | 1u);
                    }
                }
            } else {
                const int lo = std::max(1, int(e0) - 3);
                const int hi = std::min(254, int(e0) + 1);
                double best_err = std::numeric_limits<double>::infinity();
                for (int cand_e = lo; cand_e <= hi; ++cand_e) {
                    const float level = std::ldexp(1.0f, cand_e - 127);
                    const float thresh = 0.5f * level;
                    double err = 0.0;
                    uint8_t qtmp[kBfp2GroupDim];
                    for (uint32_t i = 0u; i < kBfp2GroupDim; ++i) {
                        const float v = x[i];
                        if (std::fabs(v) >= thresh) {
                            const uint8_t sgn = (std::bit_cast<uint32_t>(v) >> 31) & 1u;
                            const float recon = sgn ? -level : level;
                            const double diff = double(v) - double(recon);
                            err += diff * diff;
                            qtmp[i] = uint8_t((sgn << 1) | 1u);
                        } else {
                            err += double(v) * double(v);
                            qtmp[i] = 0u;
                        }
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_e = uint8_t(cand_e);
                        std::memcpy(best_q, qtmp, kBfp2GroupDim);
                    }
                }
            }

            exps[b] = best_e;
            uint8_t *out = dst + size_t(b) * 4u;
            for (uint32_t i = 0u; i < kBfp2GroupDim; i += 4u) {
                out[i >> 2] = uint8_t((best_q[i + 0u] & 3u) |
                                      ((best_q[i + 1u] & 3u) << 2) |
                                      ((best_q[i + 2u] & 3u) << 4) |
                                      ((best_q[i + 3u] & 3u) << 6));
            }
        }
    }

    void dequantize_bfp2_row(const uint8_t *__restrict__ src, float *__restrict__ k_rot_out) const noexcept {
        const uint32_t n_blk = head_dim_ / kBfp2GroupDim;
        const uint8_t *exps = src + (head_dim_ / 4u);
        for (uint32_t b = 0u; b < n_blk; ++b) {
            const uint8_t e = exps[b];
            float *out = k_rot_out + size_t(b) * kBfp2GroupDim;
            if (e == 0u) {
                std::memset(out, 0, kBfp2GroupDim * sizeof(float));
                continue;
            }
            const float level = std::bit_cast<float>(uint32_t(e) << 23);
            const uint8_t *pb = src + size_t(b) * 4u;
            for (uint32_t i = 0u; i < kBfp2GroupDim; i += 4u) {
                const uint8_t byte = pb[i >> 2];
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint8_t c = (byte >> (2u * r)) & 3u;
                    out[i + r] = (c & 1u) ? ((c & 2u) ? -level : level) : 0.0f;
                }
            }
        }
    }

    void quantize_bfp2_batch(const float *k_rot_rows, uint32_t n_tokens, uint8_t *dst,
                             bool gsq_opt = true) const noexcept {
        const size_t stride = bfp2_row_bytes();
        #pragma omp parallel for schedule(static) if (n_tokens >= 256u)
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            quantize_bfp2_row(k_rot_rows + size_t(t) * head_dim_, dst + size_t(t) * stride, gsq_opt);
        }
    }

    // -------------------------------------------------------------------------
    // 4. Zero-Dequantization AVX-512 (s, m) Algebraic Shortcut Scoring Kernels
    //    Computes dot(q, k_hat) = sum_g (s_g * dot_u2(q_rot_g, codes_g) + m_g * sum(q_rot_g)) + dot(q, k_mean)
    //    WITHOUT materializing FP32/BF16 keys!
    // -------------------------------------------------------------------------
    void score_optr_int2_shortcut_avx512(const float *__restrict__ q_rot,
                                         float q_dot_kmean,
                                         const uint8_t *__restrict__ codes,
                                         uint32_t n_tokens,
                                         float *__restrict__ scores_out) const noexcept {
        if (n_tokens == 0u) return;
        const size_t row_stride = int2_row_bytes();
        const uint32_t pay_bytes = int2_payload_bytes();

        // Precompute per-group query sums ONCE per query (reused across all n_tokens).
        alignas(64) float q_sums_stack[16];
        std::vector<float> q_sums_heap;
        float *q_sums = q_sums_stack;
        if (n_groups_ > 16u) {
            q_sums_heap.resize(n_groups_);
            q_sums = q_sums_heap.data();
        }
        for (uint32_t g = 0u; g < n_groups_; ++g) {
            q_sums[g] = optr_detail::sum_f32_avx512(q_rot + size_t(g) * group_size_, group_size_);
        }

#if defined(__AVX512F__)
        // Register-pinned hot path for head_dim == 128, group_size == 128 (2.25 BPE, 36 B/row):
        // Pre-deinterleaves q_rot into 8 ZMM registers ONCE (pinned across all L tokens!) and
        // computes dot_u2 via pure ZMM vpmovzxbd + shift/mask + vfmadd231ps (zero key dequantization, zero kmov).
        if (head_dim_ == 128u && group_size_ == 128u) {
            const float qsum0 = q_sums[0];
            alignas(64) float qs[8][16];
            for (uint32_t j = 0u; j < 16u; ++j) {
                qs[0][j] = q_rot[4u * j + 0u];
                qs[1][j] = q_rot[4u * j + 1u];
                qs[2][j] = q_rot[4u * j + 2u];
                qs[3][j] = q_rot[4u * j + 3u];
                qs[4][j] = q_rot[64u + 4u * j + 0u];
                qs[5][j] = q_rot[64u + 4u * j + 1u];
                qs[6][j] = q_rot[64u + 4u * j + 2u];
                qs[7][j] = q_rot[64u + 4u * j + 3u];
            }
            const bool do_omp = (n_tokens >= 4096u) && !omp_in_parallel();
            #pragma omp parallel if (do_omp)
            {
                const __m512 vq0 = _mm512_load_ps(qs[0]);
                const __m512 vq1 = _mm512_load_ps(qs[1]);
                const __m512 vq2 = _mm512_load_ps(qs[2]);
                const __m512 vq3 = _mm512_load_ps(qs[3]);
                const __m512 vq4 = _mm512_load_ps(qs[4]);
                const __m512 vq5 = _mm512_load_ps(qs[5]);
                const __m512 vq6 = _mm512_load_ps(qs[6]);
                const __m512 vq7 = _mm512_load_ps(qs[7]);
                const __m512i v3 = _mm512_set1_epi32(3);

                const uint32_t n_pairs = n_tokens >> 1;
                #pragma omp for schedule(static)
                for (uint32_t p = 0u; p < n_pairs; ++p) {
                    const uint32_t t0 = p << 1;
                    const uint8_t *r0 = codes + size_t(t0) * 36u;
                    const uint8_t *r1 = r0 + 36u;
                    if (t0 + 8u < n_tokens) {
                        _mm_prefetch(reinterpret_cast<const char *>(r0 + 8u * 36u), _MM_HINT_T0);
                    }

                    const __m512i a_b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r0 + 0u)));
                    const __m512i a_b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r0 + 16u)));
                    const __m512i c_b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r1 + 0u)));
                    const __m512i c_b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r1 + 16u)));

                    __m512 a0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_and_si512(a_b0, v3)), vq0);
                    __m512 a1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(a_b0, 2), v3)), vq1);
                    __m512 a2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(a_b0, 4), v3)), vq2);
                    __m512 a3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(a_b0, 6)), vq3);

                    __m512 c0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_and_si512(c_b0, v3)), vq0);
                    __m512 c1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(c_b0, 2), v3)), vq1);
                    __m512 c2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(c_b0, 4), v3)), vq2);
                    __m512 c3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(c_b0, 6)), vq3);

                    a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(a_b1, v3)), vq4, a0);
                    a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(a_b1, 2), v3)), vq5, a1);
                    a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(a_b1, 4), v3)), vq6, a2);
                    a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(a_b1, 6)), vq7, a3);

                    c0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(c_b1, v3)), vq4, c0);
                    c1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(c_b1, 2), v3)), vq5, c1);
                    c2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(c_b1, 4), v3)), vq6, c2);
                    c3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(c_b1, 6)), vq7, c3);

                    const float d0 = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
                    const float d1 = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(c0, c1), _mm512_add_ps(c2, c3)));

                    uint16_t s0_h = 0u, m0_h = 0u, s1_h = 0u, m1_h = 0u;
                    std::memcpy(&s0_h, r0 + 32u, sizeof(uint16_t));
                    std::memcpy(&m0_h, r0 + 34u, sizeof(uint16_t));
                    std::memcpy(&s1_h, r1 + 32u, sizeof(uint16_t));
                    std::memcpy(&m1_h, r1 + 34u, sizeof(uint16_t));
                    scores_out[t0 + 0u] = optr_detail::fp16_to_f32(s0_h) * d0 + optr_detail::fp16_to_f32(m0_h) * qsum0 + q_dot_kmean;
                    scores_out[t0 + 1u] = optr_detail::fp16_to_f32(s1_h) * d1 + optr_detail::fp16_to_f32(m1_h) * qsum0 + q_dot_kmean;
                }
                #pragma omp single
                {
                    if ((n_tokens & 1u) != 0u) {
                        const uint32_t t = n_tokens - 1u;
                        const uint8_t *row = codes + size_t(t) * 36u;
                        const __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(row + 0u)));
                        const __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(row + 16u)));
                        __m512 a0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_and_si512(b0, v3)), vq0);
                        __m512 a1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b0, 2), v3)), vq1);
                        __m512 a2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b0, 4), v3)), vq2);
                        __m512 a3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(b0, 6)), vq3);
                        a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(b1, v3)), vq4, a0);
                        a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b1, 2), v3)), vq5, a1);
                        a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(b1, 4), v3)), vq6, a2);
                        a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(b1, 6)), vq7, a3);
                        const float d0 = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
                        uint16_t s_h = 0u, m_h = 0u;
                        std::memcpy(&s_h, row + 32u, sizeof(uint16_t));
                        std::memcpy(&m_h, row + 34u, sizeof(uint16_t));
                        scores_out[t] = optr_detail::fp16_to_f32(s_h) * d0 + optr_detail::fp16_to_f32(m_h) * qsum0 + q_dot_kmean;
                    }
                }
            }
            return;
        }
#endif

        // General AVX-512 (s, m) algebraic shortcut for any head_dim (64, 128, 512) & group_size (64, 128).
        const uint32_t grp_bytes = group_size_ / 4u;
        const bool do_omp = (n_tokens >= 2048u) && !omp_in_parallel();
        #pragma omp parallel for schedule(static) if (do_omp)
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            const uint8_t *row = codes + size_t(t) * row_stride;
            float acc = q_dot_kmean;
            for (uint32_t g = 0u; g < n_groups_; ++g) {
                uint16_t s_h = 0u, m_h = 0u;
                std::memcpy(&s_h, row + pay_bytes + size_t(g) * 4u + 0u, sizeof(uint16_t));
                std::memcpy(&m_h, row + pay_bytes + size_t(g) * 4u + 2u, sizeof(uint16_t));
                const float sc = optr_detail::fp16_to_f32(s_h);
                const float mn = optr_detail::fp16_to_f32(m_h);
                const float du2 = optr_detail::dot_u2_group_avx512(
                    q_rot + size_t(g) * group_size_, row + size_t(g) * grp_bytes, group_size_);
                acc += sc * du2 + mn * q_sums[g];
            }
            scores_out[t] = acc;
        }
    }

    // Convenience overload taking raw unrotated query q and OptRHeadParams (rotates q and computes q·k_mean once).
    void score_optr_int2_shortcut_avx512(const float *__restrict__ q,
                                         const OptRHeadParams &params,
                                         const uint8_t *__restrict__ codes,
                                         uint32_t n_tokens,
                                         float *__restrict__ scores_out) const noexcept {
        alignas(64) float q_rot_stack[512];
        std::vector<float> q_rot_heap;
        float *q_rot = q_rot_stack;
        if (head_dim_ > 512u) {
            q_rot_heap.resize(head_dim_);
            q_rot = q_rot_heap.data();
        }
        params.rotate_query(q, q_rot);
        const float q_dot_kmean = dot_f32_avx512(q, params.k_mean.data(), head_dim_);
        score_optr_int2_shortcut_avx512(q_rot, q_dot_kmean, codes, n_tokens, scores_out);
    }

    // Algebraic (s, m) shortcut for best_held INT4 heads (4.25 BPE at g=128).
    void score_optr_int4_shortcut_avx512(const float *__restrict__ q_rot,
                                         float q_dot_kmean,
                                         const uint8_t *__restrict__ codes,
                                         uint32_t n_tokens,
                                         float *__restrict__ scores_out) const noexcept {
        if (n_tokens == 0u) return;
        const size_t row_stride = int4_row_bytes();
        const uint32_t pay_bytes = int4_payload_bytes();
        const uint32_t grp_bytes = group_size_ / 2u;

        alignas(64) float q_sums_stack[16];
        std::vector<float> q_sums_heap;
        float *q_sums = q_sums_stack;
        if (n_groups_ > 16u) {
            q_sums_heap.resize(n_groups_);
            q_sums = q_sums_heap.data();
        }
        for (uint32_t g = 0u; g < n_groups_; ++g) {
            q_sums[g] = optr_detail::sum_f32_avx512(q_rot + size_t(g) * group_size_, group_size_);
        }

        #pragma omp parallel for schedule(static) if (n_tokens >= 2048u)
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            const uint8_t *row = codes + size_t(t) * row_stride;
            float acc = q_dot_kmean;
            for (uint32_t g = 0u; g < n_groups_; ++g) {
                uint16_t s_h = 0u, m_h = 0u;
                std::memcpy(&s_h, row + pay_bytes + size_t(g) * 4u + 0u, sizeof(uint16_t));
                std::memcpy(&m_h, row + pay_bytes + size_t(g) * 4u + 2u, sizeof(uint16_t));
                const float sc = optr_detail::fp16_to_f32(s_h);
                const float mn = optr_detail::fp16_to_f32(m_h);
                const float du4 = optr_detail::dot_u4_group_avx512(
                    q_rot + size_t(g) * group_size_, row + size_t(g) * grp_bytes, group_size_);
                acc += sc * du4 + mn * q_sums[g];
            }
            scores_out[t] = acc;
        }
    }

    void score_optr_int4_shortcut_avx512(const float *__restrict__ q,
                                         const OptRHeadParams &params,
                                         const uint8_t *__restrict__ codes,
                                         uint32_t n_tokens,
                                         float *__restrict__ scores_out) const noexcept {
        alignas(64) float q_rot_stack[512];
        std::vector<float> q_rot_heap;
        float *q_rot = q_rot_stack;
        if (head_dim_ > 512u) {
            q_rot_heap.resize(head_dim_);
            q_rot = q_rot_heap.data();
        }
        params.rotate_query(q, q_rot);
        const float q_dot_kmean = dot_f32_avx512(q, params.k_mean.data(), head_dim_);
        score_optr_int4_shortcut_avx512(q_rot, q_dot_kmean, codes, n_tokens, scores_out);
    }

    // OptR-BFP2_b (2.50 bpw) zero-dequantization AVX-512 comparison scorer for QB2 silicon bake-off.
    void score_optr_bfp2_avx512(const float *__restrict__ q_rot,
                                float q_dot_kmean,
                                const uint8_t *__restrict__ codes,
                                uint32_t n_tokens,
                                float *__restrict__ scores_out) const noexcept {
        if (n_tokens == 0u) return;
        const size_t row_stride = bfp2_row_bytes();
        const uint32_t n_blk = head_dim_ / kBfp2GroupDim;
        const uint32_t pay_bytes = head_dim_ / 4u;

#if defined(__AVX512F__) && defined(__BMI2__)
        // Register-pinned hot path for head_dim == 128 (8 blocks x 16 elems = 40 B/row)
        if (head_dim_ == 128u) {
            const bool do_omp = (n_tokens >= 4096u) && !omp_in_parallel();
            #pragma omp parallel if (do_omp)
            {
                const __m512 vq[8] = {
                    _mm512_loadu_ps(q_rot + 0u),   _mm512_loadu_ps(q_rot + 16u),
                    _mm512_loadu_ps(q_rot + 32u),  _mm512_loadu_ps(q_rot + 48u),
                    _mm512_loadu_ps(q_rot + 64u),  _mm512_loadu_ps(q_rot + 80u),
                    _mm512_loadu_ps(q_rot + 96u),  _mm512_loadu_ps(q_rot + 112u),
                };
                #pragma omp for schedule(static)
                for (uint32_t t = 0u; t < n_tokens; ++t) {
                    const uint8_t *row = codes + size_t(t) * 40u;
                    if (t + 4u < n_tokens) {
                        _mm_prefetch(reinterpret_cast<const char *>(codes + size_t(t + 4u) * 40u), _MM_HINT_T0);
                    }
                    const uint8_t *exps = row + 32u;
                    __m512 acc0 = _mm512_setzero_ps();
                    __m512 acc1 = _mm512_setzero_ps();
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        uint64_t w = 0ull;
                        std::memcpy(&w, row + size_t(p) * 8u, 8u);
                        const uint64_t mag = _pext_u64(w, 0x5555555555555555ull);
                        const uint64_t sgn = _pext_u64(w, 0xAAAAAAAAAAAAAAAAull) & mag;
                        const uint64_t pos = mag & ~sgn;

                        const uint32_t b0 = 2u * p + 0u;
                        const uint32_t b1 = 2u * p + 1u;
                        const float l0 = exps[b0] ? std::bit_cast<float>(uint32_t(exps[b0]) << 23) : 0.0f;
                        const float l1 = exps[b1] ? std::bit_cast<float>(uint32_t(exps[b1]) << 23) : 0.0f;

                        const __m512 s0 = _mm512_sub_ps(
                            _mm512_maskz_mov_ps(static_cast<__mmask16>(pos & 0xFFFFu), vq[b0]),
                            _mm512_maskz_mov_ps(static_cast<__mmask16>(sgn & 0xFFFFu), vq[b0]));
                        const __m512 s1 = _mm512_sub_ps(
                            _mm512_maskz_mov_ps(static_cast<__mmask16>(pos >> 16), vq[b1]),
                            _mm512_maskz_mov_ps(static_cast<__mmask16>(sgn >> 16), vq[b1]));
                        acc0 = _mm512_fmadd_ps(_mm512_set1_ps(l0), s0, acc0);
                        acc1 = _mm512_fmadd_ps(_mm512_set1_ps(l1), s1, acc1);
                    }
                    scores_out[t] = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) + q_dot_kmean;
                }
            }
            return;
        }
#endif

        #pragma omp parallel for schedule(static) if (n_tokens >= 2048u)
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            const uint8_t *row = codes + size_t(t) * row_stride;
            const uint8_t *exps = row + pay_bytes;
#if defined(__AVX512F__) && defined(__BMI2__)
            __m512 acc = _mm512_setzero_ps();
            for (uint32_t b = 0u; b < n_blk; ++b) {
                const uint8_t e = exps[b];
                if (e == 0u) continue;
                const float level = std::bit_cast<float>(uint32_t(e) << 23);
                uint32_t w = 0u;
                std::memcpy(&w, row + size_t(b) * 4u, 4u);
                const uint32_t mag = _pext_u32(w, 0x55555555u);
                const uint32_t sgn = _pext_u32(w, 0xAAAAAAAAu) & mag;
                const uint32_t pos = mag & ~sgn;
                const __m512 vq = _mm512_loadu_ps(q_rot + size_t(b) * kBfp2GroupDim);
                const __m512 signed_q = _mm512_sub_ps(
                    _mm512_maskz_mov_ps(static_cast<__mmask16>(pos), vq),
                    _mm512_maskz_mov_ps(static_cast<__mmask16>(sgn), vq));
                acc = _mm512_fmadd_ps(_mm512_set1_ps(level), signed_q, acc);
            }
            scores_out[t] = _mm512_reduce_add_ps(acc) + q_dot_kmean;
#else
            float sum = q_dot_kmean;
            for (uint32_t b = 0u; b < n_blk; ++b) {
                const uint8_t e = exps[b];
                if (e == 0u) continue;
                const float level = std::bit_cast<float>(uint32_t(e) << 23);
                const uint8_t *pb = row + size_t(b) * 4u;
                const float *qb = q_rot + size_t(b) * kBfp2GroupDim;
                float bs = 0.0f;
                for (uint32_t i = 0u; i < kBfp2GroupDim; i += 4u) {
                    const uint8_t byte = pb[i >> 2];
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        const uint8_t c = (byte >> (2u * r)) & 3u;
                        if (c & 1u) bs += (c & 2u) ? -qb[i + r] : qb[i + r];
                    }
                }
                sum += level * bs;
            }
            scores_out[t] = sum;
#endif
        }
    }

    void score_optr_bfp2_avx512(const float *__restrict__ q,
                                const OptRHeadParams &params,
                                const uint8_t *__restrict__ codes,
                                uint32_t n_tokens,
                                float *__restrict__ scores_out) const noexcept {
        alignas(64) float q_rot_stack[512];
        std::vector<float> q_rot_heap;
        float *q_rot = q_rot_stack;
        if (head_dim_ > 512u) {
            q_rot_heap.resize(head_dim_);
            q_rot = q_rot_heap.data();
        }
        params.rotate_query(q, q_rot);
        const float q_dot_kmean = dot_f32_avx512(q, params.k_mean.data(), head_dim_);
        score_optr_bfp2_avx512(q_rot, q_dot_kmean, codes, n_tokens, scores_out);
    }

    // -------------------------------------------------------------------------
    // 5. best_held INT4 Protection Policy
    //    Marks top-h_keep retrieval-critical heads with 1 (INT4, 4.25 BPE) and remaining with 0 (INT2, 2.25 BPE).
    // -------------------------------------------------------------------------
    static inline std::vector<uint8_t> select_best_held_heads(const float *head_importance,
                                                              uint32_t n_heads,
                                                              uint32_t h_keep) {
        std::vector<uint8_t> mask(n_heads, 0u);
        if (head_importance == nullptr || n_heads == 0u || h_keep == 0u) return mask;
        const uint32_t keep = std::min(h_keep, n_heads);
        std::vector<uint32_t> order(n_heads);
        std::iota(order.begin(), order.end(), 0u);
        std::nth_element(order.begin(), order.begin() + keep, order.end(), [&](uint32_t a, uint32_t b) {
            if (head_importance[a] != head_importance[b]) return head_importance[a] > head_importance[b];
            return a < b;
        });
        for (uint32_t i = 0u; i < keep; ++i) {
            mask[order[i]] = 1u;
        }
        return mask;
    }

    // Measure attention KL(P_ref || P_int2) sensitivity for one head on calibration logits.
    // Higher KL identifies retrieval-critical heads that benefit most from best_held INT4 protection.
    static inline float compute_head_kl_sensitivity(const float *scores_ref,
                                                    const float *scores_quant,
                                                    uint32_t n_tokens,
                                                    float attn_scale) noexcept {
        if (n_tokens == 0u) return 0.0f;
        float mx_ref = -1e30f, mx_q = -1e30f;
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            mx_ref = std::max(mx_ref, scores_ref[t] * attn_scale);
            mx_q   = std::max(mx_q,   scores_quant[t] * attn_scale);
        }
        double z_ref = 0.0, z_q = 0.0;
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            z_ref += std::exp(double(scores_ref[t] * attn_scale - mx_ref));
            z_q   += std::exp(double(scores_quant[t] * attn_scale - mx_q));
        }
        const double log_z_ref = std::log(std::max(z_ref, 1e-30));
        const double log_z_q   = std::log(std::max(z_q,   1e-30));
        double kl = 0.0;
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            const double lr = double(scores_ref[t] * attn_scale - mx_ref) - log_z_ref;
            const double lq = double(scores_quant[t] * attn_scale - mx_q) - log_z_q;
            const double pr = std::exp(lr);
            if (pr > 1e-30) kl += pr * (lr - lq);
        }
        return static_cast<float>(std::max(0.0, kl));
    }

private:
    uint32_t head_dim_   = 128u;
    uint32_t group_size_ = 128u;
    uint32_t n_groups_   = 1u;
};

// Free-function shortcut wrapper matching the roadmap naming convention.
static inline void score_optr_int2_shortcut_avx512(const OptRInt2Quantizer &quant,
                                                   const float *__restrict__ q_rot,
                                                   float q_dot_kmean,
                                                   const uint8_t *__restrict__ codes,
                                                   uint32_t n_tokens,
                                                   float *__restrict__ scores_out) noexcept {
    quant.score_optr_int2_shortcut_avx512(q_rot, q_dot_kmean, codes, n_tokens, scores_out);
}

} // namespace moduqb2
