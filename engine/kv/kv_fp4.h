// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Blackhole-Compatible Compressed KV Formats (kKvFp4 288 B/row, kKvFp4p 80 B/row)
// and Zen 5 AVX-512 L2-Tiled On-The-Fly Flash Sparse Attention.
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
#include <memory>
#include <vector>

namespace moduqb2 {

static constexpr uint32_t kKvFp4RowBytes  = 288u; // 32 groups x 16 elems: 256 B E2M1 nibbles + 32 B E4M3 scales
static constexpr uint32_t kKvFp4pRowBytes = 80u;  // 4 groups x 32 elems: 64 B E2M1 nibbles + 4 B UE8M0 scales + 12 B pad

namespace detail {

// Exact E2M1 positive magnitudes (matches Blackhole M10b BH_CMD_SPARSE_ATTN and bh_gsq).
inline constexpr float kE2m1Pos[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

// Exact E2M1 / 2^14 table matching bh_gsq::unpack_index_fp4p_row128_f32 bit-for-bit.
inline constexpr float kIdxE2m1Div14[16] = {
     0.0f / 16384.0f,  0.5f / 16384.0f,  1.0f / 16384.0f,  1.5f / 16384.0f,
     2.0f / 16384.0f,  3.0f / 16384.0f,  4.0f / 16384.0f,  6.0f / 16384.0f,
    -0.0f / 16384.0f, -0.5f / 16384.0f, -1.0f / 16384.0f, -1.5f / 16384.0f,
    -2.0f / 16384.0f, -3.0f / 16384.0f, -4.0f / 16384.0f, -6.0f / 16384.0f,
};

// Zero-FP E4M3 x E2M1 -> BF16 8 KiB LUT (256 scales x 16 nibbles x 2 B = 8,192 B, L1D-resident).
// Matches Blackhole M10b firmware sa_init_e4m3_lut / sa_worker_range(sub=1) bit-for-bit across all 4096 entries.
struct alignas(64) E4m3E2m1Bf16Table {
    alignas(64) uint16_t entry[256][16];

    E4m3E2m1Bf16Table() noexcept {
        static constexpr uint16_t kSub1[8]  = {0u, 0x3B00u, 0x3B80u, 0x3BC0u, 0x3C00u, 0x3C20u, 0x3C40u, 0x3C60u};
        static constexpr uint16_t kSub15[8] = {0u, 0x3B40u, 0x3BC0u, 0x3C10u, 0x3C40u, 0x3C70u, 0x3C90u, 0x3CA8u};
        uint16_t lut_b1[128];
        uint16_t lut_b15[128];
        for (uint32_t idx = 0u; idx < 128u; ++idx) {
            const uint32_t e = (idx >> 3) & 15u;
            const uint32_t m = idx & 7u;
            if (e == 0u) {
                lut_b1[idx] = kSub1[m];
                lut_b15[idx] = kSub15[m];
            } else if (idx == 127u) {
                lut_b1[idx] = 0x7FC0u;
                lut_b15[idx] = 0x7FC0u;
            } else {
                lut_b1[idx] = uint16_t(((e + 120u) << 7) | (m << 4));
                const uint32_t sig = 24u + 3u * m;
                lut_b15[idx] = (sig < 32u) ? uint16_t(((e + 120u) << 7) | ((sig - 16u) << 3))
                                           : uint16_t(((e + 121u) << 7) | ((sig - 32u) << 2));
            }
        }
        for (uint32_t sc = 0u; sc < 256u; ++sc) {
            uint16_t *tbl = entry[sc];
            std::memset(tbl, 0, 16u * sizeof(uint16_t));
            const uint32_t s_idx = sc & 0x7Fu;
            if (s_idx == 0u) {
                continue;
            }
            if (s_idx == 127u) {
                for (uint32_t k = 1u; k < 8u; ++k) {
                    tbl[k] = 0x7FC0u;
                    tbl[k + 8u] = 0x7FC0u;
                }
                continue;
            }
            const uint32_t p_sgn = (sc & 0x80u) ? 0x8000u : 0u;
            const uint32_t n_sgn = p_sgn ^ 0x8000u;
            const uint32_t b1 = lut_b1[s_idx];
            const uint32_t b15 = lut_b15[s_idx];
            tbl[1] = uint16_t((b1 - 0x80u) | p_sgn);   tbl[9]  = uint16_t((b1 - 0x80u) | n_sgn);
            tbl[2] = uint16_t(b1 | p_sgn);             tbl[10] = uint16_t(b1 | n_sgn);
            tbl[3] = uint16_t(b15 | p_sgn);            tbl[11] = uint16_t(b15 | n_sgn);
            tbl[4] = uint16_t((b1 + 0x80u) | p_sgn);   tbl[12] = uint16_t((b1 + 0x80u) | n_sgn);
            tbl[5] = uint16_t((b15 + 0x80u) | p_sgn);  tbl[13] = uint16_t((b15 + 0x80u) | n_sgn);
            tbl[6] = uint16_t((b1 + 0x100u) | p_sgn);  tbl[14] = uint16_t((b1 + 0x100u) | n_sgn);
            tbl[7] = uint16_t((b15 + 0x100u) | p_sgn); tbl[15] = uint16_t((b15 + 0x100u) | n_sgn);
        }
    }
};

inline const E4m3E2m1Bf16Table &e4m3_bf16_lut() noexcept {
    static const E4m3E2m1Bf16Table tbl;
    return tbl;
}

// One-time 64B-aligned thread-local scratch buffer (zero heap allocations in decode hot paths).
struct AlignedU16Scratch {
    uint16_t *ptr = nullptr;
    size_t cap = 0u;

    ~AlignedU16Scratch() {
        std::free(ptr);
    }

    uint16_t *ensure(size_t count) {
        if (count > cap) {
            void *p = nullptr;
            const size_t bytes = ((count * sizeof(uint16_t)) + 63u) & ~size_t(63u);
            if (::posix_memalign(&p, 64u, bytes) == 0 && p != nullptr) {
                std::free(ptr);
                ptr = static_cast<uint16_t *>(p);
                cap = bytes / sizeof(uint16_t);
            }
        }
        return ptr;
    }
};

static inline uint8_t quantize_e2m1_scalar(float x, float inv_sc) noexcept {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = std::fabs(x) * inv_sc;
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
    return (mag == 0u) ? 0u : uint8_t(sign | mag);
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
// Quantize 16 FP32 elements in `vx` with `inv_sc` into 8 packed E2M1 nibble bytes.
static inline void quantize_e2m1_16_avx512(__m512 vx, float inv_sc, uint8_t *dst8) noexcept {
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 vax = _mm512_mul_ps(_mm512_and_ps(vx, vabs_mask), _mm512_set1_ps(inv_sc));
    const __m512i v1 = _mm512_set1_epi32(1);

    __m512i mag = _mm512_setzero_si512();
    mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(vax, _mm512_set1_ps(0.25f), _CMP_GE_OQ), mag, v1);
    mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(vax, _mm512_set1_ps(0.75f), _CMP_GE_OQ), mag, v1);
    mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(vax, _mm512_set1_ps(1.25f), _CMP_GE_OQ), mag, v1);
    mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(vax, _mm512_set1_ps(1.75f), _CMP_GE_OQ), mag, v1);
    mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(vax, _mm512_set1_ps(2.50f), _CMP_GE_OQ), mag, v1);
    mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(vax, _mm512_set1_ps(3.50f), _CMP_GE_OQ), mag, v1);
    mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(vax, _mm512_set1_ps(5.00f), _CMP_GE_OQ), mag, v1);

    const __mmask16 nz = _mm512_cmpneq_epi32_mask(mag, _mm512_setzero_si512());
    const __mmask16 neg = _mm512_cmp_ps_mask(vx, vzero, _CMP_LT_OQ) & nz;
    const __m512i nib = _mm512_mask_or_epi32(mag, neg, mag, _mm512_set1_epi32(8));

    const __m128i nib16 = _mm512_cvtepi32_epi8(nib);
    const __m128i pairs16 = _mm_maddubs_epi16(nib16, _mm_set1_epi16(0x1001));
    const __m128i packed8 = _mm_packus_epi16(pairs16, _mm_setzero_si128());
    _mm_storel_epi64(reinterpret_cast<__m128i *>(dst8), packed8);
}
#endif

} // namespace detail

// -----------------------------------------------------------------------------
// Exact OCP E4M3FN scalar conversion (matches Blackhole M10b firmware)
// -----------------------------------------------------------------------------
static inline float e4m3_to_f32_scalar(uint8_t sc) noexcept {
    const uint32_t e = (sc >> 3) & 15u;
    const uint32_t m = sc & 7u;
    float v = 0.0f;
    if (e == 0u) {
        v = float(m) * 0.001953125f; // m * 2^-9
    } else if (e == 15u && m == 7u) {
        return std::bit_cast<float>(0x7FC00000u); // NaN
    } else {
        const uint32_t bits = ((e + 120u) << 23) | (m << 20);
        v = std::bit_cast<float>(bits);
    }
    return (sc & 0x80u) ? -v : v;
}

static inline uint8_t f32_to_e4m3_pos_scalar(float v) noexcept {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 126u; // Max finite E4M3FN (e=15, m=6; 127 is NaN)
    if (v < 0.0146484375f) {      // Midpoint between 7*2^-9 and 2^-6
        const int q = int(std::lrint(v * 512.0f));
        return uint8_t(std::clamp(q, 0, 8));
    }
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    const uint32_t lsb = (bits >> 20) & 1u;
    const uint32_t rounded = bits + 0x7FFFFu + lsb;
    const int exp = int((rounded >> 23) & 0xFFu) - 120;
    const uint32_t man = (rounded >> 20) & 7u;
    if (exp <= 0) return 8u;
    if (exp > 15 || (exp == 15 && man >= 7u)) return 126u;
    return uint8_t((uint32_t(exp) << 3) | man);
}

// -----------------------------------------------------------------------------
// kKvFp4 (288 B/row for HD=512): 32 groups x 16 elements
//   [0..255]  : packed E2M1 nibbles (group kt at bytes kt*8 .. kt*8+7; lo=2i, hi=2i+1)
//   [256..287]: 32 E4M3FN scales (scales[kt] = dst288[256 + kt])
// -----------------------------------------------------------------------------
static inline void quantize_ckv_fp4_row512(const float *__restrict__ src512,
                                           uint8_t *__restrict__ dst288) noexcept {
    uint8_t *scales = dst288 + 256u;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    for (uint32_t kt = 0u; kt < 32u; ++kt) {
        const __m512 vx = _mm512_loadu_ps(src512 + kt * 16u);
        const float amax = _mm512_reduce_max_ps(_mm512_and_ps(vx, vabs_mask));
        if (!(amax > 0.0f)) {
            scales[kt] = 0u;
            std::memset(dst288 + kt * 8u, 0, 8u);
            continue;
        }
        uint8_t sc_code = f32_to_e4m3_pos_scalar(amax * (1.0f / 6.0f));
        if (sc_code == 0u && amax >= 0.00048828125f) sc_code = 1u; // >= 0.25 * 2^-9
        scales[kt] = sc_code;
        if (sc_code == 0u) {
            std::memset(dst288 + kt * 8u, 0, 8u);
            continue;
        }
        const float inv_sc = 1.0f / e4m3_to_f32_scalar(sc_code);
        detail::quantize_e2m1_16_avx512(vx, inv_sc, dst288 + kt * 8u);
    }
#else
    for (uint32_t kt = 0u; kt < 32u; ++kt) {
        const float *g = src512 + kt * 16u;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 16u; ++i) amax = std::max(amax, std::fabs(g[i]));
        if (!(amax > 0.0f)) {
            scales[kt] = 0u;
            std::memset(dst288 + kt * 8u, 0, 8u);
            continue;
        }
        uint8_t sc_code = f32_to_e4m3_pos_scalar(amax * (1.0f / 6.0f));
        if (sc_code == 0u && amax >= 0.00048828125f) sc_code = 1u;
        scales[kt] = sc_code;
        if (sc_code == 0u) {
            std::memset(dst288 + kt * 8u, 0, 8u);
            continue;
        }
        const float inv_sc = 1.0f / e4m3_to_f32_scalar(sc_code);
        uint8_t *out = dst288 + kt * 8u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint8_t n0 = detail::quantize_e2m1_scalar(g[2u * i + 0u], inv_sc);
            const uint8_t n1 = detail::quantize_e2m1_scalar(g[2u * i + 1u], inv_sc);
            out[i] = uint8_t(n0 | (n1 << 4));
        }
    }
#endif
}

static inline void quantize_ckv_fp4_row512(const uint16_t *__restrict__ src512_bf16,
                                           uint8_t *__restrict__ dst288) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    uint8_t *scales = dst288 + 256u;
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    for (uint32_t kt = 0u; kt < 32u; ++kt) {
        const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src512_bf16 + kt * 16u));
        const __m512 vx = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
        const float amax = _mm512_reduce_max_ps(_mm512_and_ps(vx, vabs_mask));
        if (!(amax > 0.0f)) {
            scales[kt] = 0u;
            std::memset(dst288 + kt * 8u, 0, 8u);
            continue;
        }
        uint8_t sc_code = f32_to_e4m3_pos_scalar(amax * (1.0f / 6.0f));
        if (sc_code == 0u && amax >= 0.00048828125f) sc_code = 1u;
        scales[kt] = sc_code;
        if (sc_code == 0u) {
            std::memset(dst288 + kt * 8u, 0, 8u);
            continue;
        }
        const float inv_sc = 1.0f / e4m3_to_f32_scalar(sc_code);
        detail::quantize_e2m1_16_avx512(vx, inv_sc, dst288 + kt * 8u);
    }
#else
    alignas(64) float tmp[kHeadDim];
    bf16_to_f32_avx512(src512_bf16, tmp, kHeadDim);
    quantize_ckv_fp4_row512(tmp, dst288);
#endif
}

// Fast AVX-512 LUT unpack: 288 B kKvFp4 row -> 512 BF16 values (bit-exact with Blackhole M10b firmware).
static inline void dequantize_ckv_fp4_row512_bf16(const uint8_t *__restrict__ src288,
                                                  uint16_t *__restrict__ dst512) noexcept {
    const auto &lut = detail::e4m3_bf16_lut();
    const uint8_t *scales = src288 + 256u;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i hi_off  = _mm_set1_epi8(0x10);
    // Process 2 groups (32 BF16 elements = 1 full ZMM) per iteration via VPERMW.
    for (uint32_t kt = 0u; kt < 32u; kt += 2u) {
        const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src288 + kt * 8u));
        const __m128i lo = _mm_and_si128(raw16, mask_0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_0f);
        const __m128i nib_a = _mm_unpacklo_epi8(lo, hi);                    // 16 nibbles in [0..15]
        const __m128i nib_b = _mm_or_si128(_mm_unpackhi_epi8(lo, hi), hi_off); // 16 nibbles in [16..31]
        const __m256i nib32 = _mm256_inserti128_si256(_mm256_castsi128_si256(nib_a), nib_b, 1);
        const __m512i idx32 = _mm512_cvtepu8_epi16(nib32);

        const __m256i lut_a = _mm256_load_si256(reinterpret_cast<const __m256i *>(lut.entry[scales[kt + 0u]]));
        const __m256i lut_b = _mm256_load_si256(reinterpret_cast<const __m256i *>(lut.entry[scales[kt + 1u]]));
        const __m512i lut_ab = _mm512_inserti64x4(_mm512_castsi256_si512(lut_a), lut_b, 1);

        const __m512i out32 = _mm512_permutexvar_epi16(idx32, lut_ab);
        _mm512_storeu_si512(reinterpret_cast<__m512i *>(dst512 + kt * 16u), out32);
    }
#else
    for (uint32_t kt = 0u; kt < 32u; ++kt) {
        const uint16_t *tbl = lut.entry[scales[kt]];
        uint16_t *out = dst512 + kt * 16u;
        const uint8_t *pb = src288 + kt * 8u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint8_t b = pb[i];
            out[2u * i + 0u] = tbl[b & 0x0Fu];
            out[2u * i + 1u] = tbl[b >> 4];
        }
    }
#endif
}

static inline void dequantize_ckv_fp4_row512_f32(const uint8_t *__restrict__ src288,
                                                 float *__restrict__ dst512) noexcept {
    alignas(64) uint16_t tmp[kHeadDim];
    dequantize_ckv_fp4_row512_bf16(src288, tmp);
    bf16_to_f32_avx512(tmp, dst512, kHeadDim);
}

// -----------------------------------------------------------------------------
// kKvFp4p (80 B/row for kIdxDim=128): 4 groups x 32 elements
//   [0..63]  : packed E2M1 nibbles (group g at bytes g*16 .. g*16+15; lo=2i, hi=2i+1)
//   [64..67] : 4 UE8M0 power-of-2 scales (val = 2^(b - 127), b=0 -> 0.0)
//   [68..79] : 12 zero pad bytes
// Matches bh_gsq::unpack_index_fp4p_row128_f32 / _bf16 bit-for-bit!
// -----------------------------------------------------------------------------
static inline void quantize_ik_fp4p_row128(const float *__restrict__ src128,
                                           uint8_t *__restrict__ dst80) noexcept {
    uint8_t *scales = dst80 + 64u;
    std::memset(dst80 + 68u, 0, 12u);
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    for (uint32_t g = 0u; g < 4u; ++g) {
        const __m512 vx0 = _mm512_loadu_ps(src128 + g * 32u + 0u);
        const __m512 vx1 = _mm512_loadu_ps(src128 + g * 32u + 16u);
        const __m512 vmax = _mm512_max_ps(_mm512_and_ps(vx0, vabs_mask), _mm512_and_ps(vx1, vabs_mask));
        const float amax = _mm512_reduce_max_ps(vmax);
        if (!(amax > 0.0f)) {
            scales[g] = 0u;
            std::memset(dst80 + g * 16u, 0, 16u);
            continue;
        }
        // OCP MXFP4 shared UE8M0 exponent: floor(log2(amax)) - 2, clamped to [1, 240]
        // (<= 240 guarantees 16384.0f * 2^(b-127) never overflows FP32 in bh_gsq unpack).
        const int raw_exp = int((std::bit_cast<uint32_t>(amax) >> 23) & 0xFFu) - 2;
        const uint8_t u8 = uint8_t(std::clamp(raw_exp, 1, 240));
        scales[g] = u8;
        const float sc = std::bit_cast<float>(uint32_t(u8) << 23);
        const float inv_sc = 1.0f / sc;
        detail::quantize_e2m1_16_avx512(vx0, inv_sc, dst80 + g * 16u + 0u);
        detail::quantize_e2m1_16_avx512(vx1, inv_sc, dst80 + g * 16u + 8u);
    }
#else
    for (uint32_t g = 0u; g < 4u; ++g) {
        const float *x = src128 + g * 32u;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 32u; ++i) amax = std::max(amax, std::fabs(x[i]));
        if (!(amax > 0.0f)) {
            scales[g] = 0u;
            std::memset(dst80 + g * 16u, 0, 16u);
            continue;
        }
        const int raw_exp = int((std::bit_cast<uint32_t>(amax) >> 23) & 0xFFu) - 2;
        const uint8_t u8 = uint8_t(std::clamp(raw_exp, 1, 240));
        scales[g] = u8;
        const float inv_sc = 1.0f / std::bit_cast<float>(uint32_t(u8) << 23);
        uint8_t *out = dst80 + g * 16u;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint8_t n0 = detail::quantize_e2m1_scalar(x[2u * i + 0u], inv_sc);
            const uint8_t n1 = detail::quantize_e2m1_scalar(x[2u * i + 1u], inv_sc);
            out[i] = uint8_t(n0 | (n1 << 4));
        }
    }
#endif
}

static inline void quantize_ik_fp4p_row128(const uint16_t *__restrict__ src128_bf16,
                                           uint8_t *__restrict__ dst80) noexcept {
    alignas(64) float tmp[kIdxDim];
    bf16_to_f32_avx512(src128_bf16, tmp, kIdxDim);
    quantize_ik_fp4p_row128(tmp, dst80);
}

// Fast AVX-512 unpack: 80 B kKvFp4p row -> 128 BF16 values (100% bit-exact with bh_gsq::unpack_index_fp4p_row128_bf16).
static inline void dequantize_ik_fp4p_row128_bf16(const uint8_t *__restrict__ src80,
                                                  uint16_t *__restrict__ dst128) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512 ve2m1 = _mm512_loadu_ps(detail::kIdxE2m1Div14);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    for (uint32_t g = 0u; g < 4u; ++g) {
        const float ks = 16384.0f * std::bit_cast<float>(uint32_t(src80[64u + g]) << 23);
        const __m512 vtbl_f32 = _mm512_mul_ps(ve2m1, _mm512_set1_ps(ks));
        const __m256i lut16 = _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(vtbl_f32), 16));

        const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src80 + g * 16u));
        const __m128i lo = _mm_and_si128(raw16, mask_0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_0f);
        const __m256i nib32 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(lo, hi)),
                                                      _mm_unpackhi_epi8(lo, hi), 1);
        const __m512i idx32 = _mm512_cvtepu8_epi16(nib32); // All 32 indices in [0..15] -> reads low 256b of lut
        const __m512i out32 = _mm512_permutexvar_epi16(idx32, _mm512_castsi256_si512(lut16));
        _mm512_storeu_si512(reinterpret_cast<__m512i *>(dst128 + g * 32u), out32);
    }
#else
    for (uint32_t g = 0u; g < 4u; ++g) {
        const float ks = 16384.0f * std::bit_cast<float>(uint32_t(src80[64u + g]) << 23);
        const uint8_t *pb = src80 + g * 16u;
        uint16_t *out = dst128 + g * 32u;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint8_t b = pb[i];
            out[2u * i + 0u] = uint16_t(std::bit_cast<uint32_t>(detail::kIdxE2m1Div14[b & 0x0Fu] * ks) >> 16);
            out[2u * i + 1u] = uint16_t(std::bit_cast<uint32_t>(detail::kIdxE2m1Div14[b >> 4] * ks) >> 16);
        }
    }
#endif
}

static inline void dequantize_ik_fp4p_row128_f32(const uint8_t *__restrict__ src80,
                                                 float *__restrict__ dst128) noexcept {
    alignas(64) uint16_t tmp[kIdxDim];
    dequantize_ik_fp4p_row128_bf16(src80, tmp);
    bf16_to_f32_avx512(tmp, dst128, kIdxDim);
}

// Score `n_keys` compressed kKvFp4p (80 B/row) index keys on Zen 5 AVX-512 against q_bf16[32][128] & w[32].
// Unpacks each 80 B row on the fly into 256 B L1D register/stack scratch (zero heap allocations).
static inline void index_score_fp4p_one_query_avx512(const uint16_t *q_bf16, const float *w,
                                                     const uint8_t *ik_fp4p, uint32_t n_keys,
                                                     const uint32_t *cand_blocks, uint32_t n_cand,
                                                     float *scores_out, uint32_t *row_ids_out, uint32_t &out_cnt) {
    if (cand_blocks == nullptr) {
        out_cnt = n_keys;
        #pragma omp parallel for schedule(static) if (n_keys >= 512u)
        for (uint32_t k = 0u; k < n_keys; ++k) {
            alignas(64) uint16_t kk[kIdxDim];
            dequantize_ik_fp4p_row128_bf16(ik_fp4p + size_t(k) * kKvFp4pRowBytes, kk);
            float s = 0.0f;
            for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                const float d = dot_bf16_128_avx512(q_bf16 + size_t(h) * kIdxDim, kk);
                if (d > 0.0f) s += d * w[h];
            }
            scores_out[k] = s;
            row_ids_out[k] = k;
        }
    } else {
        uint32_t cnt = 0u;
        for (uint32_t bi = 0u; bi < n_cand; ++bi) {
            const uint32_t r0 = cand_blocks[bi] * kCandBlock;
            for (uint32_t j = 0u; j < kCandBlock && r0 + j < n_keys; ++j) row_ids_out[cnt++] = r0 + j;
        }
        out_cnt = cnt;
        #pragma omp parallel for schedule(static) if (cnt >= 512u)
        for (uint32_t idx = 0u; idx < cnt; ++idx) {
            const uint32_t k = row_ids_out[idx];
            alignas(64) uint16_t kk[kIdxDim];
            dequantize_ik_fp4p_row128_bf16(ik_fp4p + size_t(k) * kKvFp4pRowBytes, kk);
            float s = 0.0f;
            for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                const float d = dot_bf16_128_avx512(q_bf16 + size_t(h) * kIdxDim, kk);
                if (d > 0.0f) s += d * w[h];
            }
            scores_out[idx] = s;
        }
    }
}

// -----------------------------------------------------------------------------
// L2-Tiled On-The-Fly Flash Sparse Attention on kKvFp4 (288 B/row) Compressed KV
// Signature mirrors cpu_simd.h::sparse_attn_bf16_batch_avx512 with ckv_fp4 (288 B/row).
//   - Fast path (ns <= 512, ntot <= 640): unpacks selected FP4 rows ONCE per thread-token into a
//     contiguous L2-hot BF16 buffer (<= 512 KiB, fits inside Zen 5's 1 MiB private L2), fusing
//     unpack with Q*K^T on the first group of a token and reusing L2-resident BF16 across
//     subsequent head groups of the same token and throughout the 16-ZMM P*V pass!
//   - Large-selection fallback (ns > 512 or ntot > 640): online FlashAttention BI=64 tiling
//     using a 64 KiB L2/L1-hot BF16 tile buffer.
// -----------------------------------------------------------------------------
static inline void sparse_attn_fp4_batch_avx512(const uint16_t *q_bf16_all, uint32_t T,
                                                const uint16_t *const *win_rows_ptrs, const uint32_t *n_win,
                                                uint32_t max_win_per_tok,
                                                const uint8_t *ckv_fp4, const uint32_t *sel_rows,
                                                const uint32_t *n_sel, uint32_t sel_stride,
                                                const float *sinks_64, const float *const *cs_per_tok,
                                                uint16_t *o_bf16_all,
                                                const uint8_t *const *ckv_fp4_per_tok = nullptr) {
    if (T == 0u) return;
    constexpr uint32_t kHg = 8u;
    constexpr uint32_t kGroups = kHeads / kHg; // 8 MQA groups of 8 heads
    constexpr uint32_t kFastMaxSel = kIdxTopK; // 512 selected FP4 rows -> 512 KiB L2-hot buffer
    constexpr uint32_t kFastMaxTot = kWindow + kIdxTopK + 16u;
    constexpr uint32_t kTileBI = 64u;          // BI=64 tile for large selections (> 512)
    const uint32_t total_jobs = T * kGroups;

    #pragma omp parallel
    {
        static thread_local detail::AlignedU16Scratch tl_ckv_scratch;
        uint16_t *const ckv_l2_buf = tl_ckv_scratch.ensure(size_t(kFastMaxSel) * kHeadDim);
        uint32_t cached_tok = UINT32_MAX;

        #pragma omp for schedule(static)
        for (uint32_t job = 0u; job < total_jobs; ++job) {
            const uint32_t t = job / kGroups;
            const uint32_t g = job % kGroups;
            const uint32_t h0 = g * kHg;
            const float *cs = cs_per_tok ? cs_per_tok[t] : nullptr;

            // 1. Copy 8 Q heads in BF16 (8 KiB L1D) + apply forward RoPE on last 64 dims
            alignas(64) uint16_t qb[kHg][kHeadDim];
            alignas(64) float qt[kRopeDim];
            for (uint32_t hh = 0u; hh < kHg; ++hh) {
                const uint16_t *src = q_bf16_all + (size_t(t) * kHeads + h0 + hh) * kHeadDim;
                std::memcpy(qb[hh], src, kHeadDim * sizeof(uint16_t));
                if (cs != nullptr) {
                    bf16_to_f32_avx512(src + (kHeadDim - kRopeDim), qt, kRopeDim);
                    for (uint32_t i = 0u; i < kRopeDim / 2u; ++i) {
                        const float a = qt[2u * i], b = qt[2u * i + 1u];
                        const float c = cs[2u * i], s = cs[2u * i + 1u];
                        qt[2u * i] = a * c - b * s;
                        qt[2u * i + 1u] = a * s + b * c;
                    }
                    f32_to_bf16_avx512(qt, qb[hh] + (kHeadDim - kRopeDim), kRopeDim);
                }
            }

            const uint8_t *const ckv_t = ckv_fp4_per_tok ? ckv_fp4_per_tok[t] : ckv_fp4;
            const uint32_t nw = n_win ? n_win[t] : 0u;
            const uint32_t ns = (n_sel && sel_rows && ckv_t) ? n_sel[t] : 0u;
            const uint32_t ntot = nw + ns;
            const uint16_t *const *wptrs = win_rows_ptrs ? (win_rows_ptrs + size_t(t) * max_win_per_tok) : nullptr;
            const uint32_t *srows = (sel_rows && ns > 0u) ? (sel_rows + size_t(t) * sel_stride) : nullptr;

            alignas(64) float acc[kHg][kHeadDim];

            if (ns <= kFastMaxSel && ntot <= kFastMaxTot) {
                // Fast L2-hot path: reuse unpacked BF16 buffer across groups of same token on this thread.
                const bool need_unpack = (ns > 0u) && (cached_tok != t);

                const uint16_t *kv_ptrs[kFastMaxTot];
                for (uint32_t i = 0u; i < nw; ++i) kv_ptrs[i] = wptrs[i];
                for (uint32_t i = 0u; i < ns; ++i) kv_ptrs[nw + i] = ckv_l2_buf + size_t(i) * kHeadDim;

                alignas(64) float sc[kHg][kFastMaxTot];
                float mx[kHg];
                for (uint32_t hh = 0u; hh < kHg; ++hh) mx[hh] = sinks_64 ? sinks_64[h0 + hh] : -1e30f;

                auto score_one_row = [&](const uint16_t *kr, uint32_t idx) noexcept {
#if defined(__AVX512BF16__) && defined(__AVX512F__)
                    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                    __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
                    __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
                    for (uint32_t d = 0u; d < kHeadDim; d += 32u) {
                        __m512bh vk = reinterpret_cast<__m512bh>(_mm512_loadu_si512(kr + d));
                        a0 = _mm512_dpbf16_ps(a0, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[0] + d)), vk);
                        a1 = _mm512_dpbf16_ps(a1, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[1] + d)), vk);
                        a2 = _mm512_dpbf16_ps(a2, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[2] + d)), vk);
                        a3 = _mm512_dpbf16_ps(a3, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[3] + d)), vk);
                        a4 = _mm512_dpbf16_ps(a4, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[4] + d)), vk);
                        a5 = _mm512_dpbf16_ps(a5, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[5] + d)), vk);
                        a6 = _mm512_dpbf16_ps(a6, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[6] + d)), vk);
                        a7 = _mm512_dpbf16_ps(a7, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[7] + d)), vk);
                    }
                    const float s0 = _mm512_reduce_add_ps(a0) * kAttnScale; sc[0][idx] = s0; if (s0 > mx[0]) mx[0] = s0;
                    const float s1 = _mm512_reduce_add_ps(a1) * kAttnScale; sc[1][idx] = s1; if (s1 > mx[1]) mx[1] = s1;
                    const float s2 = _mm512_reduce_add_ps(a2) * kAttnScale; sc[2][idx] = s2; if (s2 > mx[2]) mx[2] = s2;
                    const float s3 = _mm512_reduce_add_ps(a3) * kAttnScale; sc[3][idx] = s3; if (s3 > mx[3]) mx[3] = s3;
                    const float s4 = _mm512_reduce_add_ps(a4) * kAttnScale; sc[4][idx] = s4; if (s4 > mx[4]) mx[4] = s4;
                    const float s5 = _mm512_reduce_add_ps(a5) * kAttnScale; sc[5][idx] = s5; if (s5 > mx[5]) mx[5] = s5;
                    const float s6 = _mm512_reduce_add_ps(a6) * kAttnScale; sc[6][idx] = s6; if (s6 > mx[6]) mx[6] = s6;
                    const float s7 = _mm512_reduce_add_ps(a7) * kAttnScale; sc[7][idx] = s7; if (s7 > mx[7]) mx[7] = s7;
#else
                    for (uint32_t hh = 0u; hh < kHg; ++hh) {
                        const float s = dot_bf16_512_avx512(qb[hh], kr) * kAttnScale;
                        sc[hh][idx] = s;
                        if (s > mx[hh]) mx[hh] = s;
                    }
#endif
                };

                // 2a. Window rows Q*K^T
                for (uint32_t i = 0u; i < nw; ++i) {
                    if (i + 2u < nw) _mm_prefetch(reinterpret_cast<const char *>(wptrs[i + 2u]), _MM_HINT_T0);
                    score_one_row(wptrs[i], i);
                }

                // 2b. Compressed FP4 rows: fuse LUT unpack into L2 buffer + L1-hot Q*K^T!
                if (need_unpack) {
                    for (uint32_t i = 0u; i < ns; ++i) {
                        if (i + 2u < ns) {
                            _mm_prefetch(reinterpret_cast<const char *>(ckv_t + size_t(srows[i + 2u]) * kKvFp4RowBytes),
                                         _MM_HINT_T0);
                        }
                        uint16_t *dst_row = ckv_l2_buf + size_t(i) * kHeadDim;
                        dequantize_ckv_fp4_row512_bf16(ckv_t + size_t(srows[i]) * kKvFp4RowBytes, dst_row);
                        score_one_row(dst_row, nw + i);
                    }
                    cached_tok = t;
                } else {
                    for (uint32_t i = 0u; i < ns; ++i) {
                        if (i + 2u < ns) {
                            _mm_prefetch(reinterpret_cast<const char *>(ckv_l2_buf + size_t(i + 2u) * kHeadDim),
                                         _MM_HINT_T0);
                        }
                        score_one_row(ckv_l2_buf + size_t(i) * kHeadDim, nw + i);
                    }
                }

                // 3. Vectorized AVX-512 Softmax probabilities (with sink denominator)
                alignas(64) float pw[kHg][kFastMaxTot];
                for (uint32_t hh = 0u; hh < kHg; ++hh) {
                    const float m = mx[hh];
                    float sum_e = 0.0f;
                    if (ntot > 0u) exp_sub_max_avx512(sc[hh], m, pw[hh], ntot, sum_e);
                    const float sink_e = sinks_64 ? std::exp(sinks_64[h0 + hh] - m) : 0.0f;
                    const float den = sum_e + sink_e;
                    const float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
                    uint32_t i = 0u;
#if defined(__AVX512F__)
                    const __m512 vinv = _mm512_set1_ps(inv);
                    for (; i + 16u <= ntot; i += 16u) {
                        _mm512_storeu_ps(pw[hh] + i, _mm512_mul_ps(_mm512_loadu_ps(pw[hh] + i), vinv));
                    }
#endif
                    for (; i < ntot; ++i) pw[hh][i] *= inv;
                }

                // 4. MQA-Shared P*V (16-ZMM register-blocked d+=32 outer loop directly from L2-hot buffer!)
#if defined(__AVX512F__)
                for (uint32_t d = 0u; d < kHeadDim; d += 32u) {
                    __m512 z0 = _mm512_setzero_ps(), z1 = _mm512_setzero_ps();
                    __m512 z2 = _mm512_setzero_ps(), z3 = _mm512_setzero_ps();
                    __m512 z4 = _mm512_setzero_ps(), z5 = _mm512_setzero_ps();
                    __m512 z6 = _mm512_setzero_ps(), z7 = _mm512_setzero_ps();
                    __m512 w0 = _mm512_setzero_ps(), w1 = _mm512_setzero_ps();
                    __m512 w2 = _mm512_setzero_ps(), w3 = _mm512_setzero_ps();
                    __m512 w4 = _mm512_setzero_ps(), w5 = _mm512_setzero_ps();
                    __m512 w6 = _mm512_setzero_ps(), w7 = _mm512_setzero_ps();
                    for (uint32_t i = 0u; i < ntot; ++i) {
                        const uint16_t *kr = kv_ptrs[i] + d;
                        if (i + 2u < ntot) _mm_prefetch(reinterpret_cast<const char *>(kv_ptrs[i + 2u] + d), _MM_HINT_T0);
                        const __m512 vka = _mm512_castsi512_ps(_mm512_slli_epi32(
                            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kr))), 16));
                        const __m512 vkb = _mm512_castsi512_ps(_mm512_slli_epi32(
                            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kr + 16u))), 16));
                        const __m512 p0 = _mm512_set1_ps(pw[0][i]), p1 = _mm512_set1_ps(pw[1][i]);
                        const __m512 p2 = _mm512_set1_ps(pw[2][i]), p3 = _mm512_set1_ps(pw[3][i]);
                        const __m512 p4 = _mm512_set1_ps(pw[4][i]), p5 = _mm512_set1_ps(pw[5][i]);
                        const __m512 p6 = _mm512_set1_ps(pw[6][i]), p7 = _mm512_set1_ps(pw[7][i]);
                        z0 = _mm512_fmadd_ps(p0, vka, z0); w0 = _mm512_fmadd_ps(p0, vkb, w0);
                        z1 = _mm512_fmadd_ps(p1, vka, z1); w1 = _mm512_fmadd_ps(p1, vkb, w1);
                        z2 = _mm512_fmadd_ps(p2, vka, z2); w2 = _mm512_fmadd_ps(p2, vkb, w2);
                        z3 = _mm512_fmadd_ps(p3, vka, z3); w3 = _mm512_fmadd_ps(p3, vkb, w3);
                        z4 = _mm512_fmadd_ps(p4, vka, z4); w4 = _mm512_fmadd_ps(p4, vkb, w4);
                        z5 = _mm512_fmadd_ps(p5, vka, z5); w5 = _mm512_fmadd_ps(p5, vkb, w5);
                        z6 = _mm512_fmadd_ps(p6, vka, z6); w6 = _mm512_fmadd_ps(p6, vkb, w6);
                        z7 = _mm512_fmadd_ps(p7, vka, z7); w7 = _mm512_fmadd_ps(p7, vkb, w7);
                    }
                    _mm512_store_ps(acc[0] + d, z0); _mm512_store_ps(acc[0] + d + 16u, w0);
                    _mm512_store_ps(acc[1] + d, z1); _mm512_store_ps(acc[1] + d + 16u, w1);
                    _mm512_store_ps(acc[2] + d, z2); _mm512_store_ps(acc[2] + d + 16u, w2);
                    _mm512_store_ps(acc[3] + d, z3); _mm512_store_ps(acc[3] + d + 16u, w3);
                    _mm512_store_ps(acc[4] + d, z4); _mm512_store_ps(acc[4] + d + 16u, w4);
                    _mm512_store_ps(acc[5] + d, z5); _mm512_store_ps(acc[5] + d + 16u, w5);
                    _mm512_store_ps(acc[6] + d, z6); _mm512_store_ps(acc[6] + d + 16u, w6);
                    _mm512_store_ps(acc[7] + d, z7); _mm512_store_ps(acc[7] + d + 16u, w7);
                }
#else
                std::memset(acc, 0, sizeof(acc));
                for (uint32_t i = 0u; i < ntot; ++i) {
                    for (uint32_t hh = 0u; hh < kHg; ++hh) fmadd_bf16_512_avx512(acc[hh], kv_ptrs[i], pw[hh][i]);
                }
#endif
            } else {
                // Online FlashAttention BI=64 tiled path for large selections (e.g. top-2048).
                cached_tok = UINT32_MAX; // Reuses ckv_l2_buf[0..64*512) as 64 KiB tile
                std::memset(acc, 0, sizeof(acc));
                float mx[kHg], den[kHg];
                for (uint32_t hh = 0u; hh < kHg; ++hh) {
                    mx[hh] = sinks_64 ? sinks_64[h0 + hh] : -1e30f;
                    den[hh] = sinks_64 ? 1.0f : 0.0f; // exp(sink - sink) = 1.0
                }
                const uint16_t *tile_ptrs[kTileBI];
                alignas(64) float sc[kHg][kTileBI];
                alignas(64) float pw[kHg][kTileBI];

                for (uint32_t b0 = 0u; b0 < ntot; b0 += kTileBI) {
                    const uint32_t bn = std::min(kTileBI, ntot - b0);
                    float tile_mx[kHg];
                    for (uint32_t hh = 0u; hh < kHg; ++hh) tile_mx[hh] = mx[hh];

                    for (uint32_t j = 0u; j < bn; ++j) {
                        const uint32_t pos = b0 + j;
                        const uint16_t *kr = nullptr;
                        if (pos < nw) {
                            kr = wptrs[pos];
                        } else {
                            uint16_t *dst_row = ckv_l2_buf + size_t(j) * kHeadDim;
                            dequantize_ckv_fp4_row512_bf16(ckv_t + size_t(srows[pos - nw]) * kKvFp4RowBytes, dst_row);
                            kr = dst_row;
                        }
                        tile_ptrs[j] = kr;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
                        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                        __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
                        __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
                        for (uint32_t d = 0u; d < kHeadDim; d += 32u) {
                            __m512bh vk = reinterpret_cast<__m512bh>(_mm512_loadu_si512(kr + d));
                            a0 = _mm512_dpbf16_ps(a0, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[0] + d)), vk);
                            a1 = _mm512_dpbf16_ps(a1, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[1] + d)), vk);
                            a2 = _mm512_dpbf16_ps(a2, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[2] + d)), vk);
                            a3 = _mm512_dpbf16_ps(a3, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[3] + d)), vk);
                            a4 = _mm512_dpbf16_ps(a4, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[4] + d)), vk);
                            a5 = _mm512_dpbf16_ps(a5, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[5] + d)), vk);
                            a6 = _mm512_dpbf16_ps(a6, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[6] + d)), vk);
                            a7 = _mm512_dpbf16_ps(a7, reinterpret_cast<__m512bh>(_mm512_load_si512(qb[7] + d)), vk);
                        }
                        const float s0 = _mm512_reduce_add_ps(a0) * kAttnScale; sc[0][j] = s0; if (s0 > tile_mx[0]) tile_mx[0] = s0;
                        const float s1 = _mm512_reduce_add_ps(a1) * kAttnScale; sc[1][j] = s1; if (s1 > tile_mx[1]) tile_mx[1] = s1;
                        const float s2 = _mm512_reduce_add_ps(a2) * kAttnScale; sc[2][j] = s2; if (s2 > tile_mx[2]) tile_mx[2] = s2;
                        const float s3 = _mm512_reduce_add_ps(a3) * kAttnScale; sc[3][j] = s3; if (s3 > tile_mx[3]) tile_mx[3] = s3;
                        const float s4 = _mm512_reduce_add_ps(a4) * kAttnScale; sc[4][j] = s4; if (s4 > tile_mx[4]) tile_mx[4] = s4;
                        const float s5 = _mm512_reduce_add_ps(a5) * kAttnScale; sc[5][j] = s5; if (s5 > tile_mx[5]) tile_mx[5] = s5;
                        const float s6 = _mm512_reduce_add_ps(a6) * kAttnScale; sc[6][j] = s6; if (s6 > tile_mx[6]) tile_mx[6] = s6;
                        const float s7 = _mm512_reduce_add_ps(a7) * kAttnScale; sc[7][j] = s7; if (s7 > tile_mx[7]) tile_mx[7] = s7;
#else
                        for (uint32_t hh = 0u; hh < kHg; ++hh) {
                            const float s = dot_bf16_512_avx512(qb[hh], kr) * kAttnScale;
                            sc[hh][j] = s;
                            if (s > tile_mx[hh]) tile_mx[hh] = s;
                        }
#endif
                    }

                    float alpha[kHg];
                    for (uint32_t hh = 0u; hh < kHg; ++hh) {
                        alpha[hh] = (tile_mx[hh] > mx[hh]) ? std::exp(mx[hh] - tile_mx[hh]) : 1.0f;
                        mx[hh] = tile_mx[hh];
                        float sum_e = 0.0f;
                        exp_sub_max_avx512(sc[hh], mx[hh], pw[hh], bn, sum_e);
                        den[hh] = den[hh] * alpha[hh] + sum_e;
                    }

#if defined(__AVX512F__)
                    for (uint32_t d = 0u; d < kHeadDim; d += 32u) {
                        __m512 z0 = _mm512_mul_ps(_mm512_load_ps(acc[0] + d), _mm512_set1_ps(alpha[0]));
                        __m512 w0 = _mm512_mul_ps(_mm512_load_ps(acc[0] + d + 16u), _mm512_set1_ps(alpha[0]));
                        __m512 z1 = _mm512_mul_ps(_mm512_load_ps(acc[1] + d), _mm512_set1_ps(alpha[1]));
                        __m512 w1 = _mm512_mul_ps(_mm512_load_ps(acc[1] + d + 16u), _mm512_set1_ps(alpha[1]));
                        __m512 z2 = _mm512_mul_ps(_mm512_load_ps(acc[2] + d), _mm512_set1_ps(alpha[2]));
                        __m512 w2 = _mm512_mul_ps(_mm512_load_ps(acc[2] + d + 16u), _mm512_set1_ps(alpha[2]));
                        __m512 z3 = _mm512_mul_ps(_mm512_load_ps(acc[3] + d), _mm512_set1_ps(alpha[3]));
                        __m512 w3 = _mm512_mul_ps(_mm512_load_ps(acc[3] + d + 16u), _mm512_set1_ps(alpha[3]));
                        __m512 z4 = _mm512_mul_ps(_mm512_load_ps(acc[4] + d), _mm512_set1_ps(alpha[4]));
                        __m512 w4 = _mm512_mul_ps(_mm512_load_ps(acc[4] + d + 16u), _mm512_set1_ps(alpha[4]));
                        __m512 z5 = _mm512_mul_ps(_mm512_load_ps(acc[5] + d), _mm512_set1_ps(alpha[5]));
                        __m512 w5 = _mm512_mul_ps(_mm512_load_ps(acc[5] + d + 16u), _mm512_set1_ps(alpha[5]));
                        __m512 z6 = _mm512_mul_ps(_mm512_load_ps(acc[6] + d), _mm512_set1_ps(alpha[6]));
                        __m512 w6 = _mm512_mul_ps(_mm512_load_ps(acc[6] + d + 16u), _mm512_set1_ps(alpha[6]));
                        __m512 z7 = _mm512_mul_ps(_mm512_load_ps(acc[7] + d), _mm512_set1_ps(alpha[7]));
                        __m512 w7 = _mm512_mul_ps(_mm512_load_ps(acc[7] + d + 16u), _mm512_set1_ps(alpha[7]));
                        for (uint32_t j = 0u; j < bn; ++j) {
                            const uint16_t *kr = tile_ptrs[j] + d;
                            const __m512 vka = _mm512_castsi512_ps(_mm512_slli_epi32(
                                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kr))), 16));
                            const __m512 vkb = _mm512_castsi512_ps(_mm512_slli_epi32(
                                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kr + 16u))), 16));
                            z0 = _mm512_fmadd_ps(_mm512_set1_ps(pw[0][j]), vka, z0); w0 = _mm512_fmadd_ps(_mm512_set1_ps(pw[0][j]), vkb, w0);
                            z1 = _mm512_fmadd_ps(_mm512_set1_ps(pw[1][j]), vka, z1); w1 = _mm512_fmadd_ps(_mm512_set1_ps(pw[1][j]), vkb, w1);
                            z2 = _mm512_fmadd_ps(_mm512_set1_ps(pw[2][j]), vka, z2); w2 = _mm512_fmadd_ps(_mm512_set1_ps(pw[2][j]), vkb, w2);
                            z3 = _mm512_fmadd_ps(_mm512_set1_ps(pw[3][j]), vka, z3); w3 = _mm512_fmadd_ps(_mm512_set1_ps(pw[3][j]), vkb, w3);
                            z4 = _mm512_fmadd_ps(_mm512_set1_ps(pw[4][j]), vka, z4); w4 = _mm512_fmadd_ps(_mm512_set1_ps(pw[4][j]), vkb, w4);
                            z5 = _mm512_fmadd_ps(_mm512_set1_ps(pw[5][j]), vka, z5); w5 = _mm512_fmadd_ps(_mm512_set1_ps(pw[5][j]), vkb, w5);
                            z6 = _mm512_fmadd_ps(_mm512_set1_ps(pw[6][j]), vka, z6); w6 = _mm512_fmadd_ps(_mm512_set1_ps(pw[6][j]), vkb, w6);
                            z7 = _mm512_fmadd_ps(_mm512_set1_ps(pw[7][j]), vka, z7); w7 = _mm512_fmadd_ps(_mm512_set1_ps(pw[7][j]), vkb, w7);
                        }
                        _mm512_store_ps(acc[0] + d, z0); _mm512_store_ps(acc[0] + d + 16u, w0);
                        _mm512_store_ps(acc[1] + d, z1); _mm512_store_ps(acc[1] + d + 16u, w1);
                        _mm512_store_ps(acc[2] + d, z2); _mm512_store_ps(acc[2] + d + 16u, w2);
                        _mm512_store_ps(acc[3] + d, z3); _mm512_store_ps(acc[3] + d + 16u, w3);
                        _mm512_store_ps(acc[4] + d, z4); _mm512_store_ps(acc[4] + d + 16u, w4);
                        _mm512_store_ps(acc[5] + d, z5); _mm512_store_ps(acc[5] + d + 16u, w5);
                        _mm512_store_ps(acc[6] + d, z6); _mm512_store_ps(acc[6] + d + 16u, w6);
                        _mm512_store_ps(acc[7] + d, z7); _mm512_store_ps(acc[7] + d + 16u, w7);
                    }
#else
                    for (uint32_t hh = 0u; hh < kHg; ++hh) {
                        scale_f32_512_avx512(acc[hh], alpha[hh]);
                        for (uint32_t j = 0u; j < bn; ++j) fmadd_bf16_512_avx512(acc[hh], tile_ptrs[j], pw[hh][j]);
                    }
#endif
                }
                for (uint32_t hh = 0u; hh < kHg; ++hh) {
                    const float inv = (den[hh] > 0.0f) ? (1.0f / den[hh]) : 0.0f;
                    scale_f32_512_avx512(acc[hh], inv);
                }
            }

            // 5. Inverse RoPE + store BF16 output
            for (uint32_t hh = 0u; hh < kHg; ++hh) {
                if (cs != nullptr) rope_tail_inplace(acc[hh], kHeadDim, cs, true);
                f32_to_bf16_avx512(acc[hh], o_bf16_all + (size_t(t) * kHeads + h0 + hh) * kHeadDim, kHeadDim);
            }
        }
    }
}

} // namespace moduqb2
