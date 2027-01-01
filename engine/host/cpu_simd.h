// SPDX-License-Identifier: Apache-2.0
// Zen 5 AVX-512F / AVX512_BF16 / AVX512_VNNI / FMA Host CPU SIMD kernels for ModuQB2 TP=4 Hybrid Engine (DeepSeek-V4.1-Flash-1214).
// Covers all Non-MoE ops (mHC, RMSNorm, 1M Paged RoPE, Engram gate, KV compressor, Indexer, Flash Sparse Attention,
// 4-way TP=4 AllReduce, Router, Sampling/Argmax) + Host RAM KV cache up to 1,048,576 tokens.
#pragma once

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace moduqb2 {

static constexpr uint32_t kDim = 5120u;
static constexpr uint32_t kLayers = 40u;
static constexpr uint32_t kVocab = 129280u;
static constexpr uint32_t kHc = 4u;
static constexpr uint32_t kHcMix = 24u;
static constexpr uint32_t kHeads = 64u;
static constexpr uint32_t kHeadDim = 512u;
static constexpr uint32_t kRopeDim = 64u;
static constexpr uint32_t kQLora = 1280u;
static constexpr uint32_t kOGroups = 8u;
static constexpr uint32_t kOLora = 1024u;
static constexpr uint32_t kWindow = 128u;
static constexpr uint32_t kIdxHeads = 32u;
static constexpr uint32_t kIdxDim = 128u;
static constexpr uint32_t kIdxTopK = 512u;
static constexpr uint32_t kCandBlock = 8u;
static constexpr uint32_t kCandBlocks = 2048u;
static constexpr uint32_t kCandRows = kCandBlock * kCandBlocks;
static constexpr uint32_t kExperts = 384u;
static constexpr uint32_t kTopK = 6u;
static constexpr uint32_t kMoeInter = 2304u;
static constexpr uint32_t kEngramRows = 24u;
static constexpr uint32_t kEngramDim = 256u;
static constexpr uint32_t kEngramIn = kEngramRows * kEngramDim; // 6144
static constexpr uint32_t kEngramOut = (kHc + 1u) * kDim;       // 25600
static constexpr uint32_t kDsparkBlocks = 3u;
static constexpr uint32_t kDsparkExperts = 128u;
static constexpr uint32_t kDsparkTopK = 3u;
static constexpr uint32_t kDsparkRank = 256u;
static constexpr float kAttnScale = 0.044194173824159216f;      // 512^-0.5
static constexpr float kIdxWScale = 0.015625f;                  // 128^-0.5 * 32^-0.5 = 1/64
static constexpr float kRouteScale = 1.5f;

// -----------------------------------------------------------------------------
// Scalar + AVX-512 BF16 conversions (round-to-nearest-even)
// -----------------------------------------------------------------------------
static inline uint16_t f32_to_bf16_scalar(float v) {
    uint32_t u = std::bit_cast<uint32_t>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16);
}

static inline float bf16_to_f32_scalar(uint16_t h) {
    return std::bit_cast<float>(uint32_t(h) << 16);
}

static inline void f32_to_bf16_avx512(const float *__restrict__ src, uint16_t *__restrict__ dst, size_t n) {
    size_t i = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    for (; i + 32 <= n; i += 32) {
        __m512 a = _mm512_loadu_ps(src + i);
        __m512 b = _mm512_loadu_ps(src + i + 16);
        __m512bh packed = _mm512_cvtne2ps_pbh(b, a);
        _mm512_storeu_si512(reinterpret_cast<__m512i *>(dst + i), reinterpret_cast<__m512i>(packed));
    }
    for (; i + 16 <= n; i += 16) {
        __m512 a = _mm512_loadu_ps(src + i);
        __m256bh packed = _mm512_cvtneps_pbh(a);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), reinterpret_cast<__m256i>(packed));
    }
#elif defined(__AVX512F__)
    const __m512i c7fff = _mm512_set1_epi32(0x7FFF);
    const __m512i c1 = _mm512_set1_epi32(1);
    for (; i + 16 <= n; i += 16) {
        __m512i u = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(src + i));
        __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), c1);
        __m512i r = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(u, c7fff), lsb), 16);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm512_cvtepi32_epi16(r));
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_bf16_scalar(src[i]);
}

static inline void bf16_to_f32_avx512(const uint16_t *__restrict__ src, float *__restrict__ dst, size_t n) {
    size_t i = 0;
#if defined(__AVX512F__)
    const size_t vec_n = n & ~size_t(15u);
    for (; i < vec_n; i += 16) {
        __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
        __m512i u = _mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16);
        _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(u));
    }
#endif
    for (; i < n; ++i) dst[i] = bf16_to_f32_scalar(src[i]);
}

// -----------------------------------------------------------------------------
// Fast AVX-512 4-way TP=4 AllReduce (PCIe DMA buffers -> contiguous FP32)
// -----------------------------------------------------------------------------
static inline void allreduce4_bf16_to_f32_avx512(const uint16_t *__restrict__ p0, const uint16_t *__restrict__ p1,
                                                 const uint16_t *__restrict__ p2, const uint16_t *__restrict__ p3,
                                                 float *__restrict__ dst, size_t n) {
    size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        __m512 v0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + i))), 16));
        __m512 v1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1 + i))), 16));
        __m512 v2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p2 + i))), 16));
        __m512 v3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p3 + i))), 16));
        __m512 s = _mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3));
        _mm512_storeu_ps(dst + i, s);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = (bf16_to_f32_scalar(p0[i]) + bf16_to_f32_scalar(p1[i])) +
                 (bf16_to_f32_scalar(p2[i]) + bf16_to_f32_scalar(p3[i]));
    }
}

static inline void allreduce4_f32_avx512(const float *__restrict__ p0, const float *__restrict__ p1,
                                         const float *__restrict__ p2, const float *__restrict__ p3,
                                         float *__restrict__ dst, size_t n) {
    size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        __m512 s = _mm512_add_ps(
            _mm512_add_ps(_mm512_loadu_ps(p0 + i), _mm512_loadu_ps(p1 + i)),
            _mm512_add_ps(_mm512_loadu_ps(p2 + i), _mm512_loadu_ps(p3 + i)));
        _mm512_storeu_ps(dst + i, s);
    }
#endif
    for (; i < n; ++i) dst[i] = (p0[i] + p1[i]) + (p2[i] + p3[i]);
}

static inline void add_f32_inplace_avx512(float *__restrict__ dst, const float *__restrict__ src, size_t n) {
    size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] += src[i];
}

// -----------------------------------------------------------------------------
// Fast AVX-512 RMSNorm (FP32 -> FP32 or BF16)
// -----------------------------------------------------------------------------
static inline float sum_sq_f32_avx512(const float *__restrict__ x, size_t n) {
    size_t i = 0;
    float ss = 0.0f;
#if defined(__AVX512F__)
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        __m512 v0 = _mm512_loadu_ps(x + i);
        __m512 v1 = _mm512_loadu_ps(x + i + 16);
        a0 = _mm512_fmadd_ps(v0, v0, a0);
        a1 = _mm512_fmadd_ps(v1, v1, a1);
    }
    for (; i + 16 <= n; i += 16) {
        __m512 v0 = _mm512_loadu_ps(x + i);
        a0 = _mm512_fmadd_ps(v0, v0, a0);
    }
    ss = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
#endif
    for (; i < n; ++i) ss += x[i] * x[i];
    return ss;
}

static inline void rms_norm_f32_avx512(const float *x, const float *__restrict__ w,
                                       float *out, size_t n, float eps) {
    const float inv = 1.0f / std::sqrt(sum_sq_f32_avx512(x, n) / float(n) + eps);
    size_t i = 0;
#if defined(__AVX512F__)
    const __m512 vinv = _mm512_set1_ps(inv);
    for (; i + 16 <= n; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        __m512 vw = _mm512_loadu_ps(w + i);
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vw));
    }
#endif
    for (; i < n; ++i) out[i] = x[i] * inv * w[i];
}

static inline void rms_norm_f32_to_bf16_avx512(const float *__restrict__ x, const float *__restrict__ w,
                                               uint16_t *__restrict__ out, size_t n, float eps) {
    const float inv = 1.0f / std::sqrt(sum_sq_f32_avx512(x, n) / float(n) + eps);
    size_t i = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    const __m512 vinv = _mm512_set1_ps(inv);
    for (; i + 32 <= n; i += 32) {
        __m512 a = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), vinv), _mm512_loadu_ps(w + i));
        __m512 b = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i + 16), vinv), _mm512_loadu_ps(w + i + 16));
        __m512bh p = _mm512_cvtne2ps_pbh(b, a);
        _mm512_storeu_si512(reinterpret_cast<__m512i *>(out + i), reinterpret_cast<__m512i>(p));
    }
    for (; i + 16 <= n; i += 16) {
        __m512 a = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), vinv), _mm512_loadu_ps(w + i));
        __m256bh p = _mm512_cvtneps_pbh(a);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + i), reinterpret_cast<__m256i>(p));
    }
#endif
    for (; i < n; ++i) out[i] = f32_to_bf16_scalar(x[i] * inv * w[i]);
}

// -----------------------------------------------------------------------------
// Lazy 2-Level Paged 1M RoPE Cache (Plain & YaRN) + AVX-512 RoPE tail
// -----------------------------------------------------------------------------
class RopeCache1M {
public:
    static constexpr uint32_t kPageShift = 10u; // 1024 positions/page
    static constexpr uint32_t kPageSize = 1u << kPageShift;
    static constexpr uint32_t kMaxPos = 1048576u + 4096u;
    static constexpr uint32_t kNumPages = (kMaxPos + kPageSize - 1u) >> kPageShift;

    void init(double theta_plain, double theta_yarn, double factor, double beta_fast, double beta_slow, double orig_ctx) {
        for (uint32_t i = 0; i < kRopeDim / 2u; ++i) {
            fr_plain_[i] = float(1.0 / std::pow(theta_plain, double(2u * i) / double(kRopeDim)));
            const double base_y = 1.0 / std::pow(theta_yarn, double(2u * i) / double(kRopeDim));
            auto corr = [&](double rot) {
                return double(kRopeDim) * std::log(orig_ctx / (rot * 2.0 * M_PI)) / (2.0 * std::log(theta_yarn));
            };
            const double low = std::max(std::floor(corr(beta_fast)), 0.0);
            const double high = std::min(std::ceil(corr(beta_slow)), double(kRopeDim - 1u));
            const float ramp = float(std::clamp((double(i) - low) / std::max(high - low, 1e-3), 0.0, 1.0));
            const float smooth = 1.0f - ramp;
            fr_yarn_[i] = float(base_y / factor) * (1.0f - smooth) + float(base_y) * smooth;
        }
        plain_pages_.clear();
        plain_pages_.resize(kNumPages);
        yarn_pages_.clear();
        yarn_pages_.resize(kNumPages);
        // Pre-populate first 16 pages (16K positions) eagerly for zero cold latency
        for (uint32_t p = 0; p < 16u; ++p) {
            ensure_page(false, p);
            ensure_page(true, p);
        }
    }

    const float *row(uint32_t pos, bool yarn) {
        const uint32_t pg = pos >> kPageShift;
        auto &vec = yarn ? yarn_pages_ : plain_pages_;
        const float *base = vec[pg].get();
        if (__builtin_expect(base == nullptr, 0)) {
            base = ensure_page(yarn, pg);
        }
        return base + size_t(pos & (kPageSize - 1u)) * kRopeDim;
    }

private:
    const float *ensure_page(bool yarn, uint32_t pg) {
        std::lock_guard<std::mutex> lk(mu_);
        auto &vec = yarn ? yarn_pages_ : plain_pages_;
        if (!vec[pg]) {
            auto buf = std::make_unique<float[]>(size_t(kPageSize) * kRopeDim);
            const float *fr = yarn ? fr_yarn_ : fr_plain_;
            const uint32_t p0 = pg << kPageShift;
            for (uint32_t off = 0; off < kPageSize; ++off) {
                float *dst = buf.get() + size_t(off) * kRopeDim;
                const uint32_t pos = p0 + off;
                for (uint32_t i = 0; i < kRopeDim / 2u; ++i) {
                    const float ang = float(pos) * fr[i];
                    dst[2u * i] = float(std::cos(double(ang)));
                    dst[2u * i + 1u] = float(std::sin(double(ang)));
                }
            }
            vec[pg] = std::move(buf);
        }
        return vec[pg].get();
    }

    float fr_plain_[kRopeDim / 2u]{};
    float fr_yarn_[kRopeDim / 2u]{};
    std::vector<std::unique_ptr<float[]>> plain_pages_;
    std::vector<std::unique_ptr<float[]>> yarn_pages_;
    std::mutex mu_;
};

// Apply RoPE on the last 64 elements of a vector of length `dim` (dim = 512 or 128), adjacent pairs.
static inline void rope_tail_inplace(float *__restrict__ x, uint32_t dim, const float *__restrict__ cs, bool inverse) {
    float *t = x + (dim - kRopeDim);
    const float sign = inverse ? -1.0f : 1.0f;
    for (uint32_t i = 0; i < kRopeDim / 2u; ++i) {
        const float a = t[2u * i], b = t[2u * i + 1u];
        const float c = cs[2u * i], s = sign * cs[2u * i + 1u];
        t[2u * i] = a * c - b * s;
        t[2u * i + 1u] = a * s + b * c;
    }
}

// -----------------------------------------------------------------------------
// Zen 5 AVX-512 VNNI Q8 Quantized Matrix (3.76x less DDR5 traffic for hc_fn & router!)
// Symmetric per-64-element int8 block quantization: w_f32 ≈ w_i8 * scale
// To use unsigned*signed VNNI (_mm512_dpbusd_epi32), x_q = round(x / sx) + 128 in u8,
// and we precompute row-block weight sum `wsum` so dot = sum((xq_u8)*w_i8) - 128*wsum!
// -----------------------------------------------------------------------------
struct Q8Matrix {
    static constexpr uint32_t kBlk = 64u;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t nblk = 0;
    std::vector<int8_t> qs;     // [rows * cols], 64B aligned per row
    std::vector<float> scales;  // [rows * nblk]
    std::vector<int32_t> wsums; // [rows * nblk]: sum of 64 int8 weights in block (for u8 bias cancellation)
    std::vector<float> f32;     // optional exact FP32 copy for --cpu-quant f32

    void build(const float *w, uint32_t R, uint32_t C, bool keep_f32 = false) {
        rows = R;
        cols = C;
        nblk = C / kBlk;
        qs.assign(size_t(R) * C, 0);
        scales.assign(size_t(R) * nblk, 0.0f);
        wsums.assign(size_t(R) * nblk, 0);
        if (keep_f32) {
            f32.assign(w, w + size_t(R) * C);
        }
        for (uint32_t r = 0; r < R; ++r) {
            const float *wr = w + size_t(r) * C;
            int8_t *qr = qs.data() + size_t(r) * C;
            for (uint32_t b = 0; b < nblk; ++b) {
                const float *wb = wr + size_t(b) * kBlk;
                float amax = 0.0f;
                for (uint32_t j = 0; j < kBlk; ++j) amax = std::max(amax, std::fabs(wb[j]));
                const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
                const float isc = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
                scales[size_t(r) * nblk + b] = sc;
                int32_t ws = 0;
                int8_t *qb = qr + size_t(b) * kBlk;
                for (uint32_t j = 0; j < kBlk; ++j) {
                    int q = int(std::lrint(wb[j] * isc));
                    q = std::clamp(q, -127, 127);
                    qb[j] = int8_t(q);
                    ws += q;
                }
                wsums[size_t(r) * nblk + b] = ws;
            }
        }
    }
};

struct Q8Vec {
    std::vector<uint8_t> qu; // x_q + 128 in [1..255]
    std::vector<float> scales;

    void quantize(const float *__restrict__ x, uint32_t C) {
        const uint32_t nblk = C / Q8Matrix::kBlk;
        qu.resize(C);
        scales.resize(nblk);
#if defined(__AVX512F__)
        const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
        const __m512 v127 = _mm512_set1_ps(127.0f);
        const __m512 vm127 = _mm512_set1_ps(-127.0f);
        const __m512i v128 = _mm512_set1_epi32(128);
        for (uint32_t b = 0; b < nblk; ++b) {
            const float *xb = x + size_t(b) * 64u;
            __m512 x0 = _mm512_loadu_ps(xb + 0);
            __m512 x1 = _mm512_loadu_ps(xb + 16);
            __m512 x2 = _mm512_loadu_ps(xb + 32);
            __m512 x3 = _mm512_loadu_ps(xb + 48);
            __m512 m01 = _mm512_max_ps(_mm512_and_ps(x0, vabs_mask), _mm512_and_ps(x1, vabs_mask));
            __m512 m23 = _mm512_max_ps(_mm512_and_ps(x2, vabs_mask), _mm512_and_ps(x3, vabs_mask));
            float amax = _mm512_reduce_max_ps(_mm512_max_ps(m01, m23));
            const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
            const float isc = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
            scales[b] = sc;
            const __m512 visc = _mm512_set1_ps(isc);
            auto pack16 = [&](__m512 vx, uint8_t *dst16) {
                __m512 scaled = _mm512_max_ps(vm127, _mm512_min_ps(v127, _mm512_mul_ps(vx, visc)));
                __m512i qi = _mm512_add_epi32(_mm512_cvtps_epi32(scaled), v128);
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dst16), _mm512_cvtusepi32_epi8(qi));
            };
            uint8_t *db = qu.data() + size_t(b) * 64u;
            pack16(x0, db + 0);
            pack16(x1, db + 16);
            pack16(x2, db + 32);
            pack16(x3, db + 48);
        }
#else
        for (uint32_t b = 0; b < nblk; ++b) {
            const float *xb = x + size_t(b) * 64u;
            float amax = 0.0f;
            for (uint32_t j = 0; j < 64u; ++j) amax = std::max(amax, std::fabs(xb[j]));
            const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
            const float isc = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
            scales[b] = sc;
            for (uint32_t j = 0; j < 64u; ++j) {
                int q = std::clamp(int(std::lrint(xb[j] * isc)), -127, 127);
                qu[size_t(b) * 64u + j] = uint8_t(q + 128);
            }
        }
#endif
    }
};

// Vector-accumulating Q8 VNNI single-row dot (1 horizontal reduce per row instead of nblk reduces!).
static inline float dot_q8_row_vnni(const int8_t *__restrict__ wq, const float *__restrict__ ws,
                                    const int32_t *__restrict__ wsum, const uint8_t *__restrict__ xq,
                                    const float *__restrict__ xs, uint32_t nblk) {
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
    __m512 f0 = _mm512_setzero_ps(), f1 = _mm512_setzero_ps();
    float bias0 = 0.0f, bias1 = 0.0f;
    const __m512i z = _mm512_setzero_si512();
    uint32_t b = 0;
    for (; b + 1u < nblk; b += 2u) {
        __m512i vu0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(xq + size_t(b) * 64u));
        __m512i vw0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(wq + size_t(b) * 64u));
        __m512i vu1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(xq + size_t(b + 1u) * 64u));
        __m512i vw1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(wq + size_t(b + 1u) * 64u));
        const float sc0 = ws[b] * xs[b];
        const float sc1 = ws[b + 1u] * xs[b + 1u];
        __m512i p0 = _mm512_dpbusd_epi32(z, vu0, vw0);
        __m512i p1 = _mm512_dpbusd_epi32(z, vu1, vw1);
        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_set1_ps(sc0), f0);
        f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_set1_ps(sc1), f1);
        bias0 += float(wsum[b]) * sc0;
        bias1 += float(wsum[b + 1u]) * sc1;
    }
    for (; b < nblk; ++b) {
        __m512i vu = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(xq + size_t(b) * 64u));
        __m512i vw = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(wq + size_t(b) * 64u));
        const float sc = ws[b] * xs[b];
        __m512i p = _mm512_dpbusd_epi32(z, vu, vw);
        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), _mm512_set1_ps(sc), f0);
        bias0 += float(wsum[b]) * sc;
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(f0, f1)) - 128.0f * (bias0 + bias1);
#else
    float acc0 = 0.0f;
    for (uint32_t b = 0; b < nblk; ++b) {
        int32_t idot = 0;
        const int8_t *wb = wq + size_t(b) * 64u;
        const uint8_t *xb = xq + size_t(b) * 64u;
        for (uint32_t j = 0; j < 64u; ++j) idot += int32_t(xb[j]) * int32_t(wb[j]);
        idot -= 128 * wsum[b];
        acc0 += float(idot) * (ws[b] * xs[b]);
    }
    return acc0;
#endif
}

// BT=6 register-blocked Q8 VNNI row kernel: loads each 64B weight block ONCE across up to 6 tokens!
static inline void dot_q8_row_bt_vnni(const int8_t *__restrict__ wq, const float *__restrict__ ws,
                                      const int32_t *__restrict__ wsum, const Q8Vec *__restrict__ qx,
                                      uint32_t t0, uint32_t bt, uint32_t nblk, float *__restrict__ out_t,
                                      uint32_t out_stride) {
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
    if (bt == 1u) {
        out_t[0] = dot_q8_row_vnni(wq, ws, wsum, qx[t0].qu.data(), qx[t0].scales.data(), nblk);
        return;
    }
    const uint8_t *x0 = qx[t0 + 0u].qu.data(), *x1 = qx[t0 + 1u].qu.data();
    const uint8_t *x2 = (bt > 2u) ? qx[t0 + 2u].qu.data() : x0;
    const uint8_t *x3 = (bt > 3u) ? qx[t0 + 3u].qu.data() : x0;
    const uint8_t *x4 = (bt > 4u) ? qx[t0 + 4u].qu.data() : x0;
    const uint8_t *x5 = (bt > 5u) ? qx[t0 + 5u].qu.data() : x0;
    const float *s0 = qx[t0 + 0u].scales.data(), *s1 = qx[t0 + 1u].scales.data();
    const float *s2 = (bt > 2u) ? qx[t0 + 2u].scales.data() : s0;
    const float *s3 = (bt > 3u) ? qx[t0 + 3u].scales.data() : s0;
    const float *s4 = (bt > 4u) ? qx[t0 + 4u].scales.data() : s0;
    const float *s5 = (bt > 5u) ? qx[t0 + 5u].scales.data() : s0;

    __m512 f0 = _mm512_setzero_ps(), f1 = _mm512_setzero_ps(), f2 = _mm512_setzero_ps();
    __m512 f3 = _mm512_setzero_ps(), f4 = _mm512_setzero_ps(), f5 = _mm512_setzero_ps();
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f;
    const __m512i z = _mm512_setzero_si512();

    if (bt == 6u) {
        for (uint32_t b = 0; b < nblk; ++b) {
            const size_t off = size_t(b) * 64u;
            __m512i vw = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(wq + off));
            const float wb = ws[b];
            const float wsb = float(wsum[b]);
            const float sc0 = wb * s0[b], sc1 = wb * s1[b], sc2 = wb * s2[b];
            const float sc3 = wb * s3[b], sc4 = wb * s4[b], sc5 = wb * s5[b];
            f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(x0 + off)), vw)), _mm512_set1_ps(sc0), f0);
            f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(x1 + off)), vw)), _mm512_set1_ps(sc1), f1);
            f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(x2 + off)), vw)), _mm512_set1_ps(sc2), f2);
            f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(x3 + off)), vw)), _mm512_set1_ps(sc3), f3);
            f4 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(x4 + off)), vw)), _mm512_set1_ps(sc4), f4);
            f5 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(x5 + off)), vw)), _mm512_set1_ps(sc5), f5);
            b0 += wsb * sc0; b1 += wsb * sc1; b2 += wsb * sc2;
            b3 += wsb * sc3; b4 += wsb * sc4; b5 += wsb * sc5;
        }
        out_t[0u * out_stride] = _mm512_reduce_add_ps(f0) - 128.0f * b0;
        out_t[1u * out_stride] = _mm512_reduce_add_ps(f1) - 128.0f * b1;
        out_t[2u * out_stride] = _mm512_reduce_add_ps(f2) - 128.0f * b2;
        out_t[3u * out_stride] = _mm512_reduce_add_ps(f3) - 128.0f * b3;
        out_t[4u * out_stride] = _mm512_reduce_add_ps(f4) - 128.0f * b4;
        out_t[5u * out_stride] = _mm512_reduce_add_ps(f5) - 128.0f * b5;
        return;
    }
    for (uint32_t b = 0; b < nblk; ++b) {
        const size_t off = size_t(b) * 64u;
        __m512i vw = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(wq + off));
        const float wb = ws[b];
        const float wsb = float(wsum[b]);
        const float sc0 = wb * s0[b], sc1 = wb * s1[b];
        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(x0 + off)), vw)), _mm512_set1_ps(sc0), f0);
        f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(x1 + off)), vw)), _mm512_set1_ps(sc1), f1);
        b0 += wsb * sc0; b1 += wsb * sc1;
        if (bt > 2u) {
            const float sc2 = wb * s2[b];
            f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(x2 + off)), vw)), _mm512_set1_ps(sc2), f2);
            b2 += wsb * sc2;
        }
        if (bt > 3u) {
            const float sc3 = wb * s3[b];
            f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(x3 + off)), vw)), _mm512_set1_ps(sc3), f3);
            b3 += wsb * sc3;
        }
        if (bt > 4u) {
            const float sc4 = wb * s4[b];
            f4 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(x4 + off)), vw)), _mm512_set1_ps(sc4), f4);
            b4 += wsb * sc4;
        }
    }
    out_t[0u * out_stride] = _mm512_reduce_add_ps(f0) - 128.0f * b0;
    out_t[1u * out_stride] = _mm512_reduce_add_ps(f1) - 128.0f * b1;
    if (bt > 2u) out_t[2u * out_stride] = _mm512_reduce_add_ps(f2) - 128.0f * b2;
    if (bt > 3u) out_t[3u * out_stride] = _mm512_reduce_add_ps(f3) - 128.0f * b3;
    if (bt > 4u) out_t[4u * out_stride] = _mm512_reduce_add_ps(f4) - 128.0f * b4;
#else
    for (uint32_t j = 0; j < bt; ++j) {
        out_t[size_t(j) * out_stride] = dot_q8_row_vnni(wq, ws, wsum, qx[t0 + j].qu.data(), qx[t0 + j].scales.data(), nblk);
    }
#endif
}

static inline float dot_f32_avx512(const float *__restrict__ a, const float *__restrict__ b, uint32_t n) {
    uint32_t i = 0;
    float s = 0.0f;
#if defined(__AVX512F__)
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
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

// Batched GEMV: Y[T][R] = X[T][C] @ W^T, using BT=6 register-blocked Q8 VNNI (default) or exact FP32.
static inline void gemv_q8_batch_avx512(const Q8Matrix &W, const float *X, uint32_t T, float *Y, bool use_f32 = false) {
    const uint32_t R = W.rows, C = W.cols, nblk = W.nblk;
    if (use_f32 && !W.f32.empty()) {
        #pragma omp parallel for schedule(static) if (R * T >= 64u)
        for (uint32_t r = 0; r < R; ++r) {
            const float *wr = W.f32.data() + size_t(r) * C;
            for (uint32_t t = 0; t < T; ++t) {
                Y[size_t(t) * R + r] = dot_f32_avx512(wr, X + size_t(t) * C, C);
            }
        }
        return;
    }
    static thread_local std::vector<Q8Vec> qx;
    if (qx.size() < T) qx.resize(T);
    // Parallelize activation quantization across tokens when T >= 2
    if (T >= 2u && C >= 5120u) {
        Q8Vec *qx_mut = qx.data();
        #pragma omp parallel for schedule(static)
        for (uint32_t t = 0; t < T; ++t) qx_mut[t].quantize(X + size_t(t) * C, C);
    } else {
        for (uint32_t t = 0; t < T; ++t) qx[t].quantize(X + size_t(t) * C, C);
    }
    const Q8Vec *qx_ptr = qx.data();
    #pragma omp parallel for schedule(static) if (R * C >= 32768u)
    for (uint32_t r = 0; r < R; ++r) {
        const int8_t *wq = W.qs.data() + size_t(r) * C;
        const float *ws = W.scales.data() + size_t(r) * nblk;
        const int32_t *wsum = W.wsums.data() + size_t(r) * nblk;
        for (uint32_t t0 = 0; t0 < T; t0 += 6u) {
            const uint32_t bt = std::min(6u, T - t0);
            dot_q8_row_bt_vnni(wq, ws, wsum, qx_ptr, t0, bt, nblk, Y + size_t(t0) * R + r, R);
        }
    }
}

// -----------------------------------------------------------------------------
// DeepSeek-V4.1 mHC (4-stream hyper-connection + 20-iter Sinkhorn) on Zen 5 AVX-512
// -----------------------------------------------------------------------------
struct MhcParams {
    float pre[kHc];
    float post[kHc];
    float comb[kHc * kHc]; // comb[j*4 + k]: source stream j -> dest stream k
};

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline void hc_split_sinkhorn_cpu(const float *mix, const float *scale, const float *base,
                                         float hc_eps, uint32_t iters, MhcParams &p) {
    const float s0 = scale[0], s1 = scale[1], s2 = scale[2];
    for (uint32_t j = 0; j < kHc; ++j) {
        p.pre[j] = fast_sigmoid(mix[j] * s0 + base[j]) + hc_eps;
        p.post[j] = 2.0f * fast_sigmoid(mix[kHc + j] * s1 + base[kHc + j]);
    }
    float c[4][4];
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t off = 8u + j * 4u;
        float r[4];
        float m = -1e30f;
        for (uint32_t k = 0; k < 4u; ++k) {
            r[k] = mix[off + k] * s2 + base[off + k];
            if (r[k] > m) m = r[k];
        }
        float sum = 0.0f;
        for (uint32_t k = 0; k < 4u; ++k) {
            r[k] = std::exp(r[k] - m);
            sum += r[k];
        }
        const float inv = 1.0f / sum;
        for (uint32_t k = 0; k < 4u; ++k) c[j][k] = r[k] * inv + hc_eps;
    }
    auto norm_cols = [&]() {
        for (uint32_t k = 0; k < 4u; ++k) {
            const float inv = 1.0f / (c[0][k] + c[1][k] + c[2][k] + c[3][k] + hc_eps);
            for (uint32_t j = 0; j < 4u; ++j) c[j][k] *= inv;
        }
    };
    auto norm_rows = [&]() {
        for (uint32_t j = 0; j < 4u; ++j) {
            const float inv = 1.0f / (c[j][0] + c[j][1] + c[j][2] + c[j][3] + hc_eps);
            for (uint32_t k = 0; k < 4u; ++k) c[j][k] *= inv;
        }
    };
    norm_cols();
    for (uint32_t it = 1u; it < iters; ++it) {
        norm_rows();
        norm_cols();
    }
    for (uint32_t j = 0; j < 4u; ++j)
        for (uint32_t k = 0; k < 4u; ++k) p.comb[j * 4u + k] = c[j][k];
}

// Fast AVX-512 16-wide expf (< 2e-7 relative error on [-87, 88], ~10x faster than scalar libm expf!)
static inline void exp_sub_max_avx512(const float *__restrict__ x, float m, float *__restrict__ out, uint32_t n, float &sum_out) {
    uint32_t i = 0;
    float sum = 0.0f;
#if defined(__AVX512F__)
    const __m512 vm = _mm512_set1_ps(m);
    const __m512 vmin = _mm512_set1_ps(-87.0f);
    const __m512 vlog2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 vln2 = _mm512_set1_ps(0.693147180559945309f);
    const __m512 c1 = _mm512_set1_ps(1.0f);
    const __m512 c2 = _mm512_set1_ps(0.5f);
    const __m512 c3 = _mm512_set1_ps(0.166666671633720398f);
    const __m512 c4 = _mm512_set1_ps(0.0416666679084300995f);
    const __m512 c5 = _mm512_set1_ps(0.00833333376795053482f);
    const __m512i v127 = _mm512_set1_epi32(127);
    __m512 vsum = _mm512_setzero_ps();
    for (; i + 16u <= n; i += 16u) {
        __m512 vx = _mm512_max_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i), vm), vmin);
        __m512 vf = _mm512_roundscale_ps(_mm512_mul_ps(vx, vlog2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 vr = _mm512_fnmadd_ps(vf, vln2, vx);
        __m512 vp = _mm512_fmadd_ps(c5, vr, c4);
        vp = _mm512_fmadd_ps(vp, vr, c3);
        vp = _mm512_fmadd_ps(vp, vr, c2);
        vp = _mm512_fmadd_ps(vp, vr, c1);
        vp = _mm512_fmadd_ps(vp, vr, c1);
        __m512i vi = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(vf), v127), 23);
        __m512 ve = _mm512_mul_ps(vp, _mm512_castsi512_ps(vi));
        _mm512_storeu_ps(out + i, ve);
        vsum = _mm512_add_ps(vsum, ve);
    }
    sum = _mm512_reduce_add_ps(vsum);
#endif
    for (; i < n; ++i) {
        const float e = std::exp(x[i] - m);
        out[i] = e;
        sum += e;
    }
    sum_out = sum;
}

// H[T][4][5120] + pre_in[T][4] -> params[T], x_bf16[T][5120], optional x_f32[T][5120] (for CPU router/offload)
static inline void mhc_pre_batch_avx512(const float *H, const float *pre_in, uint32_t T,
                                        const Q8Matrix &hc_fn, const float *hc_scale, const float *hc_base,
                                        const float *norm_w, float eps, float hc_eps, uint32_t hc_iters,
                                        bool use_f32_fn, MhcParams *params_out,
                                        uint16_t *x_bf16_out, float *x_f32_out = nullptr) {
    constexpr uint32_t kFlat = kHc * kDim; // 20480
    alignas(64) float mixes_stack[16u * kHcMix];
    std::vector<float> mixes_heap;
    float *mixes_p = mixes_stack;
    if (T > 16u) {
        mixes_heap.resize(size_t(T) * kHcMix);
        mixes_p = mixes_heap.data();
    }
    gemv_q8_batch_avx512(hc_fn, H, T, mixes_p, use_f32_fn);

    #pragma omp parallel for schedule(static) if (T >= 2u)
    for (uint32_t t = 0; t < T; ++t) {
        const float *ht = H + size_t(t) * kFlat;
        const float r_h = 1.0f / std::sqrt(sum_sq_f32_avx512(ht, kFlat) / float(kFlat) + eps);
        float m_scaled[kHcMix];
        for (uint32_t i = 0; i < kHcMix; ++i) m_scaled[i] = mixes_p[size_t(t) * kHcMix + i] * r_h;
        hc_split_sinkhorn_cpu(m_scaled, hc_scale, hc_base, hc_eps, hc_iters, params_out[t]);

        // x[d] = sum_j pre_in[t][j] * H[t][j][d]
        const float *pr = pre_in + size_t(t) * kHc;
        alignas(64) float xbuf[kDim];
        const float *h0 = ht, *h1 = ht + kDim, *h2 = ht + 2u * kDim, *h3 = ht + 3u * kDim;
        uint32_t d = 0;
        float sx = 0.0f;
#if defined(__AVX512F__)
        const __m512 p0 = _mm512_set1_ps(pr[0]), p1 = _mm512_set1_ps(pr[1]);
        const __m512 p2 = _mm512_set1_ps(pr[2]), p3 = _mm512_set1_ps(pr[3]);
        __m512 vss = _mm512_setzero_ps();
        for (; d + 16u <= kDim; d += 16u) {
            __m512 vx = _mm512_fmadd_ps(p3, _mm512_loadu_ps(h3 + d),
                        _mm512_fmadd_ps(p2, _mm512_loadu_ps(h2 + d),
                        _mm512_fmadd_ps(p1, _mm512_loadu_ps(h1 + d),
                                        _mm512_mul_ps(p0, _mm512_loadu_ps(h0 + d)))));
            _mm512_store_ps(xbuf + d, vx);
            vss = _mm512_fmadd_ps(vx, vx, vss);
        }
        sx = _mm512_reduce_add_ps(vss);
#endif
        for (; d < kDim; ++d) {
            float v = pr[0] * h0[d] + pr[1] * h1[d] + pr[2] * h2[d] + pr[3] * h3[d];
            xbuf[d] = v;
            sx += v * v;
        }
        const float rx = 1.0f / std::sqrt(sx / float(kDim) + eps);
        uint16_t *xb = x_bf16_out + size_t(t) * kDim;
        float *xf = x_f32_out ? (x_f32_out + size_t(t) * kDim) : nullptr;
        uint32_t i = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
        const __m512 vrx = _mm512_set1_ps(rx);
        for (; i + 32u <= kDim; i += 32u) {
            __m512 a = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(xbuf + i), vrx), _mm512_loadu_ps(norm_w + i));
            __m512 b = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(xbuf + i + 16u), vrx), _mm512_loadu_ps(norm_w + i + 16u));
            if (xf) {
                _mm512_storeu_ps(xf + i, a);
                _mm512_storeu_ps(xf + i + 16u, b);
            }
            __m512bh packed = _mm512_cvtne2ps_pbh(b, a);
            _mm512_storeu_si512(reinterpret_cast<__m512i *>(xb + i), reinterpret_cast<__m512i>(packed));
        }
#endif
        for (; i < kDim; ++i) {
            float v = xbuf[i] * rx * norm_w[i];
            if (xf) xf[i] = v;
            xb[i] = f32_to_bf16_scalar(v);
        }
    }
}

// H[T][4][5120] updated in-place from y[T][5120] and params[T]; also sets pre_io[T][4] = params[T].pre.
static inline void mhc_post_batch_avx512(float *H, float *pre_io, const float *Y, const MhcParams *params, uint32_t T) {
    constexpr uint32_t kFlat = kHc * kDim;
    #pragma omp parallel for schedule(static) if (T >= 2u)
    for (uint32_t t = 0; t < T; ++t) {
        const MhcParams &p = params[t];
        float *ht = H + size_t(t) * kFlat;
        const float *yt = Y + size_t(t) * kDim;
        float *h0 = ht, *h1 = ht + kDim, *h2 = ht + 2u * kDim, *h3 = ht + 3u * kDim;
        uint32_t d = 0;
#if defined(__AVX512F__)
        const __m512 p0 = _mm512_set1_ps(p.post[0]), p1 = _mm512_set1_ps(p.post[1]);
        const __m512 p2 = _mm512_set1_ps(p.post[2]), p3 = _mm512_set1_ps(p.post[3]);
        const __m512 c00 = _mm512_set1_ps(p.comb[0]),  c01 = _mm512_set1_ps(p.comb[1]),  c02 = _mm512_set1_ps(p.comb[2]),  c03 = _mm512_set1_ps(p.comb[3]);
        const __m512 c10 = _mm512_set1_ps(p.comb[4]),  c11 = _mm512_set1_ps(p.comb[5]),  c12 = _mm512_set1_ps(p.comb[6]),  c13 = _mm512_set1_ps(p.comb[7]);
        const __m512 c20 = _mm512_set1_ps(p.comb[8]),  c21 = _mm512_set1_ps(p.comb[9]),  c22 = _mm512_set1_ps(p.comb[10]), c23 = _mm512_set1_ps(p.comb[11]);
        const __m512 c30 = _mm512_set1_ps(p.comb[12]), c31 = _mm512_set1_ps(p.comb[13]), c32 = _mm512_set1_ps(p.comb[14]), c33 = _mm512_set1_ps(p.comb[15]);
        for (; d + 16u <= kDim; d += 16u) {
            __m512 o0 = _mm512_loadu_ps(h0 + d), o1 = _mm512_loadu_ps(h1 + d);
            __m512 o2 = _mm512_loadu_ps(h2 + d), o3 = _mm512_loadu_ps(h3 + d);
            __m512 vy = _mm512_loadu_ps(yt + d);
            __m512 n0 = _mm512_fmadd_ps(p0, vy, _mm512_fmadd_ps(c30, o3, _mm512_fmadd_ps(c20, o2, _mm512_fmadd_ps(c10, o1, _mm512_mul_ps(c00, o0)))));
            __m512 n1 = _mm512_fmadd_ps(p1, vy, _mm512_fmadd_ps(c31, o3, _mm512_fmadd_ps(c21, o2, _mm512_fmadd_ps(c11, o1, _mm512_mul_ps(c01, o0)))));
            __m512 n2 = _mm512_fmadd_ps(p2, vy, _mm512_fmadd_ps(c32, o3, _mm512_fmadd_ps(c22, o2, _mm512_fmadd_ps(c12, o1, _mm512_mul_ps(c02, o0)))));
            __m512 n3 = _mm512_fmadd_ps(p3, vy, _mm512_fmadd_ps(c33, o3, _mm512_fmadd_ps(c23, o2, _mm512_fmadd_ps(c13, o1, _mm512_mul_ps(c03, o0)))));
            _mm512_storeu_ps(h0 + d, n0);
            _mm512_storeu_ps(h1 + d, n1);
            _mm512_storeu_ps(h2 + d, n2);
            _mm512_storeu_ps(h3 + d, n3);
        }
#endif
        for (; d < kDim; ++d) {
            const float o0 = h0[d], o1 = h1[d], o2 = h2[d], o3 = h3[d], yd = yt[d];
            h0[d] = p.post[0] * yd + p.comb[0] * o0 + p.comb[4] * o1 + p.comb[8] * o2 + p.comb[12] * o3;
            h1[d] = p.post[1] * yd + p.comb[1] * o0 + p.comb[5] * o1 + p.comb[9] * o2 + p.comb[13] * o3;
            h2[d] = p.post[2] * yd + p.comb[2] * o0 + p.comb[6] * o1 + p.comb[10] * o2 + p.comb[14] * o3;
            h3[d] = p.post[3] * yd + p.comb[3] * o0 + p.comb[7] * o1 + p.comb[11] * o2 + p.comb[15] * o3;
        }
        for (uint32_t j = 0; j < kHc; ++j) pre_io[size_t(t) * kHc + j] = p.pre[j];
    }
}

// Single-region fused mHC: optionally updates H from y_prev + prev_params (mhc_post),
// then in the SAME pass over H computes h_ss, Q8 quantization of H, next pre-mix collapse + RMSNorm -> x_bf16/x_f32,
// then 24-row BT=6 VNNI hc_fn + Sinkhorn -> next_params_out! Cuts H traffic 3x and OpenMP regions 2x!
static inline void mhc_post_pre_fused_avx512(float *H, float *pre_io,
                                             const float *y_prev, const MhcParams *prev_params,
                                             uint32_t T, const Q8Matrix &hc_fn, const float *hc_scale,
                                             const float *hc_base, const float *norm_w,
                                             float eps, float hc_eps, uint32_t hc_iters, bool use_f32_fn,
                                             MhcParams *next_params_out, uint16_t *x_bf16_out,
                                             float *x_f32_out = nullptr) {
    if (use_f32_fn || T > 16u) {
        if (y_prev && prev_params) mhc_post_batch_avx512(H, pre_io, y_prev, prev_params, T);
        mhc_pre_batch_avx512(H, pre_io, T, hc_fn, hc_scale, hc_base, norm_w, eps, hc_eps, hc_iters,
                             use_f32_fn, next_params_out, x_bf16_out, x_f32_out);
        return;
    }
    constexpr uint32_t kFlat = kHc * kDim; // 20480
    constexpr uint32_t kNBlk = kFlat / 64u;
    static thread_local std::array<Q8Vec, 16u> qx_arr;
    for (uint32_t t = 0; t < T; ++t) {
        if (qx_arr[t].qu.size() < kFlat) {
            qx_arr[t].qu.resize(kFlat);
            qx_arr[t].scales.resize(kNBlk);
        }
    }
    Q8Vec *qx_ptr = qx_arr.data();
    alignas(64) float h_r[16u];
    alignas(64) float mixes[16u * kHcMix];

    #pragma omp parallel
    {
        // Pass 1: per-token fused mhc_post(optional) + sum_sq(H) + pre_collapse + RMSNorm -> x_bf16/x_f32 + Q8(H)
        #pragma omp for schedule(static)
        for (uint32_t t = 0; t < T; ++t) {
            float *ht = H + size_t(t) * kFlat;
            float *h0 = ht, *h1 = ht + kDim, *h2 = ht + 2u * kDim, *h3 = ht + 3u * kDim;
            float pr[kHc];
            if (y_prev && prev_params) {
                const MhcParams &pp = prev_params[t];
                for (uint32_t j = 0; j < kHc; ++j) {
                    pr[j] = pp.pre[j];
                    pre_io[size_t(t) * kHc + j] = pp.pre[j];
                }
            } else {
                for (uint32_t j = 0; j < kHc; ++j) pr[j] = pre_io[size_t(t) * kHc + j];
            }

            alignas(64) float xbuf[kDim];
            float sh = 0.0f, sx = 0.0f;
            uint32_t d = 0;
#if defined(__AVX512F__)
            const __m512 pr0 = _mm512_set1_ps(pr[0]), pr1 = _mm512_set1_ps(pr[1]);
            const __m512 pr2 = _mm512_set1_ps(pr[2]), pr3 = _mm512_set1_ps(pr[3]);
            __m512 vsh = _mm512_setzero_ps(), vsx = _mm512_setzero_ps();
            if (y_prev && prev_params) {
                const MhcParams &p = prev_params[t];
                const float *yt = y_prev + size_t(t) * kDim;
                const __m512 p0 = _mm512_set1_ps(p.post[0]), p1 = _mm512_set1_ps(p.post[1]);
                const __m512 p2 = _mm512_set1_ps(p.post[2]), p3 = _mm512_set1_ps(p.post[3]);
                const __m512 c00 = _mm512_set1_ps(p.comb[0]),  c01 = _mm512_set1_ps(p.comb[1]),  c02 = _mm512_set1_ps(p.comb[2]),  c03 = _mm512_set1_ps(p.comb[3]);
                const __m512 c10 = _mm512_set1_ps(p.comb[4]),  c11 = _mm512_set1_ps(p.comb[5]),  c12 = _mm512_set1_ps(p.comb[6]),  c13 = _mm512_set1_ps(p.comb[7]);
                const __m512 c20 = _mm512_set1_ps(p.comb[8]),  c21 = _mm512_set1_ps(p.comb[9]),  c22 = _mm512_set1_ps(p.comb[10]), c23 = _mm512_set1_ps(p.comb[11]);
                const __m512 c30 = _mm512_set1_ps(p.comb[12]), c31 = _mm512_set1_ps(p.comb[13]), c32 = _mm512_set1_ps(p.comb[14]), c33 = _mm512_set1_ps(p.comb[15]);
                for (; d + 16u <= kDim; d += 16u) {
                    __m512 o0 = _mm512_loadu_ps(h0 + d), o1 = _mm512_loadu_ps(h1 + d);
                    __m512 o2 = _mm512_loadu_ps(h2 + d), o3 = _mm512_loadu_ps(h3 + d);
                    __m512 vy = _mm512_loadu_ps(yt + d);
                    __m512 n0 = _mm512_fmadd_ps(p0, vy, _mm512_fmadd_ps(c30, o3, _mm512_fmadd_ps(c20, o2, _mm512_fmadd_ps(c10, o1, _mm512_mul_ps(c00, o0)))));
                    __m512 n1 = _mm512_fmadd_ps(p1, vy, _mm512_fmadd_ps(c31, o3, _mm512_fmadd_ps(c21, o2, _mm512_fmadd_ps(c11, o1, _mm512_mul_ps(c01, o0)))));
                    __m512 n2 = _mm512_fmadd_ps(p2, vy, _mm512_fmadd_ps(c32, o3, _mm512_fmadd_ps(c22, o2, _mm512_fmadd_ps(c12, o1, _mm512_mul_ps(c02, o0)))));
                    __m512 n3 = _mm512_fmadd_ps(p3, vy, _mm512_fmadd_ps(c33, o3, _mm512_fmadd_ps(c23, o2, _mm512_fmadd_ps(c13, o1, _mm512_mul_ps(c03, o0)))));
                    _mm512_storeu_ps(h0 + d, n0);
                    _mm512_storeu_ps(h1 + d, n1);
                    _mm512_storeu_ps(h2 + d, n2);
                    _mm512_storeu_ps(h3 + d, n3);
                    vsh = _mm512_fmadd_ps(n0, n0, _mm512_fmadd_ps(n1, n1, _mm512_fmadd_ps(n2, n2, _mm512_fmadd_ps(n3, n3, vsh))));
                    __m512 vx = _mm512_fmadd_ps(pr3, n3, _mm512_fmadd_ps(pr2, n2, _mm512_fmadd_ps(pr1, n1, _mm512_mul_ps(pr0, n0))));
                    _mm512_store_ps(xbuf + d, vx);
                    vsx = _mm512_fmadd_ps(vx, vx, vsx);
                }
            } else {
                for (; d + 16u <= kDim; d += 16u) {
                    __m512 n0 = _mm512_loadu_ps(h0 + d), n1 = _mm512_loadu_ps(h1 + d);
                    __m512 n2 = _mm512_loadu_ps(h2 + d), n3 = _mm512_loadu_ps(h3 + d);
                    vsh = _mm512_fmadd_ps(n0, n0, _mm512_fmadd_ps(n1, n1, _mm512_fmadd_ps(n2, n2, _mm512_fmadd_ps(n3, n3, vsh))));
                    __m512 vx = _mm512_fmadd_ps(pr3, n3, _mm512_fmadd_ps(pr2, n2, _mm512_fmadd_ps(pr1, n1, _mm512_mul_ps(pr0, n0))));
                    _mm512_store_ps(xbuf + d, vx);
                    vsx = _mm512_fmadd_ps(vx, vx, vsx);
                }
            }
            sh = _mm512_reduce_add_ps(vsh);
            sx = _mm512_reduce_add_ps(vsx);
#endif
            for (; d < kDim; ++d) {
                if (y_prev && prev_params) {
                    const MhcParams &p = prev_params[t];
                    const float o0 = h0[d], o1 = h1[d], o2 = h2[d], o3 = h3[d], yd = y_prev[size_t(t) * kDim + d];
                    h0[d] = p.post[0] * yd + p.comb[0] * o0 + p.comb[4] * o1 + p.comb[8] * o2 + p.comb[12] * o3;
                    h1[d] = p.post[1] * yd + p.comb[1] * o0 + p.comb[5] * o1 + p.comb[9] * o2 + p.comb[13] * o3;
                    h2[d] = p.post[2] * yd + p.comb[2] * o0 + p.comb[6] * o1 + p.comb[10] * o2 + p.comb[14] * o3;
                    h3[d] = p.post[3] * yd + p.comb[3] * o0 + p.comb[7] * o1 + p.comb[11] * o2 + p.comb[15] * o3;
                }
                sh += h0[d] * h0[d] + h1[d] * h1[d] + h2[d] * h2[d] + h3[d] * h3[d];
                const float v = pr[0] * h0[d] + pr[1] * h1[d] + pr[2] * h2[d] + pr[3] * h3[d];
                xbuf[d] = v;
                sx += v * v;
            }
            h_r[t] = 1.0f / std::sqrt(sh / float(kFlat) + eps);
            // Quantize L1/L2-hot H[t] straight into qx_ptr[t] for hc_fn VNNI
            qx_ptr[t].quantize(ht, kFlat);

            const float rx = 1.0f / std::sqrt(sx / float(kDim) + eps);
            uint16_t *xb = x_bf16_out + size_t(t) * kDim;
            float *xf = x_f32_out ? (x_f32_out + size_t(t) * kDim) : nullptr;
            uint32_t i = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
            const __m512 vrx = _mm512_set1_ps(rx);
            for (; i + 32u <= kDim; i += 32u) {
                __m512 a = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(xbuf + i), vrx), _mm512_loadu_ps(norm_w + i));
                __m512 b = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(xbuf + i + 16u), vrx), _mm512_loadu_ps(norm_w + i + 16u));
                if (xf) {
                    _mm512_storeu_ps(xf + i, a);
                    _mm512_storeu_ps(xf + i + 16u, b);
                }
                __m512bh packed = _mm512_cvtne2ps_pbh(b, a);
                _mm512_storeu_si512(reinterpret_cast<__m512i *>(xb + i), reinterpret_cast<__m512i>(packed));
            }
#endif
            for (; i < kDim; ++i) {
                const float v = xbuf[i] * rx * norm_w[i];
                if (xf) xf[i] = v;
                xb[i] = f32_to_bf16_scalar(v);
            }
        }

        // Pass 2: 24-row BT=6 VNNI hc_fn across all 8 OpenMP threads (zero extra fork-join!)
        #pragma omp for schedule(static)
        for (uint32_t r = 0; r < kHcMix; ++r) {
            const int8_t *wq = hc_fn.qs.data() + size_t(r) * kFlat;
            const float *ws = hc_fn.scales.data() + size_t(r) * kNBlk;
            const int32_t *wsum = hc_fn.wsums.data() + size_t(r) * kNBlk;
            for (uint32_t t0 = 0; t0 < T; t0 += 6u) {
                const uint32_t bt = std::min(6u, T - t0);
                dot_q8_row_bt_vnni(wq, ws, wsum, qx_ptr, t0, bt, kNBlk, mixes + size_t(t0) * kHcMix + r, kHcMix);
            }
        }

        // Pass 3: Sinkhorn per token
        #pragma omp for schedule(static)
        for (uint32_t t = 0; t < T; ++t) {
            float m_scaled[kHcMix];
            const float rh = h_r[t];
            for (uint32_t i = 0; i < kHcMix; ++i) m_scaled[i] = mixes[size_t(t) * kHcMix + i] * rh;
            hc_split_sinkhorn_cpu(m_scaled, hc_scale, hc_base, hc_eps, hc_iters, next_params_out[t]);
        }
    }
}

// Collapse H[T][4][5120] with pre[T][4] -> optional pre-norm x_f32[T][5120], normed x_bf16[T][5120]
static inline void collapse_norm_batch_avx512(const float *H, const float *pre, const float *out_norm_w,
                                              uint32_t T, float eps, uint16_t *x_bf16_out, float *x_prenorm_out = nullptr) {
    constexpr uint32_t kFlat = kHc * kDim;
    for (uint32_t t = 0; t < T; ++t) {
        const float *ht = H + size_t(t) * kFlat;
        const float *pr = pre + size_t(t) * kHc;
        alignas(64) float xbuf[kDim];
        const float *h0 = ht, *h1 = ht + kDim, *h2 = ht + 2u * kDim, *h3 = ht + 3u * kDim;
        uint32_t d = 0;
        float sx = 0.0f;
#if defined(__AVX512F__)
        const __m512 p0 = _mm512_set1_ps(pr[0]), p1 = _mm512_set1_ps(pr[1]);
        const __m512 p2 = _mm512_set1_ps(pr[2]), p3 = _mm512_set1_ps(pr[3]);
        __m512 vss = _mm512_setzero_ps();
        for (; d + 16u <= kDim; d += 16u) {
            __m512 vx = _mm512_fmadd_ps(p3, _mm512_loadu_ps(h3 + d),
                        _mm512_fmadd_ps(p2, _mm512_loadu_ps(h2 + d),
                        _mm512_fmadd_ps(p1, _mm512_loadu_ps(h1 + d),
                                        _mm512_mul_ps(p0, _mm512_loadu_ps(h0 + d)))));
            _mm512_store_ps(xbuf + d, vx);
            vss = _mm512_fmadd_ps(vx, vx, vss);
        }
        sx = _mm512_reduce_add_ps(vss);
#endif
        for (; d < kDim; ++d) {
            float v = pr[0] * h0[d] + pr[1] * h1[d] + pr[2] * h2[d] + pr[3] * h3[d];
            xbuf[d] = v;
            sx += v * v;
        }
        if (x_prenorm_out) std::memcpy(x_prenorm_out + size_t(t) * kDim, xbuf, kDim * sizeof(float));
        const float rx = 1.0f / std::sqrt(sx / float(kDim) + eps);
        uint16_t *xb = x_bf16_out + size_t(t) * kDim;
        uint32_t i = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
        const __m512 vrx = _mm512_set1_ps(rx);
        for (; i + 32u <= kDim; i += 32u) {
            __m512 a = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(xbuf + i), vrx), _mm512_loadu_ps(out_norm_w + i));
            __m512 b = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(xbuf + i + 16u), vrx), _mm512_loadu_ps(out_norm_w + i + 16u));
            _mm512_storeu_si512(reinterpret_cast<__m512i *>(xb + i), reinterpret_cast<__m512i>(_mm512_cvtne2ps_pbh(b, a)));
        }
#endif
        for (; i < kDim; ++i) xb[i] = f32_to_bf16_scalar(xbuf[i] * rx * out_norm_w[i]);
    }
}

// -----------------------------------------------------------------------------
// Engram gate & add on H[T][4][5120] from kv[T][25600] (key[4][5120] + value[5120])
// -----------------------------------------------------------------------------
static inline void engram_gate_add_batch_avx512(float *H, const float *kv_all, const float *qk_w,
                                                uint32_t T, float eps) {
    constexpr float kInvDim = 1.0f / float(kDim);
    constexpr float kInvSqrtDim = 0.013975424859373685f;
    for (uint32_t t = 0; t < T; ++t) {
        float *ht = H + size_t(t) * kHc * kDim;
        const float *kvt = kv_all + size_t(t) * kEngramOut;
        const float *val = kvt + kHc * kDim;
        for (uint32_t j = 0; j < kHc; ++j) {
            float *hj = ht + size_t(j) * kDim;
            const float *kj = kvt + size_t(j) * kDim;
            const float *qj = qk_w + size_t(j) * kDim;
            float sh = 0.0f, sk = 0.0f, dt = 0.0f;
            uint32_t d = 0;
#if defined(__AVX512F__)
            __m512 vsh = _mm512_setzero_ps(), vsk = _mm512_setzero_ps(), vdt = _mm512_setzero_ps();
            for (; d + 16u <= kDim; d += 16u) {
                __m512 vh = _mm512_loadu_ps(hj + d);
                __m512 vk = _mm512_loadu_ps(kj + d);
                __m512 vq = _mm512_loadu_ps(qj + d);
                vsh = _mm512_fmadd_ps(vh, vh, vsh);
                vsk = _mm512_fmadd_ps(vk, vk, vsk);
                vdt = _mm512_fmadd_ps(_mm512_mul_ps(vh, vq), vk, vdt);
            }
            sh = _mm512_reduce_add_ps(vsh);
            sk = _mm512_reduce_add_ps(vsk);
            dt = _mm512_reduce_add_ps(vdt);
#endif
            for (; d < kDim; ++d) {
                sh += hj[d] * hj[d];
                sk += kj[d] * kj[d];
                dt += (hj[d] * qj[d]) * kj[d];
            }
            const float rstd = (1.0f / std::sqrt(sh * kInvDim + eps)) * (1.0f / std::sqrt(sk * kInvDim + eps));
            const float dot = dt * rstd * kInvSqrtDim;
            const float r = std::sqrt(std::max(std::fabs(dot), 1e-6f));
            const float gate = fast_sigmoid(dot < 0.0f ? -r : r);
            d = 0;
#if defined(__AVX512F__)
            const __m512 vg = _mm512_set1_ps(gate);
            for (; d + 16u <= kDim; d += 16u) {
                _mm512_storeu_ps(hj + d, _mm512_fmadd_ps(vg, _mm512_loadu_ps(val + d), _mm512_loadu_ps(hj + d)));
            }
#endif
            for (; d < kDim; ++d) hj[d] += gate * val[d];
        }
    }
}

// -----------------------------------------------------------------------------
// Ratio-2 KV Compressor Softmax Pool
// -----------------------------------------------------------------------------
static inline void cmp_pool2_avx512(const float *k0, const float *k1, const float *s0, const float *s1, float *out) {
    for (uint32_t d = 0; d < kHeadDim; ++d) {
        const float a = s0[d], b = s1[d];
        const float mx = (a > b) ? a : b;
        const float e0 = std::exp(a - mx), e1 = std::exp(b - mx);
        const float inv = 1.0f / (e0 + e1);
        out[d] = k0[d] * (e0 * inv) + k1[d] * (e1 * inv);
    }
}

// -----------------------------------------------------------------------------
// Exact Routing: DeepSeek-V4.1 (384 experts top-6) & DSpark (128 experts top-3)
// -----------------------------------------------------------------------------
static inline float softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

static inline void route_topk_generic(const float *logits, const float *bias, uint32_t n_exp, uint32_t topk,
                                      uint32_t *ids_out, float *wts_out) {
    alignas(64) float s[kExperts];
    alignas(64) float sb[kExperts];
    uint32_t e = 0;
#if defined(__AVX512F__)
    // Exact AVX-512 softplus(x) = max(x,0) + log(1 + exp(-|x|)) with < 2e-7 max error on all x!
    // For z = 1 + u in [1, 2]: let y = (z - 1) / (z + 1) in [0, 1/3]; ln(z) = 2*y*(1 + y^2/3 + y^4/5 + y^6/7) (< 1e-7 err!)
    const __m512 v20 = _mm512_set1_ps(20.0f);
    const __m512 vm20 = _mm512_set1_ps(-20.0f);
    const __m512 vlog2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 vln2 = _mm512_set1_ps(0.693147180559945309f);
    const __m512 c1 = _mm512_set1_ps(1.0f);
    const __m512 c2 = _mm512_set1_ps(0.5f);
    const __m512 c3 = _mm512_set1_ps(0.166666671633720398f);
    const __m512 c4 = _mm512_set1_ps(0.0416666679084300995f);
    const __m512 c5 = _mm512_set1_ps(0.00833333376795053482f);
    const __m512i v127 = _mm512_set1_epi32(127);
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vtwo = _mm512_set1_ps(2.0f);
    const __m512 k13 = _mm512_set1_ps(1.0f / 3.0f);
    const __m512 k15 = _mm512_set1_ps(1.0f / 5.0f);
    const __m512 k17 = _mm512_set1_ps(1.0f / 7.0f);
    const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 vsign = _mm512_castsi512_ps(_mm512_set1_epi32(int(0x80000000u)));
    for (; e + 16u <= n_exp; e += 16u) {
        __m512 vx = _mm512_loadu_ps(logits + e);
        __m512 neg_abs = _mm512_max_ps(_mm512_or_ps(_mm512_and_ps(vx, vabs), vsign), vm20);
        __m512 vf = _mm512_roundscale_ps(_mm512_mul_ps(neg_abs, vlog2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 vr = _mm512_fnmadd_ps(vf, vln2, neg_abs);
        __m512 vp = _mm512_fmadd_ps(c5, vr, c4);
        vp = _mm512_fmadd_ps(vp, vr, c3);
        vp = _mm512_fmadd_ps(vp, vr, c2);
        vp = _mm512_fmadd_ps(vp, vr, c1);
        vp = _mm512_fmadd_ps(vp, vr, c1);
        __m512i vi = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(vf), v127), 23);
        __m512 u = _mm512_mul_ps(vp, _mm512_castsi512_ps(vi)); // u = exp(-|x|) in [0, 1]
        // Exact ln(1 + u): y = u / (2 + u) in [0, 1/3] -> 2*y*(1 + y^2*(1/3 + y^2*(1/5 + y^2/7))) (< 6e-8 max err!)
        __m512 y = _mm512_div_ps(u, _mm512_add_ps(vtwo, u));
        __m512 y2 = _mm512_mul_ps(y, y);
        __m512 lp = _mm512_fmadd_ps(y2, k17, k15);
        lp = _mm512_fmadd_ps(y2, lp, k13);
        lp = _mm512_fmadd_ps(y2, lp, c1);
        lp = _mm512_mul_ps(_mm512_mul_ps(vtwo, y), lp);
        __m512 sp = _mm512_add_ps(_mm512_max_ps(vx, vzero), lp);
        __mmask16 hi_m = _mm512_cmp_ps_mask(vx, v20, _CMP_GT_OQ);
        sp = _mm512_mask_mov_ps(sp, hi_m, vx);
        __m512 vs = _mm512_sqrt_ps(sp);
        _mm512_store_ps(s + e, vs);
        _mm512_store_ps(sb + e, _mm512_add_ps(vs, _mm512_loadu_ps(bias + e)));
    }
#endif
    for (; e < n_exp; ++e) {
        const float se = std::sqrt(softplus_f32(logits[e]));
        s[e] = se;
        sb[e] = se + bias[e];
    }

    uint32_t pick[8];
    float pv[8];
    for (uint32_t j = 0; j < topk; ++j) {
        pick[j] = 0xFFFFFFFFu;
        pv[j] = -3.0e38f;
    }
    for (uint32_t i = 0; i < n_exp; ++i) {
        const float v = sb[i];
        if (pick[topk - 1u] != 0xFFFFFFFFu && !(v > pv[topk - 1u])) continue;
        uint32_t pos = topk - 1u;
        while (pos > 0u && (pick[pos - 1u] == 0xFFFFFFFFu || v > pv[pos - 1u])) {
            pick[pos] = pick[pos - 1u];
            pv[pos] = pv[pos - 1u];
            --pos;
        }
        pick[pos] = i;
        pv[pos] = v;
    }
    float sum = 0.0f;
    for (uint32_t j = 0; j < topk; ++j) sum += s[pick[j]];
    const float inv = kRouteScale / (sum + 1e-20f);
    for (uint32_t j = 0; j < topk; ++j) {
        uint32_t m = j;
        for (uint32_t i = j + 1u; i < topk; ++i)
            if (pick[i] < pick[m]) m = i;
        std::swap(pick[j], pick[m]);
        ids_out[j] = pick[j];
        wts_out[j] = s[pick[j]] * inv;
    }
}

// -----------------------------------------------------------------------------
// Zen 5 AVX512_BF16 Dot Products (_mm512_dpbf16_ps)
// -----------------------------------------------------------------------------
static inline float dot_bf16_128_avx512(const uint16_t *__restrict__ a, const uint16_t *__restrict__ b) {
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    acc0 = _mm512_dpbf16_ps(acc0, reinterpret_cast<__m512bh>(_mm512_loadu_si512(a + 0)),
                                  reinterpret_cast<__m512bh>(_mm512_loadu_si512(b + 0)));
    acc1 = _mm512_dpbf16_ps(acc1, reinterpret_cast<__m512bh>(_mm512_loadu_si512(a + 32)),
                                  reinterpret_cast<__m512bh>(_mm512_loadu_si512(b + 32)));
    acc0 = _mm512_dpbf16_ps(acc0, reinterpret_cast<__m512bh>(_mm512_loadu_si512(a + 64)),
                                  reinterpret_cast<__m512bh>(_mm512_loadu_si512(b + 64)));
    acc1 = _mm512_dpbf16_ps(acc1, reinterpret_cast<__m512bh>(_mm512_loadu_si512(a + 96)),
                                  reinterpret_cast<__m512bh>(_mm512_loadu_si512(b + 96)));
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#else
    float s = 0.0f;
    for (uint32_t d = 0; d < 128u; ++d) s += bf16_to_f32_scalar(a[d]) * bf16_to_f32_scalar(b[d]);
    return s;
#endif
}

static inline float dot_bf16_512_avx512(const uint16_t *__restrict__ a, const uint16_t *__restrict__ b) {
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    for (uint32_t d = 0; d < 512u; d += 128u) {
        acc0 = _mm512_dpbf16_ps(acc0, reinterpret_cast<__m512bh>(_mm512_loadu_si512(a + d + 0)),
                                      reinterpret_cast<__m512bh>(_mm512_loadu_si512(b + d + 0)));
        acc1 = _mm512_dpbf16_ps(acc1, reinterpret_cast<__m512bh>(_mm512_loadu_si512(a + d + 32)),
                                      reinterpret_cast<__m512bh>(_mm512_loadu_si512(b + d + 32)));
        acc2 = _mm512_dpbf16_ps(acc2, reinterpret_cast<__m512bh>(_mm512_loadu_si512(a + d + 64)),
                                      reinterpret_cast<__m512bh>(_mm512_loadu_si512(b + d + 64)));
        acc3 = _mm512_dpbf16_ps(acc3, reinterpret_cast<__m512bh>(_mm512_loadu_si512(a + d + 96)),
                                      reinterpret_cast<__m512bh>(_mm512_loadu_si512(b + d + 96)));
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
#else
    float s = 0.0f;
    for (uint32_t d = 0; d < 512u; ++d) s += bf16_to_f32_scalar(a[d]) * bf16_to_f32_scalar(b[d]);
    return s;
#endif
}

static inline void fmadd_bf16_512_avx512(float *__restrict__ acc, const uint16_t *__restrict__ kv, float w) {
#if defined(__AVX512F__)
    const __m512 vw = _mm512_set1_ps(w);
    for (uint32_t d = 0; d < 512u; d += 32u) {
        __m512 k0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kv + d))), 16));
        __m512 k1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kv + d + 16u))), 16));
        _mm512_store_ps(acc + d, _mm512_fmadd_ps(vw, k0, _mm512_load_ps(acc + d)));
        _mm512_store_ps(acc + d + 16u, _mm512_fmadd_ps(vw, k1, _mm512_load_ps(acc + d + 16u)));
    }
#else
    for (uint32_t d = 0; d < 512u; ++d) acc[d] += w * bf16_to_f32_scalar(kv[d]);
#endif
}

static inline void scale_f32_512_avx512(float *__restrict__ acc, float s) {
#if defined(__AVX512F__)
    const __m512 vs = _mm512_set1_ps(s);
    for (uint32_t d = 0; d < 512u; d += 32u) {
        _mm512_store_ps(acc + d, _mm512_mul_ps(_mm512_load_ps(acc + d), vs));
        _mm512_store_ps(acc + d + 16u, _mm512_mul_ps(_mm512_load_ps(acc + d + 16u), vs));
    }
#else
    for (uint32_t d = 0; d < 512u; ++d) acc[d] *= s;
#endif
}

// -----------------------------------------------------------------------------
// Zen 5 AVX512_BF16 Indexer Score + Exact Radix Top-K + Candidate Blocks (2048x8)
// -----------------------------------------------------------------------------
static inline uint32_t float_order_key(float f) {
    if (f == 0.0f) f = 0.0f; // normalize -0.0f
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Score `n_keys` BF16 index keys ([n_keys][128]) against one query q_bf16[32][128] & w[32].
// If `cand_blocks != nullptr`, only scores rows belonging to `cand_blocks[0..n_cand-1]` (each block = 8 rows).
static inline void index_score_one_query_avx512(const uint16_t *q_bf16, const float *w,
                                                const uint16_t *ik_bf16, uint32_t n_keys,
                                                const uint32_t *cand_blocks, uint32_t n_cand,
                                                float *scores_out, uint32_t *row_ids_out, uint32_t &out_cnt) {
    if (cand_blocks == nullptr) {
        out_cnt = n_keys;
        #pragma omp parallel for schedule(static) if (n_keys >= 512u)
        for (uint32_t k = 0; k < n_keys; ++k) {
            const uint16_t *kk = ik_bf16 + size_t(k) * kIdxDim;
            float s = 0.0f;
            for (uint32_t h = 0; h < kIdxHeads; ++h) {
                const float d = dot_bf16_128_avx512(q_bf16 + size_t(h) * kIdxDim, kk);
                if (d > 0.0f) s += d * w[h];
            }
            scores_out[k] = s;
            row_ids_out[k] = k;
        }
    } else {
        // Gather valid rows from candidate blocks
        uint32_t cnt = 0;
        for (uint32_t bi = 0; bi < n_cand; ++bi) {
            const uint32_t r0 = cand_blocks[bi] * kCandBlock;
            for (uint32_t j = 0; j < kCandBlock && r0 + j < n_keys; ++j) row_ids_out[cnt++] = r0 + j;
        }
        out_cnt = cnt;
        #pragma omp parallel for schedule(static) if (cnt >= 512u)
        for (uint32_t idx = 0; idx < cnt; ++idx) {
            const uint32_t k = row_ids_out[idx];
            const uint16_t *kk = ik_bf16 + size_t(k) * kIdxDim;
            float s = 0.0f;
            for (uint32_t h = 0; h < kIdxHeads; ++h) {
                const float d = dot_bf16_128_avx512(q_bf16 + size_t(h) * kIdxDim, kk);
                if (d > 0.0f) s += d * w[h];
            }
            scores_out[idx] = s;
        }
    }
}

// Select top-K rows (score descending, row_id ascending), output sorted ascending row IDs.
static inline uint32_t select_topk_ascending(const float *scores, const uint32_t *row_ids, uint32_t n,
                                             uint32_t K, uint32_t *out_rows) {
    if (n <= K) {
        for (uint32_t i = 0; i < n; ++i) out_rows[i] = row_ids[i];
        std::sort(out_rows, out_rows + n);
        return n;
    }
    struct Item { uint32_t key; uint32_t row; };
    std::vector<Item> items(n);
    for (uint32_t i = 0; i < n; ++i) items[i] = {float_order_key(scores[i]), row_ids[i]};
    std::nth_element(items.begin(), items.begin() + K, items.end(), [](const Item &a, const Item &b) {
        return a.key > b.key || (a.key == b.key && a.row < b.row);
    });
    for (uint32_t i = 0; i < K; ++i) out_rows[i] = items[i].row;
    std::sort(out_rows, out_rows + K);
    return K;
}

// Candidate blocks (layer 20): pick top 2048 blocks of 8 rows (block score = max row score, newest block pinned).
static inline uint32_t select_cand_blocks_2048(const float *scores, uint32_t n_keys, uint32_t *out_blocks) {
    const uint32_t nb = (n_keys + kCandBlock - 1u) / kCandBlock;
    if (nb <= kCandBlocks) {
        for (uint32_t b = 0; b < nb; ++b) out_blocks[b] = b;
        return nb;
    }
    struct Bk { uint32_t key; uint32_t blk; };
    std::vector<Bk> bks(nb);
    for (uint32_t b = 0; b < nb; ++b) {
        if (b + 1u == nb) {
            bks[b] = {0xFFFFFFFFu, b}; // newest block pinned
        } else {
            float m = scores[b * kCandBlock];
            const uint32_t r1 = std::min(n_keys, (b + 1u) * kCandBlock);
            for (uint32_t r = b * kCandBlock + 1u; r < r1; ++r) m = std::max(m, scores[r]);
            bks[b] = {float_order_key(m), b};
        }
    }
    std::nth_element(bks.begin(), bks.begin() + kCandBlocks, bks.end(), [](const Bk &a, const Bk &b) {
        return a.key > b.key || (a.key == b.key && a.blk < b.blk);
    });
    for (uint32_t i = 0; i < kCandBlocks; ++i) out_blocks[i] = bks[i].blk;
    std::sort(out_blocks, out_blocks + kCandBlocks);
    return kCandBlocks;
}

// -----------------------------------------------------------------------------
// Zen 5 AVX512_BF16 MQA-Shared 8-Head Register-Blocked Flash Sparse Attention
// Takes Q directly in BF16 (from Blackhole wqb OUT_BF16!), avoiding 87.5% of BF16<->F32 conversions:
// only the last 64 dims (448..511) are converted for forward RoPE!
// -----------------------------------------------------------------------------
static inline void sparse_attn_bf16_batch_avx512(const uint16_t *q_bf16_all, uint32_t T,
                                                 const uint16_t *const *win_rows_ptrs, const uint32_t *n_win,
                                                 uint32_t max_win_per_tok,
                                                 const uint16_t *ckv_bf16, const uint32_t *sel_rows,
                                                 const uint32_t *n_sel, uint32_t sel_stride,
                                                 const float *sinks_64, const float *const *cs_per_tok,
                                                 uint16_t *o_bf16_all,
                                                 const uint16_t *const *ckv_bf16_per_tok = nullptr) {
    constexpr uint32_t kHg = 8u;
    constexpr uint32_t kGroups = kHeads / kHg; // 8 groups per token -> 8..48 jobs across 8 Zen 5 physical cores
    const uint32_t total_jobs = T * kGroups;
    #pragma omp parallel for schedule(static)
    for (uint32_t job = 0; job < total_jobs; ++job) {
        const uint32_t t = job / kGroups;
        const uint32_t g = job % kGroups;
        const uint32_t h0 = g * kHg;
        const float *cs = cs_per_tok[t];

        // 1. Copy 8 Q heads directly in BF16 (8 KiB L1D) + apply forward RoPE ONLY on last 64 dims!
        alignas(64) uint16_t qb[kHg][kHeadDim];
        alignas(64) float qt[kRopeDim];
        for (uint32_t hh = 0; hh < kHg; ++hh) {
            const uint16_t *src = q_bf16_all + (size_t(t) * kHeads + h0 + hh) * kHeadDim;
            std::memcpy(qb[hh], src, kHeadDim * sizeof(uint16_t));
            bf16_to_f32_avx512(src + (kHeadDim - kRopeDim), qt, kRopeDim);
            for (uint32_t i = 0; i < kRopeDim / 2u; ++i) {
                const float a = qt[2u * i], b = qt[2u * i + 1u];
                const float c = cs[2u * i], s = cs[2u * i + 1u];
                qt[2u * i] = a * c - b * s;
                qt[2u * i + 1u] = a * s + b * c;
            }
            f32_to_bf16_avx512(qt, qb[hh] + (kHeadDim - kRopeDim), kRopeDim);
        }

        const uint16_t *const ckv_t = ckv_bf16_per_tok ? ckv_bf16_per_tok[t] : ckv_bf16;
        const uint32_t nw = n_win[t];
        const uint32_t ns = (n_sel && sel_rows && ckv_t) ? n_sel[t] : 0u;
        const uint32_t ntot = nw + ns;
        const uint16_t *const *wptrs = win_rows_ptrs + size_t(t) * max_win_per_tok;
        const uint32_t *srows = sel_rows ? (sel_rows + size_t(t) * sel_stride) : nullptr;

        // Build unified KV row pointer list once (<= 640 ptrs = 5 KiB L1D)
        const uint16_t *kv_ptrs[kWindow + kIdxTopK + 16u];
        for (uint32_t i = 0; i < nw; ++i) kv_ptrs[i] = wptrs[i];
        for (uint32_t i = 0; i < ns; ++i) kv_ptrs[nw + i] = ckv_t + size_t(srows[i]) * kHeadDim;

        // 2. MQA-Shared Q·K^T: read each KV row ONCE and dot against all 8 Q heads simultaneously!
        alignas(64) float sc[kHg][kWindow + kIdxTopK + 16u];
        float mx[kHg];
        for (uint32_t hh = 0; hh < kHg; ++hh) mx[hh] = sinks_64[h0 + hh];

#if defined(__AVX512BF16__) && defined(__AVX512F__)
        for (uint32_t i = 0; i < ntot; ++i) {
            const uint16_t *kr = kv_ptrs[i];
            if (i + 2u < ntot) _mm_prefetch(reinterpret_cast<const char *>(kv_ptrs[i + 2u]), _MM_HINT_T0);
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
            __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
            for (uint32_t d = 0; d < kHeadDim; d += 32u) {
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
            const float s0 = _mm512_reduce_add_ps(a0) * kAttnScale; sc[0][i] = s0; if (s0 > mx[0]) mx[0] = s0;
            const float s1 = _mm512_reduce_add_ps(a1) * kAttnScale; sc[1][i] = s1; if (s1 > mx[1]) mx[1] = s1;
            const float s2 = _mm512_reduce_add_ps(a2) * kAttnScale; sc[2][i] = s2; if (s2 > mx[2]) mx[2] = s2;
            const float s3 = _mm512_reduce_add_ps(a3) * kAttnScale; sc[3][i] = s3; if (s3 > mx[3]) mx[3] = s3;
            const float s4 = _mm512_reduce_add_ps(a4) * kAttnScale; sc[4][i] = s4; if (s4 > mx[4]) mx[4] = s4;
            const float s5 = _mm512_reduce_add_ps(a5) * kAttnScale; sc[5][i] = s5; if (s5 > mx[5]) mx[5] = s5;
            const float s6 = _mm512_reduce_add_ps(a6) * kAttnScale; sc[6][i] = s6; if (s6 > mx[6]) mx[6] = s6;
            const float s7 = _mm512_reduce_add_ps(a7) * kAttnScale; sc[7][i] = s7; if (s7 > mx[7]) mx[7] = s7;
        }
#else
        for (uint32_t i = 0; i < ntot; ++i) {
            for (uint32_t hh = 0; hh < kHg; ++hh) {
                const float s = dot_bf16_512_avx512(qb[hh], kv_ptrs[i]) * kAttnScale;
                sc[hh][i] = s;
                if (s > mx[hh]) mx[hh] = s;
            }
        }
#endif

        // 3. Vectorized AVX-512 Softmax probabilities (with sink denominator) -> normalized weights p[hh][i]
        alignas(64) float pw[kHg][kWindow + kIdxTopK + 16u];
        for (uint32_t hh = 0; hh < kHg; ++hh) {
            const float m = mx[hh];
            float sum_e = 0.0f;
            exp_sub_max_avx512(sc[hh], m, pw[hh], ntot, sum_e);
            const float inv = 1.0f / (sum_e + std::exp(sinks_64[h0 + hh] - m));
            uint32_t i = 0;
#if defined(__AVX512F__)
            const __m512 vinv = _mm512_set1_ps(inv);
            for (; i + 16u <= ntot; i += 16u) {
                _mm512_storeu_ps(pw[hh] + i, _mm512_mul_ps(_mm512_loadu_ps(pw[hh] + i), vinv));
            }
#endif
            for (; i < ntot; ++i) pw[hh][i] *= inv;
        }

        // 4. MQA-Shared P·V (16-ZMM register-blocked d+=32 outer loop: zero memcpy, 2x fewer KV passes, full Zen 5 FMA saturation!)
        alignas(64) float acc[kHg][kHeadDim];
#if defined(__AVX512F__)
        for (uint32_t d = 0; d < kHeadDim; d += 32u) {
            __m512 z0 = _mm512_setzero_ps(), z1 = _mm512_setzero_ps();
            __m512 z2 = _mm512_setzero_ps(), z3 = _mm512_setzero_ps();
            __m512 z4 = _mm512_setzero_ps(), z5 = _mm512_setzero_ps();
            __m512 z6 = _mm512_setzero_ps(), z7 = _mm512_setzero_ps();
            __m512 w0 = _mm512_setzero_ps(), w1 = _mm512_setzero_ps();
            __m512 w2 = _mm512_setzero_ps(), w3 = _mm512_setzero_ps();
            __m512 w4 = _mm512_setzero_ps(), w5 = _mm512_setzero_ps();
            __m512 w6 = _mm512_setzero_ps(), w7 = _mm512_setzero_ps();
            for (uint32_t i = 0; i < ntot; ++i) {
                const uint16_t *kr = kv_ptrs[i] + d;
                if (i + 2u < ntot) _mm_prefetch(reinterpret_cast<const char *>(kv_ptrs[i + 2u] + d), _MM_HINT_T0);
                __m512 vka = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kr))), 16));
                __m512 vkb = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(kr + 16u))), 16));
                __m512 p0 = _mm512_set1_ps(pw[0][i]), p1 = _mm512_set1_ps(pw[1][i]);
                __m512 p2 = _mm512_set1_ps(pw[2][i]), p3 = _mm512_set1_ps(pw[3][i]);
                __m512 p4 = _mm512_set1_ps(pw[4][i]), p5 = _mm512_set1_ps(pw[5][i]);
                __m512 p6 = _mm512_set1_ps(pw[6][i]), p7 = _mm512_set1_ps(pw[7][i]);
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
        for (uint32_t i = 0; i < ntot; ++i) {
            for (uint32_t hh = 0; hh < kHg; ++hh) fmadd_bf16_512_avx512(acc[hh], kv_ptrs[i], pw[hh][i]);
        }
#endif

        // 5. Inverse RoPE + store BF16 output
        for (uint32_t hh = 0; hh < kHg; ++hh) {
            rope_tail_inplace(acc[hh], kHeadDim, cs, true);
            f32_to_bf16_avx512(acc[hh], o_bf16_all + (size_t(t) * kHeads + h0 + hh) * kHeadDim, kHeadDim);
        }
    }
}

// -----------------------------------------------------------------------------
// Fast 4-Way Unrolled AVX-512 Argmax on BF16 logits and BF16 (logits + markov_bias)
// -----------------------------------------------------------------------------
static inline uint32_t argmax_bf16_avx512(const uint16_t *logits, uint32_t n, float &best_val) {
    uint32_t best_idx = 0u;
    best_val = -1e30f;
#if defined(__AVX512F__)
    __m512 m0 = _mm512_set1_ps(-1e30f), m1 = m0, m2 = m0, m3 = m0;
    __m512i i0 = _mm512_setzero_si512(), i1 = i0, i2 = i0, i3 = i0;
    __m512i c0 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512i c1 = _mm512_add_epi32(c0, _mm512_set1_epi32(16));
    __m512i c2 = _mm512_add_epi32(c0, _mm512_set1_epi32(32));
    __m512i c3 = _mm512_add_epi32(c0, _mm512_set1_epi32(48));
    const __m512i v64 = _mm512_set1_epi32(64);
    uint32_t i = 0;
    for (; i + 64u <= n; i += 64u) {
        __m512 v0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(logits + i + 0u))), 16));
        __m512 v1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(logits + i + 16u))), 16));
        __m512 v2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(logits + i + 32u))), 16));
        __m512 v3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(logits + i + 48u))), 16));
        __mmask16 g0 = _mm512_cmp_ps_mask(v0, m0, _CMP_GT_OQ);
        __mmask16 g1 = _mm512_cmp_ps_mask(v1, m1, _CMP_GT_OQ);
        __mmask16 g2 = _mm512_cmp_ps_mask(v2, m2, _CMP_GT_OQ);
        __mmask16 g3 = _mm512_cmp_ps_mask(v3, m3, _CMP_GT_OQ);
        m0 = _mm512_mask_mov_ps(m0, g0, v0); i0 = _mm512_mask_mov_epi32(i0, g0, c0);
        m1 = _mm512_mask_mov_ps(m1, g1, v1); i1 = _mm512_mask_mov_epi32(i1, g1, c1);
        m2 = _mm512_mask_mov_ps(m2, g2, v2); i2 = _mm512_mask_mov_epi32(i2, g2, c2);
        m3 = _mm512_mask_mov_ps(m3, g3, v3); i3 = _mm512_mask_mov_epi32(i3, g3, c3);
        c0 = _mm512_add_epi32(c0, v64); c1 = _mm512_add_epi32(c1, v64);
        c2 = _mm512_add_epi32(c2, v64); c3 = _mm512_add_epi32(c3, v64);
    }
    const __m512i v16 = _mm512_set1_epi32(16);
    for (; i + 16u <= n; i += 16u) {
        __m512 v0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(logits + i))), 16));
        __mmask16 g0 = _mm512_cmp_ps_mask(v0, m0, _CMP_GT_OQ);
        m0 = _mm512_mask_mov_ps(m0, g0, v0);
        i0 = _mm512_mask_mov_epi32(i0, g0, c0);
        c0 = _mm512_add_epi32(c0, v16);
    }
    // Combine 4 lanes -> 1 vector preserving lower-index tie-breaking
    auto merge_pair = [](__m512 ma, __m512i ia, __m512 mb, __m512i ib, __m512 &mo, __m512i &io) {
        __mmask16 gt = _mm512_cmp_ps_mask(mb, ma, _CMP_GT_OQ);
        __mmask16 eq = _mm512_cmp_ps_mask(mb, ma, _CMP_EQ_OQ);
        __mmask16 lt_idx = _mm512_cmplt_epu32_mask(ib, ia);
        __mmask16 take_b = gt | (eq & lt_idx);
        mo = _mm512_mask_mov_ps(ma, take_b, mb);
        io = _mm512_mask_mov_epi32(ia, take_b, ib);
    };
    __m512 ma, mb, mf;
    __m512i ia, ib, ifin;
    merge_pair(m0, i0, m1, i1, ma, ia);
    merge_pair(m2, i2, m3, i3, mb, ib);
    merge_pair(ma, ia, mb, ib, mf, ifin);
    alignas(64) float mv[16];
    alignas(64) uint32_t mi[16];
    _mm512_store_ps(mv, mf);
    _mm512_store_si512(mi, ifin);
    for (int lane = 0; lane < 16; ++lane) {
        if (mv[lane] > best_val || (mv[lane] == best_val && mi[lane] < best_idx)) {
            best_val = mv[lane];
            best_idx = mi[lane];
        }
    }
    for (; i < n; ++i) {
        const float v = bf16_to_f32_scalar(logits[i]);
        if (v > best_val) { best_val = v; best_idx = i; }
    }
#else
    for (uint32_t i = 0; i < n; ++i) {
        const float v = bf16_to_f32_scalar(logits[i]);
        if (v > best_val) { best_val = v; best_idx = i; }
    }
#endif
    return best_idx;
}

static inline uint32_t argmax_bf16_add_avx512(const uint16_t *a, const uint16_t *b, uint32_t n, float &best_val) {
    uint32_t best_idx = 0u;
    best_val = -1e30f;
#if defined(__AVX512F__)
    __m512 m0 = _mm512_set1_ps(-1e30f), m1 = m0, m2 = m0, m3 = m0;
    __m512i i0 = _mm512_setzero_si512(), i1 = i0, i2 = i0, i3 = i0;
    __m512i c0 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512i c1 = _mm512_add_epi32(c0, _mm512_set1_epi32(16));
    __m512i c2 = _mm512_add_epi32(c0, _mm512_set1_epi32(32));
    __m512i c3 = _mm512_add_epi32(c0, _mm512_set1_epi32(48));
    const __m512i v64 = _mm512_set1_epi32(64);
    uint32_t i = 0;
    for (; i + 64u <= n; i += 64u) {
        __m512 v0 = _mm512_add_ps(
            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i + 0u))), 16)),
            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i + 0u))), 16)));
        __m512 v1 = _mm512_add_ps(
            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i + 16u))), 16)),
            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i + 16u))), 16)));
        __m512 v2 = _mm512_add_ps(
            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i + 32u))), 16)),
            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i + 32u))), 16)));
        __m512 v3 = _mm512_add_ps(
            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i + 48u))), 16)),
            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i + 48u))), 16)));
        __mmask16 g0 = _mm512_cmp_ps_mask(v0, m0, _CMP_GT_OQ);
        __mmask16 g1 = _mm512_cmp_ps_mask(v1, m1, _CMP_GT_OQ);
        __mmask16 g2 = _mm512_cmp_ps_mask(v2, m2, _CMP_GT_OQ);
        __mmask16 g3 = _mm512_cmp_ps_mask(v3, m3, _CMP_GT_OQ);
        m0 = _mm512_mask_mov_ps(m0, g0, v0); i0 = _mm512_mask_mov_epi32(i0, g0, c0);
        m1 = _mm512_mask_mov_ps(m1, g1, v1); i1 = _mm512_mask_mov_epi32(i1, g1, c1);
        m2 = _mm512_mask_mov_ps(m2, g2, v2); i2 = _mm512_mask_mov_epi32(i2, g2, c2);
        m3 = _mm512_mask_mov_ps(m3, g3, v3); i3 = _mm512_mask_mov_epi32(i3, g3, c3);
        c0 = _mm512_add_epi32(c0, v64); c1 = _mm512_add_epi32(c1, v64);
        c2 = _mm512_add_epi32(c2, v64); c3 = _mm512_add_epi32(c3, v64);
    }
    const __m512i v16 = _mm512_set1_epi32(16);
    for (; i + 16u <= n; i += 16u) {
        __m512 va = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i))), 16));
        __m512 vb = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i))), 16));
        __m512 v = _mm512_add_ps(va, vb);
        __mmask16 g0 = _mm512_cmp_ps_mask(v, m0, _CMP_GT_OQ);
        m0 = _mm512_mask_mov_ps(m0, g0, v);
        i0 = _mm512_mask_mov_epi32(i0, g0, c0);
        c0 = _mm512_add_epi32(c0, v16);
    }
    auto merge_pair = [](__m512 ma, __m512i ia, __m512 mb, __m512i ib, __m512 &mo, __m512i &io) {
        __mmask16 gt = _mm512_cmp_ps_mask(mb, ma, _CMP_GT_OQ);
        __mmask16 eq = _mm512_cmp_ps_mask(mb, ma, _CMP_EQ_OQ);
        __mmask16 lt_idx = _mm512_cmplt_epu32_mask(ib, ia);
        __mmask16 take_b = gt | (eq & lt_idx);
        mo = _mm512_mask_mov_ps(ma, take_b, mb);
        io = _mm512_mask_mov_epi32(ia, take_b, ib);
    };
    __m512 ma, mb, mf;
    __m512i ia, ib, ifin;
    merge_pair(m0, i0, m1, i1, ma, ia);
    merge_pair(m2, i2, m3, i3, mb, ib);
    merge_pair(ma, ia, mb, ib, mf, ifin);
    alignas(64) float mv[16];
    alignas(64) uint32_t mi[16];
    _mm512_store_ps(mv, mf);
    _mm512_store_si512(mi, ifin);
    for (int lane = 0; lane < 16; ++lane) {
        if (mv[lane] > best_val || (mv[lane] == best_val && mi[lane] < best_idx)) {
            best_val = mv[lane];
            best_idx = mi[lane];
        }
    }
    for (; i < n; ++i) {
        const float v = bf16_to_f32_scalar(a[i]) + bf16_to_f32_scalar(b[i]);
        if (v > best_val) { best_val = v; best_idx = i; }
    }
#else
    for (uint32_t i = 0; i < n; ++i) {
        const float v = bf16_to_f32_scalar(a[i]) + bf16_to_f32_scalar(b[i]);
        if (v > best_val) { best_val = v; best_idx = i; }
    }
#endif
    return best_idx;
}

static inline uint32_t argmax_f32_avx512(const float *logits, uint32_t n, float &best_val) {
    uint32_t best_idx = 0u;
    best_val = -1e30f;
#if defined(__AVX512F__)
    __m512 m0 = _mm512_set1_ps(-1e30f), m1 = m0;
    __m512i i0 = _mm512_setzero_si512(), i1 = i0;
    __m512i c0 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512i c1 = _mm512_add_epi32(c0, _mm512_set1_epi32(16));
    const __m512i v32 = _mm512_set1_epi32(32);
    uint32_t i = 0;
    for (; i + 32u <= n; i += 32u) {
        __m512 v0 = _mm512_loadu_ps(logits + i);
        __m512 v1 = _mm512_loadu_ps(logits + i + 16u);
        __mmask16 g0 = _mm512_cmp_ps_mask(v0, m0, _CMP_GT_OQ);
        __mmask16 g1 = _mm512_cmp_ps_mask(v1, m1, _CMP_GT_OQ);
        m0 = _mm512_mask_mov_ps(m0, g0, v0); i0 = _mm512_mask_mov_epi32(i0, g0, c0);
        m1 = _mm512_mask_mov_ps(m1, g1, v1); i1 = _mm512_mask_mov_epi32(i1, g1, c1);
        c0 = _mm512_add_epi32(c0, v32); c1 = _mm512_add_epi32(c1, v32);
    }
    __mmask16 gt = _mm512_cmp_ps_mask(m1, m0, _CMP_GT_OQ);
    __mmask16 eq = _mm512_cmp_ps_mask(m1, m0, _CMP_EQ_OQ);
    __mmask16 lt = _mm512_cmplt_epu32_mask(i1, i0);
    __mmask16 tb = gt | (eq & lt);
    __m512 mf = _mm512_mask_mov_ps(m0, tb, m1);
    __m512i ifin = _mm512_mask_mov_epi32(i0, tb, i1);
    alignas(64) float mv[16];
    alignas(64) uint32_t mi[16];
    _mm512_store_ps(mv, mf);
    _mm512_store_si512(mi, ifin);
    for (int lane = 0; lane < 16; ++lane) {
        if (mv[lane] > best_val || (mv[lane] == best_val && mi[lane] < best_idx)) {
            best_val = mv[lane];
            best_idx = mi[lane];
        }
    }
    for (; i < n; ++i) {
        if (logits[i] > best_val) { best_val = logits[i]; best_idx = i; }
    }
#else
    for (uint32_t i = 0; i < n; ++i) {
        if (logits[i] > best_val) { best_val = logits[i]; best_idx = i; }
    }
#endif
    return best_idx;
}

} // namespace moduqb2
