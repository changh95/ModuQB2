// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Full 128-Dim Live TaSQ-VQ8 Sparse Indexer (K=256, g=8, M=16 subspaces, 18 B/row)
// for ultra-long-context (32K..1M) DeepSeek-V4.1-Flash (kIdxHeads=32, kIdxDim=128, kIdxTopK=512).
// Compresses post-RoPE 128-dim index keys (64 NoPE + 64 RoPE) from kKvFp4p (80 B/row) to 18 B/row
// (512K rows = 9.0 MiB, 100% L3-resident on Ryzen 7 9700X 32 MiB L3), with L2-hot 512 KiB AVX-512
// ADC LUT Stage-1 scoring + exact kKvFp4p Stage-2 reranking.
#pragma once

#include "cpu_simd.h"
#include "kv_fp4.h"
#include "tasq_indexer.h"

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
#include <new>
#include <vector>

namespace moduqb2 {

namespace detail {

struct TasqStageItem {
    uint32_t key;
    uint32_t row;
};

// Reusable 64B-aligned thread-local scratch (zero steady-state heap allocations in decode hot paths).
struct TasqLiveScratch {
    static constexpr size_t kLutFloats = size_t(16u) * 256u * kIdxHeads; // 131,072 floats = 512 KiB

    float *lut = nullptr;
    std::vector<float> s1_scores;
    std::vector<TasqStageItem> items;
    std::vector<uint32_t> cand_rows;
    std::vector<float> s2_scores;

    ~TasqLiveScratch() {
        std::free(lut);
    }

    float *ensure_lut() {
        if (__builtin_expect(lut == nullptr, 0)) {
            void *p = nullptr;
            const size_t bytes = kLutFloats * sizeof(float);
            if (::posix_memalign(&p, 64u, bytes) != 0 || p == nullptr) {
                throw std::bad_alloc();
            }
            lut = static_cast<float *>(p);
        }
        return lut;
    }

    void ensure_stage1(uint32_t n) {
        if (s1_scores.size() < n) {
            s1_scores.resize(std::max<size_t>(n, std::max<size_t>(4096u, s1_scores.capacity() * 2u)));
        }
    }

    void ensure_items(size_t n) {
        if (items.size() < n) {
            items.resize(std::max<size_t>(n, std::max<size_t>(4096u, items.capacity() * 2u)));
        }
    }

    void ensure_stage2(uint32_t m) {
        if (cand_rows.size() < m) {
            cand_rows.resize(std::max<size_t>(m, std::max<size_t>(1024u, cand_rows.capacity() * 2u)));
        }
        if (s2_scores.size() < m) {
            s2_scores.resize(std::max<size_t>(m, std::max<size_t>(1024u, s2_scores.capacity() * 2u)));
        }
        ensure_items(m);
    }
};

static inline TasqLiveScratch &tasq_live_scratch() {
    static thread_local TasqLiveScratch scratch;
    return scratch;
}

} // namespace detail

// -----------------------------------------------------------------------------
// TasqLive128Indexer: Full 128-dim Live Product-VQ Sparse Indexer (18 B/row)
//   - Row layout (18 B):
//       [0..15] : uint8_t codes[16]  (16 subspaces x 8 dims, K=256 centroids each)
//       [16..17]: uint16_t rms_fp16  (little-endian FP16 per-row RMS scale s_p)
//   - Codebook:
//       codebook_bf16_[16][256][8]   (64 KiB canonical BF16)
//       codebook_f32_[16][256][8]    (128 KiB FP32 mirror synced to exact BF16 values)
//       codebook_soa_[16][16][8][16] (128 KiB SoA-16 FMA search layout)
//       half_norm2_[16][256]         (16 KiB precomputed 0.5 * ||c||^2)
//   - Stage-1 ADC LUT:
//       lut[16][256][32] FP32 = 512 KiB (100% resident in Zen 5's 1 MiB private L2!)
//       score_p = s_p * sum_{h=0..31} w[h] * ReLU(sum_{m=0..15} lut[m][code_p[m]][h])
//   - Stage-2 Exact Rerank:
//       Re-scores top-M Stage-1 candidates + tail_keep recent rows against exact kKvFp4p
//       using AVX512_BF16, returning exact top-K row IDs sorted ascending.
// -----------------------------------------------------------------------------
class TasqLive128Indexer {
public:
    static constexpr uint32_t kDim                 = kIdxDim;                          // 128
    static constexpr uint32_t kGroupDim            = 8u;                               // 8 dims / subspace
    static constexpr uint32_t kSubspaces           = kDim / kGroupDim;                 // 16 subspaces
    static constexpr uint32_t kCentroids           = 256u;                             // 8-bit codes
    static constexpr uint32_t kSoaBlocks           = kCentroids / 16u;                 // 16 blocks x 16 centroids
    static constexpr uint32_t kRowBytes            = 18u;                              // 16 B codes + 2 B FP16 RMS
    static constexpr uint32_t kDefaultMinCalibRows = 2048u;
    static constexpr uint32_t kDefaultTailKeep     = 64u;
    static constexpr size_t   kCodebookBf16Bytes   = size_t(kSubspaces) * kCentroids * kGroupDim * sizeof(uint16_t); // 65,536 B
    static constexpr size_t   kCodebookF32Bytes    = size_t(kSubspaces) * kCentroids * kGroupDim * sizeof(float);    // 131,072 B

    static_assert(kDim == 128u, "TasqLive128Indexer requires kIdxDim == 128");
    static_assert(kSubspaces * kGroupDim == kDim, "kDim must be divisible by kGroupDim");
    static_assert(kRowBytes == 18u, "TasqLive128Indexer row size must be exactly 18 bytes");
    static_assert(kCodebookBf16Bytes == 65536u, "Canonical BF16 codebook must be 64 KiB");
    static_assert(kCodebookF32Bytes == 131072u, "FP32 codebook mirror must be 128 KiB");

    explicit TasqLive128Indexer(uint32_t min_calib_rows = kDefaultMinCalibRows) noexcept
        : min_calib_rows_(std::max(1u, min_calib_rows)) {
        std::memset(codebook_f32_, 0, sizeof(codebook_f32_));
        std::memset(codebook_bf16_, 0, sizeof(codebook_bf16_));
        std::memset(codebook_soa_, 0, sizeof(codebook_soa_));
        std::memset(half_norm2_, 0, sizeof(half_norm2_));
    }

    static constexpr uint32_t row_bytes() noexcept { return kRowBytes; }
    static constexpr size_t   codebook_bf16_bytes() noexcept { return kCodebookBf16Bytes; }
    static constexpr size_t   codebook_f32_bytes() noexcept { return kCodebookF32Bytes; }

    bool            is_fitted() const noexcept { return fitted_; }
    uint32_t        num_encoded() const noexcept { return n_encoded_; }
    uint32_t        min_calib_rows() const noexcept { return min_calib_rows_; }
    void            set_min_calib_rows(uint32_t n) noexcept { min_calib_rows_ = std::max(1u, n); }
    const uint8_t  *codes_data() const noexcept { return codes_18b_.data(); }
    size_t          codes_bytes() const noexcept { return size_t(n_encoded_) * kRowBytes; }
    size_t          reserved_codes_bytes() const noexcept { return codes_18b_.capacity(); }
    const float    *codebook_f32_data() const noexcept { return &codebook_f32_[0][0][0]; }
    const uint16_t *codebook_bf16_data() const noexcept { return &codebook_bf16_[0][0][0]; }

    void reserve(uint32_t cap_rows) {
        const size_t need = size_t(cap_rows) * kRowBytes;
        if (codes_18b_.capacity() < need) {
            codes_18b_.reserve(need);
        }
    }

    // O(1) rollback (e.g. speculative rejection or KV truncation).
    void truncate(uint32_t valid_rows) noexcept {
        n_encoded_ = std::min(n_encoded_, valid_rows);
    }

    // Reset encoded row count; optionally clear codebook while preserving reserved code buffer.
    void reset(bool clear_codebook = true) noexcept {
        n_encoded_ = 0u;
        if (clear_codebook) {
            fitted_ = false;
            std::memset(codebook_f32_, 0, sizeof(codebook_f32_));
            std::memset(codebook_bf16_, 0, sizeof(codebook_bf16_));
            std::memset(codebook_soa_, 0, sizeof(codebook_soa_));
            std::memset(half_norm2_, 0, sizeof(half_norm2_));
        }
    }

    // Fit 16 independent 8-dim subspaces from compressed kKvFp4p keys via uniform subsampling,
    // deterministic k-means++ + Lloyd refinement (parallel over subspaces with AVX-512 FMA search),
    // then encode ALL n_rows into codes_18b_ in parallel.
    void fit_from_fp4p(const uint8_t *ik_fp4p, uint32_t n_rows,
                       uint32_t max_train = 4096u, int iters = 8) {
        if (ik_fp4p == nullptr || n_rows == 0u) {
            n_encoded_ = 0u;
            fitted_ = false;
            return;
        }

        const uint32_t n_train = std::min(n_rows, std::max(1u, max_train));
        std::vector<float> xnorm(size_t(n_train) * kDim, 0.0f);

        // 1. Uniformly subsample up to max_train rows, dequantize kKvFp4p -> FP32, RMS-normalize.
        const bool use_omp = !omp_in_parallel();
        #pragma omp parallel for schedule(static) if (use_omp && n_train >= 256u)
        for (uint32_t i = 0u; i < n_train; ++i) {
            uint32_t src_r = i;
            if (n_train < n_rows) {
                src_r = (n_train == 1u)
                            ? 0u
                            : uint32_t((uint64_t(i) * uint64_t(n_rows - 1u)) / uint64_t(n_train - 1u));
            }
            float *dst = xnorm.data() + size_t(i) * kDim;
            dequantize_ik_fp4p_row128_f32(ik_fp4p + size_t(src_r) * kKvFp4pRowBytes, dst);
            const float ss = sum_sq_f32_avx512(dst, kDim);
            const float rms = std::sqrt(ss * (1.0f / float(kDim)));
            if (rms > 1e-12f) {
                scale_row128_inplace(dst, 1.0f / rms);
            } else {
                std::memset(dst, 0, kDim * sizeof(float));
            }
        }

        // 2. Train all 16 8-dim subspaces independently in parallel.
        const int n_iters = std::max(0, iters);
        const uint32_t n_blk16 = (n_train + 15u) / 16u;

        #pragma omp parallel for schedule(static) if (use_omp)
        for (uint32_t m = 0u; m < kSubspaces; ++m) {
            alignas(64) float cent[kCentroids][kGroupDim];
            alignas(64) float cent_soa[kSoaBlocks][kGroupDim][16u];
            alignas(64) float hn2[kCentroids];
            std::memset(cent, 0, sizeof(cent));

            // Pack contiguous [n_train][8], squared norms, and SoA-16 [n_blk16][8][16] for fast k-means++.
            std::vector<float> sub(size_t(n_train) * kGroupDim);
            std::vector<float> x_norm2(n_train, 0.0f);
            std::vector<float> sub_soa(size_t(n_blk16) * kGroupDim * 16u, 0.0f);

            const uint32_t col0 = m * kGroupDim;
            for (uint32_t n = 0u; n < n_train; ++n) {
                const float *src = xnorm.data() + size_t(n) * kDim + col0;
                float *dst = sub.data() + size_t(n) * kGroupDim;
                float n2 = 0.0f;
                const uint32_t b = n >> 4;
                const uint32_t l = n & 15u;
                float *soa_blk = sub_soa.data() + size_t(b) * kGroupDim * 16u;
                for (uint32_t r = 0u; r < kGroupDim; ++r) {
                    const float v = src[r];
                    dst[r] = v;
                    n2 += v * v;
                    soa_blk[r * 16u + l] = v;
                }
                x_norm2[n] = n2;
            }

            // Deterministic SplitMix64 PRNG per subspace for k-means++ seeding.
            uint64_t rng = 0x544153519E3779B9ull ^ (uint64_t(m) * 0xBF58476D1CE4E5B9ull);
            auto next_u64 = [&]() noexcept -> uint64_t {
                rng += 0x9E3779B97F4A7C15ull;
                uint64_t z = rng;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                return z ^ (z >> 31);
            };

            if (n_train <= kCentroids) {
                for (uint32_t k = 0u; k < kCentroids; ++k) {
                    std::memcpy(cent[k], sub.data() + size_t(k % n_train) * kGroupDim, kGroupDim * sizeof(float));
                }
            } else {
                const uint32_t c0 = uint32_t(next_u64() % n_train);
                std::memcpy(cent[0], sub.data() + size_t(c0) * kGroupDim, kGroupDim * sizeof(float));

                // Padding lanes [n_train .. n_blk16*16) stay 0.0f so vectorized total sum is exact.
                std::vector<float> min_d2(size_t(n_blk16) * 16u, 0.0f);
                std::fill(min_d2.begin(), min_d2.begin() + n_train, std::numeric_limits<float>::max());

                for (uint32_t k = 1u; k < kCentroids; ++k) {
                    const float *prev = cent[k - 1u];
                    double total = 0.0;
#if defined(__AVX512F__)
                    const __m512 p0 = _mm512_set1_ps(prev[0]), p1 = _mm512_set1_ps(prev[1]);
                    const __m512 p2 = _mm512_set1_ps(prev[2]), p3 = _mm512_set1_ps(prev[3]);
                    const __m512 p4 = _mm512_set1_ps(prev[4]), p5 = _mm512_set1_ps(prev[5]);
                    const __m512 p6 = _mm512_set1_ps(prev[6]), p7 = _mm512_set1_ps(prev[7]);
                    __m512 vtot = _mm512_setzero_ps();
                    for (uint32_t b = 0u; b < n_blk16; ++b) {
                        const float *sb = sub_soa.data() + size_t(b) * kGroupDim * 16u;
                        __m512 d = _mm512_sub_ps(_mm512_loadu_ps(sb + 0u * 16u), p0);
                        __m512 d2 = _mm512_mul_ps(d, d);
                        d = _mm512_sub_ps(_mm512_loadu_ps(sb + 1u * 16u), p1); d2 = _mm512_fmadd_ps(d, d, d2);
                        d = _mm512_sub_ps(_mm512_loadu_ps(sb + 2u * 16u), p2); d2 = _mm512_fmadd_ps(d, d, d2);
                        d = _mm512_sub_ps(_mm512_loadu_ps(sb + 3u * 16u), p3); d2 = _mm512_fmadd_ps(d, d, d2);
                        d = _mm512_sub_ps(_mm512_loadu_ps(sb + 4u * 16u), p4); d2 = _mm512_fmadd_ps(d, d, d2);
                        d = _mm512_sub_ps(_mm512_loadu_ps(sb + 5u * 16u), p5); d2 = _mm512_fmadd_ps(d, d, d2);
                        d = _mm512_sub_ps(_mm512_loadu_ps(sb + 6u * 16u), p6); d2 = _mm512_fmadd_ps(d, d, d2);
                        d = _mm512_sub_ps(_mm512_loadu_ps(sb + 7u * 16u), p7); d2 = _mm512_fmadd_ps(d, d, d2);
                        float *md = min_d2.data() + size_t(b) * 16u;
                        const __m512 cur = _mm512_min_ps(_mm512_loadu_ps(md), d2);
                        _mm512_storeu_ps(md, cur);
                        vtot = _mm512_add_ps(vtot, cur);
                    }
                    total = double(_mm512_reduce_add_ps(vtot));
#else
                    for (uint32_t n = 0u; n < n_train; ++n) {
                        const float *xn = sub.data() + size_t(n) * kGroupDim;
                        float d2 = 0.0f;
                        for (uint32_t r = 0u; r < kGroupDim; ++r) {
                            const float df = xn[r] - prev[r];
                            d2 += df * df;
                        }
                        if (d2 < min_d2[n]) min_d2[n] = d2;
                        total += double(min_d2[n]);
                    }
#endif
                    uint32_t chosen = uint32_t(next_u64() % n_train);
                    if (total > 0.0) {
                        const double target = (double(next_u64() >> 11) * (1.0 / 9007199254740992.0)) * total;
                        double acc = 0.0;
                        chosen = n_train - 1u;
                        for (uint32_t n = 0u; n < n_train; ++n) {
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

            // Lloyd refinement with AVX-512 SoA-16 FMA centroid search and dead-centroid re-seeding.
            std::vector<float> pt_err(n_train, 0.0f);
            alignas(64) float sum[kCentroids][kGroupDim];
            uint32_t cnt[kCentroids];

            for (int it = 0; it < n_iters; ++it) {
                pack_centroids_soa(cent, cent_soa, hn2);
                std::memset(sum, 0, sizeof(sum));
                std::memset(cnt, 0, sizeof(cnt));

                for (uint32_t n = 0u; n < n_train; ++n) {
                    const float *xn = sub.data() + size_t(n) * kGroupDim;
                    float best_half_d = 0.0f;
                    const uint32_t best_k = find_nearest_centroid_soa(xn, cent_soa, hn2, best_half_d);
                    pt_err[n] = std::max(0.0f, x_norm2[n] + 2.0f * best_half_d);
                    cnt[best_k] += 1u;
#if defined(__AVX__)
                    const __m256 vs = _mm256_add_ps(_mm256_load_ps(sum[best_k]), _mm256_loadu_ps(xn));
                    _mm256_store_ps(sum[best_k], vs);
#else
                    for (uint32_t r = 0u; r < kGroupDim; ++r) sum[best_k][r] += xn[r];
#endif
                }

                for (uint32_t k = 0u; k < kCentroids; ++k) {
                    if (cnt[k] > 0u) {
                        const float inv = 1.0f / float(cnt[k]);
                        for (uint32_t r = 0u; r < kGroupDim; ++r) cent[k][r] = sum[k][r] * inv;
                    } else if (n_train >= kCentroids) {
                        uint32_t worst_n = 0u;
                        float worst_e = -1.0f;
                        for (uint32_t n = 0u; n < n_train; ++n) {
                            if (pt_err[n] > worst_e) {
                                worst_e = pt_err[n];
                                worst_n = n;
                            }
                        }
                        if (worst_e >= 0.0f) {
                            std::memcpy(cent[k], sub.data() + size_t(worst_n) * kGroupDim, kGroupDim * sizeof(float));
                            pt_err[worst_n] = -1.0f;
                        }
                    }
                }
            }

            // Store canonical 64 KiB BF16 codebook, sync exact FP32 mirror, and pack SoA-16 search tables.
            for (uint32_t k = 0u; k < kCentroids; ++k) {
                for (uint32_t r = 0u; r < kGroupDim; ++r) {
                    const uint16_t bf = f32_to_bf16_scalar(cent[k][r]);
                    codebook_bf16_[m][k][r] = bf;
                    codebook_f32_[m][k][r] = bf16_to_f32_scalar(bf);
                }
            }
            pack_centroids_soa(codebook_f32_[m], codebook_soa_[m], half_norm2_[m]);
        }

        fitted_ = true;

        // 3. Encode ALL n_rows into codes_18b_ in parallel.
        ensure_code_capacity(n_rows);
        #pragma omp parallel for schedule(static) if (use_omp && n_rows >= 128u)
        for (uint32_t r = 0u; r < n_rows; ++r) {
            encode_fp4p_row_into(ik_fp4p + size_t(r) * kKvFp4pRowBytes,
                                 codes_18b_.data() + size_t(r) * kRowBytes);
        }
        n_encoded_ = n_rows;
    }

    // Encode one 128-dim FP32 key into 18 bytes (16 uint8 codes + 2 B FP16 RMS scale).
    void encode_row(const float *__restrict__ k128, uint8_t *__restrict__ dst18) const noexcept {
        const float ss = sum_sq_f32_avx512(k128, kDim);
        const float rms = std::min(std::sqrt(ss * (1.0f / float(kDim))), 65504.0f);
        const uint16_t rms_h = f32_to_fp16_scalar(rms);
        std::memcpy(dst18 + 16u, &rms_h, sizeof(uint16_t));
        const float rms_q = fp16_to_f32_scalar(rms_h);
        if (!(rms_q > 0.0f) || !std::isfinite(rms_q)) {
            std::memset(dst18, 0, kSubspaces);
            return;
        }

        alignas(64) float xw[kDim];
        scale_row128_copy(k128, 1.0f / rms_q, xw);

        for (uint32_t m = 0u; m < kSubspaces; ++m) {
            float best_d = 0.0f;
            dst18[m] = uint8_t(find_nearest_centroid_soa(xw + m * kGroupDim,
                                                         codebook_soa_[m], half_norm2_[m], best_d));
        }
    }

    // Reconstruct one 128-dim FP32 key from its 18-byte code.
    void decode_row(const uint8_t *__restrict__ src18, float *__restrict__ dst128) const noexcept {
        uint16_t rms_h = 0u;
        std::memcpy(&rms_h, src18 + 16u, sizeof(uint16_t));
        const float rms = fp16_to_f32_scalar(rms_h);
        if (!(rms > 0.0f) || !std::isfinite(rms)) {
            std::memset(dst128, 0, kDim * sizeof(float));
            return;
        }
        for (uint32_t m = 0u; m < kSubspaces; ++m) {
            const float *c = codebook_f32_[m][src18[m]];
            float *dst = dst128 + m * kGroupDim;
            for (uint32_t r = 0u; r < kGroupDim; ++r) {
                dst[r] = rms * c[r];
            }
        }
    }

    // Append a single FP32 128-dim key (no-op until codebook is fitted).
    void append_row(const float *k128) {
        if (!fitted_ || k128 == nullptr) return;
        const uint32_t r = n_encoded_;
        ensure_code_capacity(r + 1u);
        encode_row(k128, codes_18b_.data() + size_t(r) * kRowBytes);
        n_encoded_ = r + 1u;
    }

    // Append a single 80-byte kKvFp4p key row (no-op until codebook is fitted).
    void append_fp4p_row(const uint8_t *row80) {
        if (!fitted_ || row80 == nullptr) return;
        const uint32_t r = n_encoded_;
        ensure_code_capacity(r + 1u);
        encode_fp4p_row_into(row80, codes_18b_.data() + size_t(r) * kRowBytes);
        n_encoded_ = r + 1u;
    }

    // Ensure codes_18b_ is fitted and synced up to at least n_rows from ik_fp4p:
    //   - If !fitted_ and n_rows >= min_calib_rows: fits codebook and encodes [0 .. n_rows-1].
    //   - If fitted_ and n_rows > n_encoded_: incrementally encodes [n_encoded_ .. n_rows-1].
    // Returns true iff fitted and synced through n_rows.
    bool ensure_synced(const uint8_t *ik_fp4p, uint32_t n_rows,
                       uint32_t min_calib_rows = 0u,
                       uint32_t max_train = 4096u, int iters = 8) {
        if (ik_fp4p == nullptr) return false;
        if (!fitted_) {
            const uint32_t thresh = (min_calib_rows > 0u) ? min_calib_rows : min_calib_rows_;
            if (n_rows < thresh) return false;
            fit_from_fp4p(ik_fp4p, n_rows, max_train, iters);
            return fitted_;
        }
        if (n_rows > n_encoded_) {
            ensure_code_capacity(n_rows);
            const uint32_t start = n_encoded_;
            const uint32_t delta = n_rows - start;
            const bool use_omp = !omp_in_parallel() && (delta >= 128u);
            #pragma omp parallel for schedule(static) if (use_omp)
            for (uint32_t i = 0u; i < delta; ++i) {
                const uint32_t r = start + i;
                encode_fp4p_row_into(ik_fp4p + size_t(r) * kKvFp4pRowBytes,
                                     codes_18b_.data() + size_t(r) * kRowBytes);
            }
            n_encoded_ = n_rows;
        }
        return true;
    }

    // Full 128-dim L2-hot AVX-512 ADC LUT scoring (FP32 query input [32][128]).
    void score_all_128_lut_f32_avx512(const float *__restrict__ q_32h_f32,
                                      const float *__restrict__ w32,
                                      uint32_t n_rows,
                                      float *__restrict__ scores_out) const {
        if (n_rows == 0u || scores_out == nullptr) return;
        const uint32_t valid_n = fitted_ ? std::min(n_rows, n_encoded_) : 0u;
        if (valid_n < n_rows) {
            std::memset(scores_out + valid_n, 0, size_t(n_rows - valid_n) * sizeof(float));
        }
        if (valid_n == 0u || q_32h_f32 == nullptr) {
            if (valid_n > 0u) std::memset(scores_out, 0, size_t(valid_n) * sizeof(float));
            return;
        }

        alignas(64) float weights[kIdxHeads];
        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
            weights[h] = w32 ? w32[h] : 1.0f;
        }

        float *const lut_base = detail::tasq_live_scratch().ensure_lut();
        const uint8_t *const codes_base = codes_18b_.data();

        // Build one 32 KiB subspace LUT slice lut[m][0..255][0..31] (all 32 heads in 2 ZMMs).
        auto build_subspace_lut = [&](uint32_t m) noexcept {
            const uint32_t j0 = m * kGroupDim;
            float *const lut_m = lut_base + size_t(m) * (kCentroids * kIdxHeads);
#if defined(__AVX512F__)
            alignas(64) float q_soa[kGroupDim][kIdxHeads];
            for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                const float *qm = q_32h_f32 + size_t(h) * kDim + j0;
                q_soa[0][h] = qm[0]; q_soa[1][h] = qm[1];
                q_soa[2][h] = qm[2]; q_soa[3][h] = qm[3];
                q_soa[4][h] = qm[4]; q_soa[5][h] = qm[5];
                q_soa[6][h] = qm[6]; q_soa[7][h] = qm[7];
            }
            const __m512 q0_0 = _mm512_load_ps(q_soa[0] + 0u),  q1_0 = _mm512_load_ps(q_soa[0] + 16u);
            const __m512 q0_1 = _mm512_load_ps(q_soa[1] + 0u),  q1_1 = _mm512_load_ps(q_soa[1] + 16u);
            const __m512 q0_2 = _mm512_load_ps(q_soa[2] + 0u),  q1_2 = _mm512_load_ps(q_soa[2] + 16u);
            const __m512 q0_3 = _mm512_load_ps(q_soa[3] + 0u),  q1_3 = _mm512_load_ps(q_soa[3] + 16u);
            const __m512 q0_4 = _mm512_load_ps(q_soa[4] + 0u),  q1_4 = _mm512_load_ps(q_soa[4] + 16u);
            const __m512 q0_5 = _mm512_load_ps(q_soa[5] + 0u),  q1_5 = _mm512_load_ps(q_soa[5] + 16u);
            const __m512 q0_6 = _mm512_load_ps(q_soa[6] + 0u),  q1_6 = _mm512_load_ps(q_soa[6] + 16u);
            const __m512 q0_7 = _mm512_load_ps(q_soa[7] + 0u),  q1_7 = _mm512_load_ps(q_soa[7] + 16u);

            for (uint32_t c = 0u; c < kCentroids; ++c) {
                const float *cm = codebook_f32_[m][c];
                const __m512 vc0 = _mm512_set1_ps(cm[0]);
                const __m512 vc1 = _mm512_set1_ps(cm[1]);
                const __m512 vc2 = _mm512_set1_ps(cm[2]);
                const __m512 vc3 = _mm512_set1_ps(cm[3]);
                const __m512 vc4 = _mm512_set1_ps(cm[4]);
                const __m512 vc5 = _mm512_set1_ps(cm[5]);
                const __m512 vc6 = _mm512_set1_ps(cm[6]);
                const __m512 vc7 = _mm512_set1_ps(cm[7]);

                __m512 a0 = _mm512_mul_ps(q0_0, vc0);
                __m512 a1 = _mm512_mul_ps(q1_0, vc0);
                __m512 b0 = _mm512_mul_ps(q0_1, vc1);
                __m512 b1 = _mm512_mul_ps(q1_1, vc1);
                a0 = _mm512_fmadd_ps(q0_2, vc2, a0); a1 = _mm512_fmadd_ps(q1_2, vc2, a1);
                b0 = _mm512_fmadd_ps(q0_3, vc3, b0); b1 = _mm512_fmadd_ps(q1_3, vc3, b1);
                a0 = _mm512_fmadd_ps(q0_4, vc4, a0); a1 = _mm512_fmadd_ps(q1_4, vc4, a1);
                b0 = _mm512_fmadd_ps(q0_5, vc5, b0); b1 = _mm512_fmadd_ps(q1_5, vc5, b1);
                a0 = _mm512_fmadd_ps(q0_6, vc6, a0); a1 = _mm512_fmadd_ps(q1_6, vc6, a1);
                b0 = _mm512_fmadd_ps(q0_7, vc7, b0); b1 = _mm512_fmadd_ps(q1_7, vc7, b1);

                float *dst = lut_m + size_t(c) * kIdxHeads;
                _mm512_store_ps(dst + 0u,  _mm512_add_ps(a0, b0));
                _mm512_store_ps(dst + 16u, _mm512_add_ps(a1, b1));
            }
#else
            for (uint32_t c = 0u; c < kCentroids; ++c) {
                const float *cm = codebook_f32_[m][c];
                float *dst = lut_m + size_t(c) * kIdxHeads;
                for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                    const float *qm = q_32h_f32 + size_t(h) * kDim + j0;
                    dst[h] = ((qm[0] * cm[0] + qm[1] * cm[1]) + (qm[2] * cm[2] + qm[3] * cm[3])) +
                             ((qm[4] * cm[4] + qm[5] * cm[5]) + (qm[6] * cm[6] + qm[7] * cm[7]));
                }
            }
#endif
        };

        // Score row range [p_begin .. p_end) from L2-hot 512 KiB LUT.
        auto score_range = [&](uint32_t p_begin, uint32_t p_end) noexcept {
            const float *const l0  = lut_base + size_t(0u)  * 8192u;
            const float *const l1  = lut_base + size_t(1u)  * 8192u;
            const float *const l2  = lut_base + size_t(2u)  * 8192u;
            const float *const l3  = lut_base + size_t(3u)  * 8192u;
            const float *const l4  = lut_base + size_t(4u)  * 8192u;
            const float *const l5  = lut_base + size_t(5u)  * 8192u;
            const float *const l6  = lut_base + size_t(6u)  * 8192u;
            const float *const l7  = lut_base + size_t(7u)  * 8192u;
            const float *const l8  = lut_base + size_t(8u)  * 8192u;
            const float *const l9  = lut_base + size_t(9u)  * 8192u;
            const float *const l10 = lut_base + size_t(10u) * 8192u;
            const float *const l11 = lut_base + size_t(11u) * 8192u;
            const float *const l12 = lut_base + size_t(12u) * 8192u;
            const float *const l13 = lut_base + size_t(13u) * 8192u;
            const float *const l14 = lut_base + size_t(14u) * 8192u;
            const float *const l15 = lut_base + size_t(15u) * 8192u;
#if defined(__AVX512F__)
            const __m512 vzero = _mm512_setzero_ps();
            const __m512 vw0 = _mm512_load_ps(weights + 0u);
            const __m512 vw1 = _mm512_load_ps(weights + 16u);
            for (uint32_t p = p_begin; p < p_end; ++p) {
                const uint8_t *row = codes_base + size_t(p) * kRowBytes;
                if (p + 8u < p_end) {
                    _mm_prefetch(reinterpret_cast<const char *>(row + 8u * kRowBytes), _MM_HINT_T0);
                }
                uint16_t rms_h = 0u;
                std::memcpy(&rms_h, row + 16u, sizeof(uint16_t));
                const float sp = fp16_to_f32_scalar(rms_h);
                if (!(sp > 0.0f)) {
                    scores_out[p] = 0.0f;
                    continue;
                }
                const float *p0  = l0  + size_t(row[0])  * 32u;
                const float *p1  = l1  + size_t(row[1])  * 32u;
                const float *p2  = l2  + size_t(row[2])  * 32u;
                const float *p3  = l3  + size_t(row[3])  * 32u;
                const float *p4  = l4  + size_t(row[4])  * 32u;
                const float *p5  = l5  + size_t(row[5])  * 32u;
                const float *p6  = l6  + size_t(row[6])  * 32u;
                const float *p7  = l7  + size_t(row[7])  * 32u;
                const float *p8  = l8  + size_t(row[8])  * 32u;
                const float *p9  = l9  + size_t(row[9])  * 32u;
                const float *p10 = l10 + size_t(row[10]) * 32u;
                const float *p11 = l11 + size_t(row[11]) * 32u;
                const float *p12 = l12 + size_t(row[12]) * 32u;
                const float *p13 = l13 + size_t(row[13]) * 32u;
                const float *p14 = l14 + size_t(row[14]) * 32u;
                const float *p15 = l15 + size_t(row[15]) * 32u;

                __m512 a0 = _mm512_load_ps(p0 + 0u);
                __m512 a1 = _mm512_load_ps(p0 + 16u);
                __m512 b0 = _mm512_load_ps(p1 + 0u);
                __m512 b1 = _mm512_load_ps(p1 + 16u);

                a0 = _mm512_add_ps(a0, _mm512_load_ps(p2  + 0u));  a1 = _mm512_add_ps(a1, _mm512_load_ps(p2  + 16u));
                b0 = _mm512_add_ps(b0, _mm512_load_ps(p3  + 0u));  b1 = _mm512_add_ps(b1, _mm512_load_ps(p3  + 16u));
                a0 = _mm512_add_ps(a0, _mm512_load_ps(p4  + 0u));  a1 = _mm512_add_ps(a1, _mm512_load_ps(p4  + 16u));
                b0 = _mm512_add_ps(b0, _mm512_load_ps(p5  + 0u));  b1 = _mm512_add_ps(b1, _mm512_load_ps(p5  + 16u));
                a0 = _mm512_add_ps(a0, _mm512_load_ps(p6  + 0u));  a1 = _mm512_add_ps(a1, _mm512_load_ps(p6  + 16u));
                b0 = _mm512_add_ps(b0, _mm512_load_ps(p7  + 0u));  b1 = _mm512_add_ps(b1, _mm512_load_ps(p7  + 16u));
                a0 = _mm512_add_ps(a0, _mm512_load_ps(p8  + 0u));  a1 = _mm512_add_ps(a1, _mm512_load_ps(p8  + 16u));
                b0 = _mm512_add_ps(b0, _mm512_load_ps(p9  + 0u));  b1 = _mm512_add_ps(b1, _mm512_load_ps(p9  + 16u));
                a0 = _mm512_add_ps(a0, _mm512_load_ps(p10 + 0u));  a1 = _mm512_add_ps(a1, _mm512_load_ps(p10 + 16u));
                b0 = _mm512_add_ps(b0, _mm512_load_ps(p11 + 0u));  b1 = _mm512_add_ps(b1, _mm512_load_ps(p11 + 16u));
                a0 = _mm512_add_ps(a0, _mm512_load_ps(p12 + 0u));  a1 = _mm512_add_ps(a1, _mm512_load_ps(p12 + 16u));
                b0 = _mm512_add_ps(b0, _mm512_load_ps(p13 + 0u));  b1 = _mm512_add_ps(b1, _mm512_load_ps(p13 + 16u));
                a0 = _mm512_add_ps(a0, _mm512_load_ps(p14 + 0u));  a1 = _mm512_add_ps(a1, _mm512_load_ps(p14 + 16u));
                b0 = _mm512_add_ps(b0, _mm512_load_ps(p15 + 0u));  b1 = _mm512_add_ps(b1, _mm512_load_ps(p15 + 16u));

                a0 = _mm512_max_ps(_mm512_add_ps(a0, b0), vzero);
                a1 = _mm512_max_ps(_mm512_add_ps(a1, b1), vzero);
                const __m512 ws = _mm512_fmadd_ps(a0, vw0, _mm512_mul_ps(a1, vw1));
                scores_out[p] = sp * _mm512_reduce_add_ps(ws);
            }
#else
            (void)l0; (void)l1; (void)l2; (void)l3; (void)l4; (void)l5; (void)l6; (void)l7;
            (void)l8; (void)l9; (void)l10; (void)l11; (void)l12; (void)l13; (void)l14; (void)l15;
            for (uint32_t p = p_begin; p < p_end; ++p) {
                const uint8_t *row = codes_base + size_t(p) * kRowBytes;
                uint16_t rms_h = 0u;
                std::memcpy(&rms_h, row + 16u, sizeof(uint16_t));
                const float sp = fp16_to_f32_scalar(rms_h);
                if (!(sp > 0.0f)) {
                    scores_out[p] = 0.0f;
                    continue;
                }
                float total = 0.0f;
                for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                    float d = 0.0f;
                    for (uint32_t m = 0u; m < kSubspaces; ++m) {
                        d += lut_base[(size_t(m) * kCentroids + row[m]) * kIdxHeads + h];
                    }
                    if (d > 0.0f) total += d * weights[h];
                }
                scores_out[p] = sp * total;
            }
#endif
        };

        // Fuse LUT build + full-context scan into a single OpenMP parallel region when large.
        if (valid_n >= 4096u && !omp_in_parallel()) {
            #pragma omp parallel
            {
                #pragma omp for schedule(static)
                for (uint32_t m = 0u; m < kSubspaces; ++m) {
                    build_subspace_lut(m);
                }
                const int tid = omp_get_thread_num();
                const int nth = omp_get_num_threads();
                const uint32_t p0 = uint32_t((uint64_t(valid_n) * uint64_t(tid)) / uint64_t(nth));
                const uint32_t p1 = uint32_t((uint64_t(valid_n) * uint64_t(tid + 1)) / uint64_t(nth));
                score_range(p0, p1);
            }
        } else {
            for (uint32_t m = 0u; m < kSubspaces; ++m) {
                build_subspace_lut(m);
            }
            score_range(0u, valid_n);
        }
    }

    // Full 128-dim L2-hot AVX-512 ADC LUT scoring (BF16 query input [32][128]).
    void score_all_128_lut_avx512(const uint16_t *__restrict__ q_32h_bf16,
                                  const float *__restrict__ w32,
                                  uint32_t n_rows,
                                  float *__restrict__ scores_out) const {
        if (n_rows == 0u || scores_out == nullptr) return;
        if (q_32h_bf16 == nullptr) {
            std::memset(scores_out, 0, size_t(n_rows) * sizeof(float));
            return;
        }
        alignas(64) float q_f32[kIdxHeads * kDim];
        bf16_to_f32_avx512(q_32h_bf16, q_f32, size_t(kIdxHeads) * kDim);
        score_all_128_lut_f32_avx512(q_f32, w32, n_rows, scores_out);
    }

    // Exact AVX512_BF16 kKvFp4p scorer over a candidate list (or [0..n_cand-1] when cand_rows == nullptr).
    // Bit-exact with kv_fp4.h::index_score_fp4p_one_query_avx512 while keeping unpacked kk[128] in 4 ZMMs.
    static void score_fp4p_candidates_avx512(const uint16_t *__restrict__ q_32h_bf16,
                                             const float *__restrict__ w32,
                                             const uint8_t *__restrict__ ik_fp4p,
                                             const uint32_t *__restrict__ cand_rows,
                                             uint32_t n_cand,
                                             float *__restrict__ scores_out) noexcept {
        if (n_cand == 0u || scores_out == nullptr) return;
        alignas(64) float weights[kIdxHeads];
        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
            weights[h] = w32 ? w32[h] : 1.0f;
        }

        const bool use_omp = !omp_in_parallel() && (n_cand >= 256u);
        #pragma omp parallel for schedule(static) if (use_omp)
        for (uint32_t idx = 0u; idx < n_cand; ++idx) {
            const uint32_t r = cand_rows ? cand_rows[idx] : idx;
            if (idx + 4u < n_cand) {
                const uint32_t next_r = cand_rows ? cand_rows[idx + 4u] : (idx + 4u);
                _mm_prefetch(reinterpret_cast<const char *>(ik_fp4p + size_t(next_r) * kKvFp4pRowBytes), _MM_HINT_T0);
            }
            alignas(64) uint16_t kk[kDim];
            dequantize_ik_fp4p_row128_bf16(ik_fp4p + size_t(r) * kKvFp4pRowBytes, kk);

            float s = 0.0f;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
            const __m512bh vk0 = reinterpret_cast<__m512bh>(_mm512_load_si512(kk + 0u));
            const __m512bh vk1 = reinterpret_cast<__m512bh>(_mm512_load_si512(kk + 32u));
            const __m512bh vk2 = reinterpret_cast<__m512bh>(_mm512_load_si512(kk + 64u));
            const __m512bh vk3 = reinterpret_cast<__m512bh>(_mm512_load_si512(kk + 96u));
            const __m512 vz = _mm512_setzero_ps();

            for (uint32_t h = 0u; h < kIdxHeads; h += 4u) {
                const uint16_t *qh0 = q_32h_bf16 + size_t(h + 0u) * kDim;
                const uint16_t *qh1 = q_32h_bf16 + size_t(h + 1u) * kDim;
                const uint16_t *qh2 = q_32h_bf16 + size_t(h + 2u) * kDim;
                const uint16_t *qh3 = q_32h_bf16 + size_t(h + 3u) * kDim;

                __m512 a00 = _mm512_dpbf16_ps(vz, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh0 + 0u)),  vk0);
                __m512 a01 = _mm512_dpbf16_ps(vz, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh0 + 32u)), vk1);
                __m512 a10 = _mm512_dpbf16_ps(vz, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh1 + 0u)),  vk0);
                __m512 a11 = _mm512_dpbf16_ps(vz, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh1 + 32u)), vk1);
                __m512 a20 = _mm512_dpbf16_ps(vz, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh2 + 0u)),  vk0);
                __m512 a21 = _mm512_dpbf16_ps(vz, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh2 + 32u)), vk1);
                __m512 a30 = _mm512_dpbf16_ps(vz, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh3 + 0u)),  vk0);
                __m512 a31 = _mm512_dpbf16_ps(vz, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh3 + 32u)), vk1);

                a00 = _mm512_dpbf16_ps(a00, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh0 + 64u)), vk2);
                a01 = _mm512_dpbf16_ps(a01, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh0 + 96u)), vk3);
                a10 = _mm512_dpbf16_ps(a10, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh1 + 64u)), vk2);
                a11 = _mm512_dpbf16_ps(a11, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh1 + 96u)), vk3);
                a20 = _mm512_dpbf16_ps(a20, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh2 + 64u)), vk2);
                a21 = _mm512_dpbf16_ps(a21, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh2 + 96u)), vk3);
                a30 = _mm512_dpbf16_ps(a30, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh3 + 64u)), vk2);
                a31 = _mm512_dpbf16_ps(a31, reinterpret_cast<__m512bh>(_mm512_loadu_si512(qh3 + 96u)), vk3);

                const float d0 = _mm512_reduce_add_ps(_mm512_add_ps(a00, a01));
                const float d1 = _mm512_reduce_add_ps(_mm512_add_ps(a10, a11));
                const float d2 = _mm512_reduce_add_ps(_mm512_add_ps(a20, a21));
                const float d3 = _mm512_reduce_add_ps(_mm512_add_ps(a30, a31));

                if (d0 > 0.0f) s += d0 * weights[h + 0u];
                if (d1 > 0.0f) s += d1 * weights[h + 1u];
                if (d2 > 0.0f) s += d2 * weights[h + 2u];
                if (d3 > 0.0f) s += d3 * weights[h + 3u];
            }
#else
            for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                const float d = dot_bf16_128_avx512(q_32h_bf16 + size_t(h) * kDim, kk);
                if (d > 0.0f) s += d * weights[h];
            }
#endif
            scores_out[idx] = s;
        }
    }

    // Two-Stage High-Recall Top-K selection:
    //   - Stage 1: L2-hot TaSQ-128 ADC LUT scan over all n_rows -> exact O(N) top-M selection
    //              (AVX-512 sample-quantile pre-filter + exact parallel nth_element fallback).
    //   - Stage 2: If rerank_m > 0 (and ik_fp4p != nullptr), re-scores the M Stage-1 candidates
    //              plus the most recent tail_keep rows against exact kKvFp4p -> top-topk ascending.
    //   - If rerank_m == 0 (or ik_fp4p == nullptr), directly returns Stage-1 top-topk ascending.
    // Uses thread-local reusable scratch buffers (zero steady-state heap allocations).
    uint32_t select_topk_two_stage(const uint16_t *q_32h_bf16, const float *w32,
                                   const uint8_t *ik_fp4p, uint32_t n_rows,
                                   uint32_t topk, uint32_t rerank_m,
                                   uint32_t *out_indices_asc,
                                   uint32_t tail_keep = kDefaultTailKeep) const {
        if (n_rows == 0u || topk == 0u || out_indices_asc == nullptr) return 0u;
        if (n_rows <= topk) {
            for (uint32_t r = 0u; r < n_rows; ++r) out_indices_asc[r] = r;
            return n_rows;
        }

        auto &sc = detail::tasq_live_scratch();
        auto item_better = [](const detail::TasqStageItem &a, const detail::TasqStageItem &b) noexcept {
            return a.key > b.key || (a.key == b.key && a.row < b.row);
        };

        const bool want_stage2 = (rerank_m > 0u) && (ik_fp4p != nullptr);
        const uint32_t M = std::min(n_rows, std::max(topk, rerank_m));

        // Direct exact kKvFp4p path if codebook isn't fitted yet or Stage-2 budget already covers all rows.
        if ((want_stage2 && M >= n_rows) || (!fitted_ && ik_fp4p != nullptr)) {
            sc.ensure_stage2(n_rows);
            score_fp4p_candidates_avx512(q_32h_bf16, w32, ik_fp4p, nullptr, n_rows, sc.s2_scores.data());
            select_topm_fast(sc.s2_scores.data(), n_rows, topk, sc, out_indices_asc);
            std::sort(out_indices_asc, out_indices_asc + topk);
            return topk;
        }

        // Stage-1-only path (rerank_m == 0 or no ik_fp4p provided).
        if (!want_stage2) {
            sc.ensure_stage1(n_rows);
            score_all_128_lut_avx512(q_32h_bf16, w32, n_rows, sc.s1_scores.data());
            select_topm_fast(sc.s1_scores.data(), n_rows, topk, sc, out_indices_asc);
            std::sort(out_indices_asc, out_indices_asc + topk);
            return topk;
        }

        // Two-stage path (fitted_ && want_stage2 && M < n_rows):
        // Partition [0 .. n_rows) into disjoint head [0 .. tail_start) and recent tail [tail_start .. n_rows).
        // Any unsynced rows [n_encoded_ .. n_rows) are automatically included in the exact Stage-2 tail.
        const uint32_t s1_avail = std::min(n_rows, n_encoded_);
        const uint32_t recent_start = (n_rows > tail_keep) ? (n_rows - tail_keep) : 0u;
        const uint32_t tail_start = std::min(recent_start, s1_avail);
        const uint32_t n_head = tail_start;
        const uint32_t n_tail = n_rows - tail_start;

        // Pick enough head candidates so Stage 2 evaluates at least max(M, topk + n_tail) total candidates
        // when M is near topk, and exactly M total candidates in the standard M >= topk + n_tail regime.
        const uint32_t n_head_pick = (n_head == 0u)
                                         ? 0u
                                         : std::min(n_head,
                                                    (M > n_tail && (M - n_tail) >= topk) ? (M - n_tail) : M);
        const uint32_t n_cand = n_head_pick + n_tail;

        // If tail + unsynced rows already cover the full context, score all rows directly in Stage 2.
        if (n_cand >= n_rows) {
            sc.ensure_stage2(n_rows);
            score_fp4p_candidates_avx512(q_32h_bf16, w32, ik_fp4p, nullptr, n_rows, sc.s2_scores.data());
            select_topm_fast(sc.s2_scores.data(), n_rows, topk, sc, out_indices_asc);
            std::sort(out_indices_asc, out_indices_asc + topk);
            return topk;
        }

        // Stage 1: Score head [0 .. n_head) with L2-hot TaSQ-128 LUT and select top n_head_pick.
        sc.ensure_stage1(n_head);
        sc.ensure_stage2(n_cand);
        uint32_t *cand = sc.cand_rows.data();

        if (n_head_pick > 0u) {
            score_all_128_lut_avx512(q_32h_bf16, w32, n_head, sc.s1_scores.data());
            if (n_head_pick < n_head) {
                select_topm_fast(sc.s1_scores.data(), n_head, n_head_pick, sc, cand);
                // Sort head candidate IDs ascending for forward-streaming DDR5 prefetch during Stage 2.
                std::sort(cand, cand + n_head_pick);
            } else {
                for (uint32_t i = 0u; i < n_head_pick; ++i) cand[i] = i;
            }
        }

        // Append disjoint recent tail [tail_start .. n_rows) in ascending order (zero duplicates).
        for (uint32_t i = 0u; i < n_tail; ++i) {
            cand[n_head_pick + i] = tail_start + i;
        }

        // Stage 2: Exact kKvFp4p scoring on the n_cand candidates -> final top-topk ascending.
        score_fp4p_candidates_avx512(q_32h_bf16, w32, ik_fp4p, cand, n_cand, sc.s2_scores.data());
        sc.ensure_items(n_cand);
        detail::TasqStageItem *items = sc.items.data();
        const float *s2 = sc.s2_scores.data();
        for (uint32_t i = 0u; i < n_cand; ++i) {
            items[i] = {float_order_key(s2[i]), cand[i]};
        }
        std::nth_element(items, items + topk, items + n_cand, item_better);
        for (uint32_t i = 0u; i < topk; ++i) out_indices_asc[i] = items[i].row;
        std::sort(out_indices_asc, out_indices_asc + topk);
        return topk;
    }

private:
    // Exact O(N) top-K row ID selector (score descending, row_id ascending) over scores[0..N-1].
    // Uses a deterministic sample-quantile AVX-512 pre-filter when N >= 8192 and 4*K <= N,
    // guaranteeing bit-exact global top-K with an exact parallel nth_element fallback.
    static void select_topm_fast(const float *__restrict__ scores, uint32_t n, uint32_t k,
                                 detail::TasqLiveScratch &sc, uint32_t *__restrict__ out_rows) {
        auto item_better = [](const detail::TasqStageItem &a, const detail::TasqStageItem &b) noexcept {
            return a.key > b.key || (a.key == b.key && a.row < b.row);
        };

        if (n <= k) {
            for (uint32_t i = 0u; i < n; ++i) out_rows[i] = i;
            return;
        }

        const bool can_omp = !omp_in_parallel() && (n >= 8192u);

        // Fast exact sample-quantile pre-filter (eliminates >95% of rows in ~10 us with AVX-512).
        if (n >= 8192u && uint64_t(k) * 4u <= uint64_t(n)) {
            constexpr uint32_t kSamples = 2048u;
            alignas(64) float sample_vals[kSamples];
            for (uint32_t i = 0u; i < kSamples; ++i) {
                const uint32_t idx = uint32_t((uint64_t(i) * uint64_t(n - 1u)) / uint64_t(kSamples - 1u));
                sample_vals[i] = scores[idx];
            }
            const uint32_t q_rank = std::min(
                kSamples - 1u,
                uint32_t((uint64_t(k) * uint64_t(kSamples) * 5u) / (uint64_t(n) * 2u) + 32u));
            std::nth_element(sample_vals, sample_vals + q_rank, sample_vals + kSamples,
                             [](float a, float b) noexcept {
                                 return float_order_key(a) > float_order_key(b);
                             });
            const float tau = sample_vals[q_rank];

            if (!std::isnan(tau)) {
                constexpr uint32_t kMaxThreads = 256u;
                const uint32_t nth = can_omp
                                         ? std::min<uint32_t>(kMaxThreads, uint32_t(std::max(1, omp_get_max_threads())))
                                         : 1u;
                const uint32_t cap = std::max<uint32_t>(4096u, (k * 8u) / nth + 256u);
                sc.ensure_items(size_t(nth) * cap);
                detail::TasqStageItem *const all_buf = sc.items.data();

                uint32_t counts[kMaxThreads]{};
                uint8_t overflows[kMaxThreads]{};

                auto scan_slice = [&](uint32_t tid, uint32_t n_threads) noexcept {
                    const uint32_t p0 = uint32_t((uint64_t(n) * uint64_t(tid)) / uint64_t(n_threads));
                    const uint32_t p1 = uint32_t((uint64_t(n) * uint64_t(tid + 1u)) / uint64_t(n_threads));
                    detail::TasqStageItem *const my_buf = all_buf + size_t(tid) * cap;
                    uint32_t cnt = 0u;
                    bool ovf = false;
                    uint32_t r = p0;
#if defined(__AVX512F__)
                    const __m512 vtau = _mm512_set1_ps(tau);
                    for (; r + 16u <= p1; r += 16u) {
                        uint32_t mask = uint32_t(_mm512_cmp_ps_mask(_mm512_loadu_ps(scores + r), vtau, _CMP_NLT_UQ));
                        while (mask != 0u) {
                            const uint32_t lane = uint32_t(std::countr_zero(mask));
                            mask &= (mask - 1u);
                            if (__builtin_expect(cnt >= cap, 0)) {
                                ovf = true;
                                break;
                            }
                            const uint32_t pos = r + lane;
                            my_buf[cnt++] = {float_order_key(scores[pos]), pos};
                        }
                        if (__builtin_expect(ovf, 0)) break;
                    }
#endif
                    for (; !ovf && r < p1; ++r) {
                        if (!(scores[r] < tau)) {
                            if (__builtin_expect(cnt >= cap, 0)) {
                                ovf = true;
                                break;
                            }
                            my_buf[cnt++] = {float_order_key(scores[r]), r};
                        }
                    }
                    counts[tid] = cnt;
                    overflows[tid] = ovf ? 1u : 0u;
                };

                uint32_t active_threads = 1u;
                if (can_omp && nth > 1u) {
                    #pragma omp parallel num_threads(int(nth))
                    {
                        const uint32_t tid = uint32_t(omp_get_thread_num());
                        const uint32_t nt = uint32_t(omp_get_num_threads());
                        if (tid == 0u) active_threads = nt;
                        scan_slice(tid, nt);
                    }
                } else {
                    scan_slice(0u, 1u);
                }

                bool any_ovf = false;
                uint32_t total = 0u;
                for (uint32_t t = 0u; t < active_threads; ++t) {
                    if (overflows[t]) any_ovf = true;
                    total += counts[t];
                }

                // Exact guarantee: every excluded row has key < key(tau), so if total >= k and !any_ovf,
                // the top-k of the surviving set is 100% bit-identical to the global top-k!
                if (!any_ovf && total >= k) {
                    uint32_t write_pos = counts[0];
                    for (uint32_t t = 1u; t < active_threads; ++t) {
                        if (counts[t] > 0u) {
                            std::memmove(all_buf + write_pos, all_buf + size_t(t) * cap,
                                         size_t(counts[t]) * sizeof(detail::TasqStageItem));
                            write_pos += counts[t];
                        }
                    }
                    if (total > k) {
                        std::nth_element(all_buf, all_buf + k, all_buf + total, item_better);
                    }
                    for (uint32_t i = 0u; i < k; ++i) out_rows[i] = all_buf[i].row;
                    return;
                }
            }
        }

        // Exact fallback: parallel per-thread nth_element + merge when large, single nth_element when small.
        sc.ensure_items(n);
        detail::TasqStageItem *const items = sc.items.data();

        if (can_omp) {
            constexpr uint32_t kMaxThreads = 256u;
            uint32_t active_threads = 1u;
            const uint32_t max_nth = std::min<uint32_t>(kMaxThreads, uint32_t(std::max(1, omp_get_max_threads())));
            uint32_t chunk_beg[kMaxThreads]{};
            uint32_t chunk_take[kMaxThreads]{};

            #pragma omp parallel num_threads(int(max_nth))
            {
                const uint32_t tid = uint32_t(omp_get_thread_num());
                const uint32_t nt = uint32_t(omp_get_num_threads());
                if (tid == 0u) active_threads = nt;
                const uint32_t p0 = uint32_t((uint64_t(n) * uint64_t(tid)) / uint64_t(nt));
                const uint32_t p1 = uint32_t((uint64_t(n) * uint64_t(tid + 1u)) / uint64_t(nt));
                const uint32_t len = p1 - p0;
                for (uint32_t r = p0; r < p1; ++r) {
                    items[r] = {float_order_key(scores[r]), r};
                }
                const uint32_t take = std::min(len, k);
                if (take < len) {
                    std::nth_element(items + p0, items + p0 + take, items + p1, item_better);
                }
                chunk_beg[tid] = p0;
                chunk_take[tid] = take;
            }

            uint32_t merged = chunk_take[0];
            for (uint32_t t = 1u; t < active_threads; ++t) {
                if (chunk_take[t] > 0u) {
                    std::memmove(items + merged, items + chunk_beg[t],
                                 size_t(chunk_take[t]) * sizeof(detail::TasqStageItem));
                    merged += chunk_take[t];
                }
            }
            if (merged > k) {
                std::nth_element(items, items + k, items + merged, item_better);
            }
            for (uint32_t i = 0u; i < k; ++i) out_rows[i] = items[i].row;
            return;
        }

        for (uint32_t r = 0u; r < n; ++r) {
            items[r] = {float_order_key(scores[r]), r};
        }
        std::nth_element(items, items + k, items + n, item_better);
        for (uint32_t i = 0u; i < k; ++i) out_rows[i] = items[i].row;
    }
    void ensure_code_capacity(uint32_t target_rows) {
        const size_t need = size_t(target_rows) * kRowBytes;
        if (codes_18b_.capacity() < need) {
            const size_t min_cap = size_t(4096u) * kRowBytes;
            const size_t grown = std::max({need, codes_18b_.capacity() * 2u, min_cap});
            codes_18b_.reserve(grown);
        }
        if (codes_18b_.size() < need) {
            codes_18b_.resize(need);
        }
    }

    inline void encode_fp4p_row_into(const uint8_t *__restrict__ src80,
                                     uint8_t *__restrict__ dst18) const noexcept {
        alignas(64) float k128[kDim];
        dequantize_ik_fp4p_row128_f32(src80, k128);
        encode_row(k128, dst18);
    }

    static inline void scale_row128_inplace(float *__restrict__ x, float s) noexcept {
#if defined(__AVX512F__)
        const __m512 vs = _mm512_set1_ps(s);
        for (uint32_t i = 0u; i < kDim; i += 16u) {
            _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vs));
        }
#else
        for (uint32_t i = 0u; i < kDim; ++i) x[i] *= s;
#endif
    }

    static inline void scale_row128_copy(const float *__restrict__ src, float s,
                                         float *__restrict__ dst) noexcept {
#if defined(__AVX512F__)
        const __m512 vs = _mm512_set1_ps(s);
        for (uint32_t i = 0u; i < kDim; i += 16u) {
            _mm512_store_ps(dst + i, _mm512_mul_ps(_mm512_loadu_ps(src + i), vs));
        }
#else
        for (uint32_t i = 0u; i < kDim; ++i) dst[i] = src[i] * s;
#endif
    }

    // Pack AoS centroids [256][8] -> SoA-16 [16][8][16] + half_norm2 [256] (0.5 * ||c||^2).
    static inline void pack_centroids_soa(const float (&cent)[kCentroids][kGroupDim],
                                          float (&cent_soa)[kSoaBlocks][kGroupDim][16u],
                                          float (&half_norm2)[kCentroids]) noexcept {
        for (uint32_t b = 0u; b < kSoaBlocks; ++b) {
            for (uint32_t l = 0u; l < 16u; ++l) {
                const uint32_t k = b * 16u + l;
                float n2 = 0.0f;
                for (uint32_t r = 0u; r < kGroupDim; ++r) {
                    const float v = cent[k][r];
                    cent_soa[b][r][l] = v;
                    n2 += v * v;
                }
                half_norm2[k] = 0.5f * n2;
            }
        }
    }

    // Pure-FMA AVX-512 nearest-centroid search minimizing (0.5 * ||c||^2 - x · c) over all 256 centroids.
    // Returns argmin k in [0..255] with deterministic smallest-index tie-breaking.
    static inline uint32_t find_nearest_centroid_soa(const float *__restrict__ x8,
                                                     const float (&cent_soa)[kSoaBlocks][kGroupDim][16u],
                                                     const float (&half_norm2)[kCentroids],
                                                     float &best_half_d_out) noexcept {
#if defined(__AVX512F__)
        const __m512 vx0 = _mm512_set1_ps(x8[0]);
        const __m512 vx1 = _mm512_set1_ps(x8[1]);
        const __m512 vx2 = _mm512_set1_ps(x8[2]);
        const __m512 vx3 = _mm512_set1_ps(x8[3]);
        const __m512 vx4 = _mm512_set1_ps(x8[4]);
        const __m512 vx5 = _mm512_set1_ps(x8[5]);
        const __m512 vx6 = _mm512_set1_ps(x8[6]);
        const __m512 vx7 = _mm512_set1_ps(x8[7]);

        __m512 best_v0 = _mm512_set1_ps(std::numeric_limits<float>::max());
        __m512 best_v1 = best_v0;
        __m512i best_i0 = _mm512_setzero_si512();
        __m512i best_i1 = _mm512_setzero_si512();
        __m512i idx0 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        __m512i idx1 = _mm512_add_epi32(idx0, _mm512_set1_epi32(16));
        const __m512i step32 = _mm512_set1_epi32(32);

        for (uint32_t b = 0u; b < kSoaBlocks; b += 2u) {
            const float (*c0)[16u] = cent_soa[b + 0u];
            const float (*c1)[16u] = cent_soa[b + 1u];

            __m512 d0 = _mm512_load_ps(half_norm2 + (b + 0u) * 16u);
            __m512 d1 = _mm512_load_ps(half_norm2 + (b + 1u) * 16u);
            d0 = _mm512_fnmadd_ps(vx0, _mm512_load_ps(c0[0]), d0);
            d1 = _mm512_fnmadd_ps(vx0, _mm512_load_ps(c1[0]), d1);
            d0 = _mm512_fnmadd_ps(vx1, _mm512_load_ps(c0[1]), d0);
            d1 = _mm512_fnmadd_ps(vx1, _mm512_load_ps(c1[1]), d1);
            d0 = _mm512_fnmadd_ps(vx2, _mm512_load_ps(c0[2]), d0);
            d1 = _mm512_fnmadd_ps(vx2, _mm512_load_ps(c1[2]), d1);
            d0 = _mm512_fnmadd_ps(vx3, _mm512_load_ps(c0[3]), d0);
            d1 = _mm512_fnmadd_ps(vx3, _mm512_load_ps(c1[3]), d1);
            d0 = _mm512_fnmadd_ps(vx4, _mm512_load_ps(c0[4]), d0);
            d1 = _mm512_fnmadd_ps(vx4, _mm512_load_ps(c1[4]), d1);
            d0 = _mm512_fnmadd_ps(vx5, _mm512_load_ps(c0[5]), d0);
            d1 = _mm512_fnmadd_ps(vx5, _mm512_load_ps(c1[5]), d1);
            d0 = _mm512_fnmadd_ps(vx6, _mm512_load_ps(c0[6]), d0);
            d1 = _mm512_fnmadd_ps(vx6, _mm512_load_ps(c1[6]), d1);
            d0 = _mm512_fnmadd_ps(vx7, _mm512_load_ps(c0[7]), d0);
            d1 = _mm512_fnmadd_ps(vx7, _mm512_load_ps(c1[7]), d1);

            const __mmask16 m0 = _mm512_cmp_ps_mask(d0, best_v0, _CMP_LT_OQ);
            const __mmask16 m1 = _mm512_cmp_ps_mask(d1, best_v1, _CMP_LT_OQ);
            best_v0 = _mm512_mask_mov_ps(best_v0, m0, d0);
            best_i0 = _mm512_mask_mov_epi32(best_i0, m0, idx0);
            best_v1 = _mm512_mask_mov_ps(best_v1, m1, d1);
            best_i1 = _mm512_mask_mov_epi32(best_i1, m1, idx1);

            idx0 = _mm512_add_epi32(idx0, step32);
            idx1 = _mm512_add_epi32(idx1, step32);
        }

        const __mmask16 lt = _mm512_cmp_ps_mask(best_v1, best_v0, _CMP_LT_OQ);
        const __mmask16 eq = _mm512_cmp_ps_mask(best_v1, best_v0, _CMP_EQ_OQ);
        const __mmask16 li = _mm512_cmplt_epu32_mask(best_i1, best_i0);
        const __mmask16 take1 = lt | (eq & li);
        const __m512 bv = _mm512_mask_mov_ps(best_v0, take1, best_v1);
        const __m512i bi = _mm512_mask_mov_epi32(best_i0, take1, best_i1);

        const float min_v = _mm512_reduce_min_ps(bv);
        const __mmask16 meq = _mm512_cmp_ps_mask(bv, _mm512_set1_ps(min_v), _CMP_EQ_OQ);
        if (__builtin_expect(meq == 0, 0)) {
            best_half_d_out = 0.0f;
            return 0u;
        }
        best_half_d_out = min_v;
        return uint32_t(_mm512_mask_reduce_min_epi32(meq, bi));
#else
        float best_v = std::numeric_limits<float>::max();
        uint32_t best_k = 0u;
        for (uint32_t b = 0u; b < kSoaBlocks; ++b) {
            for (uint32_t l = 0u; l < 16u; ++l) {
                const uint32_t k = b * 16u + l;
                float d = half_norm2[k];
                for (uint32_t r = 0u; r < kGroupDim; ++r) {
                    d -= x8[r] * cent_soa[b][r][l];
                }
                if (d < best_v) {
                    best_v = d;
                    best_k = k;
                }
            }
        }
        best_half_d_out = best_v;
        return best_k;
#endif
    }

    alignas(64) float    codebook_f32_[kSubspaces][kCentroids][kGroupDim];      // 128 KiB FP32 codebook
    alignas(64) uint16_t codebook_bf16_[kSubspaces][kCentroids][kGroupDim];     // 64 KiB canonical BF16 codebook
    alignas(64) float    codebook_soa_[kSubspaces][kSoaBlocks][kGroupDim][16u]; // 128 KiB SoA-16 FMA search layout
    alignas(64) float    half_norm2_[kSubspaces][kCentroids];                   // 16 KiB precomputed 0.5 * ||c||^2
    std::vector<uint8_t> codes_18b_;                                            // [n_encoded_ * 18] B L3-resident codes
    uint32_t             n_encoded_ = 0u;
    uint32_t             min_calib_rows_ = kDefaultMinCalibRows;
    bool                 fitted_ = false;
};

} // namespace moduqb2
