// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Two-Stage 0.50 bpw PQ Coarse Retrieval Index (LoopVQ arXiv:2611.05304).
// K=16 (4-bit nibbles), G=8 dims/subspace -> 32 B/row for 512-dim MLA or 8 B/row for 128-dim GQA,
// powered by Zen 5 AVX-512 vpshufb (_mm512_shuffle_epi8) 64-way FastScan (zero cache gathers).
#pragma once

#include "cpu_simd.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace moduqb2 {

class Pq4FastScanIndex {
public:
    static constexpr uint32_t kCentroids = 16u; // 4-bit nibble per subspace
    static constexpr uint32_t kGroupDim  = 8u;  // 8 dims per subspace -> 0.50 bpw
    static constexpr uint32_t kBlockRows = 64u; // 64 rows per ZMM FastScan block

    explicit Pq4FastScanIndex(uint32_t dim = 512u)
        : dim_(dim),
          n_subspaces_(dim / kGroupDim),
          bytes_per_row_(dim / (2u * kGroupDim)) {
        if (dim < 16u || (dim % 16u) != 0u) {
            throw std::invalid_argument("Pq4FastScanIndex: dim must be a positive multiple of 16");
        }
        codebook_.assign(size_t(n_subspaces_) * kCentroids * kGroupDim, 0.0f);
    }

    uint32_t dim() const noexcept { return dim_; }
    uint32_t num_subspaces() const noexcept { return n_subspaces_; }
    uint32_t bytes_per_row() const noexcept { return bytes_per_row_; } // 32 B for dim=512, 8 B for dim=128
    uint32_t num_rows() const noexcept { return n_rows_; }
    size_t   codebook_bytes() const noexcept { return codebook_.size() * sizeof(float); }
    size_t   index_bytes() const noexcept { return codes_blk64_.size(); }
    bool     is_fitted() const noexcept { return fitted_; }
    const uint8_t *codes_blk64_data() const noexcept { return codes_blk64_.data(); }

    void clear() noexcept {
        n_rows_ = 0u;
        codes_blk64_.clear();
    }

    void reserve(uint32_t cap_rows) {
        const size_t n_blocks = (size_t(cap_rows) + kBlockRows - 1u) / kBlockRows;
        codes_blk64_.reserve(n_blocks * size_t(bytes_per_row_) * kBlockRows);
    }

    // Train K=16 centroids per 8-dim subspace via deterministic k-means++ + Lloyd refinement.
    void fit_codebook_kmeans(const float *rows, uint32_t n_train, int iters = 12) {
        if (rows == nullptr || n_train == 0u) {
            throw std::invalid_argument("Pq4FastScanIndex::fit_codebook_kmeans: empty training data");
        }

        #pragma omp parallel for schedule(static)
        for (uint32_t m = 0u; m < n_subspaces_; ++m) {
            alignas(64) float cent[kCentroids][kGroupDim];
            std::memset(cent, 0, sizeof(cent));

            std::vector<float> sub(size_t(n_train) * kGroupDim);
            for (uint32_t n = 0u; n < n_train; ++n) {
                std::memcpy(sub.data() + size_t(n) * kGroupDim,
                            rows + size_t(n) * dim_ + size_t(m) * kGroupDim,
                            kGroupDim * sizeof(float));
            }

            uint64_t rng = 0x505134469E3779B9ull ^ (uint64_t(m) * 0xBF58476D1CE4E5B9ull);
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

            if (n_train <= kCentroids) {
                for (uint32_t k = 0u; k < kCentroids; ++k) {
                    std::memcpy(cent[k], sub.data() + size_t(k % n_train) * kGroupDim, kGroupDim * sizeof(float));
                }
            } else {
                const uint32_t c0 = uint32_t(next_u64() % n_train);
                std::memcpy(cent[0], sub.data() + size_t(c0) * kGroupDim, kGroupDim * sizeof(float));
                std::vector<float> min_d2(n_train, std::numeric_limits<float>::max());
                for (uint32_t k = 1u; k < kCentroids; ++k) {
                    const float *prev = cent[k - 1u];
                    double total = 0.0;
                    for (uint32_t n = 0u; n < n_train; ++n) {
                        const float d2 = dist2_8(sub.data() + size_t(n) * kGroupDim, prev);
                        if (d2 < min_d2[n]) min_d2[n] = d2;
                        total += double(min_d2[n]);
                    }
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

            std::vector<float> pt_err(n_train, 0.0f);
            alignas(64) float sum[kCentroids][kGroupDim];
            uint32_t cnt[kCentroids];

            const int n_iters = std::max(0, iters);
            for (int it = 0; it < n_iters; ++it) {
                std::memset(sum, 0, sizeof(sum));
                std::memset(cnt, 0, sizeof(cnt));
                for (uint32_t n = 0u; n < n_train; ++n) {
                    const float *xn = sub.data() + size_t(n) * kGroupDim;
                    float best_d = std::numeric_limits<float>::max();
                    uint32_t best_k = find_nearest_16(xn, &cent[0][0], best_d);
                    pt_err[n] = best_d;
                    cnt[best_k] += 1u;
                    for (uint32_t r = 0u; r < kGroupDim; ++r) sum[best_k][r] += xn[r];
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
                        std::memcpy(cent[k], sub.data() + size_t(worst_n) * kGroupDim, kGroupDim * sizeof(float));
                        pt_err[worst_n] = -1.0f;
                    }
                }
            }

            std::memcpy(codebook_.data() + size_t(m) * kCentroids * kGroupDim,
                        cent, sizeof(cent));
        }
        fitted_ = true;
    }

    // Encode one dim-float row into bytes_per_row() packed 4-bit nibble bytes
    // (byte p holds subspace 2p in low nibble and subspace 2p+1 in high nibble).
    void encode_row(const float *__restrict__ row, uint8_t *__restrict__ packed_out) const noexcept {
        for (uint32_t p = 0u; p < bytes_per_row_; ++p) {
            const uint32_t m0 = 2u * p + 0u;
            const uint32_t m1 = 2u * p + 1u;
            float d0 = 0.0f, d1 = 0.0f;
            const uint32_t c0 = find_nearest_16(row + size_t(m0) * kGroupDim,
                                                codebook_.data() + size_t(m0) * kCentroids * kGroupDim, d0);
            const uint32_t c1 = find_nearest_16(row + size_t(m1) * kGroupDim,
                                                codebook_.data() + size_t(m1) * kCentroids * kGroupDim, d1);
            packed_out[p] = uint8_t((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4));
        }
    }

    // Append pre-packed [n_add][bytes_per_row()] rows directly into FastScan 64-row blocks.
    void append_packed_rows(const uint8_t *packed_rows, uint32_t n_add) {
        if (n_add == 0u) return;
        const uint32_t old_n = n_rows_;
        const uint32_t new_n = old_n + n_add;
        const size_t new_blocks = (size_t(new_n) + kBlockRows - 1u) / kBlockRows;
        codes_blk64_.resize(new_blocks * size_t(bytes_per_row_) * kBlockRows, 0u);

        const uint32_t bpr = bytes_per_row_;
        #pragma omp parallel for schedule(static) if (n_add >= 4096u)
        for (uint32_t i = 0u; i < n_add; ++i) {
            const uint32_t r = old_n + i;
            const uint32_t b = r / kBlockRows;
            const uint32_t lane = r % kBlockRows;
            const uint8_t *src = packed_rows + size_t(i) * bpr;
            uint8_t *dst_blk = codes_blk64_.data() + size_t(b) * bpr * kBlockRows;
            for (uint32_t p = 0u; p < bpr; ++p) {
                dst_blk[size_t(p) * kBlockRows + lane] = src[p];
            }
        }
        n_rows_ = new_n;
    }

    // Encode and append [n_add][dim] FP32 rows directly into FastScan 64-row blocks.
    void add_rows(const float *rows, uint32_t n_add) {
        if (n_add == 0u) return;
        const uint32_t old_n = n_rows_;
        const uint32_t new_n = old_n + n_add;
        const size_t new_blocks = (size_t(new_n) + kBlockRows - 1u) / kBlockRows;
        codes_blk64_.resize(new_blocks * size_t(bytes_per_row_) * kBlockRows, 0u);

        const uint32_t bpr = bytes_per_row_;
        #pragma omp parallel for schedule(static) if (n_add >= 256u)
        for (uint32_t i = 0u; i < n_add; ++i) {
            const uint32_t r = old_n + i;
            const uint32_t b = r / kBlockRows;
            const uint32_t lane = r % kBlockRows;
            const float *src = rows + size_t(i) * dim_;
            uint8_t *dst_blk = codes_blk64_.data() + size_t(b) * bpr * kBlockRows;
            for (uint32_t p = 0u; p < bpr; ++p) {
                const uint32_t m0 = 2u * p + 0u;
                const uint32_t m1 = 2u * p + 1u;
                float d0 = 0.0f, d1 = 0.0f;
                const uint32_t c0 = find_nearest_16(src + size_t(m0) * kGroupDim,
                                                    codebook_.data() + size_t(m0) * kCentroids * kGroupDim, d0);
                const uint32_t c1 = find_nearest_16(src + size_t(m1) * kGroupDim,
                                                    codebook_.data() + size_t(m1) * kCentroids * kGroupDim, d1);
                dst_blk[size_t(p) * kBlockRows + lane] = uint8_t((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4));
            }
        }
        n_rows_ = new_n;
    }

    // Build FP32 inner-product ADC LUT: lut_f32_out[m * 16 + k] = dot(query[8m..8m+7], C[m][k]).
    void build_adc_lut_f32(const float *__restrict__ query, float *__restrict__ lut_f32_out) const noexcept {
        for (uint32_t m = 0u; m < n_subspaces_; ++m) {
            const float *qm = query + size_t(m) * kGroupDim;
            const float *cm_base = codebook_.data() + size_t(m) * kCentroids * kGroupDim;
            float *dst = lut_f32_out + size_t(m) * kCentroids;
            for (uint32_t k = 0u; k < kCentroids; ++k) {
                const float *ck = cm_base + size_t(k) * kGroupDim;
                dst[k] = ((qm[0] * ck[0] + qm[1] * ck[1]) + (qm[2] * ck[2] + qm[3] * ck[3])) +
                         ((qm[4] * ck[4] + qm[5] * ck[5]) + (qm[6] * ck[6] + qm[7] * ck[7]));
            }
        }
    }

    // Build quantized uint8 [0..255] ADC LUT with per-subspace min shift + shared scale:
    //   approx_dot(q, x_r) ~= offset_out + scale_out * sum_{m=0..M-1} lut_u8_out[m * 16 + code(r, m)]
    void build_adc_lut_u8(const float *__restrict__ query,
                          uint8_t *__restrict__ lut_u8_out,
                          float &scale_out,
                          float &offset_out) const {
        std::vector<float> lut_f32(size_t(n_subspaces_) * kCentroids);
        build_adc_lut_f32(query, lut_f32.data());

        std::vector<float> mins(n_subspaces_, 0.0f);
        float max_span = 0.0f;
        float sum_min = 0.0f;
        for (uint32_t m = 0u; m < n_subspaces_; ++m) {
            const float *lm = lut_f32.data() + size_t(m) * kCentroids;
            float mn = lm[0], mx = lm[0];
            for (uint32_t k = 1u; k < kCentroids; ++k) {
                if (lm[k] < mn) mn = lm[k];
                if (lm[k] > mx) mx = lm[k];
            }
            mins[m] = mn;
            sum_min += mn;
            max_span = std::max(max_span, mx - mn);
        }

        offset_out = sum_min;
        if (!(max_span > 0.0f)) {
            scale_out = 0.0f;
            std::memset(lut_u8_out, 0, size_t(n_subspaces_) * kCentroids);
            return;
        }
        scale_out = max_span / 255.0f;
        const float inv = 255.0f / max_span;
        for (uint32_t m = 0u; m < n_subspaces_; ++m) {
            const float *lm = lut_f32.data() + size_t(m) * kCentroids;
            const float mn = mins[m];
            uint8_t *dst = lut_u8_out + size_t(m) * kCentroids;
            for (uint32_t k = 0u; k < kCentroids; ++k) {
                const int q = int(std::lrint((lm[k] - mn) * inv));
                dst[k] = uint8_t(std::clamp(q, 0, 255));
            }
        }
    }

    // Zen 5 AVX-512 vpshufb (_mm512_shuffle_epi8) 64-way FastScan:
    //   64 parallel 4-bit LUT lookups per instruction, zero cache gathers!
    //   Produces exact uint16 sums matching score_fastscan_u16_scalar bit-for-bit
    //   for all lut_u8 in [0..255] (up to M=256 subspaces without uint16 overflow).
    void score_fastscan_u16_avx512(const uint8_t *__restrict__ lut_u8,
                                   uint16_t *__restrict__ scores_u16_out) const noexcept {
        if (n_rows_ == 0u) return;
#if defined(__AVX512F__) && defined(__AVX512BW__)
        const uint32_t full_blocks = n_rows_ / kBlockRows;
        const uint32_t rem = n_rows_ - full_blocks * kBlockRows;
        const uint32_t bpr = bytes_per_row_;

        const __m512i mask_0f   = _mm512_set1_epi8(0x0F);
        const __m512i mask_00ff = _mm512_set1_epi16(0x00FF);
        // De-interleave qwords of unpacklo/unpackhi back into contiguous rows 0..31 and 32..63.
        const __m512i deint_lo  = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        const __m512i deint_hi  = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);

        // Pre-broadcast each 16-byte LUT once across all 4x128-bit lanes (fits cleanly in L1D: <= 4 KiB).
        struct alignas(64) ZmmLut { __m512i v; };
        alignas(64) ZmmLut vluts_stack[64];
        std::vector<ZmmLut> vluts_heap;
        ZmmLut *vluts = vluts_stack;
        if (n_subspaces_ > 64u) {
            vluts_heap.resize(n_subspaces_);
            vluts = vluts_heap.data();
        }
        for (uint32_t m = 0u; m < n_subspaces_; ++m) {
            vluts[m].v = _mm512_broadcast_i32x4(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(lut_u8 + size_t(m) * kCentroids)));
        }

        auto eval_block = [&](const uint8_t *blk, __m512i &out_0_31, __m512i &out_32_63) noexcept {
            __m512i acc_even = _mm512_setzero_si512(); // rows 0,2,4,...,62
            __m512i acc_odd  = _mm512_setzero_si512(); // rows 1,3,5,...,63
            for (uint32_t p = 0u; p < bpr; ++p) {
                const __m512i vpacked = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i *>(blk + size_t(p) * kBlockRows));
                const __m512i vlo = _mm512_and_si512(vpacked, mask_0f);
                const __m512i vhi = _mm512_and_si512(_mm512_srli_epi16(vpacked, 4), mask_0f);

                // 64 parallel LUT lookups per vpshufb instruction!
                const __m512i slo = _mm512_shuffle_epi8(vluts[2u * p + 0u].v, vlo);
                const __m512i shi = _mm512_shuffle_epi8(vluts[2u * p + 1u].v, vhi);

                acc_even = _mm512_add_epi16(acc_even, _mm512_and_si512(slo, mask_00ff));
                acc_odd  = _mm512_add_epi16(acc_odd,  _mm512_srli_epi16(slo, 8));
                acc_even = _mm512_add_epi16(acc_even, _mm512_and_si512(shi, mask_00ff));
                acc_odd  = _mm512_add_epi16(acc_odd,  _mm512_srli_epi16(shi, 8));
            }
            const __m512i t_lo = _mm512_unpacklo_epi16(acc_even, acc_odd);
            const __m512i t_hi = _mm512_unpackhi_epi16(acc_even, acc_odd);
            out_0_31  = _mm512_permutex2var_epi64(t_lo, deint_lo, t_hi);
            out_32_63 = _mm512_permutex2var_epi64(t_lo, deint_hi, t_hi);
        };

        const uint8_t *base = codes_blk64_.data();
        #pragma omp parallel for schedule(static) if (full_blocks >= 256u)
        for (uint32_t b = 0u; b < full_blocks; ++b) {
            __m512i o0, o1;
            eval_block(base + size_t(b) * bpr * kBlockRows, o0, o1);
            uint16_t *dst = scores_u16_out + size_t(b) * kBlockRows;
            _mm512_storeu_si512(reinterpret_cast<__m512i *>(dst + 0u),  o0);
            _mm512_storeu_si512(reinterpret_cast<__m512i *>(dst + 32u), o1);
        }

        if (rem > 0u) {
            __m512i o0, o1;
            eval_block(base + size_t(full_blocks) * bpr * kBlockRows, o0, o1);
            alignas(64) uint16_t tail[kBlockRows];
            _mm512_store_si512(reinterpret_cast<__m512i *>(tail + 0u),  o0);
            _mm512_store_si512(reinterpret_cast<__m512i *>(tail + 32u), o1);
            std::memcpy(scores_u16_out + size_t(full_blocks) * kBlockRows, tail, size_t(rem) * sizeof(uint16_t));
        }
#else
        score_fastscan_u16_scalar(lut_u8, scores_u16_out);
#endif
    }

    // Exact scalar reference for verification and non-AVX-512 fallback.
    void score_fastscan_u16_scalar(const uint8_t *__restrict__ lut_u8,
                                   uint16_t *__restrict__ scores_u16_out) const noexcept {
        if (n_rows_ == 0u) return;
        const uint32_t n_blocks = (n_rows_ + kBlockRows - 1u) / kBlockRows;
        const uint32_t bpr = bytes_per_row_;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint32_t r0 = b * kBlockRows;
            const uint32_t rn = std::min(kBlockRows, n_rows_ - r0);
            const uint8_t *blk = codes_blk64_.data() + size_t(b) * bpr * kBlockRows;
            for (uint32_t lane = 0u; lane < rn; ++lane) {
                uint32_t sum = 0u;
                for (uint32_t p = 0u; p < bpr; ++p) {
                    const uint8_t packed = blk[size_t(p) * kBlockRows + lane];
                    sum += lut_u8[size_t(2u * p + 0u) * kCentroids + (packed & 0x0Fu)];
                    sum += lut_u8[size_t(2u * p + 1u) * kCentroids + (packed >> 4)];
                }
                scores_u16_out[r0 + lane] = uint16_t(sum);
            }
        }
    }

    // End-to-end approximate inner-product scoring for one query against all stored rows.
    void score_query_avx512(const float *query, float *scores_f32_out) const {
        if (n_rows_ == 0u) return;
        std::vector<uint8_t> lut_u8(size_t(n_subspaces_) * kCentroids);
        float scale = 0.0f, offset = 0.0f;
        build_adc_lut_u8(query, lut_u8.data(), scale, offset);

        std::vector<uint16_t> raw(n_rows_);
        score_fastscan_u16_avx512(lut_u8.data(), raw.data());

        #pragma omp parallel for schedule(static) if (n_rows_ >= 16384u)
        for (uint32_t i = 0u; i < n_rows_; ++i) {
            scores_f32_out[i] = offset + scale * float(raw[i]);
        }
    }

    // Two-stage coarse retrieval: return top-K page IDs (descending score, ascending ID tie-break).
    uint32_t search_topk(const float *query, uint32_t topk,
                         uint32_t *out_ids, float *out_scores = nullptr) const {
        if (n_rows_ == 0u || topk == 0u) return 0u;
        const uint32_t k_ret = std::min(topk, n_rows_);

        std::vector<uint8_t> lut_u8(size_t(n_subspaces_) * kCentroids);
        float scale = 0.0f, offset = 0.0f;
        build_adc_lut_u8(query, lut_u8.data(), scale, offset);

        std::vector<uint16_t> raw(n_rows_);
        score_fastscan_u16_avx512(lut_u8.data(), raw.data());

        struct Cand { uint16_t score; uint32_t id; };
        std::vector<Cand> cands(n_rows_);
        for (uint32_t i = 0u; i < n_rows_; ++i) cands[i] = {raw[i], i};

        auto cmp = [](const Cand &a, const Cand &b) noexcept {
            return a.score > b.score || (a.score == b.score && a.id < b.id);
        };
        if (k_ret < n_rows_) {
            std::nth_element(cands.begin(), cands.begin() + k_ret, cands.end(), cmp);
        }
        std::sort(cands.begin(), cands.begin() + k_ret, cmp);
        for (uint32_t i = 0u; i < k_ret; ++i) {
            out_ids[i] = cands[i].id;
            if (out_scores != nullptr) out_scores[i] = offset + scale * float(cands[i].score);
        }
        return k_ret;
    }

private:
    static inline uint32_t find_nearest_16(const float *__restrict__ x8,
                                           const float *__restrict__ cent16,
                                           float &best_d2_out) noexcept {
        float best_d = std::numeric_limits<float>::max();
        uint32_t best_k = 0u;
#if defined(__AVX512F__)
        const __m256 vx8 = _mm256_loadu_ps(x8);
        const __m512 vx16 = _mm512_insertf32x8(_mm512_castps256_ps512(vx8), vx8, 1);
        for (uint32_t k = 0u; k < kCentroids; k += 2u) {
            const __m512 vc = _mm512_loadu_ps(cent16 + size_t(k) * kGroupDim);
            const __m512 diff = _mm512_sub_ps(vx16, vc);
            const __m512 sq = _mm512_mul_ps(diff, diff);
            const __m256 lo = _mm512_castps512_ps256(sq);
            const __m256 hi = _mm512_extractf32x8_ps(sq, 1);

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
            const float *ck = cent16 + size_t(k) * kGroupDim;
            float d = 0.0f;
            for (uint32_t r = 0u; r < kGroupDim; ++r) {
                const float df = x8[r] - ck[r];
                d += df * df;
            }
            if (d < best_d) { best_d = d; best_k = k; }
        }
#endif
        best_d2_out = best_d;
        return best_k;
    }

    uint32_t dim_ = 512u;
    uint32_t n_subspaces_ = 64u;
    uint32_t bytes_per_row_ = 32u;
    uint32_t n_rows_ = 0u;
    bool     fitted_ = false;
    std::vector<float>   codebook_;     // [n_subspaces][16][8]
    std::vector<uint8_t> codes_blk64_;  // [ceil(n_rows/64)][bytes_per_row][64]
};

} // namespace moduqb2
