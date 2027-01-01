// SPDX-License-Identifier: Apache-2.0
// ModuQB2 device-free unit tests & Zen 5 AVX-512 benchmark for TasqLive128Indexer
// (engine/kv/tasq_live_indexer.h: full 128-dim Live Product-VQ Sparse Indexer, 18 B/row):
//   1. Exactness & Lifecycle invariants:
//        - ensure_synced online calibration (4096 rows), incremental append (+2048 rows),
//          truncate(4096) rollback + re-append bit-exactness, reset()
//        - Causal masking invariant (n_rows < num_encoded(): indices < n_rows, unique, sorted asc, count == min(n_rows, 512))
//        - Stage-2 exact parity when rerank_m >= n_rows (100.0% match vs index_score_fp4p_one_query_avx512 + select_topk_ascending)
//   2. Realistic Heavy-Tailed + Needle-in-a-Haystack Recall@512 (N = 32768 & N = 65536 rows)
//   3. Zen 5 AVX-512 Latency & Speedup Benchmark (N = 16384 .. 1048576 rows)

#include "cpu_simd.h"
#include "kv_fp4.h"
#include "tasq_live_indexer.h"

#include <omp.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace moduqb2;

#define TASQ_CHECK(cond)                                                                         \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double cos_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

// Deterministic fast SplitMix64 + Box-Muller for parallel realistic key synthesis.
struct FastRng {
    uint64_t s;
    explicit FastRng(uint64_t seed) noexcept : s(seed) {}

    uint64_t next_u64() noexcept {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    float uniform01() noexcept {
        return float(double(next_u64() >> 11) * (1.0 / 9007199254740992.0));
    }

    float normal01() noexcept {
        const float u1 = std::max(uniform01(), 1e-7f);
        const float u2 = uniform01();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853071795864769f * u2);
    }

    // Student-t(df=5)-like heavy-tailed variate (clipped for numerical sanity).
    float heavy_tail() noexcept {
        const float z = normal01();
        float chi2 = 0.0f;
        for (int i = 0; i < 5; ++i) {
            const float g = normal01();
            chi2 += g * g;
        }
        const float t = z / std::sqrt(std::max(chi2 * 0.2f, 0.05f));
        return std::clamp(t, -6.0f, 6.0f);
    }
};

// Realistic low-rank + heavy-tailed 128-dim post-RoPE index key generator.
// Models DeepSeek-V4.1-Flash MLA indexer keys: 64 NoPE + 64 YaRN-RoPE dims,
// topic prototypes + low-rank manifold + heavy-tailed outlier channels & row norms.
struct SyntheticKeyModel {
    static constexpr uint32_t kTopics = 64u;
    static constexpr uint32_t kRank   = 20u;

    std::vector<float> topics;   // [kTopics][128]
    std::vector<float> basis;    // [kRank][128]
    std::array<float, kRank> sigma{};
    std::array<float, kIdxDim> ch_scale{};
    RopeCache1M rope;

    explicit SyntheticKeyModel(uint64_t seed)
        : topics(size_t(kTopics) * kIdxDim), basis(size_t(kRank) * kIdxDim) {
        rope.init(10000.0, 1000000.0, 32.0, 32.0, 1.0, 4096.0);
        FastRng rng(seed);

        // Low-rank basis with heavy-tailed decaying spectrum.
        for (uint32_t r = 0u; r < kRank; ++r) {
            sigma[r] = 1.0f / std::pow(1.0f + 0.22f * float(r), 0.85f);
            float norm2 = 0.0f;
            float *br = basis.data() + size_t(r) * kIdxDim;
            for (uint32_t d = 0u; d < kIdxDim; ++d) {
                br[d] = rng.normal01();
                norm2 += br[d] * br[d];
            }
            const float inv = std::sqrt(float(kIdxDim) / std::max(norm2, 1e-6f));
            for (uint32_t d = 0u; d < kIdxDim; ++d) br[d] *= inv;
        }

        // Semantic topic prototypes living primarily in the low-rank manifold + topic-specific offset.
        for (uint32_t t = 0u; t < kTopics; ++t) {
            float *tp = topics.data() + size_t(t) * kIdxDim;
            std::fill(tp, tp + kIdxDim, 0.0f);
            for (uint32_t r = 0u; r < kRank; ++r) {
                const float coeff = rng.heavy_tail() * sigma[r] * 0.45f;
                const float *br = basis.data() + size_t(r) * kIdxDim;
                for (uint32_t d = 0u; d < kIdxDim; ++d) tp[d] += coeff * br[d];
            }
            for (uint32_t d = 0u; d < kIdxDim; ++d) tp[d] += 0.18f * rng.normal01();
        }

        // Heavy-tailed channel magnitudes (massive activation outlier dims in both NoPE & RoPE).
        for (uint32_t d = 0u; d < kIdxDim; ++d) {
            ch_scale[d] = 0.55f + 0.70f * rng.uniform01();
        }
        const uint32_t outlier_dims[10] = {3u, 11u, 19u, 37u, 52u, 61u, 68u, 85u, 102u, 119u};
        for (uint32_t idx = 0u; idx < 10u; ++idx) {
            ch_scale[outlier_dims[idx]] = 2.6f + 1.8f * rng.uniform01();
        }
    }

    // Pre-populate RoPE pages sequentially so parallel key synthesis is lock-free.
    void warm_rope(uint32_t max_pos) {
        for (uint32_t p = 0u; p <= max_pos; p += RopeCache1M::kPageSize) {
            (void)rope.row(p, true);
        }
        (void)rope.row(max_pos, true);
    }

    void generate_fp4p_rows(uint8_t *dst_fp4p, uint32_t n_rows, uint64_t stream_seed) {
        warm_rope(n_rows);
        #pragma omp parallel for schedule(static) if (n_rows >= 512u)
        for (uint32_t pos = 0u; pos < n_rows; ++pos) {
            FastRng rng(stream_seed ^ (uint64_t(pos) * 0x9E3779B97F4A7C15ull + 0xD1B54A32D192ED03ull));
            const uint32_t topic_a = uint32_t(rng.next_u64() % kTopics);
            const uint32_t topic_b = uint32_t(rng.next_u64() % kTopics);
            const float mix_b = 0.25f * rng.uniform01();
            const float *ta = topics.data() + size_t(topic_a) * kIdxDim;
            const float *tb = topics.data() + size_t(topic_b) * kIdxDim;

            alignas(64) float k128[kIdxDim];
            for (uint32_t d = 0u; d < kIdxDim; ++d) {
                k128[d] = ta[d] + mix_b * tb[d];
            }

            // Sparse low-rank modulation (4 active latent factors per token).
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t r = uint32_t(rng.next_u64() % kRank);
                const float c = 0.28f * sigma[r] * rng.heavy_tail();
                const float *br = basis.data() + size_t(r) * kIdxDim;
                for (uint32_t d = 0u; d < kIdxDim; ++d) k128[d] += c * br[d];
            }

            // Heavy-tailed per-row RMS scale (log-normal with occasional sink/key spike).
            float row_scale = std::exp(0.32f * rng.normal01());
            if ((rng.next_u64() & 0x3FFu) == 0u) row_scale *= 2.2f; // ~0.1% heavy-tail key rows
            row_scale = std::clamp(row_scale, 0.25f, 4.5f);

            for (uint32_t d = 0u; d < kIdxDim; ++d) {
                k128[d] = (k128[d] + 0.10f * rng.normal01()) * ch_scale[d] * row_scale;
            }

            // Post-RoPE rotation on the last 64 dimensions [64..127].
            const float *cs = rope.row(pos, true);
            rope_tail_inplace(k128, kIdxDim, cs, false);

            quantize_ik_fp4p_row128(k128, dst_fp4p + size_t(pos) * kKvFp4pRowBytes);
        }
    }

    // Synthesize a realistic 32-head indexer query q_32h_bf16[32][128] and head weights w32[32].
    void generate_query(uint32_t query_pos, uint64_t q_seed,
                        std::vector<uint16_t> &q_bf16_out,
                        std::vector<float> &q_f32_out,
                        std::vector<float> &w32_out) {
        warm_rope(query_pos);
        FastRng rng(q_seed);
        q_bf16_out.resize(size_t(kIdxHeads) * kIdxDim);
        q_f32_out.resize(size_t(kIdxHeads) * kIdxDim);
        w32_out.resize(kIdxHeads);

        const uint32_t q_topic0 = uint32_t(rng.next_u64() % kTopics);
        const uint32_t q_topic1 = uint32_t(rng.next_u64() % kTopics);
        const float *t0 = topics.data() + size_t(q_topic0) * kIdxDim;
        const float *t1 = topics.data() + size_t(q_topic1) * kIdxDim;
        const float *cs = rope.row(query_pos, true);

        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
            float *qh = q_f32_out.data() + size_t(h) * kIdxDim;
            const float w0 = 0.65f + 0.35f * rng.normal01();
            const float w1 = 0.35f * rng.normal01();
            for (uint32_t d = 0u; d < kIdxDim; ++d) {
                qh[d] = (w0 * t0[d] + w1 * t1[d]) * 0.45f;
            }
            for (uint32_t j = 0u; j < 3u; ++j) {
                const uint32_t r = uint32_t(rng.next_u64() % kRank);
                const float c = 0.25f * sigma[r] * rng.normal01();
                const float *br = basis.data() + size_t(r) * kIdxDim;
                for (uint32_t d = 0u; d < kIdxDim; ++d) qh[d] += c * br[d];
            }
            for (uint32_t d = 0u; d < kIdxDim; ++d) {
                qh[d] = (qh[d] + 0.14f * rng.normal01()) * (0.65f + 0.35f / std::max(ch_scale[d], 0.5f));
            }
            rope_tail_inplace(qh, kIdxDim, cs, false);
            f32_to_bf16_avx512(qh, q_bf16_out.data() + size_t(h) * kIdxDim, kIdxDim);
            // Sync q_f32_out to exact BF16 values used by the scorer.
            bf16_to_f32_avx512(q_bf16_out.data() + size_t(h) * kIdxDim, qh, kIdxDim);

            // Realistic indexer head weights scaled by kIdxWScale = 1/64 (positive heavy-tailed).
            const float u = rng.uniform01();
            w32_out[h] = kIdxWScale * (0.8f + 3.2f * u * u);
        }
    }

    // Construct a post-RoPE needle key aligned with q_32h & w32 and quantize to kKvFp4p.
    void write_needle_fp4p(uint8_t *dst_row80, const float *q_32h_f32, const float *w32,
                           float target_rms, uint64_t needle_seed) const {
        FastRng rng(needle_seed);
        alignas(64) float v[kIdxDim];
        std::fill(v, v + kIdxDim, 0.0f);
        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
            const float wh = std::max(w32[h], 0.0f) * (0.85f + 0.30f * rng.uniform01());
            const float *qh = q_32h_f32 + size_t(h) * kIdxDim;
            for (uint32_t d = 0u; d < kIdxDim; ++d) {
                v[d] += wh * qh[d];
            }
        }
        float ss = 0.0f;
        for (uint32_t d = 0u; d < kIdxDim; ++d) ss += v[d] * v[d];
        const float rms = std::sqrt(ss / float(kIdxDim));
        const float gain = (rms > 1e-8f) ? (target_rms / rms) : 1.0f;
        for (uint32_t d = 0u; d < kIdxDim; ++d) {
            v[d] = v[d] * gain + 0.06f * target_rms * rng.normal01();
        }
        quantize_ik_fp4p_row128(v, dst_row80);
    }
};

// Brute-force exact reference top-K using kv_fp4.h + cpu_simd.h.
uint32_t run_exact_fp4p_topk(const uint16_t *q_bf16, const float *w32,
                             const uint8_t *ik_fp4p, uint32_t n_rows, uint32_t topk,
                             std::vector<float> &sc_buf, std::vector<uint32_t> &rid_buf,
                             uint32_t *out_rows_asc) {
    if (sc_buf.size() < n_rows) sc_buf.resize(n_rows);
    if (rid_buf.size() < n_rows) rid_buf.resize(n_rows);
    uint32_t cnt = 0u;
    index_score_fp4p_one_query_avx512(q_bf16, w32, ik_fp4p, n_rows, nullptr, 0u,
                                      sc_buf.data(), rid_buf.data(), cnt);
    return select_topk_ascending(sc_buf.data(), rid_buf.data(), cnt, topk, out_rows_asc);
}

// Check causal masking & output format invariants on selected indices.
void verify_index_invariants(const uint32_t *rows, uint32_t cnt, uint32_t n_rows, uint32_t topk) {
    const uint32_t expected_cnt = std::min(n_rows, topk);
    TASQ_CHECK(cnt == expected_cnt);
    for (uint32_t i = 0u; i < cnt; ++i) {
        TASQ_CHECK(rows[i] < n_rows);
        if (i > 0u) {
            // Strictly ascending implies both sorted ascending AND zero duplicates!
            TASQ_CHECK(rows[i] > rows[i - 1u]);
        }
    }
}

double compute_recall_at_k(const uint32_t *ref_asc, uint32_t ref_k,
                           const uint32_t *got_asc, uint32_t got_k) {
    if (ref_k == 0u) return 1.0;
    uint32_t i = 0u, j = 0u, hits = 0u;
    while (i < ref_k && j < got_k) {
        if (ref_asc[i] == got_asc[j]) {
            ++hits;
            ++i;
            ++j;
        } else if (ref_asc[i] < got_asc[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return double(hits) / double(ref_k);
}

uint32_t count_needles_present(const uint32_t *rows_asc, uint32_t cnt,
                               const std::array<uint32_t, 8> &needle_pos) {
    uint32_t found = 0u;
    for (uint32_t p : needle_pos) {
        if (std::binary_search(rows_asc, rows_asc + cnt, p)) ++found;
    }
    return found;
}

// =============================================================================
// 1. Exactness & Lifecycle Invariants
// =============================================================================
void test_exactness_and_lifecycle() {
    std::printf("=== [1/3] Exactness & Lifecycle Invariants ===\n");

    TASQ_CHECK(TasqLive128Indexer::kRowBytes == 18u);
    TASQ_CHECK(TasqLive128Indexer::row_bytes() == 18u);
    TASQ_CHECK(TasqLive128Indexer::codebook_bf16_bytes() == 65536u);
    TASQ_CHECK(TasqLive128Indexer::codebook_f32_bytes() == 131072u);

    constexpr uint32_t kCalibRows = 4096u;
    constexpr uint32_t kAppendRows = 2048u;
    constexpr uint32_t kTotalRows = kCalibRows + kAppendRows; // 6144

    SyntheticKeyModel model(0x1122334455667788ull);
    std::vector<uint8_t> ik_fp4p(size_t(kTotalRows) * kKvFp4pRowBytes);
    model.generate_fp4p_rows(ik_fp4p.data(), kTotalRows, 0xCAFEBABE00000001ull);

    std::vector<uint16_t> q_bf16;
    std::vector<float> q_f32, w32;
    model.generate_query(kTotalRows, 0xFEEDFACE00000001ull, q_bf16, q_f32, w32);

    // Plant tie-score duplicate rows and zero rows inside [0..4095] to test deterministic tie-breaking,
    // and plant ultra-high-scoring "future trap" rows in [5500..6143] to stress causal masking!
    std::memset(ik_fp4p.data() + size_t(100u) * kKvFp4pRowBytes, 0, kKvFp4pRowBytes);
    std::memset(ik_fp4p.data() + size_t(101u) * kKvFp4pRowBytes, 0, kKvFp4pRowBytes);
    for (uint32_t dup = 200u; dup < 224u; ++dup) {
        std::memcpy(ik_fp4p.data() + size_t(dup) * kKvFp4pRowBytes,
                    ik_fp4p.data() + size_t(200u) * kKvFp4pRowBytes,
                    kKvFp4pRowBytes);
    }
    for (uint32_t trap = 5500u; trap < kTotalRows; ++trap) {
        model.write_needle_fp4p(ik_fp4p.data() + size_t(trap) * kKvFp4pRowBytes,
                                q_f32.data(), w32.data(), 18.0f, 0x99990000ull + trap);
    }

    TasqLive128Indexer idx(kCalibRows);
    TASQ_CHECK(!idx.is_fitted());
    TASQ_CHECK(idx.num_encoded() == 0u);
    TASQ_CHECK(idx.codes_bytes() == 0u);
    TASQ_CHECK(idx.min_calib_rows() == kCalibRows);

    // 1a. Below calibration threshold: ensure_synced returns false, append is a safe no-op,
    //     and unfitted select_topk_two_stage falls back to exact kKvFp4p scoring.
    TASQ_CHECK(!idx.ensure_synced(ik_fp4p.data(), 2048u));
    TASQ_CHECK(!idx.is_fitted());
    TASQ_CHECK(idx.num_encoded() == 0u);
    idx.append_fp4p_row(ik_fp4p.data());
    TASQ_CHECK(idx.num_encoded() == 0u);

    std::vector<float> ref_scores;
    std::vector<uint32_t> ref_ids;
    std::vector<uint32_t> ref_topk(kIdxTopK), got_topk(kIdxTopK);
    {
        const uint32_t rk = run_exact_fp4p_topk(q_bf16.data(), w32.data(), ik_fp4p.data(),
                                                2048u, kIdxTopK, ref_scores, ref_ids, ref_topk.data());
        const uint32_t gk = idx.select_topk_two_stage(q_bf16.data(), w32.data(), ik_fp4p.data(),
                                                      2048u, kIdxTopK, 2048u, got_topk.data());
        TASQ_CHECK(gk == rk && gk == kIdxTopK);
        TASQ_CHECK(std::memcmp(ref_topk.data(), got_topk.data(), kIdxTopK * sizeof(uint32_t)) == 0);
    }

    // 1b. Online calibration at 4096 rows via ensure_synced.
    TASQ_CHECK(idx.ensure_synced(ik_fp4p.data(), kCalibRows));
    TASQ_CHECK(idx.is_fitted());
    TASQ_CHECK(idx.num_encoded() == kCalibRows);
    TASQ_CHECK(idx.codes_bytes() == size_t(kCalibRows) * TasqLive128Indexer::kRowBytes);

    // Verify BF16 <-> FP32 codebook mirror is exact across all 16*256*8 entries.
    const uint16_t *cb_bf16 = idx.codebook_bf16_data();
    const float *cb_f32 = idx.codebook_f32_data();
    constexpr size_t kCbElems = size_t(TasqLive128Indexer::kSubspaces) *
                                TasqLive128Indexer::kCentroids * TasqLive128Indexer::kGroupDim;
    for (size_t i = 0u; i < kCbElems; ++i) {
        TASQ_CHECK(std::bit_cast<uint32_t>(bf16_to_f32_scalar(cb_bf16[i])) ==
                   std::bit_cast<uint32_t>(cb_f32[i]));
    }

    // Verify Stage-1 AVX-512 ADC LUT scoring matches explicit decode_row + scalar ReLU scoring,
    // and check VQ reconstruction cosine similarity.
    {
        std::vector<float> s1_lut(kCalibRows, 0.0f);
        idx.score_all_128_lut_avx512(q_bf16.data(), w32.data(), kCalibRows, s1_lut.data());

        std::vector<float> fp4_all(size_t(kCalibRows) * kIdxDim);
        std::vector<float> dec_all(size_t(kCalibRows) * kIdxDim);
        float max_lut_err = 0.0f;
        for (uint32_t r = 0u; r < kCalibRows; ++r) {
            float *orig = fp4_all.data() + size_t(r) * kIdxDim;
            float *dec  = dec_all.data() + size_t(r) * kIdxDim;
            dequantize_ik_fp4p_row128_f32(ik_fp4p.data() + size_t(r) * kKvFp4pRowBytes, orig);
            idx.decode_row(idx.codes_data() + size_t(r) * TasqLive128Indexer::kRowBytes, dec);

            float ref_s = 0.0f;
            for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                const float *qh = q_f32.data() + size_t(h) * kIdxDim;
                float d = 0.0f;
                for (uint32_t j = 0u; j < kIdxDim; ++j) d += qh[j] * dec[j];
                if (d > 0.0f) ref_s += d * w32[h];
            }
            const float err = std::fabs(s1_lut[r] - ref_s);
            max_lut_err = std::max(max_lut_err, err);
        }
        const double vq_cos = cos_sim(fp4_all.data(), dec_all.data(), fp4_all.size());
        TASQ_CHECK(max_lut_err < 1e-3f);
        TASQ_CHECK(vq_cos > 0.90);
        std::printf("  [PASS] Online calibration (4096 rows): VQ cos=%.5f, AVX-512 LUT vs scalar max_err=%.2e\n",
                    vq_cos, max_lut_err);
    }

    // Snapshot codebook and first 4096 code rows.
    std::vector<uint16_t> cb_snap(cb_bf16, cb_bf16 + kCbElems);
    std::vector<uint8_t> codes_4096_snap(idx.codes_data(), idx.codes_data() + idx.codes_bytes());

    // 1c. Incremental append (+2048 rows -> 6144 rows total).
    TASQ_CHECK(idx.ensure_synced(ik_fp4p.data(), kTotalRows));
    TASQ_CHECK(idx.num_encoded() == kTotalRows);
    TASQ_CHECK(idx.codes_bytes() == size_t(kTotalRows) * TasqLive128Indexer::kRowBytes);
    TASQ_CHECK(std::memcmp(idx.codebook_bf16_data(), cb_snap.data(), kCbElems * sizeof(uint16_t)) == 0);
    TASQ_CHECK(std::memcmp(idx.codes_data(), codes_4096_snap.data(), codes_4096_snap.size()) == 0);

    std::vector<uint8_t> codes_6144_snap(idx.codes_data(), idx.codes_data() + idx.codes_bytes());
    // Re-calling ensure_synced at same length must be a bit-exact no-op.
    TASQ_CHECK(idx.ensure_synced(ik_fp4p.data(), kTotalRows));
    TASQ_CHECK(idx.num_encoded() == kTotalRows);
    TASQ_CHECK(std::memcmp(idx.codes_data(), codes_6144_snap.data(), codes_6144_snap.size()) == 0);

    // 1d. truncate(4096) rollback + re-append bit-exactness (both bulk ensure_synced and row-wise append).
    idx.truncate(kCalibRows);
    TASQ_CHECK(idx.is_fitted());
    TASQ_CHECK(idx.num_encoded() == kCalibRows);
    TASQ_CHECK(idx.codes_bytes() == codes_4096_snap.size());
    TASQ_CHECK(std::memcmp(idx.codes_data(), codes_4096_snap.data(), codes_4096_snap.size()) == 0);

    // Re-append via bulk ensure_synced.
    TASQ_CHECK(idx.ensure_synced(ik_fp4p.data(), kTotalRows));
    TASQ_CHECK(idx.num_encoded() == kTotalRows);
    TASQ_CHECK(std::memcmp(idx.codes_data(), codes_6144_snap.data(), codes_6144_snap.size()) == 0);

    // Roll back again and re-append via append_fp4p_row (1024 rows) + append_row (1024 rows).
    idx.truncate(kCalibRows);
    TASQ_CHECK(idx.num_encoded() == kCalibRows);
    for (uint32_t r = kCalibRows; r < kCalibRows + 1024u; ++r) {
        idx.append_fp4p_row(ik_fp4p.data() + size_t(r) * kKvFp4pRowBytes);
    }
    for (uint32_t r = kCalibRows + 1024u; r < kTotalRows; ++r) {
        alignas(64) float k128[kIdxDim];
        dequantize_ik_fp4p_row128_f32(ik_fp4p.data() + size_t(r) * kKvFp4pRowBytes, k128);
        idx.append_row(k128);
    }
    TASQ_CHECK(idx.num_encoded() == kTotalRows);
    TASQ_CHECK(std::memcmp(idx.codes_data(), codes_6144_snap.data(), codes_6144_snap.size()) == 0);

    // Out-of-range truncate must clamp safely to num_encoded().
    idx.truncate(kTotalRows + 5000u);
    TASQ_CHECK(idx.num_encoded() == kTotalRows);
    std::printf("  [PASS] Incremental append (+2048 -> 6144) & truncate(4096) + re-append: 100%% bit-exact\n");

    // 1e. Causal masking invariant (n_rows < num_encoded() with adversarial future trap keys at [5500..6143]).
    const uint32_t causal_lengths[] = {1u, 17u, 64u, 511u, 512u, 513u, 700u, 1024u, 2048u, 3000u, 4095u, 5000u, 5499u, 6143u};
    const uint32_t rerank_modes[]   = {0u, 1024u, 2048u, 8192u};
    const uint32_t tail_modes[]     = {0u, TasqLive128Indexer::kDefaultTailKeep};
    uint32_t causal_checks = 0u;
    for (uint32_t n_rows : causal_lengths) {
        for (uint32_t rm : rerank_modes) {
            for (uint32_t tk : tail_modes) {
                std::fill(got_topk.begin(), got_topk.end(), UINT32_MAX);
                const uint32_t cnt = idx.select_topk_two_stage(q_bf16.data(), w32.data(), ik_fp4p.data(),
                                                               n_rows, kIdxTopK, rm, got_topk.data(), tk);
                verify_index_invariants(got_topk.data(), cnt, n_rows, kIdxTopK);
                if (n_rows <= kIdxTopK) {
                    for (uint32_t i = 0u; i < n_rows; ++i) TASQ_CHECK(got_topk[i] == i);
                }
                ++causal_checks;
            }
        }
    }
    std::printf("  [PASS] Causal masking invariant (%u checks across n_rows=1..6143 < num_encoded=6144): 0 leaks, unique & sorted asc\n",
                causal_checks);

    // 1f. Stage-2 exact parity when rerank_m >= n_rows (bit-exact scores + 100.0% exact top-512 match).
    const std::pair<uint32_t, uint32_t> parity_cases[] = {
        {1024u, 1024u},
        {4096u, 4096u},
        {4096u, 8192u},
        {5400u, 5400u},
        {6144u, 6144u},
        {6144u, 16384u},
    };
    for (auto [n_rows, rm] : parity_cases) {
        const uint32_t rk = run_exact_fp4p_topk(q_bf16.data(), w32.data(), ik_fp4p.data(),
                                                n_rows, kIdxTopK, ref_scores, ref_ids, ref_topk.data());
        std::vector<float> s2_scores(n_rows, -1.0f);
        TasqLive128Indexer::score_fp4p_candidates_avx512(q_bf16.data(), w32.data(), ik_fp4p.data(),
                                                         nullptr, n_rows, s2_scores.data());
        for (uint32_t r = 0u; r < n_rows; ++r) {
            TASQ_CHECK(std::bit_cast<uint32_t>(s2_scores[r]) == std::bit_cast<uint32_t>(ref_scores[r]));
        }

        const uint32_t gk = idx.select_topk_two_stage(q_bf16.data(), w32.data(), ik_fp4p.data(),
                                                      n_rows, kIdxTopK, rm, got_topk.data());
        TASQ_CHECK(gk == rk && gk == kIdxTopK);
        TASQ_CHECK(std::memcmp(ref_topk.data(), got_topk.data(), kIdxTopK * sizeof(uint32_t)) == 0);
    }

    // Also test unsynced-tail handling: truncate to 5000, query with n_rows = 6144 and rerank_m >= 6144.
    idx.truncate(5000u);
    {
        const uint32_t rk = run_exact_fp4p_topk(q_bf16.data(), w32.data(), ik_fp4p.data(),
                                                kTotalRows, kIdxTopK, ref_scores, ref_ids, ref_topk.data());
        const uint32_t gk = idx.select_topk_two_stage(q_bf16.data(), w32.data(), ik_fp4p.data(),
                                                      kTotalRows, kIdxTopK, kTotalRows, got_topk.data());
        TASQ_CHECK(gk == rk && gk == kIdxTopK);
        TASQ_CHECK(std::memcmp(ref_topk.data(), got_topk.data(), kIdxTopK * sizeof(uint32_t)) == 0);

        // With rerank_m = 2048 and unsynced rows [5000..6143], all unsynced rows enter Stage-2 tail cleanly.
        const uint32_t gk2 = idx.select_topk_two_stage(q_bf16.data(), w32.data(), ik_fp4p.data(),
                                                       kTotalRows, kIdxTopK, 2048u, got_topk.data());
        verify_index_invariants(got_topk.data(), gk2, kTotalRows, kIdxTopK);
    }

    // Also verify N = 16384 exact parity (exercises AVX-512 sample-quantile select_topm_fast fast path
    // AND tie/overflow parallel fallback) for both Stage-2 (rerank_m >= N) and Stage-1 (rerank_m == 0).
    {
        constexpr uint32_t kLargeN = 16384u;
        std::vector<uint8_t> ik_large(size_t(kLargeN) * kKvFp4pRowBytes);
        model.generate_fp4p_rows(ik_large.data(), kLargeN, 0x13579BDF00000001ull);
        TasqLive128Indexer idx_lg;
        TASQ_CHECK(idx_lg.ensure_synced(ik_large.data(), kLargeN));

        // Stage-2 exact parity at N = 16384
        const uint32_t rk_lg = run_exact_fp4p_topk(q_bf16.data(), w32.data(), ik_large.data(),
                                                   kLargeN, kIdxTopK, ref_scores, ref_ids, ref_topk.data());
        const uint32_t gk_lg = idx_lg.select_topk_two_stage(q_bf16.data(), w32.data(), ik_large.data(),
                                                            kLargeN, kIdxTopK, kLargeN, got_topk.data());
        TASQ_CHECK(gk_lg == rk_lg && gk_lg == kIdxTopK);
        TASQ_CHECK(std::memcmp(ref_topk.data(), got_topk.data(), kIdxTopK * sizeof(uint32_t)) == 0);

        // Stage-1 exact parity at N = 16384 vs explicit score_all_128_lut_avx512 + select_topk_ascending
        std::vector<float> s1_ref(kLargeN);
        std::vector<uint32_t> s1_ids(kLargeN);
        for (uint32_t r = 0u; r < kLargeN; ++r) s1_ids[r] = r;
        idx_lg.score_all_128_lut_avx512(q_bf16.data(), w32.data(), kLargeN, s1_ref.data());
        const uint32_t s1_rk = select_topk_ascending(s1_ref.data(), s1_ids.data(), kLargeN, kIdxTopK, ref_topk.data());
        const uint32_t s1_gk = idx_lg.select_topk_two_stage(q_bf16.data(), w32.data(), ik_large.data(),
                                                            kLargeN, kIdxTopK, 0u, got_topk.data());
        TASQ_CHECK(s1_gk == s1_rk && s1_gk == kIdxTopK);
        TASQ_CHECK(std::memcmp(ref_topk.data(), got_topk.data(), kIdxTopK * sizeof(uint32_t)) == 0);

        // All-identical tie-stress (zero keys -> overflow fallback in select_topm_fast -> exact [0..511])
        std::vector<uint8_t> ik_zero(size_t(kLargeN) * kKvFp4pRowBytes, 0u);
        const uint32_t zk = idx_lg.select_topk_two_stage(q_bf16.data(), w32.data(), ik_zero.data(),
                                                         kLargeN, kIdxTopK, kLargeN, got_topk.data());
        TASQ_CHECK(zk == kIdxTopK);
        for (uint32_t i = 0u; i < kIdxTopK; ++i) TASQ_CHECK(got_topk[i] == i);
    }
    std::printf("  [PASS] Stage-2 exact parity (rerank_m >= n_rows, N=1024..16384 + ties): 100.0%% bit-exact scores & top-512\n");

    // 1g. reset(false) preserves codebook & capacity; reset() clears codebook & resets fitted_ while keeping capacity.
    const size_t cap_before = idx.reserved_codes_bytes();
    idx.reset(false);
    TASQ_CHECK(idx.is_fitted());
    TASQ_CHECK(idx.num_encoded() == 0u);
    TASQ_CHECK(idx.codes_bytes() == 0u);
    TASQ_CHECK(idx.reserved_codes_bytes() == cap_before);
    TASQ_CHECK(idx.ensure_synced(ik_fp4p.data(), kTotalRows));
    TASQ_CHECK(std::memcmp(idx.codes_data(), codes_6144_snap.data(), codes_6144_snap.size()) == 0);

    idx.reset(); // default clear_codebook = true
    TASQ_CHECK(!idx.is_fitted());
    TASQ_CHECK(idx.num_encoded() == 0u);
    TASQ_CHECK(idx.codes_bytes() == 0u);
    TASQ_CHECK(idx.reserved_codes_bytes() >= cap_before);
    for (size_t i = 0u; i < kCbElems; ++i) {
        TASQ_CHECK(idx.codebook_bf16_data()[i] == 0u);
        TASQ_CHECK(idx.codebook_f32_data()[i] == 0.0f);
    }
    TASQ_CHECK(!idx.ensure_synced(ik_fp4p.data(), 2048u));
    // Re-calibrating at 4096 rows must be deterministic and bit-exact with first calibration.
    TASQ_CHECK(idx.ensure_synced(ik_fp4p.data(), kCalibRows));
    TASQ_CHECK(std::memcmp(idx.codebook_bf16_data(), cb_snap.data(), kCbElems * sizeof(uint16_t)) == 0);
    TASQ_CHECK(std::memcmp(idx.codes_data(), codes_4096_snap.data(), codes_4096_snap.size()) == 0);
    std::printf("  [PASS] reset(false) / reset(true) + deterministic re-calibration: 100%% bit-exact\n\n");
}

// =============================================================================
// 2. Realistic Heavy-Tailed + Needle-in-a-Haystack Recall@512 (N = 32768, 65536)
// =============================================================================
void test_recall_and_needle_survival() {
    std::printf("=== [2/3] Realistic Heavy-Tailed + Needle-in-a-Haystack Recall@512 ===\n");
    std::printf("  %-8s | %-20s | %-12s | %-15s | %-8s\n",
                "N_rows", "Mode", "Recall@512", "Needle Survival", "Status");
    std::printf("  ---------+----------------------+--------------+-----------------+---------\n");

    SyntheticKeyModel model(0x20270101DEADBEEFull);
    std::vector<float> ref_scores;
    std::vector<uint32_t> ref_ids;
    std::vector<uint32_t> ref_topk(kIdxTopK), got_topk(kIdxTopK);

    const uint32_t test_sizes[2] = {32768u, 65536u};
    for (uint32_t si = 0u; si < 2u; ++si) {
        const uint32_t N = test_sizes[si];
        std::vector<uint8_t> ik_fp4p(size_t(N) * kKvFp4pRowBytes);
        model.generate_fp4p_rows(ik_fp4p.data(), N, 0xABCD0000ull + uint64_t(N));

        // Realistic 32-head indexer query at position N.
        std::vector<uint16_t> q_bf16;
        std::vector<float> q_f32, w32;
        model.generate_query(N, 0x77770000ull + uint64_t(N), q_bf16, q_f32, w32);

        // Compute average RMS of background keys to scale needles realistically.
        double rms_sum = 0.0;
        for (uint32_t r = 0u; r < 1024u; ++r) {
            alignas(64) float tmp[kIdxDim];
            dequantize_ik_fp4p_row128_f32(ik_fp4p.data() + size_t(r * (N / 1024u)) * kKvFp4pRowBytes, tmp);
            rms_sum += std::sqrt(double(sum_sq_f32_avx512(tmp, kIdxDim)) / double(kIdxDim));
        }
        const float avg_rms = float(rms_sum / 1024.0);

        // Embed 8 hidden needle keys across the context (including 10%, 33%, 50%, 75%, 90%),
        // all strictly outside the automatic tail_keep = 64 recent window!
        const std::array<uint32_t, 8> needle_pos = {
            uint32_t(N * 10u / 100u),
            uint32_t(N * 21u / 100u),
            uint32_t(N * 33u / 100u),
            uint32_t(N * 42u / 100u),
            uint32_t(N * 50u / 100u),
            uint32_t(N * 64u / 100u),
            uint32_t(N * 75u / 100u),
            uint32_t(N * 90u / 100u),
        };
        for (uint32_t ni = 0u; ni < 8u; ++ni) {
            TASQ_CHECK(needle_pos[ni] + TasqLive128Indexer::kDefaultTailKeep < N);
            const float needle_rms = avg_rms * (1.75f + 0.12f * float(ni));
            model.write_needle_fp4p(ik_fp4p.data() + size_t(needle_pos[ni]) * kKvFp4pRowBytes,
                                    q_f32.data(), w32.data(), needle_rms,
                                    0x55AA0000ull + uint64_t(N) * 16u + ni);
        }

        // Exact ground truth top-512 via brute-force kKvFp4p scorer.
        const uint32_t rk = run_exact_fp4p_topk(q_bf16.data(), w32.data(), ik_fp4p.data(),
                                                N, kIdxTopK, ref_scores, ref_ids, ref_topk.data());
        TASQ_CHECK(rk == kIdxTopK);
        // Sanity check: all 8 needles MUST be present in the exact brute-force top-512.
        const uint32_t exact_needles = count_needles_present(ref_topk.data(), rk, needle_pos);
        TASQ_CHECK(exact_needles == 8u);

        // Fit & encode TasqLive128Indexer via ensure_synced (online 4096-row subsample calibration + encode all N).
        TasqLive128Indexer idx;
        TASQ_CHECK(idx.ensure_synced(ik_fp4p.data(), N));
        TASQ_CHECK(idx.is_fitted());
        TASQ_CHECK(idx.num_encoded() == N);

        struct ModeCfg {
            const char *label;
            uint32_t rerank_m;
            bool assert_strict;
        };
        const ModeCfg modes[3] = {
            {"Stage-1 (M=0)",       0u,    false},
            {"Two-Stage (M=2048)",  2048u, true},
            {"Two-Stage (M=4096)",  4096u, true},
        };

        for (const ModeCfg &mc : modes) {
            const uint32_t gk = idx.select_topk_two_stage(q_bf16.data(), w32.data(), ik_fp4p.data(),
                                                          N, kIdxTopK, mc.rerank_m, got_topk.data());
            verify_index_invariants(got_topk.data(), gk, N, kIdxTopK);

            const double rec = compute_recall_at_k(ref_topk.data(), rk, got_topk.data(), gk);
            const uint32_t ns = count_needles_present(got_topk.data(), gk, needle_pos);

            const bool pass = !mc.assert_strict || (rec >= 0.98 && ns == 8u);
            std::printf("  %-8u | %-20s | %10.2f%%  | %2u / 8 (%5.1f%%) | %s\n",
                        N, mc.label, rec * 100.0, ns, 100.0 * double(ns) / 8.0,
                        pass ? "PASS" : "FAIL");

            if (mc.assert_strict) {
                TASQ_CHECK(rec >= 0.98);
                TASQ_CHECK(ns == 8u);
            }
        }

        // Also validate Recall@512 across 8 additional independent background queries (no artificial boost)
        // to ensure >= 98% recall isn't an artifact of a single query.
        double avg_rec_2048 = 0.0;
        double min_rec_2048 = 1.0;
        constexpr uint32_t kExtraQueries = 8u;
        for (uint32_t qi = 0u; qi < kExtraQueries; ++qi) {
            std::vector<uint16_t> qb;
            std::vector<float> qf, w;
            model.generate_query(N + qi + 1u, 0x33330000ull + uint64_t(N) * 32u + qi, qb, qf, w);
            const uint32_t rkq = run_exact_fp4p_topk(qb.data(), w.data(), ik_fp4p.data(),
                                                     N, kIdxTopK, ref_scores, ref_ids, ref_topk.data());
            const uint32_t gkq = idx.select_topk_two_stage(qb.data(), w.data(), ik_fp4p.data(),
                                                           N, kIdxTopK, 2048u, got_topk.data());
            const double rq = compute_recall_at_k(ref_topk.data(), rkq, got_topk.data(), gkq);
            avg_rec_2048 += rq;
            min_rec_2048 = std::min(min_rec_2048, rq);
        }
        avg_rec_2048 /= double(kExtraQueries);
        std::printf("  %-8u | %-20s | avg=%6.2f%%  | min=%6.2f%%     | %s\n",
                    N, "8-Query M=2048 Avg", avg_rec_2048 * 100.0, min_rec_2048 * 100.0,
                    (avg_rec_2048 >= 0.98) ? "PASS" : "FAIL");
        TASQ_CHECK(avg_rec_2048 >= 0.98);
    }
    std::printf("\n");
}

// =============================================================================
// 3. Zen 5 AVX-512 Latency & Speedup Benchmark (N = 16384 .. 1048576)
// =============================================================================
void benchmark_zen5_latency() {
    std::printf("=== [3/3] Zen 5 AVX-512 Latency & Speedup Benchmark (OMP threads = %d) ===\n",
                omp_get_max_threads());

    constexpr uint32_t kMaxN = 1048576u;
    SyntheticKeyModel model(0x5A5A5A5A12345678ull);
    std::vector<uint8_t> ik_fp4p(size_t(kMaxN) * kKvFp4pRowBytes);

    const auto t_gen = std::chrono::steady_clock::now();
    model.generate_fp4p_rows(ik_fp4p.data(), kMaxN, 0xBEEFCAFE00000001ull);
    std::printf("  Synthesized %u kKvFp4p rows (%.1f MiB) in %.1f ms\n",
                kMaxN, double(ik_fp4p.size()) / (1024.0 * 1024.0), elapsed_ms(t_gen));

    // Calibration + bulk-encode timing at N = 65536 and N = 131072.
    std::printf("\n  Calibration + Bulk-Encode Timing (max_train=4096, iters=8):\n");
    for (uint32_t n_cal : {65536u, 131072u}) {
        TasqLive128Indexer cal_idx;
        cal_idx.reserve(n_cal);
        const auto t0 = std::chrono::steady_clock::now();
        cal_idx.fit_from_fp4p(ik_fp4p.data(), n_cal, 4096u, 8);
        const double total_ms = elapsed_ms(t0);
        TASQ_CHECK(cal_idx.is_fitted() && cal_idx.num_encoded() == n_cal);

        // Separate pure incremental bulk-encode time (codebook already fitted).
        cal_idx.reset(false);
        const auto t1 = std::chrono::steady_clock::now();
        TASQ_CHECK(cal_idx.ensure_synced(ik_fp4p.data(), n_cal));
        const double enc_ms = elapsed_ms(t1);
        const double fit_only_ms = std::max(0.0, total_ms - enc_ms);
        std::printf("    N = %6u : total = %7.2f ms (k-means calib ~ %6.2f ms, bulk-encode = %6.2f ms, %.1f ns/row)\n",
                    n_cal, total_ms, fit_only_ms, enc_ms, (enc_ms * 1e6) / double(n_cal));
    }

    // Fit & encode full 1M-row TasqLive128Indexer once for scaling sweep.
    TasqLive128Indexer idx;
    idx.reserve(kMaxN);
    const auto t_1m = std::chrono::steady_clock::now();
    idx.fit_from_fp4p(ik_fp4p.data(), kMaxN, 4096u, 8);
    const double ms_1m_fit = elapsed_ms(t_1m);
    TASQ_CHECK(idx.is_fitted() && idx.num_encoded() == kMaxN);
    std::printf("    N = %6u : total = %7.2f ms (18 B/row codes = %.2f MiB)\n\n",
                kMaxN, ms_1m_fit, double(idx.codes_bytes()) / (1024.0 * 1024.0));

    // Prepare 4 distinct queries to rotate across benchmark repetitions.
    constexpr uint32_t kNumQ = 4u;
    std::array<std::vector<uint16_t>, kNumQ> q_bf16;
    std::array<std::vector<float>, kNumQ> q_f32;
    std::array<std::vector<float>, kNumQ> w32;
    for (uint32_t qi = 0u; qi < kNumQ; ++qi) {
        model.generate_query(kMaxN + qi, 0x88880000ull + qi, q_bf16[qi], q_f32[qi], w32[qi]);
    }

    std::vector<float> exact_scores(kMaxN);
    std::vector<uint32_t> exact_ids(kMaxN);
    std::vector<uint32_t> out_exact(kIdxTopK), out_tasq(kIdxTopK);
    volatile uint64_t bench_sink = 0ull;

    std::printf("  %-8s | %-6s | %-11s | %-12s | %-8s | %-10s | %-10s | %-9s\n",
                "N_rows", "Reps", "Exact(ms)", "TaSQ2S(ms)", "Speedup",
                "FP4p(MiB)", "TaSQ(MiB)", "Recall");
    std::printf("  ---------+--------+-------------+--------------+----------+------------+------------+----------\n");

    struct SweepPoint {
        uint32_t n;
        int warmup;
        int reps;
    };
    const SweepPoint sweep[] = {
        {16384u,   5, 40},
        {32768u,   5, 32},
        {65536u,   4, 24},
        {131072u,  3, 16},
        {262144u,  3, 12},
        {524288u,  2,  8},
        {1048576u, 2,  6},
    };

    for (const SweepPoint &sp : sweep) {
        const uint32_t N = sp.n;

        // Warmup both paths (warms OpenMP team & thread-local scratch buffers).
        for (int w = 0; w < sp.warmup; ++w) {
            const uint32_t qi = uint32_t(w) % kNumQ;
            run_exact_fp4p_topk(q_bf16[qi].data(), w32[qi].data(), ik_fp4p.data(),
                                N, kIdxTopK, exact_scores, exact_ids, out_exact.data());
            idx.select_topk_two_stage(q_bf16[qi].data(), w32[qi].data(), ik_fp4p.data(),
                                      N, kIdxTopK, 2048u, out_tasq.data());
            bench_sink += out_exact[0] + out_tasq[kIdxTopK - 1u];
        }

        // Verify recall at this N on query 0.
        const uint32_t rk = run_exact_fp4p_topk(q_bf16[0].data(), w32[0].data(), ik_fp4p.data(),
                                                N, kIdxTopK, exact_scores, exact_ids, out_exact.data());
        const uint32_t gk = idx.select_topk_two_stage(q_bf16[0].data(), w32[0].data(), ik_fp4p.data(),
                                                      N, kIdxTopK, 2048u, out_tasq.data());
        verify_index_invariants(out_tasq.data(), gk, N, kIdxTopK);
        const double rec = compute_recall_at_k(out_exact.data(), rk, out_tasq.data(), gk);

        // Time brute-force kKvFp4p exact top-512.
        const auto t_ex0 = std::chrono::steady_clock::now();
        for (int r = 0; r < sp.reps; ++r) {
            const uint32_t qi = uint32_t(r) % kNumQ;
            run_exact_fp4p_topk(q_bf16[qi].data(), w32[qi].data(), ik_fp4p.data(),
                                N, kIdxTopK, exact_scores, exact_ids, out_exact.data());
            bench_sink += out_exact[uint32_t(r) & 511u];
        }
        const double exact_ms = elapsed_ms(t_ex0) / double(sp.reps);

        // Time TasqLive128Indexer two-stage top-512 (rerank_m = 2048).
        const auto t_tq0 = std::chrono::steady_clock::now();
        for (int r = 0; r < sp.reps; ++r) {
            const uint32_t qi = uint32_t(r) % kNumQ;
            idx.select_topk_two_stage(q_bf16[qi].data(), w32[qi].data(), ik_fp4p.data(),
                                      N, kIdxTopK, 2048u, out_tasq.data());
            bench_sink += out_tasq[uint32_t(r) & 511u];
        }
        const double tasq_ms = elapsed_ms(t_tq0) / double(sp.reps);

        const double speedup = exact_ms / std::max(tasq_ms, 1e-9);
        const double fp4p_mib = (double(N) * double(kKvFp4pRowBytes)) / (1024.0 * 1024.0);
        // TaSQ footprint = N * 18 B codes + 128 KiB FP32 codebook mirror (64 KiB canonical BF16).
        const double tasq_mib = (double(N) * double(TasqLive128Indexer::kRowBytes)) / (1024.0 * 1024.0);

        std::printf("  %-8u | %-6d | %9.3f   | %10.3f   | %6.2fx  | %8.2f   | %8.2f   | %7.2f%%\n",
                    N, sp.reps, exact_ms, tasq_ms, speedup, fp4p_mib, tasq_mib, rec * 100.0);
    }

    (void)bench_sink;
    std::printf("\n  Note: TaSQ(MiB) = codes_18b (18 B/row); codebook adds +0.06 MiB canonical BF16 (+0.13 MiB FP32 mirror).\n");
}

} // namespace

int main() {
    // Pin to 8 physical Zen 5 AVX-512 cores (matches ds41_engine.h and tests/test_kv_engine.cpp).
    if (omp_get_max_threads() > 8) omp_set_num_threads(8);
    test_exactness_and_lifecycle();
    test_recall_and_needle_survival();
    benchmark_zen5_latency();
    std::printf("\n[ALL PASS] TasqLive128Indexer verification & Zen 5 AVX-512 benchmark complete.\n");
    return 0;
}
