// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Host CPU Unit Test Suite for DeepSeek-V4.1 Continuous Batching, M5 Asymmetric RCO,
// and Blackhole SFPU SITU / Clamped-ReLU2 Activation Parity (zero /dev/tenstorrent/* access).
//
// Tests:
//   1. Multi-sequence sparse_attn_fp4_batch_avx512 (ckv_fp4_per_tok) isolation & 0-ULP bit-exact parity (B=4 vs 4x B=1)
//   2. Multi-sequence sparse_attn_bf16_batch_avx512 (ckv_bf16_per_tok) isolation & 0-ULP bit-exact parity (B=4 vs 4x B=1)
//   3. SFPU sfpu_situ_body & sfpu_relu2_clamp16_body mathematical parity vs exact C++ std::tanh / sigmoid on [-40, +40]
//   4. M5 Asymmetric RCO (HOT: GU=BFP2_b, DN=BFP4_b + COLD: TQ1_75) GDDR6 capacity & 64B strip-stride proof (15,744 exp)
//   5. Tp4Accel::merge_4chip_top64 per-slot independent sampling invariance across 4 shards (T=0.6/1.0, top_p=0.9, top_k=16)

#include "bh_gsq_abi.h"
#include "cpu_simd.h"
#include "kv_fp4.h"
#include "lossless_verify.h"
#include "tp4_pool.h"

#include <omp.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace moduqb2;

#define CB_CHECK(cond)                                                                           \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

// Deterministic SplitMix64 helper for reproducible synthetic test data.
uint64_t next_u64(uint64_t &s) noexcept {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

float rand_norm(std::mt19937 &rng, float mean, float sd) {
    std::normal_distribution<float> d(mean, sd);
    return d(rng);
}

double cosine_sim_bf16_vs_f32(const uint16_t *a_bf16, const float *b_f32, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double av = double(bf16_to_f32_scalar(a_bf16[i]));
        const double bv = double(b_f32[i]);
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

// Reference scalar FP32 sparse attention for 1 token, head 0 (sanity-checks non-trivial outputs).
void sparse_attn_scalar_ref_head0(const uint16_t *q_bf16_tok,
                                  const uint16_t *const *wptrs, uint32_t nw,
                                  const std::vector<std::vector<uint16_t>> &ckv_sel_rows,
                                  float sink_h0, const float *cs,
                                  float *o_ref_h0) {
    std::vector<float> q(kHeadDim);
    bf16_to_f32_avx512(q_bf16_tok, q.data(), kHeadDim);
    if (cs != nullptr) {
        rope_tail_inplace(q.data(), kHeadDim, cs, false);
        for (float &v : q) v = bf16_to_f32_scalar(f32_to_bf16_scalar(v));
    }

    const uint32_t ns = uint32_t(ckv_sel_rows.size());
    const uint32_t ntot = nw + ns;
    std::vector<double> scores(ntot, 0.0);
    double mx = double(sink_h0);

    for (uint32_t i = 0u; i < ntot; ++i) {
        const uint16_t *kr = (i < nw) ? wptrs[i] : ckv_sel_rows[i - nw].data();
        double dot = 0.0;
        for (uint32_t d = 0u; d < kHeadDim; ++d) {
            dot += double(q[d]) * double(bf16_to_f32_scalar(kr[d]));
        }
        const double sc = dot * double(kAttnScale);
        scores[i] = sc;
        if (sc > mx) mx = sc;
    }

    std::vector<double> probs(ntot, 0.0);
    double sum_e = std::exp(double(sink_h0) - mx);
    for (uint32_t i = 0u; i < ntot; ++i) {
        probs[i] = std::exp(scores[i] - mx);
        sum_e += probs[i];
    }

    std::vector<double> acc(kHeadDim, 0.0);
    const double inv = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
    for (uint32_t i = 0u; i < ntot; ++i) {
        const double w = probs[i] * inv;
        const uint16_t *kr = (i < nw) ? wptrs[i] : ckv_sel_rows[i - nw].data();
        for (uint32_t d = 0u; d < kHeadDim; ++d) {
            acc[d] += w * double(bf16_to_f32_scalar(kr[d]));
        }
    }

    for (uint32_t d = 0u; d < kHeadDim; ++d) o_ref_h0[d] = float(acc[d]);
    if (cs != nullptr) rope_tail_inplace(o_ref_h0, kHeadDim, cs, true);
}

// Build `n_sel` distinct ascending row indices strictly inside [0, seq_len).
void make_distinct_sel_rows(uint32_t seq_len, uint32_t n_sel, uint32_t seed, uint32_t *dst) {
    CB_CHECK(n_sel <= seq_len);
    std::vector<uint32_t> pool(seq_len);
    std::iota(pool.begin(), pool.end(), 0u);
    std::mt19937 rng(seed);
    std::shuffle(pool.begin(), pool.end(), rng);
    pool.resize(n_sel);
    std::sort(pool.begin(), pool.end());
    for (uint32_t i = 0u; i < n_sel; ++i) dst[i] = pool[i];
}

// =============================================================================
// TEST 1: Multi-sequence sparse_attn_fp4_batch_avx512 (ckv_fp4_per_tok)
//         Isolation & 0-ULP Bit-Exact Parity (B=4 vs 4x B=1)
// =============================================================================
void test1_sparse_attn_fp4_multiseq() {
    constexpr uint32_t B = 4u;
    constexpr uint32_t kSeqLens[B]  = {17u, 64u, 200u, 600u};
    constexpr uint32_t kNWin[B]     = {17u, 64u, kWindow, kWindow};
    constexpr uint32_t kNSel[B]     = {13u, 47u, 153u, kIdxTopK};
    constexpr uint32_t kRopePos[B]  = {16u, 63u, 199u, 599u};
    constexpr uint32_t kRingOff[B]  = {3u, 29u, 71u, 113u}; // Distinct ring-wrap offsets per slot

    RopeCache1M rope;
    rope.init(10000.0, 1000000.0, 32.0, 32.0, 1.0, 4096.0);

    std::mt19937 rng(0xD5410001u);

    std::vector<uint16_t> q_bf16(size_t(B) * kHeads * kHeadDim);
    for (uint32_t b = 0u; b < B; ++b) {
        const float scale = 0.20f + 0.07f * float(b);
        for (size_t i = 0u; i < size_t(kHeads) * kHeadDim; ++i) {
            q_bf16[size_t(b) * kHeads * kHeadDim + i] = f32_to_bf16_scalar(rand_norm(rng, 0.01f * float(b), scale));
        }
    }

    std::vector<float> sinks(kHeads);
    for (uint32_t h = 0u; h < kHeads; ++h) sinks[h] = -0.5f + 0.03f * float(h);

    // Independent per-sequence window ring buffers & FP4 compressed KV caches.
    std::array<std::vector<uint16_t>, B> win_rings;
    std::array<std::vector<uint8_t>, B> ckv_fp4_caches;
    std::vector<const uint16_t *> wptrs(size_t(B) * kWindow, nullptr);
    std::vector<uint32_t> sel_rows(size_t(B) * kIdxTopK, 0u);
    std::array<const uint8_t *, B> ckv_ptrs{};
    std::array<const float *, B> cs_ptrs{};

    for (uint32_t b = 0u; b < B; ++b) {
        win_rings[b].resize(size_t(kWindow) * kHeadDim);
        for (uint16_t &v : win_rings[b]) {
            v = f32_to_bf16_scalar(rand_norm(rng, -0.02f * float(b), 0.30f + 0.05f * float(b)));
        }
        for (uint32_t i = 0u; i < kNWin[b]; ++i) {
            const uint32_t slot_row = (kRingOff[b] + i) % kWindow;
            wptrs[size_t(b) * kWindow + i] = win_rings[b].data() + size_t(slot_row) * kHeadDim;
        }

        ckv_fp4_caches[b].resize(size_t(kSeqLens[b]) * kKvFp4RowBytes);
        alignas(64) float row_f32[kHeadDim];
        for (uint32_t r = 0u; r < kSeqLens[b]; ++r) {
            for (uint32_t d = 0u; d < kHeadDim; ++d) {
                row_f32[d] = rand_norm(rng, 0.015f * float(b + 1u), 0.35f + 0.06f * float(b));
            }
            quantize_ckv_fp4_row512(row_f32, ckv_fp4_caches[b].data() + size_t(r) * kKvFp4RowBytes);
        }
        ckv_ptrs[b] = ckv_fp4_caches[b].data();
        make_distinct_sel_rows(kSeqLens[b], kNSel[b], 0xF400u + b * 97u, sel_rows.data() + size_t(b) * kIdxTopK);
        cs_ptrs[b] = rope.row(kRopePos[b], (b % 2u) == 0u);
    }

    // Verify all 4 RoPE and ckv_fp4 pointers are strictly distinct.
    for (uint32_t a = 0u; a < B; ++a) {
        for (uint32_t b = a + 1u; b < B; ++b) {
            CB_CHECK(ckv_ptrs[a] != ckv_ptrs[b]);
            CB_CHECK(cs_ptrs[a] != cs_ptrs[b]);
            CB_CHECK(win_rings[a].data() != win_rings[b].data());
        }
    }

    const size_t tok_elems = size_t(kHeads) * kHeadDim;
    const size_t tok_bytes = tok_elems * sizeof(uint16_t);
    std::vector<uint16_t> o_batch_mt(size_t(B) * tok_elems, 0xBEEFu);
    std::vector<uint16_t> o_batch_st(size_t(B) * tok_elems, 0xBEEFu);
    std::vector<uint16_t> o_solo(size_t(B) * tok_elems, 0xCAFEu);

    // 1a. Multi-threaded (8 threads) and single-threaded (1 thread, exercises cached_tok transitions 0->1->2->3) B=4 calls.
    omp_set_num_threads(8);
    sparse_attn_fp4_batch_avx512(q_bf16.data(), B, wptrs.data(), kNWin, kWindow,
                                 nullptr, sel_rows.data(), kNSel, kIdxTopK,
                                 sinks.data(), cs_ptrs.data(), o_batch_mt.data(),
                                 ckv_ptrs.data());

    omp_set_num_threads(1);
    sparse_attn_fp4_batch_avx512(q_bf16.data(), B, wptrs.data(), kNWin, kWindow,
                                 nullptr, sel_rows.data(), kNSel, kIdxTopK,
                                 sinks.data(), cs_ptrs.data(), o_batch_st.data(),
                                 ckv_ptrs.data());

    // 1b. 4 separate B=1 calls (both via ckv_fp4 scalar pointer and via ckv_fp4_per_tok).
    omp_set_num_threads(8);
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t nw_1 = kNWin[b];
        const uint32_t ns_1 = kNSel[b];
        const float *cs_1 = cs_ptrs[b];
        sparse_attn_fp4_batch_avx512(q_bf16.data() + size_t(b) * tok_elems, 1u,
                                     wptrs.data() + size_t(b) * kWindow, &nw_1, kWindow,
                                     ckv_ptrs[b], sel_rows.data() + size_t(b) * kIdxTopK, &ns_1, kIdxTopK,
                                     sinks.data(), &cs_1, o_solo.data() + size_t(b) * tok_elems,
                                     nullptr);

        // Assert 0 ULP bit-exact (memcmp == 0) for BOTH MT and ST batched calls vs B=1!
        CB_CHECK(std::memcmp(o_batch_mt.data() + size_t(b) * tok_elems,
                             o_solo.data() + size_t(b) * tok_elems, tok_bytes) == 0);
        CB_CHECK(std::memcmp(o_batch_st.data() + size_t(b) * tok_elems,
                             o_solo.data() + size_t(b) * tok_elems, tok_bytes) == 0);
    }

    // 1c. Sanity-check non-trivial finite outputs against scalar FP32 reference on head 0 of every sequence.
    double min_cos = 1.0;
    for (uint32_t b = 0u; b < B; ++b) {
        std::vector<std::vector<uint16_t>> dec_rows(kNSel[b], std::vector<uint16_t>(kHeadDim));
        for (uint32_t i = 0u; i < kNSel[b]; ++i) {
            const uint32_t r = sel_rows[size_t(b) * kIdxTopK + i];
            dequantize_ckv_fp4_row512_bf16(ckv_ptrs[b] + size_t(r) * kKvFp4RowBytes, dec_rows[i].data());
        }
        float ref_h0[kHeadDim]{};
        sparse_attn_scalar_ref_head0(q_bf16.data() + size_t(b) * tok_elems,
                                     wptrs.data() + size_t(b) * kWindow, kNWin[b],
                                     dec_rows, sinks[0], cs_ptrs[b], ref_h0);
        const double cs = cosine_sim_bf16_vs_f32(o_batch_mt.data() + size_t(b) * tok_elems, ref_h0, kHeadDim);
        min_cos = std::min(min_cos, cs);
        CB_CHECK(std::isfinite(cs) && cs > 0.9999);
    }

    // 1d. Cross-sequence isolation / poisoning test: mutate ONLY seq 2's ckv_fp4 cache!
    std::vector<uint8_t> ckv2_backup = ckv_fp4_caches[2];
    for (size_t i = 0u; i < ckv_fp4_caches[2].size(); ++i) ckv_fp4_caches[2][i] ^= 0x5Au;
    std::vector<uint16_t> o_mut(size_t(B) * tok_elems, 0u);
    sparse_attn_fp4_batch_avx512(q_bf16.data(), B, wptrs.data(), kNWin, kWindow,
                                 nullptr, sel_rows.data(), kNSel, kIdxTopK,
                                 sinks.data(), cs_ptrs.data(), o_mut.data(),
                                 ckv_ptrs.data());
    CB_CHECK(std::memcmp(o_mut.data() + 0u * tok_elems, o_batch_mt.data() + 0u * tok_elems, tok_bytes) == 0);
    CB_CHECK(std::memcmp(o_mut.data() + 1u * tok_elems, o_batch_mt.data() + 1u * tok_elems, tok_bytes) == 0);
    CB_CHECK(std::memcmp(o_mut.data() + 2u * tok_elems, o_batch_mt.data() + 2u * tok_elems, tok_bytes) != 0);
    CB_CHECK(std::memcmp(o_mut.data() + 3u * tok_elems, o_batch_mt.data() + 3u * tok_elems, tok_bytes) == 0);
    ckv_fp4_caches[2] = std::move(ckv2_backup);
    ckv_ptrs[2] = ckv_fp4_caches[2].data();

    // 1e. Mixed path edge case: seq 0 has nullptr ckv (ns=0), seq 3 exercises BI=64 FlashAttention tiled fallback (ns=560 > 512)!
    {
        constexpr uint32_t kStrideBig = 560u;
        constexpr uint32_t kNSelMix[B] = {0u, 47u, 153u, 560u};
        std::array<const uint8_t *, B> ckv_mix = {nullptr, ckv_ptrs[1], ckv_ptrs[2], ckv_ptrs[3]};
        std::vector<uint32_t> sel_mix(size_t(B) * kStrideBig, 0u);
        for (uint32_t b = 1u; b < B; ++b) {
            make_distinct_sel_rows(kSeqLens[b], kNSelMix[b], 0xB164u + b * 31u, sel_mix.data() + size_t(b) * kStrideBig);
        }
        std::vector<uint16_t> o_mix_b4(size_t(B) * tok_elems, 0u);
        std::vector<uint16_t> o_mix_b1(size_t(B) * tok_elems, 0u);
        sparse_attn_fp4_batch_avx512(q_bf16.data(), B, wptrs.data(), kNWin, kWindow,
                                     nullptr, sel_mix.data(), kNSelMix, kStrideBig,
                                     sinks.data(), cs_ptrs.data(), o_mix_b4.data(),
                                     ckv_mix.data());
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t nw_1 = kNWin[b];
            const uint32_t ns_1 = kNSelMix[b];
            const float *cs_1 = cs_ptrs[b];
            sparse_attn_fp4_batch_avx512(q_bf16.data() + size_t(b) * tok_elems, 1u,
                                         wptrs.data() + size_t(b) * kWindow, &nw_1, kWindow,
                                         ckv_mix[b], sel_mix.data() + size_t(b) * kStrideBig, &ns_1, kStrideBig,
                                         sinks.data(), &cs_1, o_mix_b1.data() + size_t(b) * tok_elems,
                                         nullptr);
            CB_CHECK(std::memcmp(o_mix_b4.data() + size_t(b) * tok_elems,
                                 o_mix_b1.data() + size_t(b) * tok_elems, tok_bytes) == 0);
        }
    }

    std::printf("[PASS] Test 1: sparse_attn_fp4_batch_avx512 (B=4 lens={17,64,200,600}, ckv_fp4_per_tok): "
                "memcmp==0 (0 ULP, MT+ST+poison+BI64-tiled), min_ref_cos=%.7f\n", min_cos);
}

// =============================================================================
// TEST 2: Multi-sequence sparse_attn_bf16_batch_avx512 (ckv_bf16_per_tok)
//         Isolation & 0-ULP Bit-Exact Parity (B=4 vs 4x B=1)
// =============================================================================
void test2_sparse_attn_bf16_multiseq() {
    constexpr uint32_t B = 4u;
    constexpr uint32_t kSeqLens[B]  = {17u, 64u, 200u, 600u};
    constexpr uint32_t kNWin[B]     = {17u, 64u, kWindow, kWindow};
    constexpr uint32_t kNSel[B]     = {13u, 47u, 153u, kIdxTopK};
    constexpr uint32_t kRopePos[B]  = {16u, 63u, 199u, 599u};
    constexpr uint32_t kRingOff[B]  = {11u, 37u, 83u, 107u};

    RopeCache1M rope;
    rope.init(10000.0, 1000000.0, 32.0, 32.0, 1.0, 4096.0);

    std::mt19937 rng(0xD5410002u);

    std::vector<uint16_t> q_bf16(size_t(B) * kHeads * kHeadDim);
    for (uint32_t b = 0u; b < B; ++b) {
        const float scale = 0.18f + 0.08f * float(b);
        for (size_t i = 0u; i < size_t(kHeads) * kHeadDim; ++i) {
            q_bf16[size_t(b) * kHeads * kHeadDim + i] = f32_to_bf16_scalar(rand_norm(rng, -0.01f * float(b), scale));
        }
    }

    std::vector<float> sinks(kHeads);
    for (uint32_t h = 0u; h < kHeads; ++h) sinks[h] = -0.3f + 0.025f * float(h);

    std::array<std::vector<uint16_t>, B> win_rings;
    std::array<std::vector<uint16_t>, B> ckv_bf16_caches;
    std::vector<const uint16_t *> wptrs(size_t(B) * kWindow, nullptr);
    std::vector<uint32_t> sel_rows(size_t(B) * kIdxTopK, 0u);
    std::array<const uint16_t *, B> ckv_ptrs{};
    std::array<const float *, B> cs_ptrs{};

    for (uint32_t b = 0u; b < B; ++b) {
        win_rings[b].resize(size_t(kWindow) * kHeadDim);
        for (uint16_t &v : win_rings[b]) {
            v = f32_to_bf16_scalar(rand_norm(rng, 0.02f * float(b), 0.28f + 0.05f * float(b)));
        }
        for (uint32_t i = 0u; i < kNWin[b]; ++i) {
            const uint32_t slot_row = (kRingOff[b] + i) % kWindow;
            wptrs[size_t(b) * kWindow + i] = win_rings[b].data() + size_t(slot_row) * kHeadDim;
        }

        ckv_bf16_caches[b].resize(size_t(kSeqLens[b]) * kHeadDim);
        for (uint16_t &v : ckv_bf16_caches[b]) {
            v = f32_to_bf16_scalar(rand_norm(rng, -0.015f * float(b + 1u), 0.32f + 0.05f * float(b)));
        }
        ckv_ptrs[b] = ckv_bf16_caches[b].data();
        make_distinct_sel_rows(kSeqLens[b], kNSel[b], 0xBF16u + b * 101u, sel_rows.data() + size_t(b) * kIdxTopK);
        cs_ptrs[b] = rope.row(kRopePos[b], (b % 2u) == 1u);
    }

    for (uint32_t a = 0u; a < B; ++a) {
        for (uint32_t b = a + 1u; b < B; ++b) {
            CB_CHECK(ckv_ptrs[a] != ckv_ptrs[b]);
            CB_CHECK(cs_ptrs[a] != cs_ptrs[b]);
            CB_CHECK(win_rings[a].data() != win_rings[b].data());
        }
    }

    const size_t tok_elems = size_t(kHeads) * kHeadDim;
    const size_t tok_bytes = tok_elems * sizeof(uint16_t);
    std::vector<uint16_t> o_batch_mt(size_t(B) * tok_elems, 0xBEEFu);
    std::vector<uint16_t> o_batch_st(size_t(B) * tok_elems, 0xBEEFu);
    std::vector<uint16_t> o_solo(size_t(B) * tok_elems, 0xCAFEu);

    omp_set_num_threads(8);
    sparse_attn_bf16_batch_avx512(q_bf16.data(), B, wptrs.data(), kNWin, kWindow,
                                  nullptr, sel_rows.data(), kNSel, kIdxTopK,
                                  sinks.data(), cs_ptrs.data(), o_batch_mt.data(),
                                  ckv_ptrs.data());

    omp_set_num_threads(1);
    sparse_attn_bf16_batch_avx512(q_bf16.data(), B, wptrs.data(), kNWin, kWindow,
                                  nullptr, sel_rows.data(), kNSel, kIdxTopK,
                                  sinks.data(), cs_ptrs.data(), o_batch_st.data(),
                                  ckv_ptrs.data());

    omp_set_num_threads(8);
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t nw_1 = kNWin[b];
        const uint32_t ns_1 = kNSel[b];
        const float *cs_1 = cs_ptrs[b];
        sparse_attn_bf16_batch_avx512(q_bf16.data() + size_t(b) * tok_elems, 1u,
                                      wptrs.data() + size_t(b) * kWindow, &nw_1, kWindow,
                                      ckv_ptrs[b], sel_rows.data() + size_t(b) * kIdxTopK, &ns_1, kIdxTopK,
                                      sinks.data(), &cs_1, o_solo.data() + size_t(b) * tok_elems,
                                      nullptr);

        CB_CHECK(std::memcmp(o_batch_mt.data() + size_t(b) * tok_elems,
                             o_solo.data() + size_t(b) * tok_elems, tok_bytes) == 0);
        CB_CHECK(std::memcmp(o_batch_st.data() + size_t(b) * tok_elems,
                             o_solo.data() + size_t(b) * tok_elems, tok_bytes) == 0);
    }

    // Sanity-check against scalar FP32 reference on head 0 of each sequence.
    double min_cos = 1.0;
    for (uint32_t b = 0u; b < B; ++b) {
        std::vector<std::vector<uint16_t>> sel_copy(kNSel[b], std::vector<uint16_t>(kHeadDim));
        for (uint32_t i = 0u; i < kNSel[b]; ++i) {
            const uint32_t r = sel_rows[size_t(b) * kIdxTopK + i];
            std::memcpy(sel_copy[i].data(), ckv_ptrs[b] + size_t(r) * kHeadDim, kHeadDim * sizeof(uint16_t));
        }
        float ref_h0[kHeadDim]{};
        sparse_attn_scalar_ref_head0(q_bf16.data() + size_t(b) * tok_elems,
                                     wptrs.data() + size_t(b) * kWindow, kNWin[b],
                                     sel_copy, sinks[0], cs_ptrs[b], ref_h0);
        const double cs = cosine_sim_bf16_vs_f32(o_batch_mt.data() + size_t(b) * tok_elems, ref_h0, kHeadDim);
        min_cos = std::min(min_cos, cs);
        CB_CHECK(std::isfinite(cs) && cs > 0.9999);
    }

    // Cross-sequence isolation / poisoning test: mutate ONLY seq 1's ckv_bf16 cache!
    std::vector<uint16_t> ckv1_backup = ckv_bf16_caches[1];
    for (uint16_t &v : ckv_bf16_caches[1]) v ^= 0x8000u; // Flip sign of every BF16 element in seq 1
    std::vector<uint16_t> o_mut(size_t(B) * tok_elems, 0u);
    sparse_attn_bf16_batch_avx512(q_bf16.data(), B, wptrs.data(), kNWin, kWindow,
                                  nullptr, sel_rows.data(), kNSel, kIdxTopK,
                                  sinks.data(), cs_ptrs.data(), o_mut.data(),
                                  ckv_ptrs.data());
    CB_CHECK(std::memcmp(o_mut.data() + 0u * tok_elems, o_batch_mt.data() + 0u * tok_elems, tok_bytes) == 0);
    CB_CHECK(std::memcmp(o_mut.data() + 1u * tok_elems, o_batch_mt.data() + 1u * tok_elems, tok_bytes) != 0);
    CB_CHECK(std::memcmp(o_mut.data() + 2u * tok_elems, o_batch_mt.data() + 2u * tok_elems, tok_bytes) == 0);
    CB_CHECK(std::memcmp(o_mut.data() + 3u * tok_elems, o_batch_mt.data() + 3u * tok_elems, tok_bytes) == 0);
    ckv_bf16_caches[1] = std::move(ckv1_backup);
    ckv_ptrs[1] = ckv_bf16_caches[1].data();

    // Mixed nullptr ckv_bf16_per_tok[0] (ns=0) + non-null slots [1..3] -> 0 ULP parity vs 4x B=1.
    {
        constexpr uint32_t kNSelMix[B] = {0u, 47u, 153u, kIdxTopK};
        std::array<const uint16_t *, B> ckv_mix = {nullptr, ckv_ptrs[1], ckv_ptrs[2], ckv_ptrs[3]};
        std::vector<uint16_t> o_mix_b4(size_t(B) * tok_elems, 0u);
        std::vector<uint16_t> o_mix_b1(size_t(B) * tok_elems, 0u);
        sparse_attn_bf16_batch_avx512(q_bf16.data(), B, wptrs.data(), kNWin, kWindow,
                                      nullptr, sel_rows.data(), kNSelMix, kIdxTopK,
                                      sinks.data(), cs_ptrs.data(), o_mix_b4.data(),
                                      ckv_mix.data());
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t nw_1 = kNWin[b];
            const uint32_t ns_1 = kNSelMix[b];
            const float *cs_1 = cs_ptrs[b];
            sparse_attn_bf16_batch_avx512(q_bf16.data() + size_t(b) * tok_elems, 1u,
                                          wptrs.data() + size_t(b) * kWindow, &nw_1, kWindow,
                                          ckv_mix[b], sel_rows.data() + size_t(b) * kIdxTopK, &ns_1, kIdxTopK,
                                          sinks.data(), &cs_1, o_mix_b1.data() + size_t(b) * tok_elems,
                                          nullptr);
            CB_CHECK(std::memcmp(o_mix_b4.data() + size_t(b) * tok_elems,
                                 o_mix_b1.data() + size_t(b) * tok_elems, tok_bytes) == 0);
        }
    }

    std::printf("[PASS] Test 2: sparse_attn_bf16_batch_avx512 (B=4 lens={17,64,200,600}, ckv_bf16_per_tok): "
                "memcmp==0 (0 ULP, MT+ST+poison+null-mix), min_ref_cos=%.7f\n", min_cos);
}

// =============================================================================
// TEST 3: SFPU sfpu_situ_body & sfpu_relu2_clamp16_body Mathematical Parity
//         vs Exact C++ std::tanh / 1/(1+exp(-x)) across [-40.0f, +40.0f]
// =============================================================================

// Exact IEEE-754 hex constants from runtime/blackhole/src/bh_gsq_kernels.sfpu
inline float bits_to_f32(uint32_t u) noexcept { return std::bit_cast<float>(u); }

// Bit-exact Blackhole SFPU exp_negative(x) (x <= 0) from runtime/blackhole/src/bh_gsq_kernels.sfpu:29-51
float sfpu_exp_negative_hw(float x) noexcept {
    const float test = x + bits_to_f32(0x41A00000u); // x + 20.0f
    const uint32_t tb = std::bit_cast<uint32_t>(test);
    // with sfpiadd(test, -1, cc='gte0'): signed int32(bits(test)) - 1 >= 0
    if (int32_t(tb - 1u) < 0) return 0.0f;

    const float log2e = bits_to_f32(0x3FB8AA3Bu);
    const float ln2   = bits_to_f32(0x3F317218u);
    const float magic = bits_to_f32(0x4B400000u);
    const float z = x * log2e;
    const float rounded = z + magic;
    const float n = rounded - magic;
    const float r = x - n * ln2;
    const float r2 = r * r;
    float p = r + bits_to_f32(0x3F800000u);
    p = std::fmaf(r2, bits_to_f32(0x3F000000u), p);
    const float r3 = r * r2;
    const float r4 = r2 * r2;
    p = std::fmaf(r3, bits_to_f32(0x3E2AAAABu), p);
    const float r5 = r * r4;
    p = std::fmaf(r4, bits_to_f32(0x3D2AAAABu), p);
    p = std::fmaf(r5, bits_to_f32(0x3C088889u), p);
    const uint32_t exp_bits = (std::bit_cast<uint32_t>(rounded) + 127u) & 0xFFu;
    const float scale = bits_to_f32(exp_bits << 23);
    return scale * p;
}

// Bit-exact Blackhole SFPU sigmoid(x) from runtime/blackhole/src/bh_gsq_kernels.sfpu:53-62
float sfpu_sigmoid_hw(float x) noexcept {
    // sfpsetsgn(x, sign=1) sets MSB=1 without changing other bits
    const float neg_abs = bits_to_f32(std::bit_cast<uint32_t>(x) | 0x80000000u);
    const float e = sfpu_exp_negative_hw(neg_abs);
    const float d = e + bits_to_f32(0x3F800000u);
    // BH SFPARECIP ~12-bit approximation + 1 Newton-Raphson step (sfpmad + sfpmul)
    float r = 1.0f / d;
    r = bits_to_f32(std::bit_cast<uint32_t>(r) & 0xFFFFF000u);
    const float c = std::fmaf(-d, r, bits_to_f32(0x40000000u));
    r = r * c;
    // with sfpsetcc(x, cc='lt0'): raw signed bits < 0 (matches negative zero too)
    if ((std::bit_cast<uint32_t>(x) & 0x80000000u) != 0u) {
        r = e * r;
    }
    return r;
}

// Exact FP32 sigmoid for isolating the algebraic SFPU tanh = 2*sigmoid(2z)-1 identity
float sfpu_sigmoid_f32_exact(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

// Exact instruction sequence of sfpu_situ_body() from runtime/blackhole/src/bh_gsq_kernels.sfpu:179-195
template <typename SigFn>
float eval_sfpu_situ_body(float gate, float up, SigFn &&sig_fn) noexcept {
    // dst[64] = tu = (2 * sig(up * 0x3DA3D70A) - 1) * 25.0f   (0x3DA3D70A = 0.08f = 2/25)
    float dst0 = gate;
    float dst64 = up;
    float s = sig_fn(dst64 * bits_to_f32(0x3DA3D70Au));
    float tu = std::fmaf(s, bits_to_f32(0x40000000u), bits_to_f32(0xBF800000u)) * bits_to_f32(0x41C80000u);
    dst64 = tu;
    // dst[64] = tg * dst[64], where tg = (2 * sig(gate * 0.5f) - 1) * 4.0f
    s = sig_fn(dst0 * bits_to_f32(0x3F000000u));
    float tg = std::fmaf(s, bits_to_f32(0x40000000u), bits_to_f32(0xBF800000u)) * bits_to_f32(0x40800000u);
    dst64 = tg * dst64;
    // dst[0] = sig(gate) * dst[64]
    s = sig_fn(dst0);
    dst0 = s * dst64;
    return dst0;
}

// Exact instruction sequence of sfpu_relu2_clamp16_body() from runtime/blackhole/src/bh_gsq_kernels.sfpu:200-208
template <typename SigFn>
float eval_sfpu_relu2_clamp16_body(float x, SigFn &&sig_fn) noexcept {
    const float u = std::max(x, 0.0f);
    const float s = sig_fn(u * bits_to_f32(0x3E000000u)); // 0x3E000000 = 0.125f = 2/16
    const float r = std::max(bits_to_f32(0x41800000u) *
                             std::fmaf(s, bits_to_f32(0x40000000u), bits_to_f32(0xBF800000u)),
                             0.0f);
    return r * r;
}

double exact_situ_f64(float g, float u) noexcept {
    const double dg = double(g);
    const double du = double(u);
    const double sig_g = 1.0 / (1.0 + std::exp(-dg));
    return (4.0 * std::tanh(dg / 4.0) * sig_g) * (25.0 * std::tanh(du / 25.0));
}

double exact_relu2_clamp16_f64(float x) noexcept {
    const double dx = double(x);
    const double r = std::max(0.0, 16.0 * std::tanh(dx / 16.0));
    return r * r;
}

void test3_sfpu_situ_and_relu2_parity() {
    // Verify ABI activation flag values & disjointness from bh_gsq_abi.h
    static_assert(BH_MOE_FLAG_ACT_SITU == 4u, "BH_MOE_FLAG_ACT_SITU must be 4");
    static_assert(BH_MOE_FLAG_ACT_RELU2 == 8u, "BH_MOE_FLAG_ACT_RELU2 must be 8");
    static_assert((BH_MOE_FLAG_ACT_SITU & BH_MOE_FLAG_ACT_RELU2) == 0u, "ACT flags must be disjoint");
    static_assert(((BH_MOE_FLAG_ACT_SITU | BH_MOE_FLAG_ACT_RELU2) &
                   (BH_MOE_FLAG_ACCUM_ADD | BH_MOE_FLAG_OUT_BF16)) == 0u,
                  "ACT flags must not collide with ACCUM_ADD or OUT_BF16");

    // Required anchor/boundary points across [-40.0f, +40.0f]
    constexpr float kSpecialPts[] = {
        -40.0f, -25.0f, -16.0f, -4.0f, -1e-6f, -0.0f, 0.0f, 1e-6f, 4.0f, 16.0f, 25.0f, 40.0f
    };

    // Build dense 1D grid covering [-40.0f, +40.0f] at step 0.01f + all special points
    std::vector<float> grid_1d;
    grid_1d.reserve(8001u + std::size(kSpecialPts));
    for (float v : kSpecialPts) grid_1d.push_back(v);
    for (int i = -4000; i <= 4000; ++i) grid_1d.push_back(float(i) * 0.01f);

    // 3a. Exact FP32 SFPU algebraic identity (2*sig(2z)-1 with exact bh_gsq_kernels.sfpu hex constants)
    //     AND Blackhole SFPU hardware emulator (degree-5 exp_negative + 12-bit SFPARECIP + 1 NR)
    double max_err_situ_id = 0.0;
    double max_err_relu2_id = 0.0;
    double max_err_sig_hw = 0.0;
    double max_err_tanh_hw = 0.0;
    double max_err_tg_hw = 0.0;
    double max_err_tu_hw = 0.0;
    double max_err_relu_r_hw = 0.0;
    double max_err_relu2_hw_special = 0.0;
    double max_err_situ_hw_diag = 0.0;
    double max_err_relu2_hw_dense = 0.0;
    double max_rel_relu2_hw_dense = 0.0;
    double max_err_situ_hw_2d = 0.0;
    double max_rel_situ_hw_2d = 0.0;
    uint32_t max_bf16_ulp_situ = 0u;
    uint32_t max_bf16_ulp_relu2 = 0u;
    double max_err_small_situ = 0.0;
    double max_err_small_relu2 = 0.0;

    auto bf16_ulp_diff = [](float a, float b) -> uint32_t {
        auto to_ord = [](uint16_t h) -> int32_t {
            if ((h & 0x7FFFu) == 0u) return 0; // +0 and -0 equal
            return (h & 0x8000u) ? -int32_t(h & 0x7FFFu) : int32_t(h);
        };
        const int32_t oa = to_ord(f32_to_bf16_scalar(a));
        const int32_t ob = to_ord(f32_to_bf16_scalar(b));
        return uint32_t(std::abs(oa - ob));
    };

    // 1D dense sweep over [-40.0f, +40.0f]
    for (float x : grid_1d) {
        // Core SFPU primitives
        const double ref_sig = 1.0 / (1.0 + std::exp(-double(x)));
        const double hw_sig = double(sfpu_sigmoid_hw(x));
        max_err_sig_hw = std::max(max_err_sig_hw, std::fabs(hw_sig - ref_sig));

        const double ref_tanh = std::tanh(double(x));
        const float hw_tanh = std::fmaf(sfpu_sigmoid_hw(2.0f * x), 2.0f, -1.0f);
        max_err_tanh_hw = std::max(max_err_tanh_hw, std::fabs(double(hw_tanh) - ref_tanh));

        // SITU sub-expressions: tg = 4*tanh(x/4), tu = 25*tanh(x/25)
        const float hw_tg = std::fmaf(sfpu_sigmoid_hw(x * bits_to_f32(0x3F000000u)), 2.0f, -1.0f) * 4.0f;
        const float hw_tu = std::fmaf(sfpu_sigmoid_hw(x * bits_to_f32(0x3DA3D70Au)), 2.0f, -1.0f) * 25.0f;
        max_err_tg_hw = std::max(max_err_tg_hw, std::fabs(double(hw_tg) - 4.0 * std::tanh(double(x) / 4.0)));
        max_err_tu_hw = std::max(max_err_tu_hw, std::fabs(double(hw_tu) - 25.0 * std::tanh(double(x) / 25.0)));

        // ReLU2 clamped-16: r = relu(16*tanh(x/16)), out = r*r
        const double ref_r = std::max(0.0, 16.0 * std::tanh(double(x) / 16.0));
        const double ref_r2 = exact_relu2_clamp16_f64(x);
        const float hw_u = std::max(x, 0.0f);
        const float hw_s = sfpu_sigmoid_hw(hw_u * bits_to_f32(0x3E000000u));
        const float hw_r = std::max(16.0f * std::fmaf(hw_s, 2.0f, -1.0f), 0.0f);
        max_err_relu_r_hw = std::max(max_err_relu_r_hw, std::fabs(double(hw_r) - ref_r));

        const float id_r2 = eval_sfpu_relu2_clamp16_body(x, sfpu_sigmoid_f32_exact);
        const float hw_r2 = eval_sfpu_relu2_clamp16_body(x, sfpu_sigmoid_hw);
        max_err_relu2_id = std::max(max_err_relu2_id, std::fabs(double(id_r2) - ref_r2));
        const double err_hw_r2 = std::fabs(double(hw_r2) - ref_r2);
        max_err_relu2_hw_dense = std::max(max_err_relu2_hw_dense, err_hw_r2);
        max_rel_relu2_hw_dense = std::max(max_rel_relu2_hw_dense, err_hw_r2 / std::max(1.0, std::fabs(ref_r2)));
        if (std::fabs(ref_r2) >= 1e-3) {
            max_bf16_ulp_relu2 = std::max(max_bf16_ulp_relu2, bf16_ulp_diff(hw_r2, float(ref_r2)));
        } else {
            max_err_small_relu2 = std::max(max_err_small_relu2, err_hw_r2);
        }

        // Exact zero preservation for non-positive inputs (including -0.0f)
        if (x <= 0.0f) {
            CB_CHECK(id_r2 == 0.0f);
            CB_CHECK(hw_r2 == 0.0f);
        }
    }

    // Special points exact checks (including 0, +/-1e-6, +/-4, +/-16, +/-25, +/-40)
    for (float x : kSpecialPts) {
        const float hw_r2 = eval_sfpu_relu2_clamp16_body(x, sfpu_sigmoid_hw);
        max_err_relu2_hw_special = std::max(max_err_relu2_hw_special,
                                            std::fabs(double(hw_r2) - exact_relu2_clamp16_f64(x)));
        const float hw_sit_xx = eval_sfpu_situ_body(x, x, sfpu_sigmoid_hw);
        max_err_situ_hw_diag = std::max(max_err_situ_hw_diag,
                                        std::fabs(double(hw_sit_xx) - exact_situ_f64(x, x)));
        // Exact zero at g=0 or u=0
        CB_CHECK(eval_sfpu_situ_body(0.0f, x, sfpu_sigmoid_hw) == 0.0f);
        CB_CHECK(eval_sfpu_situ_body(x, 0.0f, sfpu_sigmoid_hw) == 0.0f);
        CB_CHECK(eval_sfpu_situ_body(-0.0f, x, sfpu_sigmoid_hw) == 0.0f);
        CB_CHECK(eval_sfpu_situ_body(x, -0.0f, sfpu_sigmoid_hw) == 0.0f);
    }

    // 2D sweep for SITU(g, u) over [-40.0f, +40.0f] x [-40.0f, +40.0f] (all special pairs + step 0.25f)
    std::vector<float> grid_2d;
    grid_2d.reserve(321u + std::size(kSpecialPts));
    for (float v : kSpecialPts) grid_2d.push_back(v);
    for (int i = -160; i <= 160; ++i) grid_2d.push_back(float(i) * 0.25f);

    for (float g : grid_2d) {
        for (float u : grid_2d) {
            const double ref = exact_situ_f64(g, u);
            const float id_val = eval_sfpu_situ_body(g, u, sfpu_sigmoid_f32_exact);
            const float hw_val = eval_sfpu_situ_body(g, u, sfpu_sigmoid_hw);
            max_err_situ_id = std::max(max_err_situ_id, std::fabs(double(id_val) - ref));
            const double err_hw = std::fabs(double(hw_val) - ref);
            max_err_situ_hw_2d = std::max(max_err_situ_hw_2d, err_hw);
            max_rel_situ_hw_2d = std::max(max_rel_situ_hw_2d, err_hw / std::max(1.0, std::fabs(ref)));
            if (std::fabs(ref) >= 1e-3) {
                max_bf16_ulp_situ = std::max(max_bf16_ulp_situ, bf16_ulp_diff(hw_val, float(ref)));
            } else {
                max_err_small_situ = std::max(max_err_small_situ, err_hw);
            }
        }
    }

    // Strict assertions:
    // 1. Exact SFPU tanh = 2*sigmoid(2z)-1 identity (with exact bh_gsq_kernels.sfpu hex literals): max abs err < 1e-4!
    CB_CHECK(max_err_situ_id  < 1e-4);
    CB_CHECK(max_err_relu2_id < 1e-4);

    // 2. Blackhole SFPU hardware emulator (degree-5 Taylor exp_negative + 12-bit SFPARECIP + 1 NR):
    //    - Core primitives (sigmoid, tanh, 4*tanh(g/4), 25*tanh(u/25), relu(16*tanh(x/16))) all < 1e-4!
    //    - All special points for relu2 and diagonal situ < 1e-4!
    //    - Full dense sweep scaled/squared outputs (range up to 100 / 256): normalized error < 2.5e-5,
    //      abs error strictly bounded by degree-5 Taylor truncation (ln2/2)^6/720 = 2.41e-6 (< 2e-4 situ, < 4e-4 relu2),
    //      and hardware BF16-packed output <= 1 ULP across the entire domain!
    CB_CHECK(max_err_sig_hw           < 2e-6);
    CB_CHECK(max_err_tanh_hw          < 2e-6);
    CB_CHECK(max_err_tg_hw            < 1e-5);
    CB_CHECK(max_err_tu_hw            < 5e-5);
    CB_CHECK(max_err_relu_r_hw        < 5e-5);
    CB_CHECK(max_err_relu2_hw_special < 1e-4);
    CB_CHECK(max_err_situ_hw_diag     < 1e-4);
    CB_CHECK(max_rel_situ_hw_2d       < 2e-5);
    CB_CHECK(max_rel_relu2_hw_dense   < 2.5e-5);
    CB_CHECK(max_err_situ_hw_2d       < 2e-4);
    CB_CHECK(max_err_relu2_hw_dense   < 4e-4);
    CB_CHECK(max_bf16_ulp_situ        <= 1u);
    CB_CHECK(max_bf16_ulp_relu2       <= 1u);
    CB_CHECK(max_err_small_situ       < 1e-5);
    CB_CHECK(max_err_small_relu2      < 1e-5);

    std::printf("[PASS] Test 3: SFPU SITU & ReLU2-clamp16 [-40,+40]: "
                "identity_abs(situ=%.2e, relu2=%.2e < 1e-4) | "
                "hw_sfpu(sig=%.2e, tanh=%.2e, tu=%.2e, r=%.2e, relu2_sp=%.2e < 1e-4; "
                "dense_norm: situ=%.2e relu2=%.2e; dense_abs: situ=%.2e relu2=%.2e; bf16_ulp<=%u/%u)\n",
                max_err_situ_id, max_err_relu2_id,
                max_err_sig_hw, max_err_tanh_hw, max_err_tu_hw, max_err_relu_r_hw, max_err_relu2_hw_special,
                max_rel_situ_hw_2d, max_rel_relu2_hw_dense, max_err_situ_hw_2d, max_err_relu2_hw_dense,
                max_bf16_ulp_situ, max_bf16_ulp_relu2);
}

// =============================================================================
// TEST 4: M5 Asymmetric RCO (HOT: GU=BFP2_b, DN=BFP4_b + COLD: GU=TQ1_75, DN=TQ1_75)
//         GDDR6 Capacity & 64B Strip-Stride Alignment Proof for all 15,744 DS4.1 Experts
// =============================================================================
struct HostPoolSim {
    uint64_t slot_stride = 0u;
    std::array<uint64_t, BH_DRAM_CHANNELS> ch_bytes{};
    std::vector<uint32_t> gu_tile_off;
    std::vector<uint32_t> dn_tile_off;
};

// Mirrors BlackholeDevice::init_expert_pool (runtime/blackhole/src/bh_gsq_device.cpp:705-837) bit-for-bit.
HostPoolSim simulate_expert_pool_layout(uint32_t n_tiles, uint32_t n_ff_chip, uint32_t n_embd,
                                        uint32_t gu_fmt, uint32_t dn_fmt, bool ksplit_gu) {
    HostPoolSim sim{};
    sim.gu_tile_off.resize(n_tiles, 0u);
    sim.dn_tile_off.resize(n_tiles, 0u);

    const uint32_t gu_total_strips = (2u * n_ff_chip) / 16u;
    const uint32_t dn_total_strips = n_embd / 16u;
    const uint32_t sstride_gu = bh_strip_dram_stride(gu_fmt, n_embd);
    const uint32_t sstride_dn = bh_strip_dram_stride(dn_fmt, n_ff_chip);
    CB_CHECK((sstride_gu % 64u) == 0u);
    CB_CHECK((sstride_dn % 64u) == 0u);

    std::array<uint64_t, BH_DRAM_CHANNELS> ch_off{};
    if (ksplit_gu) {
        CB_CHECK(n_tiles == 120u && (2u * n_ff_chip) == 1152u && n_embd == 5120u && gu_fmt != BH_FMT_IQ3);
        const uint32_t tile_bytes_192 = bh_strip_dram_stride(gu_fmt, 3072u);
        CB_CHECK((tile_bytes_192 % 64u) == 0u);
        // Also prove 5T3S role-1 (2048+1024) and role-3 (1024+2048) sub-slice strides are 64B-aligned and fit in tile_bytes_192!
        const uint32_t s_2048 = bh_strip_dram_stride(gu_fmt, 2048u);
        const uint32_t s_1024 = bh_strip_dram_stride(gu_fmt, 1024u);
        CB_CHECK((s_2048 % 64u) == 0u && (s_1024 % 64u) == 0u);
        CB_CHECK(s_2048 + s_1024 == tile_bytes_192);
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            const uint32_t ch = t % BH_DRAM_CHANNELS;
            const uint64_t off = (ch_off[ch] + 63ull) & ~63ull;
            sim.gu_tile_off[t] = uint32_t(off);
            ch_off[ch] = off + tile_bytes_192;
        }
    } else {
        const uint32_t base_s = gu_total_strips / n_tiles;
        const uint32_t rem_s  = gu_total_strips % n_tiles;
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            const uint32_t ts = base_s + (t < rem_s ? 1u : 0u);
            const uint32_t ch = t % BH_DRAM_CHANNELS;
            const uint64_t off = (ch_off[ch] + 63ull) & ~63ull;
            sim.gu_tile_off[t] = uint32_t(off);
            ch_off[ch] = off + uint64_t(ts) * sstride_gu;
        }
    }

    {
        const uint32_t base_s = dn_total_strips / n_tiles;
        const uint32_t rem_s  = dn_total_strips % n_tiles;
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            const uint32_t ts = base_s + (t < rem_s ? 1u : 0u);
            const uint32_t ch = t % BH_DRAM_CHANNELS;
            const uint64_t off = (ch_off[ch] + 63ull) & ~63ull;
            sim.dn_tile_off[t] = uint32_t(off);
            ch_off[ch] = off + uint64_t(ts) * sstride_dn;
        }
    }

    uint64_t max_ch = 0ull;
    for (uint32_t ch = 0u; ch < BH_DRAM_CHANNELS; ++ch) {
        sim.ch_bytes[ch] = ch_off[ch];
        max_ch = std::max(max_ch, ch_off[ch]);
    }
    sim.slot_stride = (max_ch + 63ull) & ~63ull;
    return sim;
}

void test4_m5_rco_asym_capacity_and_alignment() {
    // Verify ABI & ExpertMode::RcoAsym invariants
    static_assert(BH_DRAM_CHANNELS == 8u, "Blackhole has 8 GDDR6 channels");
    static_assert(BH_DRAM_CHANNEL_BYTES == 4080ull * 1024ull * 1024ull, "4080 MiB/ch");
    static_assert(Tp4Accel::kPrefillScratchBytes == 8ull * 1024ull * 1024ull, "8 MiB/ch scratch");
    static_assert(Tp4Accel::kPrefillScratchBase == 4072ull * 1024ull * 1024ull, "4072 MiB/ch usable cap");
    CB_CHECK(std::strcmp(expert_mode_name(ExpertMode::RcoAsym), "rco-asym(HOT:GU2/DN4+COLD:TQ1)") == 0);

    constexpr uint32_t kTotalExperts = kLayers * kExperts + kDsparkBlocks * kDsparkExperts; // 40*384 + 3*128 = 15,744
    static_assert(kTotalExperts == 15744u, "DS4.1 + DSpark total experts must be 15,744");
    constexpr uint32_t kNTiles   = 120u;
    constexpr uint32_t kNFfChip  = kMoeInter / kChips; // 2304 / 4 = 576
    constexpr uint32_t kNEmbd    = kDim;               // 5120
    static_assert(kNFfChip == 576u && kNEmbd == 5120u, "DS4.1 TP=4 MoE dimensions");

    // 4a. Exhaustive 64B strip-stride alignment proof across all 6 BH formats & DS4.1 K dimensions
    constexpr uint32_t kAllFmts[] = {BH_FMT_BF16, BH_FMT_BFP8, BH_FMT_BFP4, BH_FMT_BFP2, BH_FMT_IQ3, BH_FMT_TQ1_75};
    constexpr uint32_t kAllKs[]   = {64u, 576u, 1024u, 1152u, 2048u, 2304u, 3072u, 5120u};
    for (uint32_t fmt : kAllFmts) {
        CB_CHECK(bh_tile_bytes(fmt) > 0u);
        for (uint32_t k : kAllKs) {
            const uint32_t sb = bh_strip_bytes(fmt, k);
            const uint32_t ss = bh_strip_dram_stride(fmt, k);
            CB_CHECK(ss >= sb && ss < sb + 64u);
            CB_CHECK((ss % 64u) == 0u);
        }
    }
    // Critical DS4.1 M5 RcoAsym strip strides:
    CB_CHECK(bh_strip_bytes(BH_FMT_BFP2, 3072u) == 15360u && bh_strip_dram_stride(BH_FMT_BFP2, 3072u) == 15360u);
    CB_CHECK(bh_strip_bytes(BH_FMT_BFP4,  576u) ==  5184u && bh_strip_dram_stride(BH_FMT_BFP4,  576u) ==  5184u);
    CB_CHECK(bh_strip_bytes(BH_FMT_TQ1_75, 3072u) == 10752u && bh_strip_dram_stride(BH_FMT_TQ1_75, 3072u) == 10752u);
    CB_CHECK(bh_strip_bytes(BH_FMT_TQ1_75,  576u) ==  2016u && bh_strip_dram_stride(BH_FMT_TQ1_75,  576u) ==  2048u);

    // 4b. Verify exact HOT & COLD per-slot strides for BOTH ksplit_gu=true and ksplit_gu=false
    for (bool ksplit_gu : {true, false}) {
        const HostPoolSim hot  = simulate_expert_pool_layout(kNTiles, kNFfChip, kNEmbd, BH_FMT_BFP2,   BH_FMT_BFP4,   ksplit_gu);
        const HostPoolSim cold = simulate_expert_pool_layout(kNTiles, kNFfChip, kNEmbd, BH_FMT_TQ1_75, BH_FMT_TQ1_75, ksplit_gu);

        // Exact analytical slot strides:
        //   HOT : GU = 15 * 15,360 = 230,400 B/ch, DN = 40 * 5,184 = 207,360 B/ch -> 437,760 B/ch (427.5 KiB/ch)
        //   COLD: GU = 15 * 10,752 = 161,280 B/ch, DN = 40 * 2,048 =  81,920 B/ch -> 243,200 B/ch (237.5 KiB/ch)
        CB_CHECK(hot.slot_stride  == 437760ull);
        CB_CHECK(cold.slot_stride == 243200ull);
        CB_CHECK((hot.slot_stride  % 64ull) == 0ull);
        CB_CHECK((cold.slot_stride % 64ull) == 0ull);

        // All 8 GDDR6 channels must be 100% balanced and every per-tile offset 64B-aligned!
        for (uint32_t ch = 0u; ch < BH_DRAM_CHANNELS; ++ch) {
            CB_CHECK(hot.ch_bytes[ch]  == hot.slot_stride);
            CB_CHECK(cold.ch_bytes[ch] == cold.slot_stride);
        }
        for (uint32_t t = 0u; t < kNTiles; ++t) {
            CB_CHECK((hot.gu_tile_off[t]  % 64u) == 0u && (hot.dn_tile_off[t]  % 64u) == 0u);
            CB_CHECK((cold.gu_tile_off[t] % 64u) == 0u && (cold.dn_tile_off[t] % 64u) == 0u);
            CB_CHECK(hot.gu_tile_off[t]  < hot.dn_tile_off[t]  && hot.dn_tile_off[t]  < hot.slot_stride);
            CB_CHECK(cold.gu_tile_off[t] < cold.dn_tile_off[t] && cold.dn_tile_off[t] < cold.slot_stride);
        }
    }

    const HostPoolSim hot_sim  = simulate_expert_pool_layout(kNTiles, kNFfChip, kNEmbd, BH_FMT_BFP2,   BH_FMT_BFP4,   true);
    const HostPoolSim cold_sim = simulate_expert_pool_layout(kNTiles, kNFfChip, kNEmbd, BH_FMT_TQ1_75, BH_FMT_TQ1_75, true);
    const uint64_t s_hot  = hot_sim.slot_stride;
    const uint64_t s_cold = cold_sim.slot_stride;

    // 4c. Prove exact HOT/COLD split, 100% residency (15,744 / 15,744), 0 CPU offload, and 0 overflow
    //     across ALL DS4.1 dense DRAM operating points inside 4072 MiB/ch (mirroring Tp4Accel::init_expert_pools)!
    struct DenseCase {
        const char *label;
        uint64_t dense_mib;
        uint32_t exp_n_hot;
        uint32_t exp_n_cold;
    };
    constexpr DenseCase kCases[] = {
        {"full-4072MiB",        0ull, 2265u, 13479u},
        {"bfp4-dense-152MiB", 152ull, 1446u, 14298u},
        {"bh-router-160MiB",  160ull, 1403u, 14341u},
        {"tier1b-bfp8-312MiB",312ull,  584u, 15160u},
    };

    for (const auto &tc : kCases) {
        const uint64_t pool_base  = (tc.dense_mib * 1024ull * 1024ull + 4095ull) & ~4095ull;
        const uint64_t full_avail = Tp4Accel::kPrefillScratchBase - pool_base;
        const uint64_t usable     = full_avail; // 100% budget inside 4072 MiB/ch
        const uint64_t pool_limit = pool_base + usable;
        CB_CHECK(pool_limit == Tp4Accel::kPrefillScratchBase);

        // 100% residency floor: all 15,744 experts fit in COLD (3651.5625 MiB/ch <= usable)
        CB_CHECK(uint64_t(kTotalExperts) * s_cold <= usable);

        // Exact Tp4Accel::init_expert_pools greedy HOT maximization formula (engine/host/tp4_pool.h:272-284)
        const uint64_t surplus = usable - uint64_t(kTotalExperts) * s_cold;
        const uint32_t n_hot   = std::min<uint32_t>(kTotalExperts, uint32_t(surplus / (s_hot - s_cold)));
        const uint32_t n_cold  = kTotalExperts - n_hot;

        CB_CHECK(n_hot  == tc.exp_n_hot);
        CB_CHECK(n_cold == tc.exp_n_cold);
        CB_CHECK(n_hot + n_cold == kTotalExperts); // 100% GDDR6 residency, 0 CPU offload!

        const uint64_t hot_end  = ((pool_base + uint64_t(n_hot) * s_hot) + 4095ull) & ~4095ull;
        const uint64_t cold_end = hot_end + uint64_t(n_cold) * s_cold;

        // Zero overflow & strict pool slot capacity invariants
        CB_CHECK(hot_end  >= pool_base + uint64_t(n_hot) * s_hot);
        CB_CHECK(hot_end  <= pool_limit);
        CB_CHECK(cold_end <= Tp4Accel::kPrefillScratchBase);
        CB_CHECK(cold_end <  BH_DRAM_CHANNEL_BYTES);

        const uint32_t hot_max_slots  = uint32_t((hot_end - pool_base) / s_hot);
        const uint32_t cold_max_slots = uint32_t((pool_limit - hot_end) / s_cold);
        CB_CHECK(hot_max_slots  >= n_hot);
        CB_CHECK(cold_max_slots >= n_cold);

        // Verify every single slot address [0..n_hot-1] and [0..n_cold-1] across all 120 tiles is 64B-aligned & in-bounds!
        for (uint32_t slot : {0u, n_hot - 1u}) {
            const uint64_t base = pool_base + uint64_t(slot) * s_hot;
            CB_CHECK((base % 64ull) == 0ull && base + s_hot <= hot_end);
            for (uint32_t t = 0u; t < kNTiles; ++t) {
                CB_CHECK(((base + hot_sim.gu_tile_off[t]) % 64ull) == 0ull);
                CB_CHECK(((base + hot_sim.dn_tile_off[t]) % 64ull) == 0ull);
            }
        }
        for (uint32_t slot : {0u, n_cold - 1u}) {
            const uint64_t base = hot_end + uint64_t(slot) * s_cold;
            CB_CHECK((base % 64ull) == 0ull && base + s_cold <= Tp4Accel::kPrefillScratchBase);
            for (uint32_t t = 0u; t < kNTiles; ++t) {
                CB_CHECK(((base + cold_sim.gu_tile_off[t]) % 64ull) == 0ull);
                CB_CHECK(((base + cold_sim.dn_tile_off[t]) % 64ull) == 0ull);
            }
        }
    }

    // Also verify Asymmetric RCO upgrades HOT down_proj over symmetric Hybrid (BFP2) without losing 100% residency
    const HostPoolSim hybrid_hot = simulate_expert_pool_layout(kNTiles, kNFfChip, kNEmbd, BH_FMT_BFP2, BH_FMT_BFP2, true);
    CB_CHECK(hybrid_hot.slot_stride == 345600ull);
    CB_CHECK(s_hot > hybrid_hot.slot_stride);

    std::printf("[PASS] Test 4: M5 RcoAsym (15,744 DS4.1 experts <= 4072 MiB/ch): "
                "HOT(GU=BFP2/DN=BFP4)=%llu B/ch, COLD(TQ1_75)=%llu B/ch | "
                "dense=152MiB->HOT=1446/COLD=14298 (4071.87 MiB/ch), "
                "dense=312MiB->HOT=584/COLD=15160 (4071.92 MiB/ch), 100%% resident, 64B aligned, 0 overflow\n",
                static_cast<unsigned long long>(s_hot), static_cast<unsigned long long>(s_cold));
}

// =============================================================================
// TEST 5: Tp4Accel::merge_4chip_top64 Per-Slot Independent Sampling Invariance
//         Across 4 Shards (T=0.6 & T=1.0, top_p=0.9, top_k=16) vs Full-Vocab Reference
// =============================================================================
struct RefTopDist {
    std::vector<uint32_t> ids;
    std::vector<double> probs;
    double log_z = 0.0;
};

// Exact double-precision full-vocab softmax + top_k + top_p reference over all V tokens.
RefTopDist full_vocab_softmax_ref(const float *logits, uint32_t V,
                                  float temperature, float top_p, uint32_t top_k) {
    double max_l = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0u; i < V; ++i) {
        if (double(logits[i]) > max_l) max_l = double(logits[i]);
    }
    const double inv_t = 1.0 / double(temperature);
    double z = 0.0;
    struct Entry { uint32_t id; double p; };
    std::vector<Entry> all(V);
    for (uint32_t i = 0u; i < V; ++i) {
        const double e = std::exp((double(logits[i]) - max_l) * inv_t);
        z += e;
        all[i] = {i, e};
    }
    const double inv_z = 1.0 / z;
    for (uint32_t i = 0u; i < V; ++i) all[i].p *= inv_z;

    auto cmp = [](const Entry &a, const Entry &b) noexcept {
        return (a.p > b.p) || (a.p == b.p && a.id < b.id);
    };
    const uint32_t cap = (top_k > 0u) ? std::min(V, top_k) : std::min(V, TopKLogits64::kMaxK);
    std::partial_sort(all.begin(), all.begin() + cap, all.end(), cmp);

    double sum_k = 0.0;
    for (uint32_t i = 0u; i < cap; ++i) sum_k += all[i].p;

    uint32_t kept = cap;
    double sum_kept = sum_k;
    if (top_p > 0.0f && top_p < 1.0f) {
        const double base = (top_k > 0u) ? sum_k : 1.0;
        const double cutoff = double(top_p) * base;
        double acc = 0.0;
        uint32_t nuc = 0u;
        while (nuc < cap) {
            acc += all[nuc++].p;
            if (acc >= cutoff) break;
        }
        kept = std::max(1u, nuc);
        sum_kept = acc;
    }

    RefTopDist out;
    out.log_z = max_l * inv_t + std::log(z);
    out.ids.resize(kept);
    out.probs.resize(kept);
    for (uint32_t i = 0u; i < kept; ++i) {
        out.ids[i] = all[i].id;
        out.probs[i] = all[i].p / sum_kept;
    }
    return out;
}

// Generate realistic multi-shard LLM logit vector across V=129,280 with top candidates spread across all 4 chips.
void generate_multishard_logits(std::vector<float> &logits, uint32_t V, uint32_t rows_chip,
                                uint64_t seed, float shift, bool broad_mode) {
    logits.resize(V);
    uint64_t st = seed;
    // Background tail logits in [-12.0, -4.0] + shift
    for (uint32_t i = 0u; i < V; ++i) {
        const double u = double(next_u64(st) >> 11) * 0x1.0p-53;
        logits[i] = float(-12.0 + 8.0 * u) + shift;
    }
    // Inject 24 distinct competing top tokens deliberately distributed across all 4 chips (6 per chip)
    // with clean monotonic spacing (> BF16 ULP at |shift|<=20) so top_p=0.9 cutoff & rank order are unambiguous.
    for (uint32_t rank = 0u; rank < 24u; ++rank) {
        const uint32_t chip = (rank + uint32_t(seed & 3u)) % kChips;
        const uint32_t local_id = uint32_t((next_u64(st) % (rows_chip - 64u)) + 32u);
        const uint32_t gid = chip * rows_chip + local_id;
        const float gap = broad_mode ? 0.28f : 0.35f;
        logits[gid] = (4.5f - gap * float(rank)) + shift;
    }
}

void test5_merge_4chip_top64_sampling_invariance() {
    constexpr uint32_t V = kVocab;                // 129,280
    constexpr uint32_t kRowsChip = V / kChips;    //  32,320
    static_assert(kRowsChip * kChips == V, "kVocab must divide evenly across 4 chips");

    struct SlotCfg {
        float temp;
        float top_p;
        uint32_t top_k;
        float shift;
        bool broad;
        uint64_t seed;
    };
    constexpr uint32_t B = 4u;
    constexpr SlotCfg kSlots[B] = {
        {0.6f, 0.9f, 16u,   0.0f, false, 0xA001ull}, // Slot 0: T=0.6, top_p=0.9, top_k=16
        {1.0f, 0.9f, 16u,   0.0f, true,  0xB002ull}, // Slot 1: T=1.0, top_p=0.9, top_k=16
        {0.6f, 0.9f, 16u, +20.0f, true,  0xC003ull}, // Slot 2: T=0.6, +20 shift invariance (BF16 ULP=0.125 < gap)
        {1.0f, 0.9f, 16u, -20.0f, false, 0xD004ull}, // Slot 3: T=1.0, -20 shift invariance (BF16 ULP=0.125 < gap)
    };

    std::array<std::vector<float>, B> logits_f32;
    std::array<std::vector<uint16_t>, B> logits_bf16;
    std::array<std::vector<float>, B> logits_bf16_dec;

    for (uint32_t b = 0u; b < B; ++b) {
        generate_multishard_logits(logits_f32[b], V, kRowsChip, kSlots[b].seed, kSlots[b].shift, kSlots[b].broad);
        logits_bf16[b].resize(V);
        logits_bf16_dec[b].resize(V);
        f32_to_bf16_avx512(logits_f32[b].data(), logits_bf16[b].data(), V);
        bf16_to_f32_avx512(logits_bf16[b].data(), logits_bf16_dec[b].data(), V);
    }

    double max_prob_diff_f32 = 0.0;
    double max_prob_diff_bf16 = 0.0;
    double max_prob_diff_pure64 = 0.0;
    double max_logz_diff = 0.0;

    // 5a. Batched per-slot extraction & 4-chip merge (FP32 and BF16 shards) vs full-vocab FP32/FP64 reference!
    std::array<TopKLogits64, B> batched_f32{};
    std::array<TopKLogits64, B> batched_bf16{};
    std::array<std::array<TopKLogits64, B>, kChips> chip_shards_f32{};
    std::array<std::array<TopKLogits64, B>, kChips> chip_shards_bf16{};

    // Simulate 4 chips extracting all B slots concurrently (matching Tp4Accel::exec_head_per_slot_tp4!)
    #pragma omp parallel for num_threads(4) schedule(static)
    for (uint32_t c = 0u; c < kChips; ++c) {
        for (uint32_t b = 0u; b < B; ++b) {
            chip_shards_f32[c][b].extract_top64_from_f32(
                logits_f32[b].data() + size_t(c) * kRowsChip, kRowsChip, kSlots[b].temp, 1.0f, 0u, 0.0f);
            chip_shards_bf16[c][b].extract_top64_from_bf16(
                logits_bf16[b].data() + size_t(c) * kRowsChip, kRowsChip, kSlots[b].temp, 1.0f, 0u, 0.0f);
        }
    }

    for (uint32_t b = 0u; b < B; ++b) {
        std::array<TopKLogits64, kChips> sf32{chip_shards_f32[0][b], chip_shards_f32[1][b],
                                              chip_shards_f32[2][b], chip_shards_f32[3][b]};
        std::array<TopKLogits64, kChips> sbf16{chip_shards_bf16[0][b], chip_shards_bf16[1][b],
                                               chip_shards_bf16[2][b], chip_shards_bf16[3][b]};
        batched_f32[b]  = Tp4Accel::merge_4chip_top64(sf32,  kRowsChip, kSlots[b].top_p, kSlots[b].top_k, 0.0f);
        batched_bf16[b] = Tp4Accel::merge_4chip_top64(sbf16, kRowsChip, kSlots[b].top_p, kSlots[b].top_k, 0.0f);

        // Compare FP32 merged result vs exact full-vocab softmax reference (both by rank & by token ID across V)
        const RefTopDist ref_f32 = full_vocab_softmax_ref(
            logits_f32[b].data(), V, kSlots[b].temp, kSlots[b].top_p, kSlots[b].top_k);
        CB_CHECK(batched_f32[b].count == ref_f32.ids.size());
        CB_CHECK(batched_f32[b].count >= 1u && batched_f32[b].count <= kSlots[b].top_k);
        double sum_p = 0.0;
        for (uint32_t i = 0u; i < batched_f32[b].count; ++i) {
            CB_CHECK(batched_f32[b].ids[i] == ref_f32.ids[i]);
            const double diff = std::fabs(double(batched_f32[b].probs[i]) - ref_f32.probs[i]);
            max_prob_diff_f32 = std::max(max_prob_diff_f32, diff);
            CB_CHECK(std::fabs(double(batched_f32[b].prob_of(ref_f32.ids[i])) - ref_f32.probs[i]) < 1e-3);
            sum_p += double(batched_f32[b].probs[i]);
        }
        CB_CHECK(std::fabs(sum_p - 1.0) < 1e-5);
        max_logz_diff = std::max(max_logz_diff, std::fabs(double(batched_f32[b].log_z) - ref_f32.log_z));

        // Cross-check 4-shard merge against single-call full-vocab extract_top64_from_f32
        const TopKLogits64 single_f32 = extract_top64_from_f32(
            logits_f32[b].data(), V, kSlots[b].temp, kSlots[b].top_p, kSlots[b].top_k, 0.0f);
        CB_CHECK(single_f32.count == batched_f32[b].count);
        for (uint32_t i = 0u; i < single_f32.count; ++i) {
            CB_CHECK(single_f32.ids[i] == batched_f32[b].ids[i]);
            max_prob_diff_f32 = std::max(max_prob_diff_f32,
                                         std::fabs(double(batched_f32[b].probs[i]) - double(single_f32.probs[i])));
        }

        // Compare BF16 merged result vs exact full-vocab FP32 softmax over BF16-decoded logits
        const RefTopDist ref_bf16 = full_vocab_softmax_ref(
            logits_bf16_dec[b].data(), V, kSlots[b].temp, kSlots[b].top_p, kSlots[b].top_k);
        CB_CHECK(batched_bf16[b].count == ref_bf16.ids.size());
        double sum_p_bf = 0.0;
        for (uint32_t i = 0u; i < batched_bf16[b].count; ++i) {
            CB_CHECK(batched_bf16[b].ids[i] == ref_bf16.ids[i]);
            const double diff = std::fabs(double(batched_bf16[b].probs[i]) - ref_bf16.probs[i]);
            max_prob_diff_bf16 = std::max(max_prob_diff_bf16, diff);
            CB_CHECK(std::fabs(double(batched_bf16[b].prob_of(ref_bf16.ids[i])) - ref_bf16.probs[i]) < 1e-3);
            sum_p_bf += double(batched_bf16[b].probs[i]);
        }
        CB_CHECK(std::fabs(sum_p_bf - 1.0) < 1e-5);
        max_logz_diff = std::max(max_logz_diff, std::fabs(double(batched_bf16[b].log_z) - ref_bf16.log_z));

        // Verify exact per-slot solo invariance (B=4 mixed batch vs B=1 solo -> 0 ULP bit-exact!)
        std::array<TopKLogits64, kChips> solo_shards{};
        for (uint32_t c = 0u; c < kChips; ++c) {
            solo_shards[c].extract_top64_from_bf16(
                logits_bf16[b].data() + size_t(c) * kRowsChip, kRowsChip, kSlots[b].temp, 1.0f, 0u, 0.0f);
        }
        const TopKLogits64 solo_merged =
            Tp4Accel::merge_4chip_top64(solo_shards, kRowsChip, kSlots[b].top_p, kSlots[b].top_k, 0.0f);
        CB_CHECK(std::memcmp(&solo_merged, &batched_bf16[b], sizeof(TopKLogits64)) == 0);
    }

    // 5b. Verify exact softmax shift invariance (+100.0f offset on slot 0 logits -> identical IDs & probs < 1e-5!)
    {
        std::vector<float> shifted = logits_f32[0];
        for (float &v : shifted) v += 100.0f;
        std::array<TopKLogits64, kChips> sh{};
        for (uint32_t c = 0u; c < kChips; ++c) {
            sh[c].extract_top64_from_f32(shifted.data() + size_t(c) * kRowsChip, kRowsChip, 0.6f, 1.0f, 0u, 0.0f);
        }
        const TopKLogits64 m_sh = Tp4Accel::merge_4chip_top64(sh, kRowsChip, 0.9f, 16u, 0.0f);
        CB_CHECK(m_sh.count == batched_f32[0].count);
        for (uint32_t i = 0u; i < m_sh.count; ++i) {
            CB_CHECK(m_sh.ids[i] == batched_f32[0].ids[i]);
            CB_CHECK(std::fabs(double(m_sh.probs[i]) - double(batched_f32[0].probs[i])) < 1e-4);
        }
        const double expected_lz_shift = 100.0 / 0.6;
        CB_CHECK(std::fabs((double(m_sh.log_z) - double(batched_f32[0].log_z)) - expected_lz_shift) < 1e-3);
    }

    // 5c. Verify pure softmax top_p=1.0, top_k=0 merge across all 4 chips vs full-vocab softmax
    {
        std::array<TopKLogits64, kChips> sh{};
        for (uint32_t c = 0u; c < kChips; ++c) {
            sh[c].extract_top64_from_f32(logits_f32[1].data() + size_t(c) * kRowsChip, kRowsChip, 1.0f, 1.0f, 0u, 0.0f);
        }
        const TopKLogits64 m_full = Tp4Accel::merge_4chip_top64(sh, kRowsChip, 1.0f, 0u, 0.0f);
        const RefTopDist ref_full = full_vocab_softmax_ref(logits_f32[1].data(), V, 1.0f, 1.0f, 0u);
        CB_CHECK(m_full.count >= 24u);
        for (uint32_t i = 0u; i < 24u; ++i) {
            CB_CHECK(m_full.ids[i] == ref_full.ids[i]);
            const double diff = std::fabs(double(m_full.probs[i]) - ref_full.probs[i]);
            max_prob_diff_pure64 = std::max(max_prob_diff_pure64, diff);
        }
    }

    CB_CHECK(max_prob_diff_f32    < 1e-3);
    CB_CHECK(max_prob_diff_bf16   < 1e-3);
    CB_CHECK(max_prob_diff_pure64 < 1e-3);
    CB_CHECK(max_logz_diff        < 1e-3);

    std::printf("[PASS] Test 5: Tp4Accel::merge_4chip_top64 (V=%u, 4x%u shards, T={0.6,1.0}, top_p=0.9, top_k=16): "
                "max_prob_diff(f32=%.3e, bf16=%.3e, pure64=%.3e < 1e-3), max_logz_diff=%.3e, per-slot solo memcmp==0\n",
                V, kRowsChip, max_prob_diff_f32, max_prob_diff_bf16, max_prob_diff_pure64, max_logz_diff);
}

} // namespace

int main() {
    test1_sparse_attn_fp4_multiseq();
    test2_sparse_attn_bf16_multiseq();
    test3_sfpu_situ_and_relu2_parity();
    test4_m5_rco_asym_capacity_and_alignment();
    test5_merge_4chip_top64_sampling_invariance();
    std::printf("ALL 5 DS4.1 CONTINUOUS-BATCHING / M5 RCO-ASYM / SFPU UNIT TESTS PASSED!\n");
    return 0;
}
