// SPDX-License-Identifier: Apache-2.0
// ModuQB2 device-free unit test & Zen 5 AVX-512 microbenchmark for unified kv-engine:
//   - engine/kv/kv_fp4.h        (kKvFp4 288 B/row, kKvFp4p 80 B/row, L2-tiled sparse_attn_fp4_batch_avx512)
//   - engine/kv/tasq_indexer.h  (TaSqVq8Index 18 B/row 64 KiB LUT + Zen5Stage1Pilot VPOPCNTDQ & VBMI K=64)
//   - engine/kv/pq_cold_index.h (Pq4FastScanIndex 0.50 bpw vpshufb FastScan)
//   - engine/kv/prefix_store.h  (3-tier RAM LRU 0.0 s pointer-swap FastSlotBuf + NVMe *.pfx persistence)

#include "bh_gsq_quant.h"
#include "kv_fp4.h"
#include "pq_cold_index.h"
#include "prefix_store.h"
#include "tasq_indexer.h"

#include <omp.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

using namespace moduqb2;

#define KV_CHECK(cond)                                                                        \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

static double cos_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

static double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// =============================================================================
// 1. kKvFp4p (80 B/row) bit-exact match vs bh_gsq::unpack_index_fp4p_row128_f32
// =============================================================================
static void test_kv_fp4p() {
    std::mt19937 rng(20270101u);

    // 1a. Exhaustive bit-for-bit unpack verification across all valid UE8M0 scales [0..240] and nibbles [0..15]
    constexpr uint32_t kNumRaw = 1024u;
    std::vector<uint8_t> raw_rows(size_t(kNumRaw) * kKvFp4pRowBytes, 0u);
    for (uint32_t r = 0u; r < kNumRaw; ++r) {
        uint8_t *row = raw_rows.data() + size_t(r) * kKvFp4pRowBytes;
        for (uint32_t i = 0u; i < 64u; ++i) {
            row[i] = (r < 241u) ? uint8_t(((i * 3u + r) & 0x0Fu) | ((((i * 5u + r + 1u) & 0x0Fu)) << 4))
                                : uint8_t(rng() & 0xFFu);
        }
        for (uint32_t g = 0u; g < 4u; ++g) {
            row[64u + g] = (r < 241u) ? uint8_t((r + g * 60u) % 241u) : uint8_t(rng() % 241u);
        }
    }

    for (uint32_t r = 0u; r < kNumRaw; ++r) {
        const uint8_t *row = raw_rows.data() + size_t(r) * kKvFp4pRowBytes;
        float ref_f32[kIdxDim] = {};
        uint16_t ref_bf16[kIdxDim] = {};
        float got_f32[kIdxDim] = {};
        uint16_t got_bf16[kIdxDim] = {};

        bh_gsq::unpack_index_fp4p_row128_f32(row, ref_f32);
        bh_gsq::unpack_index_fp4p_row128_bf16(row, ref_bf16);
        dequantize_ik_fp4p_row128_bf16(row, got_bf16);
        dequantize_ik_fp4p_row128_f32(row, got_f32);

        for (uint32_t d = 0u; d < kIdxDim; ++d) {
            KV_CHECK(got_bf16[d] == ref_bf16[d]);
            KV_CHECK(std::bit_cast<uint32_t>(got_f32[d]) == std::bit_cast<uint32_t>(ref_f32[d]));
        }
    }

    // 1b. Quantize round-trip (FP32 & BF16 overloads) + bh_gsq::pack_index_keys_fp4p_bfp8_chip integration
    constexpr uint32_t kNumQ = 517u;
    std::normal_distribution<float> norm(0.0f, 0.75f);
    std::vector<float> src_f32(size_t(kNumQ) * kIdxDim);
    std::vector<uint16_t> src_bf16(size_t(kNumQ) * kIdxDim);
    for (uint32_t r = 0u; r < kNumQ; ++r) {
        const float row_scale = (r == 0u) ? 0.0f : std::pow(2.0f, float(int(r % 9u) - 4));
        for (uint32_t d = 0u; d < kIdxDim; ++d) {
            src_f32[size_t(r) * kIdxDim + d] = norm(rng) * row_scale;
        }
    }
    f32_to_bf16_avx512(src_f32.data(), src_bf16.data(), src_f32.size());

    std::vector<uint8_t> packed_fp4p(size_t(kNumQ) * kKvFp4pRowBytes, 0xAAu);
    std::vector<uint8_t> packed_fp4p_bf(size_t(kNumQ) * kKvFp4pRowBytes, 0xBBu);
    std::vector<float> dec_ref(size_t(kNumQ) * kIdxDim);
    std::vector<float> dec_got(size_t(kNumQ) * kIdxDim);

    for (uint32_t r = 0u; r < kNumQ; ++r) {
        uint8_t *p = packed_fp4p.data() + size_t(r) * kKvFp4pRowBytes;
        quantize_ik_fp4p_row128(src_f32.data() + size_t(r) * kIdxDim, p);
        quantize_ik_fp4p_row128(src_bf16.data() + size_t(r) * kIdxDim,
                                packed_fp4p_bf.data() + size_t(r) * kKvFp4pRowBytes);
        for (uint32_t pad = 68u; pad < 80u; ++pad) KV_CHECK(p[pad] == 0u);
        bh_gsq::unpack_index_fp4p_row128_f32(p, dec_ref.data() + size_t(r) * kIdxDim);
        dequantize_ik_fp4p_row128_f32(p, dec_got.data() + size_t(r) * kIdxDim);
    }
    KV_CHECK(std::memcmp(dec_ref.data(), dec_got.data(), dec_ref.size() * sizeof(float)) == 0);
    const double cos_f32 = cos_sim(src_f32.data(), dec_ref.data(), src_f32.size());
    KV_CHECK(cos_f32 > 0.990);

    // Verify bh_gsq incremental BFP8 packer consumes our kKvFp4p stream identically to full packing.
    bh_gsq::BhIndexKeyShadow sh_full{}, sh_inc{};
    bh_gsq::pack_index_keys_fp4p_bfp8_chip(packed_fp4p.data(), 0u, kNumQ, 0u, 4u, 120u, sh_full);
    bh_gsq::pack_index_keys_fp4p_bfp8_chip(packed_fp4p.data(), 0u, 211u, 0u, 4u, 120u, sh_inc);
    bh_gsq::pack_index_keys_fp4p_bfp8_chip(packed_fp4p.data(), 211u, kNumQ, 0u, 4u, 120u, sh_inc);
    KV_CHECK(sh_full.tile_bf16 == sh_inc.tile_bf16);

    std::printf("[PASS] kKvFp4p (80 B/row): bit-exact vs bh_gsq::unpack_index_fp4p_row128_f32 (%u rows), round-trip cos=%.6f\n",
                kNumRaw, cos_f32);
}

// =============================================================================
// 2. kKvFp4 (288 B/row) M10b bit-exact LUT + round-trip + sparse_attn_fp4_batch_avx512
// =============================================================================
static void test_kv_fp4_and_sparse_attn() {
    // 2a. Verify all 256 x 16 = 4096 (E4M3, E2M1) combinations match Blackhole M10b firmware bit-for-bit!
    static constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint32_t exact_cnt = 0u;
    for (uint32_t sc = 0u; sc < 256u; ++sc) {
        uint8_t row[kKvFp4RowBytes] = {};
        for (uint32_t i = 0u; i < 8u; ++i) {
            row[i] = uint8_t((2u * i) | ((2u * i + 1u) << 4));
        }
        row[256u] = uint8_t(sc);
        uint16_t out[kHeadDim] = {};
        dequantize_ckv_fp4_row512_bf16(row, out);

        const uint32_t s_idx = sc & 0x7Fu;
        const float sc_f = e4m3_to_f32_scalar(uint8_t(sc));
        for (uint32_t nib = 0u; nib < 16u; ++nib) {
            if (s_idx == 127u) {
                const uint16_t expect = ((nib & 7u) == 0u) ? 0u : 0x7FC0u;
                KV_CHECK(out[nib] == expect);
            } else {
                float ev = kE2M1[nib & 7u];
                if (nib & 8u) ev = -ev;
                const float ref_f = ev * sc_f;
                const uint16_t ref_bf16 = ((nib & 7u) == 0u || s_idx == 0u)
                                              ? 0u
                                              : uint16_t(std::bit_cast<uint32_t>(ref_f) >> 16);
                KV_CHECK(out[nib] == ref_bf16);
                KV_CHECK(bf16_to_f32_scalar(out[nib]) == ref_f);
            }
            ++exact_cnt;
        }
    }
    KV_CHECK(exact_cnt == 4096u);

    // 2b. Round-trip FP32 & BF16 quantize -> dequantize (cos > 0.995) + edge-case scale check + unpack speed
    std::mt19937 rng(424242u);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    // Explicit edge-case scale rows (zero, tiny subnormal, large scale)
    {
        const float edge_mults[3] = {0.0f, 0.08f, 12.0f};
        for (float mult : edge_mults) {
            alignas(64) float edge_src[kHeadDim], edge_dec[kHeadDim];
            uint8_t edge_fp4[kKvFp4RowBytes];
            for (uint32_t d = 0u; d < kHeadDim; ++d) edge_src[d] = dist(rng) * mult;
            quantize_ckv_fp4_row512(edge_src, edge_fp4);
            dequantize_ckv_fp4_row512_f32(edge_fp4, edge_dec);
            if (mult == 0.0f) {
                for (uint32_t d = 0u; d < kHeadDim; ++d) KV_CHECK(edge_dec[d] == 0.0f);
            } else {
                KV_CHECK(cos_sim(edge_src, edge_dec, kHeadDim) > 0.992);
            }
        }
    }

    constexpr uint32_t kRows = 512u;
    std::vector<float> src_f32(size_t(kRows) * kHeadDim);
    std::vector<uint16_t> src_bf16(size_t(kRows) * kHeadDim);
    for (float &v : src_f32) v = dist(rng);
    f32_to_bf16_avx512(src_f32.data(), src_bf16.data(), src_f32.size());

    std::vector<uint8_t> ckv_fp4(size_t(kRows) * kKvFp4RowBytes);
    std::vector<uint8_t> ckv_fp4_from_bf16(size_t(kRows) * kKvFp4RowBytes);
    std::vector<uint16_t> dec_bf16(size_t(kRows) * kHeadDim);
    std::vector<float> dec_f32(size_t(kRows) * kHeadDim);
    std::vector<float> dec_from_bf16_f32(size_t(kRows) * kHeadDim);

    for (uint32_t r = 0u; r < kRows; ++r) {
        quantize_ckv_fp4_row512(src_f32.data() + size_t(r) * kHeadDim,
                                ckv_fp4.data() + size_t(r) * kKvFp4RowBytes);
        quantize_ckv_fp4_row512(src_bf16.data() + size_t(r) * kHeadDim,
                                ckv_fp4_from_bf16.data() + size_t(r) * kKvFp4RowBytes);
        dequantize_ckv_fp4_row512_bf16(ckv_fp4.data() + size_t(r) * kKvFp4RowBytes,
                                       dec_bf16.data() + size_t(r) * kHeadDim);
        bf16_to_f32_avx512(dec_bf16.data() + size_t(r) * kHeadDim,
                           dec_f32.data() + size_t(r) * kHeadDim, kHeadDim);
        dequantize_ckv_fp4_row512_f32(ckv_fp4_from_bf16.data() + size_t(r) * kKvFp4RowBytes,
                                      dec_from_bf16_f32.data() + size_t(r) * kHeadDim);
    }
    const double cos_rt = cos_sim(src_f32.data(), dec_f32.data(), src_f32.size());
    const double cos_rt_bf = cos_sim(src_f32.data(), dec_from_bf16_f32.data(), src_f32.size());
    KV_CHECK(cos_rt > 0.995);
    KV_CHECK(cos_rt_bf > 0.995);

    // Single-core unpack latency benchmark
    alignas(64) uint16_t sink_row[kHeadDim];
    volatile uint64_t bench_sink = 0ull;
    constexpr int kUnpackReps = 200;
    auto t_unp = std::chrono::steady_clock::now();
    for (int rep = 0; rep < kUnpackReps; ++rep) {
        for (uint32_t r = 0u; r < kRows; ++r) {
            dequantize_ckv_fp4_row512_bf16(ckv_fp4.data() + size_t(r) * kKvFp4RowBytes, sink_row);
            bench_sink += sink_row[rep & 511];
        }
    }
    const double unp_ns = (elapsed_ms(t_unp) * 1e6) / (double(kUnpackReps) * double(kRows));
    const double unp_gbps = (1024.0 / unp_ns); // GB/s BF16 output
    std::printf("[PASS] kKvFp4 (288 B/row): 4096/4096 M10b LUT exact, round-trip cos=%.6f (bf16=%.6f) | unpack=%.1f ns/row (%.1f GB/s 1T)\n",
                cos_rt, cos_rt_bf, unp_ns, unp_gbps);

    // 2c. L2-Tiled OTF sparse_attn_fp4_batch_avx512 parity + speed (T=6, H=64, NW=128, NS=512)
    constexpr uint32_t T = 6u, NW = 128u, NS = 512u;
    RopeCache1M rope;
    rope.init(10000.0, 1000000.0, 32.0, 32.0, 1.0, 4096.0);

    std::vector<float> q_f32(size_t(T) * kHeads * kHeadDim), sinks(kHeads);
    std::vector<uint16_t> q_bf16(q_f32.size()), win_bf16(size_t(NW) * kHeadDim);
    for (float &v : q_f32) v = dist(rng);
    for (float &v : sinks) v = dist(rng) - 1.5f;
    for (uint16_t &v : win_bf16) v = f32_to_bf16_scalar(dist(rng));
    f32_to_bf16_avx512(q_f32.data(), q_bf16.data(), q_f32.size());

    std::vector<const uint16_t *> wptrs(size_t(T) * NW);
    std::vector<uint32_t> nwin(T, NW), nsel(T, NS), srows(size_t(T) * NS);
    std::vector<const float *> cs_tok(T);
    for (uint32_t t = 0u; t < T; ++t) {
        cs_tok[t] = rope.row(8192u + t, true);
        for (uint32_t i = 0u; i < NW; ++i) wptrs[size_t(t) * NW + i] = win_bf16.data() + size_t(i) * kHeadDim;
        for (uint32_t i = 0u; i < NS; ++i) srows[size_t(t) * NS + i] = (i * 13u + t * 7u) % kRows;
    }

    std::vector<uint16_t> o_orig_bf16(q_bf16.size()), o_deq_bf16(q_bf16.size()), o_fp4(q_bf16.size());
    sparse_attn_bf16_batch_avx512(q_bf16.data(), T, wptrs.data(), nwin.data(), NW,
                                  src_bf16.data(), srows.data(), nsel.data(), NS,
                                  sinks.data(), cs_tok.data(), o_orig_bf16.data());
    sparse_attn_bf16_batch_avx512(q_bf16.data(), T, wptrs.data(), nwin.data(), NW,
                                  dec_bf16.data(), srows.data(), nsel.data(), NS,
                                  sinks.data(), cs_tok.data(), o_deq_bf16.data());
    sparse_attn_fp4_batch_avx512(q_bf16.data(), T, wptrs.data(), nwin.data(), NW,
                                 ckv_fp4.data(), srows.data(), nsel.data(), NS,
                                 sinks.data(), cs_tok.data(), o_fp4.data());

    std::vector<float> of_orig(q_bf16.size()), of_deq(q_bf16.size()), of_fp4(q_bf16.size());
    bf16_to_f32_avx512(o_orig_bf16.data(), of_orig.data(), of_orig.size());
    bf16_to_f32_avx512(o_deq_bf16.data(),  of_deq.data(),  of_deq.size());
    bf16_to_f32_avx512(o_fp4.data(),       of_fp4.data(),  of_fp4.size());

    const double cos_vs_orig = cos_sim(of_orig.data(), of_fp4.data(), of_fp4.size());
    const double cos_vs_deq  = cos_sim(of_deq.data(),  of_fp4.data(), of_fp4.size());
    float max_diff_deq = 0.0f;
    for (size_t i = 0u; i < of_fp4.size(); ++i) {
        max_diff_deq = std::max(max_diff_deq, std::fabs(of_deq[i] - of_fp4[i]));
    }
    KV_CHECK(cos_vs_orig > 0.995);
    KV_CHECK(cos_vs_deq > 0.999999);
    KV_CHECK(max_diff_deq == 0.0f);

    // 2d. Verify BI=64 online FlashAttention tiled path (NS=768 > 512)
    {
        constexpr uint32_t T_lg = 2u, NS_lg = 768u;
        std::vector<uint32_t> nwin_lg(T_lg, NW), nsel_lg(T_lg, NS_lg), srows_lg(size_t(T_lg) * NS_lg);
        for (uint32_t t = 0u; t < T_lg; ++t) {
            for (uint32_t i = 0u; i < NS_lg; ++i) srows_lg[size_t(t) * NS_lg + i] = (i * 11u + t * 5u) % kRows;
        }
        std::vector<uint16_t> o_lg_fp4(size_t(T_lg) * kHeads * kHeadDim);
        sparse_attn_fp4_batch_avx512(q_bf16.data(), T_lg, wptrs.data(), nwin_lg.data(), NW,
                                     ckv_fp4.data(), srows_lg.data(), nsel_lg.data(), NS_lg,
                                     sinks.data(), cs_tok.data(), o_lg_fp4.data());
        // Exact scalar FP32 check on token 0, head 0
        std::vector<float> q0(kHeadDim);
        bf16_to_f32_avx512(q_bf16.data(), q0.data(), kHeadDim);
        rope_tail_inplace(q0.data(), kHeadDim, cs_tok[0], false);
        for (float &v : q0) v = bf16_to_f32_scalar(f32_to_bf16_scalar(v));
        const uint32_t tot = NW + NS_lg;
        std::vector<float> sc(tot);
        float mx = sinks[0];
        for (uint32_t i = 0u; i < tot; ++i) {
            const uint16_t *kr = (i < NW) ? wptrs[i] : (dec_bf16.data() + size_t(srows_lg[i - NW]) * kHeadDim);
            float dot = 0.0f;
            for (uint32_t d = 0u; d < kHeadDim; ++d) dot += q0[d] * bf16_to_f32_scalar(kr[d]);
            sc[i] = dot * kAttnScale;
            if (sc[i] > mx) mx = sc[i];
        }
        float den = std::exp(sinks[0] - mx);
        std::vector<float> ref0(kHeadDim, 0.0f);
        for (uint32_t i = 0u; i < tot; ++i) {
            const float p = std::exp(sc[i] - mx);
            den += p;
            const uint16_t *kr = (i < NW) ? wptrs[i] : (dec_bf16.data() + size_t(srows_lg[i - NW]) * kHeadDim);
            for (uint32_t d = 0u; d < kHeadDim; ++d) ref0[d] += p * bf16_to_f32_scalar(kr[d]);
        }
        for (float &v : ref0) v /= den;
        rope_tail_inplace(ref0.data(), kHeadDim, cs_tok[0], true);
        std::vector<float> got0(kHeadDim);
        bf16_to_f32_avx512(o_lg_fp4.data(), got0.data(), kHeadDim);
        const double cos_lg = cos_sim(ref0.data(), got0.data(), kHeadDim);
        KV_CHECK(cos_lg > 0.9999);
    }

    // 2d2. Edge cases: T=1, NW=0/NS=0, pure window (NS=0), pure FP4 (NW=0), and No-RoPE (cs=nullptr)
    {
        std::vector<uint16_t> o_edge(size_t(kHeads) * kHeadDim, 0xFFFFu);
        uint32_t nw0 = 0u, ns0 = 0u, nw1 = 32u, ns1 = 64u;
        sparse_attn_fp4_batch_avx512(q_bf16.data(), 1u, wptrs.data(), &nw0, NW,
                                     ckv_fp4.data(), srows.data(), &ns0, NS,
                                     sinks.data(), cs_tok.data(), o_edge.data());
        for (uint16_t v : o_edge) KV_CHECK(bf16_to_f32_scalar(v) == 0.0f);

        sparse_attn_fp4_batch_avx512(q_bf16.data(), 1u, wptrs.data(), &nw1, NW,
                                     nullptr, nullptr, nullptr, 0u,
                                     sinks.data(), cs_tok.data(), o_edge.data());
        std::vector<uint16_t> o_win_ref(size_t(kHeads) * kHeadDim);
        sparse_attn_bf16_batch_avx512(q_bf16.data(), 1u, wptrs.data(), &nw1, NW,
                                      nullptr, nullptr, nullptr, 0u,
                                      sinks.data(), cs_tok.data(), o_win_ref.data());
        KV_CHECK(o_edge == o_win_ref);

        // Pure FP4 + No-RoPE (cs_per_tok = nullptr)
        sparse_attn_fp4_batch_avx512(q_bf16.data(), 1u, nullptr, &nw0, 0u,
                                     ckv_fp4.data(), srows.data(), &ns1, NS,
                                     sinks.data(), nullptr, o_edge.data());
        float norm2 = 0.0f;
        for (uint16_t v : o_edge) {
            const float f = bf16_to_f32_scalar(v);
            KV_CHECK(std::isfinite(f));
            norm2 += f * f;
        }
        KV_CHECK(norm2 > 0.0f);
    }

    // 2e. Speed benchmark: sparse_attn_fp4 vs sparse_attn_bf16 at T=6, NW=128, NS=512
    constexpr int kBenchReps = 60;
    auto t_bf = std::chrono::steady_clock::now();
    for (int r = 0; r < kBenchReps; ++r) {
        sparse_attn_bf16_batch_avx512(q_bf16.data(), T, wptrs.data(), nwin.data(), NW,
                                      dec_bf16.data(), srows.data(), nsel.data(), NS,
                                      sinks.data(), cs_tok.data(), o_deq_bf16.data());
        bench_sink += o_deq_bf16[size_t(r) & 4095u];
    }
    const double ms_bf16 = elapsed_ms(t_bf) / double(kBenchReps);

    auto t_fp4 = std::chrono::steady_clock::now();
    for (int r = 0; r < kBenchReps; ++r) {
        sparse_attn_fp4_batch_avx512(q_bf16.data(), T, wptrs.data(), nwin.data(), NW,
                                     ckv_fp4.data(), srows.data(), nsel.data(), NS,
                                     sinks.data(), cs_tok.data(), o_fp4.data());
        bench_sink += o_fp4[size_t(r) & 4095u];
    }
    const double ms_fp4 = elapsed_ms(t_fp4) / double(kBenchReps);
    (void)bench_sink;

    std::printf("[PASS] sparse_attn_fp4_batch_avx512(T=%u, H=64, 128+512): cos_vs_bf16=%.6f, exact_deq_diff=%.1e | fp4=%.3f ms vs bf16=%.3f ms (40L=%.1f ms)\n",
                T, cos_vs_orig, max_diff_deq, ms_fp4, ms_bf16, ms_fp4 * 40.0);
}

// =============================================================================
// 3. TaSqVq8Index (18 B/row, 64 KiB codebook) + Zen5Stage1Pilot
// =============================================================================
static void test_tasq_and_stage1_pilot() {
    KV_CHECK(TaSqVq8Index::kRowBytes == 18u);
    KV_CHECK(TaSqVq8Index::codebook_bytes() == 65536u);

    std::mt19937 rng(261003027u);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // 3a. Generate structured calibration keys (low-rank + subspace clusters + varying RMS & channel scales)
    constexpr uint32_t kCalibKeys = 2048u;
    constexpr uint32_t kPrototypes = 48u;
    std::vector<float> protos(size_t(kPrototypes) * TaSqVq8Index::kDim);
    for (float &v : protos) v = norm(rng);

    std::vector<float> sens_w(TaSqVq8Index::kDim);
    for (uint32_t i = 0u; i < TaSqVq8Index::kDim; ++i) {
        sens_w[i] = (i < 64u) ? (0.5f + 2.0f * float(i % 8u) / 7.0f) : (0.8f + 0.5f * float(i % 4u));
    }
    // Non-trivial split NoPE/RoPE permutation: reverse within NoPE [0..63] and swap pairs in RoPE [64..127]
    uint8_t perm[TaSqVq8Index::kDim];
    for (uint32_t i = 0u; i < 64u; ++i) perm[i] = uint8_t(63u - i);
    for (uint32_t i = 0u; i < 32u; ++i) {
        perm[64u + 2u * i + 0u] = uint8_t(64u + 2u * ((i + 7u) % 32u) + 0u);
        perm[64u + 2u * i + 1u] = uint8_t(64u + 2u * ((i + 7u) % 32u) + 1u);
    }

    std::vector<float> keys(size_t(kCalibKeys) * TaSqVq8Index::kDim);
    for (uint32_t n = 0u; n < kCalibKeys; ++n) {
        const float *p = protos.data() + size_t(n % kPrototypes) * TaSqVq8Index::kDim;
        const float rms_scale = 0.4f + 0.15f * float(n % 11u);
        for (uint32_t d = 0u; d < TaSqVq8Index::kDim; ++d) {
            keys[size_t(n) * TaSqVq8Index::kDim + d] = (p[d] + 0.12f * norm(rng)) * rms_scale;
        }
    }

    TaSqVq8Index idx;
    idx.fit_codebook_kmeans(keys.data(), kCalibKeys, sens_w.data(), perm, 12);
    KV_CHECK(idx.is_fitted());

    std::vector<uint8_t> codes(size_t(kCalibKeys) * TaSqVq8Index::kRowBytes);
    idx.encode_batch(keys.data(), kCalibKeys, codes.data());

    std::vector<float> decoded(keys.size());
    for (uint32_t n = 0u; n < kCalibKeys; ++n) {
        idx.decode_row(codes.data() + size_t(n) * TaSqVq8Index::kRowBytes,
                       decoded.data() + size_t(n) * TaSqVq8Index::kDim);
    }
    const double cos_vq = cos_sim(keys.data(), decoded.data(), keys.size());
    KV_CHECK(cos_vq > 0.985);

    // 3b. Verify score_nope64_lut exact parity vs explicit decode_row + scalar ReLU scoring
    std::vector<float> q_32h_64(size_t(kIdxHeads) * TaSqVq8Index::kNopeDim);
    std::vector<float> w32(kIdxHeads);
    for (float &v : q_32h_64) v = norm(rng) * 0.5f;
    for (uint32_t h = 0u; h < kIdxHeads; ++h) w32[h] = 0.02f + 0.01f * float(h % 7u);

    std::vector<float> scores_lut(kCalibKeys), scores_dec_ref(kCalibKeys), scores_exact(kCalibKeys);
    idx.score_nope64_lut(q_32h_64.data(), w32.data(), codes.data(), kCalibKeys, scores_lut.data());

    for (uint32_t n = 0u; n < kCalibKeys; ++n) {
        const float *kd = decoded.data() + size_t(n) * TaSqVq8Index::kDim;
        const float *ke = keys.data() + size_t(n) * TaSqVq8Index::kDim;
        float sd = 0.0f, se = 0.0f;
        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
            const float *qh = q_32h_64.data() + size_t(h) * TaSqVq8Index::kNopeDim;
            float dd = 0.0f, de = 0.0f;
            for (uint32_t d = 0u; d < TaSqVq8Index::kNopeDim; ++d) {
                dd += qh[d] * kd[d];
                de += qh[d] * ke[d];
            }
            if (dd > 0.0f) sd += dd * w32[h];
            if (de > 0.0f) se += de * w32[h];
        }
        scores_dec_ref[n] = sd;
        scores_exact[n] = se;
    }

    float max_lut_err = 0.0f;
    for (uint32_t n = 0u; n < kCalibKeys; ++n) {
        max_lut_err = std::max(max_lut_err, std::fabs(scores_lut[n] - scores_dec_ref[n]));
    }
    const double cos_lut_vs_dec = cos_sim(scores_lut.data(), scores_dec_ref.data(), kCalibKeys);
    const double cos_lut_vs_exact = cos_sim(scores_lut.data(), scores_exact.data(), kCalibKeys);
    KV_CHECK(max_lut_err < 1e-4f);
    KV_CHECK(cos_lut_vs_dec > 0.999999);
    KV_CHECK(cos_lut_vs_exact > 0.99);

    // 1M-row (18 MiB) TaSQ-VQ8 NoPE-64 ADC LUT scan microbenchmark
    constexpr uint32_t kOneMillion = 1048576u;
    std::vector<uint8_t> codes_1m(size_t(kOneMillion) * TaSqVq8Index::kRowBytes);
    for (uint32_t n = 0u; n < kOneMillion; ++n) {
        std::memcpy(codes_1m.data() + size_t(n) * TaSqVq8Index::kRowBytes,
                    codes.data() + size_t(n % kCalibKeys) * TaSqVq8Index::kRowBytes,
                    TaSqVq8Index::kRowBytes);
    }
    std::vector<float> scores_1m(kOneMillion);
    idx.score_nope64_lut(q_32h_64.data(), w32.data(), codes_1m.data(), kOneMillion, scores_1m.data()); // warm
    volatile double tasq_sink = 0.0;
    constexpr int kTasqReps = 10;
    auto t_tasq = std::chrono::steady_clock::now();
    for (int r = 0; r < kTasqReps; ++r) {
        q_32h_64[0] += 1e-4f;
        idx.score_nope64_lut(q_32h_64.data(), w32.data(), codes_1m.data(), kOneMillion, scores_1m.data());
        tasq_sink += double(scores_1m[size_t(r) * 1024u]);
    }
    const double ms_tasq_1m = elapsed_ms(t_tasq) / double(kTasqReps);
    (void)tasq_sink;

    std::printf("[PASS] TaSqVq8Index (18 B/row, 64 KiB LUT): recon_cos=%.5f, lut_vs_dec_err=%.2e, score_vs_exact_cos=%.5f | 1M rows (32h NoPE-64) = %.3f ms\n",
                cos_vq, max_lut_err, cos_lut_vs_exact, ms_tasq_1m);

    // 3c. Zen5Stage1Pilot NoPE-64 Binary Sketch (vpternlogq 0x99 + vpopcntq) parity & 1M speed (< 1 ms!)
    {
        float k64_test[64];
        for (uint32_t i = 0u; i < 64u; ++i) k64_test[i] = (i % 3u == 0u) ? -0.25f : ((i == 17u) ? 0.0f : 0.5f);
        uint64_t ref_bits = 0ull;
        for (uint32_t i = 0u; i < 64u; ++i) if (k64_test[i] >= 0.0f) ref_bits |= (1ull << i);
        KV_CHECK(Zen5Stage1Pilot::encode_binary_nope64(k64_test) == ref_bits);

        const uint32_t edge_sizes[] = {0u, 1u, 7u, 8u, 63u, 64u, 65u, 1003u};
        const uint64_t q_bits = 0xA55A1234FEDCBA98ull;
        for (uint32_t n : edge_sizes) {
            std::vector<uint64_t> kb(n);
            for (uint32_t i = 0u; i < n; ++i) kb[i] = (uint64_t(rng()) << 32) | uint64_t(rng());
            std::vector<uint8_t> got(n, 0xFFu);
            Zen5Stage1Pilot::score_binary_nope64_avx512(q_bits, kb.data(), n, got.data());
            for (uint32_t i = 0u; i < n; ++i) {
                const uint8_t expect = uint8_t(std::popcount(~(q_bits ^ kb[i])));
                KV_CHECK(got[i] == expect);
            }
        }

        // 1M-row (8 MiB L3-resident) scan benchmark
        std::vector<uint64_t> kb_1m(kOneMillion);
        for (uint32_t i = 0u; i < kOneMillion; ++i) kb_1m[i] = uint64_t(i) * 0x9E3779B97F4A7C15ull;
        std::vector<uint8_t> sim_1m(kOneMillion, 0u);
        // Warm L3 cache
        Zen5Stage1Pilot::score_binary_nope64_avx512(q_bits, kb_1m.data(), kOneMillion, sim_1m.data());
        volatile uint64_t bin_sink = 0ull;
        constexpr int kReps = 100;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < kReps; ++r) {
            Zen5Stage1Pilot::score_binary_nope64_avx512(q_bits ^ uint64_t(r), kb_1m.data(), kOneMillion, sim_1m.data());
            bin_sink += sim_1m[size_t(r) * 1024u];
        }
        const double ms_1m = elapsed_ms(t0) / double(kReps);
        (void)bin_sink;
        KV_CHECK(ms_1m < 1.0);
        std::printf("[PASS] Zen5Stage1Pilot NoPE-64 Binary (vpopcntq): exact parity | 1M rows (8 MiB) = %.3f ms (< 1.0 ms)\n",
                    ms_1m);
    }

    // 3d. Zen5Stage1Pilot K=64 In-Register VBMI LUT (_mm512_permutexvar_epi8) exact parity & 1M speed
    {
        const uint32_t edge_sizes[] = {1u, 17u, 63u, 64u, 65u, 1003u};
        for (uint32_t M : {8u, 16u}) {
            std::vector<float> lut_f32(size_t(M) * 64u);
            for (float &v : lut_f32) v = norm(rng);
            std::vector<int8_t> lut(size_t(M) * 64u);
            float lut_scale = 0.0f;
            Zen5Stage1Pilot::quantize_adc_lut_i8(lut_f32.data(), M, 64u, lut.data(), lut_scale);
            KV_CHECK(lut_scale > 0.0f);
            for (uint32_t n : edge_sizes) {
                std::vector<uint8_t> rm(size_t(n) * M);
                for (uint8_t &c : rm) c = uint8_t(rng() & 63u);
                std::vector<uint8_t> blk(Zen5Stage1Pilot::vq6_blk64_bytes(n, M));
                Zen5Stage1Pilot::pack_vq6_codes_blk64(rm.data(), n, M, blk.data());

                std::vector<int16_t> s_avx(n), s_ref(n);
                Zen5Stage1Pilot::score_vq6_vpermi2b_avx512(lut.data(), M, blk.data(), n, s_avx.data());
                Zen5Stage1Pilot::score_vq6_scalar(lut.data(), M, blk.data(), n, s_ref.data());
                for (uint32_t i = 0u; i < n; ++i) KV_CHECK(s_avx[i] == s_ref[i]);
            }
        }

        // 1M-row x M=8 VBMI LUT scan benchmark (8 MiB L3-resident)
        constexpr uint32_t M8 = 8u;
        std::vector<int8_t> lut8(M8 * 64u);
        for (int8_t &v : lut8) v = int8_t(int(rng() % 255u) - 127);
        std::vector<uint8_t> blk_1m(Zen5Stage1Pilot::vq6_blk64_bytes(kOneMillion, M8));
        for (size_t i = 0u; i < blk_1m.size(); ++i) blk_1m[i] = uint8_t((i * 37u + 11u) & 63u);
        std::vector<int16_t> out_1m(kOneMillion);
        Zen5Stage1Pilot::score_vq6_vpermi2b_avx512(lut8.data(), M8, blk_1m.data(), kOneMillion, out_1m.data());
        volatile int64_t vq6_sink = 0;
        constexpr int kReps = 50;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < kReps; ++r) {
            lut8[0] = int8_t((r & 63) - 32);
            Zen5Stage1Pilot::score_vq6_vpermi2b_avx512(lut8.data(), M8, blk_1m.data(), kOneMillion, out_1m.data());
            vq6_sink += out_1m[size_t(r) * 1024u];
        }
        const double ms_vq6 = elapsed_ms(t0) / double(kReps);
        (void)vq6_sink;
        std::printf("[PASS] Zen5Stage1Pilot K=64 VBMI LUT (vpermb): exact parity | 1M rows x M=8 (8 MiB) = %.3f ms\n",
                    ms_vq6);
    }
}

// =============================================================================
// 4. Pq4FastScanIndex (0.50 bpw, K=16, G=8, AVX-512 vpshufb FastScan)
// =============================================================================
static void test_pq4_fastscan() {
    std::mt19937 rng(261105304u);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // 4a. Bit-exact parity vs scalar for BOTH dim=512 (32 B/row) and dim=128 (8 B/row) across tail sizes
    const uint32_t edge_sizes[] = {1u, 17u, 63u, 64u, 65u, 1003u};
    for (uint32_t dim : {128u, 512u}) {
        Pq4FastScanIndex pq(dim);
        KV_CHECK(pq.bytes_per_row() == (dim == 512u ? 32u : 8u));
        KV_CHECK(pq.num_subspaces() == dim / 8u);

        std::vector<uint8_t> lut(size_t(pq.num_subspaces()) * 16u);
        for (uint8_t &v : lut) v = uint8_t(rng() & 0xFFu); // Full [0..255] dynamic range

        for (uint32_t n : edge_sizes) {
            pq.clear();
            std::vector<uint8_t> packed(size_t(n) * pq.bytes_per_row());
            for (uint8_t &b : packed) b = uint8_t(rng() & 0xFFu);
            pq.append_packed_rows(packed.data(), n);
            KV_CHECK(pq.num_rows() == n);

            std::vector<uint16_t> s_avx(n), s_ref(n);
            pq.score_fastscan_u16_avx512(lut.data(), s_avx.data());
            pq.score_fastscan_u16_scalar(lut.data(), s_ref.data());
            for (uint32_t i = 0u; i < n; ++i) KV_CHECK(s_avx[i] == s_ref[i]);
        }
    }

    // 4b. End-to-end k-means training + needle retrieval recall test (dim=512, 4096 cold pages)
    {
        constexpr uint32_t kDim = 512u, kPages = 4096u, kNeedles = 10u;
        std::vector<float> pages(size_t(kPages) * kDim);
        for (float &v : pages) v = norm(rng) * 0.3f;

        std::vector<float> query(kDim);
        for (float &v : query) v = norm(rng);
        // Plant 10 strongly aligned needle pages at scattered indices
        std::unordered_set<uint32_t> planted;
        for (uint32_t k = 0u; k < kNeedles; ++k) {
            const uint32_t pid = 113u + k * 379u;
            planted.insert(pid);
            for (uint32_t d = 0u; d < kDim; ++d) {
                pages[size_t(pid) * kDim + d] = query[d] * 1.4f + norm(rng) * 0.15f;
            }
        }

        Pq4FastScanIndex pq(kDim);
        pq.fit_codebook_kmeans(pages.data(), kPages, 10);
        pq.add_rows(pages.data(), kPages);

        uint32_t top_ids[32] = {};
        float top_scores[32] = {};
        const uint32_t got = pq.search_topk(query.data(), 32u, top_ids, top_scores);
        KV_CHECK(got == 32u);
        uint32_t hits = 0u;
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (planted.count(top_ids[i])) ++hits;
            if (i > 0u) KV_CHECK(top_scores[i - 1u] >= top_scores[i]);
        }
        KV_CHECK(hits == kNeedles);

        // Also verify score_query_avx512 FP32 approximate scores rank planted needles highest.
        std::vector<float> fp32_scores(kPages);
        pq.score_query_avx512(query.data(), fp32_scores.data());
        for (uint32_t i = 0u; i < 16u; ++i) {
            KV_CHECK(std::fabs(fp32_scores[top_ids[i]] - top_scores[i]) < 1e-5f);
        }
    }

    // 4c. 1M cold KV page scan microbenchmark for dim=128 (8 MiB) & dim=512 (32 MiB)
    constexpr uint32_t kOneMillion = 1048576u;
    double ms_128 = 0.0, ms_512 = 0.0;
    for (uint32_t dim : {128u, 512u}) {
        Pq4FastScanIndex pq(dim);
        std::vector<uint8_t> packed(size_t(kOneMillion) * pq.bytes_per_row());
        for (size_t i = 0u; i < packed.size(); ++i) packed[i] = uint8_t((i * 131u + 7u) & 0xFFu);
        pq.append_packed_rows(packed.data(), kOneMillion);

        std::vector<uint8_t> lut(size_t(pq.num_subspaces()) * 16u);
        for (uint8_t &v : lut) v = uint8_t(rng() & 0xFFu);
        std::vector<uint16_t> out(kOneMillion);

        pq.score_fastscan_u16_avx512(lut.data(), out.data()); // warm
        volatile uint64_t pq_sink = 0ull;
        constexpr int kReps = 30;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < kReps; ++r) {
            lut[0] = uint8_t((lut[0] + 1u) & 0xFFu);
            pq.score_fastscan_u16_avx512(lut.data(), out.data());
            pq_sink += out[size_t(r) * 1024u];
        }
        const double ms = elapsed_ms(t0) / double(kReps);
        (void)pq_sink;
        if (dim == 128u) ms_128 = ms;
        else             ms_512 = ms;
    }

    std::printf("[PASS] Pq4FastScanIndex (0.50 bpw, vpshufb): exact parity + 10/10 needle recall | 1M pages: d=128 (8B/r)=%.3f ms, d=512 (32B/r)=%.3f ms\n",
                ms_128, ms_512);
}

// =============================================================================
// 5. PrefixStore: 0.0 s RAM Pointer-Swap FastSlotBuf + NVMe *.pfx Persistence
// =============================================================================
static std::shared_ptr<CompressedKvBlob> make_test_blob(uint64_t fp, uint32_t seed, uint32_t n_tokens,
                                                        uint32_t n_layers = 4u) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 0.5f);

    auto blob = std::make_shared<CompressedKvBlob>();
    blob->model_fingerprint = fp;
    blob->n_layers = n_layers;
    blob->window_len = kWindow;
    blob->head_dim = kHeadDim;
    blob->idx_dim = kIdxDim;
    blob->dspark_blocks = kDsparkBlocks;
    blob->dspark_seeded_len = n_tokens - 2u;

    blob->tokens.resize(n_tokens);
    for (uint32_t i = 0u; i < n_tokens; ++i) {
        blob->tokens[i] = int32_t(1000u + (seed % 17u) * 100000u + i);
    }

    blob->win_ring.resize(n_layers);
    blob->ckv_fp4.resize(n_layers);
    blob->ik_fp4p.resize(n_layers);
    blob->cmp_state.resize(n_layers);
    const uint32_t ckv_rows = n_tokens / 2u;
    std::vector<float> tmp512(kHeadDim), tmp128(kIdxDim);

    for (uint32_t l = 0u; l < n_layers; ++l) {
        blob->win_ring[l].resize(size_t(kWindow) * kHeadDim);
        for (uint16_t &v : blob->win_ring[l]) v = f32_to_bf16_scalar(norm(rng));

        blob->ckv_fp4[l].resize(size_t(ckv_rows) * kKvFp4RowBytes);
        blob->ik_fp4p[l].resize(size_t(ckv_rows) * kKvFp4pRowBytes);
        for (uint32_t r = 0u; r < ckv_rows; ++r) {
            for (float &v : tmp512) v = norm(rng);
            for (float &v : tmp128) v = norm(rng);
            quantize_ckv_fp4_row512(tmp512.data(), blob->ckv_fp4[l].data() + size_t(r) * kKvFp4RowBytes);
            quantize_ik_fp4p_row128(tmp128.data(), blob->ik_fp4p[l].data() + size_t(r) * kKvFp4pRowBytes);
        }

        blob->cmp_state[l].resize(4u * kHeadDim);
        for (float &v : blob->cmp_state[l]) v = norm(rng);
    }

    blob->dspark_ring.resize(kDsparkBlocks);
    for (uint32_t b = 0u; b < kDsparkBlocks; ++b) {
        blob->dspark_ring[b].resize(size_t(kWindow) * kHeadDim);
        for (uint16_t &v : blob->dspark_ring[b]) v = f32_to_bf16_scalar(norm(rng));
    }
    KV_CHECK(blob->valid_row_strides());
    return blob;
}

static void test_prefix_store() {
    const std::string test_dir = "/tmp/moduqb2_pfx_test";
    std::error_code ec;
    std::filesystem::remove_all(test_dir, ec);
    std::filesystem::create_directories(test_dir, ec);

    const uint64_t model_fp = compute_model_layout_fingerprint("moduqb2-ds41-test", 4u, kHeadDim, kIdxDim, kWindow, 2u);
    auto b0 = make_test_blob(model_fp, 101u, 64u, 4u);
    auto b1 = make_test_blob(model_fp, 202u, 96u, 4u);
    auto b2 = make_test_blob(model_fp, 303u, 80u, 4u);

    // 5a. RAM LRU 0.0 s pointer-swap + FastSlotBuf CoW + LRU eviction -> NVMe spill -> reload parity
    {
        PrefixStoreConfig cfg;
        cfg.max_ram_slots = 2u;
        cfg.nvme_dir = test_dir + "/cache";
        cfg.model_fingerprint = model_fp;
        cfg.spill_evicted_to_nvme = true;
        cfg.enable_fadvise_dontneed = true;

        PrefixStore store(cfg);
        store.put(b0);
        store.put(b1);
        KV_CHECK(store.ram_slots() == 2u);

        // Prompt extending b1 by 5 tokens -> RAM hit via exact pointer swap (0 copies!)
        std::vector<int32_t> prompt_b1 = b1->tokens;
        for (int32_t k = 0; k < 5; ++k) prompt_b1.push_back(999900 + k);

        FastSlotBuf slot;
        auto t_swap = std::chrono::steady_clock::now();
        const uint32_t restored_len = store.restore_into_slot(prompt_b1, slot, 32u, true);
        const double swap_ns = elapsed_ms(t_swap) * 1e6;
        KV_CHECK(restored_len == 96u);
        KV_CHECK(slot.active().get() == b1.get()); // True 0.0 s shared_ptr identity!

        // CoW detach must NOT mutate cached b1
        auto mut = slot.detach_for_write();
        KV_CHECK(mut.get() != b1.get());
        mut->tokens[0] = -777;
        KV_CHECK(b1->tokens[0] != -777);

        // Insert b2 -> evicts b0 from RAM LRU and spills b0 to NVMe *.pfx!
        store.put(b2);
        KV_CHECK(store.ram_slots() == 2u);
        KV_CHECK(store.stats().evictions == 1u);
        KV_CHECK(store.stats().nvme_spills == 1u);
        KV_CHECK(store.nvme_entries() == 1u);

        // Restore b0 -> served from NVMe *.pfx with 100% bit-exact parity and promoted back to RAM!
        std::vector<int32_t> prompt_b0 = b0->tokens;
        prompt_b0.push_back(888888);
        auto b0_reloaded = store.find_longest_prefix(prompt_b0, 32u, true);
        KV_CHECK(b0_reloaded != nullptr);
        KV_CHECK(*b0_reloaded == *b0);
        KV_CHECK(store.stats().nvme_hits == 1u);

        // Cold PrefixStore startup scans existing *.pfx headers in nvme_dir and restores bit-exact
        PrefixStore cold_store(cfg);
        KV_CHECK(cold_store.nvme_entries() >= 1u);
        auto b0_cold = cold_store.find_longest_prefix(prompt_b0, 32u, true);
        KV_CHECK(b0_cold != nullptr);
        KV_CHECK(*b0_cold == *b0);

        // 5b. Explicit SAVE/RESTORE session file + magic + fingerprint + checksum corruption guard
        const std::string sess_path = test_dir + "/session_test.pfx";
        KV_CHECK(store.save_session_file(sess_path, *b1));

        // Check raw magic bytes "PFX1" (0x31584650)
        {
            std::ifstream is(sess_path, std::ios::binary);
            uint32_t magic = 0u;
            is.read(reinterpret_cast<char *>(&magic), sizeof(magic));
            KV_CHECK(magic == kPfxMagic);
        }

        auto b1_loaded = store.load_session_file(sess_path);
        KV_CHECK(b1_loaded != nullptr);
        KV_CHECK(*b1_loaded == *b1);

        // Wrong model fingerprint must be rejected
        auto bad_fp = PrefixStore::load_session_file(sess_path, model_fp ^ 1ull, true);
        KV_CHECK(bad_fp == nullptr);

        // Corrupt 1 bit inside payload -> FNV-1a checksum must reject!
        {
            std::fstream fs(sess_path, std::ios::binary | std::ios::in | std::ios::out);
            fs.seekg(sizeof(PfxFileHeader) + 16u);
            char byte = 0;
            fs.read(&byte, 1);
            byte ^= 0x01;
            fs.seekp(sizeof(PfxFileHeader) + 16u);
            fs.write(&byte, 1);
        }
        auto bad_crc = store.load_session_file(sess_path);
        KV_CHECK(bad_crc == nullptr);

        std::printf("[PASS] PrefixStore: RAM 0.0 s ptr-swap (%.0f ns, CoW OK) + NVMe *.pfx bit-exact (%.1f KiB) + fp/checksum guards OK\n",
                    swap_ns, double(b1->memory_bytes()) / 1024.0);
    }

    // Clean up temporary directory completely
    std::filesystem::remove_all(test_dir, ec);
    KV_CHECK(!std::filesystem::exists(test_dir));
}

int main() {
    if (omp_get_max_threads() > 8) omp_set_num_threads(8);

    std::printf("=== ModuQB2 Unified kv-engine Unit Tests & Zen 5 AVX-512 Microbenchmarks (threads=%d) ===\n",
                omp_get_max_threads());

    test_kv_fp4p();
    test_kv_fp4_and_sparse_attn();
    test_tasq_and_stage1_pilot();
    test_pq4_fastscan();
    test_prefix_store();

    std::printf("=== ALL KV-ENGINE TESTS PASSED ===\n");
    return 0;
}
