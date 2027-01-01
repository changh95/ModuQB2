// SPDX-License-Identifier: Apache-2.0
// ModuQB2 unit tests for M3.2 On-Die 16x SiFive X280 RVV 1.0 Co-Processor Plane:
//   - ABI layout & alignment assertions (X280MailboxHeader 64B, X280CmdDesc 64B, X280CompletionEntry 32B)
//   - Multi-threaded Q2Queue 1,000,000-descriptor SPSC stress test + throughput (Mops/s)
//   - X280SimCluster 16-core dispatch across ALL opcodes
//   - Exact numerical parity for Mamba-2 SSD, GDN Delta-rule, ShortConv1d k=4 causality,
//     Sinkhorn doubly-stochastic row/col sums, Q2/Q4 LUT unpack, Router Top-K, Sampling,
//     Async 8-token kKvFp4 KV flush, and X280PowerManager thermal policy transitions.

#include "x280_abi.h"
#include "x280_mailbox.h"
#include "x280_plane.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

using namespace moduqb2::x280;

namespace {

void test_abi_layouts_and_constants() {
    static_assert(sizeof(X280MailboxHeader) == 64u, "X280MailboxHeader must be 64 B");
    static_assert(sizeof(X280CmdDesc) == 64u, "X280CmdDesc must be 64 B");
    static_assert(sizeof(X280CompletionEntry) == 32u, "X280CompletionEntry must be 32 B");
    static_assert(sizeof(X280CoreMailbox) == 1600u, "X280CoreMailbox must be 1600 B");
    static_assert(alignof(Q2Queue<X280CmdDesc, 64u>) >= 64u, "Q2Queue must be 64B cacheline aligned");

    static_assert(offsetof(X280CoreMailbox, hdr) == 0u);
    static_assert(offsetof(X280CoreMailbox, cmd_ring) == 64u);
    static_assert(offsetof(X280CoreMailbox, comp_ring) == 64u + 16u * 64u);

    assert(X280_ABI_MAGIC == 0x58323830u);
    assert(X280_CHIPS_PER_QB2 == 4u);
    assert(X280_CORES_PER_CHIP == 4u);
    assert(X280_TOTAL_CORES_QB2 == 16u);
    assert(X280_VLEN_BITS == 512u);
    assert(X280_VRGATHER_MAX_LMUL == 1u);
    assert(X280_KV_FLUSH_GROUP_TOKS == 8u);
    assert(TT_POWER_FLAG_L2CPU_ENABLE == (1u << 3));

    std::printf("[PASS] ABI layout & constants: MailboxHeader=%zuB CmdDesc=%zuB CompletionEntry=%zuB "
                "CoreMailbox=%zuB align(Q2Queue)=%zuB VLEN=%u LMUL_MAX=%u KV_FLUSH=%u\n",
                sizeof(X280MailboxHeader), sizeof(X280CmdDesc), sizeof(X280CompletionEntry),
                sizeof(X280CoreMailbox), alignof(Q2Queue<X280CmdDesc, 64u>),
                X280_VLEN_BITS, X280_VRGATHER_MAX_LMUL, X280_KV_FLUSH_GROUP_TOKS);
}

void test_q2_queue_stress() {
    constexpr uint32_t kTotalItems = 1'000'000u;
    Q2Queue<X280CmdDesc, 1024u> q;
    assert(q.empty());
    assert(q.capacity() == 1024u);

    // 1. Single-item multi-threaded SPSC stress (1,000,000 descriptors, exact FIFO, 0 drops).
    std::atomic<bool> start_flag{false};
    uint64_t consumer_checksum = 0u;
    uint32_t received = 0u;

    const auto t_start = std::chrono::steady_clock::now();

    std::thread producer([&]() {
        while (!start_flag.load(std::memory_order_acquire)) {}
        for (uint32_t i = 1u; i <= kTotalItems; ++i) {
            X280CmdDesc d{};
            d.seq     = i;
            d.op_kind = X280_OP_Q2_QUEUE;
            d.arg0    = i ^ 0xA5A55A5Au;
            d.arg1    = i * 3u;
            while (!q.try_push(d)) {
                // Spin-wait until consumer frees a slot.
            }
        }
    });

    std::thread consumer([&]() {
        start_flag.store(true, std::memory_order_release);
        X280CmdDesc d{};
        for (uint32_t expected = 1u; expected <= kTotalItems; ++expected) {
            while (!q.try_pop(d)) {
                // Spin-wait until producer pushes.
            }
            assert(d.seq == expected);
            assert(d.op_kind == X280_OP_Q2_QUEUE);
            assert(d.arg0 == (expected ^ 0xA5A55A5Au));
            assert(d.arg1 == expected * 3u);
            consumer_checksum += d.seq;
            ++received;
        }
    });

    producer.join();
    consumer.join();

    const auto t_end = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();
    const double mops_s = (static_cast<double>(kTotalItems) / 1.0e6) / std::max(elapsed_s, 1e-9);

    const uint64_t expected_sum = (static_cast<uint64_t>(kTotalItems) * (kTotalItems + 1u)) / 2u;
    assert(received == kTotalItems);
    assert(consumer_checksum == expected_sum);
    assert(q.empty());
    assert(q.size_approx() == 0u);

    // 2. Batch SPSC stress with wrap-around (try_push_batch / try_pop_batch).
    constexpr uint32_t kBatchTotal = 200'000u;
    Q2Queue<uint32_t, 256u> bq;
    std::atomic<bool> bstart{false};
    uint64_t bsum = 0u;

    const auto bt0 = std::chrono::steady_clock::now();
    std::thread bprod([&]() {
        while (!bstart.load(std::memory_order_acquire)) {}
        std::array<uint32_t, 37u> buf{};
        uint32_t next = 1u;
        while (next <= kBatchTotal) {
            const size_t n = std::min<size_t>(buf.size(), kBatchTotal - next + 1u);
            for (size_t i = 0u; i < n; ++i) buf[i] = next + static_cast<uint32_t>(i);
            size_t pushed = 0u;
            while (pushed < n) {
                pushed += bq.try_push_batch(buf.data() + pushed, n - pushed);
            }
            next += static_cast<uint32_t>(n);
        }
    });
    std::thread bcons([&]() {
        bstart.store(true, std::memory_order_release);
        std::array<uint32_t, 29u> buf{};
        uint32_t expected = 1u;
        while (expected <= kBatchTotal) {
            const size_t got = bq.try_pop_batch(buf.data(), buf.size());
            for (size_t i = 0u; i < got; ++i) {
                assert(buf[i] == expected);
                bsum += buf[i];
                ++expected;
            }
        }
    });
    bprod.join();
    bcons.join();
    const auto bt1 = std::chrono::steady_clock::now();
    const double batch_mops = (static_cast<double>(kBatchTotal) / 1.0e6) /
                              std::max(std::chrono::duration<double>(bt1 - bt0).count(), 1e-9);
    assert(bsum == (static_cast<uint64_t>(kBatchTotal) * (kBatchTotal + 1u)) / 2u);
    assert(bq.empty());

    std::printf("[PASS] Q2Queue SPSC stress: 1,000,000 X280CmdDesc exact FIFO (0 drops) @ %.2f Mops/s | "
                "batch(200k u32) @ %.2f Mops/s\n",
                mops_s, batch_mops);
}

void test_power_manager_transitions() {
    X280PowerManager pm(X280_POWER_POLICY_ON_DEMAND, 78.0, 82.0);
    const uint16_t tensix_base = static_cast<uint16_t>(TT_POWER_FLAG_TENSIX_ENABLE | TT_POWER_FLAG_MAX_AI_CLK);

    // 1. ON_DEMAND idle -> gated (base Tensix flags preserved, L2CPU bit cleared).
    {
        auto d = pm.evaluate(52.0, /*has_active_work=*/false, tensix_base);
        assert(!d.l2cpu_enabled);
        assert((d.power_flags & TT_POWER_FLAG_L2CPU_ENABLE) == 0u);
        assert((d.power_flags & tensix_base) == tensix_base);
        assert(d.active_core_mask == 0x0u);
        assert(d.effective_policy == X280_POWER_POLICY_CLOCK_GATED);
        assert(!d.thermally_throttled);
    }

    // 2. ON_DEMAND active at < 78 C (e.g., 65.0 C and 77.9 C) -> allowed, full 4 cores.
    for (double temp : {45.0, 65.0, 77.9}) {
        auto d = pm.evaluate(temp, /*has_active_work=*/true, tensix_base);
        assert(d.l2cpu_enabled);
        assert((d.power_flags & TT_POWER_FLAG_L2CPU_ENABLE) == TT_POWER_FLAG_L2CPU_ENABLE);
        assert(d.active_core_mask == 0xFu);
        assert(d.effective_policy == X280_POWER_POLICY_ON_DEMAND);
        assert(!d.thermally_throttled);
    }

    // 3. >= 78 C and < 82 C -> forced THERMAL_THROTTLE with reduced core mask (0x3 = 2/4 cores).
    for (double temp : {78.0, 80.5, 81.9}) {
        auto d = pm.evaluate(temp, /*has_active_work=*/true, tensix_base);
        assert(d.l2cpu_enabled);
        assert((d.power_flags & TT_POWER_FLAG_L2CPU_ENABLE) == TT_POWER_FLAG_L2CPU_ENABLE);
        assert(d.active_core_mask == 0x3u);
        assert(d.effective_policy == X280_POWER_POLICY_THERMAL_THROTTLE);
        assert(d.thermally_throttled);
    }

    // 4. >= 82 C -> hard clock-gate (TT_POWER_FLAG_L2CPU_ENABLE cleared, mask 0x0).
    for (double temp : {82.0, 84.5}) {
        auto d = pm.evaluate(temp, /*has_active_work=*/true, tensix_base);
        assert(!d.l2cpu_enabled);
        assert((d.power_flags & TT_POWER_FLAG_L2CPU_ENABLE) == 0u);
        assert(d.active_core_mask == 0x0u);
        assert(d.effective_policy == X280_POWER_POLICY_CLOCK_GATED);
        assert(d.thermally_throttled);
    }

    // 5. ALWAYS_ON policy: enabled even when idle below 78 C, throttled at 79 C, gated at 83 C.
    pm.set_policy(X280_POWER_POLICY_ALWAYS_ON);
    {
        auto d_cool = pm.evaluate(55.0, /*has_active_work=*/false);
        assert(d_cool.l2cpu_enabled && d_cool.active_core_mask == 0xFu &&
               d_cool.effective_policy == X280_POWER_POLICY_ALWAYS_ON);
        auto d_warm = pm.evaluate(79.0, /*has_active_work=*/false);
        assert(d_warm.l2cpu_enabled && d_warm.active_core_mask == 0x3u &&
               d_warm.effective_policy == X280_POWER_POLICY_THERMAL_THROTTLE);
        auto d_hot  = pm.evaluate(83.0, /*has_active_work=*/false);
        assert(!d_hot.l2cpu_enabled && d_hot.active_core_mask == 0x0u &&
               d_hot.effective_policy == X280_POWER_POLICY_CLOCK_GATED);
    }

    // 6. Explicit CLOCK_GATED policy always keeps L2CPU off.
    pm.set_policy(X280_POWER_POLICY_CLOCK_GATED);
    assert((pm.compute_l2cpu_bitmask(40.0, true, tensix_base) & TT_POWER_FLAG_L2CPU_ENABLE) == 0u);

    // 7. Explicit THERMAL_THROTTLE policy runs with 2/4 cores when cool, gates at >= 82 C.
    pm.set_policy(X280_POWER_POLICY_THERMAL_THROTTLE);
    {
        auto d_cool = pm.evaluate(50.0, true);
        assert(d_cool.l2cpu_enabled && d_cool.active_core_mask == 0x3u &&
               d_cool.effective_policy == X280_POWER_POLICY_THERMAL_THROTTLE);
        auto d_hot  = pm.evaluate(82.5, true);
        assert(!d_hot.l2cpu_enabled && d_hot.active_core_mask == 0x0u);
    }

    std::printf("[PASS] X280PowerManager thermal policy transitions: "
                "CLOCK_GATED / ON_DEMAND / ALWAYS_ON / THERMAL_THROTTLE (<78C allow, 78-82C mask=0x3, >=82C gate)\n");
}

void test_sim_cluster_all_opcodes_and_parity() {
    X280SimCluster cluster;
    cluster.start(X280_POWER_POLICY_ON_DEMAND);

    // Verify all 16 virtual cores booted cleanly with X280_ABI_MAGIC and VLEN=512.
    for (uint32_t chip = 0u; chip < X280_CHIPS_PER_QB2; ++chip) {
        for (uint32_t core = 0u; core < X280_CORES_PER_CHIP; ++core) {
            const auto &hdr = cluster.mailbox(chip, core).hdr;
            assert(hdr.magic == X280_ABI_MAGIC);
            assert(hdr.abi_version == X280_ABI_VERSION);
            assert(hdr.chip_id == chip);
            assert(hdr.core_id == core);
            assert(hdr.vlen_bits == X280_VLEN_BITS);
            assert(hdr.core_state == X280_CORE_READY);
        }
    }

    // -------------------------------------------------------------------------
    // Op 1: X280_OP_HEARTBEAT across all 16 cores concurrently
    {
        X280CmdDesc hb{};
        hb.op_kind = X280_OP_HEARTBEAT;
        hb.flags   = X280_CMD_FLAG_FENCE_AFTER;
        const auto comps = cluster.dispatch_all_cores(hb);
        for (uint32_t idx = 0u; idx < X280_TOTAL_CORES_QB2; ++idx) {
            assert(comps[idx].status == X280_STATUS_OK);
            assert(comps[idx].op_kind == X280_OP_HEARTBEAT);
            assert(comps[idx].core_id == (idx % X280_CORES_PER_CHIP));
            assert(comps[idx].result0 == X280_VLEN_BITS);
            assert(comps[idx].result1 == X280_ABI_VERSION);
            assert(comps[idx].cycles > 0u);
        }
    }

    // Also verify thermal policy propagation across all 16 mailboxes.
    {
        const auto dec79 = cluster.apply_thermal_policy(79.5, true);
        assert(dec79.effective_policy == X280_POWER_POLICY_THERMAL_THROTTLE);
        for (uint32_t c = 0u; c < X280_CHIPS_PER_QB2; ++c) {
            for (uint32_t k = 0u; k < X280_CORES_PER_CHIP; ++k) {
                assert(cluster.mailbox(c, k).hdr.power_policy == X280_POWER_POLICY_THERMAL_THROTTLE);
            }
        }
        (void)cluster.apply_thermal_policy(55.0, true);
    }

    // -------------------------------------------------------------------------
    // Op 2: X280_OP_Q2_QUEUE (2-bit & 4-bit FP32 + U8 LUT unpack, including non-multiple tails)
    {
        std::mt19937 rng(101);
        constexpr uint32_t kN = 131u; // intentionally non-multiple of 4 and 16
        const std::array<float, 4u> lut2_f32 = {-1.5f, -0.5f, 0.5f, 1.5f};
        const std::array<uint8_t, 4u> lut2_u8 = {11u, 42u, 137u, 251u};
        std::vector<uint8_t> packed2((kN + 3u) / 4u, 0u);
        std::vector<float>   exp2_f32(kN, 0.0f);
        std::vector<uint8_t> exp2_u8(kN, 0u);
        const float scale2 = 0.75f;
        for (uint32_t i = 0u; i < kN; ++i) {
            const uint8_t code = static_cast<uint8_t>(rng() & 3u);
            packed2[i >> 2] |= static_cast<uint8_t>(code << ((i & 3u) * 2u));
            exp2_f32[i] = lut2_f32[code] * scale2;
            exp2_u8[i]  = lut2_u8[code];
        }

        std::vector<float>   out2_f32(kN, 0.0f);
        std::vector<uint8_t> out2_u8(kN, 0u);

        X280CmdDesc d2f{};
        d2f.op_kind  = X280_OP_Q2_QUEUE;
        d2f.src_addr = reinterpret_cast<uint64_t>(packed2.data());
        d2f.dst_addr = reinterpret_cast<uint64_t>(out2_f32.data());
        d2f.aux_addr = reinterpret_cast<uint64_t>(lut2_f32.data());
        d2f.arg0     = kN;
        d2f.arg1     = 2u;
        d2f.arg2     = X280_Q2_MODE_F32;
        d2f.arg3     = std::bit_cast<uint32_t>(scale2);
        auto c2f = cluster.dispatch_sync(0u, 1u, d2f);
        assert(c2f.status == X280_STATUS_OK && c2f.result0 == kN && c2f.result1 == kN * 4u);
        for (uint32_t i = 0u; i < kN; ++i) assert(std::fabs(out2_f32[i] - exp2_f32[i]) < 1e-7f);

        X280CmdDesc d2u = d2f;
        d2u.dst_addr = reinterpret_cast<uint64_t>(out2_u8.data());
        d2u.aux_addr = reinterpret_cast<uint64_t>(lut2_u8.data());
        d2u.arg2     = X280_Q2_MODE_U8;
        d2u.arg3     = 0u;
        auto c2u = cluster.dispatch_sync(0u, 2u, d2u);
        assert(c2u.status == X280_STATUS_OK && c2u.result0 == kN);
        assert(out2_u8 == exp2_u8);

        // 4-bit FP32 & U8 LUT unpack
        std::array<float, 16u>   lut4_f32{};
        std::array<uint8_t, 16u> lut4_u8{};
        for (uint32_t i = 0u; i < 16u; ++i) {
            lut4_f32[i] = -3.75f + 0.5f * static_cast<float>(i);
            lut4_u8[i]  = static_cast<uint8_t>(10u + i * 15u);
        }
        std::vector<uint8_t> packed4((kN + 1u) / 2u, 0u);
        std::vector<float>   exp4_f32(kN, 0.0f);
        std::vector<uint8_t> exp4_u8(kN, 0u);
        const float scale4 = 1.25f;
        for (uint32_t i = 0u; i < kN; ++i) {
            const uint8_t code = static_cast<uint8_t>(rng() & 15u);
            packed4[i >> 1] |= static_cast<uint8_t>(code << ((i & 1u) * 4u));
            exp4_f32[i] = lut4_f32[code] * scale4;
            exp4_u8[i]  = lut4_u8[code];
        }
        std::vector<float>   out4_f32(kN, 0.0f);
        std::vector<uint8_t> out4_u8(kN, 0u);

        X280CmdDesc d4f{};
        d4f.op_kind  = X280_OP_Q2_QUEUE;
        d4f.src_addr = reinterpret_cast<uint64_t>(packed4.data());
        d4f.dst_addr = reinterpret_cast<uint64_t>(out4_f32.data());
        d4f.aux_addr = reinterpret_cast<uint64_t>(lut4_f32.data());
        d4f.arg0     = kN;
        d4f.arg1     = 4u;
        d4f.arg2     = X280_Q2_MODE_F32;
        d4f.arg3     = std::bit_cast<uint32_t>(scale4);
        auto c4f = cluster.dispatch_sync(0u, 3u, d4f);
        assert(c4f.status == X280_STATUS_OK && c4f.result0 == kN);
        for (uint32_t i = 0u; i < kN; ++i) assert(std::fabs(out4_f32[i] - exp4_f32[i]) < 1e-7f);

        X280CmdDesc d4u = d4f;
        d4u.dst_addr = reinterpret_cast<uint64_t>(out4_u8.data());
        d4u.aux_addr = reinterpret_cast<uint64_t>(lut4_u8.data());
        d4u.arg2     = X280_Q2_MODE_U8;
        d4u.arg3     = 0u;
        auto c4u = cluster.dispatch_sync(1u, 0u, d4u);
        assert(c4u.status == X280_STATUS_OK && out4_u8 == exp4_u8);
    }

    // -------------------------------------------------------------------------
    // Op 3: X280_OP_ROUTER_TOPK (384 experts, top-6, sigmoid + bias + normalization)
    {
        std::mt19937 rng(202);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        constexpr uint32_t kE = 384u;
        constexpr uint32_t kK = 6u;
        std::vector<float> logits(kE), bias(kE);
        for (uint32_t i = 0u; i < kE; ++i) {
            logits[i] = nd(rng);
            bias[i]   = 0.2f * nd(rng);
        }
        std::array<X280RouterTopKEntry, kK> out{};
        X280CmdDesc dr{};
        dr.op_kind  = X280_OP_ROUTER_TOPK;
        dr.src_addr = reinterpret_cast<uint64_t>(logits.data());
        dr.dst_addr = reinterpret_cast<uint64_t>(out.data());
        dr.aux_addr = reinterpret_cast<uint64_t>(bias.data());
        dr.arg0     = kE;
        dr.arg1     = kK;
        dr.arg2     = X280_ROUTER_FLAG_NORMALIZE | X280_ROUTER_FLAG_ADD_BIAS_POST_SIGMOID;
        dr.arg3     = std::bit_cast<uint32_t>(2.5f);
        auto cr = cluster.dispatch_sync(1u, 1u, dr);
        assert(cr.status == X280_STATUS_OK && cr.result0 == kK && cr.result1 == out[0].expert_id);

        // Verify against independent double-precision brute-force top-k.
        std::vector<std::pair<double, uint32_t>> ref(kE);
        std::vector<double> sig(kE);
        for (uint32_t i = 0u; i < kE; ++i) {
            sig[i] = 1.0 / (1.0 + std::exp(-static_cast<double>(logits[i])));
            ref[i] = {sig[i] + static_cast<double>(bias[i]), i};
        }
        std::sort(ref.begin(), ref.end(), [](const auto &a, const auto &b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        double wsum = 0.0;
        for (uint32_t k = 0u; k < kK; ++k) wsum += sig[ref[k].second];
        double out_sum = 0.0;
        for (uint32_t k = 0u; k < kK; ++k) {
            assert(out[k].expert_id == ref[k].second);
            const double exp_w = (sig[ref[k].second] / wsum) * 2.5;
            assert(std::fabs(static_cast<double>(out[k].weight) - exp_w) < 1e-5);
            out_sum += out[k].weight;
        }
        assert(std::fabs(out_sum - 2.5) < 1e-5);
    }

    // -------------------------------------------------------------------------
    // Op 4: X280_OP_SINKHORN (doubly-stochastic 16x16 & 32x32 row/col sums == 1.0)
    double sinkhorn_max_err = 0.0;
    {
        std::mt19937 rng(303);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (uint32_t N : {16u, 32u}) {
            std::vector<float> src(N * N), dst(N * N, 0.0f);
            for (float &v : src) v = nd(rng);

            X280CmdDesc ds{};
            ds.op_kind  = X280_OP_SINKHORN;
            ds.src_addr = reinterpret_cast<uint64_t>(src.data());
            ds.dst_addr = reinterpret_cast<uint64_t>(dst.data());
            ds.arg0     = N;
            ds.arg1     = N;
            ds.arg2     = 40u;
            ds.arg3     = std::bit_cast<uint32_t>(0.8f);
            auto cs = cluster.dispatch_sync(1u, 2u, ds);
            assert(cs.status == X280_STATUS_OK && cs.result0 == 40u && cs.result1 == N * N);

            for (uint32_t r = 0u; r < N; ++r) {
                double rsum = 0.0;
                for (uint32_t c = 0u; c < N; ++c) {
                    assert(dst[r * N + c] >= 0.0f);
                    rsum += dst[r * N + c];
                }
                sinkhorn_max_err = std::max(sinkhorn_max_err, std::fabs(rsum - 1.0));
                assert(std::fabs(rsum - 1.0) < 1e-5);
            }
            for (uint32_t c = 0u; c < N; ++c) {
                double csum = 0.0;
                for (uint32_t r = 0u; r < N; ++r) csum += dst[r * N + c];
                sinkhorn_max_err = std::max(sinkhorn_max_err, std::fabs(csum - 1.0));
                assert(std::fabs(csum - 1.0) < 1e-5);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Op 5: X280_OP_SAMPLING (greedy argmax, top-k stochastic, full-vocab softmax)
    {
        std::mt19937 rng(404);
        std::normal_distribution<float> nd(0.0f, 2.0f);
        constexpr uint32_t kV = 4096u;
        std::vector<float> logits(kV);
        for (float &v : logits) v = nd(rng);
        logits[1337u] = 12.5f; // unambiguous argmax

        // Greedy (T=0)
        X280SampleOut out_g{};
        X280CmdDesc dg{};
        dg.op_kind  = X280_OP_SAMPLING;
        dg.src_addr = reinterpret_cast<uint64_t>(logits.data());
        dg.dst_addr = reinterpret_cast<uint64_t>(&out_g);
        dg.arg0     = kV;
        dg.arg1     = 0u;
        dg.arg2     = std::bit_cast<uint32_t>(0.0f);
        dg.arg3     = 7u;
        auto cg = cluster.dispatch_sync(1u, 3u, dg);
        assert(cg.status == X280_STATUS_OK && cg.result0 == 1337u && out_g.token_id == 1337u && out_g.prob == 1.0f);

        // Top-k stochastic (T=0.9, k=8): verify determinism & top-8 membership
        logits[1337u] = 3.0f;
        logits[2027u] = 2.9f;
        logits[77u]   = 2.8f;
        X280SampleOut out_k1{}, out_k2{};
        X280CmdDesc dk{};
        dk.op_kind  = X280_OP_SAMPLING;
        dk.src_addr = reinterpret_cast<uint64_t>(logits.data());
        dk.dst_addr = reinterpret_cast<uint64_t>(&out_k1);
        dk.arg0     = kV;
        dk.arg1     = 8u;
        dk.arg2     = std::bit_cast<uint32_t>(0.9f);
        dk.arg3     = 987654u;
        auto ck1 = cluster.dispatch_sync(2u, 0u, dk);
        dk.dst_addr = reinterpret_cast<uint64_t>(&out_k2);
        auto ck2 = cluster.dispatch_sync(2u, 1u, dk);
        assert(ck1.status == X280_STATUS_OK && ck2.status == X280_STATUS_OK);
        assert(out_k1.token_id == out_k2.token_id && out_k1.prob == out_k2.prob);
        assert(out_k1.prob > 0.0f && out_k1.prob <= 1.0f);

        // Full-vocab softmax sampling (top_k=0, T=1.0)
        X280SampleOut out_fv{};
        X280CmdDesc dfv = dk;
        dfv.dst_addr = reinterpret_cast<uint64_t>(&out_fv);
        dfv.arg1     = 0u;
        dfv.arg2     = std::bit_cast<uint32_t>(1.0f);
        auto cfv = cluster.dispatch_sync(2u, 2u, dfv);
        assert(cfv.status == X280_STATUS_OK && out_fv.token_id < kV && out_fv.prob > 0.0f);
    }

    // -------------------------------------------------------------------------
    // Op 6: X280_OP_MAMBA2_STEP numerical parity over 8 recurrent steps
    double mamba2_max_err = 0.0;
    {
        std::mt19937 rng(505);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        constexpr uint32_t kHeads = 8u, kP = 16u, kN = 32u, kGroups = 2u;
        std::vector<float>  state_sim(kHeads * kP * kN, 0.0f);
        std::vector<double> state_ref(kHeads * kP * kN, 0.0);
        std::vector<float>  a_v(kHeads), d_v(kHeads);
        for (uint32_t h = 0u; h < kHeads; ++h) {
            a_v[h] = -0.5f - 0.1f * static_cast<float>(h);
            d_v[h] = 0.25f * ud(rng);
        }

        for (uint32_t step = 0u; step < 8u; ++step) {
            std::vector<float> x(kHeads * kP), y_sim(kHeads * kP, 0.0f), dt(kHeads);
            std::vector<float> B(kGroups * kN), C(kGroups * kN);
            for (float &v : x)  v = ud(rng);
            for (float &v : dt) v = 0.05f + 0.15f * std::fabs(ud(rng));
            for (float &v : B)  v = ud(rng);
            for (float &v : C)  v = ud(rng);

            X280Mamba2Params mp{};
            mp.state_addr = reinterpret_cast<uint64_t>(state_sim.data());
            mp.x_addr     = reinterpret_cast<uint64_t>(x.data());
            mp.y_addr     = reinterpret_cast<uint64_t>(y_sim.data());
            mp.dt_addr    = reinterpret_cast<uint64_t>(dt.data());
            mp.a_addr     = reinterpret_cast<uint64_t>(a_v.data());
            mp.b_addr     = reinterpret_cast<uint64_t>(B.data());
            mp.c_addr     = reinterpret_cast<uint64_t>(C.data());
            mp.d_addr     = reinterpret_cast<uint64_t>(d_v.data());
            mp.n_heads    = kHeads;
            mp.head_dim   = kP;
            mp.d_state    = kN;
            mp.n_groups   = kGroups;

            X280CmdDesc dm{};
            dm.op_kind  = X280_OP_MAMBA2_STEP;
            dm.aux_addr = reinterpret_cast<uint64_t>(&mp);
            auto cm = cluster.dispatch_sync(2u, 3u, dm);
            assert(cm.status == X280_STATUS_OK && cm.result0 == kHeads * kP && cm.result1 == kN);

            // Independent double-precision reference.
            for (uint32_t h = 0u; h < kHeads; ++h) {
                const double decay = std::exp(static_cast<double>(dt[h]) * static_cast<double>(a_v[h]));
                const uint32_t g = h / (kHeads / kGroups);
                for (uint32_t p = 0u; p < kP; ++p) {
                    const double xv = x[h * kP + p];
                    double acc = 0.0;
                    for (uint32_t n = 0u; n < kN; ++n) {
                        const size_t idx = (static_cast<size_t>(h) * kP + p) * kN + n;
                        const double h_new = decay * state_ref[idx] +
                                             static_cast<double>(dt[h]) * static_cast<double>(B[g * kN + n]) * xv;
                        state_ref[idx] = h_new;
                        mamba2_max_err = std::max(mamba2_max_err, std::fabs(state_sim[idx] - h_new));
                        acc += static_cast<double>(C[g * kN + n]) * h_new;
                    }
                    const double y_ref = acc + static_cast<double>(d_v[h]) * xv;
                    mamba2_max_err = std::max(mamba2_max_err, std::fabs(y_sim[h * kP + p] - y_ref));
                }
            }
        }
        assert(mamba2_max_err < 1e-5);
    }

    // -------------------------------------------------------------------------
    // Op 7: X280_OP_GDN_STEP numerical parity over 8 recurrent steps
    double gdn_max_err = 0.0;
    {
        std::mt19937 rng(606);
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
        constexpr uint32_t kHeads = 4u, kDk = 24u, kDv = 32u;
        std::vector<float>  S_sim(kHeads * kDk * kDv, 0.0f);
        std::vector<double> S_ref(kHeads * kDk * kDv, 0.0);

        for (uint32_t step = 0u; step < 8u; ++step) {
            std::vector<float> q(kHeads * kDk), k(kHeads * kDk), v(kHeads * kDv), o_sim(kHeads * kDv, 0.0f);
            std::vector<float> alpha(kHeads), beta(kHeads);
            for (float &x : q) x = ud(rng);
            for (float &x : k) x = ud(rng);
            for (float &x : v) x = ud(rng);
            for (uint32_t h = 0u; h < kHeads; ++h) {
                alpha[h] = 0.85f + 0.03f * static_cast<float>(h);
                beta[h]  = 0.15f + 0.05f * static_cast<float>(h);
            }

            X280GdnParams gp{};
            gp.state_addr = reinterpret_cast<uint64_t>(S_sim.data());
            gp.q_addr     = reinterpret_cast<uint64_t>(q.data());
            gp.k_addr     = reinterpret_cast<uint64_t>(k.data());
            gp.v_addr     = reinterpret_cast<uint64_t>(v.data());
            gp.o_addr     = reinterpret_cast<uint64_t>(o_sim.data());
            gp.alpha_addr = reinterpret_cast<uint64_t>(alpha.data());
            gp.beta_addr  = reinterpret_cast<uint64_t>(beta.data());
            gp.n_heads    = kHeads;
            gp.d_k        = kDk;
            gp.d_v        = kDv;

            X280CmdDesc dgdn{};
            dgdn.op_kind  = X280_OP_GDN_STEP;
            dgdn.aux_addr = reinterpret_cast<uint64_t>(&gp);
            auto cgdn = cluster.dispatch_sync(3u, 0u, dgdn);
            assert(cgdn.status == X280_STATUS_OK && cgdn.result0 == kHeads * kDv && cgdn.result1 == kDk);

            // Independent double-precision Delta-rule verification:
            // S_t = alpha * S_{t-1} + beta * k_t * (v_t - S_{t-1}^T k_t); o_t = S_t^T q_t
            for (uint32_t h = 0u; h < kHeads; ++h) {
                std::vector<double> pred(kDv, 0.0);
                for (uint32_t i = 0u; i < kDk; ++i) {
                    for (uint32_t j = 0u; j < kDv; ++j) {
                        pred[j] += S_ref[(h * kDk + i) * kDv + j] * k[h * kDk + i];
                    }
                }
                std::vector<double> o_ref(kDv, 0.0);
                for (uint32_t i = 0u; i < kDk; ++i) {
                    for (uint32_t j = 0u; j < kDv; ++j) {
                        const size_t idx = (h * kDk + i) * kDv + j;
                        const double s_new = static_cast<double>(alpha[h]) * S_ref[idx] +
                                             static_cast<double>(beta[h]) * static_cast<double>(k[h * kDk + i]) *
                                             (static_cast<double>(v[h * kDv + j]) - pred[j]);
                        S_ref[idx] = s_new;
                        gdn_max_err = std::max(gdn_max_err, std::fabs(S_sim[idx] - s_new));
                        o_ref[j] += s_new * q[h * kDk + i];
                    }
                }
                for (uint32_t j = 0u; j < kDv; ++j) {
                    gdn_max_err = std::max(gdn_max_err, std::fabs(o_sim[h * kDv + j] - o_ref[j]));
                }
            }
        }
        assert(gdn_max_err < 1e-5);
    }

    // -------------------------------------------------------------------------
    // Op 8: X280_OP_SHORTCONV_STEP causality test over 16-token sequence (< 1e-6!)
    double shortconv_max_err = 0.0;
    {
        std::mt19937 rng(707);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        constexpr uint32_t kT = 16u;
        constexpr uint32_t kD = 256u;

        std::vector<float> seq_x(kT * kD);
        std::vector<float> weight(4u * kD);
        std::vector<float> bias(kD);
        for (float &v : seq_x)  v = nd(rng);
        for (float &v : weight) v = 0.3f * nd(rng);
        for (float &v : bias)   v = 0.1f * nd(rng);

        for (uint32_t apply_silu : {0u, 1u}) {
            std::vector<float> state(3u * kD, 0.0f);
            std::vector<float> seq_y_sim(kT * kD, 0.0f);

            for (uint32_t t = 0u; t < kT; ++t) {
                X280ShortConvParams sp{};
                sp.state_addr  = reinterpret_cast<uint64_t>(state.data());
                sp.weight_addr = reinterpret_cast<uint64_t>(weight.data());
                sp.bias_addr   = reinterpret_cast<uint64_t>(bias.data());
                sp.x_addr      = reinterpret_cast<uint64_t>(seq_x.data() + static_cast<size_t>(t) * kD);
                sp.y_addr      = reinterpret_cast<uint64_t>(seq_y_sim.data() + static_cast<size_t>(t) * kD);
                sp.d_model     = kD;
                sp.kernel_size = X280_SHORTCONV_K;
                sp.apply_silu  = apply_silu;

                X280CmdDesc dsc{};
                dsc.op_kind  = X280_OP_SHORTCONV_STEP;
                dsc.aux_addr = reinterpret_cast<uint64_t>(&sp);
                auto csc = cluster.dispatch_sync(3u, 1u, dsc);
                assert(csc.status == X280_STATUS_OK && csc.result0 == kD && csc.result1 == 4u);
            }

            // Naive offline causal 1D convolution over the full 16-token sequence.
            for (uint32_t t = 0u; t < kT; ++t) {
                for (uint32_t c = 0u; c < kD; ++c) {
                    double acc = bias[c];
                    for (uint32_t tap = 0u; tap < 4u; ++tap) {
                        const int32_t src_t = static_cast<int32_t>(t) - static_cast<int32_t>(3u - tap);
                        if (src_t >= 0) {
                            acc += static_cast<double>(weight[tap * kD + c]) *
                                   static_cast<double>(seq_x[static_cast<size_t>(src_t) * kD + c]);
                        }
                    }
                    if (apply_silu != 0u) {
                        acc = acc / (1.0 + std::exp(-acc));
                    }
                    const double err = std::fabs(static_cast<double>(seq_y_sim[t * kD + c]) - acc);
                    shortconv_max_err = std::max(shortconv_max_err, err);
                }
            }
        }
        assert(shortconv_max_err < 1e-6);
    }

    // -------------------------------------------------------------------------
    // Op 9: X280_OP_KV_FLUSH_ASYNC (8 tokens x HD=512 -> 8 * 288 = 2304 B kKvFp4 rows)
    double kv_cos_min = 1.0;
    {
        std::mt19937 rng(808);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        constexpr uint32_t kToks = X280_KV_FLUSH_GROUP_TOKS;
        constexpr uint32_t kHD   = 512u;
        constexpr uint32_t kRowB = X280_KV_FP4_ROW512_BYTES;

        std::vector<float>   kv_in(kToks * kHD, 0.0f);
        std::vector<uint8_t> kv_packed(kToks * kRowB, 0xCCu);
        for (uint32_t t = 0u; t < kToks; ++t) {
            if (t == 0u) {
                // Token 0: exact representable E2M1 grid with scale 1.0 (zero quantization error!)
                for (uint32_t i = 0u; i < kHD; ++i) {
                    kv_in[t * kHD + i] = detail::kE2m1Signed[i & 15u];
                }
            } else if (t == 1u) {
                // Token 1: exact all-zero row edge case
                std::fill(kv_in.begin() + t * kHD, kv_in.begin() + (t + 1u) * kHD, 0.0f);
            } else {
                for (uint32_t i = 0u; i < kHD; ++i) kv_in[t * kHD + i] = nd(rng);
            }
        }

        X280CmdDesc dkv{};
        dkv.op_kind  = X280_OP_KV_FLUSH_ASYNC;
        dkv.flags    = X280_CMD_FLAG_ASYNC | X280_CMD_FLAG_FENCE_AFTER;
        dkv.src_addr = reinterpret_cast<uint64_t>(kv_in.data());
        dkv.dst_addr = reinterpret_cast<uint64_t>(kv_packed.data());
        dkv.arg0     = kToks;
        dkv.arg1     = kHD;
        auto ckv = cluster.dispatch_sync(3u, 2u, dkv);
        assert(ckv.status == X280_STATUS_OK && ckv.result0 == kToks && ckv.result1 == kToks * kRowB);

        // Verify token 0 exact lossless E2M1 round-trip.
        std::vector<float> deq(kHD, 0.0f);
        kv_fp4_dequant_row_ref(kv_packed.data(), deq.data(), kHD);
        for (uint32_t i = 0u; i < kHD; ++i) {
            assert(std::fabs(deq[i] - kv_in[i]) < 1e-6f);
        }
        // Verify token 1 all-zero row produces all-zero packed bytes & scales.
        for (uint32_t b = 0u; b < kRowB; ++b) {
            assert(kv_packed[kRowB + b] == 0u);
        }
        // Verify tokens 2..7 Gaussian KV cosine similarity > 0.985.
        for (uint32_t t = 2u; t < kToks; ++t) {
            kv_fp4_dequant_row_ref(kv_packed.data() + t * kRowB, deq.data(), kHD);
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (uint32_t i = 0u; i < kHD; ++i) {
                const double a = kv_in[t * kHD + i];
                const double b = deq[i];
                dot += a * b;
                na  += a * a;
                nb  += b * b;
            }
            const double cos_sim = dot / std::sqrt(na * nb);
            kv_cos_min = std::min(kv_cos_min, cos_sim);
            assert(cos_sim > 0.985);
        }
    }

    // Verify unsupported opcode error handling + NOP.
    {
        X280CmdDesc dnop{};
        dnop.op_kind = X280_OP_NOP;
        assert(cluster.dispatch_sync(3u, 3u, dnop).status == X280_STATUS_OK);

        X280CmdDesc dbad{};
        dbad.op_kind = 999u;
        assert(cluster.dispatch_sync(3u, 3u, dbad).status == X280_STATUS_ERR_UNSUPPORTED_OP);
    }

    // Clean shutdown across all 16 cores and verify X280_CORE_PARKED state.
    cluster.stop();
    for (uint32_t chip = 0u; chip < X280_CHIPS_PER_QB2; ++chip) {
        for (uint32_t core = 0u; core < X280_CORES_PER_CHIP; ++core) {
            assert(cluster.mailbox(chip, core).hdr.core_state == X280_CORE_PARKED);
        }
    }

    std::printf("[PASS] X280SimCluster 16-core dispatch (ALL 9 opcodes + NOP/SHUTDOWN): "
                "Mamba2_err=%.2e | GDN_err=%.2e | ShortConv4_16tok_err=%.2e | "
                "Sinkhorn_sum_err=%.2e | KvFp4_8tok_cos=%.5f\n",
                mamba2_max_err, gdn_max_err, shortconv_max_err, sinkhorn_max_err, kv_cos_min);
}

} // namespace

int main() {
    test_abi_layouts_and_constants();
    test_q2_queue_stress();
    test_power_manager_transitions();
    test_sim_cluster_all_opcodes_and_parity();
    std::printf("ALL X280 CO-PROCESSOR PLANE TESTS PASSED\n");
    return 0;
}
