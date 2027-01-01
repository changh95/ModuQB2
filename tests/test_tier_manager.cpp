// SPDX-License-Identifier: Apache-2.0
// ModuQB2 unit tests for engine/host/tier_manager.h and engine/host/thermal_pacer.h:
//   - LfuExpertTracker: Zipf convergence, prefill seeding, anti-thrash hysteresis, decay renorm
//   - StreamPlanner: QuietBox 2 analytic break-even (CpuLane vs PciePull vs AsyncSwap)
//   - NvmeColdArchive: 4K-aligned O_DIRECT + pread fallback + multi-thread bit-exact parity
//   - ThermalPacer: Live QuietBox 2 read-only sysfs probe + mock ramp/ARC-cliff/abort checks
#include "thermal_pacer.h"
#include "tier_manager.h"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace moduqb2;

namespace {

struct ScopedFileCleanup {
    std::string path;
    ~ScopedFileCleanup() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
};

void write_text_file(const std::filesystem::path &p, const std::string &content) {
    std::ofstream ofs(p, std::ios::trunc);
    assert(ofs.good());
    ofs << content << "\n";
    ofs.flush();
    assert(ofs.good());
}

void test_lfu_zipf_convergence() {
    constexpr uint32_t kLayers       = 40u;
    constexpr uint32_t kExpPerLayer  = 384u;
    constexpr uint32_t kTotalExperts = kLayers * kExpPerLayer; // 15,360
    constexpr uint32_t kResPerLayer  = 64u;
    constexpr uint32_t kTotalRes     = kLayers * kResPerLayer; // 2,560

    LfuExpertTracker tracker(kTotalExperts, 0.93f, 32u);

    // Build per-layer Zipf distribution (rank 0 is hottest, rank 383 is coldest).
    std::vector<double> cdf(kExpPerLayer, 0.0);
    double sum = 0.0;
    for (uint32_t r = 0u; r < kExpPerLayer; ++r) {
        sum += 1.0 / std::pow(static_cast<double>(r + 1u), 1.15);
        cdf[r] = sum;
    }
    for (double &v : cdf) v /= sum;

    // Start from worst-case cold residency: only ranks [320..383] are resident in each layer.
    std::vector<uint8_t> is_resident(kTotalExperts, 0u);
    for (uint32_t l = 0u; l < kLayers; ++l) {
        for (uint32_t r = kExpPerLayer - kResPerLayer; r < kExpPerLayer; ++r) {
            is_resident[l * kExpPerLayer + r] = 1u;
        }
    }

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    auto sample_rank = [&]() -> uint32_t {
        const double u = u01(rng);
        auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        uint32_t r = static_cast<uint32_t>(std::distance(cdf.begin(), it));
        return (r < kExpPerLayer) ? r : (kExpPerLayer - 1u);
    };

    uint64_t init_hits = 0u, init_total = 0u;
    uint64_t final_hits = 0u, final_total = 0u;
    uint64_t total_swaps_applied = 0u;

    constexpr uint32_t kSteps = 600u;
    for (uint32_t s = 0u; s < kSteps; ++s) {
        for (uint32_t l = 0u; l < kLayers; ++l) {
            for (uint32_t k = 0u; k < 6u; ++k) {
                const uint32_t gid = l * kExpPerLayer + sample_rank();
                if (s < 16u) {
                    init_total++;
                    init_hits += is_resident[gid];
                } else if (s >= kSteps - 100u) {
                    final_total++;
                    final_hits += is_resident[gid];
                }
                tracker.record_hit(gid);
            }
        }
        tracker.step();

        if (((s + 1u) % 16u) == 0u) {
            auto swaps = tracker.propose_swaps(is_resident, 128u, 1.5f, 2.0f);
            for (size_t i = 0u; i < swaps.size(); ++i) {
                const auto &sw = swaps[i];
                assert(is_resident[sw.promote_gid] == 0u);
                assert(is_resident[sw.evict_gid] == 1u);
                assert(sw.promote_score > 1.5f * sw.evict_score + 2.0f);
                assert(sw.net_gain > 0.0f);
                if (i > 0u) {
                    assert(swaps[i - 1u].net_gain >= sw.net_gain);
                }
            }
            LfuExpertTracker::apply_swaps(is_resident, swaps);
            total_swaps_applied += swaps.size();
        }
    }

    const double init_rate  = static_cast<double>(init_hits) / static_cast<double>(init_total);
    const double final_rate = static_cast<double>(final_hits) / static_cast<double>(final_total);

    // Count how many resident experts remain invariant at exactly kTotalRes.
    uint32_t res_count = 0u;
    for (uint8_t b : is_resident) res_count += (b != 0u);
    assert(res_count == kTotalRes);
    assert(init_rate < 0.10);
    assert(final_rate > 0.72);

    // Verify lazy-epoch renormalization across >7000 steps preserves ordering cleanly.
    const uint32_t hot_gid = 0u;
    const uint32_t cold_gid = kTotalExperts - 1u;
    tracker.step(7000u);
    tracker.record_hit(hot_gid, 10.0f);
    tracker.record_hit(cold_gid, 1.0f);
    assert(tracker.score(hot_gid) > tracker.score(cold_gid));
    assert(tracker.log_score(hot_gid) > tracker.log_score(cold_gid));

    std::printf("[PASS] LfuExpertTracker Zipf(15360E): hit_rate %.1f%% -> %.1f%% | swaps=%llu\n",
                init_rate * 100.0, final_rate * 100.0,
                static_cast<unsigned long long>(total_swaps_applied));
}

void test_lfu_prefill_seed_and_hysteresis() {
    // 1. Prefill histogram seeding
    {
        constexpr uint32_t kN = 15360u;
        constexpr uint32_t kHot = 64u;
        LfuExpertTracker tracker(kN, 0.93f, 32u);
        std::vector<uint32_t> counts(kN, 0u);
        for (uint32_t i = 0u; i < kHot; ++i) {
            counts[i] = 200u - 2u * i; // 200 down to 74
        }
        // Initially resident = last 64 cold experts (count = 0)
        std::vector<uint8_t> is_resident(kN, 0u);
        for (uint32_t i = kN - kHot; i < kN; ++i) is_resident[i] = 1u;

        tracker.seed_from_prefill(counts.data(), kN, 1.5f);
        auto swaps = tracker.propose_swaps(is_resident, kHot, 1.5f, 2.0f);
        assert(swaps.size() == kHot);
        for (uint32_t i = 0u; i < kHot; ++i) {
            assert(swaps[i].promote_gid == i);
            assert(swaps[i].evict_gid >= kN - kHot);
            if (i > 0u) assert(swaps[i - 1u].net_gain > swaps[i].net_gain);
        }
        std::printf("[PASS] LfuExpertTracker prefill seeding: %zu/%u top experts promoted in exact rank order\n",
                    swaps.size(), kHot);
    }

    // 2. Anti-thrash hysteresis: zero ping-pong swaps on noisy equal frequencies
    {
        constexpr uint32_t kN = 1024u;
        LfuExpertTracker tracker(kN, 0.93f, 32u);
        std::vector<uint8_t> is_resident(kN, 0u);
        for (uint32_t i = 0u; i < kN / 2u; ++i) is_resident[i] = 1u;

        std::mt19937 rng(777);
        std::uniform_int_distribution<int> noise(0, 2); // 10..12 hits each -> max_cold=12 <= 1.5*10 + 2 = 17

        uint64_t spurious_swaps = 0u;
        for (uint32_t round = 0u; round < 20u; ++round) {
            for (uint32_t gid = 0u; gid < kN; ++gid) {
                const int hits = 10 + noise(rng);
                for (int h = 0; h < hits; ++h) tracker.record_hit(gid);
            }
            tracker.step(32u); // trigger periodic decay every round
            auto swaps = tracker.propose_swaps(is_resident, 64u, 1.5f, 2.0f);
            spurious_swaps += swaps.size();
        }
        assert(spurious_swaps == 0u);

        // Verify additive bias floor blocks 1-2 stray cold hits against 0-score resident,
        // while 3 hits (> bias 2.0) triggers exactly 1 swap.
        LfuExpertTracker bias_trk(16u, 0.93f, 32u);
        std::vector<uint8_t> res(16u, 0u);
        res[0] = 1u;
        bias_trk.record_hit(1u);
        bias_trk.record_hit(1u);
        assert(bias_trk.propose_swaps(res, 4u, 1.5f, 2.0f).empty());
        bias_trk.record_hit(1u); // score == 3.0 > 1.5*0 + 2.0
        auto sw = bias_trk.propose_swaps(res, 4u, 1.5f, 2.0f);
        assert(sw.size() == 1u && sw[0].promote_gid == 1u && sw[0].evict_gid == 0u);

        std::printf("[PASS] LfuExpertTracker anti-thrash hysteresis: %llu swaps across 20 noisy equal-freq rounds\n",
                    static_cast<unsigned long long>(spurious_swaps));
    }
}

void test_stream_planner() {
    StreamPlanner planner;
    const auto &cfg = planner.config();
    assert(std::fabs(cfg.pcie_agg_gb_s - 28.65) < 1e-9);
    assert(std::fabs(cfg.cpu_lane_gb_s - 36.0) < 1e-9);
    assert(std::fabs(cfg.gddr6_agg_gb_s - 1800.0) < 1e-9);
    assert(std::fabs(cfg.per_swap_overhead_ms - 0.55) < 1e-9);

    // Representative ~35.4M-param expert: ~10 MB DDR5 (CPU quant), ~11 MB GDDR6 (4-chip packed BFP2_b).
    constexpr size_t kCpuBytes = 10'000'000u;
    constexpr size_t kDevBytes = 11'000'000u;

    const double be_toks  = planner.break_even_toks(kCpuBytes, kDevBytes);
    const double be_reuse = planner.swap_break_even_reuse(kDevBytes);
    assert(be_toks > 1.0 && be_toks < 16.0);
    assert(be_reuse > 2.0 && be_reuse < 4.0);

    // Case 1: T = 1 decode, small misses (1..3) -> strictly CpuLane!
    for (uint32_t m = 1u; m <= 3u; ++m) {
        auto p = planner.plan(m, 1.0, kCpuBytes, kDevBytes);
        assert(p.primary_target == ExecTarget::CpuLane);
        assert(p.n_cpu_lane == m && p.n_pcie_pull == 0u && p.n_async_swap == 0u);
        assert(p.est_makespan_ms < p.est_dev_only_ms);
    }

    // Case 2: T = 1 decode, 6 missed experts -> concurrent split (CpuLane + PciePull) beats both solo baselines!
    {
        auto p = planner.plan(6u, 1.0, kCpuBytes, kDevBytes);
        assert(p.n_cpu_lane + p.n_pcie_pull + p.n_async_swap == 6u);
        assert(p.n_cpu_lane > 0u && p.n_pcie_pull > 0u);
        assert(p.est_makespan_ms < p.est_cpu_only_ms);
        assert(p.est_makespan_ms < p.est_dev_only_ms);
    }

    // Case 3: Large batch T = 16 (single miss & wide prefill misses) -> chooses PciePull!
    {
        auto p1 = planner.plan(1u, 16.0, kCpuBytes, kDevBytes);
        assert(p1.primary_target == ExecTarget::PciePull);
        assert(p1.n_pcie_pull == 1u && p1.n_cpu_lane == 0u);
        assert(p1.est_makespan_ms < p1.est_cpu_only_ms);

        auto p32 = planner.plan(32u, 16.0, kCpuBytes, kDevBytes);
        assert(p32.primary_target == ExecTarget::PciePull);
        assert(p32.n_pcie_pull > p32.n_cpu_lane);
        assert(p32.n_cpu_lane + p32.n_pcie_pull == 32u);
        assert(p32.est_makespan_ms < p32.est_cpu_only_ms);
        assert(p32.est_makespan_ms < p32.est_dev_only_ms);
    }

    // Case 4: Large batch T = 16 with recurring hot misses (expected_reuse = 6.0) -> chooses AsyncSwap!
    {
        auto ps = planner.plan(2u, 16.0, kCpuBytes, kDevBytes, 6.0);
        assert(ps.primary_target == ExecTarget::AsyncSwap);
        assert(ps.n_async_swap == 2u);
        assert(ps.est_amortized_ms < ps.est_cpu_only_ms);
        assert(ps.est_amortized_ms < ps.est_dev_only_ms);
    }

    // Case 5: Zero misses edge case
    {
        auto p0 = planner.plan(0u, 1.0, kCpuBytes, kDevBytes);
        assert(p0.n_missed_total == 0u && p0.est_makespan_ms == 0.0);
    }

    auto p_t1  = planner.plan(2u, 1.0, kCpuBytes, kDevBytes);
    auto p_t16 = planner.plan(16u, 16.0, kCpuBytes, kDevBytes);
    auto p_swp = planner.plan(2u, 16.0, kCpuBytes, kDevBytes, 6.0);
    std::printf("[PASS] StreamPlanner break-even=%.2f tok (swap reuse=%.2fx) | "
                "T=1(2m)->%s(cpu=%u,pull=%u,%.2fms) | "
                "T=16(16m)->%s(cpu=%u,pull=%u,%.2fms) | "
                "T=16(2m,R=6)->%s(swap=%u,amort=%.2fms)\n",
                be_toks, be_reuse,
                exec_target_name(p_t1.primary_target), p_t1.n_cpu_lane, p_t1.n_pcie_pull, p_t1.est_makespan_ms,
                exec_target_name(p_t16.primary_target), p_t16.n_cpu_lane, p_t16.n_pcie_pull, p_t16.est_makespan_ms,
                exec_target_name(p_swp.primary_target), p_swp.n_async_swap, p_swp.est_amortized_ms);
}

void test_nvme_cold_archive() {
    const std::string archive_path = "/tmp/moduqb2_nvme_test.bin";
    ScopedFileCleanup cleanup{archive_path};

    constexpr uint32_t kNumBlobs = 12u;
    std::vector<uint32_t> gids(kNumBlobs);
    std::vector<std::vector<uint8_t>> expected(kNumBlobs);

    // Mix of 4K-aligned sizes (64 KiB, 128 KiB, 256 KiB) and unaligned sizes (13,337 B, 100,003 B).
    for (uint32_t i = 0u; i < kNumBlobs; ++i) {
        gids[i] = 1000u + i * 37u;
        const size_t sz = (i % 3u == 0u) ? (64u * 1024u)
                        : (i % 3u == 1u) ? (256u * 1024u)
                                         : (100003u + i * 17u);
        expected[i].resize(sz);
        uint64_t state = 0x9E3779B97F4A7C15ull ^ (uint64_t(gids[i]) << 17);
        for (size_t b = 0u; b < sz; ++b) {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            expected[i][b] = static_cast<uint8_t>((state * 0x2545F4914F6CDD1Dull) >> 56);
        }
    }

    uint64_t direct_reads = 0u;
    uint64_t fallback_reads = 0u;
    bool used_direct = false;

    // 1. Write archive (O_DIRECT preferred), verify immediate aligned + unaligned + concurrent reads.
    {
        NvmeColdArchive arc;
        assert(arc.open(archive_path, /*create_truncate=*/true, /*prefer_direct=*/true));
        used_direct = arc.using_direct_io();

        for (uint32_t i = 0u; i < kNumBlobs; ++i) {
            if ((expected[i].size() % NvmeColdArchive::kBlockAlign) == 0u) {
                AlignedBuffer src(expected[i].size());
                std::memcpy(src.data(), expected[i].data(), expected[i].size());
                assert(arc.write_expert(gids[i], src.data(), src.size()));
            } else {
                assert(arc.write_expert(gids[i], expected[i].data(), expected[i].size()));
            }
            assert(arc.has_expert(gids[i]));
            assert(arc.expert_bytes(gids[i]) == expected[i].size());
            assert((arc.expert_offset(gids[i]) % NvmeColdArchive::kBlockAlign) == 0u);
        }

        // Single-threaded 4K-aligned read-back
        for (uint32_t i = 0u; i < kNumBlobs; ++i) {
            AlignedBuffer dst(expected[i].size());
            assert(arc.read_expert(gids[i], dst.data(), expected[i].size()));
            assert(std::memcmp(dst.data(), expected[i].data(), expected[i].size()) == 0);
        }

        // Concurrent 8-thread read-back stress test
        std::atomic<bool> ok{true};
        std::vector<std::thread> threads;
        for (uint32_t t = 0u; t < 8u; ++t) {
            threads.emplace_back([&, t]() {
                for (uint32_t iter = 0u; iter < 4u; ++iter) {
                    for (uint32_t i = 0u; i < kNumBlobs; ++i) {
                        const uint32_t idx = (i + t) % kNumBlobs;
                        AlignedBuffer dst(expected[idx].size());
                        if (!arc.read_expert(gids[idx], dst.data(), expected[idx].size()) ||
                            std::memcmp(dst.data(), expected[idx].data(), expected[idx].size()) != 0) {
                            ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            });
        }
        for (auto &th : threads) th.join();
        assert(ok.load());

        // Missing gid & wrong size must fail cleanly
        AlignedBuffer tiny(4096u);
        assert(!arc.read_expert(999999u, tiny.data(), 4096u));
        assert(!arc.read_expert(gids[0], tiny.data(), 4096u));

        direct_reads = arc.direct_read_count();
        assert(arc.flush());
        arc.close();
    }

    // 2. Reopen read-only with O_DIRECT and verify persisted index + bit-exact parity.
    {
        NvmeColdArchive ro;
        assert(ro.open_readonly(archive_path, /*prefer_direct=*/true));
        assert(ro.num_experts() == kNumBlobs);
        for (uint32_t i = 0u; i < kNumBlobs; ++i) {
            AlignedBuffer dst(expected[i].size());
            assert(ro.read_expert(gids[i], dst.data(), expected[i].size()));
            assert(std::memcmp(dst.data(), expected[i].data(), expected[i].size()) == 0);
        }
        if (used_direct) {
            assert(ro.direct_read_count() == kNumBlobs);
        }
        direct_reads += ro.direct_read_count();
        ro.close();
    }

    // 3. Reopen read-only with prefer_direct=false to explicitly exercise pread + POSIX_FADV_DONTNEED fallback.
    {
        NvmeColdArchive fb;
        assert(fb.open_readonly(archive_path, /*prefer_direct=*/false));
        assert(!fb.using_direct_io());
        assert(fb.num_experts() == kNumBlobs);
        for (uint32_t i = 0u; i < kNumBlobs; ++i) {
            std::vector<uint8_t> dst(expected[i].size(), 0u); // intentionally unaligned heap buffer
            assert(fb.read_expert(gids[i], dst.data(), dst.size()));
            assert(std::memcmp(dst.data(), expected[i].data(), dst.size()) == 0);
        }
        fallback_reads = fb.fallback_read_count();
        assert(fallback_reads == kNumBlobs);
        fb.close();
    }

    std::printf("[PASS] NvmeColdArchive(/tmp/moduqb2_nvme_test.bin): %u blobs bit-exact | "
                "O_DIRECT=%s (direct_reads=%llu, pread_fadv_reads=%llu) | 8-thread concurrent parity OK\n",
                kNumBlobs, used_direct ? "ON" : "FALLBACK",
                static_cast<unsigned long long>(direct_reads),
                static_cast<unsigned long long>(fallback_reads));
}

void test_thermal_pacer_live_and_synthetic() {
    // 1. Live QuietBox 2 read-only sysfs probe (NEVER opens device nodes!)
    {
        ThermalPacer pacer;
        const ThermalSnapshot snap = pacer.sample();
        const PaceAction act = pacer.pace_prefill_chunk(74.0, 80.0, 2000u);

        assert(snap.num_chips == 4u);
        assert(snap.max_temp_c > 0.0 && snap.max_temp_c < 85.0);
        assert(snap.min_aiclk_mhz > 0.0);
        assert(snap.median_aiclk_mhz >= snap.min_aiclk_mhz);
        assert(snap.total_power_w > 0.0);
        assert(act.should_abort == false);

        std::printf("[PASS] ThermalPacer LIVE sysfs probe: chips=%u | max_temp=%.2f C | "
                    "aiclk min/med=%.0f/%.0f MHz | total_power=%.1f W | any_trip=%d | "
                    "pace={pause_ms=%u, scale=%.2f, abort=%d}\n",
                    snap.num_chips, snap.max_temp_c,
                    snap.min_aiclk_mhz, snap.median_aiclk_mhz,
                    snap.total_power_w, snap.any_trip ? 1 : 0,
                    act.pause_ms, act.recommended_chunk_scale, act.should_abort ? 1 : 0);
    }

    // 2. Deterministic thermal ramp, ARC 1/3 cliff early backoff, and 85 C / new-trip abort checks
    {
        namespace fs = std::filesystem;
        const fs::path root = "/tmp/moduqb2_mock_sysfs";
        ScopedFileCleanup cleanup{root.string()};
        std::error_code ec;
        fs::remove_all(root, ec);

        const fs::path hwmon_root = root / "hwmon";
        const fs::path tt_root    = root / "tenstorrent";
        const fs::path pci_root   = root / "pci";
        fs::create_directories(hwmon_root);
        fs::create_directories(tt_root);
        fs::create_directories(pci_root);

        for (uint32_t i = 0u; i < 4u; ++i) {
            const fs::path pci_dev = pci_root / ("0000:0" + std::to_string(i + 1u) + ":00.0");
            const fs::path hdir    = hwmon_root / ("hwmon" + std::to_string(i + 1u));
            const fs::path tdir    = tt_root / ("tenstorrent!" + std::to_string(i));
            fs::create_directories(pci_dev);
            fs::create_directories(hdir);
            fs::create_directories(tdir);
            fs::create_symlink(pci_dev, hdir / "device");
            fs::create_symlink(pci_dev, tdir / "device");

            write_text_file(hdir / "name", "blackhole");
            write_text_file(hdir / "temp1_input", "50000");
            write_text_file(hdir / "power1_input", "40000000");
            write_text_file(tdir / "tt_aiclk", "1350");
            write_text_file(tdir / "tt_therm_trip_count", "0");
        }
        // Add a non-blackhole hwmon to verify filtering
        const fs::path k10 = hwmon_root / "hwmon0";
        fs::create_directories(k10);
        write_text_file(k10 / "name", "k10temp");
        write_text_file(k10 / "temp1_input", "99000");

        ThermalPacer mock(hwmon_root.string(), tt_root.string(), 85.0);
        assert(mock.num_chips() == 4u);

        // Cool baseline from mock sysfs (ignores k10temp's 99 C!)
        const auto s0 = mock.sample();
        assert(std::fabs(s0.max_temp_c - 50.0) < 1e-6);
        assert(std::fabs(s0.min_aiclk_mhz - 1350.0) < 1e-6);
        assert(std::fabs(s0.total_power_w - 160.0) < 1e-6);
        assert(!s0.any_trip);

        // Deterministic steady ramp trajectory via evaluate_sample (realistic 5 s chunks)
        auto a_cool = mock.evaluate_sample(ThermalSnapshot{66.0, 1350.0, 1350.0, 260.0, false, 4u}, false, 5.0);
        assert(a_cool.pause_ms == 0u && a_cool.recommended_chunk_scale == 1.0 && !a_cool.should_abort);

        // Cool idle P-state drop (1350 -> 800 MHz at 50 C) must NOT false-throttle
        auto a_idle = mock.evaluate_sample(ThermalSnapshot{50.0, 800.0, 800.0, 65.0, false, 4u}, false, 1.0);
        assert(a_idle.pause_ms == 0u && a_idle.recommended_chunk_scale == 1.0 && !a_idle.should_abort);

        mock.reset_history();
        (void)mock.evaluate_sample(ThermalSnapshot{73.0, 1350.0, 1350.0, 300.0, false, 4u}, false, 0.0);
        auto a_soft = mock.evaluate_sample(ThermalSnapshot{77.0, 1350.0, 1350.0, 320.0, false, 4u}, false, 10.0);
        assert(a_soft.pause_ms > 0u && a_soft.pause_ms < 1000u);
        assert(a_soft.recommended_chunk_scale > 0.50 && a_soft.recommended_chunk_scale < 1.0);
        assert(!a_soft.should_abort);

        auto a_hard = mock.evaluate_sample(ThermalSnapshot{81.0, 1200.0, 1275.0, 340.0, false, 4u}, false, 10.0);
        assert(a_hard.pause_ms >= 1000u && a_hard.pause_ms <= 2000u);
        assert(a_hard.pause_ms > a_soft.pause_ms);
        assert(a_hard.recommended_chunk_scale <= 0.50 && a_hard.recommended_chunk_scale >= 0.25);
        assert(a_hard.recommended_chunk_scale < a_soft.recommended_chunk_scale);
        assert(!a_hard.should_abort);

        // Early ARC clock-drop cliff avoidance while temp is warm (72 C) but still < soft_temp_c (74 C)
        mock.reset_history();
        (void)mock.evaluate_sample(ThermalSnapshot{70.0, 1350.0, 1350.0, 300.0, false, 4u}, false, 0.0);
        auto a_cliff = mock.evaluate_sample(ThermalSnapshot{72.0, 1100.0, 1225.0, 300.0, false, 4u}, false, 1.0);
        assert(mock.aiclk_slope_mhz_per_s() <= -200.0);
        assert(a_cliff.pause_ms > 0u && a_cliff.recommended_chunk_scale < 1.0 && !a_cliff.should_abort);

        // Immediate abort at >= 85 C
        auto a_hot = mock.evaluate_sample(ThermalSnapshot{85.0, 1000.0, 1100.0, 350.0, false, 4u}, false, 1.0);
        assert(a_hot.should_abort == true);

        // Live mock sysfs new thermal trip (0 -> 1) triggers immediate abort via pace_prefill_chunk()
        write_text_file(tt_root / "tenstorrent!2" / "tt_therm_trip_count", "1");
        auto a_trip = mock.pace_prefill_chunk(74.0, 80.0, 2000u);
        assert(a_trip.should_abort == true);
        assert(mock.last_snapshot().any_trip == true);

        std::printf("[PASS] ThermalPacer synthetic control law: cool(%ums,%.2fx) | idle800(%ums,%.2fx) -> "
                    "soft77C(%ums,%.2fx) -> hard81C(%ums,%.2fx) | ARC-cliff72C(%ums,%.2fx) | "
                    ">=85C abort=%d | new-trip abort=%d\n",
                    a_cool.pause_ms, a_cool.recommended_chunk_scale,
                    a_idle.pause_ms, a_idle.recommended_chunk_scale,
                    a_soft.pause_ms, a_soft.recommended_chunk_scale,
                    a_hard.pause_ms, a_hard.recommended_chunk_scale,
                    a_cliff.pause_ms, a_cliff.recommended_chunk_scale,
                    a_hot.should_abort ? 1 : 0, a_trip.should_abort ? 1 : 0);
    }
}

} // namespace

int main() {
    test_lfu_zipf_convergence();
    test_lfu_prefill_seed_and_hysteresis();
    test_stream_planner();
    test_nvme_cold_archive();
    test_thermal_pacer_live_and_synthetic();
    std::printf("ALL TIER MANAGER & THERMAL PACER TESTS PASSED\n");
    return 0;
}
