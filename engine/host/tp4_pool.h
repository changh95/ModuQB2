// SPDX-License-Identifier: Apache-2.0
// 4-Chip Persistent Pinned TP=4 Worker Pool + Symmetric Blackhole Accelerator Wrapper + NVMe Binary Cache.
// Drives 4x Blackhole P300c (480 Tensix tiles, 2,400 RISC-V cores, 127.5 GiB GDDR6) via runtime/blackhole/
// in parallel from 4 dedicated host threads pinned to SMT CPUs 12..15 (disjoint from OpenMP cores 0..7).
#pragma once

#include "bh_gsq_abi.h"
#include "bh_gsq_device.h"
#include "bh_gsq_quant.h"
#include "cpu_simd.h"
#include "lossless_verify.h"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace moduqb2 {

static constexpr uint32_t kChips = 4u;

enum class ExpertMode {
    Hybrid,       // HOT BFP2_b (2.50 bpw) + COLD BH-TQ1_75 (1.75 bpw) -> 100% GDDR6 (0 CPU expert lane)
    RcoAsym,      // M5 Asymmetric RCO: HOT (GU=BFP2_b, DN=BFP4_b 19.4dB) + COLD (GU=TQ1_75, DN=TQ1_75) -> 100% GDDR6
    Bfp4Tq1,      // HOT BFP4_b (4.50 bpw) + COLD BH-TQ1_75 (1.75 bpw) -> 100% GDDR6 (0 CPU expert lane)
    Bfp4Offload,  // HOT BFP4_b + WARM BFP2_b + Host CPU/RAM AVX-512 exact GGUF Cold Offload
    Iq3Offload,   // HOT BFP4_b + WARM BH-IQ3 (3.75 bpw, 16.22 dB) + Host CPU/RAM AVX-512 exact GGUF Cold Offload
};

static inline const char *expert_mode_name(ExpertMode m) {
    switch (m) {
        case ExpertMode::Hybrid:      return "hybrid(BFP2+TQ1_75)";
        case ExpertMode::RcoAsym:     return "rco-asym(HOT:GU2/DN4+COLD:TQ1)";
        case ExpertMode::Bfp4Tq1:     return "bfp4-tq1(BFP4+TQ1_75)";
        case ExpertMode::Bfp4Offload: return "bfp4-offload(BFP4+BFP2+CPU)";
        case ExpertMode::Iq3Offload:  return "iq3-offload(BFP4+IQ3+CPU)";
    }
    return "unknown";
}

// -----------------------------------------------------------------------------
// Lock-free 4-chip persistent worker pool (Chip 0 inline on caller, Chips 1..3 pinned to SMT CPUs 13..15)
// Zero std::function overhead via static trampoline; bounded spin + C++20 atomic::wait -> 0% idle CPU!
// -----------------------------------------------------------------------------
class ChipPool4 {
public:
    ChipPool4() {
        for (uint32_t c = 1u; c < kChips; ++c) {
            workers_[c - 1u] = std::thread([this, c]() { worker_loop(c); });
        }
    }

    ~ChipPool4() {
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1u, std::memory_order_acq_rel);
        gen_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    ChipPool4(const ChipPool4 &) = delete;
    ChipPool4 &operator=(const ChipPool4 &) = delete;

    // Run `fn(chip_id)` concurrently on all 4 chips: Chips 1..3 on worker threads, Chip 0 inline on caller!
    template <typename Fn>
    void run(Fn &&fn) {
        using Decayed = std::remove_reference_t<Fn>;
        ctx_ = const_cast<void *>(static_cast<const void *>(&fn));
        tramp_ = [](void *p, uint32_t c) { (*static_cast<Decayed *>(p))(c); };
        err_ = nullptr;
        done_cnt_.store(0u, std::memory_order_relaxed);
        gen_.fetch_add(1u, std::memory_order_acq_rel);
        gen_.notify_all();

        // Execute Chip 0 inline on caller thread (eliminates 1 thread wakeup + cache bounce!)
        try {
            fn(0u);
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu_);
            if (!err_) err_ = std::current_exception();
        }

        while (done_cnt_.load(std::memory_order_acquire) < (kChips - 1u)) {
            _mm_pause();
        }
        tramp_ = nullptr;
        ctx_ = nullptr;
        if (err_) {
            auto e = err_;
            err_ = nullptr;
            std::rethrow_exception(e);
        }
    }

private:
    void worker_loop(uint32_t c) {
        // Pin chip worker c in {1,2,3} to SMT sibling 12 + c (leaves physical cores 0..7 free for OpenMP Zen 5 SIMD!)
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(12u + c, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);

        uint64_t seen = 0;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen) {
                uint32_t spins = 0;
                while ((g = gen_.load(std::memory_order_acquire)) == seen && spins < 40000u) {
                    _mm_pause();
                    ++spins;
                }
                while ((g = gen_.load(std::memory_order_acquire)) == seen) {
                    gen_.wait(seen, std::memory_order_acquire);
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = g;
            try {
                tramp_(ctx_, c);
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu_);
                if (!err_) err_ = std::current_exception();
            }
            done_cnt_.fetch_add(1u, std::memory_order_release);
        }
    }

    std::array<std::thread, kChips - 1u> workers_;
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<uint32_t> done_cnt_{0};
    std::atomic<bool> stop_{false};
    void (*tramp_)(void *, uint32_t) = nullptr;
    void *ctx_ = nullptr;
    std::mutex err_mu_;
    std::exception_ptr err_;
};

// -----------------------------------------------------------------------------
// Expert Residency Descriptor (per global expert ID: 0..15359 main, 15360..15743 DSpark)
// -----------------------------------------------------------------------------
enum class ExpertTier : uint8_t {
    CpuOffload = 0, // Resides in Host RAM (exact GGUF), executed on Zen 5 AVX-512 CPU lane
    Hot = 1,        // Resides in Blackhole GDDR6 HOT pool (run_hot_gu / run_hot_dn)
    Cold = 2,       // Resides in Blackhole GDDR6 COLD/WARM pool (run_cold_gu / run_cold_dn)
};

struct ExpertSlotLoc {
    ExpertTier tier = ExpertTier::CpuOffload;
    uint32_t slot = 0;
};

// Pack 16 rows of FP32 [16][k] into any BH-GSQ format
static inline std::vector<uint8_t> pack_strip_fmt(const float *w16, uint32_t k, uint32_t fmt, bool gsq_opt,
                                                  const BhGsqCodebook *cb = nullptr) {
    switch (fmt) {
        case BH_FMT_BF16:   return bh_gsq::pack_strip_bf16(w16, k);
        case BH_FMT_BFP8:   return bh_gsq::pack_strip_bfp8(w16, k);
        case BH_FMT_BFP4:   return bh_gsq::pack_strip_bfp4(w16, k, gsq_opt);
        case BH_FMT_BFP2:   return bh_gsq::pack_strip_bfp2(w16, k, gsq_opt);
        case BH_FMT_TQ1_75: return bh_gsq::pack_strip_tq1_75(w16, k, gsq_opt);
        case BH_FMT_IQ3:    return bh_gsq::pack_strip_iq3(w16, k, cb ? *cb : bh_gsq::default_iq3_codebook());
        default:            throw std::runtime_error("Unsupported BH format: " + std::to_string(fmt));
    }
}

// -----------------------------------------------------------------------------
// Tp4Accel: Symmetric 4-Chip Blackhole TP=4 Accelerator + Persistent NVMe Cache
// -----------------------------------------------------------------------------
class Tp4Accel {
public:
    static constexpr uint32_t kRunHotGu  = 2046u;
    static constexpr uint32_t kRunHotDn  = 2047u;
    static constexpr uint32_t kRunColdGu = 2044u;
    static constexpr uint32_t kRunColdDn = 2045u;

    // Scratch reserved at top of every GDDR6 channel (8 MiB/ch = [4072 MiB .. 4080 MiB)) for PREFILL_MOE & INDEX_TOPK
    static constexpr uint64_t kPrefillScratchBytes = 8ull * 1024ull * 1024ull;
    static constexpr uint64_t kPrefillScratchBase  = BH_DRAM_CHANNEL_BYTES - kPrefillScratchBytes;

    void open(const uint8_t *fw_bytes, size_t fw_size, uint64_t dense_limit_mib = 152ull) {
        dense_limit_bytes_ = dense_limit_mib * 1024ull * 1024ull;
        iq3_cb_ = bh_gsq::default_iq3_codebook();
        pool_.run([&](uint32_t c) {
            devs_[c] = std::make_unique<bh_gsq::BlackholeDevice>(c);
            devs_[c]->load_firmware(fw_bytes, fw_size);
            devs_[c]->reset_dram_allocator();
            devs_[c]->set_dense_dram_limit(dense_limit_bytes_);
            devs_[c]->upload_iq3_lut(iq3_cb_);
        });
        opened_ = true;
    }

    void close() {
        if (!opened_) return;
        pool_.run([&](uint32_t c) {
            if (devs_[c]) devs_[c]->park();
        });
        for (auto &d : devs_) d.reset();
        opened_ = false;
    }

    ~Tp4Accel() { close(); }

    ChipPool4 &pool() { return pool_; }
    bh_gsq::BlackholeDevice &dev(uint32_t c) { return *devs_[c]; }
    uint32_t alloc_run_id() { return next_run_++; }
    uint32_t dense_runs_used() const { return next_run_; }
    uint64_t dense_limit_bytes() const { return dense_limit_bytes_; }
    const BhGsqCodebook &iq3_codebook() const { return iq3_cb_; }

    uint64_t max_dense_dram_per_ch() const {
        uint64_t m = 0;
        for (uint32_t c = 0; c < kChips; ++c) m = std::max(m, devs_[c]->max_dram_channel_off());
        return m;
    }

    // Upload a per-chip dense matrix (already packed per chip as `chip_strips[4]`) to all 4 chips in parallel.
    // Pass nullptr in `chip_strips[c]` during warm cache reload (only programs L1 run table!).
    uint32_t register_dense(uint32_t out_rows_per_chip, uint32_t k_per_chip, uint32_t fmt,
                            const uint8_t *const chip_strips[4], uint32_t phases_override = 0u) {
        const uint32_t rid = alloc_run_id();
        pool_.run([&](uint32_t c) {
            devs_[c]->upload_matrix_strips(rid, out_rows_per_chip, k_per_chip, fmt,
                                           chip_strips ? chip_strips[c] : nullptr, phases_override);
        });
        return rid;
    }

    // Initialize 2-tier expert pools on all 4 chips within [pool_base, pool_limit).
    // Computes exact slot counts for `hot_fmt` and `cold_fmt` to pack `total_experts` (up to `vram_budget_pct` of pool).
    void init_expert_pools(uint32_t total_experts, uint32_t n_ff_chip, uint32_t n_embd,
                           uint32_t hot_fmt, uint32_t cold_fmt, uint32_t vram_budget_pct,
                           uint32_t &out_n_hot, uint32_t &out_n_cold, bool single_up = false,
                           uint32_t hot_dn_fmt = 0u, uint32_t cold_dn_fmt = 0u) {
        hot_fmt_ = hot_fmt;
        cold_fmt_ = cold_fmt;
        const uint32_t eff_hot_dn = (hot_dn_fmt != 0u) ? hot_dn_fmt : hot_fmt;
        const uint32_t eff_cold_dn = (cold_dn_fmt != 0u) ? cold_dn_fmt : cold_fmt;
        const uint64_t pool_base = (max_dense_dram_per_ch() + 4095ull) & ~4095ull;
        const uint64_t full_avail = (kPrefillScratchBase > pool_base) ? (kPrefillScratchBase - pool_base) : 0ull;
        const uint64_t usable = (full_avail * std::clamp<uint32_t>(vram_budget_pct, 5u, 100u)) / 100ull;
        const uint64_t pool_limit = pool_base + usable;

        // Probe per-slot stride for both formats on chip 0
        auto probe_hot = devs_[0]->init_expert_pool(kRunHotGu, kRunHotDn, n_ff_chip, n_embd, hot_fmt, pool_base, pool_limit, single_up, eff_hot_dn);
        auto probe_cold = devs_[0]->init_expert_pool(kRunColdGu, kRunColdDn, n_ff_chip, n_embd, cold_fmt, pool_base, pool_limit, single_up, eff_cold_dn);
        const uint64_t s_hot = probe_hot.slot_stride;
        const uint64_t s_cold = probe_cold.slot_stride;

        uint32_t n_hot = 0, n_cold = 0;
        if (hot_fmt == cold_fmt && eff_hot_dn == eff_cold_dn) {
            n_hot = std::min<uint32_t>(total_experts, uint32_t(usable / s_hot));
            n_cold = 0;
        } else if (uint64_t(total_experts) * s_hot <= usable) {
            n_hot = total_experts;
            n_cold = 0;
        } else if (uint64_t(total_experts) * s_cold <= usable) {
            // 100% GDDR6 residency! Maximize HOT slots with surplus above all-COLD floor.
            const uint64_t surplus = usable - uint64_t(total_experts) * s_cold;
            n_hot = (s_hot > s_cold) ? std::min<uint32_t>(total_experts, uint32_t(surplus / (s_hot - s_cold))) : 0u;
            n_cold = total_experts - n_hot;
        } else {
            const uint64_t hot_bytes = (usable * 25ull) / 100ull;
            n_hot = std::min<uint32_t>(total_experts, uint32_t(hot_bytes / s_hot));
            const uint64_t rem_bytes = (usable > uint64_t(n_hot) * s_hot + 4096ull) ? (usable - uint64_t(n_hot) * s_hot - 4096ull) : 0ull;
            n_cold = std::min<uint32_t>(total_experts - n_hot, uint32_t(rem_bytes / s_cold));
        }

        const uint64_t hot_end = ((pool_base + uint64_t(n_hot) * s_hot) + 4095ull) & ~4095ull;
        pool_.run([&](uint32_t c) {
            if (n_hot > 0u) {
                hot_pools_[c] = devs_[c]->init_expert_pool(kRunHotGu, kRunHotDn, n_ff_chip, n_embd, hot_fmt, pool_base, hot_end, single_up, eff_hot_dn);
            }
            if (n_cold > 0u) {
                cold_pools_[c] = devs_[c]->init_expert_pool(kRunColdGu, kRunColdDn, n_ff_chip, n_embd, cold_fmt, hot_end, pool_limit, single_up, eff_cold_dn);
            }
        });
        out_n_hot = n_hot;
        out_n_cold = n_cold;
        n_hot_slots_ = n_hot;
        n_cold_slots_ = n_cold;
        hot_pool_base_ = pool_base;
        cold_pool_base_ = hot_end;
        std::fprintf(stderr,
                     "[moduqb2] GDDR6 expert pools: dense=%.1f MiB/ch, budget=%u%% (%.1f MiB/ch) -> "
                     "HOT %u x %s (%.1f KiB/ch) + COLD %u x %s (%.1f KiB/ch) = %u / %u resident (%u CPU offload)\n",
                     double(pool_base) / (1024.0 * 1024.0), vram_budget_pct, double(usable) / (1024.0 * 1024.0),
                     n_hot, bh_gsq::fmt_name(hot_fmt), double(s_hot) / 1024.0,
                     n_cold, bh_gsq::fmt_name(cold_fmt), double(s_cold) / 1024.0,
                     n_hot + n_cold, total_experts, total_experts - (n_hot + n_cold));
    }

    const bh_gsq::ExpertPoolLayout &hot_pool(uint32_t c) const { return hot_pools_[c]; }
    const bh_gsq::ExpertPoolLayout &cold_pool(uint32_t c) const { return cold_pools_[c]; }
    uint32_t hot_fmt() const { return hot_fmt_; }
    uint32_t cold_fmt() const { return cold_fmt_; }
    uint32_t n_hot_slots() const { return n_hot_slots_; }
    uint32_t n_cold_slots() const { return n_cold_slots_; }

    // -------------------------------------------------------------------------
    // Parallel 4-Chip TP=4 Dispatch Primitives (Zero-Malloc Reusable Scratch!)
    // -------------------------------------------------------------------------
    // Column-sharded dense matmul (each chip produces out_rows_chip BF16 per token -> concatenated in y_out[T][4*out_rows_chip])
    void exec_col_bf16(uint32_t run_id, const uint16_t *x_bf16, uint32_t k, uint32_t out_rows_chip,
                       uint32_t T, uint16_t *y_bf16_concat) {
        const uint32_t full_out = kChips * out_rows_chip;
        const size_t need = size_t(T) * out_rows_chip;
        for (uint32_t c = 0; c < kChips; ++c) if (sc_out_[c].size() < need) sc_out_[c].resize(need);
        pool_.run([&](uint32_t c) {
            devs_[c]->exec_run_batch_bf16(run_id, x_bf16, k, sc_out_[c].data(), out_rows_chip, T);
        });
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t c = 0; c < kChips; ++c) {
                std::memcpy(y_bf16_concat + size_t(t) * full_out + size_t(c) * out_rows_chip,
                            sc_out_[c].data() + size_t(t) * out_rows_chip, out_rows_chip * sizeof(uint16_t));
            }
        }
    }

    // Column-sharded dense matmul returning FP32 concatenated [T][4*out_rows_chip] (via fast BF16 DMA + AVX-512 convert!)
    void exec_col_to_f32(uint32_t run_id, const uint16_t *x_bf16, uint32_t k, uint32_t out_rows_chip,
                         uint32_t T, float *y_f32_concat) {
        const uint32_t full_out = kChips * out_rows_chip;
        const size_t need = size_t(T) * out_rows_chip;
        for (uint32_t c = 0; c < kChips; ++c) if (sc_out_[c].size() < need) sc_out_[c].resize(need);
        pool_.run([&](uint32_t c) {
            if (T <= 32u) {
                devs_[c]->exec_run_batch_bf16(run_id, x_bf16, k, sc_out_[c].data(), out_rows_chip, T);
            } else {
                devs_[c]->exec_run_batch_bf16_stream(run_id, x_bf16, k, sc_out_[c].data(), out_rows_chip, T);
            }
        });
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t c = 0; c < kChips; ++c) {
                bf16_to_f32_avx512(sc_out_[c].data() + size_t(t) * out_rows_chip,
                                   y_f32_concat + size_t(t) * full_out + size_t(c) * out_rows_chip, out_rows_chip);
            }
        }
    }

    // Fused per-chip (2x wo_a) -> K-sharded wo_b (5120 x 2048/ch, 120/120 tiles!) in ONE 4-chip dispatch!
    // Eliminates host oa_8192 concat, cuts wo_b input DMA 4x, and eliminates 1 thread barrier per layer!
    void exec_woa_wob_kshard_tp4(uint32_t run_a0, uint32_t run_a1, uint32_t run_wob,
                                 const uint16_t *o_bf16_64h, uint32_t T, float *y_f32_out) {
        constexpr uint32_t kInGrp = 4096u;
        constexpr uint32_t kOutGrp = 1024u;
        constexpr uint32_t kMidK = 2u * kOutGrp; // 2048
        const size_t need_in = size_t(2u) * T * kInGrp;
        const size_t need_mid = size_t(T) * kMidK;
        const size_t need_out = std::max(size_t(2u) * T * kOutGrp, size_t(T) * kDim);
        for (uint32_t c = 0; c < kChips; ++c) {
            if (sc_in_[c].size() < need_in) sc_in_[c].resize(need_in);
            if (sc_mid_[c].size() < need_mid) sc_mid_[c].resize(need_mid);
            if (sc_out_[c].size() < need_out) sc_out_[c].resize(need_out);
        }
        pool_.run([&](uint32_t c) {
            // Pack chip c's 2 attention output groups into sc_in_[c]
            for (uint32_t t = 0; t < T; ++t) {
                const uint16_t *src = o_bf16_64h + size_t(t) * (kHeads * kHeadDim);
                std::memcpy(sc_in_[c].data() + size_t(t) * kInGrp, src + size_t(2u * c) * kInGrp, kInGrp * 2u);
                std::memcpy(sc_in_[c].data() + size_t(T + t) * kInGrp, src + size_t(2u * c + 1u) * kInGrp, kInGrp * 2u);
            }
            if (T <= 6u) {
                BhExecRingEntry ent[2]{};
                ent[0].run_idx = run_a0;
                ent[0].batch_n = T;
                ent[0].out_rows = kOutGrp;
                ent[0].in_byte_offset = 0u;
                ent[0].out_byte_offset = 0u;
                ent[1].run_idx = run_a1;
                ent[1].batch_n = T;
                ent[1].out_rows = kOutGrp;
                ent[1].in_byte_offset = T * kInGrp * 2u;
                ent[1].out_byte_offset = T * kOutGrp * 2u;
                devs_[c]->exec_run_ring_bf16(sc_in_[c].data(), uint32_t(need_in * 2u), ent, 2u,
                                             sc_out_[c].data(), uint32_t(size_t(2u) * T * kOutGrp * 2u));
                // Interleave chip c's [wo_a0(t), wo_a1(t)] -> sc_mid_[c][t][0..2047] in local L1 cache
                for (uint32_t t = 0; t < T; ++t) {
                    uint16_t *md = sc_mid_[c].data() + size_t(t) * kMidK;
                    std::memcpy(md, sc_out_[c].data() + size_t(t) * kOutGrp, kOutGrp * 2u);
                    std::memcpy(md + kOutGrp, sc_out_[c].data() + size_t(T + t) * kOutGrp, kOutGrp * 2u);
                }
                devs_[c]->exec_run_batch_bf16(run_wob, sc_mid_[c].data(), kMidK, sc_out_[c].data(), kDim, T);
            } else if (T >= 16u) {
                // M9c: Fused on-chip 2x wo_a -> 5-core pack_km -> K-sharded wo_b streaming chain (0 oa PCIe bounce!)
                devs_[c]->exec_stream_wo_chain_bf16(run_a0, run_a1, run_wob,
                                                    sc_in_[c].data(), sc_in_[c].data() + size_t(T) * kInGrp,
                                                    kInGrp, kOutGrp, sc_out_[c].data(), kDim, T);
            } else {
                devs_[c]->exec_run_batch_bf16_stream(run_a0, sc_in_[c].data(), kInGrp, sc_out_[c].data(), kOutGrp, T);
                devs_[c]->exec_run_batch_bf16_stream(run_a1, sc_in_[c].data() + size_t(T) * kInGrp, kInGrp,
                                                     sc_out_[c].data() + size_t(T) * kOutGrp, kOutGrp, T);
                for (uint32_t t = 0; t < T; ++t) {
                    uint16_t *md = sc_mid_[c].data() + size_t(t) * kMidK;
                    std::memcpy(md, sc_out_[c].data() + size_t(t) * kOutGrp, kOutGrp * 2u);
                    std::memcpy(md + kOutGrp, sc_out_[c].data() + size_t(T + t) * kOutGrp, kOutGrp * 2u);
                }
                devs_[c]->exec_run_batch_bf16(run_wob, sc_mid_[c].data(), kMidK, sc_out_[c].data(), kDim, T);
            }
        });
        allreduce4_bf16_to_f32_avx512(sc_out_[0].data(), sc_out_[1].data(), sc_out_[2].data(), sc_out_[3].data(),
                                      y_f32_out, size_t(T) * kDim);
    }

    // K-sharded dense matmul (e.g. dspark.fc: 5120 x 15360 -> 5120 x 3840/ch, 4x less input DMA, up to T<=12 in 1 call!)
    void exec_kshard_to_f32(uint32_t run_id, const uint16_t *x_bf16_full, uint32_t k_full, uint32_t out_rows,
                            uint32_t T, float *y_f32_out) {
        const uint32_t k_chip = k_full / kChips;
        const size_t need_in = size_t(T) * k_chip;
        const size_t need_out = size_t(T) * out_rows;
        for (uint32_t c = 0; c < kChips; ++c) {
            if (sc_in_[c].size() < need_in) sc_in_[c].resize(need_in);
            if (sc_out_[c].size() < need_out) sc_out_[c].resize(need_out);
        }
        pool_.run([&](uint32_t c) {
            for (uint32_t t = 0; t < T; ++t) {
                std::memcpy(sc_in_[c].data() + size_t(t) * k_chip,
                            x_bf16_full + size_t(t) * k_full + size_t(c) * k_chip, k_chip * 2u);
            }
            if (need_in * 2u <= BH_INPUT_BYTES) {
                devs_[c]->exec_run_batch_bf16(run_id, sc_in_[c].data(), k_chip, sc_out_[c].data(), out_rows, T);
            } else {
                devs_[c]->exec_run_batch_bf16_stream(run_id, sc_in_[c].data(), k_chip, sc_out_[c].data(), out_rows, T);
            }
        });
        allreduce4_bf16_to_f32_avx512(sc_out_[0].data(), sc_out_[1].data(), sc_out_[2].data(), sc_out_[3].data(),
                                      y_f32_out, need_out);
    }

    // Zero-copy 4-chip parallel LM Head + 4-way unrolled AVX-512 argmax directly over sc_out_[0..3]!
    void exec_head_argmax_tp4(uint32_t run_id, const uint16_t *x_bf16, uint32_t k, uint32_t out_rows_chip,
                              uint32_t T, uint16_t *logits_bf16_opt, uint32_t *greedy_out) {
        const size_t need = size_t(T) * out_rows_chip;
        for (uint32_t c = 0; c < kChips; ++c) if (sc_out_[c].size() < need) sc_out_[c].resize(need);
        std::array<std::array<float, 32u>, kChips> c_val{};
        std::array<std::array<uint32_t, 32u>, kChips> c_idx{};
        const bool par_argmax = (greedy_out != nullptr && T <= 32u);
        pool_.run([&](uint32_t c) {
            devs_[c]->exec_run_batch_bf16(run_id, x_bf16, k, sc_out_[c].data(), out_rows_chip, T);
            if (par_argmax) {
                for (uint32_t t = 0; t < T; ++t) {
                    float bv = -1e30f;
                    const uint32_t bi = argmax_bf16_avx512(sc_out_[c].data() + size_t(t) * out_rows_chip, out_rows_chip, bv);
                    c_val[c][t] = bv;
                    c_idx[c][t] = c * out_rows_chip + bi;
                }
            }
        });
        if (par_argmax) {
            for (uint32_t t = 0; t < T; ++t) {
                float bv = c_val[0][t];
                uint32_t bi = c_idx[0][t];
                for (uint32_t c = 1u; c < kChips; ++c) {
                    if (c_val[c][t] > bv || (c_val[c][t] == bv && c_idx[c][t] < bi)) {
                        bv = c_val[c][t];
                        bi = c_idx[c][t];
                    }
                }
                greedy_out[t] = bi;
            }
        }
        if (logits_bf16_opt) {
            const uint32_t full_out = kChips * out_rows_chip;
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t c = 0; c < kChips; ++c) {
                    std::memcpy(logits_bf16_opt + size_t(t) * full_out + size_t(c) * out_rows_chip,
                                sc_out_[c].data() + size_t(t) * out_rows_chip, out_rows_chip * sizeof(uint16_t));
                }
            }
            if (greedy_out && !par_argmax) {
                for (uint32_t t = 0; t < T; ++t) {
                    float bv = 0.0f;
                    greedy_out[t] = argmax_bf16_avx512(logits_bf16_opt + size_t(t) * full_out, full_out, bv);
                }
            }
        }
    }

    // DSpark zero-copy sharded head store + 4-chip parallel Markov bias add + argmax (eliminates 2.8 MiB copies/draft!)
    void exec_dspark_head_store_tp4(uint32_t run_id, const uint16_t *x_bf16, uint32_t k, uint32_t out_rows_chip, uint32_t T) {
        const size_t need = size_t(T) * out_rows_chip;
        for (uint32_t c = 0; c < kChips; ++c) if (sc_head_[c].size() < need) sc_head_[c].resize(need);
        pool_.run([&](uint32_t c) {
            devs_[c]->exec_run_batch_bf16(run_id, x_bf16, k, sc_head_[c].data(), out_rows_chip, T);
        });
    }

    uint32_t exec_dspark_markov_argmax_tp4(uint32_t run_mk_w2, const uint16_t *mk_e, uint32_t rank,
                                           uint32_t out_rows_chip, uint32_t head_tok_idx) {
        for (uint32_t c = 0; c < kChips; ++c) if (sc_out_[c].size() < out_rows_chip) sc_out_[c].resize(out_rows_chip);
        std::array<float, kChips> c_val{};
        std::array<uint32_t, kChips> c_idx{};
        pool_.run([&](uint32_t c) {
            devs_[c]->exec_run_batch_bf16(run_mk_w2, mk_e, rank, sc_out_[c].data(), out_rows_chip, 1u);
            float bv = -1e30f;
            const uint32_t bi = argmax_bf16_add_avx512(
                sc_head_[c].data() + size_t(head_tok_idx) * out_rows_chip, sc_out_[c].data(), out_rows_chip, bv);
            c_val[c] = bv;
            c_idx[c] = c * out_rows_chip + bi;
        });
        float bv = c_val[0];
        uint32_t bi = c_idx[0];
        for (uint32_t c = 1u; c < kChips; ++c) {
            if (c_val[c] > bv || (c_val[c] == bv && c_idx[c] < bi)) {
                bv = c_val[c];
                bi = c_idx[c];
            }
        }
        return bi;
    }

    // Merge 4 per-chip TopKLogits64 shards (extracted with top_p=1, top_k=0, min_p=0) into exact global TopKLogits64.
    static TopKLogits64 merge_4chip_top64(const std::array<TopKLogits64, kChips> &shards,
                                          uint32_t out_rows_chip,
                                          float top_p, uint32_t top_k, float min_p) noexcept {
        TopKLogits64 out;
        out.clear();
        double max_lz = -std::numeric_limits<double>::infinity();
        for (uint32_t c = 0u; c < kChips; ++c) {
            if (shards[c].count > 0u && double(shards[c].log_z) > max_lz) max_lz = double(shards[c].log_z);
        }
        if (!std::isfinite(max_lz)) return out;

        double z_global = 0.0;
        for (uint32_t c = 0u; c < kChips; ++c) {
            if (shards[c].count > 0u) z_global += std::exp(double(shards[c].log_z) - max_lz);
        }
        const double global_log_z = max_lz + std::log(std::max(z_global, 1e-300));
        out.log_z = float(global_log_z);

        struct Cand { uint32_t id; double p; };
        Cand cands[kChips * TopKLogits64::kMaxK];
        uint32_t n = 0u;
        for (uint32_t c = 0u; c < kChips; ++c) {
            const auto &s = shards[c];
            if (s.count == 0u) continue;
            const double shard_mass = std::exp(double(s.log_z) - global_log_z);
            const double kept_frac  = std::max(0.0, 1.0 - double(s.residual_mass));
            const double scale      = shard_mass * kept_frac;
            const uint32_t base_id  = c * out_rows_chip;
            for (uint32_t i = 0u; i < s.count; ++i) {
                const double gp = double(s.probs[i]) * scale;
                if (gp > 0.0) cands[n++] = {base_id + s.ids[i], gp};
            }
        }
        if (n == 0u) return out;
        const uint32_t n_top = std::min(n, TopKLogits64::kMaxK);
        auto cmp = [](const Cand &a, const Cand &b) noexcept {
            return (a.p > b.p) || (a.p == b.p && a.id < b.id);
        };
        if (n > n_top) std::partial_sort(cands, cands + n_top, cands + n, cmp);
        else           std::sort(cands, cands + n_top, cmp);

        uint32_t kept = n_top;
        if (top_k > 0u && top_k < kept) kept = top_k;
        if (min_p > 0.0f && kept > 1u) {
            const double floor_p = double(min_p) * cands[0].p;
            uint32_t mp = 1u;
            while (mp < kept && cands[mp].p >= floor_p) ++mp;
            kept = mp;
        }
        double sum_kept = 0.0;
        for (uint32_t i = 0u; i < kept; ++i) sum_kept += cands[i].p;
        if (top_p > 0.0f && top_p < 1.0f) {
            const double base = (top_k > 0u || min_p > 0.0f) ? sum_kept : 1.0;
            const double cutoff = double(top_p) * base;
            double acc = 0.0;
            uint32_t nuc = 0u;
            while (nuc < kept) {
                acc += cands[nuc++].p;
                if (acc >= cutoff) break;
            }
            kept = std::max(1u, nuc);
            sum_kept = acc;
        }
        const double inv = (sum_kept > 0.0) ? (1.0 / sum_kept) : 0.0;
        for (uint32_t i = 0u; i < kept; ++i) {
            out.ids[i] = cands[i].id;
            out.probs[i] = float(cands[i].p * inv);
        }
        out.count = kept;
        out.residual_mass = float(std::clamp(1.0 - sum_kept, 0.0, 1.0));
        return out;
    }

    // M3.3: Zero-copy 4-chip parallel LM Head -> compact TopKLogits64[T] (512 B/tok, 500x smaller than full logits!)
    void exec_head_top64_tp4(uint32_t run_id, const uint16_t *x_bf16, uint32_t k, uint32_t out_rows_chip,
                             uint32_t T, float temperature, float top_p, uint32_t top_k, float min_p,
                             TopKLogits64 *top64_out) {
        const size_t need = size_t(T) * out_rows_chip;
        for (uint32_t c = 0; c < kChips; ++c) if (sc_out_[c].size() < need) sc_out_[c].resize(need);
        std::array<std::array<TopKLogits64, 32u>, kChips> c_top{};
        const uint32_t n_t = std::min(T, 32u);
        pool_.run([&](uint32_t c) {
            devs_[c]->exec_run_batch_bf16(run_id, x_bf16, k, sc_out_[c].data(), out_rows_chip, n_t);
            for (uint32_t t = 0u; t < n_t; ++t) {
                c_top[c][t].extract_top64_from_bf16(sc_out_[c].data() + size_t(t) * out_rows_chip,
                                                    out_rows_chip, temperature, 1.0f, 0u, 0.0f);
            }
        });
        for (uint32_t t = 0u; t < n_t; ++t) {
            std::array<TopKLogits64, kChips> shards{c_top[0][t], c_top[1][t], c_top[2][t], c_top[3][t]};
            top64_out[t] = merge_4chip_top64(shards, out_rows_chip, top_p, top_k, min_p);
        }
    }

    // M6 Production Continuous Batching: 4-chip parallel LM Head with PER-SLOT independent sampling parameters!
    // Each slot b in [0..T-1] can have its own temperature (0=greedy, >0=sampled), top_p, top_k, min_p, and rep_penalty!
    void exec_head_per_slot_tp4(uint32_t run_id, const uint16_t *x_bf16, uint32_t k, uint32_t out_rows_chip,
                                uint32_t T,
                                const float *temps, const float *top_ps, const uint32_t *top_ks, const float *min_ps,
                                const float *rep_pens, const std::vector<int32_t> *const *hist_ptrs,
                                uint32_t *greedy_out, TopKLogits64 *top64_out) {
        const uint32_t n_t = std::min(T, 32u);
        const size_t need = size_t(n_t) * out_rows_chip;
        for (uint32_t c = 0u; c < kChips; ++c) if (sc_out_[c].size() < need) sc_out_[c].resize(need);
        std::array<std::array<float, 32u>, kChips> c_val{};
        std::array<std::array<uint32_t, 32u>, kChips> c_idx{};
        std::array<std::array<TopKLogits64, 32u>, kChips> c_top{};
        pool_.run([&](uint32_t c) {
            devs_[c]->exec_run_batch_bf16(run_id, x_bf16, k, sc_out_[c].data(), out_rows_chip, n_t);
            const uint32_t lo_id = c * out_rows_chip;
            const uint32_t hi_id = lo_id + out_rows_chip;
            for (uint32_t t = 0u; t < n_t; ++t) {
                uint16_t *row = sc_out_[c].data() + size_t(t) * out_rows_chip;
                const float rp = rep_pens ? rep_pens[t] : 1.0f;
                const auto *hp = (hist_ptrs && rp != 1.0f) ? hist_ptrs[t] : nullptr;
                if (hp && !hp->empty()) {
                    // Apply repetition penalty in-place to BF16 shard entries present in recent 128 tokens
                    const size_t n_h = hp->size();
                    const size_t h0 = (n_h > 128u) ? (n_h - 128u) : 0u;
                    for (size_t hi = h0; hi < n_h; ++hi) {
                        const uint32_t tid = uint32_t((*hp)[hi]);
                        if (tid >= lo_id && tid < hi_id) {
                            const uint32_t li = tid - lo_id;
                            float v = bf16_to_f32_scalar(row[li]);
                            v = (v > 0.0f) ? (v / rp) : (v * rp);
                            uint32_t bits; std::memcpy(&bits, &v, 4u);
                            row[li] = uint16_t((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
                        }
                    }
                }
                const float temp = temps ? temps[t] : 0.0f;
                if (temp > 0.0f && top64_out != nullptr) {
                    c_top[c][t].extract_top64_from_bf16(row, out_rows_chip, temp, 1.0f, 0u, 0.0f);
                } else {
                    float bv = -1e30f;
                    const uint32_t bi = argmax_bf16_avx512(row, out_rows_chip, bv);
                    c_val[c][t] = bv;
                    c_idx[c][t] = lo_id + bi;
                }
            }
        });
        for (uint32_t t = 0u; t < n_t; ++t) {
            const float temp = temps ? temps[t] : 0.0f;
            if (temp > 0.0f && top64_out != nullptr) {
                std::array<TopKLogits64, kChips> shards{c_top[0][t], c_top[1][t], c_top[2][t], c_top[3][t]};
                top64_out[t] = merge_4chip_top64(shards, out_rows_chip,
                                                 top_ps ? top_ps[t] : 1.0f,
                                                 top_ks ? top_ks[t] : 0u,
                                                 min_ps ? min_ps[t] : 0.0f);
                if (greedy_out) greedy_out[t] = (top64_out[t].count > 0u) ? top64_out[t].ids[0] : 0u;
            } else if (greedy_out) {
                float bv = c_val[0][t];
                uint32_t bi = c_idx[0][t];
                for (uint32_t c = 1u; c < kChips; ++c) {
                    if (c_val[c][t] > bv || (c_val[c][t] == bv && c_idx[c][t] < bi)) {
                        bv = c_val[c][t];
                        bi = c_idx[c][t];
                    }
                }
                greedy_out[t] = bi;
            }
        }
    }

    // M3.3: 4-chip parallel DSpark Markov bias add -> exact global TopKLogits64 for lossless T > 0 drafting!
    TopKLogits64 exec_dspark_markov_top64_tp4(uint32_t run_mk_w2, const uint16_t *mk_e, uint32_t rank,
                                              uint32_t out_rows_chip, uint32_t head_tok_idx,
                                              float temperature, float top_p, uint32_t top_k, float min_p) {
        for (uint32_t c = 0; c < kChips; ++c) if (sc_out_[c].size() < out_rows_chip) sc_out_[c].resize(out_rows_chip);
        std::array<TopKLogits64, kChips> shards{};
        pool_.run([&](uint32_t c) {
            devs_[c]->exec_run_batch_bf16(run_mk_w2, mk_e, rank, sc_out_[c].data(), out_rows_chip, 1u);
            const uint16_t *ha = sc_head_[c].data() + size_t(head_tok_idx) * out_rows_chip;
            const uint16_t *hb = sc_out_[c].data();
            std::vector<float> sum_f32(out_rows_chip);
            uint32_t i = 0u;
#if defined(__AVX512F__)
            const uint32_t vn = out_rows_chip & ~15u;
            for (; i < vn; i += 16u) {
                const __m512 va = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(ha + i))), 16));
                const __m512 vb = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(hb + i))), 16));
                _mm512_storeu_ps(sum_f32.data() + i, _mm512_add_ps(va, vb));
            }
#endif
            for (; i < out_rows_chip; ++i) sum_f32[i] = bf16_to_f32_scalar(ha[i]) + bf16_to_f32_scalar(hb[i]);
            shards[c].extract_top64_from_f32(sum_f32.data(), out_rows_chip, temperature, 1.0f, 0u, 0.0f);
        });
        return merge_4chip_top64(shards, out_rows_chip, top_p, top_k, min_p);
    }

    // Fused TP=4 MoE layer (1 doorbell across 4 chips + 4-way AVX-512 AllReduce) + optional concurrent CPU offload fn!
    // `entries` MUST already be format-sorted: HOT -> COLD -> Shared!
    template <typename OffloadFn>
    void exec_moe_layer_tp4(const uint16_t *x_bf16, uint32_t T, const BhMoeExpertEntry *entries, uint32_t num_entries,
                            float *y_f32_out, float swiglu_lim, OffloadFn &&cpu_offload_fn,
                            uint32_t dim = kDim, uint32_t act_flags = 0u) {
        const size_t need = size_t(T) * dim;
        for (uint32_t c = 0; c < kChips; ++c) if (sc_out_[c].size() < need) sc_out_[c].resize(need);

        const bool has_bh = (num_entries > 0u);
        if (has_bh) {
            if constexpr (!std::is_same_v<std::decay_t<OffloadFn>, std::nullptr_t>) {
                std::exception_ptr bh_err = nullptr;
                std::thread bh_launcher([&]() {
                    try {
                        pool_.run([&](uint32_t c) {
                            devs_[c]->exec_moe_layer_bf16(x_bf16, T, dim, entries, num_entries, sc_out_[c].data(), dim, swiglu_lim, act_flags);
                        });
                    } catch (...) {
                        bh_err = std::current_exception();
                    }
                });
                cpu_offload_fn();
                bh_launcher.join();
                if (bh_err) std::rethrow_exception(bh_err);
            } else {
                pool_.run([&](uint32_t c) {
                    devs_[c]->exec_moe_layer_bf16(x_bf16, T, dim, entries, num_entries, sc_out_[c].data(), dim, swiglu_lim, act_flags);
                });
            }
            allreduce4_bf16_to_f32_avx512(sc_out_[0].data(), sc_out_[1].data(), sc_out_[2].data(), sc_out_[3].data(),
                                          y_f32_out, need);
        } else {
            std::memset(y_f32_out, 0, need * sizeof(float));
            if constexpr (!std::is_same_v<std::decay_t<OffloadFn>, std::nullptr_t>) {
                cpu_offload_fn();
            }
        }
    }

    // M10c: 4-chip 480-tile BFP8_K Indexer Top-K (73 TFLOP/s, 26x faster than Zen 5 on long context!)
    // Maintains persistent per-owner host BFP8 shadows (L2/8/14/20 -> O(new_rows) incremental packing!)
    // and tracks GDDR6 kPrefillScratchBase residency so L24/28/32/36 reuse L20's GDDR6 keys with 0 PCIe DMA!
    void reset_index_shadow() {
        idx_shadows_.clear();
        idx_dram_owner_ = 0xFFFFFFFFu;
        idx_dram_len_ = 0u;
        idx_dram_seq_tag_ = 0u;
        idx_dram_stride_ = 0u;
        idx_dram_valid_ = false;
    }

    void exec_index_topk_fp4p_tp4(uint32_t owner_layer, uint64_t seq_tag,
                                  const uint8_t *k_fp4p, uint32_t k_len_total,
                                  const uint16_t *q_bf16, const float *w_f32, const int32_t *q_lims,
                                  uint32_t num_q, uint32_t topk_k,
                                  uint32_t *sel_out, uint32_t *nsel_out) {
        if (num_q == 0u || k_len_total == 0u) return;
        auto &sh = idx_shadows_[owner_layer];
        const bool same_shadow = (sh.initialized && sh.seq_tag == seq_tag && sh.len <= k_len_total);
        const uint32_t k_start = same_shadow ? sh.len : 0u;
        if (!same_shadow) {
            for (uint32_t c = 0; c < kChips; ++c) sh.chips[c].reset(c, kChips, 120u, true);
            sh.seq_tag = seq_tag;
            sh.len = 0u;
            sh.initialized = true;
        }
        const bool dram_hit = (idx_dram_valid_ && idx_dram_owner_ == owner_layer &&
                               idx_dram_seq_tag_ == seq_tag && idx_dram_len_ == k_len_total &&
                               k_start == k_len_total && idx_dram_stride_ != 0u);
        const size_t need_pairs = size_t(num_q) * topk_k;
        for (uint32_t c = 0; c < kChips; ++c) {
            if (idx_pairs_[c].size() < need_pairs) idx_pairs_[c].resize(need_pairs);
        }
        uint32_t used_stride = idx_dram_stride_;
        pool_.run([&](uint32_t c) {
            if (k_start < k_len_total) {
                bh_gsq::pack_index_keys_fp4p_bfp8_chip(k_fp4p, k_start, k_len_total, c, kChips, 120u, sh.chips[c]);
            }
            const uint32_t stride = dram_hit
                ? idx_dram_stride_
                : devs_[c]->upload_index_keys_bf16(kPrefillScratchBase, kPrefillScratchBytes, sh.chips[c]);
            if (c == 0u) used_stride = stride;
            devs_[c]->exec_index_topk(kPrefillScratchBase, stride, q_bf16, nullptr, w_f32, BH_IDX_HEADS, q_lims,
                                      num_q, k_len_total, c, kChips, topk_k, idx_pairs_[c].data(), false);
        });
        sh.len = k_len_total;
        idx_dram_owner_ = owner_layer;
        idx_dram_len_ = k_len_total;
        idx_dram_seq_tag_ = seq_tag;
        idx_dram_stride_ = used_stride;
        idx_dram_valid_ = (used_stride != 0u);

        // Merge 4 chips' top-K lists per query -> ascending row IDs
        #pragma omp parallel for schedule(static) if (num_q >= 4u)
        for (uint32_t q = 0; q < num_q; ++q) {
            BhIndexPair merged[4u * BH_IDX_MAX_TOPK];
            uint32_t n_valid = 0u;
            for (uint32_t c = 0; c < kChips; ++c) {
                const BhIndexPair *cp = idx_pairs_[c].data() + size_t(q) * topk_k;
                for (uint32_t i = 0; i < topk_k; ++i) {
                    if (cp[i].idx >= 0) merged[n_valid++] = cp[i];
                }
            }
            const uint32_t take = std::min(topk_k, n_valid);
            if (take < n_valid) {
                std::nth_element(merged, merged + take, merged + n_valid, [](const BhIndexPair &a, const BhIndexPair &b) {
                    return (a.score > b.score) || (a.score == b.score && a.idx < b.idx);
                });
            }
            uint32_t *dst = sel_out + size_t(q) * topk_k;
            for (uint32_t i = 0; i < take; ++i) dst[i] = uint32_t(merged[i].idx);
            std::sort(dst, dst + take);
            nsel_out[q] = take;
        }
    }

    // M10a GDDR6-resident Prefill MoE across 4 chips + 4-way AVX-512 AllReduce (T <= 4096, zero-malloc scratch)
    void exec_prefill_moe_tp4(const uint16_t *x_bf16, uint32_t T,
                              const BhPrefillMoeEntry *entries, uint32_t num_entries,
                              const uint16_t *tok_ids, const float *weights, uint32_t total_pairs,
                              float *y_f32_out, float swiglu_lim) {
        idx_dram_valid_ = false; // kPrefillScratchBase is shared with M10c indexer keys
        const size_t need = size_t(T) * kDim;
        for (uint32_t c = 0; c < kChips; ++c) if (pf_partials_[c].size() < need) pf_partials_[c].resize(need);
        pool_.run([&](uint32_t c) {
            devs_[c]->exec_prefill_moe_layer_bf16(kPrefillScratchBase, kPrefillScratchBytes,
                                                  x_bf16, T, kDim, entries, num_entries,
                                                  tok_ids, weights, total_pairs,
                                                  pf_partials_[c].data(), kDim, swiglu_lim);
        });
        #pragma omp parallel for schedule(static)
        for (uint32_t t = 0; t < T; ++t) {
            const size_t off = size_t(t) * kDim;
            allreduce4_bf16_to_f32_avx512(pf_partials_[0].data() + off, pf_partials_[1].data() + off,
                                          pf_partials_[2].data() + off, pf_partials_[3].data() + off,
                                          y_f32_out + off, kDim);
        }
    }

private:
    struct OwnerIndexShadow {
        std::array<bh_gsq::BhIndexKeyShadow, kChips> chips{};
        uint64_t seq_tag = 0u;
        uint32_t len = 0u;
        bool initialized = false;
    };

    ChipPool4 pool_;
    std::array<std::unique_ptr<bh_gsq::BlackholeDevice>, kChips> devs_;
    std::array<std::vector<uint16_t>, kChips> sc_in_, sc_mid_, sc_out_, sc_head_, pf_partials_;
    std::unordered_map<uint32_t, OwnerIndexShadow> idx_shadows_;
    std::array<std::vector<BhIndexPair>, kChips> idx_pairs_{};
    uint32_t idx_dram_owner_ = 0xFFFFFFFFu;
    uint32_t idx_dram_len_ = 0u;
    uint64_t idx_dram_seq_tag_ = 0u;
    uint32_t idx_dram_stride_ = 0u;
    bool idx_dram_valid_ = false;
    std::array<bh_gsq::ExpertPoolLayout, kChips> hot_pools_{};
    std::array<bh_gsq::ExpertPoolLayout, kChips> cold_pools_{};
    BhGsqCodebook iq3_cb_{};
    uint64_t dense_limit_bytes_ = 152ull * 1024ull * 1024ull;
    uint64_t hot_pool_base_ = 0;
    uint64_t cold_pool_base_ = 0;
    uint32_t hot_fmt_ = BH_FMT_BFP2;
    uint32_t cold_fmt_ = BH_FMT_TQ1_75;
    uint32_t n_hot_slots_ = 0;
    uint32_t n_cold_slots_ = 0;
    uint32_t next_run_ = 0;
    bool opened_ = false;
};

} // namespace moduqb2
