// SPDX-License-Identifier: Apache-2.0
// 4-Chip Persistent Pinned TP=4 Worker Pool + Symmetric Blackhole Accelerator Wrapper + NVMe Binary Cache.
// Drives 4x Blackhole P300c (480 Tensix tiles, 2,400 RISC-V cores, 127.5 GiB GDDR6) via runtime/blackhole/
// in parallel from 4 dedicated host threads pinned to SMT CPUs 12..15 (disjoint from OpenMP cores 0..7).
#pragma once

#include "bh_gsq_abi.h"
#include "bh_gsq_device.h"
#include "bh_gsq_quant.h"
#include "cpu_simd.h"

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
#include <vector>

namespace moduqb2 {

static constexpr uint32_t kChips = 4u;

enum class ExpertMode {
    Hybrid,       // HOT BFP2_b (2.50 bpw) + COLD BH-TQ1_75 (1.75 bpw) -> 100% GDDR6 (0 CPU expert lane)
    Bfp4Tq1,      // HOT BFP4_b (4.50 bpw) + COLD BH-TQ1_75 (1.75 bpw) -> 100% GDDR6 (0 CPU expert lane)
    Bfp4Offload,  // HOT BFP4_b + WARM BFP2_b + Host CPU/RAM AVX-512 exact GGUF Cold Offload
    Iq3Offload,   // HOT BFP4_b + WARM BH-IQ3 (3.75 bpw, 16.22 dB) + Host CPU/RAM AVX-512 exact GGUF Cold Offload
};

static inline const char *expert_mode_name(ExpertMode m) {
    switch (m) {
        case ExpertMode::Hybrid:      return "hybrid(BFP2+TQ1_75)";
        case ExpertMode::Bfp4Tq1:     return "bfp4-tq1(BFP4+TQ1_75)";
        case ExpertMode::Bfp4Offload: return "bfp4-offload(BFP4+BFP2+CPU)";
        case ExpertMode::Iq3Offload:  return "iq3-offload(BFP4+IQ3+CPU)";
    }
    return "unknown";
}

// -----------------------------------------------------------------------------
// Lock-free 4-chip persistent worker pool (pinned to CPUs 12..15, disjoint from OpenMP 0..7)
// -----------------------------------------------------------------------------
class ChipPool4 {
public:
    ChipPool4() {
        for (uint32_t c = 0; c < kChips; ++c) {
            workers_[c] = std::thread([this, c]() { worker_loop(c); });
        }
    }

    ~ChipPool4() {
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1u, std::memory_order_acq_rel);
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    ChipPool4(const ChipPool4 &) = delete;
    ChipPool4 &operator=(const ChipPool4 &) = delete;

    // Run `fn(chip_id)` concurrently on all 4 chip worker threads and spin-wait for completion (< 0.5 us overhead).
    template <typename Fn>
    void run(Fn &&fn) {
        std::function<void(uint32_t)> f(std::forward<Fn>(fn));
        cur_fn_ = &f;
        done_cnt_.store(0u, std::memory_order_relaxed);
        gen_.fetch_add(1u, std::memory_order_acq_rel);
        while (done_cnt_.load(std::memory_order_acquire) < kChips) {
            _mm_pause();
        }
        cur_fn_ = nullptr;
        if (err_) {
            auto e = err_;
            err_ = nullptr;
            std::rethrow_exception(e);
        }
    }

private:
    void worker_loop(uint32_t c) {
        // Pin chip worker c to SMT sibling 12 + c (leaves physical cores 0..7 completely free for OpenMP Zen 5 SIMD!)
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(12u + c, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);

        uint64_t seen = 0;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen) {
                uint32_t spins = 0;
                while ((g = gen_.load(std::memory_order_acquire)) == seen) {
                    if (++spins < 200000u) _mm_pause();
                    else std::this_thread::yield();
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = g;
            try {
                (*cur_fn_)(c);
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu_);
                if (!err_) err_ = std::current_exception();
            }
            done_cnt_.fetch_add(1u, std::memory_order_release);
        }
    }

    std::array<std::thread, kChips> workers_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<uint32_t> done_cnt_{0};
    std::atomic<bool> stop_{false};
    std::function<void(uint32_t)> *cur_fn_ = nullptr;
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
                           uint32_t &out_n_hot, uint32_t &out_n_cold) {
        hot_fmt_ = hot_fmt;
        cold_fmt_ = cold_fmt;
        const uint64_t pool_base = (max_dense_dram_per_ch() + 4095ull) & ~4095ull;
        const uint64_t full_avail = (kPrefillScratchBase > pool_base) ? (kPrefillScratchBase - pool_base) : 0ull;
        const uint64_t usable = (full_avail * std::clamp<uint32_t>(vram_budget_pct, 5u, 100u)) / 100ull;
        const uint64_t pool_limit = pool_base + usable;

        // Probe per-slot stride for both formats on chip 0
        auto probe_hot = devs_[0]->init_expert_pool(kRunHotGu, kRunHotDn, n_ff_chip, n_embd, hot_fmt, pool_base, pool_limit);
        auto probe_cold = devs_[0]->init_expert_pool(kRunColdGu, kRunColdDn, n_ff_chip, n_embd, cold_fmt, pool_base, pool_limit);
        const uint64_t s_hot = probe_hot.slot_stride;
        const uint64_t s_cold = probe_cold.slot_stride;

        uint32_t n_hot = 0, n_cold = 0;
        if (hot_fmt == cold_fmt) {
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
            // Higher-precision or capped-VRAM mode: reserve ~25% of usable space for HOT, fill rest with COLD/WARM;
            // remainder stays on Host RAM CPU AVX-512 offload lane!
            const uint64_t hot_bytes = (usable * 25ull) / 100ull;
            n_hot = std::min<uint32_t>(total_experts, uint32_t(hot_bytes / s_hot));
            const uint64_t rem_bytes = (usable > uint64_t(n_hot) * s_hot + 4096ull) ? (usable - uint64_t(n_hot) * s_hot - 4096ull) : 0ull;
            n_cold = std::min<uint32_t>(total_experts - n_hot, uint32_t(rem_bytes / s_cold));
        }

        const uint64_t hot_end = ((pool_base + uint64_t(n_hot) * s_hot) + 4095ull) & ~4095ull;
        pool_.run([&](uint32_t c) {
            if (n_hot > 0u) {
                hot_pools_[c] = devs_[c]->init_expert_pool(kRunHotGu, kRunHotDn, n_ff_chip, n_embd, hot_fmt, pool_base, hot_end);
            }
            if (n_cold > 0u) {
                cold_pools_[c] = devs_[c]->init_expert_pool(kRunColdGu, kRunColdDn, n_ff_chip, n_embd, cold_fmt, hot_end, pool_limit);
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

    // Job-parallel 2x wo_a per chip in 1 EXEC_RING doorbell (T<=6 fits BH_INPUT_BYTES=96 KiB: 2*6*4096*2=96 KiB!)
    void exec_woa_ring_bf16(uint32_t run_a0, uint32_t run_a1, const uint16_t *o_bf16_64h, uint32_t T,
                            uint16_t *oa_bf16_8192) {
        constexpr uint32_t kInGrp = 4096u;
        constexpr uint32_t kOutGrp = 1024u;
        const size_t need_in = size_t(2u) * T * kInGrp;
        const size_t need_out = size_t(2u) * T * kOutGrp;
        for (uint32_t c = 0; c < kChips; ++c) {
            if (sc_in_[c].size() < need_in) sc_in_[c].resize(need_in);
            if (sc_out_[c].size() < need_out) sc_out_[c].resize(need_out);
            for (uint32_t t = 0; t < T; ++t) {
                const uint16_t *src = o_bf16_64h + size_t(t) * (kHeads * kHeadDim);
                std::memcpy(sc_in_[c].data() + size_t(t) * kInGrp, src + size_t(2u * c) * kInGrp, kInGrp * 2u);
                std::memcpy(sc_in_[c].data() + size_t(T + t) * kInGrp, src + size_t(2u * c + 1u) * kInGrp, kInGrp * 2u);
            }
        }
        pool_.run([&](uint32_t c) {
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
                                             sc_out_[c].data(), uint32_t(need_out * 2u));
            } else {
                devs_[c]->exec_run_batch_bf16_stream(run_a0, sc_in_[c].data(), kInGrp, sc_out_[c].data(), kOutGrp, T);
                devs_[c]->exec_run_batch_bf16_stream(run_a1, sc_in_[c].data() + size_t(T) * kInGrp, kInGrp,
                                                     sc_out_[c].data() + size_t(T) * kOutGrp, kOutGrp, T);
            }
        });
        for (uint32_t t = 0; t < T; ++t) {
            uint16_t *dst = oa_bf16_8192 + size_t(t) * (kOGroups * kOLora);
            for (uint32_t c = 0; c < kChips; ++c) {
                std::memcpy(dst + size_t(2u * c) * kOutGrp, sc_out_[c].data() + size_t(t) * kOutGrp, kOutGrp * 2u);
                std::memcpy(dst + size_t(2u * c + 1u) * kOutGrp, sc_out_[c].data() + size_t(T + t) * kOutGrp, kOutGrp * 2u);
            }
        }
    }

    // Fused TP=4 MoE layer (1 doorbell across 4 chips + 4-way AVX-512 AllReduce) + optional concurrent CPU offload fn!
    // `entries` MUST already be format-sorted: HOT -> COLD -> Shared!
    template <typename OffloadFn>
    void exec_moe_layer_tp4(const uint16_t *x_bf16, uint32_t T, const BhMoeExpertEntry *entries, uint32_t num_entries,
                            float *y_f32_out, float swiglu_lim, OffloadFn &&cpu_offload_fn) {
        const size_t need = size_t(T) * kDim;
        for (uint32_t c = 0; c < kChips; ++c) if (sc_out_[c].size() < need) sc_out_[c].resize(need);

        const bool has_bh = (num_entries > 0u);
        if (has_bh) {
            if constexpr (!std::is_same_v<std::decay_t<OffloadFn>, std::nullptr_t>) {
                std::exception_ptr bh_err = nullptr;
                std::thread bh_launcher([&]() {
                    try {
                        pool_.run([&](uint32_t c) {
                            devs_[c]->exec_moe_layer_bf16(x_bf16, T, kDim, entries, num_entries, sc_out_[c].data(), kDim, swiglu_lim);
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
                    devs_[c]->exec_moe_layer_bf16(x_bf16, T, kDim, entries, num_entries, sc_out_[c].data(), kDim, swiglu_lim);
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

    // M10a GDDR6-resident Prefill MoE across 4 chips + 4-way AVX-512 AllReduce (T <= 4096)
    void exec_prefill_moe_tp4(const uint16_t *x_bf16, uint32_t T,
                              const BhPrefillMoeEntry *entries, uint32_t num_entries,
                              const uint16_t *tok_ids, const float *weights, uint32_t total_pairs,
                              float *y_f32_out, float swiglu_lim) {
        std::array<std::vector<uint16_t>, kChips> partials;
        for (uint32_t c = 0; c < kChips; ++c) partials[c].resize(size_t(T) * kDim);
        pool_.run([&](uint32_t c) {
            devs_[c]->exec_prefill_moe_layer_bf16(kPrefillScratchBase, kPrefillScratchBytes,
                                                  x_bf16, T, kDim, entries, num_entries,
                                                  tok_ids, weights, total_pairs,
                                                  partials[c].data(), kDim, swiglu_lim);
        });
        #pragma omp parallel for schedule(static)
        for (uint32_t t = 0; t < T; ++t) {
            const size_t off = size_t(t) * kDim;
            allreduce4_bf16_to_f32_avx512(partials[0].data() + off, partials[1].data() + off,
                                          partials[2].data() + off, partials[3].data() + off,
                                          y_f32_out + off, kDim);
        }
    }

private:
    ChipPool4 pool_;
    std::array<std::unique_ptr<bh_gsq::BlackholeDevice>, kChips> devs_;
    std::array<std::vector<uint16_t>, kChips> sc_in_, sc_out_;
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
