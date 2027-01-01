// SPDX-License-Identifier: Apache-2.0
// ModuQB2 3-Tier (GDDR6 <-> DDR5 <-> NVMe) Expert Residency Manager:
//   1. LfuExpertTracker : O(1) per-hit decaying frequency tracker with prefill seeding
//                         and anti-thrash hysteresis swap proposer.
//   2. StreamPlanner    : Analytic QuietBox 2 push-vs-CPU splitter balancing Zen 5 AVX-512
//                         host lane against 4x PCIe Gen4x4 DMA & 4x Blackhole GDDR6.
//   3. NvmeColdArchive  : 4096-byte aligned Tier-2 NVMe cold expert archive with O_DIRECT
//                         (clean pread fallback) and POSIX_FADV_DONTNEED page-cache hygiene.
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace moduqb2 {

// =============================================================================
// 1. LfuExpertTracker: O(1) Per-Hit Decaying Frequency Tracker & Swap Proposer
// =============================================================================
struct SwapPair {
    uint32_t promote_gid   = 0u;
    uint32_t evict_gid     = 0u;
    float    promote_score = 0.0f;
    float    evict_score   = 0.0f;
    float    net_gain      = 0.0f;
};

class LfuExpertTracker {
public:
    explicit LfuExpertTracker(uint32_t total_experts = 15360u,
                              float decay = 0.93f,
                              uint32_t decay_period = 32u)
        : total_experts_(total_experts),
          decay_(std::clamp(decay, 1e-4f, 1.0f)),
          decay_period_(std::max<uint32_t>(1u, decay_period)),
          scores_(total_experts, 0.0f),
          raw_hits_(total_experts, 0u) {}

    // O(1) per-hit decaying frequency update (zero heap allocations).
    inline void record_hit(uint32_t gid, float weight = 1.0f) noexcept {
        if (gid >= total_experts_ || !(weight > 0.0f)) return;
        scores_[gid] += weight * inv_scale_;
        raw_hits_[gid] += 1u;
        total_hits_ += 1u;
    }

    // Batch helper to log all active expert gids routed in a layer/token.
    inline void record_hits(const uint32_t *gids, uint32_t n, float weight = 1.0f) noexcept {
        if (!gids || n == 0u || !(weight > 0.0f)) return;
        for (uint32_t i = 0u; i < n; ++i) {
            record_hit(gids[i], weight);
        }
    }

    // Advance decode/prefill step counter; applies periodic decay every `decay_period_` steps
    // in O(1) via lazy epoch scaling (renormalizing once every ~190 decay periods).
    inline void step(uint32_t n_steps = 1u) noexcept {
        if (n_steps == 0u) return;
        const uint64_t prev_epoch = step_count_ / decay_period_;
        step_count_ += n_steps;
        const uint64_t next_epoch = step_count_ / decay_period_;
        const uint64_t delta_epochs = next_epoch - prev_epoch;
        if (delta_epochs > 0u && decay_ < 1.0f) {
            const float factor = (delta_epochs == 1u)
                                     ? decay_
                                     : std::pow(decay_, static_cast<float>(delta_epochs));
            current_scale_ *= factor;
            if (current_scale_ < 1e-6f) {
                renormalize();
            } else {
                inv_scale_ = 1.0f / current_scale_;
            }
        }
    }

    // Seed tracker from a prefill routing histogram (`counts[gid]`, scaled by `boost`).
    void seed_from_prefill(const uint32_t *counts, uint32_t n, float boost = 1.0f) noexcept {
        if (!counts || n == 0u || !(boost > 0.0f)) return;
        const uint32_t limit = std::min<uint32_t>(n, total_experts_);
        const float mul = boost * inv_scale_;
        for (uint32_t gid = 0u; gid < limit; ++gid) {
            const uint32_t c = counts[gid];
            if (c > 0u) {
                scores_[gid] += static_cast<float>(c) * mul;
                raw_hits_[gid] += c;
                total_hits_ += c;
            }
        }
    }

    // Propose up to `max_swaps` (promote_gid, evict_gid) pairs ranked by descending net gain.
    // Anti-thrash hysteresis requires: score(promote) > hysteresis_ratio * score(evict) + hysteresis_bias.
    std::vector<SwapPair> propose_swaps(const std::vector<uint8_t> &is_resident,
                                        uint32_t max_swaps,
                                        float hysteresis_ratio = 1.5f,
                                        float hysteresis_bias = 2.0f) const {
        std::vector<SwapPair> out;
        if (max_swaps == 0u || total_experts_ == 0u || is_resident.empty()) return out;

        const float ratio = std::max(0.0f, hysteresis_ratio);
        const float bias  = std::max(0.0f, hysteresis_bias);
        const uint32_t n  = std::min<uint32_t>(total_experts_, static_cast<uint32_t>(is_resident.size()));

        struct ScoredGid {
            uint32_t gid;
            float    score;
        };

        std::vector<ScoredGid> cold_cands;
        std::vector<ScoredGid> res_cands;
        cold_cands.reserve(n / 4u + 16u);
        res_cands.reserve(n / 4u + 16u);

        for (uint32_t gid = 0u; gid < n; ++gid) {
            const float s = scores_[gid] * current_scale_;
            if (is_resident[gid] != 0u) {
                res_cands.push_back(ScoredGid{gid, s});
            } else if (s > bias) {
                cold_cands.push_back(ScoredGid{gid, s});
            }
        }

        const size_t k = std::min<size_t>(max_swaps, std::min(cold_cands.size(), res_cands.size()));
        if (k == 0u) return out;

        // Top-k hottest non-resident experts (descending score, ascending gid tie-break).
        auto cold_cmp = [](const ScoredGid &a, const ScoredGid &b) {
            return (a.score > b.score) || (a.score == b.score && a.gid < b.gid);
        };
        std::partial_sort(cold_cands.begin(), cold_cands.begin() + static_cast<std::ptrdiff_t>(k),
                          cold_cands.end(), cold_cmp);

        // Bottom-k coldest resident experts (ascending score, ascending gid tie-break).
        auto res_cmp = [](const ScoredGid &a, const ScoredGid &b) {
            return (a.score < b.score) || (a.score == b.score && a.gid < b.gid);
        };
        std::partial_sort(res_cands.begin(), res_cands.begin() + static_cast<std::ptrdiff_t>(k),
                          res_cands.end(), res_cmp);

        out.reserve(k);
        for (size_t i = 0u; i < k; ++i) {
            const ScoredGid &p = cold_cands[i];
            const ScoredGid &e = res_cands[i];
            const float threshold = ratio * e.score + bias;
            if (p.score <= threshold || p.score <= e.score) {
                // Since p.score is non-increasing and e.score is non-decreasing, no further pair can pass.
                break;
            }
            out.push_back(SwapPair{p.gid, e.gid, p.score, e.score, p.score - e.score});
        }
        return out;
    }

    // Apply proposed swaps directly to a residency bitmap.
    static void apply_swaps(std::vector<uint8_t> &is_resident, const std::vector<SwapPair> &swaps) noexcept {
        for (const auto &sw : swaps) {
            if (sw.promote_gid < is_resident.size() && sw.evict_gid < is_resident.size()) {
                is_resident[sw.evict_gid]   = 0u;
                is_resident[sw.promote_gid] = 1u;
            }
        }
    }

    void reset() noexcept {
        std::fill(scores_.begin(), scores_.end(), 0.0f);
        std::fill(raw_hits_.begin(), raw_hits_.end(), 0u);
        current_scale_ = 1.0f;
        inv_scale_     = 1.0f;
        step_count_    = 0u;
        total_hits_    = 0u;
    }

    inline float score(uint32_t gid) const noexcept {
        return (gid < total_experts_) ? (scores_[gid] * current_scale_) : 0.0f;
    }

    inline float log_score(uint32_t gid) const noexcept {
        return std::log1p(score(gid));
    }

    inline uint32_t raw_hits(uint32_t gid) const noexcept {
        return (gid < total_experts_) ? raw_hits_[gid] : 0u;
    }

    uint32_t total_experts() const noexcept { return total_experts_; }
    float    decay() const noexcept { return decay_; }
    uint32_t decay_period() const noexcept { return decay_period_; }
    uint64_t step_count() const noexcept { return step_count_; }
    uint64_t total_hits() const noexcept { return total_hits_; }

private:
    void renormalize() noexcept {
        for (float &s : scores_) {
            s *= current_scale_;
            if (s < 1e-30f) s = 0.0f;
        }
        current_scale_ = 1.0f;
        inv_scale_     = 1.0f;
    }

    uint32_t              total_experts_ = 0u;
    float                 decay_         = 0.93f;
    uint32_t              decay_period_  = 32u;
    float                 current_scale_ = 1.0f;
    float                 inv_scale_     = 1.0f;
    uint64_t              step_count_    = 0u;
    uint64_t              total_hits_    = 0u;
    std::vector<float>    scores_;
    std::vector<uint32_t> raw_hits_;
};

// =============================================================================
// 2. StreamPlanner: Analytic QuietBox 2 Push-vs-CPU Execution Splitter
// =============================================================================
enum class ExecTarget : uint8_t {
    CpuLane   = 0, // Execute cold misses concurrently on Zen 5 AVX-512 CPU lane (DDR5)
    PciePull  = 1, // Stream cold weights over 4x PCIe Gen4x4 into scratch GDDR6 & run on Tensix
    AsyncSwap = 2, // Permanently swap cold expert into GDDR6 resident pool via async DMA
};

constexpr const char *exec_target_name(ExecTarget t) noexcept {
    switch (t) {
        case ExecTarget::CpuLane:   return "cpu-lane";
        case ExecTarget::PciePull:  return "pcie-pull";
        case ExecTarget::AsyncSwap: return "async-swap";
    }
    return "unknown";
}

struct StreamHardwareConfig {
    double   pcie_agg_gb_s             = 28.65;  // 4x PCIe Gen4x4 aggregate host->device DMA (GB/s)
    double   cpu_lane_gb_s             = 36.0;   // Zen 5 AVX-512 sustained single-token streaming rate (GB/s)
    double   gddr6_agg_gb_s            = 1800.0; // 4x Blackhole GDDR6 aggregate bandwidth (GB/s)
    double   per_swap_overhead_ms      = 0.55;   // Fixed swap / descriptor launch latency overhead (ms)
    double   cpu_tok_compute_frac      = 0.25;   // Incremental CPU compute per extra token as fraction of 1-tok BW time
    double   dev_tok_compute_frac      = 0.02;   // Incremental 480-tile Tensix compute per extra token vs GDDR6 BW time
    uint32_t max_async_swaps_per_layer = 4u;     // Per-layer cap on persistent GDDR6 slot swaps
};

struct StreamPlan {
    ExecTarget primary_target   = ExecTarget::CpuLane;
    uint32_t   n_missed_total   = 0u;
    uint32_t   n_cpu_lane       = 0u;
    uint32_t   n_pcie_pull      = 0u;
    uint32_t   n_async_swap     = 0u;
    double     est_cpu_ms       = 0.0;
    double     est_dev_ms       = 0.0;
    double     est_makespan_ms  = 0.0;
    double     est_amortized_ms = 0.0;
    double     est_cpu_only_ms  = 0.0;
    double     est_dev_only_ms  = 0.0;
};

class StreamPlanner {
public:
    explicit StreamPlanner(StreamHardwareConfig cfg = {}) noexcept : cfg_(cfg) {}

    const StreamHardwareConfig &config() const noexcept { return cfg_; }

    // Per-expert Zen 5 AVX-512 execution time (ms) at `avg_toks_per_expert`.
    double cpu_expert_ms(double avg_toks_per_expert, size_t cpu_expert_bytes) const noexcept {
        if (cpu_expert_bytes == 0u || cfg_.cpu_lane_gb_s <= 0.0) return 0.0;
        const double toks = std::max(1.0, avg_toks_per_expert);
        const double bw_ms = static_cast<double>(cpu_expert_bytes) / (cfg_.cpu_lane_gb_s * 1.0e6);
        return bw_ms * (1.0 + cfg_.cpu_tok_compute_frac * (toks - 1.0));
    }

    // Per-expert 4x PCIe Gen4x4 DMA transfer time (ms).
    double pcie_transfer_ms(size_t dev_expert_bytes) const noexcept {
        if (dev_expert_bytes == 0u || cfg_.pcie_agg_gb_s <= 0.0) return 0.0;
        return static_cast<double>(dev_expert_bytes) / (cfg_.pcie_agg_gb_s * 1.0e6);
    }

    // Per-expert Blackhole GDDR6 + Tensix execution time (ms) at `avg_toks_per_expert`.
    double gddr6_exec_ms(double avg_toks_per_expert, size_t dev_expert_bytes) const noexcept {
        if (dev_expert_bytes == 0u || cfg_.gddr6_agg_gb_s <= 0.0) return 0.0;
        const double toks = std::max(1.0, avg_toks_per_expert);
        const double bw_ms = static_cast<double>(dev_expert_bytes) / (cfg_.gddr6_agg_gb_s * 1.0e6);
        return bw_ms * (1.0 + cfg_.dev_tok_compute_frac * (toks - 1.0));
    }

    // Analytic single-expert token count where PciePull matches CpuLane.
    double break_even_toks(size_t cpu_expert_bytes, size_t dev_expert_bytes) const noexcept {
        if (cpu_expert_bytes == 0u) return std::numeric_limits<double>::infinity();
        const double cpu_bw  = static_cast<double>(cpu_expert_bytes) / (cfg_.cpu_lane_gb_s * 1.0e6);
        const double dev_bw  = static_cast<double>(dev_expert_bytes) / (cfg_.gddr6_agg_gb_s * 1.0e6);
        const double pcie_ms = pcie_transfer_ms(dev_expert_bytes);
        const double slope   = cpu_bw * cfg_.cpu_tok_compute_frac - dev_bw * cfg_.dev_tok_compute_frac;
        if (slope <= 1e-12) return std::numeric_limits<double>::infinity();
        const double rhs = cfg_.per_swap_overhead_ms + pcie_ms + dev_bw - cpu_bw;
        return std::max(1.0, 1.0 + rhs / slope);
    }

    // Expected reuse steps above which persistent AsyncSwap beats repeated PciePull.
    double swap_break_even_reuse(size_t dev_expert_bytes) const noexcept {
        const double pcie_ms = pcie_transfer_ms(dev_expert_bytes);
        if (pcie_ms <= 1e-12) return std::numeric_limits<double>::infinity();
        return 1.0 + cfg_.per_swap_overhead_ms / pcie_ms;
    }

    // Decide per-layer split across CpuLane, PciePull, and AsyncSwap minimizing concurrent makespan.
    // `expected_reuse` is the predicted number of upcoming steps that will reuse the missed experts
    // (1.0 for one-shot prefill/transient miss; >= 3.0 for recurring decode misses).
    StreamPlan plan(uint32_t n_missed_experts,
                    double avg_toks_per_expert,
                    size_t cpu_expert_bytes,
                    size_t dev_expert_bytes,
                    double expected_reuse = 1.0) const noexcept {
        StreamPlan res{};
        res.n_missed_total = n_missed_experts;
        if (n_missed_experts == 0u) return res;

        const double t_cpu  = cpu_expert_ms(avg_toks_per_expert, cpu_expert_bytes);
        const double t_pcie = pcie_transfer_ms(dev_expert_bytes);
        const double t_dev  = gddr6_exec_ms(avg_toks_per_expert, dev_expert_bytes);
        const double reuse  = std::max(1.0, expected_reuse);

        const double pipe_min = std::min(t_pcie, t_dev);
        const double pipe_max = std::max(t_pcie, t_dev);

        auto pull_time = [&](uint32_t n_pull) noexcept -> double {
            if (n_pull == 0u) return 0.0;
            return cfg_.per_swap_overhead_ms + pipe_min + static_cast<double>(n_pull) * pipe_max;
        };

        auto swap_time_amort = [&](uint32_t n_swap) noexcept -> double {
            if (n_swap == 0u) return 0.0;
            const double per_exp = (cfg_.per_swap_overhead_ms + t_pcie) / reuse + t_dev;
            return static_cast<double>(n_swap) * per_exp;
        };

        auto swap_time_now = [&](uint32_t n_swap) noexcept -> double {
            if (n_swap == 0u) return 0.0;
            return static_cast<double>(n_swap) * (cfg_.per_swap_overhead_ms + t_pcie + t_dev);
        };

        res.est_cpu_only_ms = static_cast<double>(n_missed_experts) * t_cpu;
        res.est_dev_only_ms = pull_time(n_missed_experts);

        // Allow persistent AsyncSwap only when reuse is high enough to amortize swap overhead.
        const bool swap_economical = (reuse > 1.0) &&
            (((cfg_.per_swap_overhead_ms + t_pcie) / reuse + t_dev) < (t_pcie + t_dev));
        const uint32_t max_swaps = swap_economical
            ? std::min<uint32_t>(n_missed_experts, cfg_.max_async_swaps_per_layer)
            : 0u;

        double   best_obj  = std::numeric_limits<double>::infinity();
        uint32_t best_cpu  = n_missed_experts;
        uint32_t best_pull = 0u;
        uint32_t best_swap = 0u;

        auto consider = [&](uint32_t n_cpu, uint32_t n_pull, uint32_t n_swap) noexcept {
            const double cpu_ms = static_cast<double>(n_cpu) * t_cpu;
            const double dev_ms = pull_time(n_pull) + swap_time_amort(n_swap);
            const double obj    = std::max(cpu_ms, dev_ms);
            constexpr double kEps = 1e-9;
            const bool strictly_better = (obj + kEps < best_obj);
            const bool tie_prefer_less_dev =
                (std::fabs(obj - best_obj) <= kEps) &&
                ((n_swap < best_swap) || (n_swap == best_swap && n_pull < best_pull));
            if (strictly_better || tie_prefer_less_dev) {
                best_obj  = obj;
                best_cpu  = n_cpu;
                best_pull = n_pull;
                best_swap = n_swap;
            }
        };

        for (uint32_t n_swap = 0u; n_swap <= max_swaps; ++n_swap) {
            const uint32_t rem = n_missed_experts - n_swap;
            // Always test endpoints: all remaining on CPU, or all remaining on PciePull.
            consider(rem, 0u, n_swap);
            if (rem > 0u) {
                consider(0u, rem, n_swap);
                const double denom = t_cpu + pipe_max;
                if (denom > 1e-12) {
                    // Closed-form crossing point where cpu_ms(k) == dev_amort(rem - k, n_swap).
                    const double base = swap_time_amort(n_swap) + cfg_.per_swap_overhead_ms + pipe_min;
                    const double k_real = (base + static_cast<double>(rem) * pipe_max) / denom;
                    const double k_clamped = std::clamp(k_real, 0.0, static_cast<double>(rem));
                    const uint32_t k_lo = static_cast<uint32_t>(std::floor(k_clamped));
                    const uint32_t k_hi = static_cast<uint32_t>(std::ceil(k_clamped));
                    consider(k_lo, rem - k_lo, n_swap);
                    if (k_hi != k_lo && k_hi <= rem) {
                        consider(k_hi, rem - k_hi, n_swap);
                    }
                }
            }
        }

        res.n_cpu_lane       = best_cpu;
        res.n_pcie_pull      = best_pull;
        res.n_async_swap     = best_swap;
        res.est_cpu_ms       = static_cast<double>(best_cpu) * t_cpu;
        res.est_dev_ms       = pull_time(best_pull) + swap_time_now(best_swap);
        res.est_makespan_ms  = std::max(res.est_cpu_ms, res.est_dev_ms);
        res.est_amortized_ms = best_obj;

        // Primary target: highest assigned share (tie-breaking CpuLane -> PciePull -> AsyncSwap).
        if (best_cpu >= best_pull && best_cpu >= best_swap) {
            res.primary_target = ExecTarget::CpuLane;
        } else if (best_pull >= best_swap) {
            res.primary_target = ExecTarget::PciePull;
        } else {
            res.primary_target = ExecTarget::AsyncSwap;
        }
        return res;
    }

private:
    StreamHardwareConfig cfg_{};
};

// =============================================================================
// 3. NvmeColdArchive: 4096-Byte Aligned Tier-2 NVMe Cold Expert Archive
// =============================================================================
class AlignedBuffer {
public:
    static constexpr size_t kAlign = 4096u;

    AlignedBuffer() noexcept = default;

    explicit AlignedBuffer(size_t bytes) { resize(bytes); }

    ~AlignedBuffer() { release(); }

    AlignedBuffer(const AlignedBuffer &) = delete;
    AlignedBuffer &operator=(const AlignedBuffer &) = delete;

    AlignedBuffer(AlignedBuffer &&other) noexcept
        : ptr_(other.ptr_), size_(other.size_), cap_(other.cap_) {
        other.ptr_  = nullptr;
        other.size_ = 0u;
        other.cap_  = 0u;
    }

    AlignedBuffer &operator=(AlignedBuffer &&other) noexcept {
        if (this != &other) {
            release();
            ptr_        = other.ptr_;
            size_       = other.size_;
            cap_        = other.cap_;
            other.ptr_  = nullptr;
            other.size_ = 0u;
            other.cap_  = 0u;
        }
        return *this;
    }

    void resize(size_t bytes) {
        if (bytes == 0u) {
            size_ = 0u;
            return;
        }
        const size_t aligned = (bytes + kAlign - 1u) & ~(kAlign - 1u);
        if (aligned > cap_) {
            void *p = nullptr;
            if (::posix_memalign(&p, kAlign, aligned) != 0 || !p) {
                throw std::bad_alloc();
            }
            if (ptr_ && size_ > 0u) {
                std::memcpy(p, ptr_, std::min(size_, bytes));
            }
            release();
            ptr_ = static_cast<uint8_t *>(p);
            cap_ = aligned;
        }
        size_ = bytes;
    }

    uint8_t       *data() noexcept { return ptr_; }
    const uint8_t *data() const noexcept { return ptr_; }
    size_t         size() const noexcept { return size_; }
    size_t         capacity() const noexcept { return cap_; }

private:
    void release() noexcept {
        if (ptr_) {
            std::free(ptr_);
            ptr_ = nullptr;
        }
        size_ = 0u;
        cap_  = 0u;
    }

    uint8_t *ptr_  = nullptr;
    size_t   size_ = 0u;
    size_t   cap_  = 0u;
};

class NvmeColdArchive {
public:
    static constexpr size_t   kBlockAlign = 4096u;
    static constexpr uint64_t kMagic      = 0x454D564E3242514Dull; // "MQB2NVME"
    static constexpr uint32_t kVersion    = 1u;

    struct BlobEntry {
        uint64_t offset        = 0u; // 4096-aligned byte offset in archive file
        uint64_t raw_bytes     = 0u; // Exact logical expert payload length
        uint64_t aligned_bytes = 0u; // 4096-padded on-disk span
    };

    NvmeColdArchive() = default;
    ~NvmeColdArchive() { close(); }

    NvmeColdArchive(const NvmeColdArchive &) = delete;
    NvmeColdArchive &operator=(const NvmeColdArchive &) = delete;

    static constexpr size_t align_up(size_t n) noexcept {
        return (n + kBlockAlign - 1u) & ~(kBlockAlign - 1u);
    }

    static bool is_aligned_4k(const void *p) noexcept {
        return (reinterpret_cast<uintptr_t>(p) & (kBlockAlign - 1u)) == 0u;
    }

    // Open archive for read/write. Attempts O_DIRECT first (clean buffered fallback if unsupported).
    bool open(const std::string &path, bool create_truncate = true, bool prefer_direct = true) {
        std::unique_lock<std::shared_mutex> lk(mu_);
        close_unlocked();

        path_     = path;
        writable_ = true;

        int base_flags = O_RDWR | O_CLOEXEC;
        if (create_truncate) {
            base_flags |= O_CREAT | O_TRUNC;
        } else {
            base_flags |= O_CREAT;
        }

        // Always keep a buffered fallback descriptor (required on filesystems without O_DIRECT,
        // or when an unexpected EINVAL occurs on an unaligned transfer).
        buffered_fd_ = ::open(path_.c_str(), base_flags, 0644);
        if (buffered_fd_ < 0) {
            path_.clear();
            writable_ = false;
            return false;
        }

#ifdef O_DIRECT
        if (prefer_direct) {
            direct_fd_ = ::open(path_.c_str(), O_RDWR | O_DIRECT | O_CLOEXEC, 0644);
            // If filesystem rejects O_DIRECT (e.g., tmpfs -> EINVAL), direct_fd_ stays -1 cleanly.
        }
#else
        (void)prefer_direct;
#endif

        next_offset_ = kBlockAlign; // Reserve [0 .. 4096) for persisted archive header.
        index_.clear();
        index_dirty_ = false;

        if (!create_truncate) {
            load_index_unlocked();
        } else {
            write_header_unlocked(0u, 0u, 0u);
        }
        return true;
    }

    // Open an existing archive read-only and restore its on-disk expert index.
    bool open_readonly(const std::string &path, bool prefer_direct = true) {
        std::unique_lock<std::shared_mutex> lk(mu_);
        close_unlocked();

        path_     = path;
        writable_ = false;

        buffered_fd_ = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
        if (buffered_fd_ < 0) {
            path_.clear();
            return false;
        }

#ifdef O_DIRECT
        if (prefer_direct) {
            direct_fd_ = ::open(path_.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        }
#else
        (void)prefer_direct;
#endif

        next_offset_ = kBlockAlign;
        index_.clear();
        index_dirty_ = false;
        if (!load_index_unlocked()) {
            close_unlocked();
            return false;
        }
        return true;
    }

    void close() {
        std::unique_lock<std::shared_mutex> lk(mu_);
        if (writable_ && index_dirty_) {
            (void)save_index_unlocked();
        }
        close_unlocked();
    }

    // Persist index & header, flush storage, and advise kernel to drop page cache.
    bool flush() {
        std::unique_lock<std::shared_mutex> lk(mu_);
        if (buffered_fd_ < 0 || !writable_) return false;
        const bool ok = save_index_unlocked();
        const int sync_fd = (direct_fd_ >= 0) ? direct_fd_ : buffered_fd_;
        if (::fdatasync(sync_fd) != 0) return false;
        (void)::posix_fadvise(buffered_fd_, 0, 0, POSIX_FADV_DONTNEED);
        return ok;
    }

    // Write/overwrite an expert blob at a 4096-byte aligned offset.
    bool write_expert(uint32_t gid, const void *data, size_t bytes) {
        std::unique_lock<std::shared_mutex> lk(mu_);
        if (buffered_fd_ < 0 || !writable_) return false;
        if (bytes > 0u && !data) return false;

        if (bytes == 0u) {
            index_[gid]  = BlobEntry{0u, 0u, 0u};
            index_dirty_ = true;
            return true;
        }

        const size_t aligned_bytes = align_up(bytes);
        uint64_t off = next_offset_;
        auto it = index_.find(gid);
        const bool reuse_slot = (it != index_.end() && it->second.aligned_bytes >= aligned_bytes && it->second.offset >= kBlockAlign);
        if (reuse_slot) {
            off = it->second.offset;
        }

        bool wrote = false;
        if (direct_fd_ >= 0) {
            if (is_aligned_4k(data) && (bytes == aligned_bytes)) {
                wrote = pwrite_full(direct_fd_, data, aligned_bytes, static_cast<off_t>(off));
                if (wrote) direct_writes_.fetch_add(1u, std::memory_order_relaxed);
            } else {
                AlignedBuffer bounce(aligned_bytes);
                std::memcpy(bounce.data(), data, bytes);
                if (aligned_bytes > bytes) {
                    std::memset(bounce.data() + bytes, 0, aligned_bytes - bytes);
                }
                wrote = pwrite_full(direct_fd_, bounce.data(), aligned_bytes, static_cast<off_t>(off));
                if (wrote) direct_writes_.fetch_add(1u, std::memory_order_relaxed);
            }
        }

        if (!wrote) {
            if (bytes == aligned_bytes) {
                wrote = pwrite_full(buffered_fd_, data, aligned_bytes, static_cast<off_t>(off));
            } else {
                AlignedBuffer bounce(aligned_bytes);
                std::memcpy(bounce.data(), data, bytes);
                if (aligned_bytes > bytes) {
                    std::memset(bounce.data() + bytes, 0, aligned_bytes - bytes);
                }
                wrote = pwrite_full(buffered_fd_, bounce.data(), aligned_bytes, static_cast<off_t>(off));
            }
            if (!wrote) return false;
            fallback_writes_.fetch_add(1u, std::memory_order_relaxed);
            (void)::posix_fadvise(buffered_fd_, static_cast<off_t>(off),
                                  static_cast<off_t>(aligned_bytes), POSIX_FADV_DONTNEED);
        }

        if (!reuse_slot) {
            next_offset_ = off + aligned_bytes;
        }
        index_[gid]  = BlobEntry{off, bytes, aligned_bytes};
        index_dirty_ = true;
        return true;
    }

    // Thread-safe read of expert blob `gid` into `dst_aligned`.
    // Uses zero-copy O_DIRECT when `dst_aligned` and `bytes` are 4096-byte aligned;
    // falls back cleanly to aligned bounce or pread + POSIX_FADV_DONTNEED otherwise.
    bool read_expert(uint32_t gid, void *dst_aligned, size_t bytes) const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        if (buffered_fd_ < 0) return false;

        auto it = index_.find(gid);
        if (it == index_.end()) return false;
        const BlobEntry &entry = it->second;
        if (bytes != entry.raw_bytes) return false;
        if (bytes == 0u) return true;
        if (!dst_aligned) return false;

        const off_t  off           = static_cast<off_t>(entry.offset);
        const size_t aligned_bytes = static_cast<size_t>(entry.aligned_bytes);

        if (direct_fd_ >= 0) {
            if (is_aligned_4k(dst_aligned) && (bytes == aligned_bytes)) {
                if (pread_full(direct_fd_, dst_aligned, aligned_bytes, off)) {
                    direct_reads_.fetch_add(1u, std::memory_order_relaxed);
                    return true;
                }
            } else {
                AlignedBuffer bounce(aligned_bytes);
                if (pread_full(direct_fd_, bounce.data(), aligned_bytes, off)) {
                    std::memcpy(dst_aligned, bounce.data(), bytes);
                    direct_reads_.fetch_add(1u, std::memory_order_relaxed);
                    return true;
                }
            }
        }

        // Clean pread fallback + POSIX_FADV_DONTNEED to keep DDR5 page cache unpolluted.
        if (!pread_full(buffered_fd_, dst_aligned, bytes, off)) return false;
        (void)::posix_fadvise(buffered_fd_, off, static_cast<off_t>(aligned_bytes), POSIX_FADV_DONTNEED);
        fallback_reads_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    bool is_open() const noexcept {
        std::shared_lock<std::shared_mutex> lk(mu_);
        return buffered_fd_ >= 0;
    }

    bool using_direct_io() const noexcept {
        std::shared_lock<std::shared_mutex> lk(mu_);
        return direct_fd_ >= 0;
    }

    bool has_expert(uint32_t gid) const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        return index_.find(gid) != index_.end();
    }

    size_t expert_bytes(uint32_t gid) const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        auto it = index_.find(gid);
        return (it != index_.end()) ? static_cast<size_t>(it->second.raw_bytes) : 0u;
    }

    uint64_t expert_offset(uint32_t gid) const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        auto it = index_.find(gid);
        return (it != index_.end()) ? it->second.offset : 0u;
    }

    size_t num_experts() const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        return index_.size();
    }

    uint64_t direct_read_count() const noexcept { return direct_reads_.load(std::memory_order_relaxed); }
    uint64_t fallback_read_count() const noexcept { return fallback_reads_.load(std::memory_order_relaxed); }
    uint64_t direct_write_count() const noexcept { return direct_writes_.load(std::memory_order_relaxed); }
    uint64_t fallback_write_count() const noexcept { return fallback_writes_.load(std::memory_order_relaxed); }
    const std::string &path() const noexcept { return path_; }

private:
    struct DiskHeader {
        uint64_t magic        = kMagic;
        uint32_t version      = kVersion;
        uint32_t num_entries  = 0u;
        uint64_t index_offset = 0u;
        uint64_t index_bytes  = 0u;
        uint64_t data_end     = kBlockAlign;
    };

    struct DiskIndexRecord {
        uint32_t gid           = 0u;
        uint32_t pad           = 0u;
        uint64_t offset        = 0u;
        uint64_t raw_bytes     = 0u;
        uint64_t aligned_bytes = 0u;
    };

    static_assert(sizeof(DiskHeader) == 40u, "DiskHeader layout mismatch");
    static_assert(sizeof(DiskIndexRecord) == 32u, "DiskIndexRecord layout mismatch");

    static bool pwrite_full(int fd, const void *buf, size_t n, off_t off) noexcept {
        const uint8_t *p = static_cast<const uint8_t *>(buf);
        size_t done = 0u;
        while (done < n) {
            const ssize_t w = ::pwrite(fd, p + done, n - done, off + static_cast<off_t>(done));
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            done += static_cast<size_t>(w);
        }
        return true;
    }

    static bool pread_full(int fd, void *buf, size_t n, off_t off) noexcept {
        uint8_t *p = static_cast<uint8_t *>(buf);
        size_t done = 0u;
        while (done < n) {
            const ssize_t r = ::pread(fd, p + done, n - done, off + static_cast<off_t>(done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
    }

    bool write_aligned_block_unlocked(const void *aligned_buf, size_t aligned_bytes, uint64_t off) noexcept {
        if (direct_fd_ >= 0) {
            if (pwrite_full(direct_fd_, aligned_buf, aligned_bytes, static_cast<off_t>(off))) {
                return true;
            }
        }
        const bool ok = pwrite_full(buffered_fd_, aligned_buf, aligned_bytes, static_cast<off_t>(off));
        if (ok) {
            (void)::posix_fadvise(buffered_fd_, static_cast<off_t>(off),
                                  static_cast<off_t>(aligned_bytes), POSIX_FADV_DONTNEED);
        }
        return ok;
    }

    bool read_aligned_block_unlocked(void *aligned_buf, size_t aligned_bytes, uint64_t off) const noexcept {
        if (direct_fd_ >= 0) {
            if (pread_full(direct_fd_, aligned_buf, aligned_bytes, static_cast<off_t>(off))) {
                return true;
            }
        }
        const bool ok = pread_full(buffered_fd_, aligned_buf, aligned_bytes, static_cast<off_t>(off));
        if (ok) {
            (void)::posix_fadvise(buffered_fd_, static_cast<off_t>(off),
                                  static_cast<off_t>(aligned_bytes), POSIX_FADV_DONTNEED);
        }
        return ok;
    }

    bool write_header_unlocked(uint32_t num_entries, uint64_t index_offset, uint64_t index_bytes) {
        AlignedBuffer blk(kBlockAlign);
        std::memset(blk.data(), 0, kBlockAlign);
        DiskHeader hdr{};
        hdr.magic        = kMagic;
        hdr.version      = kVersion;
        hdr.num_entries  = num_entries;
        hdr.index_offset = index_offset;
        hdr.index_bytes  = index_bytes;
        hdr.data_end     = next_offset_;
        std::memcpy(blk.data(), &hdr, sizeof(hdr));
        return write_aligned_block_unlocked(blk.data(), kBlockAlign, 0u);
    }

    bool save_index_unlocked() {
        const uint32_t count = static_cast<uint32_t>(index_.size());
        const size_t raw_idx_bytes = static_cast<size_t>(count) * sizeof(DiskIndexRecord);
        const size_t aligned_idx_bytes = (raw_idx_bytes > 0u) ? align_up(raw_idx_bytes) : 0u;
        const uint64_t idx_off = (aligned_idx_bytes > 0u) ? next_offset_ : 0u;

        if (aligned_idx_bytes > 0u) {
            AlignedBuffer buf(aligned_idx_bytes);
            std::memset(buf.data(), 0, aligned_idx_bytes);
            size_t pos = 0u;
            for (const auto &kv : index_) {
                DiskIndexRecord rec{};
                rec.gid           = kv.first;
                rec.offset        = kv.second.offset;
                rec.raw_bytes     = kv.second.raw_bytes;
                rec.aligned_bytes = kv.second.aligned_bytes;
                std::memcpy(buf.data() + pos, &rec, sizeof(rec));
                pos += sizeof(rec);
            }
            if (!write_aligned_block_unlocked(buf.data(), aligned_idx_bytes, idx_off)) {
                return false;
            }
        }

        if (!write_header_unlocked(count, idx_off, raw_idx_bytes)) {
            return false;
        }
        index_dirty_ = false;
        return true;
    }

    bool load_index_unlocked() {
        struct stat st{};
        if (::fstat(buffered_fd_, &st) != 0 || static_cast<size_t>(st.st_size) < kBlockAlign) {
            return false;
        }
        AlignedBuffer blk(kBlockAlign);
        if (!read_aligned_block_unlocked(blk.data(), kBlockAlign, 0u)) {
            return false;
        }
        DiskHeader hdr{};
        std::memcpy(&hdr, blk.data(), sizeof(hdr));
        if (hdr.magic != kMagic || hdr.version != kVersion) {
            return false;
        }
        next_offset_ = std::max<uint64_t>(kBlockAlign, hdr.data_end);
        index_.clear();
        if (hdr.num_entries == 0u || hdr.index_bytes == 0u) {
            return true;
        }
        if (hdr.index_bytes != static_cast<uint64_t>(hdr.num_entries) * sizeof(DiskIndexRecord)) {
            return false;
        }
        const size_t aligned_idx_bytes = align_up(static_cast<size_t>(hdr.index_bytes));
        AlignedBuffer idx_buf(aligned_idx_bytes);
        if (!read_aligned_block_unlocked(idx_buf.data(), aligned_idx_bytes, hdr.index_offset)) {
            return false;
        }
        index_.reserve(hdr.num_entries);
        for (uint32_t i = 0u; i < hdr.num_entries; ++i) {
            DiskIndexRecord rec{};
            std::memcpy(&rec, idx_buf.data() + static_cast<size_t>(i) * sizeof(DiskIndexRecord), sizeof(rec));
            index_[rec.gid] = BlobEntry{rec.offset, rec.raw_bytes, rec.aligned_bytes};
        }
        return true;
    }

    void close_unlocked() noexcept {
        if (direct_fd_ >= 0) {
            ::close(direct_fd_);
            direct_fd_ = -1;
        }
        if (buffered_fd_ >= 0) {
            ::close(buffered_fd_);
            buffered_fd_ = -1;
        }
        writable_    = false;
        index_dirty_ = false;
        next_offset_ = kBlockAlign;
        index_.clear();
        path_.clear();
    }

    mutable std::shared_mutex              mu_;
    std::string                            path_;
    int                                    direct_fd_   = -1;
    int                                    buffered_fd_ = -1;
    bool                                   writable_    = false;
    bool                                   index_dirty_ = false;
    uint64_t                               next_offset_ = kBlockAlign;
    std::unordered_map<uint32_t, BlobEntry> index_;
    mutable std::atomic<uint64_t>          direct_reads_{0u};
    mutable std::atomic<uint64_t>          fallback_reads_{0u};
    mutable std::atomic<uint64_t>          direct_writes_{0u};
    mutable std::atomic<uint64_t>          fallback_writes_{0u};
};

} // namespace moduqb2
