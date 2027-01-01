// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Dynamic tt_aiclk & Temperature Prefill Pacer.
// Strictly read-only sysfs telemetry (/sys/class/hwmon/hwmon*, /sys/class/tenstorrent/tenstorrent!*):
// never opens character device nodes, safe to run concurrently with active Blackhole silicon workloads.
#pragma once

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace moduqb2 {

struct ThermalSnapshot {
    double   max_temp_c       = 0.0;
    double   min_aiclk_mhz    = 0.0;
    double   median_aiclk_mhz = 0.0;
    double   total_power_w    = 0.0;
    bool     any_trip         = false;
    uint32_t num_chips        = 0u;
};

struct PaceAction {
    uint32_t pause_ms                = 0u;
    double   recommended_chunk_scale = 1.0;
    bool     should_abort            = false;
};

class ThermalPacer {
public:
    static constexpr double kDefaultAbortTempC = 85.0;

    explicit ThermalPacer(std::string hwmon_root = "/sys/class/hwmon",
                          std::string tt_root    = "/sys/class/tenstorrent",
                          double abort_temp_c    = kDefaultAbortTempC)
        : hwmon_root_(std::move(hwmon_root)),
          tt_root_(std::move(tt_root)),
          abort_temp_c_(abort_temp_c) {
        discover_sysfs();
    }

    uint32_t num_chips() const noexcept { return static_cast<uint32_t>(chips_.size()); }
    double   abort_temp_c() const noexcept { return abort_temp_c_; }
    double   peak_temp_c() const noexcept { return peak_temp_c_; }
    double   aiclk_slope_mhz_per_s() const noexcept { return aiclk_slope_mhz_per_s_; }
    double   temp_slope_c_per_s() const noexcept { return temp_slope_c_per_s_; }
    const ThermalSnapshot &last_snapshot() const noexcept { return last_snapshot_; }

    // Read-only sysfs telemetry sample across all discovered Blackhole chips (zero heap allocs on hot path).
    ThermalSnapshot sample() const noexcept {
        bool dummy_new_trip = false;
        return sample_internal(dummy_new_trip);
    }

    // Track tt_aiclk slope and peak ASIC temperature; compute cooldown pause & chunk scale to keep
    // sustained 128K-1M prefills below hard_temp_c and away from the ARC 1/3 thermal cliff.
    // Sets should_abort = true immediately if max_temp_c >= 85.0 C (abort_temp_c_) or a new thermal trip occurs.
    PaceAction pace_prefill_chunk(double soft_temp_c = 74.0,
                                  double hard_temp_c = 80.0,
                                  uint32_t max_pause_ms = 2000u) noexcept {
        bool has_new_trip = false;
        const ThermalSnapshot snap = sample_internal(has_new_trip);
        const auto now = std::chrono::steady_clock::now();
        double dt_s = 0.0;
        if (has_prev_sample_) {
            dt_s = std::chrono::duration<double>(now - prev_sample_time_).count();
        }
        prev_sample_time_ = now;
        return evaluate_sample(snap, has_new_trip, dt_s, soft_temp_c, hard_temp_c, max_pause_ms);
    }

    // Deterministic control-law evaluation for an explicit snapshot + elapsed interval `dt_s`.
    // Useful for both live pacing and offline/unit-test verification of ramp & cliff trajectories.
    PaceAction evaluate_sample(const ThermalSnapshot &snap,
                               bool has_new_trip,
                               double dt_s,
                               double soft_temp_c = 74.0,
                               double hard_temp_c = 80.0,
                               uint32_t max_pause_ms = 2000u) noexcept {
        last_snapshot_ = snap;
        if (snap.max_temp_c > peak_temp_c_) {
            peak_temp_c_ = snap.max_temp_c;
        }
        if (snap.median_aiclk_mhz > baseline_aiclk_mhz_) {
            baseline_aiclk_mhz_ = snap.median_aiclk_mhz;
        }
        if (snap.min_aiclk_mhz > baseline_aiclk_mhz_) {
            baseline_aiclk_mhz_ = snap.min_aiclk_mhz;
        }

        if (has_prev_sample_ && dt_s >= 1e-3) {
            const double raw_clk_slope  = (snap.min_aiclk_mhz - prev_min_aiclk_mhz_) / dt_s;
            const double raw_temp_slope = (snap.max_temp_c - prev_max_temp_c_) / dt_s;
            if (!has_slope_) {
                aiclk_slope_mhz_per_s_ = raw_clk_slope;
                temp_slope_c_per_s_    = raw_temp_slope;
                has_slope_             = true;
            } else {
                // Fast-attack EMA for sharp ARC clock drops; smooth otherwise.
                const double clk_alpha = (raw_clk_slope < -25.0) ? 0.75 : 0.50;
                aiclk_slope_mhz_per_s_ = clk_alpha * raw_clk_slope + (1.0 - clk_alpha) * aiclk_slope_mhz_per_s_;
                temp_slope_c_per_s_    = 0.50 * raw_temp_slope + 0.50 * temp_slope_c_per_s_;
            }
        }
        prev_min_aiclk_mhz_ = snap.min_aiclk_mhz;
        prev_max_temp_c_    = snap.max_temp_c;
        has_prev_sample_    = true;

        // Hard safety abort: >= 85 C or any new thermal trip counted since pacer init.
        if (snap.max_temp_c >= abort_temp_c_ || has_new_trip) {
            return PaceAction{max_pause_ms, 0.25, true};
        }

        // Clock drop fraction relative to nominal/baseline tt_aiclk (typically 1350 MHz).
        // Only treat clock drops as ARC thermal throttling once silicon is warm (>= thermal_clk_guard_c);
        // cool idle P-state transitions (e.g. 1350 -> 800 MHz at 45-55 C) must not trigger false pauses.
        const double thermal_clk_guard_c = std::min(soft_temp_c - 4.0, 70.0);
        const bool   warm_for_clk_guard  = (snap.max_temp_c >= thermal_clk_guard_c);
        const double clk_drop_frac = (warm_for_clk_guard && baseline_aiclk_mhz_ > 100.0 && snap.min_aiclk_mhz > 0.0)
                                         ? std::max(0.0, (baseline_aiclk_mhz_ - snap.min_aiclk_mhz) / baseline_aiclk_mhz_)
                                         : 0.0;
        const bool clk_dropping   = warm_for_clk_guard && (aiclk_slope_mhz_per_s_ < -20.0);
        const bool near_arc_cliff = warm_for_clk_guard &&
                                    ((clk_drop_frac >= 0.15) || (aiclk_slope_mhz_per_s_ <= -80.0));

        // Short-horizon predictive thermal lead when silicon is actively heating.
        const double lead_c     = (temp_slope_c_per_s_ > 0.5) ? std::min(4.0, temp_slope_c_per_s_) : 0.0;
        const double eff_temp_c = snap.max_temp_c + lead_c;

        // Regime A: Cool silicon & stable clocks -> full speed, zero pause.
        if (snap.max_temp_c < soft_temp_c && eff_temp_c < soft_temp_c && !clk_dropping && !near_arc_cliff) {
            return PaceAction{0u, 1.0, false};
        }

        // Regime C: Hard thermal ceiling or deep ARC throttle (>= 30% clock drop) -> strong cooldown.
        if (snap.max_temp_c >= hard_temp_c || eff_temp_c >= hard_temp_c || clk_drop_frac >= 0.30) {
            const double temp_over = std::clamp((snap.max_temp_c - hard_temp_c) /
                                                    std::max(1.0, abort_temp_c_ - hard_temp_c),
                                                0.0, 1.0);
            const double eff_over  = std::clamp((eff_temp_c - hard_temp_c) /
                                                    std::max(1.0, abort_temp_c_ - hard_temp_c),
                                                0.0, 1.0);
            const double clk_over  = std::clamp((clk_drop_frac - 0.25) / 0.35, 0.0, 1.0);
            const double severity  = std::max({temp_over, eff_over, clk_over});

            const uint32_t pause = std::min<uint32_t>(
                max_pause_ms,
                static_cast<uint32_t>(std::lround((0.50 + 0.50 * severity) * static_cast<double>(max_pause_ms))));
            const double scale = std::clamp(0.50 - 0.25 * severity, 0.25, 0.50);
            return PaceAction{pause, scale, false};
        }

        // Regime B: Smooth proportional ramp between soft_temp_c and hard_temp_c (or early clock droop).
        const double span   = std::max(1.0, hard_temp_c - soft_temp_c);
        const double u_temp = std::clamp((eff_temp_c - soft_temp_c) / span, 0.0, 1.0);
        const double u_cfr  = std::clamp(clk_drop_frac / 0.30, 0.0, 1.0);
        const double u_cslp = std::clamp((-aiclk_slope_mhz_per_s_ - 20.0) / 100.0, 0.0, 1.0);
        const double u_clk  = std::max(u_cfr, u_cslp);
        const double u      = std::clamp(std::max(u_temp, u_clk) + 0.25 * std::min(u_temp, u_clk), 0.0, 1.0);

        const uint32_t pause = std::min<uint32_t>(
            max_pause_ms,
            static_cast<uint32_t>(std::lround(u * u * 0.50 * static_cast<double>(max_pause_ms))));
        const double scale = std::clamp(1.0 - 0.50 * u, 0.50, 1.0);
        return PaceAction{pause, scale, false};
    }

    void reset_history() noexcept {
        has_prev_sample_       = false;
        has_slope_             = false;
        prev_min_aiclk_mhz_    = 0.0;
        prev_max_temp_c_       = 0.0;
        baseline_aiclk_mhz_    = 0.0;
        peak_temp_c_           = 0.0;
        aiclk_slope_mhz_per_s_ = 0.0;
        temp_slope_c_per_s_    = 0.0;
        last_snapshot_         = ThermalSnapshot{};
    }

private:
    struct ChipSysfs {
        uint32_t    chip_index     = 0u;
        std::string temp_path;     // .../hwmonN/temp1_input  (mC)
        std::string power_path;    // .../hwmonN/power1_input (uW)
        std::string aiclk_path;    // .../tenstorrent!I/tt_aiclk (MHz)
        std::string trip_path;     // .../tenstorrent!I/tt_therm_trip_count
        uint64_t    baseline_trips = 0u;
        bool        has_baseline   = false;
    };

    static bool read_sysfs_str(const std::string &path, char *buf, size_t cap) noexcept {
        if (path.empty() || !buf || cap < 2u) return false;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        const ssize_t n = ::read(fd, buf, cap - 1u);
        ::close(fd);
        if (n <= 0) return false;
        size_t len = static_cast<size_t>(n);
        while (len > 0u && (buf[len - 1u] == '\n' || buf[len - 1u] == '\r' ||
                            buf[len - 1u] == ' '  || buf[len - 1u] == '\t')) {
            --len;
        }
        buf[len] = '\0';
        return len > 0u;
    }

    static bool read_sysfs_double(const std::string &path, double &out) noexcept {
        char buf[64];
        if (!read_sysfs_str(path, buf, sizeof(buf))) return false;
        char *end = nullptr;
        const double v = std::strtod(buf, &end);
        if (end == buf || !std::isfinite(v)) return false;
        out = v;
        return true;
    }

    static bool read_sysfs_u64(const std::string &path, uint64_t &out) noexcept {
        char buf[64];
        if (!read_sysfs_str(path, buf, sizeof(buf))) return false;
        char *end = nullptr;
        const unsigned long long v = std::strtoull(buf, &end, 10);
        if (end == buf) return false;
        out = static_cast<uint64_t>(v);
        return true;
    }

    void discover_sysfs() {
        namespace fs = std::filesystem;
        chips_.clear();

        // 1. Discover all hwmon entries named "blackhole", indexed by canonical PCI device name.
        std::unordered_map<std::string, fs::path> hwmon_by_pci;
        std::vector<fs::path> hwmon_ordered;
        std::error_code ec;
        if (fs::exists(hwmon_root_, ec) && fs::is_directory(hwmon_root_, ec)) {
            std::vector<fs::path> entries;
            for (const auto &ent : fs::directory_iterator(hwmon_root_, ec)) {
                const std::string fname = ent.path().filename().string();
                if (fname.rfind("hwmon", 0u) == 0u) {
                    entries.push_back(ent.path());
                }
            }
            std::sort(entries.begin(), entries.end());
            for (const auto &hpath : entries) {
                char name_buf[64];
                if (!read_sysfs_str((hpath / "name").string(), name_buf, sizeof(name_buf))) continue;
                if (std::string(name_buf) != "blackhole") continue;
                hwmon_ordered.push_back(hpath);
                const fs::path dev_link = hpath / "device";
                std::error_code cec;
                const fs::path dev_real = fs::canonical(dev_link, cec);
                if (!cec) {
                    hwmon_by_pci[dev_real.filename().string()] = hpath;
                }
            }
        }

        // 2. Discover /sys/class/tenstorrent/tenstorrent!I entries in chip-index order.
        struct RawTt {
            uint32_t index;
            fs::path path;
        };
        std::vector<RawTt> tt_entries;
        if (fs::exists(tt_root_, ec) && fs::is_directory(tt_root_, ec)) {
            for (const auto &ent : fs::directory_iterator(tt_root_, ec)) {
                const std::string fname = ent.path().filename().string();
                constexpr const char kPrefix[] = "tenstorrent!";
                constexpr size_t kPrefixLen = sizeof(kPrefix) - 1u;
                if (fname.rfind(kPrefix, 0u) != 0u) continue;
                const std::string idx_str = fname.substr(kPrefixLen);
                if (idx_str.empty()) continue;
                char *end = nullptr;
                const unsigned long idx = std::strtoul(idx_str.c_str(), &end, 10);
                if (end == idx_str.c_str() || *end != '\0') continue;
                tt_entries.push_back(RawTt{static_cast<uint32_t>(idx), ent.path()});
            }
        }
        std::sort(tt_entries.begin(), tt_entries.end(),
                  [](const RawTt &a, const RawTt &b) { return a.index < b.index; });

        chips_.reserve(tt_entries.size());
        for (size_t i = 0u; i < tt_entries.size(); ++i) {
            ChipSysfs c{};
            c.chip_index = tt_entries[i].index;
            c.aiclk_path = (tt_entries[i].path / "tt_aiclk").string();
            c.trip_path  = (tt_entries[i].path / "tt_therm_trip_count").string();

            fs::path matched_hwmon;
            std::error_code cec;
            const fs::path dev_real = fs::canonical(tt_entries[i].path / "device", cec);
            if (!cec) {
                auto it = hwmon_by_pci.find(dev_real.filename().string());
                if (it != hwmon_by_pci.end()) {
                    matched_hwmon = it->second;
                }
            }
            if (matched_hwmon.empty() && i < hwmon_ordered.size()) {
                matched_hwmon = hwmon_ordered[i];
            }
            if (!matched_hwmon.empty()) {
                c.temp_path  = (matched_hwmon / "temp1_input").string();
                c.power_path = (matched_hwmon / "power1_input").string();
            }

            uint64_t trips0 = 0u;
            if (read_sysfs_u64(c.trip_path, trips0)) {
                c.baseline_trips = trips0;
                c.has_baseline   = true;
            }
            chips_.push_back(std::move(c));
        }

        // If no tenstorrent!I entries existed (e.g. hwmon-only environment), still expose discovered blackhole hwmons.
        if (chips_.empty() && !hwmon_ordered.empty()) {
            for (size_t i = 0u; i < hwmon_ordered.size(); ++i) {
                ChipSysfs c{};
                c.chip_index = static_cast<uint32_t>(i);
                c.temp_path  = (hwmon_ordered[i] / "temp1_input").string();
                c.power_path = (hwmon_ordered[i] / "power1_input").string();
                chips_.push_back(std::move(c));
            }
        }
    }

    ThermalSnapshot sample_internal(bool &out_has_new_trip) const noexcept {
        ThermalSnapshot snap{};
        snap.num_chips = static_cast<uint32_t>(chips_.size());
        out_has_new_trip = false;
        if (chips_.empty()) return snap;

        double aiclks_stack[32];
        std::vector<double> aiclks_heap;
        const bool use_stack = (chips_.size() <= 32u);
        if (!use_stack) aiclks_heap.reserve(chips_.size());
        size_t n_clks = 0u;

        double max_temp    = 0.0;
        bool   got_temp    = false;
        double min_clk     = 0.0;
        bool   got_clk     = false;
        double sum_power_w = 0.0;

        for (const auto &c : chips_) {
            double raw_mc = 0.0;
            if (read_sysfs_double(c.temp_path, raw_mc)) {
                const double temp_c = raw_mc / 1000.0;
                if (!got_temp || temp_c > max_temp) {
                    max_temp = temp_c;
                    got_temp = true;
                }
            }
            double raw_uw = 0.0;
            if (read_sysfs_double(c.power_path, raw_uw)) {
                sum_power_w += raw_uw / 1.0e6;
            }
            double clk_mhz = 0.0;
            if (read_sysfs_double(c.aiclk_path, clk_mhz)) {
                if (use_stack) {
                    aiclks_stack[n_clks++] = clk_mhz;
                } else {
                    aiclks_heap.push_back(clk_mhz);
                    ++n_clks;
                }
                if (!got_clk || clk_mhz < min_clk) {
                    min_clk = clk_mhz;
                    got_clk = true;
                }
            }
            uint64_t trips = 0u;
            if (read_sysfs_u64(c.trip_path, trips)) {
                if (trips > 0u) snap.any_trip = true;
                if ((c.has_baseline && trips > c.baseline_trips) || (!c.has_baseline && trips > 0u)) {
                    out_has_new_trip = true;
                    snap.any_trip    = true;
                }
            }
        }

        snap.max_temp_c    = got_temp ? max_temp : 0.0;
        snap.min_aiclk_mhz = got_clk ? min_clk : 0.0;
        snap.total_power_w = sum_power_w;

        if (n_clks > 0u) {
            double *arr = use_stack ? aiclks_stack : aiclks_heap.data();
            std::sort(arr, arr + n_clks);
            if ((n_clks & 1u) != 0u) {
                snap.median_aiclk_mhz = arr[n_clks / 2u];
            } else {
                snap.median_aiclk_mhz = 0.5 * (arr[n_clks / 2u - 1u] + arr[n_clks / 2u]);
            }
        }
        return snap;
    }

    std::string                 hwmon_root_;
    std::string                 tt_root_;
    double                      abort_temp_c_ = kDefaultAbortTempC;
    std::vector<ChipSysfs>      chips_;

    bool                                  has_prev_sample_       = false;
    bool                                  has_slope_             = false;
    std::chrono::steady_clock::time_point prev_sample_time_{};
    double                                prev_min_aiclk_mhz_    = 0.0;
    double                                prev_max_temp_c_       = 0.0;
    double                                baseline_aiclk_mhz_    = 0.0;
    double                                peak_temp_c_           = 0.0;
    double                                aiclk_slope_mhz_per_s_ = 0.0;
    double                                temp_slope_c_per_s_    = 0.0;
    ThermalSnapshot                       last_snapshot_{};
};

} // namespace moduqb2
