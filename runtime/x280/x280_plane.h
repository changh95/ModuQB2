// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Host Control Plane, Lockless Q2Queue, Thermal Power Manager, Parity Reference
// Kernels, and 16-Core Simulated Mailbox Executor for Blackhole SiFive X280 (M3.2).
#pragma once

#include "x280_abi.h"
#include "x280_mailbox.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#ifndef TT_POWER_FLAG_MAX_AI_CLK
#define TT_POWER_FLAG_MAX_AI_CLK        (1U << 0)
#endif
#ifndef TT_POWER_FLAG_MRISC_PHY_WAKEUP
#define TT_POWER_FLAG_MRISC_PHY_WAKEUP  (1U << 1)
#endif
#ifndef TT_POWER_FLAG_TENSIX_ENABLE
#define TT_POWER_FLAG_TENSIX_ENABLE     (1U << 2)
#endif
#ifndef TT_POWER_FLAG_L2CPU_ENABLE
#define TT_POWER_FLAG_L2CPU_ENABLE      (1U << 3)
#endif

namespace moduqb2::x280 {

// -----------------------------------------------------------------------------
// Lockless cacheline-aligned SPSC ring buffer (Q2Queue<T, Capacity>).
// Uses acquire/release atomics and cached shadow indices to avoid cross-core
// cacheline bouncing on hot producer/consumer streaming paths.
// -----------------------------------------------------------------------------
template <typename T, size_t Capacity>
class alignas(X280_CACHELINE_BYTES) Q2Queue {
    static_assert(Capacity >= 2u && (Capacity & (Capacity - 1u)) == 0u,
                  "Q2Queue Capacity must be a power of 2 >= 2");
    static_assert(std::is_trivially_copyable_v<T>,
                  "Q2Queue element type must be trivially copyable");

public:
    static constexpr size_t kCapacity = Capacity;
    static constexpr size_t kMask     = Capacity - 1u;

    Q2Queue() noexcept = default;
    Q2Queue(const Q2Queue &) = delete;
    Q2Queue &operator=(const Q2Queue &) = delete;

    static constexpr size_t capacity() noexcept { return kCapacity; }

    void reset() noexcept {
        head_.store(0u, std::memory_order_relaxed);
        cached_tail_ = 0u;
        tail_.store(0u, std::memory_order_relaxed);
        cached_head_ = 0u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    bool try_push(const T &item) noexcept {
        const uint64_t h = head_.load(std::memory_order_relaxed);
        if (h - cached_tail_ >= kCapacity) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            if (h - cached_tail_ >= kCapacity) {
                return false;
            }
        }
        ring_[h & kMask] = item;
        head_.store(h + 1u, std::memory_order_release);
        return true;
    }

    bool try_pop(T &out) noexcept {
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        if (cached_head_ == t) {
            cached_head_ = head_.load(std::memory_order_acquire);
            if (cached_head_ == t) {
                return false;
            }
        }
        out = ring_[t & kMask];
        tail_.store(t + 1u, std::memory_order_release);
        return true;
    }

    size_t try_push_batch(const T *items, size_t count) noexcept {
        if (count == 0u || items == nullptr) return 0u;
        const uint64_t h = head_.load(std::memory_order_relaxed);
        uint64_t avail = kCapacity - (h - cached_tail_);
        if (avail < count) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            avail = kCapacity - (h - cached_tail_);
            if (avail == 0u) return 0u;
        }
        const size_t n = (count < avail) ? count : static_cast<size_t>(avail);
        const size_t pos = static_cast<size_t>(h & kMask);
        const size_t first = std::min(n, kCapacity - pos);
        std::memcpy(&ring_[pos], items, first * sizeof(T));
        if (n > first) {
            std::memcpy(&ring_[0], items + first, (n - first) * sizeof(T));
        }
        head_.store(h + n, std::memory_order_release);
        return n;
    }

    size_t try_pop_batch(T *out, size_t max_count) noexcept {
        if (max_count == 0u || out == nullptr) return 0u;
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        uint64_t avail = cached_head_ - t;
        if (avail < max_count) {
            cached_head_ = head_.load(std::memory_order_acquire);
            avail = cached_head_ - t;
            if (avail == 0u) return 0u;
        }
        const size_t n = (max_count < avail) ? max_count : static_cast<size_t>(avail);
        const size_t pos = static_cast<size_t>(t & kMask);
        const size_t first = std::min(n, kCapacity - pos);
        std::memcpy(out, &ring_[pos], first * sizeof(T));
        if (n > first) {
            std::memcpy(out + first, &ring_[0], (n - first) * sizeof(T));
        }
        tail_.store(t + n, std::memory_order_release);
        return n;
    }

    size_t size_approx() const noexcept {
        const uint64_t h = head_.load(std::memory_order_acquire);
        const uint64_t t = tail_.load(std::memory_order_acquire);
        return (h >= t) ? static_cast<size_t>(h - t) : 0u;
    }

    bool empty() const noexcept { return size_approx() == 0u; }
    bool full() const noexcept  { return size_approx() >= kCapacity; }

private:
    alignas(X280_CACHELINE_BYTES) std::atomic<uint64_t> head_{0u};
    uint64_t cached_tail_ = 0u;

    alignas(X280_CACHELINE_BYTES) std::atomic<uint64_t> tail_{0u};
    uint64_t cached_head_ = 0u;

    alignas(X280_CACHELINE_BYTES) std::array<T, kCapacity> ring_{};
};

// -----------------------------------------------------------------------------
// Thermal & Policy-Driven L2CPU Power Manager (TENSTORRENT_IOCTL_SET_POWER_STATE).
// Governs TT_POWER_FLAG_L2CPU_ENABLE (1U << 3) and active core masks [3:0] per chip:
//   - temp <  throttle_temp_c (78 C): allow policy's nominal L2CPU enable & core mask
//   - temp >= throttle_temp_c (78 C) and < gate_temp_c (82 C): force THERMAL_THROTTLE
//     with reduced active core mask (2/4 cores = 0x3)
//   - temp >= gate_temp_c (82 C): hard clock-gate (clear TT_POWER_FLAG_L2CPU_ENABLE)
// -----------------------------------------------------------------------------
struct X280PowerDecision {
    X280PowerPolicy effective_policy    = X280_POWER_POLICY_CLOCK_GATED;
    uint16_t        power_flags         = 0u;   // Includes TT_POWER_FLAG_L2CPU_ENABLE when allowed
    uint32_t        active_core_mask    = 0u;   // [3:0] active X280 cores per Blackhole ASIC
    bool            l2cpu_enabled       = false;
    bool            thermally_throttled = false;
};

class X280PowerManager {
public:
    static constexpr double   kDefaultThrottleTempC = 78.0;
    static constexpr double   kDefaultGateTempC     = 82.0;
    static constexpr uint32_t kFullCoreMask         = 0xFu; // 4/4 cores per chip
    static constexpr uint32_t kThrottledCoreMask    = 0x3u; // 2/4 cores per chip
    static constexpr uint16_t kL2CpuEnableFlag      = static_cast<uint16_t>(TT_POWER_FLAG_L2CPU_ENABLE);

    explicit X280PowerManager(X280PowerPolicy initial_policy = X280_POWER_POLICY_ON_DEMAND,
                              double throttle_temp_c         = kDefaultThrottleTempC,
                              double gate_temp_c             = kDefaultGateTempC) noexcept
        : requested_policy_(initial_policy),
          effective_policy_(initial_policy),
          throttle_temp_c_(throttle_temp_c),
          gate_temp_c_(gate_temp_c) {}

    void set_policy(X280PowerPolicy policy) noexcept { requested_policy_ = policy; }
    X280PowerPolicy requested_policy() const noexcept { return requested_policy_; }
    X280PowerPolicy effective_policy() const noexcept { return effective_policy_; }
    double throttle_temp_c() const noexcept { return throttle_temp_c_; }
    double gate_temp_c() const noexcept { return gate_temp_c_; }
    double last_temp_c() const noexcept { return last_temp_c_; }
    const X280PowerDecision &last_decision() const noexcept { return last_decision_; }

    X280PowerDecision evaluate(double asic_temp_c,
                               bool has_active_work = true,
                               uint16_t base_power_flags = 0u) noexcept {
        last_temp_c_ = asic_temp_c;
        X280PowerDecision dec{};
        const uint16_t cleared_base = static_cast<uint16_t>(base_power_flags & ~kL2CpuEnableFlag);

        // Policy CLOCK_GATED always disables L2CPU regardless of temperature.
        if (requested_policy_ == X280_POWER_POLICY_CLOCK_GATED) {
            dec.effective_policy    = X280_POWER_POLICY_CLOCK_GATED;
            dec.power_flags         = cleared_base;
            dec.active_core_mask    = 0u;
            dec.l2cpu_enabled       = false;
            dec.thermally_throttled = false;
            effective_policy_ = dec.effective_policy;
            last_decision_ = dec;
            return dec;
        }

        // ON_DEMAND gates L2CPU when idle.
        if (requested_policy_ == X280_POWER_POLICY_ON_DEMAND && !has_active_work) {
            dec.effective_policy    = X280_POWER_POLICY_CLOCK_GATED;
            dec.power_flags         = cleared_base;
            dec.active_core_mask    = 0u;
            dec.l2cpu_enabled       = false;
            dec.thermally_throttled = false;
            effective_policy_ = dec.effective_policy;
            last_decision_ = dec;
            return dec;
        }

        // Hard thermal ceiling (>= 82 C, below 85 C safety abort): force clock-gate.
        if (asic_temp_c >= gate_temp_c_) {
            dec.effective_policy    = X280_POWER_POLICY_CLOCK_GATED;
            dec.power_flags         = cleared_base;
            dec.active_core_mask    = 0u;
            dec.l2cpu_enabled       = false;
            dec.thermally_throttled = true;
            effective_policy_ = dec.effective_policy;
            last_decision_ = dec;
            return dec;
        }

        // Thermal throttle zone (>= 78 C and < 82 C) or explicit THERMAL_THROTTLE policy.
        if (asic_temp_c >= throttle_temp_c_ || requested_policy_ == X280_POWER_POLICY_THERMAL_THROTTLE) {
            dec.effective_policy    = X280_POWER_POLICY_THERMAL_THROTTLE;
            dec.power_flags         = static_cast<uint16_t>(cleared_base | kL2CpuEnableFlag);
            dec.active_core_mask    = kThrottledCoreMask;
            dec.l2cpu_enabled       = true;
            dec.thermally_throttled = true;
            effective_policy_ = dec.effective_policy;
            last_decision_ = dec;
            return dec;
        }

        // Cool silicon (< 78 C) with active ON_DEMAND or ALWAYS_ON: full 4-core L2CPU enabled.
        dec.effective_policy    = requested_policy_;
        dec.power_flags         = static_cast<uint16_t>(cleared_base | kL2CpuEnableFlag);
        dec.active_core_mask    = kFullCoreMask;
        dec.l2cpu_enabled       = true;
        dec.thermally_throttled = false;
        effective_policy_ = dec.effective_policy;
        last_decision_ = dec;
        return dec;
    }

    uint16_t compute_l2cpu_bitmask(double asic_temp_c,
                                   bool has_active_work = true,
                                   uint16_t base_power_flags = 0u) noexcept {
        return evaluate(asic_temp_c, has_active_work, base_power_flags).power_flags;
    }

private:
    X280PowerPolicy   requested_policy_ = X280_POWER_POLICY_ON_DEMAND;
    X280PowerPolicy   effective_policy_ = X280_POWER_POLICY_ON_DEMAND;
    double            throttle_temp_c_  = kDefaultThrottleTempC;
    double            gate_temp_c_      = kDefaultGateTempC;
    double            last_temp_c_      = 0.0;
    X280PowerDecision last_decision_{};
};

// -----------------------------------------------------------------------------
// Deterministic helpers & OCP E4M3FN / E2M1 math (bit-exact with x280_fw.cpp & kv_fp4.h)
// -----------------------------------------------------------------------------
namespace detail {

inline float splitmix_u01(uint32_t seed) noexcept {
    uint64_t z = static_cast<uint64_t>(seed) + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

inline float e4m3_to_f32_ref(uint8_t sc) noexcept {
    const uint32_t e = (static_cast<uint32_t>(sc) >> 3) & 15u;
    const uint32_t m = static_cast<uint32_t>(sc) & 7u;
    float v = 0.0f;
    if (e == 0u) {
        v = static_cast<float>(m) * 0.001953125f;
    } else if (e == 15u && m == 7u) {
        return std::bit_cast<float>(0x7FC00000u);
    } else {
        v = std::bit_cast<float>(((e + 120u) << 23) | (m << 20));
    }
    return (sc & 0x80u) ? -v : v;
}

inline uint8_t f32_to_e4m3_pos_ref(float v) noexcept {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 126u;
    if (v < 0.0146484375f) {
        const float scaled = v * 512.0f;
        int32_t q = static_cast<int32_t>(scaled);
        const float frac = scaled - static_cast<float>(q);
        if (frac > 0.5f || (frac == 0.5f && ((q & 1) != 0))) ++q;
        return static_cast<uint8_t>(std::clamp(q, 0, 8));
    }
    const uint32_t bits    = std::bit_cast<uint32_t>(v);
    const uint32_t lsb     = (bits >> 20) & 1u;
    const uint32_t rounded = bits + 0x7FFFFu + lsb;
    const int32_t  exp     = static_cast<int32_t>((rounded >> 23) & 0xFFu) - 120;
    const uint32_t man     = (rounded >> 20) & 7u;
    if (exp <= 0) return 8u;
    if (exp > 15 || (exp == 15 && man >= 7u)) return 126u;
    return static_cast<uint8_t>((static_cast<uint32_t>(exp) << 3) | man);
}

inline uint8_t quantize_e2m1_ref(float x, float inv_sc) noexcept {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = std::fabs(x) * inv_sc;
    uint8_t mag = 0u;
    if (ax >= 0.25f) {
        if (ax < 0.75f)      mag = 1u;
        else if (ax < 1.25f) mag = 2u;
        else if (ax < 1.75f) mag = 3u;
        else if (ax < 2.50f) mag = 4u;
        else if (ax < 3.50f) mag = 5u;
        else if (ax < 5.00f) mag = 6u;
        else                 mag = 7u;
    }
    return (mag == 0u) ? 0u : static_cast<uint8_t>(sign | mag);
}

inline constexpr float kE2m1Signed[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline uint64_t read_host_cycles() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

} // namespace detail

// -----------------------------------------------------------------------------
// Host Reference / Fallback Kernels (matching x280_fw.cpp bit-for-bit / FP32 tol)
// -----------------------------------------------------------------------------

// 1. Q2Queue 2-bit / 4-bit codebook LUT unpack (FP32 and U8 overloads).
inline uint32_t q2_lut_unpack_ref(const uint8_t *src, const float *lut,
                                  float *dst, uint32_t n_elems,
                                  uint32_t bits, float scale = 1.0f) noexcept {
    if (!src || !lut || !dst || (bits != 2u && bits != 4u)) {
        return X280_STATUS_ERR_INVALID_ARG;
    }
    if (bits == 2u) {
        for (uint32_t i = 0u; i < n_elems; ++i) {
            const uint8_t code = static_cast<uint8_t>((src[i >> 2] >> ((i & 3u) * 2u)) & 0x03u);
            dst[i] = lut[code] * scale;
        }
    } else {
        for (uint32_t i = 0u; i < n_elems; ++i) {
            const uint8_t code = static_cast<uint8_t>((src[i >> 1] >> ((i & 1u) * 4u)) & 0x0Fu);
            dst[i] = lut[code] * scale;
        }
    }
    return X280_STATUS_OK;
}

inline uint32_t q2_lut_unpack_ref(const uint8_t *src, const uint8_t *lut,
                                  uint8_t *dst, uint32_t n_elems,
                                  uint32_t bits) noexcept {
    if (!src || !lut || !dst || (bits != 2u && bits != 4u)) {
        return X280_STATUS_ERR_INVALID_ARG;
    }
    if (bits == 2u) {
        for (uint32_t i = 0u; i < n_elems; ++i) {
            const uint8_t code = static_cast<uint8_t>((src[i >> 2] >> ((i & 3u) * 2u)) & 0x03u);
            dst[i] = lut[code];
        }
    } else {
        for (uint32_t i = 0u; i < n_elems; ++i) {
            const uint8_t code = static_cast<uint8_t>((src[i >> 1] >> ((i & 1u) * 4u)) & 0x0Fu);
            dst[i] = lut[code];
        }
    }
    return X280_STATUS_OK;
}

// 2. MoE Router logits + bias + sigmoid top-k selection.
inline uint32_t router_topk_ref(const float *logits, const float *bias,
                                uint32_t n_experts, uint32_t top_k,
                                X280RouterTopKEntry *out,
                                uint32_t flags = X280_ROUTER_FLAG_NORMALIZE,
                                float route_scale = 1.0f) noexcept {
    if (!logits || !out || n_experts == 0u || top_k == 0u ||
        top_k > n_experts || top_k > X280_MAX_TOPK) {
        return X280_STATUS_ERR_INVALID_ARG;
    }
    struct Cand {
        uint32_t id;
        float    sel;
        float    w;
    };
    const bool post_sig = (flags & X280_ROUTER_FLAG_ADD_BIAS_POST_SIGMOID) != 0u;
    std::vector<Cand> cands(n_experts);
    for (uint32_t i = 0u; i < n_experts; ++i) {
        const float x = logits[i];
        const float b = bias ? bias[i] : 0.0f;
        float w = 0.0f;
        float s = 0.0f;
        if (bias != nullptr && post_sig) {
            w = 1.0f / (1.0f + std::exp(-x));
            s = w + b;
        } else {
            w = 1.0f / (1.0f + std::exp(-(x + b)));
            s = w;
        }
        cands[i] = Cand{i, s, w};
    }
    std::partial_sort(cands.begin(), cands.begin() + top_k, cands.end(),
                      [](const Cand &a, const Cand &b) {
                          if (a.sel != b.sel) return a.sel > b.sel;
                          return a.id < b.id;
                      });

    float norm_inv = 1.0f;
    if ((flags & X280_ROUTER_FLAG_NORMALIZE) != 0u) {
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) wsum += cands[k].w;
        if (wsum > 1e-20f) norm_inv = 1.0f / wsum;
    }
    const float gain = norm_inv * route_scale;
    for (uint32_t k = 0u; k < top_k; ++k) {
        out[k].expert_id = cands[k].id;
        out[k].weight    = cands[k].w * gain;
    }
    return X280_STATUS_OK;
}

// 3. Sinkhorn-Knopp iterative doubly-stochastic normalization.
inline uint32_t sinkhorn_ref(const float *src, float *dst,
                             uint32_t M, uint32_t N,
                             uint32_t n_iters = 20u,
                             float tau = 1.0f) noexcept {
    if (!src || !dst || M == 0u || N == 0u || !(tau > 0.0f)) {
        return X280_STATUS_ERR_INVALID_ARG;
    }
    if (n_iters == 0u) n_iters = 20u;
    const float inv_tau = 1.0f / tau;
    constexpr float kEps = 1e-12f;

    for (uint32_t r = 0u; r < M; ++r) {
        const float *srow = src + static_cast<size_t>(r) * N;
        float       *prow = dst + static_cast<size_t>(r) * N;
        float rmax = -std::numeric_limits<float>::infinity();
        for (uint32_t c = 0u; c < N; ++c) rmax = std::max(rmax, srow[c]);
        for (uint32_t c = 0u; c < N; ++c) {
            prow[c] = std::max(std::exp((srow[c] - rmax) * inv_tau), kEps);
        }
    }

    const float col_target = static_cast<float>(M) / static_cast<float>(N);
    std::vector<float> col_sum(N, 0.0f);

    for (uint32_t it = 0u; it < n_iters; ++it) {
        // Row normalization (sum == 1.0)
        for (uint32_t r = 0u; r < M; ++r) {
            float *prow = dst + static_cast<size_t>(r) * N;
            float rsum = 0.0f;
            for (uint32_t c = 0u; c < N; ++c) rsum += prow[c];
            const float inv = 1.0f / (rsum + kEps);
            for (uint32_t c = 0u; c < N; ++c) prow[c] *= inv;
        }
        // Column normalization (sum == M/N, == 1.0 when M == N)
        std::fill(col_sum.begin(), col_sum.end(), 0.0f);
        for (uint32_t r = 0u; r < M; ++r) {
            const float *prow = dst + static_cast<size_t>(r) * N;
            for (uint32_t c = 0u; c < N; ++c) col_sum[c] += prow[c];
        }
        for (uint32_t c = 0u; c < N; ++c) {
            col_sum[c] = col_target / (col_sum[c] + kEps);
        }
        for (uint32_t r = 0u; r < M; ++r) {
            float *prow = dst + static_cast<size_t>(r) * N;
            for (uint32_t c = 0u; c < N; ++c) prow[c] *= col_sum[c];
        }
    }
    return X280_STATUS_OK;
}

// 4. Temperature softmax + top-k / argmax token sampling.
inline uint32_t sampling_ref(const float *logits, uint32_t vocab_size,
                             uint32_t top_k, float temp, uint32_t rng_seed,
                             X280SampleOut &out) noexcept {
    if (!logits || vocab_size == 0u || top_k > X280_MAX_TOPK) {
        return X280_STATUS_ERR_INVALID_ARG;
    }
    out = X280SampleOut{};
    if (temp <= 0.0f || top_k == 1u) {
        uint32_t best_id = 0u;
        float best_val = logits[0];
        for (uint32_t i = 1u; i < vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id  = i;
            }
        }
        out.token_id = best_id;
        out.prob     = 1.0f;
        out.logit    = best_val;
        return X280_STATUS_OK;
    }

    if (top_k > 1u) {
        const uint32_t k_eff = std::min(top_k, vocab_size);
        struct Pair {
            uint32_t id;
            float    val;
        };
        std::vector<Pair> cands(vocab_size);
        for (uint32_t i = 0u; i < vocab_size; ++i) cands[i] = Pair{i, logits[i]};
        std::partial_sort(cands.begin(), cands.begin() + k_eff, cands.end(),
                          [](const Pair &a, const Pair &b) {
                              if (a.val != b.val) return a.val > b.val;
                              return a.id < b.id;
                          });
        const float max_l = cands[0].val;
        const float inv_t = 1.0f / temp;
        float probs[X280_MAX_TOPK];
        float sum_e = 0.0f;
        for (uint32_t k = 0u; k < k_eff; ++k) {
            probs[k] = std::exp((cands[k].val - max_l) * inv_t);
            sum_e += probs[k];
        }
        const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 1.0f;
        for (uint32_t k = 0u; k < k_eff; ++k) probs[k] *= inv_sum;

        const float u = detail::splitmix_u01(rng_seed);
        float cdf = 0.0f;
        uint32_t sel = k_eff - 1u;
        for (uint32_t k = 0u; k < k_eff; ++k) {
            cdf += probs[k];
            if (u < cdf) {
                sel = k;
                break;
            }
        }
        out.token_id = cands[sel].id;
        out.prob     = probs[sel];
        out.logit    = cands[sel].val;
        return X280_STATUS_OK;
    }

    // Full-vocab temperature softmax sampling.
    float max_l = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0u; i < vocab_size; ++i) max_l = std::max(max_l, logits[i]);
    const float inv_t = 1.0f / temp;
    float sum_e = 0.0f;
    for (uint32_t i = 0u; i < vocab_size; ++i) sum_e += std::exp((logits[i] - max_l) * inv_t);

    const float target = detail::splitmix_u01(rng_seed) * sum_e;
    float acc = 0.0f;
    uint32_t sel = vocab_size - 1u;
    float sel_e = std::exp((logits[sel] - max_l) * inv_t);
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        const float e = std::exp((logits[i] - max_l) * inv_t);
        acc += e;
        if (acc >= target) {
            sel   = i;
            sel_e = e;
            break;
        }
    }
    out.token_id = sel;
    out.prob     = sel_e / sum_e;
    out.logit    = logits[sel];
    return X280_STATUS_OK;
}

// 5. Mamba-2 SSD recurrent step:
//    h_t = exp(dt * A) * h_{t-1} + dt * B * x_t; y_t = C * h_t + D * x_t
inline uint32_t mamba2_step_ref(float *state, const float *x, float *y,
                                const float *dt_v, const float *a_v,
                                const float *b_v, const float *c_v, const float *d_v,
                                uint32_t n_heads, uint32_t head_dim, uint32_t d_state,
                                uint32_t n_groups = 0u) noexcept {
    if (!state || !x || !y || !dt_v || !a_v || !b_v || !c_v ||
        n_heads == 0u || head_dim == 0u || d_state == 0u) {
        return X280_STATUS_ERR_INVALID_ARG;
    }
    const uint32_t eff_groups = (n_groups == 0u) ? n_heads : n_groups;
    if ((n_heads % eff_groups) != 0u) return X280_STATUS_ERR_INVALID_ARG;
    const uint32_t heads_per_group = n_heads / eff_groups;

    for (uint32_t h = 0u; h < n_heads; ++h) {
        const float dt    = dt_v[h];
        const float decay = std::exp(dt * a_v[h]);
        const float dskip = d_v ? d_v[h] : 0.0f;
        const uint32_t g  = h / heads_per_group;
        const float *Bg   = b_v + static_cast<size_t>(g) * d_state;
        const float *Cg   = c_v + static_cast<size_t>(g) * d_state;
        const float *xh   = x   + static_cast<size_t>(h) * head_dim;
        float       *yh   = y   + static_cast<size_t>(h) * head_dim;
        float       *Hh   = state + static_cast<size_t>(h) * head_dim * d_state;

        for (uint32_t ch = 0u; ch < head_dim; ++ch) {
            const float xval = xh[ch];
            const float dx   = dt * xval;
            float *Hrow      = Hh + static_cast<size_t>(ch) * d_state;
            float acc = 0.0f;
            for (uint32_t n = 0u; n < d_state; ++n) {
                const float h_new = decay * Hrow[n] + dx * Bg[n];
                Hrow[n] = h_new;
                acc += Cg[n] * h_new;
            }
            yh[ch] = acc + dskip * xval;
        }
    }
    return X280_STATUS_OK;
}

inline uint32_t mamba2_step_ref(const X280Mamba2Params &p) noexcept {
    return mamba2_step_ref(
        reinterpret_cast<float *>(static_cast<uintptr_t>(p.state_addr)),
        reinterpret_cast<const float *>(static_cast<uintptr_t>(p.x_addr)),
        reinterpret_cast<float *>(static_cast<uintptr_t>(p.y_addr)),
        reinterpret_cast<const float *>(static_cast<uintptr_t>(p.dt_addr)),
        reinterpret_cast<const float *>(static_cast<uintptr_t>(p.a_addr)),
        reinterpret_cast<const float *>(static_cast<uintptr_t>(p.b_addr)),
        reinterpret_cast<const float *>(static_cast<uintptr_t>(p.c_addr)),
        reinterpret_cast<const float *>(static_cast<uintptr_t>(p.d_addr)),
        p.n_heads, p.head_dim, p.d_state, p.n_groups);
}

// 6. Gated DeltaNet recurrent step:
//    S_t = alpha * S_{t-1} + beta * k_t * (v_t - S_{t-1}^T k_t)
//    o_t = S_t^T q_t  (computed when q != nullptr && o != nullptr)
inline uint32_t gdn_step_ref(float *state, const float *q_all,
                             const float *k_all, const float *v_all, float *o_all,
                             const float *alpha_v, const float *beta_v,
                             uint32_t n_heads, uint32_t d_k, uint32_t d_v) noexcept {
    if (!state || !k_all || !v_all || !alpha_v || !beta_v ||
        n_heads == 0u || d_k == 0u || d_v == 0u) {
        return X280_STATUS_ERR_INVALID_ARG;
    }
    const bool do_out = (q_all != nullptr && o_all != nullptr);
    std::vector<float> pred(d_v, 0.0f);
    std::vector<float> delta(d_v, 0.0f);

    for (uint32_t h = 0u; h < n_heads; ++h) {
        float       *S = state + static_cast<size_t>(h) * d_k * d_v;
        const float *k = k_all + static_cast<size_t>(h) * d_k;
        const float *v = v_all + static_cast<size_t>(h) * d_v;
        const float *q = do_out ? (q_all + static_cast<size_t>(h) * d_k) : nullptr;
        float       *o = do_out ? (o_all + static_cast<size_t>(h) * d_v) : nullptr;
        const float alpha = alpha_v[h];
        const float beta  = beta_v[h];

        std::fill(pred.begin(), pred.end(), 0.0f);
        for (uint32_t i = 0u; i < d_k; ++i) {
            const float ki = k[i];
            const float *row = S + static_cast<size_t>(i) * d_v;
            for (uint32_t j = 0u; j < d_v; ++j) {
                pred[j] += ki * row[j];
            }
        }
        for (uint32_t j = 0u; j < d_v; ++j) {
            delta[j] = beta * (v[j] - pred[j]);
        }
        if (do_out) {
            std::fill(o, o + d_v, 0.0f);
        }
        for (uint32_t i = 0u; i < d_k; ++i) {
            const float ki = k[i];
            const float qi = do_out ? q[i] : 0.0f;
            float *row = S + static_cast<size_t>(i) * d_v;
            for (uint32_t j = 0u; j < d_v; ++j) {
                const float s_new = alpha * row[j] + ki * delta[j];
                row[j] = s_new;
                if (do_out) {
                    o[j] += qi * s_new;
                }
            }
        }
    }
    return X280_STATUS_OK;
}

inline uint32_t gdn_step_ref(const X280GdnParams &p) noexcept {
    return gdn_step_ref(
        reinterpret_cast<float *>(static_cast<uintptr_t>(p.state_addr)),
        reinterpret_cast<const float *>(static_cast<uintptr_t>(p.q_addr)),
        reinterpret_cast<const float *>(static_cast<uintptr_t>(p.k_addr)),
        reinterpret_cast<const float *>(static_cast<uintptr_t>(p.v_addr)),
        reinterpret_cast<float *>(static_cast<uintptr_t>(p.o_addr)),
        reinterpret_cast<const float *>(static_cast<uintptr_t>(p.alpha_addr)),
        reinterpret_cast<const float *>(static_cast<uintptr_t>(p.beta_addr)),
        p.n_heads, p.d_k, p.d_v);
}

// 7. Depthwise causal ShortConv1d (k = 4) state shift & dot update (Inkling-2-Mini).
inline uint32_t shortconv4_step_ref(float *state3d, const float *weight4d,
                                    const float *bias, const float *x, float *y,
                                    uint32_t d_model, bool apply_silu = false) noexcept {
    if (!state3d || !weight4d || !x || !y || d_model == 0u) {
        return X280_STATUS_ERR_INVALID_ARG;
    }
    float       *s0 = state3d;
    float       *s1 = state3d + d_model;
    float       *s2 = state3d + 2u * d_model;
    const float *w0 = weight4d;
    const float *w1 = weight4d + d_model;
    const float *w2 = weight4d + 2u * d_model;
    const float *w3 = weight4d + 3u * d_model;

    for (uint32_t c = 0u; c < d_model; ++c) {
        const float v0 = s0[c];
        const float v1 = s1[c];
        const float v2 = s2[c];
        const float xt = x[c];
        float acc = bias ? bias[c] : 0.0f;
        acc += w0[c] * v0 + w1[c] * v1 + w2[c] * v2 + w3[c] * xt;
        if (apply_silu) {
            acc = acc / (1.0f + std::exp(-acc));
        }
        y[c]  = acc;
        s0[c] = v1;
        s1[c] = v2;
        s2[c] = xt;
    }
    return X280_STATUS_OK;
}

inline uint32_t shortconv4_step_ref(const X280ShortConvParams &p) noexcept {
    if (p.kernel_size != X280_SHORTCONV_K) return X280_STATUS_ERR_INVALID_ARG;
    return shortconv4_step_ref(
        reinterpret_cast<float *>(static_cast<uintptr_t>(p.state_addr)),
        reinterpret_cast<const float *>(static_cast<uintptr_t>(p.weight_addr)),
        reinterpret_cast<const float *>(static_cast<uintptr_t>(p.bias_addr)),
        reinterpret_cast<const float *>(static_cast<uintptr_t>(p.x_addr)),
        reinterpret_cast<float *>(static_cast<uintptr_t>(p.y_addr)),
        p.d_model, p.apply_silu != 0u);
}

// 8. Async 8-token KV E4M3FN + E2M1 quantize/pack into kKvFp4-compatible rows
//    (288 B/row for head_dim = 512: 256 B nibbles + 32 B E4M3FN scales).
inline uint32_t kv_flush8_pack_ref(const float *src, uint8_t *dst,
                                   uint32_t n_tokens = X280_KV_FLUSH_GROUP_TOKS,
                                   uint32_t head_dim = 512u) noexcept {
    if (!src || !dst || n_tokens == 0u || head_dim == 0u ||
        (head_dim % X280_KV_FP4_GROUP_ELEMS) != 0u) {
        return X280_STATUS_ERR_INVALID_ARG;
    }
    const uint32_t n_groups  = head_dim / X280_KV_FP4_GROUP_ELEMS;
    const uint32_t nib_bytes = n_groups * 8u;
    const uint32_t row_bytes = nib_bytes + n_groups;

    for (uint32_t t = 0u; t < n_tokens; ++t) {
        const float *srow   = src + static_cast<size_t>(t) * head_dim;
        uint8_t     *drow   = dst + static_cast<size_t>(t) * row_bytes;
        uint8_t     *scales = drow + nib_bytes;

        for (uint32_t g = 0u; g < n_groups; ++g) {
            const float *grp = srow + static_cast<size_t>(g) * 16u;
            uint8_t     *out = drow + static_cast<size_t>(g) * 8u;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 16u; ++i) amax = std::max(amax, std::fabs(grp[i]));
            if (!(amax > 0.0f)) {
                scales[g] = 0u;
                std::memset(out, 0, 8u);
                continue;
            }
            uint8_t sc_code = detail::f32_to_e4m3_pos_ref(amax * (1.0f / 6.0f));
            if (sc_code == 0u && amax >= 0.00048828125f) sc_code = 1u;
            scales[g] = sc_code;
            if (sc_code == 0u) {
                std::memset(out, 0, 8u);
                continue;
            }
            const float inv_sc = 1.0f / detail::e4m3_to_f32_ref(sc_code);
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint8_t n0 = detail::quantize_e2m1_ref(grp[2u * b + 0u], inv_sc);
                const uint8_t n1 = detail::quantize_e2m1_ref(grp[2u * b + 1u], inv_sc);
                out[b] = static_cast<uint8_t>(n0 | (n1 << 4));
            }
        }
    }
    return X280_STATUS_OK;
}

inline void kv_fp4_dequant_row_ref(const uint8_t *src_row, float *dst,
                                   uint32_t head_dim = 512u) noexcept {
    const uint32_t n_groups  = head_dim / X280_KV_FP4_GROUP_ELEMS;
    const uint8_t *scales    = src_row + n_groups * 8u;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const float sc = detail::e4m3_to_f32_ref(scales[g]);
        const uint8_t *pb = src_row + static_cast<size_t>(g) * 8u;
        float *out = dst + static_cast<size_t>(g) * 16u;
        for (uint32_t b = 0u; b < 8u; ++b) {
            const uint8_t byte = pb[b];
            out[2u * b + 0u] = detail::kE2m1Signed[byte & 0x0Fu] * sc;
            out[2u * b + 1u] = detail::kE2m1Signed[byte >> 4] * sc;
        }
    }
}

// -----------------------------------------------------------------------------
// Simulated 16-Core QuietBox 2 X280 Cluster (4 Blackhole ASICs x 4 Cores = 16).
// Exercises the exact X280MailboxHeader / X280CmdDesc / X280CompletionEntry
// producer-consumer handshake protocol concurrently across 16 virtual core threads.
// -----------------------------------------------------------------------------
class X280SimCluster {
public:
    static constexpr uint32_t kNumChips    = X280_CHIPS_PER_QB2;
    static constexpr uint32_t kCoresPerChip = X280_CORES_PER_CHIP;
    static constexpr uint32_t kTotalCores  = X280_TOTAL_CORES_QB2;

    X280SimCluster() = default;

    ~X280SimCluster() {
        stop();
    }

    X280SimCluster(const X280SimCluster &) = delete;
    X280SimCluster &operator=(const X280SimCluster &) = delete;

    void start(X280PowerPolicy initial_policy = X280_POWER_POLICY_ON_DEMAND) {
        if (running_.load(std::memory_order_acquire)) return;
        power_mgr_.set_policy(initial_policy);
        running_.store(true, std::memory_order_release);

        for (uint32_t chip = 0u; chip < kNumChips; ++chip) {
            for (uint32_t core = 0u; core < kCoresPerChip; ++core) {
                const uint32_t idx = core_index(chip, core);
                auto &slot = cores_[idx];
                std::memset(&slot.mailbox, 0, sizeof(slot.mailbox));
                slot.mailbox.hdr.chip_id      = chip;
                slot.mailbox.hdr.core_id      = core;
                slot.mailbox.hdr.power_policy = static_cast<uint32_t>(initial_policy);
                slot.mailbox.hdr.core_state   = X280_CORE_BOOTING;
                slot.next_seq = 1u;
                slot.worker = std::thread([this, idx]() { core_worker_loop(idx); });
            }
        }

        // Wait until all 16 virtual cores publish X280_ABI_MAGIC and X280_CORE_READY.
        for (uint32_t idx = 0u; idx < kTotalCores; ++idx) {
            auto &hdr = cores_[idx].mailbox.hdr;
            std::atomic_ref<uint32_t> magic_ref(hdr.magic);
            while (magic_ref.load(std::memory_order_acquire) != X280_ABI_MAGIC) {
                std::this_thread::yield();
            }
        }
    }

    void stop() {
        if (!running_.exchange(false, std::memory_order_acq_rel)) return;
        for (uint32_t chip = 0u; chip < kNumChips; ++chip) {
            for (uint32_t core = 0u; core < kCoresPerChip; ++core) {
                X280CmdDesc shut{};
                shut.op_kind   = X280_OP_SHUTDOWN;
                shut.flags     = X280_CMD_FLAG_FENCE_AFTER;
                shut.core_mask = (1u << core);
                const uint32_t seq = submit(chip, core, shut);
                (void)wait_completion(chip, core, seq);
            }
        }
        for (uint32_t idx = 0u; idx < kTotalCores; ++idx) {
            if (cores_[idx].worker.joinable()) {
                cores_[idx].worker.join();
            }
        }
    }

    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }

    X280PowerManager &power_manager() noexcept { return power_mgr_; }
    const X280PowerManager &power_manager() const noexcept { return power_mgr_; }

    X280PowerDecision apply_thermal_policy(double asic_temp_c, bool has_active_work = true) noexcept {
        const X280PowerDecision dec = power_mgr_.evaluate(asic_temp_c, has_active_work);
        for (uint32_t idx = 0u; idx < kTotalCores; ++idx) {
            std::atomic_ref<uint32_t>(cores_[idx].mailbox.hdr.power_policy)
                .store(static_cast<uint32_t>(dec.effective_policy), std::memory_order_release);
        }
        return dec;
    }

    const X280CoreMailbox &mailbox(uint32_t chip, uint32_t core) const noexcept {
        return cores_[core_index(chip, core)].mailbox;
    }

    // Enqueue one command into the target core's mailbox ring following the exact ABI:
    //   1. Wait for ring space if all 16 slots are in-flight.
    //   2. Write X280CmdDesc into cmd_ring[(seq - 1) & 15].
    //   3. Release-publish hdr.cmd_seq = seq last.
    uint32_t submit(uint32_t chip, uint32_t core, X280CmdDesc desc) {
        auto &ctx = cores_[core_index(chip, core)];
        std::lock_guard<std::mutex> lk(ctx.submit_mu);

        std::atomic_ref<uint32_t> ack_ref(ctx.mailbox.hdr.ack_seq);
        std::atomic_ref<uint32_t> cmd_ref(ctx.mailbox.hdr.cmd_seq);

        const uint32_t seq = ctx.next_seq++;
        while (seq - ack_ref.load(std::memory_order_acquire) > X280_CMD_RING_SLOTS) {
            std::this_thread::yield();
        }

        desc.seq = seq;
        const uint32_t slot = (seq - 1u) & (X280_CMD_RING_SLOTS - 1u);
        ctx.mailbox.cmd_ring[slot] = desc;

        cmd_ref.store(seq, std::memory_order_release);
        cmd_ref.notify_one();
        return seq;
    }

    X280CompletionEntry wait_completion(uint32_t chip, uint32_t core, uint32_t seq) {
        auto &ctx = cores_[core_index(chip, core)];
        std::atomic_ref<uint32_t> ack_ref(ctx.mailbox.hdr.ack_seq);
        uint32_t cur = ack_ref.load(std::memory_order_acquire);
        while (static_cast<int32_t>(cur - seq) < 0) {
            ack_ref.wait(cur, std::memory_order_acquire);
            cur = ack_ref.load(std::memory_order_acquire);
        }
        const uint32_t slot = (seq - 1u) & (X280_CMD_RING_SLOTS - 1u);
        return ctx.mailbox.comp_ring[slot];
    }

    X280CompletionEntry dispatch_sync(uint32_t chip, uint32_t core, const X280CmdDesc &desc) {
        const uint32_t seq = submit(chip, core, desc);
        return wait_completion(chip, core, seq);
    }

    std::array<X280CompletionEntry, kTotalCores> dispatch_all_cores(const X280CmdDesc &base_desc) {
        std::array<uint32_t, kTotalCores> seqs{};
        for (uint32_t chip = 0u; chip < kNumChips; ++chip) {
            for (uint32_t core = 0u; core < kCoresPerChip; ++core) {
                X280CmdDesc d = base_desc;
                d.core_mask = (1u << core);
                seqs[core_index(chip, core)] = submit(chip, core, d);
            }
        }
        std::array<X280CompletionEntry, kTotalCores> comps{};
        for (uint32_t chip = 0u; chip < kNumChips; ++chip) {
            for (uint32_t core = 0u; core < kCoresPerChip; ++core) {
                const uint32_t idx = core_index(chip, core);
                comps[idx] = wait_completion(chip, core, seqs[idx]);
            }
        }
        return comps;
    }

    static constexpr uint32_t core_index(uint32_t chip, uint32_t core) noexcept {
        return chip * kCoresPerChip + core;
    }

private:
    struct alignas(X280_CACHELINE_BYTES) CoreContext {
        alignas(X280_CACHELINE_BYTES) X280CoreMailbox mailbox{};
        std::mutex  submit_mu;
        uint32_t    next_seq = 1u;
        std::thread worker;
    };

    static uint32_t execute_op(X280MailboxHeader &hdr, const X280CmdDesc &desc,
                               uint32_t &res0, uint32_t &res1, bool &should_park) noexcept {
        res0 = 0u;
        res1 = 0u;
        should_park = false;

        switch (desc.op_kind) {
            case X280_OP_NOP:
                return X280_STATUS_OK;

            case X280_OP_HEARTBEAT:
                hdr.vlen_bits = X280_VLEN_BITS;
                res0 = X280_VLEN_BITS;
                res1 = X280_ABI_VERSION;
                return X280_STATUS_OK;

            case X280_OP_SHUTDOWN:
                res0 = hdr.core_id;
                res1 = 0u;
                should_park = true;
                return X280_STATUS_OK;

            case X280_OP_Q2_QUEUE: {
                const uint32_t n_elems = desc.arg0;
                const uint32_t bits    = desc.arg1;
                const uint32_t mode    = desc.arg2;
                const float    scale   = (desc.arg3 == 0u) ? 1.0f : std::bit_cast<float>(desc.arg3);
                const auto *src = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(desc.src_addr));
                if (mode == X280_Q2_MODE_U8) {
                    const uint32_t st = q2_lut_unpack_ref(
                        src,
                        reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(desc.aux_addr)),
                        reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(desc.dst_addr)),
                        n_elems, bits);
                    if (st == X280_STATUS_OK) { res0 = n_elems; res1 = n_elems; }
                    return st;
                }
                if (mode == X280_Q2_MODE_F32) {
                    const uint32_t st = q2_lut_unpack_ref(
                        src,
                        reinterpret_cast<const float *>(static_cast<uintptr_t>(desc.aux_addr)),
                        reinterpret_cast<float *>(static_cast<uintptr_t>(desc.dst_addr)),
                        n_elems, bits, scale);
                    if (st == X280_STATUS_OK) { res0 = n_elems; res1 = n_elems * 4u; }
                    return st;
                }
                return X280_STATUS_ERR_INVALID_ARG;
            }

            case X280_OP_ROUTER_TOPK: {
                const uint32_t n_exp  = desc.arg0;
                const uint32_t top_k  = desc.arg1;
                const uint32_t flags  = desc.arg2;
                const float    rscale = (desc.arg3 == 0u) ? 1.0f : std::bit_cast<float>(desc.arg3);
                auto *out = reinterpret_cast<X280RouterTopKEntry *>(static_cast<uintptr_t>(desc.dst_addr));
                const uint32_t st = router_topk_ref(
                    reinterpret_cast<const float *>(static_cast<uintptr_t>(desc.src_addr)),
                    reinterpret_cast<const float *>(static_cast<uintptr_t>(desc.aux_addr)),
                    n_exp, top_k, out, flags, rscale);
                if (st == X280_STATUS_OK) { res0 = top_k; res1 = out[0].expert_id; }
                return st;
            }

            case X280_OP_SINKHORN: {
                const uint32_t M       = desc.arg0;
                const uint32_t N       = desc.arg1;
                const uint32_t n_iters = (desc.arg2 == 0u) ? 20u : desc.arg2;
                const float    tau     = (desc.arg3 == 0u) ? 1.0f : std::bit_cast<float>(desc.arg3);
                const uint32_t st = sinkhorn_ref(
                    reinterpret_cast<const float *>(static_cast<uintptr_t>(desc.src_addr)),
                    reinterpret_cast<float *>(static_cast<uintptr_t>(desc.dst_addr)),
                    M, N, n_iters, tau);
                if (st == X280_STATUS_OK) { res0 = n_iters; res1 = M * N; }
                return st;
            }

            case X280_OP_SAMPLING: {
                const uint32_t vocab = desc.arg0;
                const uint32_t top_k = desc.arg1;
                const float    temp  = std::bit_cast<float>(desc.arg2);
                const uint32_t seed  = desc.arg3;
                X280SampleOut out{};
                const uint32_t st = sampling_ref(
                    reinterpret_cast<const float *>(static_cast<uintptr_t>(desc.src_addr)),
                    vocab, top_k, temp, seed, out);
                if (st == X280_STATUS_OK) {
                    if (desc.dst_addr != 0u) {
                        *reinterpret_cast<X280SampleOut *>(static_cast<uintptr_t>(desc.dst_addr)) = out;
                    }
                    res0 = out.token_id;
                    res1 = std::bit_cast<uint32_t>(out.prob);
                }
                return st;
            }

            case X280_OP_MAMBA2_STEP: {
                if (desc.aux_addr == 0u) return X280_STATUS_ERR_INVALID_ARG;
                const auto *p = reinterpret_cast<const X280Mamba2Params *>(static_cast<uintptr_t>(desc.aux_addr));
                const uint32_t st = mamba2_step_ref(*p);
                if (st == X280_STATUS_OK) { res0 = p->n_heads * p->head_dim; res1 = p->d_state; }
                return st;
            }

            case X280_OP_GDN_STEP: {
                if (desc.aux_addr == 0u) return X280_STATUS_ERR_INVALID_ARG;
                const auto *p = reinterpret_cast<const X280GdnParams *>(static_cast<uintptr_t>(desc.aux_addr));
                const uint32_t st = gdn_step_ref(*p);
                if (st == X280_STATUS_OK) { res0 = p->n_heads * p->d_v; res1 = p->d_k; }
                return st;
            }

            case X280_OP_SHORTCONV_STEP: {
                if (desc.aux_addr == 0u) return X280_STATUS_ERR_INVALID_ARG;
                const auto *p = reinterpret_cast<const X280ShortConvParams *>(static_cast<uintptr_t>(desc.aux_addr));
                const uint32_t st = shortconv4_step_ref(*p);
                if (st == X280_STATUS_OK) { res0 = p->d_model; res1 = X280_SHORTCONV_K; }
                return st;
            }

            case X280_OP_KV_FLUSH_ASYNC: {
                const uint32_t n_tok = (desc.arg0 == 0u) ? X280_KV_FLUSH_GROUP_TOKS : desc.arg0;
                const uint32_t hd    = (desc.arg1 == 0u) ? 512u : desc.arg1;
                const uint32_t st = kv_flush8_pack_ref(
                    reinterpret_cast<const float *>(static_cast<uintptr_t>(desc.src_addr)),
                    reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(desc.dst_addr)),
                    n_tok, hd);
                if (st == X280_STATUS_OK) {
                    const uint32_t row_bytes = (hd / X280_KV_FP4_GROUP_ELEMS) * 9u;
                    res0 = n_tok;
                    res1 = n_tok * row_bytes;
                }
                return st;
            }

            default:
                return X280_STATUS_ERR_UNSUPPORTED_OP;
        }
    }

    void core_worker_loop(uint32_t idx) {
        auto &mb  = cores_[idx].mailbox;
        auto &hdr = mb.hdr;

        std::atomic_ref<uint32_t> magic_ref(hdr.magic);
        std::atomic_ref<uint32_t> cmd_ref(hdr.cmd_seq);
        std::atomic_ref<uint32_t> ack_ref(hdr.ack_seq);
        std::atomic_ref<uint32_t> state_ref(hdr.core_state);

        hdr.abi_version = X280_ABI_VERSION;
        hdr.vlen_bits   = X280_VLEN_BITS;
        hdr.ack_seq     = 0u;
        hdr.last_status = X280_STATUS_OK;
        hdr.active_op   = X280_OP_NOP;
        hdr.cycles_last = 0u;
        state_ref.store(X280_CORE_READY, std::memory_order_relaxed);
        magic_ref.store(X280_ABI_MAGIC, std::memory_order_release);

        uint32_t ack = 0u;
        for (;;) {
            uint32_t prod = cmd_ref.load(std::memory_order_acquire);
            while (prod == ack) {
                cmd_ref.wait(ack, std::memory_order_acquire);
                prod = cmd_ref.load(std::memory_order_acquire);
            }

            const uint32_t next_seq = ack + 1u;
            const uint32_t slot = (next_seq - 1u) & (X280_CMD_RING_SLOTS - 1u);
            const X280CmdDesc desc = mb.cmd_ring[slot];

            state_ref.store(X280_CORE_RUNNING, std::memory_order_relaxed);
            hdr.active_op = desc.op_kind;

            const uint64_t t0 = detail::read_host_cycles();
            uint32_t res0 = 0u, res1 = 0u;
            bool should_park = false;
            const uint32_t status = execute_op(hdr, desc, res0, res1, should_park);
            const uint64_t elapsed = std::max<uint64_t>(1u, detail::read_host_cycles() - t0);

            X280CompletionEntry comp{};
            comp.seq     = next_seq;
            comp.status  = status;
            comp.op_kind = desc.op_kind;
            comp.core_id = hdr.core_id;
            comp.cycles  = elapsed;
            comp.result0 = res0;
            comp.result1 = res1;
            mb.comp_ring[slot] = comp;

            if ((desc.flags & X280_CMD_FLAG_FENCE_AFTER) != 0u) {
                std::atomic_thread_fence(std::memory_order_seq_cst);
            }

            hdr.cycles_last = elapsed;
            hdr.last_status = status;
            state_ref.store(should_park ? X280_CORE_PARKED : X280_CORE_READY, std::memory_order_relaxed);

            ack = next_seq;
            ack_ref.store(ack, std::memory_order_release);
            ack_ref.notify_all();

            if (should_park) {
                return;
            }
        }
    }

    std::array<CoreContext, kTotalCores> cores_{};
    X280PowerManager                     power_mgr_{};
    std::atomic<bool>                    running_{false};
};

} // namespace moduqb2::x280
