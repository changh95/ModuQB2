// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Quantization Tier, Format & Rate-Constrained Optimization (RCO) API.
// Defines multi-tier residency (GDDR6 Hot/Cold, Host DDR5 RAM, NVMe Archive),
// Blackhole Tensix/SFPU + Host AVX-512 quant formats, and RCO bit-allocation policies.
#pragma once

#include <cstdint>

namespace moduqb2 {

enum class QuantTier : uint8_t {
    Gddr6Hot    = 0, // High-precision GDDR6 resident pool (frequently routed experts / dense)
    Gddr6Cold   = 1, // Ultra-compact GDDR6 resident pool (SFPU-decoded TQ1_75 / IQ3 / BFP2)
    HostRamTier = 2, // Host DDR5 RAM exact GGUF codes executed via Zen 5 AVX-512 offload lane
    NvmeArchive = 3, // Persistent NVMe pre-packed binary cache / cold swap tier
};

enum class QuantFormat : uint8_t {
    Bfp8        = 0, // Blackhole native BFP8_b (8.50 bpw)
    Bfp4        = 1, // Blackhole native BFP4_b (4.50 bpw)
    Bfp2        = 2, // Blackhole native BFP2_b (2.50 bpw)
    BhTq1_75    = 3, // Blackhole SFPU-decoded ternary 1.75 bpw (BH-TQ1_75)
    BhIq3       = 4, // Blackhole SFPU-decoded 3.75 bpw codebook (BH-IQ3)
    Tb1920      = 5, // Ternary-block 1920 ultra-compact SFPU codebook (~1.60 bpw)
    NativeMxfp4 = 6, // OCP MXFP4 (E2M1 + shared E8M0 scale, 4.25 bpw)
    AlongKBfp8  = 7, // Along-K exponent-shared BFP8_b for sensitivity-critical projections
    HostIq      = 8, // Host-resident GGUF IQ/K-quant executed directly on Zen 5 AVX-512
};

enum class RcoPolicy : uint8_t {
    ImatrixGsq             = 0, // Importance-matrix guided Lloyd-optimal GSQ exponent search
    Tier1bDenseBfp8        = 1, // Sensitivity-guarded dense BFP8 + tiered expert quantization
    AsymmetricGuDnLagrange = 2, // Lagrange-optimal asymmetric gate/up vs down bit allocation
};

struct TierBudgetSpec {
    QuantTier tier = QuantTier::Gddr6Hot;
    QuantFormat format = QuantFormat::Bfp4;
    RcoPolicy rco_policy = RcoPolicy::ImatrixGsq;
    bool gsq_opt = false;
    uint32_t max_slots = 0u;
    uint64_t slot_stride_bytes = 0ull;
};

struct QuantPlan {
    QuantFormat dense_fmt = QuantFormat::Bfp4;
    QuantFormat hot_fmt = QuantFormat::Bfp2;
    QuantFormat cold_fmt = QuantFormat::BhTq1_75;
    QuantFormat host_fmt = QuantFormat::HostIq;
    RcoPolicy rco_policy = RcoPolicy::ImatrixGsq;
    uint32_t vram_budget_pct = 100u;
    bool gsq_opt_dense = true;
    bool gsq_opt_expert = false;
};

constexpr const char *quant_tier_name(QuantTier t) noexcept {
    switch (t) {
        case QuantTier::Gddr6Hot:    return "gddr6-hot";
        case QuantTier::Gddr6Cold:   return "gddr6-cold";
        case QuantTier::HostRamTier: return "host-ram";
        case QuantTier::NvmeArchive: return "nvme-archive";
    }
    return "unknown";
}

constexpr const char *quant_format_name(QuantFormat f) noexcept {
    switch (f) {
        case QuantFormat::Bfp8:        return "bfp8";
        case QuantFormat::Bfp4:        return "bfp4";
        case QuantFormat::Bfp2:        return "bfp2";
        case QuantFormat::BhTq1_75:    return "bh-tq1_75";
        case QuantFormat::BhIq3:       return "bh-iq3";
        case QuantFormat::Tb1920:      return "tb1920";
        case QuantFormat::NativeMxfp4: return "native-mxfp4";
        case QuantFormat::AlongKBfp8:  return "along-k-bfp8";
        case QuantFormat::HostIq:      return "host-iq";
    }
    return "unknown";
}

constexpr const char *rco_policy_name(RcoPolicy p) noexcept {
    switch (p) {
        case RcoPolicy::ImatrixGsq:             return "imatrix-gsq";
        case RcoPolicy::Tier1bDenseBfp8:        return "tier1b-dense-bfp8";
        case RcoPolicy::AsymmetricGuDnLagrange: return "asymmetric-gu-dn-lagrange";
    }
    return "unknown";
}

constexpr float quant_format_bpw(QuantFormat f) noexcept {
    switch (f) {
        case QuantFormat::Bfp8:        return 8.50f;
        case QuantFormat::Bfp4:        return 4.50f;
        case QuantFormat::Bfp2:        return 2.50f;
        case QuantFormat::BhTq1_75:    return 1.75f;
        case QuantFormat::BhIq3:       return 3.75f;
        case QuantFormat::Tb1920:      return 1.60f;
        case QuantFormat::NativeMxfp4: return 4.25f;
        case QuantFormat::AlongKBfp8:  return 8.50f;
        case QuantFormat::HostIq:      return 2.00f;
    }
    return 0.0f;
}

} // namespace moduqb2
