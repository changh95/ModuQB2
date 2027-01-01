// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Unified KV Arena & Logical-to-Physical Slot Aliasing Map.
// Supports 3-tier KV placement (GDDR6 / Host DDR5 / NVMe SSD), compressed KV formats,
// and logical-slot aliasing for identity, YOCO (e.g. DS4.1 L20..L39), and Looped (T_c=2/3/4) sharing.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace moduqb2 {

enum class KvFormat : uint8_t {
    Bf16          = 0, // Uncompressed BF16 latent / K,V rows (16 bpe)
    Fp8E4M3       = 1, // FP8 E4M3 quantized KV rows (8 bpe)
    Fp4Latent     = 2, // 4-bit block-scaled MLA latent compression
    OptRInt2      = 3, // Optimal-rotation 2-bit integer KV quantization
    TaSqVq8       = 4, // Token-adaptive scalar+vector 8-bit codebook VQ
    TaSqVq10      = 5, // Token-adaptive scalar+vector 10-bit codebook VQ
    LoopVqSub1Bit = 6, // Cross-pass shared sub-1-bit VQ for looped transformers
};

enum class KvTier : uint8_t {
    Gddr6   = 0, // On-chip / Blackhole GDDR6 fast KV pool
    HostRam = 1, // Host DDR5 RAM 1M-context KV arena
    NvmeSsd = 2, // Cold NVMe SSD prefix swap arena
};

struct PhysicalKvRef {
    uint32_t physical_row_slot = 0u; // Physical backing slot in the KV arena
    uint16_t codebook_slice = 0u;    // Per-pass or per-layer codebook / residual slice index
    uint8_t  compress_ratio = 1u;    // Token-to-row compression ratio (1 = 1:1, 2 = ratio-2 pool)
    KvTier   tier = KvTier::HostRam;
    KvFormat format = KvFormat::Bf16;
};

// Maps logical layer/pass KV slots -> (physical_row_slot, codebook_slice).
// Enables zero-copy sharing across YOCO decoder layers (L20..L39 -> L20) and looped passes (T_c = 2/3/4).
class SlotAliasMap {
public:
    SlotAliasMap() = default;

    // 1:1 identity mapping: logical_slot l -> physical_row_slot l, codebook_slice 0.
    static SlotAliasMap make_identity(uint32_t n_logical_slots,
                                      KvTier tier = KvTier::HostRam,
                                      KvFormat fmt = KvFormat::Bf16) {
        SlotAliasMap m;
        m.entries_.resize(n_logical_slots);
        for (uint32_t l = 0u; l < n_logical_slots; ++l) {
            m.entries_[l] = PhysicalKvRef{l, 0u, 1u, tier, fmt};
        }
        m.recompute_physical_count();
        return m;
    }

    // Explicit YOCO / shared-KV mapping from per-layer owner slot IDs and optional compression ratios.
    static SlotAliasMap make_yoco(const std::vector<uint32_t> &owner_slots,
                                  const std::vector<uint8_t> &compress_ratios = {},
                                  KvTier tier = KvTier::HostRam,
                                  KvFormat fmt = KvFormat::Bf16) {
        SlotAliasMap m;
        const uint32_t n = static_cast<uint32_t>(owner_slots.size());
        m.entries_.resize(n);
        for (uint32_t l = 0u; l < n; ++l) {
            const uint8_t ratio = (l < compress_ratios.size() && compress_ratios[l] > 0u) ? compress_ratios[l] : 1u;
            m.entries_[l] = PhysicalKvRef{owner_slots[l], 0u, ratio, tier, fmt};
        }
        m.recompute_physical_count();
        return m;
    }

    // Convenience DeepSeek-V4.1-Flash YOCO layout (40 layers; compressed KV owners 2,8,14,20; L20..L39 share L20).
    static SlotAliasMap make_ds41_yoco(uint32_t n_layers = 40u,
                                       KvTier tier = KvTier::HostRam,
                                       KvFormat fmt = KvFormat::Bf16) {
        std::vector<uint32_t> owners(n_layers, 0u);
        std::vector<uint8_t> ratios(n_layers, 1u);
        uint32_t cur_owner = 0u;
        for (uint32_t l = 0u; l < n_layers; ++l) {
            if (l < 2u) {
                owners[l] = l;
                ratios[l] = 1u;
            } else {
                if (l == 2u || l == 8u || l == 14u || l == 20u) cur_owner = l;
                owners[l] = cur_owner;
                ratios[l] = (l >= 20u) ? 2u : 1u;
            }
        }
        return make_yoco(owners, ratios, tier, fmt);
    }

    // Looped transformer sharing (T_c = 2, 3, or 4 passes over `core_layers`):
    // Prelude [0..prelude_layers) and epilogue layers own unique physical slots.
    // Core passes p in [0..num_passes) map logical slot (prelude + p*core + c) to physical slot (prelude + c)
    // with pass-indexed `codebook_slice = p` when `share_physical_across_passes` is true.
    static SlotAliasMap make_looped(uint32_t prelude_layers,
                                    uint32_t core_layers,
                                    uint32_t num_passes,
                                    uint32_t epilogue_layers = 0u,
                                    bool share_physical_across_passes = true,
                                    KvTier tier = KvTier::HostRam,
                                    KvFormat fmt = KvFormat::LoopVqSub1Bit) {
        const uint32_t passes = std::max<uint32_t>(1u, num_passes);
        const uint32_t total_logical = prelude_layers + passes * core_layers + epilogue_layers;
        SlotAliasMap m;
        m.entries_.resize(total_logical);

        for (uint32_t l = 0u; l < prelude_layers; ++l) {
            m.entries_[l] = PhysicalKvRef{l, 0u, 1u, tier, fmt};
        }
        for (uint32_t p = 0u; p < passes; ++p) {
            for (uint32_t c = 0u; c < core_layers; ++c) {
                const uint32_t logical = prelude_layers + p * core_layers + c;
                const uint32_t phys = share_physical_across_passes ? (prelude_layers + c) : logical;
                const uint16_t slice = share_physical_across_passes ? static_cast<uint16_t>(p) : 0u;
                m.entries_[logical] = PhysicalKvRef{phys, slice, 1u, tier, fmt};
            }
        }
        const uint32_t epi_phys_base = prelude_layers + (share_physical_across_passes ? core_layers : (passes * core_layers));
        const uint32_t epi_log_base = prelude_layers + passes * core_layers;
        for (uint32_t e = 0u; e < epilogue_layers; ++e) {
            m.entries_[epi_log_base + e] = PhysicalKvRef{epi_phys_base + e, 0u, 1u, tier, fmt};
        }
        m.recompute_physical_count();
        return m;
    }

    uint32_t num_logical_slots() const noexcept { return static_cast<uint32_t>(entries_.size()); }
    uint32_t num_physical_slots() const noexcept { return n_physical_slots_; }
    bool empty() const noexcept { return entries_.empty(); }

    const PhysicalKvRef &resolve(uint32_t logical_slot) const {
        if (logical_slot >= entries_.size()) {
            throw std::out_of_range("moduqb2::SlotAliasMap::resolve: logical_slot out of range");
        }
        return entries_[logical_slot];
    }

    void set(uint32_t logical_slot, PhysicalKvRef ref) {
        if (logical_slot >= entries_.size()) {
            entries_.resize(static_cast<size_t>(logical_slot) + 1u);
        }
        entries_[logical_slot] = ref;
        recompute_physical_count();
    }

private:
    void recompute_physical_count() noexcept {
        if (entries_.empty()) {
            n_physical_slots_ = 0u;
            return;
        }
        uint32_t max_slot = 0u;
        for (const auto &e : entries_) {
            if (e.physical_row_slot > max_slot) max_slot = e.physical_row_slot;
        }
        n_physical_slots_ = max_slot + 1u;
    }

    std::vector<PhysicalKvRef> entries_;
    uint32_t n_physical_slots_ = 0u;
};

constexpr const char *kv_format_name(KvFormat f) noexcept {
    switch (f) {
        case KvFormat::Bf16:          return "bf16";
        case KvFormat::Fp8E4M3:       return "fp8-e4m3";
        case KvFormat::Fp4Latent:     return "fp4-latent";
        case KvFormat::OptRInt2:      return "optr-int2";
        case KvFormat::TaSqVq8:       return "tasqvq-8";
        case KvFormat::TaSqVq10:      return "tasqvq-10";
        case KvFormat::LoopVqSub1Bit: return "loopvq-sub1bit";
    }
    return "unknown";
}

constexpr const char *kv_tier_name(KvTier t) noexcept {
    switch (t) {
        case KvTier::Gddr6:   return "gddr6";
        case KvTier::HostRam: return "host-ram";
        case KvTier::NvmeSsd: return "nvme-ssd";
    }
    return "unknown";
}

} // namespace moduqb2
