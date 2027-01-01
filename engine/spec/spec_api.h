// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Speculative Decoding & Lossless Verification Configuration API.
// Covers drafter families (DSpark-3, MTP, DFlash-2, EAGLE-3, Verbatim Suffix),
// verification topologies (Chain, Isotonic Comb Tree), and lossless sampling modes.
#pragma once

#include <cstdint>

namespace moduqb2 {

enum class DrafterKind : uint8_t {
    None           = 0,
    DSpark3        = 1, // 3-block MoE diffusion drafter with Markov bias & confidence head
    Mtp            = 2, // Multi-Token Prediction native trunk head(s)
    DFlash2        = 3, // Lightweight block-diffusion drafter
    Eagle3         = 4, // Feature-level autoregressive EAGLE-3 drafter
    VerbatimSuffix = 5, // Zero-weight prompt/output n-gram suffix lookahead
};

enum class VerifyTopology : uint8_t {
    Chain            = 0, // Linear draft sequence verified in one batched forward pass
    IsotonicCombTree = 1, // Tree-structured verification with isotonic confidence pruning
};

enum class SamplingMode : uint8_t {
    Greedy            = 0, // Argmax exact match verification
    GumbelMaxLossless = 1, // Shared-Gumbel-noise lossless speculative sampling
    LeviathanLossless = 2, // Rejection-sampling residual distribution lossless verification
};

struct SpecConfig {
    DrafterKind drafter = DrafterKind::None;
    VerifyTopology topology = VerifyTopology::Chain;
    SamplingMode sampling = SamplingMode::Greedy;

    uint32_t draft_block = 5u;
    uint32_t max_verify_tokens = 8u;
    float min_token_conf = 0.25f;
    float min_cum_conf = 0.0f;

    bool enable_suffix_extension = true;
    uint32_t suffix_min_match = 6u;
    uint32_t suffix_window = 8192u;

    constexpr bool enabled() const noexcept {
        return drafter != DrafterKind::None;
    }
};

constexpr const char *drafter_kind_name(DrafterKind d) noexcept {
    switch (d) {
        case DrafterKind::None:           return "none";
        case DrafterKind::DSpark3:        return "dspark-3";
        case DrafterKind::Mtp:            return "mtp";
        case DrafterKind::DFlash2:        return "dflash-2";
        case DrafterKind::Eagle3:         return "eagle-3";
        case DrafterKind::VerbatimSuffix: return "verbatim-suffix";
    }
    return "unknown";
}

constexpr const char *verify_topology_name(VerifyTopology t) noexcept {
    switch (t) {
        case VerifyTopology::Chain:            return "chain";
        case VerifyTopology::IsotonicCombTree: return "isotonic-comb-tree";
    }
    return "unknown";
}

constexpr const char *sampling_mode_name(SamplingMode m) noexcept {
    switch (m) {
        case SamplingMode::Greedy:            return "greedy";
        case SamplingMode::GumbelMaxLossless: return "gumbel-max-lossless";
        case SamplingMode::LeviathanLossless: return "leviathan-lossless";
    }
    return "unknown";
}

} // namespace moduqb2
