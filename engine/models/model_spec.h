// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Declarative Model Family & Topology Specification.
// Describes sequence mixers, MoE routers, looped/recursive execution, and geometry across
// heterogeneous QuietBox 2 (4x Blackhole P300c + Zen 5 AVX-512) model families.
#pragma once

#include <cstdint>

namespace moduqb2 {

enum class ModelFamily : uint8_t {
    DeepSeekV41Flash = 0,
    Glm54Loop        = 1,
    Inkling2Mini     = 2,
    Mistral5Flash    = 3,
    Hy4Flash         = 4,
    Ling33Flash      = 5,
    Motif3           = 6,
    KExaone2         = 7,
    Qwen38Flash      = 8,
};

enum class SeqMixerKind : uint8_t {
    MlaSparseYoco       = 0, // MLA + sliding window + sparse indexer + YOCO KV sharing (DeepSeek-V4.1)
    MlaDsaIndexShare    = 1, // MLA + DSA sparse indexer with cross-pass index sharing (GLM-5.4-Loop)
    RelPosSwaGlobalConv = 2, // Relative-position SWA + global conv / hybrid attention
    GqaSwaFull          = 3, // Grouped-Query Attention with alternating SWA and full layers
    Mamba2Hybrid        = 4, // Mamba-2 SSM + GQA hybrid
    GdnQsaHybrid        = 5, // Gated DeltaNet + QSA hybrid (Qwen3.8-Flash)
};

enum class RouterKind : uint8_t {
    SoftplusTopK = 0, // sqrt(softplus(logit)) + bias top-k (DeepSeek-V4.1)
    SigmoidTopK  = 1, // sigmoid(logit) + bias top-k
    SoftmaxTopK  = 2, // softmax(logit) top-k
};

struct LoopSpec {
    uint32_t prelude_layers = 0u;
    uint32_t core_start = 0u;
    uint32_t core_end = 0u;
    uint32_t num_passes = 1u;
    bool varloop = false;
    bool has_cross_pass_messages = false;
    bool has_damp_gates = false;
    bool index_share = false;

    constexpr bool is_looped() const noexcept {
        return num_passes > 1u && core_end > core_start;
    }

    constexpr uint32_t core_layers() const noexcept {
        return (core_end > core_start) ? (core_end - core_start) : 0u;
    }

    constexpr uint32_t logical_layers(uint32_t total_physical_layers) const noexcept {
        if (!is_looped()) return total_physical_layers;
        const uint32_t core = core_layers();
        const uint32_t epilogue = (total_physical_layers > core_end) ? (total_physical_layers - core_end) : 0u;
        return prelude_layers + num_passes * core + epilogue;
    }
};

struct ModelSpec {
    ModelFamily family = ModelFamily::DeepSeekV41Flash;
    const char *name = "unknown";
    const char *gguf_arch = "";
    SeqMixerKind seq_mixer = SeqMixerKind::MlaSparseYoco;
    RouterKind router = RouterKind::SoftplusTopK;
    LoopSpec loop{};

    // Physical transformer geometry
    uint32_t n_layers = 0u;
    uint32_t n_embd = 0u;
    uint32_t n_vocab = 0u;
    uint32_t n_heads = 0u;
    uint32_t n_kv_heads = 0u;
    uint32_t head_dim = 0u;
    uint32_t rope_dim = 0u;
    uint32_t q_lora_rank = 0u;
    uint32_t kv_lora_rank = 0u;
    uint32_t o_groups = 0u;
    uint32_t o_lora_rank = 0u;
    uint32_t window_size = 0u;
    uint32_t idx_heads = 0u;
    uint32_t idx_dim = 0u;
    uint32_t idx_topk = 0u;
    uint32_t n_hc_streams = 1u;

    // MoE / FFN geometry
    uint32_t n_experts = 0u;
    uint32_t n_experts_used = 0u;
    uint32_t n_shared_experts = 0u;
    uint32_t moe_inter_dim = 0u;
    uint32_t dense_inter_dim = 0u;
    float route_scale = 1.0f;

    // Structural features
    uint32_t yoco_split_layer = 0u;
    bool has_engram = false;
    bool has_dspark = false;
    uint32_t max_context = 131072u;
};

constexpr const char *model_family_name(ModelFamily f) noexcept {
    switch (f) {
        case ModelFamily::DeepSeekV41Flash: return "DeepSeek-V4.1-Flash";
        case ModelFamily::Glm54Loop:        return "GLM-5.4-Loop";
        case ModelFamily::Inkling2Mini:     return "Inkling-2-Mini";
        case ModelFamily::Mistral5Flash:    return "Mistral-5-Flash";
        case ModelFamily::Hy4Flash:         return "HY-4-Flash";
        case ModelFamily::Ling33Flash:      return "Ling-3.3-Flash";
        case ModelFamily::Motif3:           return "Motif-3";
        case ModelFamily::KExaone2:         return "K-EXAONE-2";
        case ModelFamily::Qwen38Flash:      return "Qwen3.8-Flash";
    }
    return "unknown";
}

constexpr const char *seq_mixer_name(SeqMixerKind k) noexcept {
    switch (k) {
        case SeqMixerKind::MlaSparseYoco:       return "mla-sparse-yoco";
        case SeqMixerKind::MlaDsaIndexShare:    return "mla-dsa-index-share";
        case SeqMixerKind::RelPosSwaGlobalConv: return "relpos-swa-global-conv";
        case SeqMixerKind::GqaSwaFull:          return "gqa-swa-full";
        case SeqMixerKind::Mamba2Hybrid:        return "mamba2-hybrid";
        case SeqMixerKind::GdnQsaHybrid:        return "gdn-qsa-hybrid";
    }
    return "unknown";
}

constexpr const char *router_kind_name(RouterKind r) noexcept {
    switch (r) {
        case RouterKind::SoftplusTopK: return "softplus-topk";
        case RouterKind::SigmoidTopK:  return "sigmoid-topk";
        case RouterKind::SoftmaxTopK:  return "softmax-topk";
    }
    return "unknown";
}

// Declarative factory for DeepSeek-V4.1-Flash-1214 (748.5B total, 384 experts top-6, YOCO L20..L39).
constexpr ModelSpec make_ds41_spec() noexcept {
    ModelSpec s{};
    s.family = ModelFamily::DeepSeekV41Flash;
    s.name = "DeepSeek-V4.1-Flash-1214";
    s.gguf_arch = "deepseek41";
    s.seq_mixer = SeqMixerKind::MlaSparseYoco;
    s.router = RouterKind::SoftplusTopK;
    s.loop = LoopSpec{0u, 0u, 0u, 1u, false, false, false, false};

    s.n_layers = 40u;
    s.n_embd = 5120u;
    s.n_vocab = 129280u;
    s.n_heads = 64u;
    s.n_kv_heads = 1u;
    s.head_dim = 512u;
    s.rope_dim = 64u;
    s.q_lora_rank = 1280u;
    s.kv_lora_rank = 512u;
    s.o_groups = 8u;
    s.o_lora_rank = 1024u;
    s.window_size = 128u;
    s.idx_heads = 32u;
    s.idx_dim = 128u;
    s.idx_topk = 512u;
    s.n_hc_streams = 4u;

    s.n_experts = 384u;
    s.n_experts_used = 6u;
    s.n_shared_experts = 1u;
    s.moe_inter_dim = 2304u;
    s.dense_inter_dim = 2304u;
    s.route_scale = 1.5f;

    s.yoco_split_layer = 20u;
    s.has_engram = true;
    s.has_dspark = true;
    s.max_context = 1048576u;
    return s;
}

} // namespace moduqb2
