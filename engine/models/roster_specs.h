// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Roster Model Specifications & Architecture / HuggingFace config.json Detector.
// Encodes all 9 target Flash & Looped MoE model families for QuietBox 2 (4x Blackhole + Zen 5).
#pragma once

#include "json.h"
#include "model_spec.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace moduqb2 {

// Extended family-specific structural parameters beyond the core ModelSpec ABI.
struct ModelExtraSpec {
    uint32_t first_k_dense = 0u;           // Leading dense (non-MoE) physical layers
    uint32_t d_rel = 0u;                   // Relative positional basis dimension (Inkling-2-Mini = 16)
    uint32_t rel_extent = 0u;              // Relative positional clamp horizon (Inkling-2-Mini = 1024)
    uint32_t shortconv_k = 0u;             // Causal ShortConv1d width (Inkling-2-Mini = 4, Qwen3.8 GDN = 4)
    uint32_t cross_pass_msg_rank = 0u;     // Cross-pass bottleneck rank (Inkling-2-Mini = 64)
    uint32_t attn_res_block_size = 0u;     // Block AttnRes visits per block (Inkling-2-Mini = 6)
    uint32_t global_layer_period = 0u;     // Global attention period for SWA/hybrid models (0 = all global)
    uint32_t mtp_depth = 0u;               // Native MTP head depth (GLM-5.4 = 1, Ling-3.3 = 1, Qwen3.8 = 4)
    uint32_t engram_layer0 = 0xFFFFFFFFu;  // Primary Engram physical layer index
    uint32_t engram_layer1 = 0xFFFFFFFFu;  // Secondary Engram physical layer index
    float    gate_softcap = 0.0f;          // MoE/FFN gate softcap (Inkling-2-Mini = 4.0)
    float    up_softcap = 0.0f;            // MoE/FFN up softcap (Inkling-2-Mini = 25.0)
    float    final_logit_softcap = 0.0f;   // Final LM logit softcap (Inkling-2-Mini = 30.0)
    float    qk_l2_clip_threshold = 0.0f;  // Optional Q/K L2 clip threshold (0 = disabled)
    float    rel_l2_clip_threshold = 0.0f; // Optional RelPos L2 clip threshold (0 = disabled)
    float    log_scale_alpha = 0.0f;       // Log-length attention scaling alpha (0 = disabled)
    float    log_scale_floor = 1024.0f;    // Log-length attention scaling context floor
    bool     pass2_swa = false;            // GLM-5.4: Pass 2+ core visits execute SWA with shared index
    bool     has_ple = false;              // Qwen3.8-Flash-Next: Per-Layer Embeddings
};

// -----------------------------------------------------------------------------
// 1. DeepSeek-V4.1-Flash-1214: make_ds41_spec() is provided by model_spec.h.
//    40L, n_embd=5120, vocab=129280, 64H/1KVH, hd=512, rope=64,
//    384E top-6 + 1 shared, moe_inter=2304, YOCO L20, 4 mHC streams, Engram, DSpark-3, 1M ctx.
// -----------------------------------------------------------------------------

// 2. GLM-5.4 (zai-org/GLM-5.4, glm_loop):
//    78L physical -> 106 visits (prelude 0..27 [28L] + core 28..55 [28L] x 2 passes + epilogue 56..77 [22L]),
//    n_embd=6144, vocab=154880, 64H, kv_lora=512, idx_heads=32, idx_dim=128, idx_topk=2048,
//    256E top-8 + 1 shared, first_k_dense=3, loop_damp_gates=true, index_share=true, Pass-2 SWA, 1M ctx.
constexpr ModelSpec make_glm54_spec() noexcept {
    ModelSpec s{};
    s.family = ModelFamily::Glm54Loop;
    s.name = "GLM-5.4";
    s.gguf_arch = "glm_loop";
    s.seq_mixer = SeqMixerKind::MlaDsaIndexShare;
    s.router = RouterKind::SigmoidTopK;
    s.loop = LoopSpec{28u, 28u, 56u, 2u, false, false, true, true};

    s.n_layers = 78u;
    s.n_embd = 6144u;
    s.n_vocab = 154880u;
    s.n_heads = 64u;
    s.n_kv_heads = 1u;
    s.head_dim = 512u;
    s.rope_dim = 64u;
    s.q_lora_rank = 2048u;
    s.kv_lora_rank = 512u;
    s.o_groups = 0u;
    s.o_lora_rank = 0u;
    s.window_size = 2048u;
    s.idx_heads = 32u;
    s.idx_dim = 128u;
    s.idx_topk = 2048u;
    s.n_hc_streams = 1u;

    s.n_experts = 256u;
    s.n_experts_used = 8u;
    s.n_shared_experts = 1u;
    s.moe_inter_dim = 2048u;
    s.dense_inter_dim = 12288u;
    s.route_scale = 2.5f;

    s.yoco_split_layer = 0u;
    s.has_engram = false;
    s.has_dspark = false;
    s.max_context = 1048576u;
    return s;
}

// 3. Inkling-2-Mini (thinkingmachines/Inkling-2-Mini, inkling2_loop):
//    24L physical -> 48 visits (prelude 0..5 [6L] + core 6..17 [12L] x 3 passes + epilogue 18..23 [6L]),
//    n_embd=2304, vocab=201024, 24H/8KVH, hd=128, No RoPE (rope_dim=0, d_rel=16, rel_extent=1024),
//    20 SWA (window=1024) / 4 Global (L5, L11, L17, L23), ShortConv k=4, rank-64 cross-pass messages,
//    Block AttnRes (6L/block), 128E top-8 (0 shared, inter=1152, gate_softcap=4.0, up_softcap=25.0,
//    route_scale=8.0), final_logit_softcap=30.0, DSpark, 1M ctx.
constexpr ModelSpec make_inkling2_mini_spec() noexcept {
    ModelSpec s{};
    s.family = ModelFamily::Inkling2Mini;
    s.name = "Inkling-2-Mini";
    s.gguf_arch = "inkling2_loop";
    s.seq_mixer = SeqMixerKind::RelPosSwaGlobalConv;
    s.router = RouterKind::SigmoidTopK;
    s.loop = LoopSpec{6u, 6u, 18u, 3u, true, true, false, false};

    s.n_layers = 24u;
    s.n_embd = 2304u;
    s.n_vocab = 201024u;
    s.n_heads = 24u;
    s.n_kv_heads = 8u;
    s.head_dim = 128u;
    s.rope_dim = 0u;
    s.q_lora_rank = 0u;
    s.kv_lora_rank = 0u;
    s.o_groups = 0u;
    s.o_lora_rank = 0u;
    s.window_size = 1024u;
    s.idx_heads = 0u;
    s.idx_dim = 0u;
    s.idx_topk = 0u;
    s.n_hc_streams = 1u;

    s.n_experts = 128u;
    s.n_experts_used = 8u;
    s.n_shared_experts = 0u;
    s.moe_inter_dim = 1152u;
    s.dense_inter_dim = 1152u;
    s.route_scale = 8.0f;

    s.yoco_split_layer = 0u;
    s.has_engram = false;
    s.has_dspark = true;
    s.max_context = 1048576u;
    return s;
}

// 4. Mistral 5 Flash (NemoChonk):
//    40 blocks (32 Gated Recurrent/Mamba-2 + 8 Sparse MQA), 28 MoE x 512E top-10 + 1 shared,
//    n_embd=4096, vocab=131072, 1M ctx.
constexpr ModelSpec make_mistral5_flash_spec() noexcept {
    ModelSpec s{};
    s.family = ModelFamily::Mistral5Flash;
    s.name = "Mistral-5-Flash";
    s.gguf_arch = "nemochonk";
    s.seq_mixer = SeqMixerKind::Mamba2Hybrid;
    s.router = RouterKind::SoftmaxTopK;
    s.loop = LoopSpec{0u, 0u, 0u, 1u, false, false, false, false};

    s.n_layers = 40u;
    s.n_embd = 4096u;
    s.n_vocab = 131072u;
    s.n_heads = 32u;
    s.n_kv_heads = 1u;
    s.head_dim = 128u;
    s.rope_dim = 128u;
    s.q_lora_rank = 0u;
    s.kv_lora_rank = 0u;
    s.o_groups = 0u;
    s.o_lora_rank = 0u;
    s.window_size = 0u;
    s.idx_heads = 0u;
    s.idx_dim = 0u;
    s.idx_topk = 2048u;
    s.n_hc_streams = 1u;

    s.n_experts = 512u;
    s.n_experts_used = 10u;
    s.n_shared_experts = 1u;
    s.moe_inter_dim = 1536u;
    s.dense_inter_dim = 8192u;
    s.route_scale = 1.0f;

    s.yoco_split_layer = 0u;
    s.has_engram = false;
    s.has_dspark = false;
    s.max_context = 1048576u;
    return s;
}

// 5. K-EXAONE 2.0:
//    Hybrid SWA + Full GQA + fine-grained MoE (48L, n_embd=4096, 128E top-8 + 1 shared, GqaSwaFull).
constexpr ModelSpec make_kexaone2_spec() noexcept {
    ModelSpec s{};
    s.family = ModelFamily::KExaone2;
    s.name = "K-EXAONE-2.0";
    s.gguf_arch = "kexaone2";
    s.seq_mixer = SeqMixerKind::GqaSwaFull;
    s.router = RouterKind::SigmoidTopK;
    s.loop = LoopSpec{0u, 0u, 0u, 1u, false, false, false, false};

    s.n_layers = 48u;
    s.n_embd = 4096u;
    s.n_vocab = 102400u;
    s.n_heads = 32u;
    s.n_kv_heads = 8u;
    s.head_dim = 128u;
    s.rope_dim = 128u;
    s.q_lora_rank = 0u;
    s.kv_lora_rank = 0u;
    s.o_groups = 0u;
    s.o_lora_rank = 0u;
    s.window_size = 4096u;
    s.idx_heads = 0u;
    s.idx_dim = 0u;
    s.idx_topk = 0u;
    s.n_hc_streams = 1u;

    s.n_experts = 128u;
    s.n_experts_used = 8u;
    s.n_shared_experts = 1u;
    s.moe_inter_dim = 1536u;
    s.dense_inter_dim = 11008u;
    s.route_scale = 1.0f;

    s.yoco_split_layer = 0u;
    s.has_engram = false;
    s.has_dspark = false;
    s.max_context = 262144u;
    return s;
}

// 6. Ling 3.3 Flash:
//    High-sparsity Flash MoE (48L, 256E top-8 + 1 shared, MlaDsaIndexShare + MTP).
constexpr ModelSpec make_ling33_flash_spec() noexcept {
    ModelSpec s{};
    s.family = ModelFamily::Ling33Flash;
    s.name = "Ling-3.3-Flash";
    s.gguf_arch = "ling33_flash";
    s.seq_mixer = SeqMixerKind::MlaDsaIndexShare;
    s.router = RouterKind::SigmoidTopK;
    s.loop = LoopSpec{0u, 0u, 0u, 1u, false, false, false, false};

    s.n_layers = 48u;
    s.n_embd = 4096u;
    s.n_vocab = 157184u;
    s.n_heads = 32u;
    s.n_kv_heads = 1u;
    s.head_dim = 512u;
    s.rope_dim = 64u;
    s.q_lora_rank = 1536u;
    s.kv_lora_rank = 512u;
    s.o_groups = 0u;
    s.o_lora_rank = 0u;
    s.window_size = 0u;
    s.idx_heads = 32u;
    s.idx_dim = 128u;
    s.idx_topk = 2048u;
    s.n_hc_streams = 1u;

    s.n_experts = 256u;
    s.n_experts_used = 8u;
    s.n_shared_experts = 1u;
    s.moe_inter_dim = 1536u;
    s.dense_inter_dim = 10240u;
    s.route_scale = 2.5f;

    s.yoco_split_layer = 0u;
    s.has_engram = false;
    s.has_dspark = false;
    s.max_context = 262144u;
    return s;
}

// 7. Hy4.1-flash:
//    42L (12 Sparse + 30 SWA), 41 MoE x 512E top-16 + 1 shared + 63.5B Engram, n_embd=4096, 1M ctx.
constexpr ModelSpec make_hy41_flash_spec() noexcept {
    ModelSpec s{};
    s.family = ModelFamily::Hy4Flash;
    s.name = "Hy4.1-Flash";
    s.gguf_arch = "hy41_flash";
    s.seq_mixer = SeqMixerKind::GqaSwaFull;
    s.router = RouterKind::SigmoidTopK;
    s.loop = LoopSpec{0u, 0u, 0u, 1u, false, false, false, false};

    s.n_layers = 42u;
    s.n_embd = 4096u;
    s.n_vocab = 128256u;
    s.n_heads = 32u;
    s.n_kv_heads = 8u;
    s.head_dim = 128u;
    s.rope_dim = 128u;
    s.q_lora_rank = 0u;
    s.kv_lora_rank = 0u;
    s.o_groups = 0u;
    s.o_lora_rank = 0u;
    s.window_size = 4096u;
    s.idx_heads = 16u;
    s.idx_dim = 128u;
    s.idx_topk = 2048u;
    s.n_hc_streams = 1u;

    s.n_experts = 512u;
    s.n_experts_used = 16u;
    s.n_shared_experts = 1u;
    s.moe_inter_dim = 1024u;
    s.dense_inter_dim = 12288u;
    s.route_scale = 1.0f;

    s.yoco_split_layer = 0u;
    s.has_engram = true;
    s.has_dspark = false;
    s.max_context = 1048576u;
    return s;
}

// 8. Motif-3:
//    Hybrid MoE (40L, 128E top-8 + 1 shared, GqaSwaFull).
constexpr ModelSpec make_motif3_spec() noexcept {
    ModelSpec s{};
    s.family = ModelFamily::Motif3;
    s.name = "Motif-3";
    s.gguf_arch = "motif3";
    s.seq_mixer = SeqMixerKind::GqaSwaFull;
    s.router = RouterKind::SoftmaxTopK;
    s.loop = LoopSpec{0u, 0u, 0u, 1u, false, false, false, false};

    s.n_layers = 40u;
    s.n_embd = 4096u;
    s.n_vocab = 131072u;
    s.n_heads = 32u;
    s.n_kv_heads = 8u;
    s.head_dim = 128u;
    s.rope_dim = 128u;
    s.q_lora_rank = 0u;
    s.kv_lora_rank = 0u;
    s.o_groups = 0u;
    s.o_lora_rank = 0u;
    s.window_size = 4096u;
    s.idx_heads = 0u;
    s.idx_dim = 0u;
    s.idx_topk = 0u;
    s.n_hc_streams = 1u;

    s.n_experts = 128u;
    s.n_experts_used = 8u;
    s.n_shared_experts = 1u;
    s.moe_inter_dim = 1536u;
    s.dense_inter_dim = 10240u;
    s.route_scale = 1.0f;

    s.yoco_split_layer = 0u;
    s.has_engram = false;
    s.has_dspark = false;
    s.max_context = 262144u;
    return s;
}

// 9. Qwen3.8-Flash-Next:
//    Hybrid GDN (Gated DeltaNet) + QSA + PLE + MTP-4 (48L, 512E top-10 + 1 shared, GdnQsaHybrid).
constexpr ModelSpec make_qwen38_flash_spec() noexcept {
    ModelSpec s{};
    s.family = ModelFamily::Qwen38Flash;
    s.name = "Qwen3.8-Flash-Next";
    s.gguf_arch = "qwen38next";
    s.seq_mixer = SeqMixerKind::GdnQsaHybrid;
    s.router = RouterKind::SoftmaxTopK;
    s.loop = LoopSpec{0u, 0u, 0u, 1u, false, false, false, false};

    s.n_layers = 48u;
    s.n_embd = 4096u;
    s.n_vocab = 151936u;
    s.n_heads = 32u;
    s.n_kv_heads = 4u;
    s.head_dim = 256u;
    s.rope_dim = 64u;
    s.q_lora_rank = 0u;
    s.kv_lora_rank = 0u;
    s.o_groups = 0u;
    s.o_lora_rank = 0u;
    s.window_size = 0u;
    s.idx_heads = 0u;
    s.idx_dim = 0u;
    s.idx_topk = 0u;
    s.n_hc_streams = 1u;

    s.n_experts = 512u;
    s.n_experts_used = 10u;
    s.n_shared_experts = 1u;
    s.moe_inter_dim = 1024u;
    s.dense_inter_dim = 1024u;
    s.route_scale = 1.0f;

    s.yoco_split_layer = 0u;
    s.has_engram = false;
    s.has_dspark = false;
    s.max_context = 1048576u;
    return s;
}

// Complete 9-model QuietBox 2 roster in canonical order.
constexpr std::array<ModelSpec, 9u> make_roster_specs() noexcept {
    return std::array<ModelSpec, 9u>{
        make_ds41_spec(),
        make_glm54_spec(),
        make_inkling2_mini_spec(),
        make_mistral5_flash_spec(),
        make_kexaone2_spec(),
        make_ling33_flash_spec(),
        make_hy41_flash_spec(),
        make_motif3_spec(),
        make_qwen38_flash_spec(),
    };
}

// Extended per-family architectural parameters (softcaps, RelPos, ShortConv, AttnRes, Engram layers, etc.).
constexpr ModelExtraSpec get_model_extra_spec(ModelFamily family) noexcept {
    ModelExtraSpec e{};
    switch (family) {
        case ModelFamily::DeepSeekV41Flash:
            e.first_k_dense = 0u;
            e.engram_layer0 = 1u;
            e.engram_layer1 = 14u;
            break;
        case ModelFamily::Glm54Loop:
            e.first_k_dense = 3u;
            e.mtp_depth = 1u;
            e.pass2_swa = true;
            break;
        case ModelFamily::Inkling2Mini:
            e.first_k_dense = 0u;
            e.d_rel = 16u;
            e.rel_extent = 1024u;
            e.shortconv_k = 4u;
            e.cross_pass_msg_rank = 64u;
            e.attn_res_block_size = 6u;
            e.global_layer_period = 6u; // L5, L11, L17, L23 global; 20 physical SWA
            e.gate_softcap = 4.0f;
            e.up_softcap = 25.0f;
            e.final_logit_softcap = 30.0f;
            e.qk_l2_clip_threshold = 1.0f;
            e.rel_l2_clip_threshold = 1.0f;
            e.log_scale_alpha = 0.1f;
            e.log_scale_floor = 1024.0f;
            break;
        case ModelFamily::Mistral5Flash:
            e.first_k_dense = 12u; // 28 MoE + 12 non-MoE out of 40 blocks
            e.shortconv_k = 4u;    // Mamba-2 causal conv1d on recurrent blocks
            e.global_layer_period = 5u; // L4,9,14,19,24,29,34,39 Sparse MQA (8); 32 Mamba-2
            break;
        case ModelFamily::KExaone2:
            e.first_k_dense = 1u;
            e.global_layer_period = 4u; // 12 Full GQA + 36 SWA
            break;
        case ModelFamily::Ling33Flash:
            e.first_k_dense = 1u;
            e.mtp_depth = 1u;
            break;
        case ModelFamily::Hy4Flash:
            e.first_k_dense = 1u; // 41 MoE out of 42 layers
            e.engram_layer0 = 1u;
            e.engram_layer1 = 15u;
            break;
        case ModelFamily::Motif3:
            e.first_k_dense = 1u;
            e.global_layer_period = 4u; // 10 Full GQA + 30 SWA
            break;
        case ModelFamily::Qwen38Flash:
            e.first_k_dense = 0u;
            e.shortconv_k = 4u;         // GDN causal depthwise conv1d
            e.global_layer_period = 4u; // 12 QSA + 36 GDN
            e.mtp_depth = 4u;
            e.has_ple = true;
            break;
    }
    return e;
}

namespace detail {

inline std::string normalize_arch_token(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (std::isalnum(uc)) {
            out.push_back(static_cast<char>(std::tolower(uc)));
        }
    }
    return out;
}

inline const Json *find_cfg_key(const Json &cfg, const Json *sub, std::string_view key) noexcept {
    if (const Json *v = cfg.find(key)) {
        if (v->type != Json::Type::null) return v;
    }
    if (sub && sub->type == Json::Type::object) {
        if (const Json *v = sub->find(key)) {
            if (v->type != Json::Type::null) return v;
        }
    }
    return nullptr;
}

inline bool read_u32_any(const Json &cfg, const Json *sub,
                         std::initializer_list<std::string_view> keys, uint32_t &out) noexcept {
    for (std::string_view k : keys) {
        if (const Json *v = find_cfg_key(cfg, sub, k)) {
            if (v->type == Json::Type::number && std::isfinite(v->number) && v->number >= 0.0) {
                out = static_cast<uint32_t>(std::llround(v->number));
                return true;
            }
        }
    }
    return false;
}

inline bool read_f32_any(const Json &cfg, const Json *sub,
                         std::initializer_list<std::string_view> keys, float &out) noexcept {
    for (std::string_view k : keys) {
        if (const Json *v = find_cfg_key(cfg, sub, k)) {
            if (v->type == Json::Type::number && std::isfinite(v->number)) {
                out = static_cast<float>(v->number);
                return true;
            }
        }
    }
    return false;
}

inline bool read_bool_any(const Json &cfg, const Json *sub,
                          std::initializer_list<std::string_view> keys, bool &out) noexcept {
    for (std::string_view k : keys) {
        if (const Json *v = find_cfg_key(cfg, sub, k)) {
            if (v->type == Json::Type::boolean) {
                out = v->boolean;
                return true;
            }
            if (v->type == Json::Type::number && std::isfinite(v->number)) {
                out = (v->number != 0.0);
                return true;
            }
        }
    }
    return false;
}

} // namespace detail

// Non-throwing architecture detector (GGUF general.architecture or HF model_type / class name).
inline bool try_detect_model_spec_from_arch(std::string_view arch, ModelSpec &out) noexcept {
    const std::string key = detail::normalize_arch_token(arch);
    if (key.empty()) return false;

    if (key == "deepseek41" || key == "deepseekv41" || key == "deepseekv41flash" ||
        key == "deepseekv41flash1214" || key == "deepseekv4" || key == "deepseek41flash" ||
        key == "ds41" || key.find("deepseek41") != std::string::npos ||
        key.find("deepseekv41") != std::string::npos) {
        out = make_ds41_spec();
        return true;
    }
    if (key == "glmloop" || key == "glm54" || key == "glm54loop" || key == "glm5loop" ||
        key == "glm4moeloop" || key == "glm5" || key.find("glm54") != std::string::npos ||
        key.find("glmloop") != std::string::npos) {
        out = make_glm54_spec();
        return true;
    }
    if (key == "inkling2loop" || key == "inkling2mini" || key == "inkling2" ||
        key == "inklingloop" || key == "inkling" || key.find("inkling2") != std::string::npos) {
        out = make_inkling2_mini_spec();
        return true;
    }
    if (key == "nemochonk" || key == "mistral5flash" || key == "mistral5" ||
        key == "mistralmamba2" || key == "mistral5moe" ||
        key.find("nemochonk") != std::string::npos || key.find("mistral5") != std::string::npos) {
        out = make_mistral5_flash_spec();
        return true;
    }
    if (key == "kexaone2" || key == "kexaone20" || key == "kexaone" || key == "exaone2" ||
        key == "exaonemoe" || key.find("exaone2") != std::string::npos) {
        out = make_kexaone2_spec();
        return true;
    }
    if (key == "ling33flash" || key == "ling33" || key == "lingflash" ||
        key == "bailingmoev3" || key.find("ling33") != std::string::npos) {
        out = make_ling33_flash_spec();
        return true;
    }
    if (key == "hy41flash" || key == "hy41" || key == "hy4flash" || key == "hy4" ||
        key == "hunyuan41flash" || key == "hunyuan41" ||
        key.find("hy41") != std::string::npos || key.find("hy4flash") != std::string::npos) {
        out = make_hy41_flash_spec();
        return true;
    }
    if (key == "motif3" || key == "motif3moe" || key.find("motif3") != std::string::npos) {
        out = make_motif3_spec();
        return true;
    }
    if (key == "qwen38next" || key == "qwen38flash" || key == "qwen38flashnext" ||
        key == "qwen38" || key == "qwen3next" || key.find("qwen38") != std::string::npos) {
        out = make_qwen38_flash_spec();
        return true;
    }
    return false;
}

// Throwing architecture detector for GGUF general.architecture or HF model_type.
inline ModelSpec detect_model_spec_from_arch(const std::string &arch) {
    ModelSpec out{};
    if (!try_detect_model_spec_from_arch(arch, out)) {
        throw std::invalid_argument("moduqb2::detect_model_spec_from_arch: unsupported architecture '" + arch + "'");
    }
    return out;
}

// Maps HuggingFace config.json to a roster ModelSpec and patches exact geometry & loop fields when present.
inline ModelSpec detect_model_spec_from_config_json(const Json &cfg) {
    if (cfg.type != Json::Type::object) {
        throw std::invalid_argument("moduqb2::detect_model_spec_from_config_json: config root must be a JSON object");
    }

    const Json *text_cfg = cfg.find("text_config");
    if (text_cfg && text_cfg->type != Json::Type::object) {
        text_cfg = nullptr;
    }

    ModelSpec s{};
    bool matched = false;

    auto try_match_string_field = [&](std::string_view field_name) {
        if (matched) return;
        if (const Json *v = detail::find_cfg_key(cfg, text_cfg, field_name)) {
            if (v->type == Json::Type::string) {
                matched = try_detect_model_spec_from_arch(v->text, s);
            }
        }
    };

    try_match_string_field("model_type");
    try_match_string_field("architecture");
    try_match_string_field("general.architecture");

    if (!matched) {
        if (const Json *arches = detail::find_cfg_key(cfg, text_cfg, "architectures")) {
            if (arches->type == Json::Type::array) {
                for (const Json &item : arches->items) {
                    if (item.type == Json::Type::string && try_detect_model_spec_from_arch(item.text, s)) {
                        matched = true;
                        break;
                    }
                }
            }
        }
    }

    if (!matched) {
        throw std::invalid_argument("moduqb2::detect_model_spec_from_config_json: unable to identify roster model from config.json");
    }

    // Patch core transformer geometry when present in JSON.
    detail::read_u32_any(cfg, text_cfg, {"num_hidden_layers", "n_layers", "n_layer", "num_layers"}, s.n_layers);
    detail::read_u32_any(cfg, text_cfg, {"hidden_size", "n_embd", "d_model"}, s.n_embd);
    detail::read_u32_any(cfg, text_cfg, {"vocab_size", "n_vocab"}, s.n_vocab);
    detail::read_u32_any(cfg, text_cfg, {"num_attention_heads", "n_heads", "n_head"}, s.n_heads);
    detail::read_u32_any(cfg, text_cfg, {"num_key_value_heads", "n_kv_heads", "num_kv_heads"}, s.n_kv_heads);
    detail::read_u32_any(cfg, text_cfg, {"head_dim", "qk_head_dim"}, s.head_dim);
    detail::read_u32_any(cfg, text_cfg, {"rope_dim", "qk_rope_head_dim", "rotary_dim"}, s.rope_dim);

    bool use_rope = true;
    if (detail::read_bool_any(cfg, text_cfg, {"use_rope"}, use_rope) && !use_rope) {
        s.rope_dim = 0u;
    }
    bool no_rope = false;
    if (detail::read_bool_any(cfg, text_cfg, {"no_rope"}, no_rope) && no_rope) {
        s.rope_dim = 0u;
    }

    detail::read_u32_any(cfg, text_cfg, {"q_lora_rank"}, s.q_lora_rank);
    detail::read_u32_any(cfg, text_cfg, {"kv_lora_rank"}, s.kv_lora_rank);
    detail::read_u32_any(cfg, text_cfg, {"o_groups"}, s.o_groups);
    detail::read_u32_any(cfg, text_cfg, {"o_lora_rank"}, s.o_lora_rank);
    detail::read_u32_any(cfg, text_cfg, {"sliding_window", "window_size", "swa_window_size", "pass2_sliding_window"}, s.window_size);
    detail::read_u32_any(cfg, text_cfg, {"index_n_heads", "indexer_num_heads", "idx_heads"}, s.idx_heads);
    detail::read_u32_any(cfg, text_cfg, {"index_head_dim", "indexer_head_dim", "idx_dim"}, s.idx_dim);
    detail::read_u32_any(cfg, text_cfg, {"index_topk", "indexer_topk", "idx_topk"}, s.idx_topk);
    detail::read_u32_any(cfg, text_cfg, {"n_hc_streams", "num_hc_streams", "mhc_streams"}, s.n_hc_streams);

    // Patch MoE / FFN geometry when present in JSON.
    detail::read_u32_any(cfg, text_cfg, {"n_routed_experts", "num_local_experts", "num_experts", "n_experts"}, s.n_experts);
    detail::read_u32_any(cfg, text_cfg, {"num_experts_per_tok", "n_experts_used", "moe_top_k", "top_k"}, s.n_experts_used);
    detail::read_u32_any(cfg, text_cfg, {"n_shared_experts", "num_shared_experts"}, s.n_shared_experts);
    detail::read_u32_any(cfg, text_cfg, {"moe_intermediate_size", "moe_inter_dim"}, s.moe_inter_dim);
    detail::read_u32_any(cfg, text_cfg, {"intermediate_size", "dense_inter_dim", "ffn_hidden_size"}, s.dense_inter_dim);
    detail::read_f32_any(cfg, text_cfg, {"routed_scaling_factor", "route_scale", "router_scale"}, s.route_scale);

    // Patch structural features.
    detail::read_u32_any(cfg, text_cfg, {"yoco_split_layer", "kv_share_start_layer"}, s.yoco_split_layer);
    detail::read_bool_any(cfg, text_cfg, {"has_engram", "use_engram"}, s.has_engram);
    detail::read_bool_any(cfg, text_cfg, {"has_dspark", "use_dspark"}, s.has_dspark);
    detail::read_u32_any(cfg, text_cfg, {"max_position_embeddings", "max_context_length", "max_seq_len", "max_context"}, s.max_context);

    // Patch LoopSpec fields (supporting both flat keys and nested `loop_config` / `loop` objects).
    const Json *loop_sub = detail::find_cfg_key(cfg, text_cfg, "loop_config");
    if (!loop_sub || loop_sub->type != Json::Type::object) {
        loop_sub = detail::find_cfg_key(cfg, text_cfg, "loop");
        if (loop_sub && loop_sub->type != Json::Type::object) loop_sub = nullptr;
    }
    const Json &loop_primary = loop_sub ? *loop_sub : cfg;
    const Json *loop_fallback = loop_sub ? &cfg : text_cfg;

    uint32_t prelude_val = s.loop.prelude_layers;
    uint32_t core_start_val = s.loop.core_start;
    uint32_t core_end_val = s.loop.core_end;
    uint32_t core_len_val = 0u;
    const bool has_prelude = detail::read_u32_any(loop_primary, loop_fallback, {"prelude_layers", "num_prelude_layers"}, prelude_val);
    const bool has_cstart = detail::read_u32_any(loop_primary, loop_fallback, {"core_start", "core_start_layer", "loop_start_layer"}, core_start_val);
    const bool has_cend = detail::read_u32_any(loop_primary, loop_fallback, {"core_end", "core_end_layer", "loop_end_layer"}, core_end_val);
    const bool has_clen = detail::read_u32_any(loop_primary, loop_fallback, {"core_layers", "num_core_layers", "loop_num_layers"}, core_len_val);

    if (has_prelude && !has_cstart) core_start_val = prelude_val;
    if (has_cstart && !has_prelude) prelude_val = core_start_val;
    if (!has_cend && has_clen) core_end_val = core_start_val + core_len_val;

    s.loop.prelude_layers = prelude_val;
    s.loop.core_start = core_start_val;
    s.loop.core_end = core_end_val;

    detail::read_u32_any(loop_primary, loop_fallback,
                         {"num_passes", "loop_passes", "num_loop_passes", "num_recurrent_steps", "recurrent_steps", "default_num_passes"},
                         s.loop.num_passes);
    detail::read_bool_any(loop_primary, loop_fallback, {"varloop", "use_varloop", "adaptive_loop"}, s.loop.varloop);
    detail::read_bool_any(loop_primary, loop_fallback,
                          {"has_cross_pass_messages", "use_cross_pass_messages", "cross_pass_messages"},
                          s.loop.has_cross_pass_messages);
    uint32_t msg_rank = 0u;
    if (detail::read_u32_any(loop_primary, loop_fallback, {"cross_pass_message_rank", "message_rank"}, msg_rank)) {
        s.loop.has_cross_pass_messages = (msg_rank > 0u);
    }
    detail::read_bool_any(loop_primary, loop_fallback,
                          {"loop_damp_gates", "has_damp_gates", "use_loop_damp_gates"},
                          s.loop.has_damp_gates);
    detail::read_bool_any(loop_primary, loop_fallback,
                          {"index_share", "use_index_share", "share_dsa_index"},
                          s.loop.index_share);

    return s;
}

// Patches ModelExtraSpec from HuggingFace config.json for family-specific fields (softcaps, RelPos, first_k_dense, etc.).
inline ModelExtraSpec detect_model_extra_from_config_json(const Json &cfg, ModelFamily family) {
    ModelExtraSpec e = get_model_extra_spec(family);
    if (cfg.type != Json::Type::object) return e;
    const Json *text_cfg = cfg.find("text_config");
    if (text_cfg && text_cfg->type != Json::Type::object) text_cfg = nullptr;

    detail::read_u32_any(cfg, text_cfg, {"first_k_dense_replace", "first_k_dense"}, e.first_k_dense);
    detail::read_u32_any(cfg, text_cfg, {"d_rel", "rel_pos_dim"}, e.d_rel);
    detail::read_u32_any(cfg, text_cfg, {"rel_extent", "rel_pos_extent"}, e.rel_extent);
    detail::read_u32_any(cfg, text_cfg, {"shortconv_kernel_size", "shortconv_k", "conv_kernel"}, e.shortconv_k);
    detail::read_u32_any(cfg, text_cfg, {"cross_pass_message_rank", "message_rank"}, e.cross_pass_msg_rank);
    detail::read_u32_any(cfg, text_cfg, {"attn_res_block_size", "block_attn_res_size"}, e.attn_res_block_size);
    detail::read_u32_any(cfg, text_cfg, {"global_layer_period"}, e.global_layer_period);
    detail::read_u32_any(cfg, text_cfg, {"num_nextn_predict_layers", "mtp_depth", "num_mtp_layers"}, e.mtp_depth);
    detail::read_f32_any(cfg, text_cfg, {"gate_softcap"}, e.gate_softcap);
    detail::read_f32_any(cfg, text_cfg, {"up_softcap"}, e.up_softcap);
    detail::read_f32_any(cfg, text_cfg, {"final_logit_softcap"}, e.final_logit_softcap);
    detail::read_f32_any(cfg, text_cfg, {"qk_l2_clip_threshold"}, e.qk_l2_clip_threshold);
    detail::read_f32_any(cfg, text_cfg, {"rel_l2_clip_threshold"}, e.rel_l2_clip_threshold);
    detail::read_f32_any(cfg, text_cfg, {"log_scale_alpha", "attn_log_scale_alpha"}, e.log_scale_alpha);
    detail::read_f32_any(cfg, text_cfg, {"log_scale_floor", "attn_log_scale_floor"}, e.log_scale_floor);
    detail::read_bool_any(cfg, text_cfg, {"pass2_swa", "use_pass2_swa"}, e.pass2_swa);
    detail::read_bool_any(cfg, text_cfg, {"has_ple", "use_ple"}, e.has_ple);
    return e;
}

} // namespace moduqb2
