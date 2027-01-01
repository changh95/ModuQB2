// SPDX-License-Identifier: Apache-2.0
// ModuQB2 device-free unit tests for M4 Declarative LoopGraph IR, All 9 Roster Model Specs,
// HuggingFace config.json detection, and Looped/Hybrid AVX-512 Execution Primitives.

#include "json.h"
#include "loop_graph.h"
#include "roster_specs.h"
#include "unicode.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace moduqb2;

// Weak UTF-8 fallback matching engine/common/unicode.cpp so standalone compilation against
// engine/common/json.cpp links cleanly while yielding to strong symbols when unicode.cpp is linked.
__attribute__((weak)) void append_utf8(std::string &result, uint32_t codepoint) {
    if (codepoint <= 0x7fu) {
        result.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7ffu) {
        result.push_back(static_cast<char>(0xc0u | (codepoint >> 6)));
        result.push_back(static_cast<char>(0x80u | (codepoint & 0x3fu)));
    } else if (codepoint <= 0xffffu) {
        result.push_back(static_cast<char>(0xe0u | (codepoint >> 12)));
        result.push_back(static_cast<char>(0x80u | ((codepoint >> 6) & 0x3fu)));
        result.push_back(static_cast<char>(0x80u | (codepoint & 0x3fu)));
    } else {
        result.push_back(static_cast<char>(0xf0u | (codepoint >> 18)));
        result.push_back(static_cast<char>(0x80u | ((codepoint >> 12) & 0x3fu)));
        result.push_back(static_cast<char>(0x80u | ((codepoint >> 6) & 0x3fu)));
        result.push_back(static_cast<char>(0x80u | (codepoint & 0x3fu)));
    }
}

__attribute__((weak)) uint32_t next_utf8(std::string_view text, size_t &offset) {
    const uint8_t first = static_cast<uint8_t>(text[offset++]);
    if (first < 0x80u) return first;
    int extra = 0;
    uint32_t result = 0u;
    if ((first & 0xe0u) == 0xc0u) {
        extra = 1;
        result = first & 0x1fu;
    } else if ((first & 0xf0u) == 0xe0u) {
        extra = 2;
        result = first & 0x0fu;
    } else if ((first & 0xf8u) == 0xf0u) {
        extra = 3;
        result = first & 0x07u;
    } else {
        return 0xfffdu;
    }
    if (offset + static_cast<size_t>(extra) > text.size()) {
        offset = text.size();
        return 0xfffdu;
    }
    for (int i = 0; i < extra; ++i) {
        const uint8_t byte = static_cast<uint8_t>(text[offset]);
        if ((byte & 0xc0u) != 0x80u) return 0xfffdu;
        ++offset;
        result = (result << 6) | (byte & 0x3fu);
    }
    return result;
}

#define LG_CHECK(cond)                                                                        \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

// =============================================================================
// 1. All 9 Roster Specs & LoopGraph Compilation / Invariant Validation
// =============================================================================
void test_all_9_roster_graphs() {
    const auto roster = make_roster_specs();
    LG_CHECK(roster.size() == 9u);

    for (const ModelSpec &spec : roster) {
        const LoopGraph g = LoopGraph::compile(spec);
        std::string err;
        LG_CHECK(g.validate(&err));
        LG_CHECK(g.num_physical_layers() == spec.n_layers);
        LG_CHECK(g.num_visits() == spec.loop.logical_layers(spec.n_layers));
        LG_CHECK(g.kv_alias_map().num_logical_slots() == g.num_visits());
    }

    // 1. DeepSeek-V4.1-Flash-1214
    {
        const ModelSpec s = make_ds41_spec();
        const LoopGraph g = LoopGraph::compile(s);
        LG_CHECK(g.validate());
        LG_CHECK(s.n_layers == 40u && s.n_embd == 5120u && s.n_vocab == 129280u);
        LG_CHECK(s.n_heads == 64u && s.n_kv_heads == 1u && s.head_dim == 512u && s.rope_dim == 64u);
        LG_CHECK(s.n_experts == 384u && s.n_experts_used == 6u && s.n_shared_experts == 1u);
        LG_CHECK(s.moe_inter_dim == 2304u && s.yoco_split_layer == 20u && s.n_hc_streams == 4u);
        LG_CHECK(s.has_engram && s.has_dspark && s.max_context == 1048576u);
        LG_CHECK(g.num_visits() == 40u);
        // Verify YOCO KV sharing (L20..L39 share physical slot 20 with compress_ratio 2)
        for (uint32_t l = 20u; l < 40u; ++l) {
            LG_CHECK(g.visit(l).kv_physical_slot == 20u);
            LG_CHECK(g.visit(l).index_owner_visit == 20u);
            LG_CHECK(g.kv_alias_map().resolve(l).compress_ratio == 2u);
        }
        LG_CHECK(g.visit(1u).has_engram && g.visit(14u).has_engram && !g.visit(0u).has_engram);
    }

    // 2. GLM-5.4 (78L physical -> 106 visits: prelude 0..27 + core 28..55 x 2 + epilogue 56..77)
    {
        const ModelSpec s = make_glm54_spec();
        const LoopGraph g = LoopGraph::compile(s);
        LG_CHECK(g.validate());
        LG_CHECK(s.n_layers == 78u && s.n_embd == 6144u && s.n_vocab == 154880u);
        LG_CHECK(s.n_heads == 64u && s.kv_lora_rank == 512u);
        LG_CHECK(s.idx_heads == 32u && s.idx_dim == 128u && s.idx_topk == 2048u);
        LG_CHECK(s.n_experts == 256u && s.n_experts_used == 8u && s.n_shared_experts == 1u);
        LG_CHECK(s.loop.is_looped() && s.loop.core_start == 28u && s.loop.core_end == 56u);
        LG_CHECK(s.loop.num_passes == 2u && s.loop.has_damp_gates && s.loop.index_share);
        LG_CHECK(s.max_context == 1048576u);

        LG_CHECK(g.num_visits() == 106u);
        LG_CHECK(g.kv_alias_map().num_logical_slots() == 106u);
        LG_CHECK(g.kv_alias_map().num_physical_slots() == 78u);
        LG_CHECK(g.num_dense_ffn_visits() == 3u); // first_k_dense = 3 (L0, L1, L2)
        LG_CHECK(g.num_moe_visits() == 103u);
        LG_CHECK(g.num_global_visits() == 78u);   // 28 prelude + 28 pass-0 core + 22 epilogue
        LG_CHECK(g.num_swa_visits() == 28u);      // 28 pass-1 core (Pass-2 SWA)

        for (uint32_t l = 0u; l < 3u; ++l) LG_CHECK(g.visit(l).is_dense_ffn);
        for (uint32_t l = 3u; l < 28u; ++l) {
            const VisitNode &v = g.visit(l);
            LG_CHECK(!v.is_dense_ffn && v.pass_idx == 0u && !v.has_loop_damp_gate && !v.has_index_share);
            LG_CHECK(v.is_global && !v.is_swa);
        }
        // Core Pass 0 (visits 28..55) & Core Pass 1 (visits 56..83)
        for (uint32_t c = 0u; c < 28u; ++c) {
            const VisitNode &p0 = g.visit(28u + c);
            const VisitNode &p1 = g.visit(56u + c);
            LG_CHECK(p0.physical_layer == 28u + c && p0.pass_idx == 0u);
            LG_CHECK(p1.physical_layer == 28u + c && p1.pass_idx == 1u);
            LG_CHECK(p0.kv_physical_slot == 28u + c && p0.kv_codebook_slice == 0u);
            LG_CHECK(p1.kv_physical_slot == 28u + c && p1.kv_codebook_slice == 1u);
            LG_CHECK(p0.has_loop_damp_gate && p1.has_loop_damp_gate);
            LG_CHECK(p0.has_index_share && p1.has_index_share);
            LG_CHECK(p0.index_owner_visit == p0.visit_idx);
            LG_CHECK(p1.index_owner_visit == p0.visit_idx);
            LG_CHECK(p0.is_global && !p0.is_swa);
            LG_CHECK(p1.is_swa && !p1.is_global);
        }
        // Epilogue (visits 84..105 -> physical 56..77)
        for (uint32_t e = 0u; e < 22u; ++e) {
            const VisitNode &v = g.visit(84u + e);
            LG_CHECK(v.physical_layer == 56u + e && v.pass_idx == 0u);
            LG_CHECK(v.kv_physical_slot == 56u + e && v.kv_codebook_slice == 0u);
            LG_CHECK(v.is_global && !v.is_swa && !v.has_loop_damp_gate);
        }
    }

    // 3. Inkling-2-Mini (24L physical -> 48 visits: prelude 0..5 + core 6..17 x 3 + epilogue 18..23)
    {
        const ModelSpec s = make_inkling2_mini_spec();
        const ModelExtraSpec ex = get_model_extra_spec(s.family);
        const LoopGraph g = LoopGraph::compile(s);
        LG_CHECK(g.validate());
        LG_CHECK(s.n_layers == 24u && s.n_embd == 2304u && s.n_vocab == 201024u);
        LG_CHECK(s.n_heads == 24u && s.n_kv_heads == 8u && s.head_dim == 128u);
        LG_CHECK(s.rope_dim == 0u && s.window_size == 1024u);
        LG_CHECK(ex.d_rel == 16u && ex.rel_extent == 1024u && ex.shortconv_k == 4u);
        LG_CHECK(ex.cross_pass_msg_rank == 64u && ex.attn_res_block_size == 6u);
        LG_CHECK(s.n_experts == 128u && s.n_experts_used == 8u && s.n_shared_experts == 0u);
        LG_CHECK(s.moe_inter_dim == 1152u && s.route_scale == 8.0f);
        LG_CHECK(ex.gate_softcap == 4.0f && ex.up_softcap == 25.0f && ex.final_logit_softcap == 30.0f);
        LG_CHECK(s.has_dspark && s.max_context == 1048576u);

        LG_CHECK(g.num_visits() == 48u);
        LG_CHECK(g.kv_alias_map().num_logical_slots() == 48u);
        LG_CHECK(g.kv_alias_map().num_physical_slots() == 24u);
        LG_CHECK(g.num_global_visits() == 8u); // L5(1x) + L11(3x) + L17(3x) + L23(1x)
        LG_CHECK(g.num_swa_visits() == 40u);   // 5 + 10*3 + 5
        LG_CHECK(g.visit_count_for_physical_layer(5u) == 1u);
        LG_CHECK(g.visit_count_for_physical_layer(11u) == 3u);
        LG_CHECK(g.visit_count_for_physical_layer(17u) == 3u);
        LG_CHECK(g.visit_count_for_physical_layer(23u) == 1u);

        // Verify exact global visits (last visit of each 6L Block AttnRes block!)
        const uint32_t expect_global_visits[8] = {5u, 11u, 17u, 23u, 29u, 35u, 41u, 47u};
        const uint32_t expect_global_phys[8]   = {5u, 11u, 17u, 11u, 17u, 11u, 17u, 23u};
        for (uint32_t b = 0u; b < 8u; ++b) {
            const VisitNode &gv = g.visit(expect_global_visits[b]);
            LG_CHECK(gv.is_global && !gv.is_swa);
            LG_CHECK(gv.physical_layer == expect_global_phys[b]);
            LG_CHECK(gv.attn_res_block_id == b);
        }

        // Verify ShortConv, Block AttnRes 6L grouping, CrossPassMessage flags, and codebook slices
        for (uint32_t v_idx = 0u; v_idx < 48u; ++v_idx) {
            const VisitNode &v = g.visit(v_idx);
            LG_CHECK(v.has_shortconv);
            LG_CHECK(v.attn_res_block_id == v_idx / 6u);
            const bool in_core = (v_idx >= 6u && v_idx < 42u);
            LG_CHECK(v.has_cross_pass_message == in_core);
            if (in_core) {
                const uint32_t expected_pass = (v_idx - 6u) / 12u;
                const uint32_t expected_phys = 6u + ((v_idx - 6u) % 12u);
                LG_CHECK(v.pass_idx == expected_pass);
                LG_CHECK(v.physical_layer == expected_phys);
                LG_CHECK(v.kv_physical_slot == expected_phys);
                LG_CHECK(v.kv_codebook_slice == expected_pass);
            }
        }
    }

    // 4. Mistral 5 Flash (NemoChonk): 40 blocks (32 Mamba-2 recurrent + 8 Sparse MQA), 28 MoE x 512E top-10 + 1 shared
    {
        const ModelSpec s = make_mistral5_flash_spec();
        const LoopGraph g = LoopGraph::compile(s);
        LG_CHECK(g.validate());
        LG_CHECK(g.num_visits() == 40u);
        LG_CHECK(g.num_recurrent_visits() == 32u);
        LG_CHECK(g.num_global_visits() == 8u);
        LG_CHECK(g.num_swa_visits() == 0u);
        LG_CHECK(g.num_moe_visits() == 28u && g.num_dense_ffn_visits() == 12u);
        LG_CHECK(s.n_embd == 4096u && s.n_vocab == 131072u && s.n_kv_heads == 1u);
        LG_CHECK(s.n_experts == 512u && s.n_experts_used == 10u && s.n_shared_experts == 1u);
        LG_CHECK(s.max_context == 1048576u);
    }

    // 5. K-EXAONE 2.0: 48L GqaSwaFull, 128E top-8 + 1 shared
    {
        const ModelSpec s = make_kexaone2_spec();
        const LoopGraph g = LoopGraph::compile(s);
        LG_CHECK(g.validate());
        LG_CHECK(g.num_visits() == 48u && s.n_embd == 4096u);
        LG_CHECK(s.seq_mixer == SeqMixerKind::GqaSwaFull);
        LG_CHECK(s.n_experts == 128u && s.n_experts_used == 8u && s.n_shared_experts == 1u);
        LG_CHECK(g.num_global_visits() == 12u && g.num_swa_visits() == 36u);
    }

    // 6. Ling 3.3 Flash: 48L MlaDsaIndexShare + MTP, 256E top-8 + 1 shared
    {
        const ModelSpec s = make_ling33_flash_spec();
        const LoopGraph g = LoopGraph::compile(s);
        LG_CHECK(g.validate());
        LG_CHECK(g.num_visits() == 48u);
        LG_CHECK(s.seq_mixer == SeqMixerKind::MlaDsaIndexShare);
        LG_CHECK(s.n_experts == 256u && s.n_experts_used == 8u && s.n_shared_experts == 1u);
        LG_CHECK(g.num_global_visits() == 48u && g.extra().mtp_depth >= 1u);
    }

    // 7. Hy4.1-flash: 42L (12 Sparse + 30 SWA), 41 MoE x 512E top-16 + 1 shared + Engram
    {
        const ModelSpec s = make_hy41_flash_spec();
        const LoopGraph g = LoopGraph::compile(s);
        LG_CHECK(g.validate());
        LG_CHECK(g.num_visits() == 42u && s.n_embd == 4096u && s.max_context == 1048576u);
        LG_CHECK(g.num_global_visits() == 12u && g.num_swa_visits() == 30u);
        LG_CHECK(g.num_moe_visits() == 41u && g.num_dense_ffn_visits() == 1u);
        LG_CHECK(s.n_experts == 512u && s.n_experts_used == 16u && s.n_shared_experts == 1u);
        LG_CHECK(s.has_engram && g.visit(1u).has_engram && g.visit(15u).has_engram);
    }

    // 8. Motif-3: 40L GqaSwaFull, 128E top-8 + 1 shared
    {
        const ModelSpec s = make_motif3_spec();
        const LoopGraph g = LoopGraph::compile(s);
        LG_CHECK(g.validate());
        LG_CHECK(g.num_visits() == 40u);
        LG_CHECK(s.seq_mixer == SeqMixerKind::GqaSwaFull);
        LG_CHECK(s.n_experts == 128u && s.n_experts_used == 8u && s.n_shared_experts == 1u);
        LG_CHECK(g.num_global_visits() == 10u && g.num_swa_visits() == 30u);
    }

    // 9. Qwen3.8-Flash-Next: 48L GdnQsaHybrid, 512E top-10 + 1 shared, PLE + MTP-4
    {
        const ModelSpec s = make_qwen38_flash_spec();
        const LoopGraph g = LoopGraph::compile(s);
        LG_CHECK(g.validate());
        LG_CHECK(g.num_visits() == 48u);
        LG_CHECK(s.seq_mixer == SeqMixerKind::GdnQsaHybrid);
        LG_CHECK(s.n_experts == 512u && s.n_experts_used == 10u && s.n_shared_experts == 1u);
        LG_CHECK(g.num_recurrent_visits() == 36u && g.num_global_visits() == 12u);
        LG_CHECK(g.extra().has_ple && g.extra().mtp_depth == 4u);
    }

    // Negative invariant test: misconfigured looped core_end > n_layers must fail validate().
    {
        ModelSpec bad = make_inkling2_mini_spec();
        bad.loop.core_end = 30u; // > n_layers=24
        const LoopGraph g_bad = LoopGraph::compile(bad);
        std::string err;
        LG_CHECK(!g_bad.validate(&err));
        LG_CHECK(!err.empty());
    }

    std::printf("[PASS] All 9 roster ModelSpecs & LoopGraphs compiled and validated "
                "(DS4.1=40, GLM-5.4=78->106, Inkling-2-Mini=24->48, Mistral-5=40[32R+8MQA], "
                "K-EXAONE=48, Ling-3.3=48, Hy4.1=42[12S+30SWA], Motif-3=40, Qwen3.8=48[36GDN+12QSA])\n");
}

// =============================================================================
// 2. Architecture & HuggingFace config.json Detection + Dimension Patching
// =============================================================================
void test_config_detection() {
    // 2a. GGUF architecture / alias detection across all 9 roster families
    LG_CHECK(detect_model_spec_from_arch("deepseek41").family == ModelFamily::DeepSeekV41Flash);
    LG_CHECK(detect_model_spec_from_arch("glm_loop").family == ModelFamily::Glm54Loop);
    LG_CHECK(detect_model_spec_from_arch("inkling2_loop").family == ModelFamily::Inkling2Mini);
    LG_CHECK(detect_model_spec_from_arch("nemochonk").family == ModelFamily::Mistral5Flash);
    LG_CHECK(detect_model_spec_from_arch("kexaone2").family == ModelFamily::KExaone2);
    LG_CHECK(detect_model_spec_from_arch("ling33_flash").family == ModelFamily::Ling33Flash);
    LG_CHECK(detect_model_spec_from_arch("hy41_flash").family == ModelFamily::Hy4Flash);
    LG_CHECK(detect_model_spec_from_arch("motif3").family == ModelFamily::Motif3);
    LG_CHECK(detect_model_spec_from_arch("qwen38next").family == ModelFamily::Qwen38Flash);

    bool threw_unknown = false;
    try {
        (void)detect_model_spec_from_arch("nonexistent_model_xyz");
    } catch (const std::invalid_argument &) {
        threw_unknown = true;
    }
    LG_CHECK(threw_unknown);

    // 2b. Realistic Inkling-2-Mini HuggingFace config.json (with custom patched dimensions)
    const char *inkling_json_str = R"({
        "model_type": "inkling2_loop",
        "architectures": ["Inkling2LoopForCausalLM"],
        "num_hidden_layers": 24,
        "hidden_size": 2304,
        "vocab_size": 201024,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "use_rope": false,
        "d_rel": 16,
        "rel_extent": 1024,
        "sliding_window": 1024,
        "shortconv_kernel_size": 4,
        "prelude_layers": 6,
        "core_layers": 12,
        "num_loop_passes": 3,
        "varloop": true,
        "cross_pass_message_rank": 64,
        "attn_res_block_size": 6,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "n_shared_experts": 0,
        "moe_intermediate_size": 1152,
        "gate_softcap": 4.0,
        "up_softcap": 25.0,
        "routed_scaling_factor": 8.0,
        "final_logit_softcap": 30.0,
        "max_position_embeddings": 1048576
    })";
    const Json ink_cfg = parse_json(inkling_json_str);
    const ModelSpec ink_spec = detect_model_spec_from_config_json(ink_cfg);
    const ModelExtraSpec ink_extra = detect_model_extra_from_config_json(ink_cfg, ink_spec.family);
    LG_CHECK(ink_spec.family == ModelFamily::Inkling2Mini);
    LG_CHECK(ink_spec.n_layers == 24u && ink_spec.n_embd == 2304u && ink_spec.n_vocab == 201024u);
    LG_CHECK(ink_spec.n_heads == 24u && ink_spec.n_kv_heads == 8u && ink_spec.head_dim == 128u);
    LG_CHECK(ink_spec.rope_dim == 0u && ink_spec.window_size == 1024u);
    LG_CHECK(ink_spec.loop.prelude_layers == 6u && ink_spec.loop.core_start == 6u && ink_spec.loop.core_end == 18u);
    LG_CHECK(ink_spec.loop.num_passes == 3u && ink_spec.loop.varloop && ink_spec.loop.has_cross_pass_messages);
    LG_CHECK(ink_spec.n_experts == 128u && ink_spec.n_experts_used == 8u && ink_spec.n_shared_experts == 0u);
    LG_CHECK(ink_spec.moe_inter_dim == 1152u && std::fabs(ink_spec.route_scale - 8.0f) < 1e-6f);
    LG_CHECK(ink_extra.d_rel == 16u && ink_extra.rel_extent == 1024u && ink_extra.shortconv_k == 4u);
    LG_CHECK(ink_extra.gate_softcap == 4.0f && ink_extra.up_softcap == 25.0f && ink_extra.final_logit_softcap == 30.0f);
    const LoopGraph ink_graph = LoopGraph::compile(ink_spec, ink_extra);
    LG_CHECK(ink_graph.validate() && ink_graph.num_visits() == 48u);

    // 2c. Realistic GLM-5.4 HuggingFace config.json (multimodal wrapper with nested text_config & overrides)
    const char *glm54_json_str = R"({
        "model_type": "glm_loop",
        "text_config": {
            "num_hidden_layers": 78,
            "hidden_size": 6144,
            "vocab_size": 154880,
            "num_attention_heads": 64,
            "kv_lora_rank": 512,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "n_routed_experts": 256,
            "num_experts_per_tok": 8,
            "n_shared_experts": 1,
            "first_k_dense_replace": 3,
            "loop_config": {
                "loop_start_layer": 28,
                "loop_end_layer": 56,
                "num_loop_passes": 2,
                "loop_damp_gates": true,
                "index_share": true
            },
            "pass2_sliding_window": 4096,
            "max_position_embeddings": 1048576
        }
    })";
    const Json glm_cfg = parse_json(glm54_json_str);
    const ModelSpec glm_spec = detect_model_spec_from_config_json(glm_cfg);
    const ModelExtraSpec glm_extra = detect_model_extra_from_config_json(glm_cfg, glm_spec.family);
    LG_CHECK(glm_spec.family == ModelFamily::Glm54Loop);
    LG_CHECK(glm_spec.n_layers == 78u && glm_spec.n_embd == 6144u && glm_spec.n_vocab == 154880u);
    LG_CHECK(glm_spec.n_heads == 64u && glm_spec.kv_lora_rank == 512u);
    LG_CHECK(glm_spec.idx_heads == 32u && glm_spec.idx_dim == 128u && glm_spec.idx_topk == 2048u);
    LG_CHECK(glm_spec.window_size == 4096u); // Patched from pass2_sliding_window!
    LG_CHECK(glm_spec.loop.prelude_layers == 28u && glm_spec.loop.core_start == 28u && glm_spec.loop.core_end == 56u);
    LG_CHECK(glm_spec.loop.num_passes == 2u && glm_spec.loop.has_damp_gates && glm_spec.loop.index_share);
    LG_CHECK(glm_extra.first_k_dense == 3u);
    const LoopGraph glm_graph = LoopGraph::compile(glm_spec, glm_extra);
    LG_CHECK(glm_graph.validate() && glm_graph.num_visits() == 106u);

    std::printf("[PASS] Architecture & HuggingFace config.json detection + dimension patching (Inkling-2-Mini & GLM-5.4)\n");
}

// =============================================================================
// 3. BlockAttnRes Exact Parity & Multi-Block Invariants
// =============================================================================
void test_block_attn_res() {
    std::mt19937 rng(20270102u);
    std::normal_distribution<float> dist(0.0f, 0.75f);

    for (uint32_t dim : {uint32_t(73u), uint32_t(2304u)}) {
        BlockAttnRes res;
        res.init(dim, 12u);

        std::vector<float> embd(dim);
        for (float &v : embd) v = dist(rng);
        res.reset(embd.data());
        LG_CHECK(res.num_completed_blocks() == 1u && !res.has_partial() && res.num_candidates() == 1u);

        // Single-candidate identity check
        std::vector<float> q_zero(dim, 0.0f), out(dim, 0.0f);
        float w1 = 0.0f;
        LG_CHECK(res.aggregate(q_zero.data(), out.data(), true, nullptr, 1e-6f, 1.0f, &w1) == 1u);
        LG_CHECK(std::fabs(w1 - 1.0f) < 1e-6f);
        for (uint32_t d = 0u; d < dim; ++d) LG_CHECK(std::fabs(out[d] - embd[d]) < 1e-6f);

        // Build 5 completed blocks + 1 active partial block (simulating Inkling-2-Mini 6L blocks)
        std::vector<std::vector<float>> cand_ref;
        cand_ref.push_back(embd);
        for (uint32_t b = 0u; b < 4u; ++b) {
            std::vector<float> blk_sum(dim, 0.0f);
            for (uint32_t step = 0u; step < 6u; ++step) {
                std::vector<float> delta(dim);
                for (uint32_t d = 0u; d < dim; ++d) {
                    delta[d] = dist(rng) * 0.25f;
                    blk_sum[d] += delta[d];
                }
                res.accumulate_partial(delta.data());
            }
            res.commit_block();
            cand_ref.push_back(std::move(blk_sum));
        }
        // Active partial block (3 layers accumulated, uncommitted)
        std::vector<float> partial_ref(dim, 0.0f);
        for (uint32_t step = 0u; step < 3u; ++step) {
            std::vector<float> delta(dim);
            for (uint32_t d = 0u; d < dim; ++d) {
                delta[d] = dist(rng) * 0.3f;
                partial_ref[d] += delta[d];
            }
            res.accumulate_partial(delta.data());
        }
        cand_ref.push_back(partial_ref);
        LG_CHECK(res.num_completed_blocks() == 5u && res.has_partial() && res.num_candidates() == 6u);

        // Zero query -> uniform 1/6 weights
        float weights_u[6] = {};
        LG_CHECK(res.aggregate(q_zero.data(), out.data(), true, nullptr, 1e-6f, 1.0f, weights_u) == 6u);
        for (uint32_t b = 0u; b < 6u; ++b) LG_CHECK(std::fabs(weights_u[b] - (1.0f / 6.0f)) < 1e-6f);

        // Exact FP64 parity for both use_rms_norm=true (with & without rms_weight) and use_rms_norm=false
        std::vector<float> query(dim), rms_w(dim);
        for (float &v : query) v = dist(rng) * 0.2f;
        for (float &v : rms_w) v = 0.5f + std::fabs(dist(rng));

        for (int mode = 0; mode < 3; ++mode) {
            const bool use_rms = (mode != 2);
            const float *rw = (mode == 1) ? rms_w.data() : nullptr;
            const float eps = 1e-6f;
            const float scale = 1.0f / std::sqrt(float(dim));

            float weights_got[6] = {};
            res.aggregate(query.data(), out.data(), use_rms, rw, eps, scale, weights_got);

            double scores_ref[6] = {};
            double max_s = -1e300;
            for (uint32_t b = 0u; b < 6u; ++b) {
                double ss = 0.0;
                for (uint32_t d = 0u; d < dim; ++d) ss += double(cand_ref[b][d]) * double(cand_ref[b][d]);
                const double inv_rms = 1.0 / std::sqrt(ss / double(dim) + double(eps));
                double dot = 0.0;
                for (uint32_t d = 0u; d < dim; ++d) {
                    double kv = double(cand_ref[b][d]);
                    if (use_rms) kv = kv * inv_rms * (rw ? double(rw[d]) : 1.0);
                    dot += double(query[d]) * kv;
                }
                scores_ref[b] = dot * double(scale);
                if (scores_ref[b] > max_s) max_s = scores_ref[b];
            }
            double sum_e = 0.0;
            for (uint32_t b = 0u; b < 6u; ++b) {
                scores_ref[b] = std::exp(scores_ref[b] - max_s);
                sum_e += scores_ref[b];
            }
            double w_sum = 0.0;
            for (uint32_t b = 0u; b < 6u; ++b) {
                scores_ref[b] /= sum_e;
                w_sum += double(weights_got[b]);
                LG_CHECK(std::fabs(double(weights_got[b]) - scores_ref[b]) < 1e-5);
            }
            LG_CHECK(std::fabs(w_sum - 1.0) < 1e-5);

            float max_err = 0.0f;
            for (uint32_t d = 0u; d < dim; ++d) {
                double ref = 0.0;
                for (uint32_t b = 0u; b < 6u; ++b) ref += scores_ref[b] * double(cand_ref[b][d]);
                max_err = std::max(max_err, std::fabs(out[d] - float(ref)));
            }
            LG_CHECK(max_err < 1e-5f);
        }
    }

    std::printf("[PASS] BlockAttnRes: exact FP64 parity (RMSNorm on/off/weighted, tail & dim=2304, 6L blocks)\n");
}

// =============================================================================
// 4. CrossPassMessageBus Exact Parity & Double-Buffered Pass Handoff
// =============================================================================
void test_cross_pass_message_bus() {
    std::mt19937 rng(20270103u);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    struct Case { uint32_t dim; uint32_t rank; };
    const Case cases[2] = {{133u, 19u}, {2304u, 64u}};

    for (const Case &cs : cases) {
        CrossPassMessageBus bus;
        bus.init(cs.dim, cs.rank, /*num_slots=*/2u);
        LG_CHECK(!bus.has_prev_message(0u) && !bus.has_prev_message(1u));

        std::vector<float> h(cs.dim), h_next(cs.dim), m_out(cs.dim);
        std::vector<float> w_down(size_t(cs.rank) * cs.dim), w_up(size_t(cs.dim) * cs.rank);
        std::vector<float> b_down(cs.rank), b_up(cs.dim), gate_vec(cs.dim);
        for (float &v : h) v = dist(rng);
        for (float &v : w_down) v = dist(rng) * 0.1f;
        for (float &v : w_up) v = dist(rng) * 0.1f;
        for (float &v : b_down) v = dist(rng) * 0.05f;
        for (float &v : b_up) v = dist(rng) * 0.05f;
        for (float &v : gate_vec) v = dist(rng);

        // Pass 0: no previous message -> inject must be exact identity copy
        bus.inject(h.data(), 0.75f, h_next.data(), 0u);
        LG_CHECK(std::memcmp(h.data(), h_next.data(), cs.dim * sizeof(float)) == 0);

        // Produce message on Pass 0 for slot 1 and verify exact FP64 scalar parity
        bus.produce(h.data(), w_down.data(), w_up.data(), 1u, b_down.data(), b_up.data(), m_out.data());
        std::vector<double> bn_ref(cs.rank, 0.0);
        for (uint32_t r = 0u; r < cs.rank; ++r) {
            double z = double(b_down[r]);
            for (uint32_t d = 0u; d < cs.dim; ++d) {
                z += double(w_down[size_t(r) * cs.dim + d]) * double(h[d]);
            }
            bn_ref[r] = z / (1.0 + std::exp(-z)); // SiLU(z)
        }
        std::vector<double> m_ref(cs.dim, 0.0);
        float max_m_err = 0.0f;
        for (uint32_t d = 0u; d < cs.dim; ++d) {
            double acc = double(b_up[d]);
            for (uint32_t r = 0u; r < cs.rank; ++r) {
                acc += double(w_up[size_t(d) * cs.rank + r]) * bn_ref[r];
            }
            m_ref[d] = acc;
            max_m_err = std::max(max_m_err, std::fabs(m_out[d] - float(acc)));
        }
        LG_CHECK(max_m_err < 1e-4f);

        // Advance pass: slot 1 becomes readable as previous message, slot 0 stays empty
        bus.advance_pass();
        LG_CHECK(!bus.has_prev_message(0u) && bus.has_prev_message(1u));

        // Scalar gate injection: h_next = h + g * m_prev
        const float g_scalar = 0.625f;
        bus.inject(h.data(), g_scalar, h_next.data(), 1u);
        for (uint32_t d = 0u; d < cs.dim; ++d) {
            const float expect = float(double(h[d]) + double(g_scalar) * m_ref[d]);
            LG_CHECK(std::fabs(h_next[d] - expect) < 1e-4f);
        }

        // Per-channel raw gate & sigmoid gate injection
        bus.inject_gated(h.data(), gate_vec.data(), h_next.data(), 1u, /*apply_sigmoid=*/false);
        for (uint32_t d = 0u; d < cs.dim; ++d) {
            const float expect = float(double(h[d]) + double(gate_vec[d]) * m_ref[d]);
            LG_CHECK(std::fabs(h_next[d] - expect) < 1e-4f);
        }
        bus.inject_gated(h.data(), gate_vec.data(), h_next.data(), 1u, /*apply_sigmoid=*/true);
        for (uint32_t d = 0u; d < cs.dim; ++d) {
            const double sig = 1.0 / (1.0 + std::exp(-double(gate_vec[d])));
            const float expect = float(double(h[d]) + sig * m_ref[d]);
            LG_CHECK(std::fabs(h_next[d] - expect) < 1e-4f);
        }

        bus.reset();
        LG_CHECK(!bus.has_prev_message(1u));
    }

    std::printf("[PASS] CrossPassMessageBus: exact FP64 parity (rank=64 dim=2304 + tail, pass-0 no-op, O(1) handoff)\n");
}

// =============================================================================
// 5. GLM-5.4 Loop Damp Gate (apply_loop_damp_gate_avx512)
// =============================================================================
void test_loop_damp_gate() {
    std::mt19937 rng(20270104u);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    for (uint32_t dim : {uint32_t(71u), uint32_t(6144u)}) {
        std::vector<float> h_in(dim), delta(dim), gate(dim), h_out(dim), h_inplace(dim);
        for (uint32_t i = 0u; i < dim; ++i) {
            h_in[i] = dist(rng);
            delta[i] = dist(rng);
            gate[i] = dist(rng) * 4.0f;
        }
        // Inject extreme edge logits including saturation and exact zero
        const float extremes[9] = {-1000.0f, -100.0f, -20.0f, -1e-4f, 0.0f, 1e-4f, 20.0f, 100.0f, 1000.0f};
        for (uint32_t k = 0u; k < 9u; ++k) gate[k] = extremes[k];

        apply_loop_damp_gate_avx512(h_in.data(), delta.data(), gate.data(), h_out.data(), dim);
        h_inplace = h_in;
        apply_loop_damp_gate_avx512(h_inplace.data(), delta.data(), gate.data(), h_inplace.data(), dim);

        float max_err = 0.0f;
        for (uint32_t i = 0u; i < dim; ++i) {
            const double sig = 1.0 / (1.0 + std::exp(-double(gate[i])));
            const double ref = double(h_in[i]) + sig * double(delta[i]);
            max_err = std::max(max_err, std::fabs(h_out[i] - float(ref)));
            LG_CHECK(h_out[i] == h_inplace[i]);
            LG_CHECK(std::isfinite(h_out[i]));
        }
        LG_CHECK(max_err < 2e-6f);
    }

    std::printf("[PASS] apply_loop_damp_gate_avx512: exact FP64 parity (< 2e-6, extremes & in-place, dim=6144 + tail)\n");
}

// =============================================================================
// 6. VarLoopController Adaptive Early-Exit Halting & Bounds Invariants
// =============================================================================
void test_varloop_controller() {
    std::mt19937 rng(20270105u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    const uint32_t dim = 2309u; // Non-multiple-of-16 tail check + realistic scale
    std::vector<float> h_prev(dim), h_cur(dim);
    for (uint32_t i = 0u; i < dim; ++i) {
        h_prev[i] = dist(rng);
        h_cur[i] = h_prev[i] + 0.004f * dist(rng);
    }

    // Verify exact normalized_pass_delta_avx512 parity vs FP64 scalar
    float dn_got = 0.0f, cn_got = 0.0f;
    const float rel_got = VarLoopController::normalized_pass_delta_avx512(
        h_prev.data(), h_cur.data(), dim, 1e-6f, &dn_got, &cn_got);
    double d2 = 0.0, c2 = 0.0;
    for (uint32_t i = 0u; i < dim; ++i) {
        const double dd = double(h_cur[i]) - double(h_prev[i]);
        d2 += dd * dd;
        c2 += double(h_cur[i]) * double(h_cur[i]);
    }
    const double rel_ref = std::sqrt(d2) / (std::sqrt(c2) + 1e-6);
    LG_CHECK(std::fabs(double(rel_got) - rel_ref) < 1e-6);
    LG_CHECK(std::fabs(double(dn_got) - std::sqrt(d2)) < 1e-4);
    LG_CHECK(std::fabs(double(cn_got) - std::sqrt(c2)) < 1e-4);

    // Policy bounds: min_passes = 2, max_passes = 4, halt_eps = 0.01
    VarLoopController ctrl(VarLoopConfig{2u, 4u, 1e-2f, 1e-6f, true});

    // Exact fixed point (rel_delta == 0): MUST NOT halt at pass 1 (< min_passes=2), MUST halt at pass 2!
    const VarLoopDecision d1 = ctrl.evaluate(1u, h_prev.data(), h_prev.data(), dim);
    LG_CHECK(d1.rel_delta == 0.0f && !d1.should_halt);
    const VarLoopDecision d2_halt = ctrl.evaluate(2u, h_prev.data(), h_prev.data(), dim);
    LG_CHECK(d2_halt.rel_delta == 0.0f && d2_halt.should_halt);

    // Moderate perturbation (rel_delta ~ 0.004 < 0.01): halts early at pass 2
    LG_CHECK(rel_got < 1e-2f);
    LG_CHECK(ctrl.should_halt(2u, h_prev.data(), h_cur.data(), dim));

    // Large perturbation (rel_delta >> 0.01): continues at passes 2 & 3, MUST halt at max_passes = 4!
    std::vector<float> h_far(dim);
    for (uint32_t i = 0u; i < dim; ++i) h_far[i] = -h_prev[i];
    LG_CHECK(!ctrl.should_halt(1u, h_prev.data(), h_far.data(), dim));
    LG_CHECK(!ctrl.should_halt(2u, h_prev.data(), h_far.data(), dim));
    LG_CHECK(!ctrl.should_halt(3u, h_prev.data(), h_far.data(), dim));
    LG_CHECK(ctrl.should_halt(4u, h_prev.data(), h_far.data(), dim));

    // Disabled VarLoop (fixed-pass mode): never halts early even at fixed point, halts only at max_passes
    VarLoopController fixed_ctrl(VarLoopConfig{1u, 3u, 1e-2f, 1e-6f, false});
    LG_CHECK(!fixed_ctrl.should_halt(1u, h_prev.data(), h_prev.data(), dim));
    LG_CHECK(!fixed_ctrl.should_halt(2u, h_prev.data(), h_prev.data(), dim));
    LG_CHECK(fixed_ctrl.should_halt(3u, h_prev.data(), h_prev.data(), dim));

    std::printf("[PASS] VarLoopController: exact AVX-512 delta parity + strict [min_passes..max_passes] bounds\n");
}

// =============================================================================
// 7. Inkling-2-Mini Softcap (inkling_softcap_avx512) & L2 Clip (l2_clip_vec_avx512)
// =============================================================================
void test_softcap_and_l2_clip() {
    // 7a. Softcap exact parity across all three Inkling-2-Mini caps (4.0, 25.0, 30.0)
    const float caps[3] = {4.0f, 25.0f, 30.0f};
    std::mt19937 rng(20270106u);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

    for (float cap : caps) {
        const uint32_t n = 4096u + 13u; // Vector body + non-aligned scalar tail
        std::vector<float> src(n);
        for (uint32_t i = 0u; i < n; ++i) {
            const float mag = std::pow(10.0f, -6.0f + 11.0f * (float(i) / float(n)));
            src[i] = (i & 1u) ? -mag : mag;
        }
        // Specific branch-boundary values around |x/cap| = 0, 0.75, 1.0, 9.5, huge
        src[0] = 0.0f;
        src[1] = -0.0f;
        src[2] = 0.7499f * cap;
        src[3] = 0.7500f * cap;
        src[4] = 0.7501f * cap;
        src[5] = -0.7500f * cap;
        src[6] = 9.5f * cap;
        src[7] = -9.5f * cap;
        src[8] = 1e6f;
        src[9] = -1e6f;
        for (uint32_t i = 10u; i < 64u; ++i) src[i] = udist(rng) * cap * 3.0f;

        std::vector<float> got = src;
        inkling_softcap_avx512(got.data(), n, cap);

        double max_abs_err = 0.0;
        for (uint32_t i = 0u; i < n; ++i) {
            const double ref = double(cap) * std::tanh(double(src[i]) / double(cap));
            const double err = std::fabs(double(got[i]) - ref);
            max_abs_err = std::max(max_abs_err, err);
            LG_CHECK(std::isfinite(got[i]));
            LG_CHECK(std::fabs(got[i]) <= cap + 1e-5f);
        }
        LG_CHECK(max_abs_err < 1e-5);
    }

    // cap <= 0 must be a clean no-op
    {
        float v[4] = {-100.0f, 0.0f, 42.5f, 999.0f};
        float orig[4];
        std::memcpy(orig, v, sizeof(v));
        inkling_softcap_avx512(v, 4u, 0.0f);
        LG_CHECK(std::memcmp(v, orig, sizeof(v)) == 0);
    }

    // 7b. Exact L2 norm clipping (qk_l2_clip_threshold, rel_l2_clip_threshold)
    for (uint32_t n : {uint32_t(16u), uint32_t(128u), uint32_t(139u)}) {
        std::vector<float> v(n);
        for (uint32_t i = 0u; i < n; ++i) v[i] = udist(rng) * 2.5f;
        std::vector<float> orig = v;

        double orig_norm = 0.0;
        for (float x : orig) orig_norm += double(x) * double(x);
        orig_norm = std::sqrt(orig_norm);

        // Below threshold -> exact bit-for-bit untouched
        const float sc_noop = l2_clip_vec_avx512(v.data(), n, float(orig_norm * 1.5));
        LG_CHECK(sc_noop == 1.0f);
        LG_CHECK(std::memcmp(v.data(), orig.data(), n * sizeof(float)) == 0);

        // Above threshold -> exact L2 norm == max_norm & cosine similarity == 1.0
        const float max_norm = 0.75f;
        const float sc = l2_clip_vec_avx512(v.data(), n, max_norm);
        LG_CHECK(sc > 0.0f && sc < 1.0f);
        double new_norm2 = 0.0, dot = 0.0;
        for (uint32_t i = 0u; i < n; ++i) {
            new_norm2 += double(v[i]) * double(v[i]);
            dot += double(v[i]) * double(orig[i]);
        }
        const double new_norm = std::sqrt(new_norm2);
        const double cos = dot / (new_norm * orig_norm);
        LG_CHECK(std::fabs(new_norm - double(max_norm)) < 1e-5);
        LG_CHECK(cos > 0.999999);
    }

    // Overflow-safe extreme L2 clip test (values near 1e25 where x^2 overflows FP32)
    {
        float huge[32];
        for (uint32_t i = 0u; i < 32u; ++i) huge[i] = (i & 1u) ? -1e25f : 1e25f;
        l2_clip_vec_avx512(huge, 32u, 2.0f);
        double n2 = 0.0;
        for (float x : huge) {
            LG_CHECK(std::isfinite(x));
            n2 += double(x) * double(x);
        }
        LG_CHECK(std::fabs(std::sqrt(n2) - 2.0) < 1e-4);
    }

    std::printf("[PASS] inkling_softcap_avx512 (caps 4/25/30, <1e-5 err) & l2_clip_vec_avx512 (exact norm + overflow-safe)\n");
}

// =============================================================================
// 8. Inkling-2-Mini No-RoPE Relative Positional Bias + Log-Length Scaling
// =============================================================================
void test_relpos_bias_score() {
    constexpr uint32_t kDRel = 16u;
    constexpr uint32_t kExtent = 1024u;
    std::mt19937 rng(20270107u);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> q_rel(kDRel);
    std::vector<float> rel_table(size_t(kExtent) * kDRel);
    for (float &v : q_rel) v = dist(rng);
    for (float &v : rel_table) v = dist(rng);

    const float attn_scale = 1.0f / std::sqrt(128.0f);
    const float alpha = 0.12f;
    const float floor_len = 1024.0f;

    // 8a. Log-length attention scaling floor & growth invariants
    LG_CHECK(std::fabs(log_length_attn_scale(1u, alpha, floor_len) - 1.0f) < 1e-6f);
    LG_CHECK(std::fabs(log_length_attn_scale(512u, alpha, floor_len) - 1.0f) < 1e-6f);
    LG_CHECK(std::fabs(log_length_attn_scale(1024u, alpha, floor_len) - 1.0f) < 1e-6f);
    const float s_4k = log_length_attn_scale(4096u, alpha, floor_len);
    const float s_1m = log_length_attn_scale(1048576u, alpha, floor_len);
    LG_CHECK(std::fabs(s_4k - (1.0f + alpha * std::log(4.0f))) < 1e-6f);
    LG_CHECK(std::fabs(s_1m - (1.0f + alpha * std::log(1024.0f))) < 1e-6f);
    LG_CHECK(s_1m > s_4k && s_4k > 1.0f);

    // 8b. Exact parity + rel_extent=1024 clamping across local, boundary, and far causal distances
    const uint32_t q_pos = 5000u;
    const uint32_t seq_len = 5001u;
    const uint32_t test_k_pos[7] = {5000u, 4999u, 4500u, 3977u, 3976u, 1000u, 0u};
    float qk_dots[7], scores_batch[7];
    for (uint32_t i = 0u; i < 7u; ++i) qk_dots[i] = dist(rng) * 8.0f;

    relpos_bias_score_batch_avx512(
        qk_dots, test_k_pos, 7u, attn_scale, q_rel.data(), rel_table.data(),
        q_pos, seq_len, alpha, floor_len, scores_batch, kDRel, kExtent);

    for (uint32_t i = 0u; i < 7u; ++i) {
        const float single = relpos_bias_score(
            qk_dots[i], attn_scale, q_rel.data(), rel_table.data(),
            q_pos, test_k_pos[i], seq_len, alpha, floor_len, kDRel, kExtent);
        const uint32_t clamped = std::min<uint32_t>(q_pos - test_k_pos[i], kExtent - 1u);
        double dot_ref = 0.0;
        for (uint32_t d = 0u; d < kDRel; ++d) {
            dot_ref += double(q_rel[d]) * double(rel_table[size_t(clamped) * kDRel + d]);
        }
        const double lscale = 1.0 + double(alpha) * std::log(double(seq_len) / double(floor_len));
        const double ref = (double(qk_dots[i]) * double(attn_scale) + dot_ref) * lscale;
        LG_CHECK(std::fabs(double(single) - ref) < 1e-5);
        LG_CHECK(std::fabs(double(scores_batch[i]) - ref) < 1e-5);
    }

    // Verify distance >= rel_extent-1 clamps identically for dist=1023, 1024, and 5000
    const float b_1023 = relpos_bias_dot_avx512(q_rel.data(), rel_table.data(), 5000u, 3977u, kDRel, kExtent);
    const float b_1024 = relpos_bias_dot_avx512(q_rel.data(), rel_table.data(), 5000u, 3976u, kDRel, kExtent);
    const float b_5000 = relpos_bias_dot_avx512(q_rel.data(), rel_table.data(), 5000u, 0u, kDRel, kExtent);
    LG_CHECK(b_1023 == b_1024 && b_1024 == b_5000);

    // Null relative table gracefully falls back to pure scaled content score
    const float no_rel = relpos_bias_score(4.0f, 0.5f, nullptr, nullptr, 10u, 5u, 4096u, alpha, floor_len);
    LG_CHECK(std::fabs(no_rel - 2.0f * s_4k) < 1e-6f);

    std::printf("[PASS] relpos_bias_score (d_rel=16, rel_extent=1024 clamping, log-length scaling floor=1024)\n");
}

} // namespace

int main() {
    std::printf("=== ModuQB2 M4 Declarative LoopGraph IR & Looped/Hybrid Primitives Unit Tests ===\n");
    test_all_9_roster_graphs();
    test_config_detection();
    test_block_attn_res();
    test_cross_pass_message_bus();
    test_loop_damp_gate();
    test_varloop_controller();
    test_softcap_and_l2_clip();
    test_relpos_bias_score();
    std::printf("=== ALL M4 LOOPGRAPH & ROSTER TESTS PASSED ===\n");
    return 0;
}
