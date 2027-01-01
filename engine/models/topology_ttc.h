// SPDX-License-Identifier: Apache-2.0
// ModuQB2 M6.2 Unified Multi-Topology Scaling Planner (1x P150a, QB2 4x BH, 8x BH)
// and Extended Adaptive-Depth Looped / Test-Time-Compute (TTC) Models (Ouro, Huginn).
// Composes directly with ModelSpec, ModelExtraSpec, LoopGraph, SlotAliasMap, and VarLoopController.
#pragma once

#include "kv_arena.h"
#include "loop_graph.h"
#include "model_spec.h"
#include "roster_specs.h"

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace moduqb2 {

// =============================================================================
// 1. Unified Multi-Topology Scaling Planner
// =============================================================================

enum class TopologyKind : uint8_t {
    SingleP150a    = 0,
    QuietBox2_4xBH = 1,
    MultiCard_8xBH = 2,
};

enum class CollectiveKind : uint8_t {
    None           = 0,
    EriscRing4     = 1,
    EriscTorus8    = 2,
    PcieHostReduce = 3,
};

constexpr const char *topology_kind_name(TopologyKind k) noexcept {
    switch (k) {
        case TopologyKind::SingleP150a:    return "1x-P150a";
        case TopologyKind::QuietBox2_4xBH: return "QB2-4xBH";
        case TopologyKind::MultiCard_8xBH: return "8x-BH";
    }
    return "unknown";
}

constexpr const char *collective_kind_name(CollectiveKind c) noexcept {
    switch (c) {
        case CollectiveKind::None:           return "none";
        case CollectiveKind::EriscRing4:     return "erisc-ring-4";
        case CollectiveKind::EriscTorus8:    return "erisc-torus-8";
        case CollectiveKind::PcieHostReduce: return "pcie-host-reduce";
    }
    return "unknown";
}

struct HardwareTopology {
    TopologyKind kind = TopologyKind::QuietBox2_4xBH;
    const char  *name = "QB2-4xBH";
    uint32_t     n_chips = 4u;
    uint32_t     tiles_per_chip = 120u;
    double       gddr6_gib_per_chip = 31.875; // 8 GDDR6 channels x 4,080 MiB
    double       host_ddr5_gib = 249.0;
    double       nvme_tb = 3.6;
    double       erisc_ring_gb_s = 72.6;
    uint32_t     x280_cores_total = 16u;
    uint32_t     tp_degree = 4u;
    uint32_t     pp_degree = 1u;

    constexpr uint32_t total_tiles() const noexcept { return n_chips * tiles_per_chip; }
    constexpr double   gddr6_mib_per_chip() const noexcept { return gddr6_gib_per_chip * 1024.0; }
    constexpr double   total_gddr6_gib() const noexcept { return double(n_chips) * gddr6_gib_per_chip; }

    constexpr bool valid() const noexcept {
        return n_chips >= 1u && tiles_per_chip >= 1u && gddr6_gib_per_chip > 0.0 &&
               host_ddr5_gib > 0.0 && nvme_tb >= 0.0 && erisc_ring_gb_s >= 0.0 &&
               ((tp_degree == 0u && pp_degree == 0u) ||
                (tp_degree >= 1u && pp_degree >= 1u && tp_degree * pp_degree == n_chips));
    }
};

constexpr HardwareTopology make_topology_p150a() noexcept {
    HardwareTopology t{};
    t.kind = TopologyKind::SingleP150a;
    t.name = "1x-P150a";
    t.n_chips = 1u;
    t.tiles_per_chip = 140u;
    t.gddr6_gib_per_chip = 31.875;
    t.host_ddr5_gib = 128.0;
    t.nvme_tb = 3.6;
    t.erisc_ring_gb_s = 0.0;
    t.x280_cores_total = 4u;
    t.tp_degree = 1u;
    t.pp_degree = 1u;
    return t;
}

constexpr HardwareTopology make_topology_qb2_4xbh() noexcept {
    HardwareTopology t{};
    t.kind = TopologyKind::QuietBox2_4xBH;
    t.name = "QB2-4xBH";
    t.n_chips = 4u;
    t.tiles_per_chip = 120u;
    t.gddr6_gib_per_chip = 31.875;
    t.host_ddr5_gib = 249.0;
    t.nvme_tb = 3.6;
    t.erisc_ring_gb_s = 72.6;
    t.x280_cores_total = 16u;
    t.tp_degree = 4u;
    t.pp_degree = 1u;
    return t;
}

constexpr HardwareTopology make_topology_8xbh(uint32_t tp = 4u, uint32_t pp = 2u) noexcept {
    HardwareTopology t{};
    t.kind = TopologyKind::MultiCard_8xBH;
    t.n_chips = 8u;
    t.tiles_per_chip = 120u;
    t.gddr6_gib_per_chip = 31.875;
    t.host_ddr5_gib = 512.0;
    t.nvme_tb = 3.6;
    t.erisc_ring_gb_s = 145.2;
    t.x280_cores_total = 32u;

    if (tp == 0u && pp == 0u) {
        t.tp_degree = 0u;
        t.pp_degree = 0u;
        t.name = "8x-BH-Auto";
        return t;
    }
    if (tp > 0u && tp <= 8u && (8u % tp == 0u) && tp * pp != 8u) {
        pp = 8u / tp;
    } else if (pp > 0u && pp <= 8u && (8u % pp == 0u) && tp * pp != 8u) {
        tp = 8u / pp;
    }
    t.tp_degree = tp;
    t.pp_degree = pp;
    if (tp == 4u && pp == 2u)      t.name = "8x-BH-TP4xPP2";
    else if (tp == 8u && pp == 1u) t.name = "8x-BH-TP8";
    else if (tp == 2u && pp == 4u) t.name = "8x-BH-TP2xPP4";
    else if (tp == 1u && pp == 8u) t.name = "8x-BH-PP8";
    else                           t.name = "8x-BH";
    return t;
}

struct ShardPlan {
    // Identification
    const char  *model_name = "";
    const char  *topology_name = "";
    TopologyKind topology_kind = TopologyKind::QuietBox2_4xBH;
    uint32_t     n_chips = 0u;
    uint32_t     physical_layers = 0u;
    uint32_t     logical_visits = 0u;

    // Exact per-chip sharded dimensions (Tensix-aligned)
    uint32_t tp = 1u;
    uint32_t pp = 1u;
    uint32_t layers_per_stage = 0u;
    uint32_t q_heads_per_chip = 0u;
    uint32_t kv_heads_per_chip = 0u;
    uint32_t ff_per_chip_aligned64 = 0u;
    uint32_t dense_ff_per_chip_aligned64 = 0u;
    uint32_t vocab_per_chip_aligned16 = 0u;

    // 5-Tier memory residency breakdown
    double   dense_bpw = 8.50;
    double   hot_expert_bpw = 2.50;
    double   cold_expert_bpw = 1.75;
    double   dense_mib_per_chip = 0.0;
    double   experts_gddr6_mib_per_chip = 0.0;
    double   gddr6_indexer_mib_per_chip = 0.0;
    double   gddr6_kv_pool_mib_per_chip = 0.0;
    double   gddr6_workspace_mib_per_chip = 0.0;
    double   gddr6_used_mib_per_chip = 0.0;
    double   gddr6_budget_mib_per_chip = 0.0;
    double   gddr6_capacity_mib_per_chip = 0.0;
    uint32_t experts_per_stage = 0u;
    uint32_t hot_expert_slots = 0u;
    uint32_t cold_expert_slots = 0u;
    uint32_t ddr5_offload_experts = 0u;
    double   gddr6_residency_pct = 100.0;
    double   gddr6_utilization_pct = 0.0;
    double   ddr5_experts_mib = 0.0;
    double   ddr5_engram_mib = 0.0;
    double   kv_128k_mib = 0.0;
    double   kv_1m_mib = 0.0;
    double   nvme_weight_cache_gib = 0.0;

    // Collective fabric & analytical B=1 decode roofline estimate (unconfirmed static model)
    CollectiveKind collective = CollectiveKind::None;
    double         est_decode_ms_b1 = 0.0;
    double         est_tok_s_b1 = 0.0;

    bool valid(std::string *err_out = nullptr) const noexcept {
        auto fail = [&](const char *msg) -> bool {
            if (err_out) *err_out = msg;
            return false;
        };
        if (n_chips == 0u || tp == 0u || pp == 0u || tp * pp != n_chips) {
            return fail("invalid chip/tp/pp product");
        }
        if (physical_layers == 0u || logical_visits < physical_layers || layers_per_stage == 0u) {
            return fail("invalid layer/stage geometry");
        }
        if (layers_per_stage * pp < physical_layers) {
            return fail("layers_per_stage * pp does not cover all physical layers");
        }
        if (q_heads_per_chip == 0u) {
            return fail("q_heads_per_chip must be non-zero");
        }
        if (ff_per_chip_aligned64 == 0u || (ff_per_chip_aligned64 % 64u) != 0u) {
            return fail("ff_per_chip_aligned64 must be a positive multiple of 64");
        }
        if (dense_ff_per_chip_aligned64 == 0u || (dense_ff_per_chip_aligned64 % 64u) != 0u) {
            return fail("dense_ff_per_chip_aligned64 must be a positive multiple of 64");
        }
        if (vocab_per_chip_aligned16 == 0u || (vocab_per_chip_aligned16 % 16u) != 0u) {
            return fail("vocab_per_chip_aligned16 must be a positive multiple of 16");
        }
        if (!std::isfinite(dense_mib_per_chip) || dense_mib_per_chip < 0.0 ||
            !std::isfinite(experts_gddr6_mib_per_chip) || experts_gddr6_mib_per_chip < 0.0) {
            return fail("non-finite or negative GDDR6 residency values");
        }
        if (hot_expert_slots + cold_expert_slots + ddr5_offload_experts != experts_per_stage) {
            return fail("expert tier slot counts do not sum to experts_per_stage");
        }
        if (gddr6_capacity_mib_per_chip <= 0.0 || gddr6_budget_mib_per_chip <= 0.0) {
            return fail("invalid GDDR6 capacity/budget");
        }
        if (gddr6_used_mib_per_chip > gddr6_budget_mib_per_chip + 1e-3) {
            return fail("GDDR6 usage exceeds 95% budget ceiling");
        }
        if (!std::isfinite(gddr6_utilization_pct) || gddr6_utilization_pct < 0.0 ||
            gddr6_utilization_pct > 95.01) {
            return fail("GDDR6 utilization exceeds 95% budget ceiling");
        }
        if (!std::isfinite(kv_128k_mib) || kv_128k_mib < 0.0 ||
            !std::isfinite(kv_1m_mib) || kv_1m_mib < kv_128k_mib - 1e-6) {
            return fail("invalid KV cache sizing");
        }
        if (n_chips == 1u && collective != CollectiveKind::None) {
            return fail("single-chip topology must select CollectiveKind::None");
        }
        if (n_chips > 1u && collective == CollectiveKind::None) {
            return fail("multi-chip topology must select an inter-chip collective");
        }
        if (!std::isfinite(est_decode_ms_b1) || est_decode_ms_b1 <= 0.0 ||
            !std::isfinite(est_tok_s_b1) || est_tok_s_b1 <= 0.0) {
            return fail("invalid decode latency / throughput estimate");
        }
        return true;
    }
};

namespace topology_detail {

constexpr uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (b == 0u) ? 0u : ((a + b - 1u) / b);
}

constexpr uint32_t align_up_u32(uint32_t v, uint32_t a) noexcept {
    return (a == 0u) ? v : (((v + a - 1u) / a) * a);
}

constexpr double bytes_per_kv_elem(KvFormat fmt) noexcept {
    switch (fmt) {
        case KvFormat::Bf16:          return 2.0;    // 16.00 bpe
        case KvFormat::Fp8E4M3:       return 1.0;    //  8.00 bpe
        case KvFormat::Fp4Latent:     return 0.5625; //  4.50 bpe (4-bit + block scale)
        case KvFormat::OptRInt2:      return 0.29;   //  2.32 bpe (OptR post-RoPE INT2)
        case KvFormat::TaSqVq8:       return 0.25;   //  2.00 bpe (coupled VQ8 latent)
        case KvFormat::TaSqVq10:      return 0.3125; //  2.50 bpe (coupled VQ10 latent)
        case KvFormat::LoopVqSub1Bit: return 0.0625; //  0.50 bpe (LoopVQ loop-axis PQ)
    }
    return 2.0;
}

// Compute dense (non-routed-expert) parameter count residing on a single chip for one pipeline stage.
inline double stage_dense_params_per_chip(const ModelSpec &spec,
                                          const ModelExtraSpec &extra,
                                          uint32_t tp,
                                          uint32_t stage_layers,
                                          uint32_t stage_dense_layers,
                                          uint32_t stage_moe_layers,
                                          uint32_t dense_ff_chip,
                                          uint32_t moe_ff_chip,
                                          uint32_t vocab_chip,
                                          bool include_lm_head = true) noexcept {
    const double D = double(spec.n_embd);
    const double H = double(spec.n_heads);
    const double H_kv = double(spec.n_kv_heads);
    const double hd = double(spec.head_dim);
    const double inv_tp = 1.0 / double(tp);

    double attn_params_per_layer_full = 0.0;
    if (spec.kv_lora_rank > 0u) {
        // MLA sequence mixer (DeepSeek-V4.1, GLM-5.4, Ling-3.3)
        const double q_rank = (spec.q_lora_rank > 0u) ? double(spec.q_lora_rank) : D;
        const double kv_rank = double(spec.kv_lora_rank);
        const double wq_a = (spec.q_lora_rank > 0u) ? (D * q_rank) : 0.0;
        const double wkv_a = D * (kv_rank + double(spec.rope_dim));
        double wq_b = 0.0;
        double w_o = 0.0;
        if (spec.o_groups > 0u && spec.o_lora_rank > 0u) {
            // Grouped low-rank output projection (DS4.1: q_b -> H*hd, wo_a + wo_b)
            wq_b = q_rank * (H * hd);
            w_o  = double(spec.o_lora_rank) * (H * hd) + D * double(spec.o_groups) * double(spec.o_lora_rank);
        } else {
            // Standard MLA compressed head dims (q_nope=128 + q_rope=64 = 192, v_head=128)
            const double qk_hd = 128.0 + double(spec.rope_dim);
            const double v_hd = 128.0;
            wq_b = q_rank * (H * qk_hd);
            const double wkv_b = kv_rank * (H * (128.0 + v_hd));
            w_o = wkv_b + (H * v_hd) * D;
        }
        const double idx_p = (spec.idx_heads > 0u && spec.idx_dim > 0u)
                                 ? (q_rank * double(spec.idx_heads) * double(spec.idx_dim))
                                 : 0.0;
        attn_params_per_layer_full = wq_a + wkv_a + wq_b + w_o + idx_p;
    } else {
        // GQA / MQA / RelPos / Hybrid SSM-GQA sequence mixer
        const double q_dim = H * hd;
        const double kv_dim = H_kv * hd;
        attn_params_per_layer_full = 2.0 * D * q_dim + 2.0 * D * kv_dim;
        if (spec.seq_mixer == SeqMixerKind::RelPosSwaGlobalConv) {
            // Output attention gate + ShortConv + rank-64 cross-pass controller
            attn_params_per_layer_full += D * q_dim + 2.0 * D * double(std::max<uint32_t>(1u, extra.cross_pass_msg_rank));
        }
    }

    const double attn_chip = double(stage_layers) * attn_params_per_layer_full * inv_tp;
    const double router_chip = double(stage_moe_layers) * double(spec.n_experts) * D * inv_tp;
    const double shared_chip =
        double(stage_moe_layers) * double(spec.n_shared_experts) * 3.0 * D * double(moe_ff_chip);
    const double dense_ffn_chip =
        double(stage_dense_layers) * 3.0 * D * double(dense_ff_chip);
    const double lm_head_chip = include_lm_head ? (double(vocab_chip) * D) : 0.0;

    return attn_chip + router_chip + shared_chip + dense_ffn_chip + lm_head_chip;
}

// Compute compressed KV cache footprint (MiB) at a given context length using the compiled LoopGraph
// and its SlotAliasMap (OptR, TaSQ, LoopVQ, YOCO sharing, SWA window cap, and O(1) SSM states).
inline double estimate_kv_mib(const LoopGraph &graph, uint32_t ctx_len) noexcept {
    const ModelSpec &spec = graph.spec();
    const SlotAliasMap &amap = graph.kv_alias_map();
    const uint32_t n_phys = amap.num_physical_slots();
    if (n_phys == 0u || ctx_len == 0u) return 0.0;

    // Classify each physical slot by the visits that alias into it.
    std::vector<uint8_t> slot_used(n_phys, 0u);
    std::vector<uint8_t> slot_global(n_phys, 0u);
    std::vector<uint8_t> slot_swa(n_phys, 0u);
    std::vector<uint8_t> slot_recurrent(n_phys, 0u);
    std::vector<KvFormat> slot_fmt(n_phys, KvFormat::Bf16);
    std::vector<uint8_t> slot_ratio(n_phys, 1u);

    for (const VisitNode &v : graph.visits()) {
        if (v.kv_physical_slot >= n_phys) continue;
        const uint32_t ps = v.kv_physical_slot;
        slot_used[ps] = 1u;
        if (v.is_global) slot_global[ps] = 1u;
        if (v.is_swa) slot_swa[ps] = 1u;
        if (v.is_recurrent) slot_recurrent[ps] = 1u;
        const PhysicalKvRef &ref = amap.resolve(v.kv_logical_slot);
        slot_fmt[ps] = ref.format;
        slot_ratio[ps] = std::max<uint8_t>(1u, ref.compress_ratio);
    }

    const bool is_mla = (spec.kv_lora_rank > 0u);
    const double elems_per_tok = is_mla
                                     ? double(spec.kv_lora_rank + spec.rope_dim)
                                     : double(2u * spec.n_kv_heads * spec.head_dim);

    double total_bytes = 0.0;
    for (uint32_t ps = 0u; ps < n_phys; ++ps) {
        if (!slot_used[ps]) continue;
        if (slot_recurrent[ps] && !slot_global[ps] && !slot_swa[ps]) {
            // O(1) recurrent SSM / GDN state (independent of context length, ~2 MiB/layer)
            total_bytes += double(spec.n_embd) * 512.0;
            continue;
        }
        if (slot_swa[ps] && !slot_global[ps] && spec.window_size > 0u) {
            // Sliding-window attention stays in BF16/FP8 with bounded window footprint
            const double eff_toks = double(std::min<uint32_t>(ctx_len, spec.window_size));
            total_bytes += eff_toks * elems_per_tok * bytes_per_kv_elem(KvFormat::Bf16);
        } else {
            const double bpe = bytes_per_kv_elem(slot_fmt[ps]);
            const double eff_toks = double(ctx_len) / double(slot_ratio[ps]);
            total_bytes += eff_toks * elems_per_tok * bpe;
        }
    }

    // Add TaSQ-VQ8 Sparse Indexer footprint for sparse-indexer MLA/GQA models (18 B/row * slots)
    if (spec.idx_heads > 0u && spec.idx_dim > 0u) {
        const uint32_t idx_slots = (spec.yoco_split_layer > 0u)
                                       ? std::min<uint32_t>(spec.yoco_split_layer, spec.n_layers)
                                       : spec.n_layers;
        total_bytes += double(idx_slots) * double(ctx_len) * 18.0;
    }

    return total_bytes / (1024.0 * 1024.0);
}

inline double estimate_engram_ddr5_mib(const ModelSpec &spec) noexcept {
    if (!spec.has_engram) return 0.0;
    if (spec.family == ModelFamily::DeepSeekV41Flash) return 103.0 * 1024.0; // 103 GiB DDR5 Engram
    if (spec.family == ModelFamily::Hy4Flash)         return 63.5 * 1024.0;  // 63.5 GiB DDR5 Engram
    return 16.0 * 1024.0;
}

} // namespace topology_detail

class TopologyPlanner {
public:
    static constexpr double kMaxGddr6BudgetRatio = 0.95; // <= 95% hard GDDR6 budget ceiling

    // Recommends optimal (tp, pp) split for a model on a given chip count when auto-planning.
    static std::pair<uint32_t, uint32_t> recommend_tp_pp(const ModelSpec &spec,
                                                         const HardwareTopology &topo) noexcept {
        if (topo.n_chips <= 1u) return {1u, 1u};
        if (topo.tp_degree >= 1u && topo.pp_degree >= 1u &&
            topo.tp_degree * topo.pp_degree == topo.n_chips) {
            uint32_t tp = topo.tp_degree;
            uint32_t pp = topo.pp_degree;
            // Ensure pipeline stages never exceed physical layer count.
            while (pp > spec.n_layers && (pp % 2u == 0u)) {
                pp /= 2u;
                tp *= 2u;
            }
            return {tp, pp};
        }
        // Auto-select TP vs TPxPP when topo.tp_degree == 0 && topo.pp_degree == 0.
        if (topo.n_chips == 4u) return {4u, 1u};
        if (topo.n_chips == 8u) {
            const bool prefer_pp2 =
                (spec.n_layers >= 8u) &&
                ((spec.n_heads % 8u != 0u) || (spec.n_layers >= 40u) || (spec.n_experts >= 128u));
            return prefer_pp2 ? std::pair<uint32_t, uint32_t>{4u, 2u}
                              : std::pair<uint32_t, uint32_t>{8u, 1u};
        }
        return {topo.n_chips, 1u};
    }

    static CollectiveKind select_collective(const HardwareTopology &topo,
                                            uint32_t tp,
                                            uint32_t pp) noexcept {
        if (topo.n_chips <= 1u || (tp <= 1u && pp <= 1u)) {
            return CollectiveKind::None;
        }
        if (topo.erisc_ring_gb_s <= 0.0) {
            return CollectiveKind::PcieHostReduce;
        }
        if (topo.kind == TopologyKind::MultiCard_8xBH || topo.n_chips >= 8u) {
            return CollectiveKind::EriscTorus8;
        }
        return CollectiveKind::EriscRing4;
    }

    static ShardPlan plan(const ModelSpec &spec,
                          const HardwareTopology &topo,
                          double avg_expert_bpw = 1.90,
                          const ModelExtraSpec *extra_override = nullptr) {
        const ModelExtraSpec extra =
            extra_override ? *extra_override : get_model_extra_spec(spec.family);
        const LoopGraph graph = LoopGraph::compile(spec, extra);

        ShardPlan p{};
        p.model_name = spec.name;
        p.topology_name = topo.name;
        p.topology_kind = topo.kind;
        p.n_chips = topo.n_chips;
        p.physical_layers = spec.n_layers;
        p.logical_visits = graph.num_visits();

        if (!topo.valid() || spec.n_layers == 0u || spec.n_embd == 0u ||
            spec.n_vocab == 0u || spec.n_heads == 0u || !(avg_expert_bpw > 0.0)) {
            return p; // p.valid() will return false
        }

        const auto [tp, pp] = recommend_tp_pp(spec, topo);
        p.tp = tp;
        p.pp = pp;
        p.layers_per_stage = topology_detail::ceil_div_u32(spec.n_layers, pp);
        p.q_heads_per_chip = topology_detail::ceil_div_u32(spec.n_heads, tp);
        p.kv_heads_per_chip =
            (spec.n_kv_heads == 0u)
                ? 0u
                : ((spec.n_kv_heads >= tp) ? topology_detail::ceil_div_u32(spec.n_kv_heads, tp) : 1u);

        const uint32_t ff_primary =
            (spec.n_experts > 0u && spec.moe_inter_dim > 0u) ? spec.moe_inter_dim : spec.dense_inter_dim;
        const uint32_t ff_dense = (spec.dense_inter_dim > 0u) ? spec.dense_inter_dim : ff_primary;
        p.ff_per_chip_aligned64 = topology_detail::align_up_u32(
            std::max<uint32_t>(1u, topology_detail::ceil_div_u32(ff_primary, tp)), 64u);
        p.dense_ff_per_chip_aligned64 = topology_detail::align_up_u32(
            std::max<uint32_t>(1u, topology_detail::ceil_div_u32(ff_dense, tp)), 64u);
        p.vocab_per_chip_aligned16 = topology_detail::align_up_u32(
            std::max<uint32_t>(1u, topology_detail::ceil_div_u32(spec.n_vocab, tp)), 16u);

        // Exact contiguous pipeline stage partitioning: budget against the heaviest stage
        const uint32_t total_dense_layers =
            (spec.n_experts == 0u) ? spec.n_layers : std::min(extra.first_k_dense, spec.n_layers);
        const uint32_t total_moe_layers =
            (spec.n_experts == 0u) ? 0u : (spec.n_layers - total_dense_layers);

        uint32_t worst_stage_layers = p.layers_per_stage;
        uint32_t worst_stage_dense = 0u;
        uint32_t worst_stage_moe = 0u;
        bool     worst_stage_has_lm = true;
        double   worst_stage_score = -1.0;

        for (uint32_t st = 0u; st < pp; ++st) {
            const uint32_t l0 = (st * spec.n_layers) / pp;
            const uint32_t l1 = ((st + 1u) * spec.n_layers) / pp;
            const uint32_t sl = l1 - l0;
            const uint32_t sd =
                (spec.n_experts == 0u)
                    ? sl
                    : ((l0 < total_dense_layers) ? (std::min(l1, total_dense_layers) - l0) : 0u);
            const uint32_t sm = sl - sd;
            const bool has_lm = (st + 1u == pp);
            const double d_params = topology_detail::stage_dense_params_per_chip(
                spec, extra, tp, sl, sd, sm,
                p.dense_ff_per_chip_aligned64, p.ff_per_chip_aligned64, p.vocab_per_chip_aligned16, has_lm);
            const double e_params =
                double(sm) * double(spec.n_experts) * 3.0 * double(spec.n_embd) * double(p.ff_per_chip_aligned64);
            const double score = d_params * 8.50 + e_params * avg_expert_bpw;
            if (score > worst_stage_score) {
                worst_stage_score = score;
                worst_stage_layers = sl;
                worst_stage_dense = sd;
                worst_stage_moe = sm;
                worst_stage_has_lm = has_lm;
            }
        }
        p.experts_per_stage = worst_stage_moe * spec.n_experts;

        // GDDR6 capacity & 95% hard ceiling per chip
        p.gddr6_capacity_mib_per_chip = topo.gddr6_mib_per_chip();
        p.gddr6_budget_mib_per_chip = kMaxGddr6BudgetRatio * p.gddr6_capacity_mib_per_chip;

        // Fixed per-chip GDDR6 runtime reserves (prefill workspace + TaSQ-VQ8 indexer + hot KV window)
        p.gddr6_workspace_mib_per_chip = 128.0; // 8 ch x 16 MiB prefill workspace
        p.gddr6_indexer_mib_per_chip =
            (spec.idx_heads > 0u && spec.idx_dim > 0u)
                ? (360.0 / double(std::max<uint32_t>(1u, topo.n_chips)))
                : 0.0;
        p.gddr6_kv_pool_mib_per_chip = 128.0;
        const double fixed_overhead_mib =
            p.gddr6_workspace_mib_per_chip + p.gddr6_indexer_mib_per_chip + p.gddr6_kv_pool_mib_per_chip;

        // Dense weights per chip on worst-case pipeline stage: prefer Tier 1b BFP8 (8.50 bpw), stepping to BFP4 (4.50 bpw) if needed
        const double dense_params_chip = topology_detail::stage_dense_params_per_chip(
            spec, extra, tp, worst_stage_layers, worst_stage_dense, worst_stage_moe,
            p.dense_ff_per_chip_aligned64, p.ff_per_chip_aligned64, p.vocab_per_chip_aligned16, worst_stage_has_lm);
        const double dense_bfp8_mib = dense_params_chip * (8.50 / 8.0) / (1024.0 * 1024.0);
        const double dense_bfp4_mib = dense_params_chip * (4.50 / 8.0) / (1024.0 * 1024.0);

        // Configure 2-tier (HOT, COLD) GDDR6 expert quantization rates centered on avg_expert_bpw
        double hot_bpw = 2.50;
        double cold_bpw = 1.75;
        if (avg_expert_bpw <= 2.25) {
            hot_bpw = 2.50;                             // BFP2_b hot pool
            cold_bpw = std::min(avg_expert_bpw, 1.75);  // BH-TQ1_75 / sub-1.75b cold floor
        } else if (avg_expert_bpw <= 3.75) {
            hot_bpw = 4.50;                             // BFP4 hot pool
            cold_bpw = std::min(avg_expert_bpw, 2.50);  // BFP2_b warm/cold pool
        } else {
            hot_bpw = std::max(avg_expert_bpw, 4.50);
            cold_bpw = avg_expert_bpw;
        }
        p.hot_expert_bpw = hot_bpw;
        p.cold_expert_bpw = cold_bpw;

        const double params_per_exp_chip =
            3.0 * double(spec.n_embd) * double(p.ff_per_chip_aligned64);
        const double mib_per_exp_hot =
            params_per_exp_chip * (hot_bpw / 8.0) / (1024.0 * 1024.0);
        const double mib_per_exp_cold =
            params_per_exp_chip * (cold_bpw / 8.0) / (1024.0 * 1024.0);
        const double mib_all_cold = double(p.experts_per_stage) * mib_per_exp_cold;

        // Choose BFP8 dense unless BFP4 dense is required to stay within budget or unlock 100% residency
        const bool bfp8_dense_fits = (dense_bfp8_mib + fixed_overhead_mib) <= p.gddr6_budget_mib_per_chip;
        const bool bfp8_allows_100pct =
            (dense_bfp8_mib + fixed_overhead_mib + mib_all_cold) <= p.gddr6_budget_mib_per_chip;
        const bool bfp4_allows_100pct =
            (dense_bfp4_mib + fixed_overhead_mib + mib_all_cold) <= p.gddr6_budget_mib_per_chip;

        if (bfp8_dense_fits && (p.experts_per_stage == 0u || bfp8_allows_100pct || !bfp4_allows_100pct) &&
            dense_bfp8_mib <= 0.50 * p.gddr6_budget_mib_per_chip) {
            p.dense_bpw = 8.50;
            p.dense_mib_per_chip = dense_bfp8_mib;
        } else {
            p.dense_bpw = 4.50;
            p.dense_mib_per_chip = dense_bfp4_mib;
        }

        // Allocate remaining GDDR6 budget to 2-tier (HOT + COLD) expert pools; spill overflow to DDR5 Tier 3
        const double avail_expert_mib = std::max(
            0.0, p.gddr6_budget_mib_per_chip - p.dense_mib_per_chip - fixed_overhead_mib);

        if (p.experts_per_stage == 0u) {
            p.hot_expert_slots = 0u;
            p.cold_expert_slots = 0u;
            p.ddr5_offload_experts = 0u;
            p.experts_gddr6_mib_per_chip = 0.0;
            p.gddr6_residency_pct = 100.0;
        } else if (double(p.experts_per_stage) * mib_per_exp_hot <= avail_expert_mib) {
            // All experts fit in HOT pool
            p.hot_expert_slots = p.experts_per_stage;
            p.cold_expert_slots = 0u;
            p.ddr5_offload_experts = 0u;
            p.experts_gddr6_mib_per_chip = double(p.hot_expert_slots) * mib_per_exp_hot;
            p.gddr6_residency_pct = 100.0;
        } else if (mib_all_cold <= avail_expert_mib) {
            // 100% GDDR6 residency via 2-tier Hybrid (maximize HOT slots from surplus over COLD floor)
            const double surplus = avail_expert_mib - mib_all_cold;
            const uint32_t n_hot =
                (mib_per_exp_hot > mib_per_exp_cold)
                    ? std::min<uint32_t>(
                          p.experts_per_stage,
                          static_cast<uint32_t>(std::floor(surplus / (mib_per_exp_hot - mib_per_exp_cold))))
                    : 0u;
            p.hot_expert_slots = n_hot;
            p.cold_expert_slots = p.experts_per_stage - n_hot;
            p.ddr5_offload_experts = 0u;
            p.experts_gddr6_mib_per_chip =
                double(p.hot_expert_slots) * mib_per_exp_hot +
                double(p.cold_expert_slots) * mib_per_exp_cold;
            p.gddr6_residency_pct = 100.0;
        } else {
            // Spill overflow experts cleanly to DDR5 Tier 3 (reserve up to 25% of expert budget for HOT)
            const double hot_budget = 0.25 * avail_expert_mib;
            const uint32_t n_hot = std::min<uint32_t>(
                p.experts_per_stage,
                (mib_per_exp_hot > 0.0) ? static_cast<uint32_t>(std::floor(hot_budget / mib_per_exp_hot)) : 0u);
            const double rem_budget = std::max(0.0, avail_expert_mib - double(n_hot) * mib_per_exp_hot);
            const uint32_t n_cold = std::min<uint32_t>(
                p.experts_per_stage - n_hot,
                (mib_per_exp_cold > 0.0) ? static_cast<uint32_t>(std::floor(rem_budget / mib_per_exp_cold)) : 0u);
            p.hot_expert_slots = n_hot;
            p.cold_expert_slots = n_cold;
            p.ddr5_offload_experts = p.experts_per_stage - (n_hot + n_cold);
            p.experts_gddr6_mib_per_chip =
                double(p.hot_expert_slots) * mib_per_exp_hot +
                double(p.cold_expert_slots) * mib_per_exp_cold;
            p.gddr6_residency_pct =
                100.0 * double(n_hot + n_cold) / double(p.experts_per_stage);
        }

        p.gddr6_used_mib_per_chip =
            p.dense_mib_per_chip + p.experts_gddr6_mib_per_chip + fixed_overhead_mib;
        p.gddr6_utilization_pct =
            100.0 * p.gddr6_used_mib_per_chip / p.gddr6_capacity_mib_per_chip;

        // Tier 3 (Host DDR5) & Tier 4 (NVMe pre-packed cache) residency breakdown
        const double total_offload_experts = double(p.ddr5_offload_experts) * double(pp);
        const double full_exp_mib =
            (3.0 * double(spec.n_embd) * double(ff_primary)) * (avg_expert_bpw / 8.0) / (1024.0 * 1024.0);
        p.ddr5_experts_mib = total_offload_experts * full_exp_mib;
        p.ddr5_engram_mib = topology_detail::estimate_engram_ddr5_mib(spec);
        p.kv_128k_mib = topology_detail::estimate_kv_mib(graph, 131072u);
        p.kv_1m_mib = topology_detail::estimate_kv_mib(graph, 1048576u);

        const double total_packed_weights_mib =
            double(topo.n_chips) * (p.dense_mib_per_chip + p.experts_gddr6_mib_per_chip) +
            p.ddr5_experts_mib + p.ddr5_engram_mib;
        p.nvme_weight_cache_gib = total_packed_weights_mib / 1024.0;

        // Collective selection & analytical B=1 decode step roofline estimator
        p.collective = select_collective(topo, tp, pp);

        const double visit_scale = double(p.logical_visits) / double(std::max<uint32_t>(1u, spec.n_layers));
        // Effective per-chip sustained GDDR6 streaming bandwidth (GB/s): ~400 GB/s on 120-tile BH, ~440 on 140-tile P150a
        const double chip_bw_gb_s = 400.0 * (double(topo.tiles_per_chip) / 120.0);
        const double host_ddr5_bw_gb_s = 65.0; // Effective Zen 5 AVX-512 DDR5 read bandwidth

        // Exact full-model dense bytes read per TP shard per B=1 decode step (across all logical visits + LM head)
        const double full_body_dense_params_tp = topology_detail::stage_dense_params_per_chip(
            spec, extra, tp, spec.n_layers, total_dense_layers, total_moe_layers,
            p.dense_ff_per_chip_aligned64, p.ff_per_chip_aligned64, p.vocab_per_chip_aligned16, /*include_lm_head=*/false);
        const double lm_head_mib =
            double(p.vocab_per_chip_aligned16) * double(spec.n_embd) * (p.dense_bpw / 8.0) / (1024.0 * 1024.0);
        const double active_dense_mib_step =
            (full_body_dense_params_tp * (p.dense_bpw / 8.0) / (1024.0 * 1024.0)) * visit_scale + lm_head_mib;

        const double res_frac = (p.experts_per_stage > 0u) ? (p.gddr6_residency_pct / 100.0) : 1.0;
        const double hot_frac =
            (p.hot_expert_slots + p.cold_expert_slots > 0u)
                ? (double(p.hot_expert_slots) / double(p.hot_expert_slots + p.cold_expert_slots))
                : 0.0;
        const double active_exp_mib_chip =
            hot_frac * mib_per_exp_hot + (1.0 - hot_frac) * mib_per_exp_cold;
        const uint32_t moe_visits = graph.num_moe_visits();
        const double active_gddr6_exp_mib =
            double(moe_visits) * double(spec.n_experts_used) * res_frac * active_exp_mib_chip;
        const double active_ddr5_exp_mib =
            double(moe_visits) * double(spec.n_experts_used) * (1.0 - res_frac) * full_exp_mib;

        // Convert MiB / (GB/s) -> ms: (MiB * 1.048576 MB/MiB) / (GB/s * 1000 MB/s) * 1000 ms/s = MiB * 1.048576 / GB/s
        const double gddr6_ms =
            ((active_dense_mib_step + active_gddr6_exp_mib) * 1.048576) / chip_bw_gb_s;
        const double ddr5_ms =
            (active_ddr5_exp_mib > 0.0)
                ? ((active_ddr5_exp_mib * 1.048576) / host_ddr5_bw_gb_s + 0.025 * double(moe_visits) * (1.0 - res_frac))
                : 0.0;

        // Inter-chip collective latency (2 All-Reduces per logical visit + PP stage handoffs)
        const double payload_bytes = double(spec.n_embd) * 2.0; // BF16 activation vector (B=1)
        double collective_ms = 0.0;
        switch (p.collective) {
            case CollectiveKind::None:
                collective_ms = 0.0;
                break;
            case CollectiveKind::EriscRing4:
                collective_ms = 2.0 * double(p.logical_visits) *
                                (payload_bytes / (topo.erisc_ring_gb_s * 1e6) + 0.004);
                break;
            case CollectiveKind::EriscTorus8: {
                const double ring_bw = (tp >= 8u) ? topo.erisc_ring_gb_s : (0.5 * topo.erisc_ring_gb_s);
                const double hop_ms = (tp >= 8u) ? 0.006 : 0.004;
                collective_ms =
                    2.0 * double(p.logical_visits) * (payload_bytes / (ring_bw * 1e6) + hop_ms) +
                    double(pp - 1u) * 0.008;
                break;
            }
            case CollectiveKind::PcieHostReduce:
                collective_ms = 2.0 * double(p.logical_visits) *
                                (payload_bytes / (24.0 * 1e6) + 0.035);
                break;
        }

        // Fixed per-visit Tensix doorbell / dispatch overhead
        const double launch_ms = 0.022 * double(p.logical_visits) + 0.08;
        p.est_decode_ms_b1 = gddr6_ms + ddr5_ms + collective_ms + launch_ms;
        p.est_tok_s_b1 = (p.est_decode_ms_b1 > 0.0) ? (1000.0 / p.est_decode_ms_b1) : 0.0;

        return p;
    }
};

// =============================================================================
// 2. Extended Adaptive-Depth Looped / Test-Time-Compute (TTC) Models
//    - Ouro   : 24L physical (prelude=2, core=2..22 [20L], epilogue=22..24 [2L])
//    - Huginn :  8L physical (prelude=2, core=2..6  [ 4L], epilogue=6..8  [2L])
//    Both compile directly through LoopGraph::compile(...) with shared physical KV slots.
// =============================================================================

constexpr ModelSpec make_ouro_spec(uint32_t max_passes = 4u) noexcept {
    const uint32_t passes = (max_passes >= 1u) ? max_passes : 1u;
    ModelSpec s{};
    s.family = ModelFamily::KExaone2;
    s.name = "Ouro-2.6B-TTC";
    s.gguf_arch = "ouro_loop";
    s.seq_mixer = SeqMixerKind::GqaSwaFull;
    s.router = RouterKind::SoftmaxTopK;
    s.loop = LoopSpec{
        /*prelude_layers=*/2u,
        /*core_start=*/2u,
        /*core_end=*/22u,
        /*num_passes=*/passes,
        /*varloop=*/true,
        /*has_cross_pass_messages=*/false,
        /*has_damp_gates=*/true,
        /*index_share=*/false,
    };

    s.n_layers = 24u;
    s.n_embd = 2560u;
    s.n_vocab = 151936u;
    s.n_heads = 20u;
    s.n_kv_heads = 4u;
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

    s.n_experts = 0u;
    s.n_experts_used = 0u;
    s.n_shared_experts = 0u;
    s.moe_inter_dim = 0u;
    s.dense_inter_dim = 9216u;
    s.route_scale = 1.0f;

    s.yoco_split_layer = 0u;
    s.has_engram = false;
    s.has_dspark = false;
    s.max_context = 131072u;
    return s;
}

constexpr ModelSpec make_huginn_spec(uint32_t max_passes = 32u) noexcept {
    const uint32_t passes = (max_passes >= 1u) ? max_passes : 1u;
    ModelSpec s{};
    s.family = ModelFamily::KExaone2;
    s.name = "Huginn-3.5B-TTC";
    s.gguf_arch = "huginn_loop";
    s.seq_mixer = SeqMixerKind::GqaSwaFull;
    s.router = RouterKind::SoftmaxTopK;
    s.loop = LoopSpec{
        /*prelude_layers=*/2u,
        /*core_start=*/2u,
        /*core_end=*/6u,
        /*num_passes=*/passes,
        /*varloop=*/true,
        /*has_cross_pass_messages=*/true, // Fixed-point input injection s_t = f(s_{t-1}, x_e)
        /*has_damp_gates=*/false,
        /*index_share=*/false,
    };

    s.n_layers = 8u;
    s.n_embd = 5280u;
    s.n_vocab = 65536u;
    s.n_heads = 40u;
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

    s.n_experts = 0u;
    s.n_experts_used = 0u;
    s.n_shared_experts = 0u;
    s.moe_inter_dim = 0u;
    s.dense_inter_dim = 17920u;
    s.route_scale = 1.0f;

    s.yoco_split_layer = 0u;
    s.has_engram = false;
    s.has_dspark = false;
    s.max_context = 131072u;
    return s;
}

// =============================================================================
// 3. TtcAdaptiveRunner: Fixed-Point Recurrent Depth Execution & VarLoop Halting
//    Recurrence: s_t = alpha * x_e + (1 - alpha) * step(s_{t-1})
//    Halting   : VarLoopController -> ||s_t - s_{t-1}||_2 / (||s_t||_2 + eps) < halt_eps
// =============================================================================

struct TtcConfig {
    uint32_t dim = 0u;
    uint32_t min_passes = 2u;
    uint32_t max_passes = 32u;
    float    alpha = 0.5f;         // Input-state injection blend factor in [0, 1]
    float    halt_eps = 1e-2f;     // Relative convergence threshold
    float    norm_eps = 1e-6f;     // Denominator stabilizer
    bool     adaptive = true;      // Enable VarLoopController early exit

    static constexpr TtcConfig from_spec(const ModelSpec &spec,
                                         float alpha_val = 0.5f,
                                         float halt_eps_val = 1e-2f,
                                         uint32_t min_passes_val = 2u) noexcept {
        TtcConfig c{};
        c.dim = spec.n_embd;
        c.max_passes = (spec.loop.num_passes >= 1u) ? spec.loop.num_passes : 1u;
        c.min_passes = (min_passes_val <= c.max_passes) ? min_passes_val : c.max_passes;
        c.alpha = alpha_val;
        c.halt_eps = halt_eps_val;
        c.norm_eps = 1e-6f;
        c.adaptive = spec.loop.varloop;
        return c;
    }
};

struct TtcTokenResult {
    uint32_t           passes_used = 0u;
    uint32_t           logical_visits_executed = 0u;
    float              final_rel_delta = 0.0f;
    float              final_diff_norm = 0.0f;
    float              final_state_norm = 0.0f;
    bool               converged = false;
    std::vector<float> rel_delta_trace;
};

struct TtcComputeStats {
    uint64_t total_tokens = 0u;
    uint64_t total_passes_used = 0u;
    uint64_t total_max_passes = 0u;
    uint64_t converged_tokens = 0u;
    uint32_t min_passes_used = 0u;
    uint32_t max_passes_used = 0u;
    double   mean_passes_used = 0.0;
    double   compute_saved_pct = 0.0;
};

// Exact AVX-512 input-state injection: s_out[i] = alpha * x_e[i] + (1 - alpha) * step_out[i].
static inline void ttc_inject_state_avx512(const float *__restrict__ x_e,
                                           const float *__restrict__ step_out,
                                           float alpha,
                                           float *__restrict__ s_out,
                                           uint32_t dim) noexcept {
    const float one_minus_a = 1.0f - alpha;
    uint32_t i = 0u;
#if defined(__AVX512F__)
    const __m512 va = _mm512_set1_ps(alpha);
    const __m512 vb = _mm512_set1_ps(one_minus_a);
    for (; i + 16u <= dim; i += 16u) {
        const __m512 vx = _mm512_loadu_ps(x_e + i);
        const __m512 vs = _mm512_loadu_ps(step_out + i);
        _mm512_storeu_ps(s_out + i, _mm512_fmadd_ps(va, vx, _mm512_mul_ps(vb, vs)));
    }
#endif
    for (; i < dim; ++i) {
        s_out[i] = alpha * x_e[i] + one_minus_a * step_out[i];
    }
}

class TtcAdaptiveRunner {
public:
    TtcAdaptiveRunner() = default;

    explicit TtcAdaptiveRunner(const ModelSpec &spec, TtcConfig cfg) {
        configure(spec, cfg);
    }

    explicit TtcAdaptiveRunner(const ModelSpec &spec,
                               float alpha = 0.5f,
                               float halt_eps = 1e-2f,
                               uint32_t min_passes = 2u) {
        configure(spec, TtcConfig::from_spec(spec, alpha, halt_eps, min_passes));
    }

    void configure(const ModelSpec &spec, TtcConfig cfg) {
        spec_ = spec;
        cfg_ = cfg;
        if (cfg_.dim == 0u) cfg_.dim = spec.n_embd;
        cfg_.max_passes = std::max<uint32_t>(1u, cfg_.max_passes);
        cfg_.min_passes = std::clamp<uint32_t>(cfg_.min_passes, 1u, cfg_.max_passes);
        cfg_.alpha = std::clamp(cfg_.alpha, 0.0f, 1.0f);

        controller_ = VarLoopController(VarLoopConfig{
            cfg_.min_passes,
            cfg_.max_passes,
            cfg_.halt_eps,
            cfg_.norm_eps,
            cfg_.adaptive,
        });

        // Pre-allocate reusable per-token state buffers (zero hot-path heap allocations)
        s_prev_.assign(cfg_.dim, 0.0f);
        s_cur_.assign(cfg_.dim, 0.0f);
        step_out_.assign(cfg_.dim, 0.0f);
        reset_stats();
    }

    void reset_stats() noexcept {
        stats_ = TtcComputeStats{};
    }

    // Executes adaptive fixed-point depth iterations for one token embedding `x_e` (length `dim`).
    // `core_step` may have signature:
    //   - void(const float *s_prev, float *step_out, uint32_t dim)
    //   - void(uint32_t pass_idx, const float *s_prev, const float *x_e, float *step_out, uint32_t dim)
    template <typename StepFn>
    TtcTokenResult run_token(const float *__restrict__ x_e,
                             float *__restrict__ s_out,
                             StepFn &&core_step,
                             const float *__restrict__ s_init = nullptr,
                             bool record_trace = false) {
        if (!x_e || !s_out || cfg_.dim == 0u) {
            throw std::invalid_argument("moduqb2::TtcAdaptiveRunner::run_token: null buffer or zero dim");
        }

        const uint32_t dim = cfg_.dim;
        std::memcpy(s_prev_.data(), s_init ? s_init : x_e, size_t(dim) * sizeof(float));

        TtcTokenResult res{};
        if (record_trace) res.rel_delta_trace.reserve(cfg_.max_passes);

        for (uint32_t pass = 1u; pass <= cfg_.max_passes; ++pass) {
            const uint32_t pass_idx = pass - 1u;
            if constexpr (std::is_invocable_v<StepFn, uint32_t, const float *, const float *, float *, uint32_t>) {
                core_step(pass_idx, s_prev_.data(), x_e, step_out_.data(), dim);
            } else {
                core_step(s_prev_.data(), step_out_.data(), dim);
            }

            // Exact input-state injection: s_t = alpha * x_e + (1 - alpha) * step(s_{t-1})
            ttc_inject_state_avx512(x_e, step_out_.data(), cfg_.alpha, s_cur_.data(), dim);

            // Adaptive convergence check via VarLoopController
            const VarLoopDecision dec =
                controller_.evaluate(pass, s_prev_.data(), s_cur_.data(), dim);

            res.passes_used = pass;
            res.final_rel_delta = dec.rel_delta;
            res.final_diff_norm = dec.diff_norm;
            res.final_state_norm = dec.cur_norm;
            if (record_trace) res.rel_delta_trace.push_back(dec.rel_delta);

            // Promote s_cur_ -> s_prev_ in O(1) pointer swap
            s_prev_.swap(s_cur_);

            if (dec.should_halt) {
                res.converged = (dec.rel_delta < cfg_.halt_eps);
                break;
            }
        }

        std::memcpy(s_out, s_prev_.data(), size_t(dim) * sizeof(float));

        const uint32_t core_l = spec_.loop.is_looped() ? spec_.loop.core_layers() : spec_.n_layers;
        const uint32_t epilogue_l =
            (spec_.n_layers > spec_.loop.core_end) ? (spec_.n_layers - spec_.loop.core_end) : 0u;
        res.logical_visits_executed =
            spec_.loop.is_looped()
                ? (spec_.loop.prelude_layers + res.passes_used * core_l + epilogue_l)
                : spec_.n_layers;

        // Update cumulative compute statistics
        stats_.total_tokens += 1u;
        stats_.total_passes_used += res.passes_used;
        stats_.total_max_passes += cfg_.max_passes;
        if (res.converged) stats_.converged_tokens += 1u;
        if (stats_.total_tokens == 1u || res.passes_used < stats_.min_passes_used) {
            stats_.min_passes_used = res.passes_used;
        }
        if (res.passes_used > stats_.max_passes_used) {
            stats_.max_passes_used = res.passes_used;
        }
        stats_.mean_passes_used =
            double(stats_.total_passes_used) / double(stats_.total_tokens);
        stats_.compute_saved_pct =
            100.0 * (1.0 - double(stats_.total_passes_used) / double(stats_.total_max_passes));

        return res;
    }

    const ModelSpec &spec() const noexcept { return spec_; }
    const TtcConfig &config() const noexcept { return cfg_; }
    const VarLoopController &controller() const noexcept { return controller_; }
    const TtcComputeStats &stats() const noexcept { return stats_; }

private:
    ModelSpec         spec_{};
    TtcConfig         cfg_{};
    VarLoopController controller_{};
    TtcComputeStats   stats_{};
    std::vector<float> s_prev_;
    std::vector<float> s_cur_;
    std::vector<float> step_out_;
};

} // namespace moduqb2
