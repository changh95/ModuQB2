// SPDX-License-Identifier: Apache-2.0
// ModuQB2 M6.2 Device-Free Unit Tests:
//   1. Unified Multi-Topology Scaling Planner (1x P150a, QB2 4x BH, 8x BH TP=4 PP=2, 8x BH TP=8)
//      across all 11 models (9 roster + Ouro + Huginn) = 44 validated ShardPlans.
//   2. Extended Adaptive-Depth Looped / TTC Models (Ouro & Huginn) LoopGraph & SlotAliasMap sharing.
//   3. TtcAdaptiveRunner fixed-point input-state injection, exact convergence, and VarLoop compute savings.

#include "loop_graph.h"
#include "roster_specs.h"
#include "topology_ttc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace moduqb2;

#define M6_CHECK(cond)                                                                           \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

// =============================================================================
// 1. HardwareTopology Factories & Collective Selection Tests
// =============================================================================
void test_topology_factories() {
    const HardwareTopology p150a = make_topology_p150a();
    M6_CHECK(p150a.valid());
    M6_CHECK(p150a.kind == TopologyKind::SingleP150a);
    M6_CHECK(p150a.n_chips == 1u && p150a.tiles_per_chip == 140u && p150a.total_tiles() == 140u);
    M6_CHECK(std::fabs(p150a.gddr6_gib_per_chip - 31.875) < 1e-9);
    M6_CHECK(std::fabs(p150a.host_ddr5_gib - 128.0) < 1e-9);
    M6_CHECK(std::fabs(p150a.nvme_tb - 3.6) < 1e-9);
    M6_CHECK(std::fabs(p150a.erisc_ring_gb_s - 0.0) < 1e-9);
    M6_CHECK(p150a.x280_cores_total == 4u && p150a.tp_degree == 1u && p150a.pp_degree == 1u);

    const HardwareTopology qb2 = make_topology_qb2_4xbh();
    M6_CHECK(qb2.valid());
    M6_CHECK(qb2.kind == TopologyKind::QuietBox2_4xBH);
    M6_CHECK(qb2.n_chips == 4u && qb2.tiles_per_chip == 120u && qb2.total_tiles() == 480u);
    M6_CHECK(std::fabs(qb2.gddr6_gib_per_chip - 31.875) < 1e-9);
    M6_CHECK(std::fabs(qb2.total_gddr6_gib() - 127.5) < 1e-9);
    M6_CHECK(std::fabs(qb2.host_ddr5_gib - 249.0) < 1e-9);
    M6_CHECK(std::fabs(qb2.erisc_ring_gb_s - 72.6) < 1e-9);
    M6_CHECK(qb2.x280_cores_total == 16u && qb2.tp_degree == 4u && qb2.pp_degree == 1u);

    const HardwareTopology bh8_tp4pp2 = make_topology_8xbh(4u, 2u);
    M6_CHECK(bh8_tp4pp2.valid());
    M6_CHECK(bh8_tp4pp2.kind == TopologyKind::MultiCard_8xBH);
    M6_CHECK(bh8_tp4pp2.n_chips == 8u && bh8_tp4pp2.tiles_per_chip == 120u && bh8_tp4pp2.total_tiles() == 960u);
    M6_CHECK(std::fabs(bh8_tp4pp2.total_gddr6_gib() - 255.0) < 1e-9);
    M6_CHECK(std::fabs(bh8_tp4pp2.host_ddr5_gib - 512.0) < 1e-9);
    M6_CHECK(std::fabs(bh8_tp4pp2.erisc_ring_gb_s - 145.2) < 1e-9);
    M6_CHECK(bh8_tp4pp2.x280_cores_total == 32u && bh8_tp4pp2.tp_degree == 4u && bh8_tp4pp2.pp_degree == 2u);

    const HardwareTopology bh8_tp8 = make_topology_8xbh(8u, 1u);
    const HardwareTopology bh8_tp8_shorthand = make_topology_8xbh(8u);
    M6_CHECK(bh8_tp8.valid() && bh8_tp8.tp_degree == 8u && bh8_tp8.pp_degree == 1u);
    M6_CHECK(bh8_tp8_shorthand.valid() && bh8_tp8_shorthand.tp_degree == 8u && bh8_tp8_shorthand.pp_degree == 1u);

    // Custom multi-chip PCIe-only fallback (no ERISC links -> CollectiveKind::PcieHostReduce)
    HardwareTopology pcie_4 = make_topology_qb2_4xbh();
    pcie_4.name = "4x-BH-PCIe";
    pcie_4.erisc_ring_gb_s = 0.0;
    const ShardPlan pcie_plan = TopologyPlanner::plan(make_ds41_spec(), pcie_4, 1.90);
    M6_CHECK(pcie_plan.valid());
    M6_CHECK(pcie_plan.collective == CollectiveKind::PcieHostReduce);

    // Auto TP vs TPxPP selection on 8x BH
    const HardwareTopology bh8_auto = make_topology_8xbh(0u, 0u);
    const ShardPlan auto_ds41 = TopologyPlanner::plan(make_ds41_spec(), bh8_auto, 1.90);
    M6_CHECK(auto_ds41.valid() && auto_ds41.tp == 4u && auto_ds41.pp == 2u);
    const ShardPlan auto_huginn = TopologyPlanner::plan(make_huginn_spec(32u), bh8_auto, 1.90);
    M6_CHECK(auto_huginn.valid() && auto_huginn.tp == 8u && auto_huginn.pp == 1u);

    // Negative check: invalid topology fails plan.valid()
    HardwareTopology bad_topo = make_topology_qb2_4xbh();
    bad_topo.n_chips = 0u;
    const ShardPlan bad_plan = TopologyPlanner::plan(make_ds41_spec(), bad_topo, 1.90);
    std::string err;
    M6_CHECK(!bad_plan.valid(&err));
    M6_CHECK(!err.empty());

    std::printf("[PASS] HardwareTopology factories, collective selection (None/EriscRing4/EriscTorus8/PcieHostReduce), & auto TP/PP\n");
}

// =============================================================================
// 2. Plan ALL 11 Models (9 Roster + Ouro + Huginn) Across ALL 4 Topologies
// =============================================================================
void test_all_11_models_across_topologies() {
    const auto roster = make_roster_specs();
    std::vector<ModelSpec> models(roster.begin(), roster.end());
    models.push_back(make_ouro_spec(4u));
    models.push_back(make_huginn_spec(32u));
    M6_CHECK(models.size() == 11u);

    const std::array<HardwareTopology, 4u> topologies = {
        make_topology_p150a(),
        make_topology_qb2_4xbh(),
        make_topology_8xbh(4u, 2u),
        make_topology_8xbh(8u, 1u),
    };

    std::printf("\n=== Multi-Topology Scaling Matrix (11 Models x 4 Topologies, avg_expert_bpw=1.90) ===\n");
    std::printf("%-24s | %-13s | %-5s | %4s | %5s | %6s | %8s | %8s | %6s | %6s | %5s | %7s | %8s | %-13s | %7s\n",
                "Model", "Topology", "TPxPP", "L/st", "FF64", "Voc16",
                "DenseMiB", "ExpMiB", "Hot", "Cold", "DDR5E", "GDDR6%", "KV1M MiB", "Collective", "Est t/s");
    std::printf("-------------------------+---------------+-------+------+-------+--------+----------+----------+--------+--------+-------+---------+----------+---------------+--------\n");

    uint32_t total_plans = 0u;
    ShardPlan ds41_p150a{}, ds41_qb2{}, ds41_8_tp4pp2{}, ds41_8_tp8{};
    ShardPlan glm_qb2{}, glm_8_tp4pp2{}, glm_8_tp8{};

    for (const ModelSpec &spec : models) {
        for (const HardwareTopology &topo : topologies) {
            const ShardPlan p = TopologyPlanner::plan(spec, topo, 1.90);
            std::string err;
            if (!p.valid(&err)) {
                std::fprintf(stderr, "[FAIL] Invalid plan for %s on %s: %s\n",
                             spec.name, topo.name, err.c_str());
                std::exit(1);
            }

            // Hard alignment, residency, and budget invariants
            M6_CHECK(p.ff_per_chip_aligned64 % 64u == 0u);
            M6_CHECK(p.dense_ff_per_chip_aligned64 % 64u == 0u);
            M6_CHECK(p.vocab_per_chip_aligned16 % 16u == 0u);
            M6_CHECK(p.gddr6_utilization_pct <= 96.0);
            M6_CHECK(p.gddr6_utilization_pct <= 95.01);
            M6_CHECK(p.hot_expert_slots + p.cold_expert_slots + p.ddr5_offload_experts == p.experts_per_stage);
            M6_CHECK(p.kv_1m_mib >= p.kv_128k_mib);
            M6_CHECK(p.est_decode_ms_b1 > 0.0 && p.est_tok_s_b1 > 0.0);

            if (topo.kind == TopologyKind::SingleP150a) {
                M6_CHECK(p.collective == CollectiveKind::None);
                M6_CHECK(p.tp == 1u && p.pp == 1u);
            } else if (topo.kind == TopologyKind::QuietBox2_4xBH) {
                M6_CHECK(p.collective == CollectiveKind::EriscRing4);
                M6_CHECK(p.tp == 4u && p.pp == 1u);
            } else {
                M6_CHECK(p.collective == CollectiveKind::EriscTorus8);
                M6_CHECK(p.tp * p.pp == 8u);
            }

            // Capture key flagship plans for cross-topology scaling assertions
            if (spec.family == ModelFamily::DeepSeekV41Flash) {
                if (topo.kind == TopologyKind::SingleP150a) ds41_p150a = p;
                else if (topo.kind == TopologyKind::QuietBox2_4xBH) ds41_qb2 = p;
                else if (topo.tp_degree == 4u && topo.pp_degree == 2u) ds41_8_tp4pp2 = p;
                else if (topo.tp_degree == 8u && topo.pp_degree == 1u) ds41_8_tp8 = p;
            }
            if (spec.family == ModelFamily::Glm54Loop) {
                if (topo.kind == TopologyKind::QuietBox2_4xBH) glm_qb2 = p;
                else if (topo.tp_degree == 4u && topo.pp_degree == 2u) glm_8_tp4pp2 = p;
                else if (topo.tp_degree == 8u && topo.pp_degree == 1u) glm_8_tp8 = p;
            }

            // Compact models (Inkling-2-Mini, Ouro, Huginn) must be 100% GDDR6 resident on EVERY topology
            if (spec.family == ModelFamily::Inkling2Mini ||
                std::strcmp(spec.gguf_arch, "ouro_loop") == 0 ||
                std::strcmp(spec.gguf_arch, "huginn_loop") == 0) {
                M6_CHECK(p.ddr5_offload_experts == 0u);
                M6_CHECK(std::fabs(p.gddr6_residency_pct - 100.0) < 1e-9);
            }

            char tp_pp_str[16];
            std::snprintf(tp_pp_str, sizeof(tp_pp_str), "%ux%u", p.tp, p.pp);
            std::printf("%-24s | %-13s | %-5s | %4u | %5u | %6u | %8.1f | %8.1f | %6u | %6u | %5u | %6.1f%% | %8.1f | %-13s | %7.1f\n",
                        p.model_name, p.topology_name, tp_pp_str, p.layers_per_stage,
                        p.ff_per_chip_aligned64, p.vocab_per_chip_aligned16,
                        p.dense_mib_per_chip, p.experts_gddr6_mib_per_chip,
                        p.hot_expert_slots, p.cold_expert_slots, p.ddr5_offload_experts,
                        p.gddr6_utilization_pct, p.kv_1m_mib,
                        collective_kind_name(p.collective), p.est_tok_s_b1);
            ++total_plans;
        }
    }
    M6_CHECK(total_plans == 44u);

    // Flagship DS4.1 residency & scaling assertions:
    //   - 1x P150a spills cleanly to DDR5 Tier 3 (never exceeds GDDR6)
    M6_CHECK(ds41_p150a.ddr5_offload_experts > 0u);
    M6_CHECK(ds41_p150a.ddr5_experts_mib > 10000.0);
    M6_CHECK(ds41_p150a.gddr6_residency_pct < 50.0);
    M6_CHECK(ds41_p150a.gddr6_utilization_pct <= 95.01);
    //   - QB2 4x BH achieves 100% GDDR6 residency (0 DDR5 spill, HOT + COLD hybrid pool)
    M6_CHECK(ds41_qb2.ddr5_offload_experts == 0u);
    M6_CHECK(std::fabs(ds41_qb2.gddr6_residency_pct - 100.0) < 1e-9);
    M6_CHECK(ds41_qb2.hot_expert_slots > 0u && ds41_qb2.cold_expert_slots > 0u);
    M6_CHECK(ds41_qb2.hot_expert_slots + ds41_qb2.cold_expert_slots == 15360u);
    //   - 8x BH (TP=4 PP=2 and TP=8) achieve 100% GDDR6 residency with all experts in HOT BFP2_b
    M6_CHECK(ds41_8_tp4pp2.ddr5_offload_experts == 0u && std::fabs(ds41_8_tp4pp2.gddr6_residency_pct - 100.0) < 1e-9);
    M6_CHECK(ds41_8_tp8.ddr5_offload_experts == 0u && std::fabs(ds41_8_tp8.gddr6_residency_pct - 100.0) < 1e-9);
    M6_CHECK(ds41_8_tp4pp2.hot_expert_slots == 7680u && ds41_8_tp4pp2.cold_expert_slots == 0u);
    M6_CHECK(ds41_8_tp8.hot_expert_slots == 15360u && ds41_8_tp8.cold_expert_slots == 0u);
    //   - Monotonic speed scaling: 1x P150a < QB2 4x BH < 8x BH
    M6_CHECK(ds41_qb2.est_tok_s_b1 > ds41_p150a.est_tok_s_b1 * 3.0);
    M6_CHECK(ds41_8_tp8.est_tok_s_b1 > ds41_qb2.est_tok_s_b1);

    // Flagship GLM-5.4 scaling assertions: spills cleanly on QB2 4x BH, 100% GDDR6 resident on 8x BH
    M6_CHECK(glm_qb2.ddr5_offload_experts > 0u && glm_qb2.gddr6_utilization_pct <= 95.01);
    M6_CHECK(glm_8_tp4pp2.ddr5_offload_experts == 0u && std::fabs(glm_8_tp4pp2.gddr6_residency_pct - 100.0) < 1e-9);
    M6_CHECK(glm_8_tp8.ddr5_offload_experts == 0u && std::fabs(glm_8_tp8.gddr6_residency_pct - 100.0) < 1e-9);

    std::printf("\n[PASS] All 44 ShardPlans (11 models x 4 topologies) valid, aligned (%%64/%%16), <=95%% GDDR6; DS4.1 spills cleanly on 1x P150a & 100%% GDDR6 on QB2 4x/8x BH\n");
}

// =============================================================================
// 3. Ouro & Huginn LoopGraph Compilation & SlotAliasMap Sharing Verification
// =============================================================================
void test_ouro_and_huginn_loop_graphs() {
    // 3a. Ouro (T_c=4 -> 84 visits, T_c=8 -> 164 visits; 24 physical slots always)
    {
        const ModelSpec ouro4 = make_ouro_spec(4u);
        M6_CHECK(ouro4.n_layers == 24u && ouro4.n_embd == 2560u);
        M6_CHECK(ouro4.n_heads == 20u && ouro4.n_kv_heads == 4u && ouro4.head_dim == 128u);
        M6_CHECK(ouro4.seq_mixer == SeqMixerKind::GqaSwaFull);
        M6_CHECK(ouro4.loop.prelude_layers == 2u && ouro4.loop.core_start == 2u && ouro4.loop.core_end == 22u);
        M6_CHECK(ouro4.loop.core_layers() == 20u && ouro4.loop.num_passes == 4u && ouro4.loop.varloop);

        const LoopGraph g4 = LoopGraph::compile(ouro4);
        std::string err;
        M6_CHECK(g4.validate(&err));
        M6_CHECK(g4.num_physical_layers() == 24u);
        M6_CHECK(g4.num_visits() == 84u);
        M6_CHECK(g4.kv_alias_map().num_logical_slots() == 84u);
        M6_CHECK(g4.kv_alias_map().num_physical_slots() == 24u);
        M6_CHECK(g4.num_dense_ffn_visits() == 84u && g4.num_moe_visits() == 0u);

        // Verify prelude [0..1], 4 core passes over [2..21], and epilogue [22..23]
        for (uint32_t l = 0u; l < 2u; ++l) {
            M6_CHECK(g4.visit(l).physical_layer == l && g4.visit(l).kv_physical_slot == l);
            M6_CHECK(g4.visit(l).kv_codebook_slice == 0u);
        }
        for (uint32_t p = 0u; p < 4u; ++p) {
            for (uint32_t c = 0u; c < 20u; ++c) {
                const VisitNode &v = g4.visit(2u + p * 20u + c);
                M6_CHECK(v.physical_layer == 2u + c);
                M6_CHECK(v.pass_idx == p);
                M6_CHECK(v.kv_physical_slot == 2u + c);
                M6_CHECK(v.kv_codebook_slice == p);
            }
        }
        for (uint32_t e = 0u; e < 2u; ++e) {
            const VisitNode &v = g4.visit(82u + e);
            M6_CHECK(v.physical_layer == 22u + e && v.kv_physical_slot == 22u + e);
            M6_CHECK(v.kv_codebook_slice == 0u);
        }

        const ModelSpec ouro8 = make_ouro_spec(8u);
        const LoopGraph g8 = LoopGraph::compile(ouro8);
        M6_CHECK(g8.validate(&err));
        M6_CHECK(g8.num_visits() == 164u);
        M6_CHECK(g8.kv_alias_map().num_logical_slots() == 164u);
        M6_CHECK(g8.kv_alias_map().num_physical_slots() == 24u);
    }

    // 3b. Huginn-3.5B (T_c=8 -> 36 visits, T_c=32 -> 132 visits; ALWAYS 8 physical slots = 16.5x sharing!)
    {
        const ModelSpec hug8 = make_huginn_spec(8u);
        M6_CHECK(hug8.n_layers == 8u && hug8.n_embd == 5280u);
        M6_CHECK(hug8.n_heads == 40u && hug8.n_kv_heads == 8u && hug8.head_dim == 128u);
        M6_CHECK(hug8.seq_mixer == SeqMixerKind::GqaSwaFull);
        M6_CHECK(hug8.loop.prelude_layers == 2u && hug8.loop.core_start == 2u && hug8.loop.core_end == 6u);
        M6_CHECK(hug8.loop.core_layers() == 4u && hug8.loop.num_passes == 8u);
        M6_CHECK(hug8.loop.varloop && hug8.loop.has_cross_pass_messages);

        const LoopGraph g8 = LoopGraph::compile(hug8);
        std::string err;
        M6_CHECK(g8.validate(&err));
        M6_CHECK(g8.num_visits() == 36u);
        M6_CHECK(g8.kv_alias_map().num_logical_slots() == 36u);
        M6_CHECK(g8.kv_alias_map().num_physical_slots() == 8u);

        const ModelSpec hug32 = make_huginn_spec(32u);
        const LoopGraph g32 = LoopGraph::compile(hug32);
        M6_CHECK(g32.validate(&err));
        M6_CHECK(g32.num_physical_layers() == 8u);
        M6_CHECK(g32.num_visits() == 132u);
        M6_CHECK(g32.kv_alias_map().num_logical_slots() == 132u);
        M6_CHECK(g32.kv_alias_map().num_physical_slots() == 8u);

        const double kv_sharing_ratio =
            double(g32.kv_alias_map().num_logical_slots()) / double(g32.kv_alias_map().num_physical_slots());
        M6_CHECK(std::fabs(kv_sharing_ratio - 16.5) < 1e-9);

        // Verify exact 4->4 physical core slot sharing across ALL 32 passes (128 core visits!)
        for (uint32_t p = 0u; p < 32u; ++p) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                const VisitNode &v = g32.visit(2u + p * 4u + c);
                M6_CHECK(v.physical_layer == 2u + c);
                M6_CHECK(v.pass_idx == p);
                M6_CHECK(v.kv_physical_slot == 2u + c);
                M6_CHECK(v.kv_codebook_slice == p);
                M6_CHECK(v.has_cross_pass_message);
                const PhysicalKvRef &ref = g32.kv_alias_map().resolve(v.kv_logical_slot);
                M6_CHECK(ref.physical_row_slot == 2u + c && ref.codebook_slice == p);
                M6_CHECK(ref.format == KvFormat::LoopVqSub1Bit);
            }
        }
        // Prelude & epilogue do NOT carry cross-pass messages and own slots {0,1} and {6,7}
        M6_CHECK(!g32.visit(0u).has_cross_pass_message && g32.visit(0u).kv_physical_slot == 0u);
        M6_CHECK(!g32.visit(1u).has_cross_pass_message && g32.visit(1u).kv_physical_slot == 1u);
        M6_CHECK(!g32.visit(130u).has_cross_pass_message && g32.visit(130u).kv_physical_slot == 6u);
        M6_CHECK(!g32.visit(131u).has_cross_pass_message && g32.visit(131u).kv_physical_slot == 7u);
    }

    std::printf("[PASS] Ouro (T_c=4->84, T_c=8->164, 24 phys slots) & Huginn (T_c=8->36, T_c=32->132, 8 phys slots = 16.5x KV sharing)\n");
}

// =============================================================================
// 4. TtcAdaptiveRunner: Fixed-Point Input Injection, Convergence & Compute Savings
// =============================================================================
void test_ttc_adaptive_runner() {
    std::mt19937 rng(20270108u);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    // 4a. Exact AVX-512 vs FP64 parity for ttc_inject_state_avx512 (tail & exact dims)
    for (uint32_t dim : {uint32_t(77u), uint32_t(2560u), uint32_t(5280u)}) {
        std::vector<float> xe(dim), step_v(dim), out(dim);
        for (uint32_t i = 0u; i < dim; ++i) {
            xe[i] = ndist(rng);
            step_v[i] = ndist(rng);
        }
        const float alpha = 0.35f;
        ttc_inject_state_avx512(xe.data(), step_v.data(), alpha, out.data(), dim);
        float max_err = 0.0f;
        for (uint32_t i = 0u; i < dim; ++i) {
            const double ref = double(alpha) * double(xe[i]) + (1.0 - double(alpha)) * double(step_v[i]);
            max_err = std::max(max_err, std::fabs(out[i] - float(ref)));
        }
        M6_CHECK(max_err < 1e-6f);
    }

    // Helper: relative L2 error ||a - b||_2 / (||b||_2 + 1e-6)
    auto rel_l2_err = [](const std::vector<float> &a, const std::vector<float> &b) -> double {
        double d2 = 0.0, b2 = 0.0;
        for (size_t i = 0u; i < a.size(); ++i) {
            const double d = double(a[i]) - double(b[i]);
            d2 += d * d;
            b2 += double(b[i]) * double(b[i]);
        }
        return std::sqrt(d2) / (std::sqrt(b2) + 1e-6);
    };

    // 4b. Huginn-3.5B (max_passes=32, dim=5280, alpha=0.25, halt_eps=1e-2):
    //     Mixed stream of easy contractive tokens vs hard slowly-contractive & hard oscillatory tokens.
    {
        const ModelSpec hug = make_huginn_spec(32u);
        const uint32_t dim = hug.n_embd; // 5280
        const float alpha = 0.25f;
        const float halt_eps = 1e-2f;
        TtcAdaptiveRunner runner(hug, alpha, halt_eps, /*min_passes=*/2u);

        std::vector<float> x_e(dim), target(dim), s_out(dim), s_star(dim);

        uint32_t easy_min = 999u, easy_max = 0u;
        uint32_t hard_c_min = 999u, hard_c_max = 0u;
        uint32_t hard_osc_min = 999u, hard_osc_max = 0u;

        // 48 Easy contractive tokens: step(s) = c * s + (1 - c) * target, c = 0.12 -> rho = 0.75 * 0.12 = 0.09
        // Exact analytical fixed point: s* = [alpha*x_e + (1-alpha)*(1-c)*target] / [1 - (1-alpha)*c]
        for (uint32_t tok = 0u; tok < 48u; ++tok) {
            for (uint32_t i = 0u; i < dim; ++i) {
                x_e[i] = ndist(rng);
                target[i] = ndist(rng);
            }
            const float c_easy = 0.12f;
            const float denom = 1.0f - (1.0f - alpha) * c_easy;
            for (uint32_t i = 0u; i < dim; ++i) {
                s_star[i] = (alpha * x_e[i] + (1.0f - alpha) * (1.0f - c_easy) * target[i]) / denom;
            }

            const TtcTokenResult r = runner.run_token(
                x_e.data(), s_out.data(),
                [&](const float *s_prev, float *step_out, uint32_t n) {
                    const float w_t = 1.0f - c_easy;
                    for (uint32_t i = 0u; i < n; ++i) {
                        step_out[i] = c_easy * s_prev[i] + w_t * target[i];
                    }
                },
                nullptr, /*record_trace=*/(tok == 0u));

            M6_CHECK(r.converged);
            M6_CHECK(r.final_rel_delta < halt_eps);
            M6_CHECK(r.passes_used >= 2u && r.passes_used <= 4u);
            M6_CHECK(r.logical_visits_executed == 2u + r.passes_used * 4u + 2u);
            M6_CHECK(rel_l2_err(s_out, s_star) < 2e-3);
            if (tok == 0u) {
                M6_CHECK(r.rel_delta_trace.size() == r.passes_used);
                // Strictly decreasing convergence trajectory for contractive map
                for (size_t k = 1u; k < r.rel_delta_trace.size(); ++k) {
                    M6_CHECK(r.rel_delta_trace[k] < r.rel_delta_trace[k - 1u]);
                }
            }
            easy_min = std::min(easy_min, r.passes_used);
            easy_max = std::max(easy_max, r.passes_used);
        }

        // 8 Hard slowly-contractive tokens: c_hard = 0.96 -> rho = 0.75 * 0.96 = 0.72
        for (uint32_t tok = 0u; tok < 8u; ++tok) {
            for (uint32_t i = 0u; i < dim; ++i) {
                x_e[i] = ndist(rng);
                target[i] = 3.0f * ndist(rng);
            }
            const float c_hard = 0.96f;
            const float denom = 1.0f - (1.0f - alpha) * c_hard;
            for (uint32_t i = 0u; i < dim; ++i) {
                s_star[i] = (alpha * x_e[i] + (1.0f - alpha) * (1.0f - c_hard) * target[i]) / denom;
            }

            const TtcTokenResult r = runner.run_token(
                x_e.data(), s_out.data(),
                [&](const float *s_prev, float *step_out, uint32_t n) {
                    const float w_t = 1.0f - c_hard;
                    for (uint32_t i = 0u; i < n; ++i) {
                        step_out[i] = c_hard * s_prev[i] + w_t * target[i];
                    }
                });

            M6_CHECK(r.converged);
            M6_CHECK(r.final_rel_delta < halt_eps);
            M6_CHECK(r.passes_used >= 8u && r.passes_used < 32u);
            M6_CHECK(rel_l2_err(s_out, s_star) < 3e-2);
            hard_c_min = std::min(hard_c_min, r.passes_used);
            hard_c_max = std::max(hard_c_max, r.passes_used);
        }

        // 4 Hard oscillatory tokens: driven block-2D rotation + pass-modulated oscillation -> full 32 passes
        for (uint32_t tok = 0u; tok < 4u; ++tok) {
            for (uint32_t i = 0u; i < dim; ++i) x_e[i] = ndist(rng);
            const TtcTokenResult r = runner.run_token(
                x_e.data(), s_out.data(),
                [&](uint32_t pass_idx, const float *s_prev, const float *xe_in, float *step_out, uint32_t n) {
                    const float theta = 0.85f;
                    const float cs = std::cos(theta);
                    const float sn = std::sin(theta);
                    const float drive = (pass_idx & 1u) ? 0.65f : -0.65f;
                    for (uint32_t i = 0u; i + 1u < n; i += 2u) {
                        const float u = s_prev[i];
                        const float v = s_prev[i + 1u];
                        step_out[i]      = cs * u - sn * v + drive * xe_in[i];
                        step_out[i + 1u] = sn * u + cs * v - drive * xe_in[i + 1u];
                    }
                });

            M6_CHECK(!r.converged);
            M6_CHECK(r.passes_used == 32u);
            M6_CHECK(r.logical_visits_executed == 132u);
            hard_osc_min = std::min(hard_osc_min, r.passes_used);
            hard_osc_max = std::max(hard_osc_max, r.passes_used);
        }

        const TtcComputeStats &st = runner.stats();
        M6_CHECK(st.total_tokens == 60u);
        M6_CHECK(st.converged_tokens == 56u);
        M6_CHECK(easy_max < hard_c_min && hard_c_max < hard_osc_min);
        M6_CHECK(st.min_passes_used >= 2u && st.min_passes_used <= 4u);
        M6_CHECK(st.max_passes_used == 32u);
        M6_CHECK(st.mean_passes_used > 2.0 && st.mean_passes_used < 10.0);
        M6_CHECK(st.compute_saved_pct > 50.0);

        std::printf("[PASS] TtcAdaptiveRunner (Huginn-3.5B, max=32): easy=[%u..%u]p, hard-contractive=[%u..%u]p, "
                    "hard-osc=[%u..%u]p | mean=%.2f passes, compute_saved=%.1f%%\n",
                    easy_min, easy_max, hard_c_min, hard_c_max, hard_osc_min, hard_osc_max,
                    st.mean_passes_used, st.compute_saved_pct);
    }

    // 4c. Ouro-2.6B (max_passes=8, dim=2560): easy vs hard tokens + fixed-pass mode parity
    {
        const ModelSpec ouro = make_ouro_spec(8u);
        const uint32_t dim = ouro.n_embd; // 2560
        const float alpha = 0.20f;
        const float halt_eps = 1e-2f;
        TtcAdaptiveRunner runner(ouro, alpha, halt_eps, /*min_passes=*/2u);

        std::vector<float> x_e(dim), target(dim), s_out(dim), s_star(dim);
        uint32_t easy_max = 0u, hard_min = 999u;

        // 24 easy contractive tokens
        for (uint32_t tok = 0u; tok < 24u; ++tok) {
            for (uint32_t i = 0u; i < dim; ++i) {
                x_e[i] = ndist(rng);
                target[i] = ndist(rng);
            }
            const float c_easy = 0.10f; // rho = 0.80 * 0.10 = 0.08
            const float denom = 1.0f - (1.0f - alpha) * c_easy;
            for (uint32_t i = 0u; i < dim; ++i) {
                s_star[i] = (alpha * x_e[i] + (1.0f - alpha) * (1.0f - c_easy) * target[i]) / denom;
            }
            const TtcTokenResult r = runner.run_token(
                x_e.data(), s_out.data(),
                [&](const float *s_prev, float *step_out, uint32_t n) {
                    const float w_t = 1.0f - c_easy;
                    for (uint32_t i = 0u; i < n; ++i) step_out[i] = c_easy * s_prev[i] + w_t * target[i];
                });
            M6_CHECK(r.converged && r.passes_used >= 2u && r.passes_used <= 3u);
            M6_CHECK(r.logical_visits_executed == 2u + r.passes_used * 20u + 2u);
            M6_CHECK(rel_l2_err(s_out, s_star) < 2e-3);
            easy_max = std::max(easy_max, r.passes_used);
        }

        // 4 hard oscillatory tokens -> hit max_passes=8 (164 visits)
        for (uint32_t tok = 0u; tok < 4u; ++tok) {
            for (uint32_t i = 0u; i < dim; ++i) x_e[i] = ndist(rng);
            const TtcTokenResult r = runner.run_token(
                x_e.data(), s_out.data(),
                [&](uint32_t pass_idx, const float *s_prev, const float *xe_in, float *step_out, uint32_t n) {
                    const float sign = (pass_idx & 1u) ? 1.0f : -1.0f;
                    for (uint32_t i = 0u; i < n; ++i) step_out[i] = -0.8f * s_prev[i] + sign * xe_in[i];
                });
            M6_CHECK(!r.converged && r.passes_used == 8u && r.logical_visits_executed == 164u);
            hard_min = std::min(hard_min, r.passes_used);
        }

        const TtcComputeStats &st = runner.stats();
        M6_CHECK(easy_max < hard_min);
        M6_CHECK(st.min_passes_used >= 2u && st.max_passes_used == 8u);
        M6_CHECK(st.compute_saved_pct > 50.0);

        // Non-adaptive (fixed-depth) mode runs all max_passes with 0% compute saved
        TtcConfig fixed_cfg = TtcConfig::from_spec(ouro, alpha, halt_eps, 2u);
        fixed_cfg.adaptive = false;
        TtcAdaptiveRunner fixed_runner(ouro, fixed_cfg);
        const TtcTokenResult r_fixed = fixed_runner.run_token(
            x_e.data(), s_out.data(),
            [&](const float *s_prev, float *step_out, uint32_t n) {
                std::memcpy(step_out, x_e.data(), size_t(n) * sizeof(float));
            });
        M6_CHECK(r_fixed.passes_used == 8u);
        M6_CHECK(std::fabs(fixed_runner.stats().compute_saved_pct) < 1e-9);

        std::printf("[PASS] TtcAdaptiveRunner (Ouro-2.6B, max=8): easy_max=%up < hard_min=%up | mean=%.2f passes, compute_saved=%.1f%%\n",
                    easy_max, hard_min, st.mean_passes_used, st.compute_saved_pct);
    }
}

} // namespace

int main() {
    std::printf("=== ModuQB2 M6.2 Multi-Topology Scaling Planner & Extended Adaptive-Depth TTC Tests ===\n");
    test_topology_factories();
    test_all_11_models_across_topologies();
    test_ouro_and_huginn_loop_graphs();
    test_ttc_adaptive_runner();
    std::printf("=== ALL M6.2 MULTI-TOPOLOGY & TTC TESTS PASSED ===\n");
    return 0;
}
