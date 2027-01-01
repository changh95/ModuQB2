// SPDX-License-Identifier: Apache-2.0
// ModuQB2 device-free unit tests & Zen 5 AVX-512 microbenchmarks for M3.3 Universal Speculative Engine:
//   - engine/spec/spec_tree.h       (SpecTree, build_isotonic_comb_tree, accept_tree_greedy, PriceController)
//   - engine/spec/lossless_verify.h (TopKLogits64, LeviathanVerifier chain+tree, GumbelMaxVerifier chain+tree)

#include "lossless_verify.h"
#include "spec_api.h"
#include "spec_tree.h"

#include <omp.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace moduqb2;

#define SPEC_CHECK(cond)                                                                         \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Validates all structural invariants of a SpecTree: root properties, topological parent ordering,
// exact depth, exact bitwise ancestor_mask, and cumulative probability monotonicity.
void verify_tree_invariants(const SpecTree &tree) {
    SPEC_CHECK(tree.n_nodes >= 1u && tree.n_nodes <= SpecTree::kMaxNodes);
    SPEC_CHECK(tree.parent[0] == -1);
    SPEC_CHECK(tree.depth[0] == 0u);
    SPEC_CHECK(tree.ancestor_mask[0] == 1u);

    for (uint32_t i = 0u; i < tree.n_nodes; ++i) {
        // Compute ground-truth ancestor mask and depth by walking parent pointers to root 0.
        uint32_t expected_mask = (1u << i);
        uint32_t expected_depth = 0u;
        int8_t cur = tree.parent[i];
        float expected_cum = tree.draft_prob[i];
        while (cur >= 0) {
            const uint32_t p = uint32_t(cur);
            SPEC_CHECK(p < i);
            expected_mask |= (1u << p);
            ++expected_depth;
            expected_cum *= tree.draft_prob[p];
            cur = tree.parent[p];
        }
        SPEC_CHECK(cur == -1);
        SPEC_CHECK(tree.depth[i] == expected_depth);
        SPEC_CHECK(tree.ancestor_mask[i] == expected_mask);
        SPEC_CHECK(uint32_t(std::popcount(tree.ancestor_mask[i])) == expected_depth + 1u);
        SPEC_CHECK(std::fabs(tree.cum_prob[i] - expected_cum) < 1e-6f);

        for (uint32_t j = 0u; j < tree.n_nodes; ++j) {
            const bool should_attend = (((expected_mask >> j) & 1u) != 0u);
            SPEC_CHECK(tree.can_attend(i, j) == should_attend);
        }
    }
}

// Validates KV compaction index invariants after any tree verification walk.
void verify_kv_compaction_invariants(const SpecTree &tree,
                                     const std::vector<uint32_t> &kept_nodes,
                                     size_t n_emitted) {
    SPEC_CHECK(!kept_nodes.empty());
    SPEC_CHECK(kept_nodes.size() == n_emitted);
    SPEC_CHECK(kept_nodes[0] == 0u);
    for (size_t i = 0u; i < kept_nodes.size(); ++i) {
        const uint32_t u = kept_nodes[i];
        SPEC_CHECK(u < tree.n_nodes);
        SPEC_CHECK(tree.depth[u] == uint8_t(i));
        if (i > 0u) {
            SPEC_CHECK(tree.parent[u] == int8_t(kept_nodes[i - 1u]));
        }
        // Kept path forms a strict causal chain under the tree's ancestor_mask.
        for (size_t j = 0u; j < kept_nodes.size(); ++j) {
            SPEC_CHECK(tree.can_attend(kept_nodes[i], kept_nodes[j]) == (j <= i));
        }
    }
}

// =============================================================================
// 1. SpecTree, build_isotonic_comb_tree, accept_tree_greedy & KV Compaction
// =============================================================================
void test_spec_tree_and_comb() {
    // 1a. Manual add_node error bounds & capacity guard
    {
        SpecTree t;
        SPEC_CHECK(t.add_node(100, 0, 1.0f) == -1); // Root must have parent -1
        SPEC_CHECK(t.add_node(100, -1, 1.0f) == 0);
        SPEC_CHECK(t.add_node(101, 2, 0.8f) == -1); // Invalid parent >= n_nodes
        SPEC_CHECK(t.add_node(101, 0, 0.8f) == 1);
        SPEC_CHECK(t.add_node(102, 1, 0.7f) == 2);
        SPEC_CHECK(t.add_node(201, 0, 0.15f) == 3); // Sibling of node 1
        verify_tree_invariants(t);
        SPEC_CHECK(!t.can_attend(1u, 3u));
        SPEC_CHECK(!t.can_attend(3u, 1u));
        SPEC_CHECK(!t.can_attend(2u, 3u));
        SPEC_CHECK(t.can_attend(2u, 1u));
        SPEC_CHECK(t.can_attend(2u, 0u));

        // Fill remaining slots up to kMaxNodes = 8, then verify overflow returns -1.
        for (uint32_t k = 4u; k < SpecTree::kMaxNodes; ++k) {
            SPEC_CHECK(t.add_node(int32_t(300u + k), int8_t(k - 1u), 0.9f) == int32_t(k));
        }
        SPEC_CHECK(t.n_nodes == SpecTree::kMaxNodes);
        SPEC_CHECK(t.add_node(999, 0, 0.5f) == -1);
        verify_tree_invariants(t);
    }

    // 1b. build_isotonic_comb_tree: isotonic expected-token-gain ordering (parent_cum_prob * p2)
    //     Craft probs so pos=1 (gain=0.85*0.30=0.255) and pos=2 (gain=0.68*0.25=0.170) outrank
    //     pos=0 (gain=1.0*0.12=0.120) and pos=3 (gain=0.51*0.10=0.051)!
    const int32_t root_tok = 42;
    const int32_t spine_toks[5] = {1001, 1002, 1003, 1004, 1005};
    const float   spine_p1[5]   = {0.85f, 0.80f, 0.75f, 0.70f, 0.65f};
    const int32_t alt_toks[5]   = {2001, 2002, 2003, 2004, 2005};
    const float   alt_p2[5]     = {0.12f, 0.30f, 0.25f, 0.10f, 0.08f};

    SpecTree tree = build_isotonic_comb_tree(root_tok, spine_toks, spine_p1, 5u,
                                             alt_toks, alt_p2,
                                             /*max_nodes=*/8u,
                                             /*min_token_conf=*/0.25f,
                                             /*min_cum_conf=*/0.05f,
                                             /*max_comb_branches=*/2u);
    verify_tree_invariants(tree);
    SPEC_CHECK(tree.n_nodes == 8u); // 1 root + 5 spine + 2 comb teeth
    SPEC_CHECK(tree.max_depth() == 5u);

    // Nodes 0..5 are root + spine
    SPEC_CHECK(tree.tokens[0] == root_tok);
    for (uint32_t i = 0u; i < 5u; ++i) {
        SPEC_CHECK(tree.tokens[i + 1u] == spine_toks[i]);
        SPEC_CHECK(tree.parent[i + 1u] == int8_t(i));
        SPEC_CHECK(tree.depth[i + 1u] == uint8_t(i + 1u));
    }

    // Node 6 must be comb tooth at pos=1 (parent=1, tok=2002, gain=0.85*0.30=0.255)
    // Node 7 must be comb tooth at pos=2 (parent=2, tok=2003, gain=0.85*0.80*0.25=0.170)
    SPEC_CHECK(tree.parent[6] == 1 && tree.tokens[6] == 2002 && tree.depth[6] == 2u);
    SPEC_CHECK(std::fabs(tree.cum_prob[6] - 0.85f * 0.30f) < 1e-6f);
    SPEC_CHECK(tree.parent[7] == 2 && tree.tokens[7] == 2003 && tree.depth[7] == 3u);
    SPEC_CHECK(std::fabs(tree.cum_prob[7] - 0.85f * 0.80f * 0.25f) < 1e-6f);
    // Comb teeth must be strictly isolated from spine siblings and from each other!
    SPEC_CHECK(tree.ancestor_mask[6] == ((1u << 0) | (1u << 1) | (1u << 6)));
    SPEC_CHECK(tree.ancestor_mask[7] == ((1u << 0) | (1u << 1) | (1u << 2) | (1u << 7)));
    SPEC_CHECK(!tree.can_attend(6u, 2u) && !tree.can_attend(2u, 6u));
    SPEC_CHECK(!tree.can_attend(7u, 3u) && !tree.can_attend(3u, 7u));
    SPEC_CHECK(!tree.can_attend(6u, 7u) && !tree.can_attend(7u, 6u));

    // 1c. accept_tree_greedy:
    std::vector<int32_t> accepted;
    std::vector<uint32_t> kept;

    // Case 1: Root rejects all drafts -> 1 correction token, kept = {0}
    {
        const uint32_t target_arg[8] = {9999u, 1002u, 1003u, 1004u, 1005u, 7777u, 8888u, 6666u};
        const uint32_t n = tree.accept_tree_greedy(target_arg, accepted, kept);
        SPEC_CHECK(n == 1u);
        SPEC_CHECK(accepted.size() == 1u && accepted[0] == 9999);
        SPEC_CHECK(kept.size() == 1u && kept[0] == 0u);
        verify_kv_compaction_invariants(tree, kept, n);
    }

    // Case 2: Comb tooth acceptance! Spine node 1 matches (1001), then at node 1 spine top-1 (1002)
    //         MISSES, but comb tooth node 6 (2002) HITS, and node 6 predicts bonus token 5555!
    {
        const uint32_t target_arg[8] = {1001u, 2002u, 1003u, 1004u, 1005u, 7777u, 5555u, 6666u};
        const uint32_t n = tree.accept_tree_greedy(target_arg, accepted, kept);
        SPEC_CHECK(n == 3u);
        SPEC_CHECK((accepted == std::vector<int32_t>{1001, 2002, 5555}));
        SPEC_CHECK((kept == std::vector<uint32_t>{0u, 1u, 6u}));
        verify_kv_compaction_invariants(tree, kept, n);
    }

    // Case 3: Deeper comb tooth acceptance at node 7 (2003), bonus token 4444!
    {
        const uint32_t target_arg[8] = {1001u, 1002u, 2003u, 1004u, 1005u, 7777u, 5555u, 4444u};
        const uint32_t n = tree.accept_tree_greedy(target_arg, accepted, kept);
        SPEC_CHECK(n == 4u);
        SPEC_CHECK((accepted == std::vector<int32_t>{1001, 1002, 2003, 4444}));
        SPEC_CHECK((kept == std::vector<uint32_t>{0u, 1u, 2u, 7u}));
        verify_kv_compaction_invariants(tree, kept, n);
    }

    // Case 4: Full spine acceptance -> 6 tokens emitted (5 drafts + 1 bonus), kept = {0,1,2,3,4,5}
    {
        const uint32_t target_arg[8] = {1001u, 1002u, 1003u, 1004u, 1005u, 3333u, 5555u, 4444u};
        const uint32_t n = tree.accept_tree_greedy(target_arg, accepted, kept);
        SPEC_CHECK(n == 6u);
        SPEC_CHECK((accepted == std::vector<int32_t>{1001, 1002, 1003, 1004, 1005, 3333}));
        SPEC_CHECK((kept == std::vector<uint32_t>{0u, 1u, 2u, 3u, 4u, 5u}));
        verify_kv_compaction_invariants(tree, kept, n);
    }

    // 1d. Confidence pruning stops spine early and only attaches comb teeth to retained spine nodes
    {
        const float low_p1[5] = {0.80f, 0.70f, 0.20f, 0.90f, 0.90f}; // drops below min_token_conf=0.30 at pos=2
        SpecTree pruned = build_isotonic_comb_tree(root_tok, spine_toks, low_p1, 5u,
                                                   alt_toks, alt_p2, 8u, 0.30f, 0.0f, 2u);
        verify_tree_invariants(pruned);
        SPEC_CHECK(pruned.max_depth() == 2u);
        SPEC_CHECK(pruned.n_nodes == 5u); // 1 root + 2 spine + 2 comb teeth (pos 0 & pos 1)
    }

    std::printf("[PASS] SpecTree + Isotonic Comb Tree: parent/depth/ancestor_mask exact, isotonic teeth={pos1:0.255, pos2:0.170}, comb hit kept={0,1,6} & {0,1,2,7} OK\n");
}

// =============================================================================
// 2. PriceController: Low (0.30), Medium (0.65), High (0.90) & Latency Slope
// =============================================================================
void test_price_controller() {
    auto run_regime = [](double target_acc, uint32_t offered, uint32_t rounds) -> std::pair<PriceController, PriceBudget> {
        PriceController pc;
        // Deterministic Bresenham accumulator yielding exact mean acceptance rate = target_acc.
        double frac = 0.0;
        for (uint32_t r = 0u; r < rounds; ++r) {
            frac += target_acc * double(offered);
            const uint32_t acc = uint32_t(std::floor(frac + 1e-9));
            frac -= double(acc);
            pc.observe_round(offered, std::min(acc, offered), 0.0);
        }
        return {pc, pc.recommend()};
    };

    const auto [pc_low,  b_low]  = run_regime(0.30, 5u, 80u);
    const auto [pc_med,  b_med]  = run_regime(0.65, 5u, 80u);
    const auto [pc_high, b_high] = run_regime(0.90, 5u, 80u);

    // Check EMA convergence
    SPEC_CHECK(std::fabs(pc_low.acc_ema()  - 0.30f) < 0.05f);
    SPEC_CHECK(std::fabs(pc_med.acc_ema()  - 0.65f) < 0.05f);
    SPEC_CHECK(std::fabs(pc_high.acc_ema() - 0.90f) < 0.05f);

    // Check smooth adaptation across all three regimes
    SPEC_CHECK(b_low.max_depth <= 2u && b_low.max_comb_branches == 0u);
    SPEC_CHECK(b_med.max_depth >= 3u && b_med.max_depth <= 4u &&
               b_med.max_comb_branches >= 1u && b_med.max_comb_branches <= 2u);
    SPEC_CHECK(b_high.max_depth == 5u && b_high.max_comb_branches == 2u);

    // Strict monotonicity across regimes
    SPEC_CHECK(b_low.max_depth < b_med.max_depth && b_med.max_depth < b_high.max_depth);
    SPEC_CHECK(b_low.max_comb_branches < b_med.max_comb_branches &&
               b_med.max_comb_branches <= b_high.max_comb_branches);
    SPEC_CHECK(b_low.min_token_conf > b_med.min_token_conf &&
               b_med.min_token_conf > b_high.min_token_conf);
    SPEC_CHECK(b_low.min_cum_conf > b_med.min_cum_conf &&
               b_med.min_cum_conf > b_high.min_cum_conf);

    // Total nodes always fit within SpecTree::kMaxNodes (8)
    SPEC_CHECK(1u + b_low.max_depth  + b_low.max_comb_branches  <= SpecTree::kMaxNodes);
    SPEC_CHECK(1u + b_med.max_depth  + b_med.max_comb_branches  <= SpecTree::kMaxNodes);
    SPEC_CHECK(1u + b_high.max_depth + b_high.max_comb_branches <= SpecTree::kMaxNodes);

    // Verify online verify-latency slope estimation & latency-aware budget tightening
    PriceController pc_lat;
    for (uint32_t r = 0u; r < 60u; ++r) {
        const uint32_t off = (r % 2u == 0u) ? 2u : 6u;
        const uint32_t acc = (r % 2u == 0u) ? 1u : 4u; // ~0.65 acceptance
        // Synthetic steep slope: 10.0 ms base + 2.5 ms per extra draft node (cost_ratio = 0.25)
        const double ms = 10.0 + 2.5 * double(off);
        pc_lat.observe_round(off, acc, ms);
    }
    SPEC_CHECK(std::fabs(pc_lat.ms_per_extra_tok() - 2.5) < 0.25);
    SPEC_CHECK(std::fabs(pc_lat.base_verify_ms() - 10.0) < 1.0);
    const PriceBudget b_lat = pc_lat.recommend();
    SPEC_CHECK(b_lat.min_token_conf > b_med.min_token_conf);
    SPEC_CHECK(b_lat.max_depth <= b_med.max_depth);

    std::printf("[PASS] PriceController: low(0.30)->{d=%u,c=%u,tok=%.2f,cum=%.2f} | "
                "med(0.65)->{d=%u,c=%u,tok=%.2f,cum=%.2f} | "
                "high(0.90)->{d=%u,c=%u,tok=%.2f,cum=%.2f} | slope=%.2f ms/tok\n",
                b_low.max_depth, b_low.max_comb_branches, b_low.min_token_conf, b_low.min_cum_conf,
                b_med.max_depth, b_med.max_comb_branches, b_med.min_token_conf, b_med.min_cum_conf,
                b_high.max_depth, b_high.max_comb_branches, b_high.min_token_conf, b_high.min_cum_conf,
                pc_lat.ms_per_extra_tok());
}

// =============================================================================
// 3. TopKLogits64: e^-7 Mass Coverage (>99.9%), Filters & Zen 5 Latency (<0.25 ms)
// =============================================================================
void test_topk_logits64() {
    SPEC_CHECK(TopKLogits64::kMaxK == 64u);
    SPEC_CHECK(TopKLogits64::kLogCutoff == -7.0f);
    SPEC_CHECK(sizeof(TopKLogits64::ids) + sizeof(TopKLogits64::probs) == 512u);

    constexpr uint32_t V = 129280u;
    std::mt19937 rng(20270303u);
    std::normal_distribution<float> bg_dist(0.0f, 1.5f);

    // Build realistic Zipf/softmax LLM logit vector over V = 129,280 in FP32 & BF16:
    //   - Background vocabulary noise ~ N(0, 1.6^2) across 129,260 implausible tokens
    //   - 20 Zipf-ranked plausible next-token candidates (22.0 - 2.0 * ln(r + 1)) scattered across V
    std::vector<float> logits_f32(V);
    for (uint32_t i = 0u; i < V; ++i) {
        logits_f32[i] = bg_dist(rng);
    }
    const uint32_t n_zipf = 20u;
    std::vector<uint32_t> hot_ids;
    hot_ids.reserve(n_zipf);
    for (uint32_t r = 0u; r < n_zipf; ++r) {
        const uint32_t id = (r * 4517u + 137u) % V;
        hot_ids.push_back(id);
        logits_f32[id] = 22.0f - 2.0f * std::log(float(r + 1u));
    }

    std::vector<uint16_t> logits_bf16(V);
    f32_to_bf16_avx512(logits_f32.data(), logits_bf16.data(), V);

    // Compute exact double-precision reference softmax over the BF16-quantized logits.
    double ref_max = -1e300;
    uint32_t ref_argmax = 0u;
    for (uint32_t i = 0u; i < V; ++i) {
        const double v = double(bf16_to_f32_scalar(logits_bf16[i]));
        if (v > ref_max) {
            ref_max = v;
            ref_argmax = i;
        }
    }
    double ref_z = 0.0;
    for (uint32_t i = 0u; i < V; ++i) {
        ref_z += std::exp(double(bf16_to_f32_scalar(logits_bf16[i])) - ref_max);
    }
    const double ref_log_z = ref_max + std::log(ref_z);

    // 3a. Standard e^-7 extraction from BF16 (T = 1.0, top_p = 1.0, top_k = 0, min_p = 0.0)
    TopKLogits64 top = extract_top64_from_bf16(logits_bf16.data(), V, 1.0f, 1.0f, 0u, 0.0f);
    SPEC_CHECK(top.count >= 16u && top.count <= TopKLogits64::kMaxK);
    SPEC_CHECK(top.ids[0] == ref_argmax);
    SPEC_CHECK(std::fabs(double(top.log_z) - ref_log_z) < 1e-4);

    // Verify captured probability mass > 99.9% and matches exact reference!
    double exact_captured = 0.0;
    double prob_sum = 0.0;
    for (uint32_t j = 0u; j < top.count; ++j) {
        const double w = std::exp(double(bf16_to_f32_scalar(logits_bf16[top.ids[j]])) - ref_max);
        exact_captured += w / ref_z;
        prob_sum += double(top.probs[j]);
        if (j > 0u) SPEC_CHECK(top.probs[j - 1u] >= top.probs[j]);
        SPEC_CHECK(top.prob_of(top.ids[j]) == top.probs[j]);
    }
    const double reported_captured = 1.0 - double(top.residual_mass);
    SPEC_CHECK(exact_captured > 0.999);
    SPEC_CHECK(reported_captured > 0.999);
    SPEC_CHECK(std::fabs(reported_captured - exact_captured) < 1e-4);
    SPEC_CHECK(std::fabs(prob_sum - 1.0) < 1e-5);
    SPEC_CHECK(top.prob_of(V + 7u) == 0.0f); // Out-of-support lookup returns 0.0f

    // Also verify FP32 overload produces matching results on BF16-widened FP32 input.
    std::vector<float> widened_f32(V);
    bf16_to_f32_avx512(logits_bf16.data(), widened_f32.data(), V);
    TopKLogits64 top_f32 = extract_top64_from_f32(widened_f32.data(), V, 1.0f, 1.0f, 0u, 0.0f);
    SPEC_CHECK(top_f32.count == top.count);
    for (uint32_t j = 0u; j < top.count; ++j) {
        SPEC_CHECK(top_f32.ids[j] == top.ids[j]);
        SPEC_CHECK(std::fabs(top_f32.probs[j] - top.probs[j]) < 1e-6f);
    }

    // 3b. Verify greedy, top_k, min_p, top_p, temperature scaling, from_dense_probs, and flat-vocab Top-64 fallback
    {
        TopKLogits64 greedy = extract_top64_from_bf16(logits_bf16.data(), V, 0.0f, 1.0f, 0u, 0.0f);
        SPEC_CHECK(greedy.count == 1u && greedy.ids[0] == ref_argmax && greedy.probs[0] == 1.0f);

        TopKLogits64 tk = extract_top64_from_bf16(logits_bf16.data(), V, 1.0f, 1.0f, 5u, 0.0f);
        SPEC_CHECK(tk.count == 5u);
        double tk_sum = 0.0;
        for (uint32_t j = 0u; j < 5u; ++j) {
            SPEC_CHECK(tk.ids[j] == top.ids[j]);
            tk_sum += double(tk.probs[j]);
        }
        SPEC_CHECK(std::fabs(tk_sum - 1.0) < 1e-5);

        TopKLogits64 mp = extract_top64_from_bf16(logits_bf16.data(), V, 1.0f, 1.0f, 0u, 0.05f);
        SPEC_CHECK(mp.count >= 1u && mp.count < top.count);
        for (uint32_t j = 0u; j < mp.count; ++j) {
            SPEC_CHECK(mp.probs[j] >= 0.05f * mp.probs[0] - 1e-5f);
        }

        TopKLogits64 tp = extract_top64_from_bf16(logits_bf16.data(), V, 1.0f, 0.80f, 0u, 0.0f);
        SPEC_CHECK(tp.count >= 1u && tp.count <= top.count);
        double tp_sum = 0.0;
        for (uint32_t j = 0u; j < tp.count; ++j) tp_sum += double(tp.probs[j]);
        SPEC_CHECK(std::fabs(tp_sum - 1.0) < 1e-5);

        // Temperature T = 0.6 sharpens distribution (cutoff at max - 7.0*0.6 = 17.8 -> top-8 Zipf tokens)
        TopKLogits64 sharp = extract_top64_from_bf16(logits_bf16.data(), V, 0.6f, 1.0f, 0u, 0.0f);
        SPEC_CHECK(sharp.count >= 6u && sharp.count < top.count);
        SPEC_CHECK(sharp.probs[0] > top.probs[0]);
        SPEC_CHECK(1.0f - sharp.residual_mass > 0.997f);

        // from_dense_probs round-trip check
        const float small_p[4] = {0.10f, 0.50f, 0.30f, 0.10f};
        TopKLogits64 from_p;
        from_p.from_dense_probs(small_p, 4u);
        SPEC_CHECK(from_p.count == 4u && from_p.ids[0] == 1u && from_p.ids[1] == 2u);
        SPEC_CHECK(std::fabs(from_p.prob_of(1u) - 0.50f) < 1e-6f);
        SPEC_CHECK(std::fabs(from_p.prob_of(2u) - 0.30f) < 1e-6f);

        // Flat uniform 129,280-token fallback: must return exact top-64 lowest IDs [0..63] with prob 1/64
        std::vector<uint16_t> flat_bf16(V, f32_to_bf16_scalar(1.0f));
        TopKLogits64 flat_top = extract_top64_from_bf16(flat_bf16.data(), V, 1.0f, 1.0f, 0u, 0.0f);
        SPEC_CHECK(flat_top.count == TopKLogits64::kMaxK);
        for (uint32_t j = 0u; j < TopKLogits64::kMaxK; ++j) {
            SPEC_CHECK(flat_top.ids[j] == j);
            SPEC_CHECK(std::fabs(flat_top.probs[j] - (1.0f / 64.0f)) < 1e-5f);
        }
    }

    // 3c. Microbenchmark BF16 extraction latency on V = 129,280 (target < 0.25 ms on Zen 5!)
    TopKLogits64 bench_out;
    bench_out.extract_top64_from_bf16(logits_bf16.data(), V, 1.0f, 1.0f, 0u, 0.0f); // warm cache
    volatile uint64_t sink = 0ull;
    constexpr int kReps = 1000;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kReps; ++r) {
        bench_out.extract_top64_from_bf16(logits_bf16.data(), V, 1.0f, 0.95f, 0u, 0.0f);
        sink += bench_out.ids[r & 3];
    }
    const double ms_per_call = elapsed_ms(t0) / double(kReps);
    (void)sink;

    SPEC_CHECK(ms_per_call < 0.25);
    std::printf("[PASS] TopKLogits64 (V=%u BF16, 512B payload): count=%u, captured=%.4f%% (>99.9%%), log_z_err=%.2e | latency=%.4f ms (%.1f us, <0.25 ms)\n",
                V, top.count, exact_captured * 100.0,
                std::fabs(double(top.log_z) - ref_log_z),
                ms_per_call, ms_per_call * 1000.0);
}

// =============================================================================
// 4. Statistical Chi-Squared Parity Proof (N = 200,000 trials, V = 16, df = 15)
//    Critical value for df = 15 at p = 0.01 is 30.58; require TVD < 0.005 & chi2 < 30.58!
// =============================================================================
struct ParityMetrics {
    double tvd      = 0.0;
    double chi2     = 0.0;
    double acc_rate = 0.0;
};

ParityMetrics compute_parity(const uint64_t *counts, const double *exact_p, uint32_t V, uint64_t N) {
    ParityMetrics m;
    const double dn = double(N);
    for (uint32_t k = 0u; k < V; ++k) {
        const double obs_p = double(counts[k]) / dn;
        m.tvd += 0.5 * std::fabs(obs_p - exact_p[k]);
        const double exp_c = dn * exact_p[k];
        const double diff  = double(counts[k]) - exp_c;
        m.chi2 += (diff * diff) / exp_c;
    }
    return m;
}

void softmax_exact(const float *logits, uint32_t V, float temp, double *probs_f64, float *probs_f32) {
    double mx = -1e300;
    const double inv_t = 1.0 / double(temp);
    for (uint32_t k = 0u; k < V; ++k) {
        const double s = double(logits[k]) * inv_t;
        if (s > mx) mx = s;
    }
    double z = 0.0;
    for (uint32_t k = 0u; k < V; ++k) {
        probs_f64[k] = std::exp(double(logits[k]) * inv_t - mx);
        z += probs_f64[k];
    }
    for (uint32_t k = 0u; k < V; ++k) {
        probs_f64[k] /= z;
        probs_f32[k] = float(probs_f64[k]);
    }
}

void run_distribution_parity_suite(const char *dist_name,
                                   const float *target_logits,
                                   const float *draft_logits,
                                   float temperature,
                                   uint64_t base_seed) {
    constexpr uint32_t V = 16u;
    constexpr uint64_t N = 200000ull;
    constexpr double   kChi2CritP01 = 30.58; // Pearson chi-square critical value, df = 15, alpha = 0.01
    constexpr double   kMaxTvd      = 0.005;

    double p_exact[V]{}, q_exact[V]{};
    float  p_f32[V]{},   q_f32[V]{};
    softmax_exact(target_logits, V, temperature, p_exact, p_f32);
    softmax_exact(draft_logits,  V, temperature, q_exact, q_f32);

    // Ensure every bin has substantial expected count (>= 1,000) and drafter is genuinely mismatched!
    double tvd_pq = 0.0;
    for (uint32_t k = 0u; k < V; ++k) {
        SPEC_CHECK(p_exact[k] >= 0.005);
        tvd_pq += 0.5 * std::fabs(p_exact[k] - q_exact[k]);
    }
    SPEC_CHECK(tvd_pq > 0.20); // Deliberately noisy / mismatched drafter

    TopKLogits64 p_top = extract_top64_from_f32(target_logits, V, temperature, 1.0f, 0u, 0.0f);
    TopKLogits64 q_top = extract_top64_from_f32(draft_logits,  V, temperature, 1.0f, 0u, 0.0f);
    SPEC_CHECK(p_top.count == V && p_top.residual_mass < 1e-6f);
    SPEC_CHECK(q_top.count == V && q_top.residual_mass < 1e-6f);

    // -------------------------------------------------------------------------
    // (A) Non-speculative exact target baseline
    // -------------------------------------------------------------------------
    uint64_t cnt_base[V]{};
    {
        uint64_t rng = base_seed ^ 0x1111111111111111ull;
        for (uint64_t n = 0u; n < N; ++n) {
            const uint32_t tok = LeviathanVerifier::sample_dense(p_f32, V, rng);
            ++cnt_base[tok];
        }
    }
    const ParityMetrics m_base = compute_parity(cnt_base, p_exact, V, N);
    SPEC_CHECK(m_base.tvd < kMaxTvd);
    SPEC_CHECK(m_base.chi2 < kChi2CritP01);

    // -------------------------------------------------------------------------
    // (B) LeviathanVerifier (dense chain, n_draft = 4) with mismatched drafter q
    // -------------------------------------------------------------------------
    uint64_t cnt_lev_dense[V]{};
    uint64_t lev_dense_step0_acc = 0u, lev_dense_total_acc = 0u;
    {
        constexpr uint32_t kDraft = 4u;
        const float *p_chain[kDraft + 1u] = {p_f32, p_f32, p_f32, p_f32, p_f32};
        const float *q_chain[kDraft]      = {q_f32, q_f32, q_f32, q_f32};
        uint64_t rng_draft = base_seed ^ 0x2222222222222222ull;
        uint64_t rng_ver   = base_seed ^ 0x3333333333333333ull;
        uint32_t d_toks[kDraft]{};

        for (uint64_t n = 0u; n < N; ++n) {
            for (uint32_t i = 0u; i < kDraft; ++i) {
                d_toks[i] = LeviathanVerifier::sample_dense(q_f32, V, rng_draft);
            }
            const auto res = LeviathanVerifier::verify_chain_dense(p_chain, q_chain, V, d_toks, kDraft, rng_ver);
            SPEC_CHECK(res.n_emitted == res.n_accepted_drafts + 1u);
            SPEC_CHECK(res.n_emitted >= 1u && res.n_emitted <= kDraft + 1u);
            ++cnt_lev_dense[res.tokens[0]];
            if (res.n_accepted_drafts >= 1u) ++lev_dense_step0_acc;
            lev_dense_total_acc += res.n_accepted_drafts;
        }
    }
    ParityMetrics m_lev_dense = compute_parity(cnt_lev_dense, p_exact, V, N);
    m_lev_dense.acc_rate = double(lev_dense_step0_acc) / double(N);
    // Theoretical Leviathan step-0 acceptance rate equals 1 - TVD(p, q) exactly!
    SPEC_CHECK(std::fabs(m_lev_dense.acc_rate - (1.0 - tvd_pq)) < 0.01);
    SPEC_CHECK(lev_dense_total_acc > N);
    SPEC_CHECK(m_lev_dense.tvd < kMaxTvd);
    SPEC_CHECK(m_lev_dense.chi2 < kChi2CritP01);

    // -------------------------------------------------------------------------
    // (C) LeviathanVerifier (TopKLogits64 chain, n_draft = 4) with mismatched drafter q
    // -------------------------------------------------------------------------
    uint64_t cnt_lev_top64[V]{};
    uint64_t lev_top_step0_acc = 0u;
    {
        constexpr uint32_t kDraft = 4u;
        const TopKLogits64 p_chain[kDraft + 1u] = {p_top, p_top, p_top, p_top, p_top};
        const TopKLogits64 q_chain[kDraft]      = {q_top, q_top, q_top, q_top};
        uint64_t rng_draft = base_seed ^ 0x4444444444444444ull;
        uint64_t rng_ver   = base_seed ^ 0x5555555555555555ull;
        uint32_t d_toks[kDraft]{};

        for (uint64_t n = 0u; n < N; ++n) {
            for (uint32_t i = 0u; i < kDraft; ++i) {
                d_toks[i] = q_top.sample(rng_draft);
            }
            const auto res = LeviathanVerifier::verify_chain_top64(p_chain, q_chain, d_toks, kDraft, rng_ver);
            SPEC_CHECK(res.n_emitted == res.n_accepted_drafts + 1u);
            ++cnt_lev_top64[res.tokens[0]];
            if (res.n_accepted_drafts >= 1u) ++lev_top_step0_acc;
        }
    }
    ParityMetrics m_lev_top64 = compute_parity(cnt_lev_top64, p_exact, V, N);
    m_lev_top64.acc_rate = double(lev_top_step0_acc) / double(N);
    SPEC_CHECK(std::fabs(m_lev_top64.acc_rate - (1.0 - tvd_pq)) < 0.01);
    SPEC_CHECK(m_lev_top64.tvd < kMaxTvd);
    SPEC_CHECK(m_lev_top64.chi2 < kChi2CritP01);

    // -------------------------------------------------------------------------
    // (D) LeviathanVerifier::verify_tree_leviathan on a branching Comb Tree
    //     (D1: stochastic without-replacement comb tree; D2: deterministic top-1/top-2 comb tree)
    // -------------------------------------------------------------------------
    uint64_t cnt_lev_tree_stoch[V]{};
    uint64_t tree_stoch_comb_hits = 0u;
    {
        const TopKLogits64 target_nodes[5] = {p_top, p_top, p_top, p_top, p_top};
        const TopKLogits64 draft_nodes[5]  = {q_top, q_top, q_top, q_top, q_top};
        uint64_t rng_draft = base_seed ^ 0x6666666666666666ull;
        uint64_t rng_ver   = base_seed ^ 0x7777777777777777ull;

        for (uint64_t n = 0u; n < N; ++n) {
            // Sample 2 distinct children of root without replacement from q_top + 1 child of spine node 1.
            const uint32_t d1 = q_top.sample(rng_draft);
            uint32_t d2 = d1;
            while (d2 == d1) {
                d2 = q_top.sample(rng_draft); // Exact without-replacement draw from q_top \ {d1}!
            }
            const uint32_t d3 = q_top.sample(rng_draft);

            SpecTree tr;
            tr.add_node(0, -1, 1.0f);
            tr.add_node(int32_t(d1), 0, q_top.prob_of(d1)); // node 1: spine child
            tr.add_node(int32_t(d3), 1, q_top.prob_of(d3)); // node 2: depth-2 spine child
            tr.add_node(int32_t(d2), 0, q_top.prob_of(d2)); // node 3: comb tooth at root!

            const auto res = LeviathanVerifier::verify_tree_leviathan(tr, target_nodes, draft_nodes, rng_ver);
            SPEC_CHECK(res.n_emitted >= 1u && res.n_kept_nodes == res.n_emitted);
            SPEC_CHECK(res.kept_nodes[0] == 0u);
            if (res.n_kept_nodes >= 2u && res.kept_nodes[1] == 3u) {
                ++tree_stoch_comb_hits;
            }
            ++cnt_lev_tree_stoch[res.tokens[0]];
        }
    }
    const ParityMetrics m_lev_tree_stoch = compute_parity(cnt_lev_tree_stoch, p_exact, V, N);
    SPEC_CHECK(tree_stoch_comb_hits > 1000u);
    SPEC_CHECK(m_lev_tree_stoch.tvd < kMaxTvd);
    SPEC_CHECK(m_lev_tree_stoch.chi2 < kChi2CritP01);

    uint64_t cnt_lev_tree_det[V]{};
    uint64_t tree_det_comb_hits = 0u;
    {
        // Deterministic comb tree using drafter's fixed top-1 (q_top.ids[0]) and top-2 (q_top.ids[1]).
        const int32_t sp_toks[2] = {int32_t(q_top.ids[0]), int32_t(q_top.ids[0])};
        const float   sp_p1[2]   = {q_top.probs[0], q_top.probs[0]};
        const int32_t al_toks[2] = {int32_t(q_top.ids[1]), int32_t(q_top.ids[1])};
        const float   al_p2[2]   = {q_top.probs[1], q_top.probs[1]};
        SpecTree det_tree = build_isotonic_comb_tree(0, sp_toks, sp_p1, 2u, al_toks, al_p2, 8u, 0.0f, 0.0f, 2u);
        const TopKLogits64 target_nodes[8] = {p_top, p_top, p_top, p_top, p_top, p_top, p_top, p_top};
        uint64_t rng_ver = base_seed ^ 0x8888888888888888ull;

        for (uint64_t n = 0u; n < N; ++n) {
            const auto res = LeviathanVerifier::verify_tree_leviathan(det_tree, target_nodes, nullptr, rng_ver);
            SPEC_CHECK(res.n_emitted >= 1u && res.n_kept_nodes == res.n_emitted);
            if (res.n_kept_nodes >= 2u && res.kept_nodes[1] == 3u) {
                ++tree_det_comb_hits;
            }
            ++cnt_lev_tree_det[res.tokens[0]];
        }
    }
    const ParityMetrics m_lev_tree_det = compute_parity(cnt_lev_tree_det, p_exact, V, N);
    SPEC_CHECK(tree_det_comb_hits > 1000u);
    SPEC_CHECK(m_lev_tree_det.tvd < kMaxTvd);
    SPEC_CHECK(m_lev_tree_det.chi2 < kChi2CritP01);

    // -------------------------------------------------------------------------
    // (E) GumbelMaxVerifier: Shared-Gumbel-Max coupled chain & tree verification
    //     Verify BOTH exact bit-identity with non-speculative target Gumbel-Max AND chi2 parity!
    // -------------------------------------------------------------------------
    uint64_t cnt_gumbel_chain[V]{};
    uint64_t gumbel_step0_acc = 0u;
    uint64_t gumbel_tree_comb_hits = 0u;
    {
        constexpr uint32_t kDraft = 4u;
        const float *t_chain[kDraft + 1u] = {target_logits, target_logits, target_logits, target_logits, target_logits};
        const uint64_t seed = base_seed ^ 0x9999999999999999ull;
        uint32_t d_toks[kDraft]{};

        // Also build a fixed comb tree from drafter's top-2 tokens to test coupled tree Gumbel verification.
        const int32_t sp_toks[2] = {int32_t(q_top.ids[0]), int32_t(q_top.ids[0])};
        const float   sp_p1[2]   = {q_top.probs[0], q_top.probs[0]};
        const int32_t al_toks[2] = {int32_t(q_top.ids[1]), int32_t(q_top.ids[1])};
        const float   al_p2[2]   = {q_top.probs[1], q_top.probs[1]};
        SpecTree comb_tree = build_isotonic_comb_tree(0, sp_toks, sp_p1, 2u, al_toks, al_p2, 8u, 0.0f, 0.0f, 2u);
        const float *t_tree[8] = {target_logits, target_logits, target_logits, target_logits,
                                  target_logits, target_logits, target_logits, target_logits};

        for (uint64_t n = 0u; n < N; ++n) {
            const uint64_t base_pos = n * (kDraft + 1u);
            for (uint32_t i = 0u; i < kDraft; ++i) {
                d_toks[i] = GumbelMaxVerifier::sample_gumbel_max(draft_logits, V, temperature, seed, base_pos + i);
            }
            const auto res = GumbelMaxVerifier::verify_chain_gumbel(t_chain, V, temperature,
                                                                    d_toks, kDraft, seed, base_pos);
            const uint32_t direct_t0 = GumbelMaxVerifier::sample_gumbel_max(target_logits, V, temperature, seed, base_pos);
            // Coupled Gumbel verification must match non-speculative target Gumbel-Max BIT-FOR-BIT!
            SPEC_CHECK(res.tokens[0] == direct_t0);
            SPEC_CHECK(res.n_emitted == res.n_accepted_drafts + 1u);
            ++cnt_gumbel_chain[res.tokens[0]];
            if (res.n_accepted_drafts >= 1u) ++gumbel_step0_acc;

            // On first 10,000 trials, also cross-check verify_tree_gumbel bit-identity & comb hits!
            if (n < 10000u) {
                const auto tres = GumbelMaxVerifier::verify_tree_gumbel(comb_tree, t_tree, V, temperature, seed, base_pos);
                SPEC_CHECK(tres.tokens[0] == direct_t0);
                SPEC_CHECK(tres.n_kept_nodes == tres.n_emitted);
                if (tres.n_kept_nodes >= 2u && tres.kept_nodes[1] == 3u) {
                    ++gumbel_tree_comb_hits;
                }
            }
        }
        // Self-coupling sanity check: identical draft==target yields 100% acceptance!
        uint32_t exact_d[kDraft]{};
        for (uint32_t i = 0u; i < kDraft; ++i) {
            exact_d[i] = GumbelMaxVerifier::sample_gumbel_max(target_logits, V, temperature, seed, 9999999ull + i);
        }
        const auto perfect = GumbelMaxVerifier::verify_chain_gumbel(t_chain, V, temperature,
                                                                    exact_d, kDraft, seed, 9999999ull);
        SPEC_CHECK(perfect.n_accepted_drafts == kDraft && perfect.n_emitted == kDraft + 1u);

        // Verify Top64 & BF16 Gumbel overloads + dense-flat & vector-tree Leviathan overloads match exact behavior
        uint16_t t_bf16[V]{};
        f32_to_bf16_avx512(target_logits, t_bf16, V);
        float t_bf16_f32[V]{};
        bf16_to_f32_avx512(t_bf16, t_bf16_f32, V);
        SPEC_CHECK(GumbelMaxVerifier::sample_gumbel_max_bf16(t_bf16, V, temperature, seed, 12345ull) ==
                   GumbelMaxVerifier::sample_gumbel_max(t_bf16_f32, V, temperature, seed, 12345ull));

        const TopKLogits64 t_top_chain[kDraft + 1u] = {p_top, p_top, p_top, p_top, p_top};
        uint32_t top_d[kDraft]{};
        for (uint32_t i = 0u; i < kDraft; ++i) {
            top_d[i] = GumbelMaxVerifier::sample_gumbel_max_top64(p_top, seed, 777777ull + i);
        }
        const auto gtop_res = GumbelMaxVerifier::verify_chain_gumbel_top64(t_top_chain, top_d, kDraft, seed, 777777ull);
        SPEC_CHECK(gtop_res.n_accepted_drafts == kDraft && gtop_res.n_emitted == kDraft + 1u);

        const TopKLogits64 t_top_tree[8] = {p_top, p_top, p_top, p_top, p_top, p_top, p_top, p_top};
        const auto gtree_top = GumbelMaxVerifier::verify_tree_gumbel_top64(comb_tree, t_top_tree, seed, 777777ull);
        SPEC_CHECK(gtree_top.n_emitted >= 1u && gtree_top.tokens[0] == top_d[0]);

        std::vector<float> p_flat((kDraft + 1u) * V), q_flat(kDraft * V);
        for (uint32_t i = 0u; i <= kDraft; ++i) std::memcpy(p_flat.data() + i * V, p_f32, V * sizeof(float));
        for (uint32_t i = 0u; i < kDraft; ++i)  std::memcpy(q_flat.data() + i * V, q_f32, V * sizeof(float));
        uint64_t rng_flat = base_seed ^ 0xABCDEF0123456789ull;
        const auto flat_res = LeviathanVerifier::verify_chain_dense_flat(p_flat.data(), q_flat.data(), V, top_d, kDraft, rng_flat);
        SPEC_CHECK(flat_res.n_emitted == flat_res.n_accepted_drafts + 1u);

        std::vector<int32_t> vec_toks;
        std::vector<uint32_t> vec_kept;
        const uint32_t vec_n = LeviathanVerifier::verify_tree_leviathan(comb_tree, t_top_tree, nullptr, rng_flat, vec_toks, vec_kept);
        SPEC_CHECK(vec_n == vec_toks.size() && vec_n == vec_kept.size() && vec_kept[0] == 0u);
    }
    ParityMetrics m_gumbel = compute_parity(cnt_gumbel_chain, p_exact, V, N);
    m_gumbel.acc_rate = double(gumbel_step0_acc) / double(N);
    // Shared-Gumbel coupling achieves near-optimal single-step acceptance (> 50% even under heavy drift).
    SPEC_CHECK(m_gumbel.acc_rate > 0.50);
    SPEC_CHECK(gumbel_tree_comb_hits > 100u);
    SPEC_CHECK(m_gumbel.tvd < kMaxTvd);
    SPEC_CHECK(m_gumbel.chi2 < kChi2CritP01);

    std::printf("[PASS] Chi2 Parity [%s] (N=%llu, V=%u, df=15, crit=%.2f, draft_TVD=%.3f):\n"
                "       Baseline Target   : TVD=%.5f, chi2=%6.2f\n"
                "       Leviathan Dense   : TVD=%.5f, chi2=%6.2f (acc=%.1f%%)\n"
                "       Leviathan Top64   : TVD=%.5f, chi2=%6.2f (acc=%.1f%%)\n"
                "       Leviathan Tree(S) : TVD=%.5f, chi2=%6.2f (comb_hits=%llu)\n"
                "       Leviathan Tree(D) : TVD=%.5f, chi2=%6.2f (comb_hits=%llu)\n"
                "       GumbelMax Coupled : TVD=%.5f, chi2=%6.2f (acc=%.1f%%, 100%% bit-exact coupling)\n",
                dist_name, static_cast<unsigned long long>(N), V, kChi2CritP01, tvd_pq,
                m_base.tvd, m_base.chi2,
                m_lev_dense.tvd, m_lev_dense.chi2, m_lev_dense.acc_rate * 100.0,
                m_lev_top64.tvd, m_lev_top64.chi2, m_lev_top64.acc_rate * 100.0,
                m_lev_tree_stoch.tvd, m_lev_tree_stoch.chi2, static_cast<unsigned long long>(tree_stoch_comb_hits),
                m_lev_tree_det.tvd, m_lev_tree_det.chi2, static_cast<unsigned long long>(tree_det_comb_hits),
                m_gumbel.tvd, m_gumbel.chi2, m_gumbel.acc_rate * 100.0);
}

void test_chi2_lossless_parity() {
    // Distribution 1: Skewed Zipf-like logits over V = 16 (T = 0.85) with heavily perturbed drafter
    const float skewed_target[16] = {
        3.60f, 2.95f, 2.40f, 2.05f, 1.75f, 1.50f, 1.30f, 1.15f,
        1.00f, 0.88f, 0.78f, 0.70f, 0.63f, 0.56f, 0.50f, 0.45f
    };
    const float skewed_draft[16] = {
        2.50f, 3.35f, 1.80f, 2.65f, 1.20f, 1.95f, 0.85f, 1.65f,
        1.45f, 0.50f, 1.25f, 0.35f, 1.10f, 0.25f, 0.95f, 0.15f
    };
    run_distribution_parity_suite("Skewed", skewed_target, skewed_draft, 0.85f, 0x20270101A5A5A5A5ull);

    // Distribution 2: Bimodal logits over V = 16 (peaks at tokens 3 and 11, T = 1.0) with shifted drafter
    const float bimodal_target[16] = {
        0.55f, 0.85f, 1.45f, 3.25f, 1.60f, 0.90f, 0.60f, 0.50f,
        0.65f, 1.10f, 1.85f, 3.10f, 1.50f, 0.95f, 0.70f, 0.48f
    };
    const float bimodal_draft[16] = {
        1.15f, 0.45f, 2.30f, 2.25f, 2.10f, 1.45f, 0.30f, 1.05f,
        0.95f, 1.75f, 2.65f, 2.05f, 1.95f, 0.50f, 1.20f, 0.80f
    };
    run_distribution_parity_suite("Bimodal", bimodal_target, bimodal_draft, 1.0f, 0x202701015A5A5A5Aull);
}

} // namespace

int main() {
    if (omp_get_max_threads() > 8) omp_set_num_threads(8);

    std::printf("=== ModuQB2 M3.3 Universal Speculative Engine Unit Tests & Microbenchmarks (threads=%d) ===\n",
                omp_get_max_threads());

    test_spec_tree_and_comb();
    test_price_controller();
    test_topk_logits64();
    test_chi2_lossless_parity();

    std::printf("=== ALL SPECULATIVE ENGINE TESTS PASSED ===\n");
    return 0;
}
