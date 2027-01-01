// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Isotonic Comb Speculative Verification Tree (SpecTree)
// and PRICE Adaptive Speculation Budget Controller (PriceController).
#pragma once

#include "spec_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace moduqb2 {

// =============================================================================
// 1. SpecTree: Fixed-Capacity Verification Tree (<= 8 Nodes, O(1) Causal Mask)
// =============================================================================
struct SpecTree {
    static constexpr uint32_t kMaxNodes = 8u;

    uint32_t n_nodes = 0u;
    int32_t  tokens[kMaxNodes]{};
    int8_t   parent[kMaxNodes]{};        // -1 for root node 0
    uint8_t  depth[kMaxNodes]{};         // 0 for root node 0
    uint32_t ancestor_mask[kMaxNodes]{}; // bit j set iff node j is an ancestor of or equal to node i
    float    draft_prob[kMaxNodes]{};    // conditional draft probability P(tok_i | path to parent)
    float    cum_prob[kMaxNodes]{};      // joint path probability from root to node i

    SpecTree() noexcept { clear(); }

    void clear() noexcept {
        n_nodes = 0u;
        for (uint32_t i = 0u; i < kMaxNodes; ++i) {
            tokens[i]        = 0;
            parent[i]        = -1;
            depth[i]         = 0u;
            ancestor_mask[i] = 0u;
            draft_prob[i]    = 0.0f;
            cum_prob[i]      = 0.0f;
        }
    }

    // Appends a node to the tree, automatically maintaining depth, ancestor_mask, and cum_prob.
    // Root node (index 0) forces parent = -1, depth = 0, ancestor_mask = 1u.
    // Returns the new node index in [0, kMaxNodes), or -1 on overflow / invalid parent.
    int32_t add_node(int32_t tok, int8_t parent_idx, float prob) noexcept {
        if (n_nodes >= kMaxNodes) {
            return -1;
        }
        const float p = std::isfinite(prob) ? std::clamp(prob, 0.0f, 1.0f) : 0.0f;
        const uint32_t idx = n_nodes;

        if (idx == 0u) {
            if (parent_idx != -1) {
                return -1;
            }
            tokens[0]        = tok;
            parent[0]        = -1;
            depth[0]         = 0u;
            ancestor_mask[0] = 1u;
            draft_prob[0]    = p;
            cum_prob[0]      = p;
            n_nodes          = 1u;
            return 0;
        }

        if (parent_idx < 0 || uint32_t(parent_idx) >= idx) {
            return -1;
        }
        const uint32_t p_idx = uint32_t(parent_idx);
        tokens[idx]        = tok;
        parent[idx]        = parent_idx;
        depth[idx]         = uint8_t(depth[p_idx] + 1u);
        ancestor_mask[idx] = ancestor_mask[p_idx] | (1u << idx);
        draft_prob[idx]    = p;
        cum_prob[idx]      = cum_prob[p_idx] * p;
        n_nodes            = idx + 1u;
        return int32_t(idx);
    }

    // O(1) causal tree attention mask query: true iff query_node may attend to key_node.
    constexpr bool can_attend(uint32_t query_node, uint32_t key_node) const noexcept {
        return (query_node < n_nodes) && (key_node < n_nodes) &&
               (((ancestor_mask[query_node] >> key_node) & 1u) != 0u);
    }

    // Maximum depth present in the tree (0 when only root is present).
    uint32_t max_depth() const noexcept {
        uint32_t md = 0u;
        for (uint32_t i = 0u; i < n_nodes; ++i) {
            if (depth[i] > md) md = depth[i];
        }
        return md;
    }

    // Collects all direct children indices of node `u` in ascending index order; returns child count.
    uint32_t children_of(uint32_t u, uint32_t *out_children) const noexcept {
        uint32_t cnt = 0u;
        if (u >= n_nodes) return 0u;
        for (uint32_t v = 1u; v < n_nodes; ++v) {
            if (parent[v] == int8_t(u)) {
                out_children[cnt++] = v;
            }
        }
        return cnt;
    }

    // Builds an Isotonic Comb Tree rooted at `root_token`:
    //   1. Extends the main spine along `spine_tokens[0..k-1]` while
    //      `p1[pos] >= min_token_conf` and `cum_prob >= min_cum_conf` and `n_nodes < cap`.
    //   2. Ranks rank-2 alternate comb teeth (`alt_tok[pos], p2[pos]`) across built spine
    //      positions by isotonic expected token gain `parent_cum_prob * p2[pos]` (descending),
    //      and attaches up to `max_comb_branches` teeth while `n_nodes < cap`.
    // Returns final `n_nodes` (>= 1).
    uint32_t build_isotonic_comb_tree(int32_t root_token,
                                      const int32_t *spine_tokens,
                                      const float *p1,
                                      uint32_t k,
                                      const int32_t *alt_tok = nullptr,
                                      const float *p2 = nullptr,
                                      uint32_t max_nodes = kMaxNodes,
                                      float min_token_conf = 0.25f,
                                      float min_cum_conf = 0.0f,
                                      uint32_t max_comb_branches = 2u) noexcept {
        clear();
        const uint32_t cap = std::clamp(max_nodes, 1u, kMaxNodes);
        add_node(root_token, -1, 1.0f);

        if (k == 0u || spine_tokens == nullptr || p1 == nullptr || cap == 1u) {
            return n_nodes;
        }

        // Step 1: Grow spine while per-token and cumulative confidences meet thresholds.
        uint32_t spine_len = 0u;
        for (uint32_t pos = 0u; pos < k && n_nodes < cap; ++pos) {
            const float prob1 = std::isfinite(p1[pos]) ? std::clamp(p1[pos], 0.0f, 1.0f) : 0.0f;
            const uint32_t par = spine_len; // root=0 for pos=0, node 1 for pos=1, ...
            const float next_cum = cum_prob[par] * prob1;
            if (prob1 < min_token_conf || next_cum < min_cum_conf) {
                break;
            }
            if (add_node(spine_tokens[pos], int8_t(par), prob1) < 0) {
                break;
            }
            ++spine_len;
        }

        // Step 2: Rank candidate comb teeth by isotonic expected-token-gain `parent_cum_prob * p2[pos]`.
        if (alt_tok == nullptr || p2 == nullptr || max_comb_branches == 0u ||
            spine_len == 0u || n_nodes >= cap) {
            return n_nodes;
        }

        struct ToothCand {
            uint32_t pos;
            int32_t  tok;
            float    prob2;
            float    gain;
        };

        ToothCand cands[kMaxNodes];
        uint32_t n_cands = 0u;
        for (uint32_t pos = 0u; pos < spine_len; ++pos) {
            const int32_t alt = alt_tok[pos];
            const float prob2 = std::isfinite(p2[pos]) ? std::clamp(p2[pos], 0.0f, 1.0f) : 0.0f;
            if (alt < 0 || alt == spine_tokens[pos] || prob2 <= 0.0f) {
                continue;
            }
            // Parent of spine position `pos` is node `pos` (root=0 for pos=0, spine node pos otherwise).
            const float gain = cum_prob[pos] * prob2;
            cands[n_cands++] = {pos, alt, prob2, gain};
        }

        // Insertion sort descending by expected gain (n_cands <= kMaxNodes = 8);
        // tie-break by shallower position for deterministic layout.
        for (uint32_t i = 1u; i < n_cands; ++i) {
            const ToothCand key = cands[i];
            uint32_t j = i;
            while (j > 0u) {
                const ToothCand &prev = cands[j - 1u];
                const bool key_better = (key.gain > prev.gain) ||
                                        (key.gain == prev.gain && key.pos < prev.pos);
                if (!key_better) break;
                cands[j] = prev;
                --j;
            }
            cands[j] = key;
        }

        uint32_t attached = 0u;
        for (uint32_t i = 0u; i < n_cands && attached < max_comb_branches && n_nodes < cap; ++i) {
            if (add_node(cands[i].tok, int8_t(cands[i].pos), cands[i].prob2) >= 0) {
                ++attached;
            }
        }
        return n_nodes;
    }

    // Greedy tree verification walk from root 0:
    //   At current node `u`, checks if `target_argmax[u]` matches ANY child `v` of `u`
    //   (checking both spine child and comb teeth). On match, appends token, records `v` in
    //   `kept_node_indices`, and advances `u = v`; on mismatch (or leaf), appends
    //   `target_argmax[u]` as the bonus/correction token and terminates.
    // Returns exact number of tokens emitted (>= 1 for any non-empty tree) and fills
    // `kept_node_indices` in sequential KV-compaction order starting with node 0.
    uint32_t accept_tree_greedy(const uint32_t *target_argmax,
                                std::vector<int32_t> &accepted_tokens,
                                std::vector<uint32_t> &kept_node_indices) const {
        accepted_tokens.clear();
        kept_node_indices.clear();
        if (n_nodes == 0u || target_argmax == nullptr) {
            return 0u;
        }

        kept_node_indices.push_back(0u);
        uint32_t u = 0u;
        for (uint32_t step = 0u; step < kMaxNodes; ++step) {
            const uint32_t pred = target_argmax[u];
            int32_t matched_child = -1;
            for (uint32_t v = 1u; v < n_nodes; ++v) {
                if (parent[v] == int8_t(u) && tokens[v] >= 0 && uint32_t(tokens[v]) == pred) {
                    matched_child = int32_t(v);
                    break;
                }
            }

            accepted_tokens.push_back(int32_t(pred));
            if (matched_child >= 0) {
                const uint32_t next_u = uint32_t(matched_child);
                kept_node_indices.push_back(next_u);
                u = next_u;
            } else {
                break;
            }
        }
        return uint32_t(accepted_tokens.size());
    }
};

// Free-function convenience wrapper for constructing an Isotonic Comb Tree directly.
static inline SpecTree build_isotonic_comb_tree(int32_t root_token,
                                                const int32_t *spine_tokens,
                                                const float *p1,
                                                uint32_t k,
                                                const int32_t *alt_tok = nullptr,
                                                const float *p2 = nullptr,
                                                uint32_t max_nodes = SpecTree::kMaxNodes,
                                                float min_token_conf = 0.25f,
                                                float min_cum_conf = 0.0f,
                                                uint32_t max_comb_branches = 2u) noexcept {
    SpecTree tree;
    tree.build_isotonic_comb_tree(root_token, spine_tokens, p1, k,
                                  alt_tok, p2, max_nodes,
                                  min_token_conf, min_cum_conf, max_comb_branches);
    return tree;
}

// =============================================================================
// 2. PriceController: PRICE Adaptive Speculation Budget Controller
// =============================================================================
struct PriceBudget {
    uint32_t max_depth         = 4u;
    uint32_t max_comb_branches = 1u;
    float    min_token_conf    = 0.25f;
    float    min_cum_conf      = 0.10f;
};

struct PriceConfig {
    uint32_t min_depth        = 1u;
    uint32_t max_depth_cap    = 5u;
    uint32_t max_verify_nodes = SpecTree::kMaxNodes;
    uint32_t max_comb_cap     = 2u;
    float    ema_alpha        = 0.15f;
    float    init_acc_ema     = 0.65f;
    double   base_verify_ms   = 0.0;
    double   ms_per_extra_tok = 0.0;
};

class PriceController {
public:
    explicit PriceController(const PriceConfig &cfg = PriceConfig{}) noexcept {
        reset(cfg);
    }

    void reset(const PriceConfig &cfg = PriceConfig{}) noexcept {
        cfg_ = cfg;
        cfg_.max_verify_nodes = std::clamp(cfg_.max_verify_nodes, 2u, SpecTree::kMaxNodes);
        cfg_.min_depth        = std::clamp(cfg_.min_depth, 1u, cfg_.max_verify_nodes - 1u);
        cfg_.max_depth_cap    = std::clamp(cfg_.max_depth_cap, cfg_.min_depth, cfg_.max_verify_nodes - 1u);
        cfg_.ema_alpha        = std::clamp(cfg_.ema_alpha, 0.01f, 0.90f);
        cfg_.init_acc_ema     = std::clamp(cfg_.init_acc_ema, 0.0f, 1.0f);

        acc_ema_          = cfg_.init_acc_ema;
        avg_toks_ema_     = 1.0f + float(cfg_.max_depth_cap) * cfg_.init_acc_ema;
        base_verify_ms_   = std::max(0.0, cfg_.base_verify_ms);
        ms_per_extra_tok_ = std::max(0.0, cfg_.ms_per_extra_tok);

        timed_rounds_   = 0u;
        ewma_x_         = 0.0;
        ewma_y_         = 0.0;
        ewma_var_x_     = 0.0;
        ewma_cov_xy_    = 0.0;
        total_rounds_   = 0u;
        total_offered_  = 0u;
        total_accepted_ = 0u;
        total_emitted_  = 0u;
    }

    // Records one completed verification round:
    //   offered  : number of speculative draft tokens offered (excluding root)
    //   accepted : number of draft tokens accepted (in [0, offered])
    //   round_ms : optional measured wall latency (ms) for online verify-latency slope estimation
    void observe_round(uint32_t offered, uint32_t accepted, double round_ms = 0.0) noexcept {
        const uint32_t acc = (offered > 0u) ? std::min(accepted, offered) : 0u;
        const float alpha  = cfg_.ema_alpha;

        if (offered > 0u) {
            const float round_acc = float(acc) / float(offered);
            acc_ema_ = (1.0f - alpha) * acc_ema_ + alpha * round_acc;
        }
        const float emitted = float(acc + 1u);
        avg_toks_ema_ = (1.0f - alpha) * avg_toks_ema_ + alpha * emitted;

        ++total_rounds_;
        total_offered_  += offered;
        total_accepted_ += acc;
        total_emitted_  += uint64_t(acc + 1u);

        // Optional exponentially-weighted online linear regression for verify latency slope:
        //   round_ms ~= base_verify_ms + ms_per_extra_tok * offered
        if (round_ms > 0.0 && std::isfinite(round_ms)) {
            const double x = double(offered);
            const double y = round_ms;
            if (timed_rounds_ == 0u) {
                ewma_x_      = x;
                ewma_y_      = y;
                ewma_var_x_  = 0.0;
                ewma_cov_xy_ = 0.0;
                if (base_verify_ms_ <= 0.0) {
                    base_verify_ms_ = y;
                }
            } else {
                constexpr double kLatBeta = 0.12;
                const double dx = x - ewma_x_;
                const double dy = y - ewma_y_;
                ewma_x_      += kLatBeta * dx;
                ewma_y_      += kLatBeta * dy;
                ewma_var_x_   = (1.0 - kLatBeta) * ewma_var_x_  + kLatBeta * dx * dx;
                ewma_cov_xy_  = (1.0 - kLatBeta) * ewma_cov_xy_ + kLatBeta * dx * dy;
                if (ewma_var_x_ > 1e-3) {
                    const double slope = std::max(0.0, ewma_cov_xy_ / ewma_var_x_);
                    const double base  = std::max(1e-3, ewma_y_ - slope * ewma_x_);
                    ms_per_extra_tok_ = slope;
                    base_verify_ms_   = base;
                }
            }
            ++timed_rounds_;
        }
    }

    // Computes smoothly adapted tree depth, comb branch count, and confidence floors.
    PriceBudget recommend() const noexcept {
        const float a = std::clamp(acc_ema_, 0.0f, 1.0f);
        // Normalized acceptance progress in [0, 1] across [0.20, 0.90].
        const float t = std::clamp((a - 0.20f) / 0.70f, 0.0f, 1.0f);

        const float span = float(cfg_.max_depth_cap - cfg_.min_depth);
        uint32_t depth = cfg_.min_depth + uint32_t(std::lround(span * t));
        depth = std::clamp(depth, cfg_.min_depth, cfg_.max_depth_cap);

        uint32_t comb = 0u;
        if (a >= 0.72f) {
            comb = std::min(2u, cfg_.max_comb_cap);
        } else if (a >= 0.45f) {
            comb = std::min(1u, cfg_.max_comb_cap);
        }

        // Smoothly lower confidence thresholds as acceptance rises.
        float min_tok_conf = 0.55f - 0.43f * t; // ~0.49 @ 0.30, ~0.27 @ 0.65, ~0.12 @ 0.90
        float min_cum_conf = 0.30f - 0.27f * t; // ~0.26 @ 0.30, ~0.13 @ 0.65, ~0.03 @ 0.90

        // Marginal verify-latency awareness: if each extra draft node adds noticeable latency
        // relative to the 1-token verify baseline, tighten confidence thresholds & trim nodes.
        if (ms_per_extra_tok_ > 0.0 && base_verify_ms_ > 0.0) {
            const double cost_ratio = ms_per_extra_tok_ / base_verify_ms_;
            const float penalty = float(std::clamp(cost_ratio * 0.50, 0.0, 0.25));
            min_tok_conf = std::clamp(min_tok_conf + penalty, 0.05f, 0.85f);
            min_cum_conf = std::clamp(min_cum_conf + penalty * 0.50f, 0.01f, 0.60f);

            if (cost_ratio > 0.15) {
                const uint32_t trim = uint32_t(cost_ratio / 0.15);
                depth = (depth > cfg_.min_depth + trim) ? (depth - trim) : cfg_.min_depth;
            }
            if (cost_ratio > 0.20 && comb > 0u) {
                --comb;
            }
        }

        // Respect total SpecTree node budget (1 root + depth + comb <= max_verify_nodes) and comb <= depth.
        comb = std::min(comb, depth);
        const uint32_t max_draft_slots = cfg_.max_verify_nodes - 1u;
        if (depth + comb > max_draft_slots) {
            comb = (max_draft_slots > depth) ? (max_draft_slots - depth) : 0u;
        }

        PriceBudget out;
        out.max_depth         = depth;
        out.max_comb_branches = comb;
        out.min_token_conf    = min_tok_conf;
        out.min_cum_conf      = min_cum_conf;
        return out;
    }

    float    acc_ema() const noexcept              { return acc_ema_; }
    float    avg_tokens_per_round() const noexcept { return avg_toks_ema_; }
    double   ms_per_extra_tok() const noexcept     { return ms_per_extra_tok_; }
    double   base_verify_ms() const noexcept       { return base_verify_ms_; }
    uint64_t total_rounds() const noexcept         { return total_rounds_; }
    uint64_t total_offered() const noexcept        { return total_offered_; }
    uint64_t total_accepted() const noexcept       { return total_accepted_; }
    uint64_t total_emitted() const noexcept        { return total_emitted_; }

private:
    PriceConfig cfg_{};
    float       acc_ema_          = 0.65f;
    float       avg_toks_ema_     = 4.25f;
    double      base_verify_ms_   = 0.0;
    double      ms_per_extra_tok_ = 0.0;
    uint64_t    timed_rounds_     = 0u;
    double      ewma_x_           = 0.0;
    double      ewma_y_           = 0.0;
    double      ewma_var_x_       = 0.0;
    double      ewma_cov_xy_      = 0.0;
    uint64_t    total_rounds_     = 0u;
    uint64_t    total_offered_    = 0u;
    uint64_t    total_accepted_   = 0u;
    uint64_t    total_emitted_    = 0u;
};

} // namespace moduqb2
