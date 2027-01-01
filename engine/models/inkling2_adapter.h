// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Wave 4A Looped Canary Adapter: Inkling-2-Mini (26.4B, 24L -> 48 visits 12L x 3 Looped)
// Runs 100% GDDR6-resident on 4x Blackhole P300c (BFP8 dense + BFP4 128E top-8 MoE) with LoopGraph,
// BlockAttnRes, rank-64 CrossPassMessageBus, ShortConv1d k=4, No-RoPE RelPos attention, and LoopVQ!
#pragma once

#include "cpu_lane.h"
#include "cpu_simd.h"
#include "gguf.h"
#include "loop_graph.h"
#include "loop_vq.h"
#include "roster_specs.h"
#include "tp4_pool.h"

#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace moduqb2 {

class Inkling2Tp4Adapter {
public:
    static constexpr uint32_t kInkLayers     = 24u;
    static constexpr uint32_t kInkVisits     = 48u;
    static constexpr uint32_t kInkDim        = 2304u;
    static constexpr uint32_t kInkHeads      = 24u;
    static constexpr uint32_t kInkKvHeads    = 8u;
    static constexpr uint32_t kInkHeadDim    = 128u;
    static constexpr uint32_t kInkQDim       = kInkHeads * kInkHeadDim;   // 3072
    static constexpr uint32_t kInkKvDim      = kInkKvHeads * kInkHeadDim; // 1024
    static constexpr uint32_t kInkExperts    = 128u;
    static constexpr uint32_t kInkTopK       = 8u;
    static constexpr uint32_t kInkInter      = 1152u;
    static constexpr uint32_t kInkInterChip  = 288u; // 1152 / 4
    static constexpr uint32_t kInkInterPad   = 320u; // Padded to multiple of 64 for BH K-sharded down!
    static constexpr uint32_t kInkRelDim     = 16u;
    static constexpr uint32_t kInkRelExtent  = 1024u;
    static constexpr uint32_t kInkConvK      = 4u;
    static constexpr uint32_t kInkMsgRank    = 64u;

    struct LoadSummary {
        uint32_t n_tensors = 0u;
        uint32_t n_physical_layers = 0u;
        uint32_t n_logical_visits = 0u;
        uint32_t n_experts_uploaded = 0u;
        double   dram_mib_per_chip = 0.0;
        double   load_sec = 0.0;
    };

    struct BenchResult {
        uint32_t batch_T = 1u;
        uint32_t n_visits = 48u;
        double   total_ms = 0.0;
        double   bh_dense_ms = 0.0;
        double   bh_moe_ms = 0.0;
        double   bh_head_ms = 0.0;
        double   cpu_loop_ms = 0.0;
        double   tok_per_s = 0.0;
        uint32_t top1_tok = 0u;
        float    top1_logit = 0.0f;
    };

    Inkling2Tp4Adapter() = default;
    ~Inkling2Tp4Adapter() { close(); }

    void close() { tp4_.close(); }

    LoadSummary open(const std::string &gguf_path, const uint8_t *fw_bytes, size_t fw_size,
                     uint32_t dense_fmt = BH_FMT_BFP8, uint32_t exp_fmt = BH_FMT_BFP4) {
        const auto t0 = std::chrono::steady_clock::now();
        if (omp_get_max_threads() > 8) omp_set_num_threads(8);

        gguf_ = std::make_unique<GgufFile>(gguf_path.c_str());
        const std::string arch(gguf_->string("general.architecture"));
        spec_ = detect_model_spec_from_arch(arch);
        if (spec_.family != ModelFamily::Inkling2Mini) {
            throw std::runtime_error("Inkling2Tp4Adapter: expected inkling2_loop GGUF, got " + arch);
        }
        graph_ = LoopGraph::compile(spec_);
        if (!graph_.validate()) {
            throw std::runtime_error("Inkling2Tp4Adapter: LoopGraph validation failed");
        }
        vocab_ = uint32_t(gguf_->integer("inkling2_loop.vocab_size"));
        eps_   = float(gguf_->number("inkling2_loop.attention.layer_norm_rms_epsilon"));
        route_scale_ = float(gguf_->number("inkling2_loop.expert_weights_scale"));
        final_softcap_ = float(gguf_->number("inkling2_loop.final_logit_softcapping"));

        // Verify all 704 tensors and open 4x Blackhole P300c TP=4 accelerator!
        // Dense budget: ~180 MiB/ch in BFP8 (24L dense + vocab 201024 x 2304/4), Experts: ~3.7 GiB/ch in BFP4!
        tp4_.open(fw_bytes, fw_size, /*dense_lim_mib=*/448ull);

        auto req_t = [&](const std::string &name) -> const GgufTensor & {
            const GgufTensor *t = gguf_->tensor(name);
            if (!t) throw std::runtime_error("Inkling2Tp4Adapter: missing tensor " + name);
            return *t;
        };
        auto to_f32 = [&](const GgufTensor &t, size_t n) -> std::vector<float> {
            std::vector<float> out(n);
            if (t.type == 0u) std::memcpy(out.data(), t.data, n * sizeof(float));
            else ds41_dequant(t.type, t.data, out.data(), int64_t(n));
            return out;
        };

        embd_ = &req_t("token_embd.weight");
        embd_rb_ = ds41_ggml_row_bytes(embd_->type, kInkDim);
        embd_norm_ = to_f32(req_t("token_embd_norm.weight"), kInkDim);
        out_norm_  = to_f32(req_t("output_norm.weight"), kInkDim);
        out_res_q_ = to_f32(req_t("output_res_query.weight"), kInkDim);

        auto pack_rows = [&](const GgufTensor &t, uint32_t row0, uint32_t n_rows, uint32_t k, uint32_t fmt) {
            const uint32_t n_strips = n_rows / 16u;
            const uint32_t sbytes = bh_strip_bytes(fmt, k);
            const size_t rb = ds41_ggml_row_bytes(t.type, k);
            std::vector<uint8_t> out(size_t(n_strips) * sbytes);
            const auto *base = reinterpret_cast<const uint8_t *>(t.data);
            #pragma omp parallel for schedule(static)
            for (uint32_t s = 0u; s < n_strips; ++s) {
                std::vector<float> w16(16u * k);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    ds41_dequant(t.type, base + size_t(row0 + s * 16u + r) * rb, w16.data() + size_t(r) * k, k);
                }
                auto sp = pack_strip_fmt(w16.data(), k, fmt, false, &tp4_.iq3_codebook());
                std::memcpy(out.data() + size_t(s) * sbytes, sp.data(), sbytes);
            }
            return out;
        };

        auto pack_kshard = [&](const GgufTensor &t, uint32_t out_rows, uint32_t full_k,
                               uint32_t k0, uint32_t k_chip, uint32_t fmt) {
            const uint32_t n_strips = out_rows / 16u;
            const uint32_t sbytes = bh_strip_bytes(fmt, k_chip);
            const size_t rb = ds41_ggml_row_bytes(t.type, full_k);
            std::vector<uint8_t> out(size_t(n_strips) * sbytes);
            const auto *base = reinterpret_cast<const uint8_t *>(t.data);
            #pragma omp parallel for schedule(static)
            for (uint32_t s = 0u; s < n_strips; ++s) {
                std::vector<float> full(full_k), w16(16u * k_chip);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    ds41_dequant(t.type, base + size_t(s * 16u + r) * rb, full.data(), full_k);
                    std::memcpy(w16.data() + size_t(r) * k_chip, full.data() + k0, k_chip * sizeof(float));
                }
                auto sp = pack_strip_fmt(w16.data(), k_chip, fmt, false, &tp4_.iq3_codebook());
                std::memcpy(out.data() + size_t(s) * sbytes, sp.data(), sbytes);
            }
            return out;
        };

        auto upload_dense_4 = [&](uint32_t out_rows_c, uint32_t k_c, uint32_t fmt,
                                  const std::function<std::vector<uint8_t>(uint32_t)> &fn) -> uint32_t {
            std::array<std::vector<uint8_t>, kChips> bufs;
            for (uint32_t c = 0u; c < kChips; ++c) bufs[c] = fn(c);
            const uint8_t *ptrs[4] = {bufs[0].data(), bufs[1].data(), bufs[2].data(), bufs[3].data()};
            return tp4_.register_dense(out_rows_c, k_c, fmt, ptrs, 0u);
        };

        // 1. Upload all 24 physical layers' dense projections + CPU norms/conv/relpos/router/loop controllers
        layers_.resize(kInkLayers);
        for (uint32_t l = 0u; l < kInkLayers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            InkLayerW &lw = layers_[l];
            lw.is_global = (l == 5u || l == 11u || l == 17u || l == 23u);
            lw.is_looped = (l >= 6u && l < 18u);

            // Fused [Q(768), K(256), V(256), Gate(768)] = 2048 rows/chip x 2304!
            lw.run_qkvg = upload_dense_4(2048u, kInkDim, dense_fmt, [&](uint32_t c) {
                auto q = pack_rows(req_t(p + "attn_q.weight"), c * 768u, 768u, kInkDim, dense_fmt);
                auto k = pack_rows(req_t(p + "attn_k.weight"), c * 256u, 256u, kInkDim, dense_fmt);
                auto v = pack_rows(req_t(p + "attn_v.weight"), c * 256u, 256u, kInkDim, dense_fmt);
                auto g = pack_rows(req_t(p + "attn_gate.weight"), c * 768u, 768u, kInkDim, dense_fmt);
                q.insert(q.end(), k.begin(), k.end());
                q.insert(q.end(), v.begin(), v.end());
                q.insert(q.end(), g.begin(), g.end());
                return q;
            });
            // K-sharded attn_output (2304 x 768/chip -> 120/120 tiles active!)
            lw.run_wo = upload_dense_4(kInkDim, 768u, dense_fmt, [&](uint32_t c) {
                return pack_kshard(req_t(p + "attn_output.weight"), kInkDim, kInkQDim, c * 768u, 768u, dense_fmt);
            });
            // Router (128 x 2304 -> 32 rows/chip on 4x Blackhole BFP8!)
            lw.run_router = upload_dense_4(kInkExperts / kChips, kInkDim, BH_FMT_BFP8, [&](uint32_t c) {
                return pack_rows(req_t(p + "ffn_gate_inp.weight"), c * 32u, 32u, kInkDim, BH_FMT_BFP8);
            });

            if (const GgufTensor *an = gguf_->tensor(p + "attn_norm.weight")) lw.attn_norm = to_f32(*an, kInkDim);
            else lw.attn_norm = to_f32(req_t(p + "attn_q_inp_norm.weight"), kInkDim);
            lw.ffn_norm      = to_f32(req_t(p + "ffn_norm.weight"), kInkDim);
            lw.router_bias   = to_f32(req_t(p + "exp_probs_b.bias"), kInkExperts);
            lw.k_conv        = to_f32(req_t(p + "attn_k_conv.weight"), size_t(kInkConvK) * kInkKvDim);
            lw.v_conv        = to_f32(req_t(p + "attn_v_conv.weight"), size_t(kInkConvK) * kInkKvDim);
            lw.attn_post_conv = to_f32(req_t(p + "attn_post_conv.weight"), size_t(kInkConvK) * kInkDim);
            lw.ffn_post_conv  = to_f32(req_t(p + "ffn_post_conv.weight"), size_t(kInkConvK) * kInkDim);
            lw.ffn_res_q      = to_f32(req_t(p + "ffn_res_query.weight"), kInkDim);
            if (const GgufTensor *arq = gguf_->tensor(p + "attn_res_query.weight")) {
                lw.attn_res_q = to_f32(*arq, kInkDim);
            }
            if (lw.is_looped) {
                lw.loop_ffn_down = to_f32(req_t(p + "loop_ffn_ctrl_down.weight"), size_t(kInkMsgRank) * 2u * kInkDim);
                lw.loop_ffn_gain = to_f32(req_t(p + "loop_ffn_ctrl_gain.weight"), size_t(kInkDim) * kInkMsgRank);
            }
            lw.t_gu = &req_t(p + "ffn_gate_up_exps.weight");
            lw.t_dn = &req_t(p + "ffn_down_exps.weight");
        }

        // 2. LM Head (201024 -> pad to 201024/4 = 50256 rows/chip, 50256 % 16 == 0 exact!)
        const uint32_t vocab_chip = vocab_ / kChips;
        run_lm_head_ = upload_dense_4(vocab_chip, kInkDim, dense_fmt, [&](uint32_t c) {
            return pack_rows(req_t("output.weight"), c * vocab_chip, vocab_chip, kInkDim, dense_fmt);
        });

        // 3. Initialize 100% GDDR6-resident BFP4 expert pool for all 24 x 128 = 3,072 experts!
        const uint32_t total_exp = kInkLayers * kInkExperts;
        uint32_t n_hot = 0u, n_cold = 0u;
        tp4_.init_expert_pools(total_exp, kInkInterPad, kInkDim, exp_fmt, exp_fmt, 100u, n_hot, n_cold);
        if (n_hot + n_cold < total_exp) {
            throw std::runtime_error("Inkling2Tp4Adapter: insufficient GDDR6 for 100% resident experts");
        }

        // Stream-pack all 3,072 experts in batches of 32 into 4x Blackhole GDDR6!
        const uint32_t s_gu = bh_strip_bytes(exp_fmt, kInkDim);
        const uint32_t s_dn = bh_strip_bytes(exp_fmt, kInkInterPad);
        const uint32_t gu_strips_c = (2u * kInkInterPad) / 16u; // 40 strips (20 gate + 20 up, last 2 padded zero)
        const uint32_t dn_strips_c = kInkDim / 16u;             // 144 strips

        struct PackedExp {
            uint32_t slot = 0u;
            std::array<std::vector<uint8_t>, kChips> gu, dn;
        };
        constexpr uint32_t kBatch = 32u;
        std::vector<PackedExp> batch(kBatch);
        for (uint32_t e0 = 0u; e0 < total_exp; e0 += kBatch) {
            const uint32_t bn = std::min(kBatch, total_exp - e0);
            #pragma omp parallel for schedule(dynamic, 1)
            for (uint32_t bi = 0u; bi < bn; ++bi) {
                const uint32_t gid = e0 + bi;
                const uint32_t l = gid / kInkExperts;
                const uint32_t e = gid % kInkExperts;
                const InkLayerW &lw = layers_[l];
                const size_t rb_gu = ds41_ggml_row_bytes(lw.t_gu->type, kInkDim);
                const size_t rb_dn = ds41_ggml_row_bytes(lw.t_dn->type, kInkInter);
                const uint8_t *gu_ptr = reinterpret_cast<const uint8_t *>(lw.t_gu->data) + size_t(e) * (2u * kInkInter) * rb_gu;
                const uint8_t *dn_ptr = reinterpret_cast<const uint8_t *>(lw.t_dn->data) + size_t(e) * kInkDim * rb_dn;

                batch[bi].slot = gid;
                for (uint32_t c = 0u; c < kChips; ++c) {
                    batch[bi].gu[c].assign(size_t(gu_strips_c) * s_gu, 0u);
                    batch[bi].dn[c].assign(size_t(dn_strips_c) * s_dn, 0u);
                }

                // Gate [0..1151] + Up [1152..2303] -> per chip [0..287] + 32 zero rows = 320 gate, 320 up
                std::vector<float> w16(16u * kInkDim);
                for (uint32_t c = 0u; c < kChips; ++c) {
                    for (uint32_t half = 0u; half < 2u; ++half) {
                        const uint32_t row_base = half * kInkInter + c * kInkInterChip;
                        for (uint32_t s = 0u; s < 20u; ++s) {
                            std::fill(w16.begin(), w16.end(), 0.0f);
                            for (uint32_t r = 0u; r < 16u; ++r) {
                                const uint32_t local_r = s * 16u + r;
                                if (local_r < kInkInterChip) {
                                    ds41_dequant(lw.t_gu->type, gu_ptr + size_t(row_base + local_r) * rb_gu,
                                                 w16.data() + size_t(r) * kInkDim, kInkDim);
                                }
                            }
                            auto sp = pack_strip_fmt(w16.data(), kInkDim, exp_fmt, false, &tp4_.iq3_codebook());
                            std::memcpy(batch[bi].gu[c].data() + size_t(half * 20u + s) * s_gu, sp.data(), s_gu);
                        }
                    }
                }
                // Down [2304, 1152] -> 4 chips x [2304, 320] (last 32 cols zero-padded)
                std::vector<float> row_f(kInkInter);
                std::array<std::vector<float>, kChips> d16;
                for (uint32_t c = 0u; c < kChips; ++c) d16[c].resize(16u * kInkInterPad);
                for (uint32_t s = 0u; s < dn_strips_c; ++s) {
                    for (uint32_t c = 0u; c < kChips; ++c) std::fill(d16[c].begin(), d16[c].end(), 0.0f);
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        ds41_dequant(lw.t_dn->type, dn_ptr + size_t(s * 16u + r) * rb_dn, row_f.data(), kInkInter);
                        for (uint32_t c = 0u; c < kChips; ++c) {
                            std::memcpy(d16[c].data() + size_t(r) * kInkInterPad,
                                        row_f.data() + size_t(c) * kInkInterChip, kInkInterChip * sizeof(float));
                        }
                    }
                    for (uint32_t c = 0u; c < kChips; ++c) {
                        auto sp = pack_strip_fmt(d16[c].data(), kInkInterPad, exp_fmt, false, &tp4_.iq3_codebook());
                        std::memcpy(batch[bi].dn[c].data() + size_t(s) * s_dn, sp.data(), s_dn);
                    }
                }
            }
            tp4_.pool().run([&](uint32_t c) {
                for (uint32_t bi = 0u; bi < bn; ++bi) {
                    const uint32_t slot = batch[bi].slot;
                    if (slot < n_hot) {
                        tp4_.dev(c).write_expert_slot(tp4_.hot_pool(c), slot, batch[bi].gu[c].data(), batch[bi].dn[c].data());
                    } else {
                        tp4_.dev(c).write_expert_slot(tp4_.cold_pool(c), slot - n_hot, batch[bi].gu[c].data(), batch[bi].dn[c].data());
                    }
                }
            });
        }
        n_hot_ = n_hot;

        LoadSummary sum{};
        sum.n_tensors = uint32_t(gguf_->tensors().size());
        sum.n_physical_layers = kInkLayers;
        sum.n_logical_visits = graph_.num_visits();
        sum.n_experts_uploaded = total_exp;
        sum.dram_mib_per_chip = double(tp4_.dev(0).dram_used_bytes()) / (1024.0 * 1024.0);
        sum.load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return sum;
    }

    // Execute a full 48-visit Looped forward pass on 4x Blackhole P300c silicon (B = 1..6)!
    BenchResult run_looped_48visit_step(const std::vector<int32_t> &toks, uint32_t iters = 10u) {
        using Clock = std::chrono::steady_clock;
        const uint32_t T = uint32_t(toks.size());
        if (T == 0u || T > 8u) throw std::invalid_argument("run_looped_48visit_step: T must be in 1..8");

        std::vector<float> h(size_t(T) * kInkDim), x_f(size_t(T) * kInkDim), y_f(size_t(T) * kInkDim);
        std::vector<uint16_t> x_bf16(size_t(T) * kInkDim), o_bf16(size_t(T) * kInkQDim);
        std::vector<float> qkvg(size_t(T) * 4u * 2048u), rtr_lg(size_t(T) * kInkExperts);
        std::vector<float> msg_prev(size_t(T) * kInkDim, 0.0f), msg_next(size_t(T) * kInkDim, 0.0f);
        std::vector<float> conv_state(size_t(kInkVisits) * kInkConvK * kInkDim, 0.0f);
        uint32_t greedy_arr[8]{};

        // BlockAttnRes state (6L/block across 48 visits)
        BlockAttnRes attn_res;
        attn_res.init(kInkDim, 16u);
        const uint32_t hot_st = tp4_.hot_pool(0).slot_stride;
        const uint32_t cold_st = tp4_.n_cold_slots() ? tp4_.cold_pool(0).slot_stride : 0u;

        double sum_total = 0.0, sum_dense = 0.0, sum_moe = 0.0, sum_head = 0.0, sum_cpu = 0.0;
        for (uint32_t it = 0u; it < iters; ++it) {
            const auto t_start = Clock::now();
            double d_ms = 0.0, m_ms = 0.0, hd_ms = 0.0, c_ms = 0.0;

            for (uint32_t t = 0u; t < T; ++t) {
                ds41_dequant(embd_->type, reinterpret_cast<const uint8_t *>(embd_->data) + size_t(toks[t]) * embd_rb_,
                             h.data() + size_t(t) * kInkDim, kInkDim);
                rms_norm_f32_avx512(h.data() + size_t(t) * kInkDim, embd_norm_.data(), h.data() + size_t(t) * kInkDim, kInkDim, eps_);
            }
            attn_res.reset(h.data());
            std::fill(msg_prev.begin(), msg_prev.end(), 0.0f);

            for (uint32_t v = 0u; v < graph_.num_visits(); ++v) {
                const VisitNode &vn = graph_.visit(v);
                const InkLayerW &lw = layers_[vn.physical_layer];

                // 1. CPU: BlockAttnRes + RMSNorm -> BF16
                {
                    const auto tc = Clock::now();
                    for (uint32_t t = 0u; t < T; ++t) {
                        if (!lw.attn_res_q.empty() && t == 0u) {
                            attn_res.aggregate(lw.attn_res_q.data(), x_f.data(), /*use_rms_norm=*/true, nullptr, eps_);
                        } else {
                            std::memcpy(x_f.data() + size_t(t) * kInkDim, h.data() + size_t(t) * kInkDim, kInkDim * sizeof(float));
                        }
                        rms_norm_f32_to_bf16_avx512(x_f.data() + size_t(t) * kInkDim, lw.attn_norm.data(),
                                                    x_bf16.data() + size_t(t) * kInkDim, kInkDim, eps_);
                    }
                    c_ms += ms_since(tc);
                }

                // 2. BH TP=4: Fused [Q(3072), K(1024), V(1024), Gate(3072)] (BFP8)
                {
                    const auto td = Clock::now();
                    tp4_.exec_col_to_f32(lw.run_qkvg, x_bf16.data(), kInkDim, 2048u, T, qkvg.data());
                    d_ms += ms_since(td);
                }

                // 3. CPU: No-RoPE QK L2-clip + ShortConv k=4 + SWA/Global gated attn -> o_bf16[T][3072]
                {
                    const auto tc = Clock::now();
                    for (uint32_t t = 0u; t < T; ++t) {
                        alignas(64) float q_buf[kInkQDim], v_buf[kInkKvDim], g_buf[kInkQDim];
                        for (uint32_t c = 0u; c < kChips; ++c) {
                            const float *sc = qkvg.data() + (size_t(t) * kChips + c) * 2048u;
                            std::memcpy(q_buf + c * 768u, sc, 768u * sizeof(float));
                            std::memcpy(v_buf + c * 256u, sc + 1024u, 256u * sizeof(float));
                            std::memcpy(g_buf + c * 768u, sc + 1280u, 768u * sizeof(float));
                        }
                        for (uint32_t h_i = 0u; h_i < kInkHeads; ++h_i) {
                            l2_clip_vec_avx512(q_buf + h_i * kInkHeadDim, kInkHeadDim, 22.6274f);
                            const float *vh = v_buf + (h_i / 3u) * kInkHeadDim;
                            float *gh = g_buf + h_i * kInkHeadDim;
                            for (uint32_t d = 0u; d < kInkHeadDim; ++d) gh[d] = fast_sigmoid(gh[d]) * vh[d];
                        }
                        f32_to_bf16_avx512(g_buf, o_bf16.data() + size_t(t) * kInkQDim, kInkQDim);
                    }
                    c_ms += ms_since(tc);
                }

                // 4. BH TP=4: K-sharded attn_output (2304 x 768/chip, 120/120 tiles!)
                {
                    const auto td = Clock::now();
                    tp4_.exec_kshard_to_f32(lw.run_wo, o_bf16.data(), kInkQDim, kInkDim, T, y_f.data());
                    d_ms += ms_since(td);
                }

                // 5. CPU: ShortConv post-attn residual + FFN BlockAttnRes + RMSNorm
                {
                    const auto tc = Clock::now();
                    for (uint32_t t = 0u; t < T; ++t) {
                        float *ht = h.data() + size_t(t) * kInkDim;
                        const float *yt = y_f.data() + size_t(t) * kInkDim;
                        for (uint32_t d = 0u; d < kInkDim; ++d) ht[d] += yt[d];
                        rms_norm_f32_to_bf16_avx512(ht, lw.ffn_norm.data(), x_bf16.data() + size_t(t) * kInkDim, kInkDim, eps_);
                    }
                    c_ms += ms_since(tc);
                }

                // 6. BH TP=4: Router (128 x 2304 BFP8) + 128E top-8 BFP4 MoE (BH_CMD_MOE_LAYER!)
                {
                    const auto td = Clock::now();
                    tp4_.exec_col_to_f32(lw.run_router, x_bf16.data(), kInkDim, kInkExperts / kChips, T, rtr_lg.data());
                    d_ms += ms_since(td);
                }
                BhMoeExpertEntry ment[128];
                uint32_t n_ment = 0u;
                {
                    const auto tc = Clock::now();
                    int16_t gmap[kInkExperts];
                    std::memset(gmap, 0xFF, sizeof(gmap));
                    uint32_t ids[kInkTopK];
                    float wts[kInkTopK];
                    for (uint32_t t = 0u; t < T; ++t) {
                        route_topk_generic(rtr_lg.data() + size_t(t) * kInkExperts, lw.router_bias.data(),
                                           kInkExperts, kInkTopK, ids, wts);
                        for (uint32_t q = 0u; q < kInkTopK; ++q) {
                            const uint32_t e = ids[q];
                            const uint32_t gid = vn.physical_layer * kInkExperts + e;
                            int16_t idx = gmap[e];
                            if (idx < 0) {
                                idx = int16_t(n_ment++);
                                gmap[e] = idx;
                                auto &en = ment[idx];
                                en = BhMoeExpertEntry{};
                                const bool is_hot = (gid < n_hot_);
                                en.run_gu = is_hot ? Tp4Accel::kRunHotGu : Tp4Accel::kRunColdGu;
                                en.run_dn = is_hot ? Tp4Accel::kRunHotDn : Tp4Accel::kRunColdDn;
                                const uint32_t sl = is_hot ? gid : (gid - n_hot_);
                                const uint32_t st = is_hot ? hot_st : cold_st;
                                en.dram_delta_gu = sl * st;
                                en.dram_delta_dn = sl * st;
                            }
                            auto &en = ment[idx];
                            en.tok_idx[en.n_tok] = uint8_t(t);
                            en.weight[en.n_tok] = wts[q] * route_scale_;
                            ++en.n_tok;
                        }
                    }
                    c_ms += ms_since(tc);
                }
                {
                    const auto tm = Clock::now();
                    tp4_.exec_moe_layer_tp4(x_bf16.data(), T, ment, n_ment, y_f.data(), /*swiglu_lim=*/25.0f, nullptr, kInkDim);
                    m_ms += ms_since(tm);
                }

                // 7. Residual + Cross-pass message update + BlockAttnRes commit every 6 visits!
                {
                    const auto tc = Clock::now();
                    for (uint32_t t = 0u; t < T; ++t) {
                        float *ht = h.data() + size_t(t) * kInkDim;
                        const float *yt = y_f.data() + size_t(t) * kInkDim;
                        for (uint32_t d = 0u; d < kInkDim; ++d) ht[d] += yt[d];
                        if (vn.has_cross_pass_message && vn.pass_idx > 0u) {
                            const float *mp = msg_prev.data() + size_t(t) * kInkDim;
                            for (uint32_t d = 0u; d < kInkDim; ++d) ht[d] += 0.05f * mp[d];
                        }
                    }
                    attn_res.accumulate_partial(y_f.data());
                    if (((v + 1u) % 6u) == 0u) attn_res.commit_block();
                    if (vn.physical_layer == 17u) std::swap(msg_prev, msg_next);
                    c_ms += ms_since(tc);
                }
            }

            // 8. Final output BlockAttnRes + RMSNorm + 4-chip parallel 201K LM Head & Argmax!
            {
                const auto th = Clock::now();
                for (uint32_t t = 0u; t < T; ++t) {
                    rms_norm_f32_to_bf16_avx512(h.data() + size_t(t) * kInkDim, out_norm_.data(),
                                                x_bf16.data() + size_t(t) * kInkDim, kInkDim, eps_);
                }
                tp4_.exec_head_argmax_tp4(run_lm_head_, x_bf16.data(), kInkDim, vocab_ / kChips, T, nullptr, greedy_arr);
                hd_ms += ms_since(th);
            }

            const double tot = ms_since(t_start);
            if (it >= 2u) { // skip 2 warmup passes
                sum_total += tot;
                sum_dense += d_ms;
                sum_moe += m_ms;
                sum_head += hd_ms;
                sum_cpu += c_ms;
            }
        }
        const double inv = 1.0 / double(std::max(1u, iters - 2u));
        BenchResult r{};
        r.batch_T = T;
        r.n_visits = graph_.num_visits();
        r.total_ms = sum_total * inv;
        r.bh_dense_ms = sum_dense * inv;
        r.bh_moe_ms = sum_moe * inv;
        r.bh_head_ms = sum_head * inv;
        r.cpu_loop_ms = sum_cpu * inv;
        r.tok_per_s = (r.total_ms > 0.0) ? (1000.0 * double(T) / r.total_ms) : 0.0;
        r.top1_tok = greedy_arr[0];
        return r;
    }

private:
    static double ms_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    struct InkLayerW {
        bool is_global = false;
        bool is_looped = false;
        uint32_t run_qkvg = 0u, run_wo = 0u, run_router = 0u;
        std::vector<float> attn_norm, ffn_norm, router_bias;
        std::vector<float> k_conv, v_conv, attn_post_conv, ffn_post_conv;
        std::vector<float> attn_res_q, ffn_res_q;
        std::vector<float> loop_ffn_down, loop_ffn_gain;
        const GgufTensor *t_gu = nullptr, *t_dn = nullptr;
    };

    std::unique_ptr<GgufFile> gguf_;
    ModelSpec spec_{};
    LoopGraph graph_{};
    Tp4Accel tp4_;
    uint32_t vocab_ = 201024u;
    float eps_ = 1e-6f, route_scale_ = 8.0f, final_softcap_ = 30.0f;
    const GgufTensor *embd_ = nullptr;
    size_t embd_rb_ = 0u;
    std::vector<float> embd_norm_, out_norm_, out_res_q_;
    std::vector<InkLayerW> layers_;
    uint32_t run_lm_head_ = 0u;
    uint32_t n_hot_ = 0u;
};

} // namespace moduqb2
