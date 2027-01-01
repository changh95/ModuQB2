// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Full E2E Engine for Inkling-2-Mini (26.4B, 24L -> 48 visits 12L x 3 Looped, 128E top-8 SITU).
// 100% exact forward math matching ggml-org/llama.cpp inkling2.cpp + inkling2-loop.cpp:
//   - BlockAttnRes (block_size=6, weightless-RMSNorm states mixed with learned queries)
//   - Rank-64 Cross-Pass Message Bus ((1 - forget)*cur + gain*msg across passes 1 & 2)
//   - ShortConv1d k=4 (static + dynamic input-dependent K/V taps on global layers)
//   - No-RoPE Relative-Position Attention (d_rel=16, extent=1024, L2 QK/R clip, log-scale tau, per-query sink)
//   - 100% GDDR6-resident 4x Blackhole TP=4 dense (BFP8_b, fused 1-doorbell QG/K/V ring) + hardware SFPU SITU MoE
//   - Native B = 1..16 Multi-Sequence Continuous Batching + single-sequence chunked prefill + streaming generate()
#pragma once

#include "cpu_lane.h"
#include "cpu_simd.h"
#include "gguf.h"
#include "lossless_verify.h"
#include "sampling.h"
#include "tp4_pool.h"

#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace moduqb2 {

struct Inkling2Options {
    std::string pack_path;       // GGUF file path OR directory containing *inkling*.gguf
    std::string cache_dir;       // Optional persistent NVMe TP=4 weight cache dir
    uint32_t dense_fmt = BH_FMT_BFP8;
    uint32_t exp_fmt   = BH_FMT_BFP4;
    bool     gsq_opt   = false;
    uint32_t max_ctx   = 32768u;
    bool     profile   = false;
};

class Inkling2Tp4Engine {
public:
    static constexpr uint32_t kPhysLayers  = 24u;
    static constexpr uint32_t kCoreStart   = 6u;
    static constexpr uint32_t kCoreEnd     = 18u;
    static constexpr uint32_t kPasses      = 3u;
    static constexpr uint32_t kSlots       = 48u; // 24 + (3-1)*12
    static constexpr uint32_t kDim         = 2304u;
    static constexpr uint32_t kHeads       = 24u;
    static constexpr uint32_t kKvHeads     = 8u;
    static constexpr uint32_t kHeadDim     = 128u;
    static constexpr uint32_t kQDim        = kHeads * kHeadDim;   // 3072
    static constexpr uint32_t kKvDim       = kKvHeads * kHeadDim; // 1024
    static constexpr uint32_t kExperts     = 128u;
    static constexpr uint32_t kTopK        = 8u;
    static constexpr uint32_t kInter       = 1152u;
    static constexpr uint32_t kInterChip   = 288u; // 1152 / 4
    static constexpr uint32_t kInterPad    = 320u; // Padded multiple of 64 for Blackhole K-sharded down
    static constexpr uint32_t kRelDim      = 16u;
    static constexpr uint32_t kRelExtent   = 1024u;
    static constexpr uint32_t kSwaWin      = 1024u;
    static constexpr uint32_t kConvK       = 4u;
    static constexpr uint32_t kMsgRank     = 64u;
    static constexpr uint32_t kBlockSize   = 6u;
    static constexpr uint32_t kMaxBatchSlots = 16u;

    struct GenStats {
        std::vector<int32_t> generated;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        uint32_t reused_tokens = 0u;
        bool hit_eos = false;
    };

    struct BatchBenchResult {
        uint32_t B = 0u;
        uint32_t total_gen_tokens = 0u;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        double agg_tok_s = 0.0;
        double user_tok_s = 0.0;
        std::vector<std::vector<int32_t>> generated;
    };

    struct ProfileStats {
        double bh_dense_ms = 0.0, bh_moe_ms = 0.0, bh_head_ms = 0.0;
        double cpu_attn_ms = 0.0, cpu_misc_ms = 0.0, total_ms = 0.0;
        uint32_t rounds = 0u, tokens = 0u;
        void reset() { *this = ProfileStats{}; }
        void print(const char *tag) const {
            if (!rounds) return;
            const double inv = 1.0 / double(rounds);
            const double tps = total_ms > 0.0 ? (1000.0 * double(tokens) / total_ms) : 0.0;
            std::fprintf(stderr,
                         "[inkling2-prof] %s: rnd=%u tok=%u | total=%.2f ms/rnd (%.1f tok/s) | "
                         "bh_dense=%.2f bh_moe=%.2f bh_head=%.2f cpu_attn=%.2f cpu_misc=%.2f ms/rnd\n",
                         tag, rounds, tokens, total_ms * inv, tps,
                         bh_dense_ms * inv, bh_moe_ms * inv, bh_head_ms * inv,
                         cpu_attn_ms * inv, cpu_misc_ms * inv);
        }
    };

    Inkling2Tp4Engine() = default;
    ~Inkling2Tp4Engine() { close(); }

    void close() { tp4_.close(); }
    uint32_t max_ctx() const { return opt_.max_ctx; }
    int32_t eos_token() const { return int32_t(eos_); }
    ProfileStats &prof() { return prof_; }

    static std::string resolve_gguf_path(const std::string &path) {
        namespace fs = std::filesystem;
        if (fs::is_regular_file(path)) return path;
        if (fs::is_directory(path)) {
            std::vector<std::string> cand;
            for (const auto &e : fs::directory_iterator(path)) {
                if (!e.is_regular_file()) continue;
                std::string fn = e.path().filename().string();
                std::string lo = fn;
                for (char &ch : lo) ch = char(std::tolower(static_cast<unsigned char>(ch)));
                if (lo.size() > 5 && lo.substr(lo.size() - 5) == ".gguf" &&
                    lo.find("dspark") == std::string::npos && lo.find("mmproj") == std::string::npos) {
                    cand.push_back(e.path().string());
                }
            }
            std::sort(cand.begin(), cand.end());
            if (!cand.empty()) return cand[0];
        }
        throw std::runtime_error("Inkling2Tp4Engine: no model GGUF found at " + path);
    }

    void open(const uint8_t *fw_bytes, size_t fw_size, const Inkling2Options &opt) {
        const auto t0 = std::chrono::steady_clock::now();
        opt_ = opt;
        if (omp_get_max_threads() > 8) omp_set_num_threads(8);

        const std::string gguf_path = resolve_gguf_path(opt_.pack_path);
        gguf_ = std::make_unique<GgufFile>(gguf_path.c_str());
        const std::string arch(gguf_->string("general.architecture"));
        if (arch != "inkling2_loop") {
            throw std::runtime_error("Inkling2Tp4Engine: expected inkling2_loop GGUF, got " + arch);
        }

        vocab_padded_   = uint32_t(gguf_->integer("inkling2_loop.vocab_size"));
        vocab_unpadded_ = uint32_t(gguf_->integer("inkling2_loop.vocab_size_unpadded"));
        eos_            = uint32_t(gguf_->integer("tokenizer.ggml.eos_token_id"));
        eps_            = float(gguf_->number("inkling2_loop.attention.layer_norm_rms_epsilon"));
        qk_clip_        = float(gguf_->number("inkling2_loop.attention.qk_clip"));
        rel_clip_       = float(gguf_->number("inkling2_loop.attention.relative_clip"));
        log_floor_      = float(gguf_->integer("inkling2_loop.attention.log_scale_floor"));
        log_alpha_      = float(gguf_->number("inkling2_loop.attention.log_scale_alpha"));
        route_scale_    = float(gguf_->number("inkling2_loop.expert_weights_scale"));
        final_softcap_  = float(gguf_->number("inkling2_loop.final_logit_softcapping"));

        // Dense ~210 MiB/ch in BFP8; experts ~3.6 GiB/ch in BFP4 (or ~6.8 GiB/ch in BFP8) -> 100% GDDR6!
        tp4_.open(fw_bytes, fw_size, /*dense_lim_mib=*/480ull);

        auto req_t = [&](const std::string &name) -> const GgufTensor & {
            const GgufTensor *t = gguf_->tensor(name);
            if (!t) throw std::runtime_error("Inkling2Tp4Engine: missing tensor " + name);
            return *t;
        };
        auto to_f32 = [&](const GgufTensor &t, size_t n) -> std::vector<float> {
            std::vector<float> out(n);
            if (t.type == 0u) std::memcpy(out.data(), t.data, n * sizeof(float));
            else ds41_dequant(t.type, t.data, out.data(), int64_t(n));
            return out;
        };

        embd_ = &req_t("token_embd.weight");
        embd_rb_ = ds41_ggml_row_bytes(embd_->type, kDim);
        embd_norm_ = to_f32(req_t("token_embd_norm.weight"), kDim);
        out_norm_  = to_f32(req_t("output_norm.weight"), kDim);
        out_res_q_ = to_f32(req_t("output_res_query.weight"), kDim);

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
                auto sp = pack_strip_fmt(w16.data(), k, fmt, opt_.gsq_opt && fmt == BH_FMT_BFP4, &tp4_.iq3_codebook());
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
                auto sp = pack_strip_fmt(w16.data(), k_chip, fmt, opt_.gsq_opt && fmt == BH_FMT_BFP4, &tp4_.iq3_codebook());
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

        layers_.resize(kPhysLayers);
        for (uint32_t l = 0u; l < kPhysLayers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            LayerW &lw = layers_[l];
            lw.is_swa    = !(l == 5u || l == 11u || l == 17u || l == 23u);
            lw.is_looped = (l >= kCoreStart && l < kCoreEnd);

            // Fused [Q(768) + Gate(768) + Rel(96) + Sink(6->16)] = 1648 rows/chip (103 strips <= 120 tiles -> 0 extra BH latency!),
            // plus K(256) and V(256), all executed in ONE 1-doorbell BH_CMD_EXEC_RING!
            lw.run_qg = upload_dense_4(1648u, kDim, opt_.dense_fmt, [&](uint32_t c) {
                auto q = pack_rows(req_t(p + "attn_q.weight"), c * 768u, 768u, kDim, opt_.dense_fmt);
                auto g = pack_rows(req_t(p + "attn_gate.weight"), c * 768u, 768u, kDim, opt_.dense_fmt);
                auto r = pack_rows(req_t(p + "attn_rel.weight"), c * 96u, 96u, kDim, opt_.dense_fmt);
                // Pack 6 sink rows for chip c into 1 padded 16-row strip
                const GgufTensor &ts = req_t(p + "attn_sink_proj.weight");
                const size_t rb_s = ds41_ggml_row_bytes(ts.type, kDim);
                std::vector<float> w16(16u * kDim, 0.0f);
                const auto *bs = reinterpret_cast<const uint8_t *>(ts.data);
                for (uint32_t rr = 0u; rr < 6u; ++rr) {
                    ds41_dequant(ts.type, bs + size_t(c * 6u + rr) * rb_s, w16.data() + size_t(rr) * kDim, kDim);
                }
                auto sk = pack_strip_fmt(w16.data(), kDim, opt_.dense_fmt, opt_.gsq_opt && opt_.dense_fmt == BH_FMT_BFP4, &tp4_.iq3_codebook());
                q.insert(q.end(), g.begin(), g.end());
                q.insert(q.end(), r.begin(), r.end());
                q.insert(q.end(), sk.begin(), sk.end());
                return q;
            });
            lw.run_k = upload_dense_4(256u, kDim, opt_.dense_fmt, [&](uint32_t c) {
                return pack_rows(req_t(p + "attn_k.weight"), c * 256u, 256u, kDim, opt_.dense_fmt);
            });
            lw.run_v = upload_dense_4(256u, kDim, opt_.dense_fmt, [&](uint32_t c) {
                return pack_rows(req_t(p + "attn_v.weight"), c * 256u, 256u, kDim, opt_.dense_fmt);
            });
            lw.run_wo = upload_dense_4(kDim, 768u, opt_.dense_fmt, [&](uint32_t c) {
                return pack_kshard(req_t(p + "attn_output.weight"), kDim, kQDim, c * 768u, 768u, opt_.dense_fmt);
            });
            lw.run_router = upload_dense_4(kExperts / kChips, kDim, BH_FMT_BFP8, [&](uint32_t c) {
                return pack_rows(req_t(p + "ffn_gate_inp.weight"), c * 32u, 32u, kDim, BH_FMT_BFP8);
            });

            if (lw.is_swa) {
                lw.attn_norm = to_f32(req_t(p + "attn_norm.weight"), kDim);
            } else {
                lw.attn_q_norm = to_f32(req_t(p + "attn_q_inp_norm.weight"), kDim);
                lw.attn_k_norm = to_f32(req_t(p + "attn_k_inp_norm.weight"), kDim);
                lw.attn_v_norm = to_f32(req_t(p + "attn_v_inp_norm.weight"), kDim);
                lw.k_conv_proj = to_f32(req_t(p + "attn_k_conv_proj.weight"), size_t(kConvK) * kKvHeads * kDim);
                lw.v_conv_proj = to_f32(req_t(p + "attn_v_conv_proj.weight"), size_t(kConvK) * kKvHeads * kDim);
            }

            lw.q_clip     = to_f32(req_t(p + "attn_q_clip.weight"), size_t(kHeads) * kHeadDim);
            lw.sink_proj  = to_f32(req_t(p + "attn_sink_proj.weight"), size_t(kHeads) * kDim);
            lw.attn_rel   = to_f32(req_t(p + "attn_rel.weight"), size_t(kHeads) * kRelDim * kDim);
            lw.rel_bias   = to_f32(req_t(p + "attn_rel_bias.weight"), size_t(kRelExtent) * kRelDim);
            lw.rel_clip   = to_f32(req_t(p + "attn_rel_clip.weight"), size_t(kHeads) * kRelDim);

            lw.k_conv         = to_f32(req_t(p + "attn_k_conv.weight"), size_t(kConvK) * kKvDim);
            lw.v_conv         = to_f32(req_t(p + "attn_v_conv.weight"), size_t(kConvK) * kKvDim);
            lw.attn_post_conv = to_f32(req_t(p + "attn_post_conv.weight"), size_t(kConvK) * kDim);
            lw.ffn_post_conv  = to_f32(req_t(p + "ffn_post_conv.weight"), size_t(kConvK) * kDim);

            if (l > 0u) {
                const uint32_t nq = lw.is_swa ? 1u : 3u;
                lw.attn_res_q = to_f32(req_t(p + "attn_res_query.weight"), size_t(nq) * kDim);
            }
            lw.ffn_res_q   = to_f32(req_t(p + "ffn_res_query.weight"), kDim);
            lw.ffn_norm    = to_f32(req_t(p + "ffn_norm.weight"), kDim);
            lw.router_bias = to_f32(req_t(p + "exp_probs_b.bias"), kExperts);

            if (lw.is_looped) {
                lw.loop_msg_q = to_f32(req_t(p + "loop_msg_query.weight"), 4u * kDim);
                const char *names[4] = {"q", "k", "v", "ffn"};
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const std::string cp = p + "loop_" + names[j] + "_ctrl_";
                    lw.ctrl_down[j]   = to_f32(req_t(cp + "down.weight"), size_t(kMsgRank) * 2u * kDim);
                    lw.ctrl_gain[j]   = to_f32(req_t(cp + "gain.weight"), size_t(kDim) * kMsgRank);
                    lw.ctrl_forget[j] = to_f32(req_t(cp + "forget.weight"), size_t(kDim) * kMsgRank);
                }
            }

            lw.t_gu = &req_t(p + "ffn_gate_up_exps.weight");
            lw.t_dn = &req_t(p + "ffn_down_exps.weight");
        }

        // LM Head (201024 / 4 = 50256 rows/chip, exact multiple of 16!)
        const uint32_t vocab_chip = vocab_padded_ / kChips;
        run_lm_head_ = upload_dense_4(vocab_chip, kDim, opt_.dense_fmt, [&](uint32_t c) {
            return pack_rows(req_t("output.weight"), c * vocab_chip, vocab_chip, kDim, opt_.dense_fmt);
        });

        // 100% GDDR6-resident expert pool for all 24 x 128 = 3,072 experts
        const uint32_t total_exp = kPhysLayers * kExperts;
        uint32_t n_hot = 0u, n_cold = 0u;
        tp4_.init_expert_pools(total_exp, kInterPad, kDim, opt_.exp_fmt, opt_.exp_fmt, 100u, n_hot, n_cold);
        if (n_hot + n_cold < total_exp) {
            throw std::runtime_error("Inkling2Tp4Engine: insufficient GDDR6 for 3,072 experts");
        }
        n_hot_ = n_hot;

        const uint32_t s_gu = bh_strip_bytes(opt_.exp_fmt, kDim);
        const uint32_t s_dn = bh_strip_bytes(opt_.exp_fmt, kInterPad);
        const uint32_t gu_strips_c = (2u * kInterPad) / 16u; // 40 strips (20 gate + 20 up)
        const uint32_t dn_strips_c = kDim / 16u;             // 144 strips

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
                const uint32_t l = gid / kExperts;
                const uint32_t e = gid % kExperts;
                const LayerW &lw = layers_[l];
                const size_t rb_gu = ds41_ggml_row_bytes(lw.t_gu->type, kDim);
                const size_t rb_dn = ds41_ggml_row_bytes(lw.t_dn->type, kInter);
                const uint8_t *gu_ptr = reinterpret_cast<const uint8_t *>(lw.t_gu->data) + size_t(e) * (2u * kInter) * rb_gu;
                const uint8_t *dn_ptr = reinterpret_cast<const uint8_t *>(lw.t_dn->data) + size_t(e) * kDim * rb_dn;

                batch[bi].slot = gid;
                for (uint32_t c = 0u; c < kChips; ++c) {
                    batch[bi].gu[c].assign(size_t(gu_strips_c) * s_gu, 0u);
                    batch[bi].dn[c].assign(size_t(dn_strips_c) * s_dn, 0u);
                }

                std::vector<float> w16(16u * kDim);
                const bool use_gsq = opt_.gsq_opt && (opt_.exp_fmt == BH_FMT_BFP4 || opt_.exp_fmt == BH_FMT_BFP2);
                for (uint32_t c = 0u; c < kChips; ++c) {
                    for (uint32_t half = 0u; half < 2u; ++half) {
                        const uint32_t row_base = half * kInter + c * kInterChip;
                        for (uint32_t s = 0u; s < 20u; ++s) {
                            std::fill(w16.begin(), w16.end(), 0.0f);
                            for (uint32_t r = 0u; r < 16u; ++r) {
                                const uint32_t local_r = s * 16u + r;
                                if (local_r < kInterChip) {
                                    ds41_dequant(lw.t_gu->type, gu_ptr + size_t(row_base + local_r) * rb_gu,
                                                 w16.data() + size_t(r) * kDim, kDim);
                                }
                            }
                            auto sp = pack_strip_fmt(w16.data(), kDim, opt_.exp_fmt, use_gsq, &tp4_.iq3_codebook());
                            std::memcpy(batch[bi].gu[c].data() + size_t(half * 20u + s) * s_gu, sp.data(), s_gu);
                        }
                    }
                }
                std::vector<float> row_f(kInter);
                std::array<std::vector<float>, kChips> d16;
                for (uint32_t c = 0u; c < kChips; ++c) d16[c].resize(16u * kInterPad);
                for (uint32_t s = 0u; s < dn_strips_c; ++s) {
                    for (uint32_t c = 0u; c < kChips; ++c) std::fill(d16[c].begin(), d16[c].end(), 0.0f);
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        ds41_dequant(lw.t_dn->type, dn_ptr + size_t(s * 16u + r) * rb_dn, row_f.data(), kInter);
                        for (uint32_t c = 0u; c < kChips; ++c) {
                            std::memcpy(d16[c].data() + size_t(r) * kInterPad,
                                        row_f.data() + size_t(c) * kInterChip, kInterChip * sizeof(float));
                        }
                    }
                    for (uint32_t c = 0u; c < kChips; ++c) {
                        auto sp = pack_strip_fmt(d16[c].data(), kInterPad, opt_.exp_fmt, use_gsq, &tp4_.iq3_codebook());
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

        // Pre-open slot 0 for single-sequence CLI generate()
        slot_open(0u);

        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
                     "[inkling2] READY in %.1f s | 24L -> 48 visits (12L x 3 Looped) | dense=%s exp=%s (3072/3072 GDDR6, %.1f MiB/ch) | vocab=%u/%u eos=%u\n",
                     load_s, bh_gsq::fmt_name(opt_.dense_fmt), bh_gsq::fmt_name(opt_.exp_fmt),
                     double(tp4_.dev(0).dram_used_bytes()) / (1024.0 * 1024.0),
                     vocab_unpadded_, vocab_padded_, eos_);
    }

    // -------------------------------------------------------------------------
    // Per-Sequence State Management (48 visit slots x [KV cache + 4x ShortConv k=4])
    // -------------------------------------------------------------------------
    void slot_open(uint32_t sid) {
        if (sid >= kMaxBatchSlots) throw std::out_of_range("inkling2 slot_open: sid >= 16");
        SeqState &st = seqs_[sid];
        if (!st.initialized) {
            for (uint32_t sl = 0u; sl < kSlots; ++sl) {
                const uint32_t ip = slot_to_phys(sl);
                const bool is_swa = layers_[ip].is_swa;
                const uint32_t init_cap = is_swa ? kSwaWin : std::min(opt_.max_ctx, 2048u);
                st.k_cache[sl].resize(size_t(init_cap) * kKvDim, 0u);
                st.v_cache[sl].resize(size_t(init_cap) * kKvDim, 0u);
                st.kv_cap[sl] = init_cap;
                st.k_hist[sl].resize(size_t(kConvK - 1u) * kKvDim, 0.0f);
                st.v_hist[sl].resize(size_t(kConvK - 1u) * kKvDim, 0.0f);
                st.ap_hist[sl].resize(size_t(kConvK - 1u) * kDim, 0.0f);
                st.fp_hist[sl].resize(size_t(kConvK - 1u) * kDim, 0.0f);
            }
            st.initialized = true;
        }
        for (uint32_t sl = 0u; sl < kSlots; ++sl) {
            std::fill(st.k_hist[sl].begin(), st.k_hist[sl].end(), 0.0f);
            std::fill(st.v_hist[sl].begin(), st.v_hist[sl].end(), 0.0f);
            std::fill(st.ap_hist[sl].begin(), st.ap_hist[sl].end(), 0.0f);
            std::fill(st.fp_hist[sl].begin(), st.fp_hist[sl].end(), 0.0f);
        }
        st.seq_len = 0u;
        st.active = true;
    }

    void slot_free(uint32_t sid) {
        if (sid >= kMaxBatchSlots) return;
        seqs_[sid].active = false;
        seqs_[sid].seq_len = 0u;
    }

    void reset_kv() { slot_open(0u); }

    // -------------------------------------------------------------------------
    // Unified Multi-Sequence Forward Pass (B = 1..16 tokens across ANY slots!)
    // Also powers single-sequence prefill (passing same slot_id sequentially in chunks of 1..8,
    // note: tokens for the SAME slot MUST be processed causally for conv+KV, whereas DIFFERENT
    // slots run 100% in parallel across all 4x Blackhole chips!).
    // -------------------------------------------------------------------------
    void forward_multi_seq(const uint32_t *slot_ids, const int32_t *toks, uint32_t B,
                           bool compute_head, uint32_t *greedy_out,
                           TopKLogits64 *top64_out = nullptr,
                           float sample_temp = 0.0f, float sample_top_p = 1.0f,
                           uint32_t sample_top_k = 0u, float sample_min_p = 0.0f) {
        using Clock = std::chrono::steady_clock;
        if (B == 0u || B > kMaxBatchSlots) throw std::invalid_argument("inkling2 forward_multi_seq: B in 1..16");
        const auto t_all0 = Clock::now();

        // Check if all items are distinct slots (multi-seq decode) or same slot (sequential prefill chunk)
        bool all_distinct = true;
        for (uint32_t i = 0u; i < B && all_distinct; ++i) {
            for (uint32_t j = i + 1u; j < B; ++j) {
                if (slot_ids[i] == slot_ids[j]) { all_distinct = false; break; }
            }
        }
        uint32_t pos_arr[kMaxBatchSlots];
        if (all_distinct) {
            for (uint32_t b = 0u; b < B; ++b) pos_arr[b] = seqs_[slot_ids[b]].seq_len;
        } else {
            // Sequential tokens for the same slot (prefill batch): assign pos = seq_len + 0, 1, ..., B-1!
            uint32_t cur_pos[kMaxBatchSlots];
            for (uint32_t s = 0u; s < kMaxBatchSlots; ++s) cur_pos[s] = seqs_[s].seq_len;
            for (uint32_t b = 0u; b < B; ++b) pos_arr[b] = cur_pos[slot_ids[b]]++;
        }

        // 1. Input embeddings + token_embd_norm
        std::vector<float> cur(size_t(B) * kDim);
        float tau_arr[kMaxBatchSlots];
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t tok = uint32_t(toks[b]);
            ds41_dequant(embd_->type, reinterpret_cast<const uint8_t *>(embd_->data) + size_t(tok) * embd_rb_,
                         cur.data() + size_t(b) * kDim, kDim);
            rms_norm_f32_avx512(cur.data() + size_t(b) * kDim, embd_norm_.data(), cur.data() + size_t(b) * kDim, kDim, eps_);
            const float ratio = std::max(1.0f, float(pos_arr[b] + 1u) / log_floor_);
            tau_arr[b] = 1.0f + log_alpha_ * std::log(ratio);
        }

        // BlockAttnRes normalized block stacks (each entry is B x kDim already weightless-RMSNormed!)
        std::vector<std::vector<float>> blocks_norm;
        blocks_norm.reserve(8u);

        auto run_visit = [&](uint32_t sl, uint32_t ip,
                             const std::vector<std::vector<float>> *bank_norm,
                             const std::vector<float> *bank_out_norm) {
            const LayerW &lw = layers_[ip];
            const bool has_msg = (bank_norm != nullptr);
            std::vector<float> inpSA = cur;

            // Compute cross-pass messages[4][B][kDim] if pass > 0
            std::array<std::vector<float>, 4u> msgs;
            if (has_msg) {
                const auto tc = Clock::now();
                mix_depth_multi(*bank_norm, *bank_out_norm, lw.loop_msg_q.data(), 4u, B, msgs.data());
                prof_.cpu_misc_ms += ms_since(tc);
            }

            // Attention inputs[0..2] (B x kDim each)
            std::array<std::vector<float>, 3u> inp_qkv;
            std::array<std::vector<uint16_t>, 3u> inp_bf16;
            bool shared_qkv = lw.is_swa && !has_msg;
            {
                const auto tc = Clock::now();
                if (ip > 0u) {
                    const uint32_t nq = lw.is_swa ? 1u : 3u;
                    std::vector<float> cur_n(size_t(B) * kDim);
                    rms_norm_noweight_batch(cur.data(), cur_n.data(), B);
                    mix_depth_multi(blocks_norm, cur_n, lw.attn_res_q.data(), nq, B, inp_qkv.data());
                    if (lw.is_swa) {
                        inp_qkv[1] = inp_qkv[0];
                        inp_qkv[2] = inp_qkv[0];
                    }
                } else {
                    inp_qkv[0] = cur;
                    inp_qkv[1] = cur;
                    inp_qkv[2] = cur;
                }
                if (has_msg) {
                    for (uint32_t j = 0u; j < 3u; ++j) {
                        apply_loop_control(inp_qkv[j].data(), msgs[j].data(), lw, j, B);
                    }
                }
                if (shared_qkv) {
                    inp_bf16[0].resize(size_t(B) * kDim);
                    for (uint32_t b = 0u; b < B; ++b) {
                        rms_norm_f32_avx512(inp_qkv[0].data() + size_t(b) * kDim, lw.attn_norm.data(),
                                            inp_qkv[0].data() + size_t(b) * kDim, kDim, eps_);
                        f32_to_bf16_avx512(inp_qkv[0].data() + size_t(b) * kDim, inp_bf16[0].data() + size_t(b) * kDim, kDim);
                    }
                    inp_qkv[1] = inp_qkv[0];
                    inp_qkv[2] = inp_qkv[0];
                    inp_bf16[1] = inp_bf16[0];
                    inp_bf16[2] = inp_bf16[0];
                } else {
                    const float *wn[3] = {
                        lw.is_swa ? lw.attn_norm.data() : lw.attn_q_norm.data(),
                        lw.is_swa ? lw.attn_norm.data() : lw.attn_k_norm.data(),
                        lw.is_swa ? lw.attn_norm.data() : lw.attn_v_norm.data()
                    };
                    for (uint32_t j = 0u; j < 3u; ++j) {
                        inp_bf16[j].resize(size_t(B) * kDim);
                        for (uint32_t b = 0u; b < B; ++b) {
                            rms_norm_f32_avx512(inp_qkv[j].data() + size_t(b) * kDim, wn[j],
                                                inp_qkv[j].data() + size_t(b) * kDim, kDim, eps_);
                            f32_to_bf16_avx512(inp_qkv[j].data() + size_t(b) * kDim, inp_bf16[j].data() + size_t(b) * kDim, kDim);
                        }
                    }
                }
                prof_.cpu_misc_ms += ms_since(tc);
            }

            // 4x Blackhole TP=4: Q+Gate+Rel+Sink(1648/ch), K(256/ch), V(256/ch) in 1-doorbell EXEC_RING!
            std::vector<float> qg_out(size_t(B) * kChips * 1648u);
            std::vector<float> k_raw(size_t(B) * kKvDim);
            std::vector<float> v_raw(size_t(B) * kKvDim);
            {
                const auto td = Clock::now();
                exec_qkv_ring_tp4(lw, inp_bf16[0].data(), inp_bf16[1].data(), inp_bf16[2].data(), B,
                                  qg_out.data(), k_raw.data(), v_raw.data());
                prof_.bh_dense_ms += ms_since(td);
            }

            // CPU: K/V ShortConv (static + global dynamic), Q/K/R L2-clip, V RMSNorm, RelPos Attention, Gate!
            std::vector<uint16_t> gated_bf16(size_t(B) * kQDim);
            {
                const auto ta = Clock::now();
                std::vector<float> q_all(size_t(B) * kQDim);
                std::vector<float> g_all(size_t(B) * kQDim);
                std::vector<float> r_all(size_t(B) * kHeads * kRelDim);
                std::vector<float> sinks_all(size_t(B) * kHeads);

                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t sid = slot_ids[b];
                    const uint32_t pos = pos_arr[b];
                    SeqState &st = seqs_[sid];

                    // Reassemble Q, Gate, Rel, Sinks from 4 chips (0 CPU GEMV!)
                    float *qb = q_all.data() + size_t(b) * kQDim;
                    float *gb = g_all.data() + size_t(b) * kQDim;
                    float *rb = r_all.data() + size_t(b) * kHeads * kRelDim;
                    float *sb = sinks_all.data() + size_t(b) * kHeads;
                    for (uint32_t c = 0u; c < kChips; ++c) {
                        const float *sc = qg_out.data() + (size_t(b) * kChips + c) * 1648u;
                        std::memcpy(qb + c * 768u, sc, 768u * sizeof(float));
                        std::memcpy(gb + c * 768u, sc + 768u, 768u * sizeof(float));
                        std::memcpy(rb + c * 96u,  sc + 1536u, 96u * sizeof(float));
                        std::memcpy(sb + c * 6u,   sc + 1632u, 6u * sizeof(float));
                    }

                    // Dynamic taps for global K, V
                    alignas(64) float dyn_k[kConvK * kKvHeads], dyn_v[kConvK * kKvHeads];
                    const float *dk_ptr = nullptr, *dv_ptr = nullptr;
                    if (!lw.is_swa) {
                        const float *xk = inp_qkv[1].data() + size_t(b) * kDim;
                        const float *xv = inp_qkv[2].data() + size_t(b) * kDim;
                        for (uint32_t r = 0u; r < kConvK * kKvHeads; ++r) {
                            dyn_k[r] = dot_f32_avx512(lw.k_conv_proj.data() + size_t(r) * kDim, xk, kDim);
                            dyn_v[r] = dot_f32_avx512(lw.v_conv_proj.data() + size_t(r) * kDim, xv, kDim);
                        }
                        dk_ptr = dyn_k;
                        dv_ptr = dyn_v;
                    }

                    alignas(64) float k_conv_out[kKvDim], v_conv_out[kKvDim];
                    shortconv_step(k_raw.data() + size_t(b) * kKvDim, lw.k_conv.data(), dk_ptr,
                                   st.k_hist[sl].data(), kKvDim, kKvHeads, k_conv_out);
                    shortconv_step(v_raw.data() + size_t(b) * kKvDim, lw.v_conv.data(), dv_ptr,
                                   st.v_hist[sl].data(), kKvDim, kKvHeads, v_conv_out);

                    // K L2-clip & V weightless RMSNorm -> store BF16 in slot KV cache
                    for (uint32_t kh = 0u; kh < kKvHeads; ++kh) {
                        l2_clip_inplace(k_conv_out + kh * kHeadDim, nullptr, kHeadDim, qk_clip_);
                        rms_norm_noweight_vec(v_conv_out + kh * kHeadDim, kHeadDim, eps_);
                    }
                    ensure_slot_kv_cap(st, sl, pos + 1u, lw.is_swa);
                    const uint32_t kv_idx = lw.is_swa ? (pos % kSwaWin) : pos;
                    f32_to_bf16_avx512(k_conv_out, st.k_cache[sl].data() + size_t(kv_idx) * kKvDim, kKvDim);
                    f32_to_bf16_avx512(v_conv_out, st.v_cache[sl].data() + size_t(kv_idx) * kKvDim, kKvDim);

                    // Q & R L2-clip + global log-scale tau
                    for (uint32_t h = 0u; h < kHeads; ++h) {
                        l2_clip_inplace(qb + h * kHeadDim, lw.q_clip.data() + h * kHeadDim, kHeadDim, qk_clip_);
                        l2_clip_inplace(rb + h * kRelDim, lw.rel_clip.data() + h * kRelDim, kRelDim, rel_clip_);
                        if (!lw.is_swa && tau_arr[b] != 1.0f) {
                            const float t = tau_arr[b];
                            for (uint32_t d = 0u; d < kHeadDim; ++d) qb[h * kHeadDim + d] *= t;
                            for (uint32_t d = 0u; d < kRelDim; ++d) rb[h * kRelDim + d] *= t;
                        }
                    }
                }

                // 2. Parallel No-RoPE Relative-Position GQA Attention across (B x 24 heads)
                const float kq_scale = 1.0f / std::sqrt(float(kHeadDim));
                const uint32_t total_jobs = B * kHeads;
                #pragma omp parallel for schedule(static)
                for (uint32_t job = 0u; job < total_jobs; ++job) {
                    const uint32_t b = job / kHeads;
                    const uint32_t h = job % kHeads;
                    const uint32_t kh = h / 3u;
                    const uint32_t sid = slot_ids[b];
                    const uint32_t pos_q = pos_arr[b];
                    const SeqState &st = seqs_[sid];

                    const float *qh = q_all.data() + size_t(b) * kQDim + h * kHeadDim;
                    const float *rh = r_all.data() + size_t(b) * kHeads * kRelDim + h * kRelDim;
                    const float sink_t = sinks_all[size_t(b) * kHeads + h];

                    const uint32_t k_start = (lw.is_swa && pos_q + 1u > kSwaWin) ? (pos_q + 1u - kSwaWin) : 0u;
                    const uint32_t n_kv = pos_q - k_start + 1u;

                    // Precompute relative biases for dist < kRelExtent (only up to min(n_kv, kRelExtent))
                    const uint32_t n_rel_dist = std::min(n_kv, kRelExtent);
                    float rel_b[kRelExtent];
                    for (uint32_t dist = 0u; dist < n_rel_dist; ++dist) {
                        const float *br = lw.rel_bias.data() + size_t(dist) * kRelDim;
                        float s = 0.0f;
                        for (uint32_t d = 0u; d < kRelDim; ++d) s += rh[d] * br[d];
                        rel_b[dist] = s;
                    }

                    // Online softmax with virtual zero sink (logit_sink = 0.0f, all key logits shifted by -sink_t!)
                    float m = 0.0f;
                    float den = 1.0f; // exp(0 - 0) for virtual sink
                    alignas(64) float acc[kHeadDim]{};
                    alignas(64) float kf[kHeadDim], vf[kHeadDim];

                    for (uint32_t p = k_start; p <= pos_q; ++p) {
                        const uint32_t kv_idx = lw.is_swa ? (p % kSwaWin) : p;
                        const uint16_t *kp = st.k_cache[sl].data() + size_t(kv_idx) * kKvDim + kh * kHeadDim;
                        const uint16_t *vp = st.v_cache[sl].data() + size_t(kv_idx) * kKvDim + kh * kHeadDim;
                        bf16_to_f32_avx512(kp, kf, kHeadDim);
                        const uint32_t dist = pos_q - p;
                        const float bias_d = (dist < kRelExtent) ? rel_b[dist] : 0.0f;
                        const float lg = dot_f32_avx512(qh, kf, kHeadDim) * kq_scale + bias_d - sink_t;

                        bf16_to_f32_avx512(vp, vf, kHeadDim);
                        if (lg > m) {
                            const float sc = std::exp(m - lg);
                            den = den * sc + 1.0f;
                            for (uint32_t d = 0u; d < kHeadDim; ++d) acc[d] = acc[d] * sc + vf[d];
                            m = lg;
                        } else {
                            const float w = std::exp(lg - m);
                            den += w;
                            for (uint32_t d = 0u; d < kHeadDim; ++d) acc[d] += w * vf[d];
                        }
                    }
                    const float inv_den = 1.0f / den;
                    const float *gh = g_all.data() + size_t(b) * kQDim + h * kHeadDim;
                    for (uint32_t d = 0u; d < kHeadDim; ++d) {
                        acc[d] = (acc[d] * inv_den) * (1.0f / (1.0f + std::exp(-gh[d])));
                    }
                    f32_to_bf16_avx512(acc, gated_bf16.data() + size_t(b) * kQDim + h * kHeadDim, kHeadDim);
                }
                prof_.cpu_attn_ms += ms_since(ta);
            }

            // 4x Blackhole TP=4: K-sharded attn_output [2304 x 768/ch]
            std::vector<float> y_f(size_t(B) * kDim);
            {
                const auto td = Clock::now();
                tp4_.exec_kshard_to_f32(lw.run_wo, gated_bf16.data(), kQDim, kDim, B, y_f.data());
                prof_.bh_dense_ms += ms_since(td);
            }

            // Post-attn ShortConv + BlockAttnRes block boundary + FFN mix + loop control + FFN norm
            std::vector<float> ffn_inp(size_t(B) * kDim);
            std::vector<uint16_t> x_bf16(size_t(B) * kDim);
            {
                const auto tc = Clock::now();
                for (uint32_t b = 0u; b < B; ++b) {
                    SeqState &st = seqs_[slot_ids[b]];
                    alignas(64) float pc[kDim];
                    shortconv_step(y_f.data() + size_t(b) * kDim, lw.attn_post_conv.data(), nullptr,
                                   st.ap_hist[sl].data(), kDim, 1u, pc);
                    if ((ip % kBlockSize) == 0u) {
                        std::memcpy(ffn_inp.data() + size_t(b) * kDim, pc, kDim * sizeof(float));
                    } else {
                        const float *sa = inpSA.data() + size_t(b) * kDim;
                        float *fi = ffn_inp.data() + size_t(b) * kDim;
                        for (uint32_t d = 0u; d < kDim; ++d) fi[d] = sa[d] + pc[d];
                    }
                }
                if ((ip % kBlockSize) == 0u) {
                    std::vector<float> inpSA_n(size_t(B) * kDim);
                    rms_norm_noweight_batch(inpSA.data(), inpSA_n.data(), B);
                    blocks_norm.push_back(std::move(inpSA_n));
                }

                std::vector<float> fi_n(size_t(B) * kDim);
                rms_norm_noweight_batch(ffn_inp.data(), fi_n.data(), B);
                std::vector<float> ffn_x;
                mix_depth_multi(blocks_norm, fi_n, lw.ffn_res_q.data(), 1u, B, &ffn_x);
                if (has_msg) {
                    apply_loop_control(ffn_x.data(), msgs[3].data(), lw, 3u, B);
                }
                for (uint32_t b = 0u; b < B; ++b) {
                    rms_norm_f32_to_bf16_avx512(ffn_x.data() + size_t(b) * kDim, lw.ffn_norm.data(),
                                                x_bf16.data() + size_t(b) * kDim, kDim, eps_);
                }
                prof_.cpu_misc_ms += ms_since(tc);
            }

            // 4x Blackhole TP=4: Router (BFP8) + Hardware-SFPU SITU 128E top-8 MoE (BH_MOE_FLAG_ACT_SITU!)
            std::vector<float> rtr_lg(size_t(B) * kExperts);
            {
                const auto td = Clock::now();
                tp4_.exec_col_to_f32(lw.run_router, x_bf16.data(), kDim, kExperts / kChips, B, rtr_lg.data());
                prof_.bh_dense_ms += ms_since(td);
            }

            BhMoeExpertEntry ment[128];
            uint32_t n_ment = 0u;
            const uint32_t hot_st = tp4_.hot_pool(0).slot_stride;
            const uint32_t cold_st = tp4_.n_cold_slots() ? tp4_.cold_pool(0).slot_stride : 0u;
            {
                const auto tc = Clock::now();
                int16_t gmap[kExperts];
                std::memset(gmap, 0xFF, sizeof(gmap));
                uint32_t ids[kTopK];
                float wts[kTopK];
                for (uint32_t b = 0u; b < B; ++b) {
                    route_topk_sigmoid_eps(rtr_lg.data() + size_t(b) * kExperts, lw.router_bias.data(),
                                           kExperts, kTopK, ids, wts);
                    for (uint32_t q = 0u; q < kTopK; ++q) {
                        const uint32_t e = ids[q];
                        const uint32_t gid = ip * kExperts + e;
                        int16_t idx = gmap[e];
                        if (idx < 0) {
                            idx = int16_t(n_ment++);
                            gmap[e] = idx;
                            auto &en = ment[idx];
                            en = BhMoeExpertEntry{};
                            const bool is_hot = (gid < n_hot_);
                            en.run_gu = is_hot ? Tp4Accel::kRunHotGu : Tp4Accel::kRunColdGu;
                            en.run_dn = is_hot ? Tp4Accel::kRunHotDn : Tp4Accel::kRunColdDn;
                            const uint32_t sl_e = is_hot ? gid : (gid - n_hot_);
                            const uint32_t st_e = is_hot ? hot_st : cold_st;
                            en.dram_delta_gu = sl_e * st_e;
                            en.dram_delta_dn = sl_e * st_e;
                        }
                        auto &en = ment[idx];
                        en.tok_idx[en.n_tok] = uint8_t(b);
                        en.weight[en.n_tok] = wts[q] * route_scale_;
                        ++en.n_tok;
                    }
                }
                prof_.cpu_misc_ms += ms_since(tc);
            }
            {
                const auto tm = Clock::now();
                tp4_.exec_moe_layer_tp4(x_bf16.data(), B, ment, n_ment, y_f.data(), 0.0f, nullptr,
                                        kDim, BH_MOE_FLAG_ACT_SITU);
                prof_.bh_moe_ms += ms_since(tm);
            }

            // Post-FFN ShortConv + Residual add
            {
                const auto tc = Clock::now();
                for (uint32_t b = 0u; b < B; ++b) {
                    SeqState &st = seqs_[slot_ids[b]];
                    alignas(64) float pc[kDim];
                    shortconv_step(y_f.data() + size_t(b) * kDim, lw.ffn_post_conv.data(), nullptr,
                                   st.fp_hist[sl].data(), kDim, 1u, pc);
                    const float *fi = ffn_inp.data() + size_t(b) * kDim;
                    float *ct = cur.data() + size_t(b) * kDim;
                    for (uint32_t d = 0u; d < kDim; ++d) ct[d] = fi[d] + pc[d];
                }
                prof_.cpu_misc_ms += ms_since(tc);
            }
        };

        // ---- Execute Exact 48-Visit Schedule (inkling2-loop.cpp:87-122) ----
        // 1. Prelude: ip = 0..5
        for (uint32_t ip = 0u; ip < kCoreStart; ++ip) {
            run_visit(ip, ip, nullptr, nullptr);
        }

        // 2. Looped Core: ip = 6..17 x 3 passes
        const std::vector<float> prelude = cur;
        const std::vector<std::vector<float>> prelude_blocks = blocks_norm;
        for (uint32_t pass = 0u; pass < kPasses; ++pass) {
            std::vector<std::vector<float>> bank_norm;
            std::vector<float> bank_out_norm;
            if (pass > 0u) {
                for (size_t idx = prelude_blocks.size() + 1u; idx < blocks_norm.size(); ++idx) {
                    bank_norm.push_back(blocks_norm[idx]);
                }
                bank_out_norm.resize(size_t(B) * kDim);
                rms_norm_noweight_batch(cur.data(), bank_out_norm.data(), B);
                cur = prelude;
                blocks_norm = prelude_blocks;
            }
            for (uint32_t ip = kCoreStart; ip < kCoreEnd; ++ip) {
                const uint32_t sl = (pass == 0u) ? ip : (kPhysLayers + (pass - 1u) * (kCoreEnd - kCoreStart) + (ip - kCoreStart));
                run_visit(sl, ip, pass > 0u ? &bank_norm : nullptr, pass > 0u ? &bank_out_norm : nullptr);
            }
        }

        // 3. Epilogue: ip = 18..23
        for (uint32_t ip = kCoreEnd; ip < kPhysLayers; ++ip) {
            run_visit(ip, ip, nullptr, nullptr);
        }

        // Advance seq_len for all touched slots
        if (all_distinct) {
            for (uint32_t b = 0u; b < B; ++b) seqs_[slot_ids[b]].seq_len = pos_arr[b] + 1u;
        } else {
            for (uint32_t b = 0u; b < B; ++b) {
                if (pos_arr[b] + 1u > seqs_[slot_ids[b]].seq_len) seqs_[slot_ids[b]].seq_len = pos_arr[b] + 1u;
            }
        }

        // 4. Final Output BlockAttnRes + output_norm + 4-chip LM Head + softcap(30) + unpadded vocab truncation!
        if (compute_head) {
            const auto th = Clock::now();
            std::vector<float> cur_n(size_t(B) * kDim);
            rms_norm_noweight_batch(cur.data(), cur_n.data(), B);
            std::vector<float> out_mix;
            mix_depth_multi(blocks_norm, cur_n, out_res_q_.data(), 1u, B, &out_mix);
            std::vector<uint16_t> x_bf16(size_t(B) * kDim);
            for (uint32_t b = 0u; b < B; ++b) {
                rms_norm_f32_to_bf16_avx512(out_mix.data() + size_t(b) * kDim, out_norm_.data(),
                                            x_bf16.data() + size_t(b) * kDim, kDim, eps_);
            }

            // Note: tanh(x / 30) * 30 is strictly monotone -> argmax is invariant to softcap,
            // ONLY need to restrict argmax/sampling to [0 .. vocab_unpadded_ - 1]!
            const uint32_t vocab_chip = vocab_padded_ / kChips;
            std::vector<uint16_t> logits_bf16(size_t(B) * vocab_padded_);
            tp4_.exec_col_bf16(run_lm_head_, x_bf16.data(), kDim, vocab_chip, B, logits_bf16.data());
            for (uint32_t b = 0u; b < B; ++b) {
                const uint16_t *lb = logits_bf16.data() + size_t(b) * vocab_padded_;
                if (top64_out != nullptr && sample_temp > 0.0f) {
                    std::vector<float> lf(vocab_unpadded_);
                    bf16_to_f32_avx512(lb, lf.data(), vocab_unpadded_);
                    if (final_softcap_ > 0.0f) {
                        const float inv_c = 1.0f / final_softcap_;
                        for (uint32_t i = 0u; i < vocab_unpadded_; ++i) {
                            lf[i] = final_softcap_ * std::tanh(lf[i] * inv_c);
                        }
                    }
                    top64_out[b].extract_top64_from_f32(lf.data(), vocab_unpadded_, sample_temp,
                                                        sample_top_p, sample_top_k, sample_min_p);
                }
                if (greedy_out != nullptr) {
                    float bv = -1e30f;
                    greedy_out[b] = argmax_bf16_avx512(lb, vocab_unpadded_, bv);
                }
            }
            prof_.bh_head_ms += ms_since(th);
        }

        prof_.total_ms += ms_since(t_all0);
        prof_.rounds++;
        prof_.tokens += B;
    }

    // Single-sequence prefill + autoregressive generate() (supports CLI --prompts & --serve GEN)
    GenStats generate(const std::vector<int32_t> &prompt_ids, uint32_t max_new,
                      const SamplingParams &sp = SamplingParams{},
                      const std::function<bool(int32_t)> &on_token = nullptr,
                      const std::vector<int32_t> &stop_ids = {}) {
        using Clock = std::chrono::steady_clock;
        GenStats st{};
        if (prompt_ids.empty() || max_new == 0u) return st;

        auto is_stop = [&](int32_t tok) {
            if (tok == int32_t(eos_)) return true;
            for (int32_t s : stop_ids) if (tok == s) return true;
            return false;
        };

        slot_open(0u);
        uint64_t rng = sp.seeded ? sp.seed : 0x9E3779B97F4A7C15ull;

        const auto tp0 = Clock::now();
        uint32_t first_tok = 0u;
        TopKLogits64 top64[8]{};
        const uint32_t n_p = uint32_t(prompt_ids.size());
        constexpr uint32_t kPfChunk = 6u; // fits 1-doorbell QG/K/V EXEC_RING + BH_CMD_MOE_LAYER!
        for (uint32_t p = 0u; p < n_p; p += kPfChunk) {
            const uint32_t ch = std::min(kPfChunk, n_p - p);
            const bool last = (p + ch == n_p);
            uint32_t sids[8]{};
            uint32_t g_arr[8]{};
            forward_multi_seq(sids, prompt_ids.data() + p, ch, last, last ? g_arr : nullptr,
                              (last && sp.temperature > 0.0) ? top64 : nullptr,
                              float(sp.temperature), float(sp.top_p), uint32_t(sp.top_k), float(sp.min_p));
            if (last) {
                first_tok = (sp.temperature > 0.0 && top64[ch - 1u].count > 0u)
                                ? top64[ch - 1u].sample(rng)
                                : g_arr[ch - 1u];
            }
        }
        st.prefill_ms = ms_since(tp0);

        if (is_stop(int32_t(first_tok))) {
            st.hit_eos = true;
            return st;
        }
        st.generated.push_back(int32_t(first_tok));
        if (on_token && !on_token(int32_t(first_tok))) return st;

        const auto td0 = Clock::now();
        int32_t cur_tok = int32_t(first_tok);
        for (uint32_t step = 1u; step < max_new; ++step) {
            uint32_t sid = 0u, g = 0u;
            TopKLogits64 t64{};
            forward_multi_seq(&sid, &cur_tok, 1u, true, &g,
                              sp.temperature > 0.0 ? &t64 : nullptr,
                              float(sp.temperature), float(sp.top_p), uint32_t(sp.top_k), float(sp.min_p));
            int32_t nt = (sp.temperature > 0.0 && t64.count > 0u) ? int32_t(t64.sample(rng)) : int32_t(g);
            if (is_stop(nt)) {
                st.hit_eos = true;
                break;
            }
            st.generated.push_back(nt);
            cur_tok = nt;
            if (on_token && !on_token(nt)) break;
        }
        st.decode_ms = ms_since(td0);
        return st;
    }

    // Continuous Batching Benchmark (B = 1..16 concurrent requests)
    BatchBenchResult run_continuous_batch_bench(const std::vector<std::vector<int32_t>> &prompts,
                                                uint32_t B, uint32_t max_new) {
        using Clock = std::chrono::steady_clock;
        BatchBenchResult res{};
        res.B = B;
        res.generated.resize(B);
        std::vector<int32_t> cur_toks(B, 0);
        std::vector<bool> done(B, false);

        const auto tp0 = Clock::now();
        for (uint32_t b = 0u; b < B; ++b) {
            slot_open(b);
            const auto &pr = prompts[b % prompts.size()];
            const uint32_t n_p = uint32_t(pr.size());
            uint32_t first_tok = 0u;
            for (uint32_t p = 0u; p < n_p; p += 6u) {
                const uint32_t ch = std::min(6u, n_p - p);
                const bool last = (p + ch == n_p);
                uint32_t sids[8]; for (uint32_t i = 0u; i < ch; ++i) sids[i] = b;
                uint32_t g_arr[8]{};
                forward_multi_seq(sids, pr.data() + p, ch, last, last ? g_arr : nullptr);
                if (last) first_tok = g_arr[ch - 1u];
            }
            if (int32_t(first_tok) == int32_t(eos_)) {
                done[b] = true;
            } else {
                res.generated[b].push_back(int32_t(first_tok));
                cur_toks[b] = int32_t(first_tok);
                ++res.total_gen_tokens;
            }
        }
        res.prefill_ms = ms_since(tp0);

        const auto td0 = Clock::now();
        uint32_t dec_toks = 0u;
        for (uint32_t step = 1u; step < max_new; ++step) {
            uint32_t sids[kMaxBatchSlots], map[kMaxBatchSlots];
            int32_t toks[kMaxBatchSlots];
            uint32_t n_act = 0u;
            for (uint32_t b = 0u; b < B; ++b) {
                if (!done[b]) { sids[n_act] = b; toks[n_act] = cur_toks[b]; map[n_act] = b; ++n_act; }
            }
            if (n_act == 0u) break;
            uint32_t g_out[kMaxBatchSlots]{};
            forward_multi_seq(sids, toks, n_act, true, g_out);
            for (uint32_t i = 0u; i < n_act; ++i) {
                const uint32_t b = map[i];
                const int32_t nt = int32_t(g_out[i]);
                ++dec_toks;
                if (nt == int32_t(eos_)) {
                    done[b] = true;
                    slot_free(b);
                } else {
                    res.generated[b].push_back(nt);
                    cur_toks[b] = nt;
                    ++res.total_gen_tokens;
                }
            }
        }
        res.decode_ms = ms_since(td0);
        for (uint32_t b = 0u; b < B; ++b) slot_free(b);
        res.agg_tok_s = (res.decode_ms > 0.0) ? (1000.0 * double(dec_toks) / res.decode_ms) : 0.0;
        res.user_tok_s = res.agg_tok_s / double(B);
        return res;
    }

private:
    static double ms_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    static uint32_t slot_to_phys(uint32_t sl) {
        return (sl < kPhysLayers) ? sl : (kCoreStart + (sl - kPhysLayers) % (kCoreEnd - kCoreStart));
    }

    struct LayerW {
        bool is_swa = true;
        bool is_looped = false;
        uint32_t run_qg = 0u, run_k = 0u, run_v = 0u, run_wo = 0u, run_router = 0u;
        std::vector<float> attn_norm, attn_q_norm, attn_k_norm, attn_v_norm;
        std::vector<float> k_conv_proj, v_conv_proj;
        std::vector<float> q_clip, sink_proj, attn_rel, rel_bias, rel_clip;
        std::vector<float> k_conv, v_conv, attn_post_conv, ffn_post_conv;
        std::vector<float> attn_res_q, ffn_res_q, ffn_norm, router_bias;
        std::vector<float> loop_msg_q;
        std::array<std::vector<float>, 4u> ctrl_down, ctrl_gain, ctrl_forget;
        const GgufTensor *t_gu = nullptr, *t_dn = nullptr;
    };

    struct SeqState {
        bool initialized = false;
        bool active = false;
        uint32_t seq_len = 0u;
        std::array<std::vector<uint16_t>, kSlots> k_cache, v_cache;
        std::array<uint32_t, kSlots> kv_cap{};
        // ShortConv1d causal history: (kConvK - 1) = 3 previous samples per channel (lazily allocated)
        std::array<std::vector<float>, kSlots> k_hist, v_hist;
        std::array<std::vector<float>, kSlots> ap_hist, fp_hist;
    };

    static void rms_norm_noweight_vec(float *x, uint32_t n, float eps) {
        const float ss = dot_f32_avx512(x, x, n);
        const float sc = 1.0f / std::sqrt(ss / float(n) + eps);
        for (uint32_t i = 0u; i < n; ++i) x[i] *= sc;
    }

    static void rms_norm_noweight_batch(const float *src, float *dst, uint32_t B) {
        for (uint32_t b = 0u; b < B; ++b) {
            const float *s = src + size_t(b) * kDim;
            float *d = dst + size_t(b) * kDim;
            const float ss = dot_f32_avx512(s, s, kDim);
            const float sc = 1.0f / std::sqrt(ss / float(kDim) + 1e-6f);
            for (uint32_t i = 0u; i < kDim; ++i) d[i] = s[i] * sc;
        }
    }

    static void l2_clip_inplace(float *x, const float *scale, uint32_t n, float thresh) {
        if (scale) {
            for (uint32_t i = 0u; i < n; ++i) x[i] *= scale[i];
        }
        const float n2 = dot_f32_avx512(x, x, n);
        if (n2 > thresh * thresh) {
            const float f = thresh / std::sqrt(n2);
            for (uint32_t i = 0u; i < n; ++i) x[i] *= f;
        }
    }

    // Exact inkling2.cpp mix(): weighted sum of weightless-RMSNormed states [blocks..., cur_norm]
    static void mix_depth_multi(const std::vector<std::vector<float>> &blocks_norm,
                                const std::vector<float> &cur_norm,
                                const float *queries, uint32_t n_q, uint32_t B,
                                std::vector<float> *outs) {
        const size_t nb = blocks_norm.size();
        const size_t m = nb + 1u;
        const float inv_sqrt_d = 1.0f / std::sqrt(float(kDim));
        for (uint32_t q = 0u; q < n_q; ++q) {
            outs[q].assign(size_t(B) * kDim, 0.0f);
            const float *qw = queries + size_t(q) * kDim;
            for (uint32_t b = 0u; b < B; ++b) {
                float sc[16];
                float mx = -1e30f;
                for (size_t j = 0u; j < m; ++j) {
                    const float *sv = (j < nb ? blocks_norm[j].data() : cur_norm.data()) + size_t(b) * kDim;
                    sc[j] = dot_f32_avx512(sv, qw, kDim) * inv_sqrt_d;
                    if (sc[j] > mx) mx = sc[j];
                }
                float sum = 0.0f;
                for (size_t j = 0u; j < m; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                const float inv_s = 1.0f / sum;
                float *dst = outs[q].data() + size_t(b) * kDim;
                for (size_t j = 0u; j < m; ++j) {
                    const float w = sc[j] * inv_s;
                    const float *sv = (j < nb ? blocks_norm[j].data() : cur_norm.data()) + size_t(b) * kDim;
                    for (uint32_t d = 0u; d < kDim; ++d) dst[d] += w * sv[d];
                }
            }
        }
    }

    // Exact inkling2.cpp control(): (1 - forget)*cur + gain*message (8-core OpenMP AVX-512!)
    static void apply_loop_control(float *cur, const float *msg, const LayerW &lw, uint32_t ctrl, uint32_t B) {
        const float *w_dn = lw.ctrl_down[ctrl].data();
        const float *w_gn = lw.ctrl_gain[ctrl].data();
        const float *w_fg = lw.ctrl_forget[ctrl].data();
        alignas(64) float gate_in[kMaxBatchSlots][2u * kDim];
        alignas(64) float g64[kMaxBatchSlots][kMsgRank];
        for (uint32_t b = 0u; b < B; ++b) {
            const float *c = cur + size_t(b) * kDim;
            const float *m = msg + size_t(b) * kDim;
            const float sc_c = 1.0f / std::sqrt(dot_f32_avx512(c, c, kDim) / float(kDim) + 1e-6f);
            const float sc_m = 1.0f / std::sqrt(dot_f32_avx512(m, m, kDim) / float(kDim) + 1e-6f);
            for (uint32_t d = 0u; d < kDim; ++d) {
                gate_in[b][d] = c[d] * sc_c;
                gate_in[b][kDim + d] = m[d] * sc_m;
            }
        }
        #pragma omp parallel
        {
            #pragma omp for schedule(static)
            for (uint32_t r = 0u; r < kMsgRank; ++r) {
                const float *wr = w_dn + size_t(r) * (2u * kDim);
                for (uint32_t b = 0u; b < B; ++b) {
                    g64[b][r] = dot_f32_avx512(wr, gate_in[b], 2u * kDim);
                }
            }
            #pragma omp for schedule(static)
            for (uint32_t d = 0u; d < kDim; ++d) {
                const float *wg = w_gn + size_t(d) * kMsgRank;
                const float *wf = w_fg + size_t(d) * kMsgRank;
                for (uint32_t b = 0u; b < B; ++b) {
                    const float gain = std::tanh(dot_f32_avx512(wg, g64[b], kMsgRank));
                    const float fgt  = std::tanh(dot_f32_avx512(wf, g64[b], kMsgRank));
                    float *c = cur + size_t(b) * kDim;
                    const float *m = msg + size_t(b) * kDim;
                    c[d] = (1.0f - fgt) * c[d] + gain * m[d];
                }
            }
        }
    }

    // Exact inkling2.cpp convolve() for 1 token step:
    //   history[ch * 3 + 0..2] holds [x_{t-3}, x_{t-2}, x_{t-1}]
    //   static: sum_{i=0..3} w[ch*4 + i] * win[i]
    //   dynamic (optional, per head): sum_{lag=0..3} dyn[h*4 + lag] * win[3 - lag]
    //   out = (cur + sum) / sqrt((dyn ? 2 : 1) * 4 + 1)
    static void shortconv_step(const float *cur, const float *weight, const float *dyn,
                               float *hist, uint32_t n_ch, uint32_t n_heads, float *out) {
        const float inv_denom = dyn ? (1.0f / 3.0f) : (1.0f / std::sqrt(5.0f));
        const uint32_t ch_per_head = n_ch / n_heads;
        for (uint32_t ch = 0u; ch < n_ch; ++ch) {
            float *h = hist + size_t(ch) * 3u;
            const float x0 = h[0], x1 = h[1], x2 = h[2], x3 = cur[ch];
            const float *w = weight + size_t(ch) * 4u;
            float s = x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3];
            if (dyn) {
                const float *dp = dyn + size_t(ch / ch_per_head) * 4u;
                s += x3 * dp[0] + x2 * dp[1] + x1 * dp[2] + x0 * dp[3];
            }
            out[ch] = (x3 + s) * inv_denom;
            h[0] = x1;
            h[1] = x2;
            h[2] = x3;
        }
    }

    // Exact inkling2.cpp sigmoid routing with expert_weights_norm_eps = 1e-20f
    static void route_topk_sigmoid_eps(const float *logits, const float *bias,
                                       uint32_t n_exp, uint32_t topk, uint32_t *out_ids, float *out_wts) {
        float probs[kExperts], sel[kExperts];
        for (uint32_t i = 0u; i < n_exp; ++i) {
            const float p = 1.0f / (1.0f + std::exp(-logits[i]));
            probs[i] = p;
            sel[i] = p + bias[i];
        }
        uint32_t order[kExperts];
        for (uint32_t i = 0u; i < n_exp; ++i) order[i] = i;
        std::partial_sort(order, order + topk, order + n_exp,
                          [&](uint32_t a, uint32_t b) { return (sel[a] != sel[b]) ? (sel[a] > sel[b]) : (a < b); });
        float sum = 0.0f;
        for (uint32_t q = 0u; q < topk; ++q) {
            out_ids[q] = order[q];
            out_wts[q] = probs[order[q]];
            sum += out_wts[q];
        }
        const float inv = 1.0f / (sum + 1e-20f);
        for (uint32_t q = 0u; q < topk; ++q) out_wts[q] *= inv;
    }

    void ensure_slot_kv_cap(SeqState &st, uint32_t sl, uint32_t need, bool is_swa) {
        if (is_swa || st.kv_cap[sl] >= need) return;
        uint32_t nxt = std::max(st.kv_cap[sl] * 2u, 2048u);
        while (nxt < need) nxt *= 2u;
        st.k_cache[sl].resize(size_t(nxt) * kKvDim, 0u);
        st.v_cache[sl].resize(size_t(nxt) * kKvDim, 0u);
        st.kv_cap[sl] = nxt;
    }

    // 1-doorbell fused EXEC_RING for (run_qg, run_k, run_v) across 4 chips when B <= 6!
    void exec_qkv_ring_tp4(const LayerW &lw,
                           const uint16_t *x0, const uint16_t *x1, const uint16_t *x2,
                           uint32_t B, float *qg_out, float *k_out, float *v_out) {
        const uint32_t in_b = B * kDim * 2u;
        const bool can_ring = (B <= 6u) && (3u * in_b <= BH_INPUT_BYTES);
        if (can_ring) {
            std::vector<uint16_t> in_cat(size_t(3u) * B * kDim);
            std::memcpy(in_cat.data(), x0, in_b);
            std::memcpy(in_cat.data() + size_t(B) * kDim, x1, in_b);
            std::memcpy(in_cat.data() + size_t(2u) * B * kDim, x2, in_b);
            const uint32_t out_qg_b = B * 1648u * 2u;
            const uint32_t out_kv_b = B * 256u * 2u;
            const uint32_t tot_out_b = out_qg_b + 2u * out_kv_b;
            BhExecRingEntry ent[3]{};
            ent[0].run_idx = lw.run_qg; ent[0].batch_n = B; ent[0].out_rows = 1648u;
            ent[0].in_byte_offset = 0u; ent[0].out_byte_offset = 0u;
            ent[1].run_idx = lw.run_k;  ent[1].batch_n = B; ent[1].out_rows = 256u;
            ent[1].in_byte_offset = in_b; ent[1].out_byte_offset = out_qg_b;
            ent[2].run_idx = lw.run_v;  ent[2].batch_n = B; ent[2].out_rows = 256u;
            ent[2].in_byte_offset = 2u * in_b; ent[2].out_byte_offset = out_qg_b + out_kv_b;

            std::array<std::vector<uint16_t>, kChips> out_c;
            for (uint32_t c = 0u; c < kChips; ++c) out_c[c].resize(tot_out_b / 2u);
            tp4_.pool().run([&](uint32_t c) {
                tp4_.dev(c).exec_run_ring_bf16(in_cat.data(), 3u * in_b, ent, 3u, out_c[c].data(), tot_out_b);
            });
            for (uint32_t b = 0u; b < B; ++b) {
                for (uint32_t c = 0u; c < kChips; ++c) {
                    const uint16_t *base = out_c[c].data();
                    bf16_to_f32_avx512(base + size_t(b) * 1648u,
                                       qg_out + (size_t(b) * kChips + c) * 1648u, 1648u);
                    bf16_to_f32_avx512(base + size_t(B) * 1648u + size_t(b) * 256u,
                                       k_out + size_t(b) * kKvDim + c * 256u, 256u);
                    bf16_to_f32_avx512(base + size_t(B) * 1904u + size_t(b) * 256u,
                                       v_out + size_t(b) * kKvDim + c * 256u, 256u);
                }
            }
            return;
        }
        tp4_.exec_col_to_f32(lw.run_qg, x0, kDim, 1648u, B, qg_out);
        tp4_.exec_col_to_f32(lw.run_k,  x1, kDim, 256u,  B, k_out);
        tp4_.exec_col_to_f32(lw.run_v,  x2, kDim, 256u,  B, v_out);
    }

    Inkling2Options opt_;
    std::unique_ptr<GgufFile> gguf_;
    Tp4Accel tp4_;
    ProfileStats prof_;

    uint32_t vocab_padded_ = 201024u, vocab_unpadded_ = 200058u, eos_ = 200006u;
    float eps_ = 1e-6f, qk_clip_ = 22.6274166f, rel_clip_ = 8.0f;
    float log_floor_ = 8192.0f, log_alpha_ = 0.1f, route_scale_ = 8.0f, final_softcap_ = 30.0f;

    const GgufTensor *embd_ = nullptr;
    size_t embd_rb_ = 0u;
    std::vector<float> embd_norm_, out_norm_, out_res_q_;
    std::vector<LayerW> layers_;
    uint32_t run_lm_head_ = 0u;
    uint32_t n_hot_ = 0u;
    std::array<SeqState, kMaxBatchSlots> seqs_{};
};

} // namespace moduqb2
