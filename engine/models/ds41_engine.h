// SPDX-License-Identifier: Apache-2.0
// ModuQB2 DeepSeek-V4.1-Flash-1214 (748.5B) + DSpark-3 MXFP4 Hybrid TP=4 + Zen 5 AVX-512 Engine.
// Supports BOTH IQ1_M and IQ2_XXS GGUF packs directly, 100% GDDR6 hybrid experts
// (HOT BFP2_b + COLD BH-TQ1_75) AND higher-precision + Host CPU/RAM AVX-512 expert offloading,
// plus Host RAM 1M KV cache, FastSlotBuf prefix parking, and line-protocol --serve mode.
#pragma once

#include "cpu_lane.h"
#include "cpu_simd.h"
#include "gguf.h"
#include "kv_arena.h"
#include "kv_fp4.h"
#include "tasq_live_indexer.h"
#include "model_spec.h"
#include "prefix_store.h"
#include "quant_api.h"
#include "sampling.h"
#include "spec_api.h"
#include "spec_tree.h"
#include "lossless_verify.h"
#include "thermal_pacer.h"
#include "tier_manager.h"
#include "tp4_pool.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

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
#include <unordered_map>
#include <vector>

namespace moduqb2 {

struct EngineOptions {
    std::string pack_dir;
    std::string dspark_path;
    std::string cache_dir;
    std::string heat_file;
    std::string dump_heat_file;
    std::string prefix_dir;         // Optional NVMe *.pfx prefix cache tier directory
    ExpertMode expert_mode = ExpertMode::Hybrid;
    uint32_t vram_budget_pct = 100u;
    uint32_t dense_fmt = BH_FMT_BFP4;
    bool tier1b_dense = false;      // BFP8 dense/shared/main-LM-head + BFP4 draft-LM-head & DSpark dense
    bool bh_router = false;         // Run 43 routers in BFP8_b on 4x Blackhole for T <= 256
    bool dspark_pin = false;        // Pin 384 DSpark experts HOT (default false -> +384 HOT slots for main trunk!)
    bool gsq_opt_dense = true;
    bool gsq_opt_exp = false;
    bool cpu_quant_f32 = false;
    bool kv_fp4 = true;             // M2: kKvFp4 (288 B/row) + kKvFp4p (80 B/row) compressed KV (0.98 GB @ 1M ctx)
    uint32_t bh_idx_thresh = 4096u; // M10c: 4x Blackhole BFP8_K indexer threshold (0 = always Zen 5 CPU)
    bool tasq_idx = false;          // Live TaSQ-128 two-stage Zen 5 AVX-512 indexer (18 B/row, overrides BH idx)
    uint32_t tasq_rerank = 2048u;   // TaSQ-128 Stage-2 exact kKvFp4p rerank candidates M (default 2048; 0 = S1 only)
    uint32_t tasq_thresh = 4096u;   // TaSQ-128 engagement threshold in compressed rows (default 4096)
    bool yoco_kv_only = true;       // M2: bit-exact L0..L20 kv_only=1 prefill skip before N - 2414
    bool thermal_pace = true;       // M2: dynamic sysfs tt_aiclk & temp pacer between prefill chunks
    double soft_temp_c = 74.0;
    double hard_temp_c = 80.0;
    uint32_t max_ctx = 65536u;
    uint32_t prefill_chunk = 512u;
    uint32_t dspark_block = 5u;
    float dspark_conf = 0.50f;
    float dspark_cum = 0.0f;
    bool price_adaptive = false;    // M3.3: PRICE adaptive speculation depth & confidence budget
    bool suffix_lookahead = true;
    bool warm_engram = true;
    bool profile = false;
    uint32_t n_layers = kLayers;
    uint32_t prefix_slots_ram = 16u;
};

struct StageProfile {
    uint64_t rounds = 0;
    uint64_t tokens = 0;
    double total_ms = 0.0;
    double bh_moe_ms = 0.0;
    double bh_dense_ms = 0.0;
    double bh_head_ms = 0.0;
    double cpu_mhc_ms = 0.0;
    double cpu_attn_ms = 0.0;
    double cpu_idx_ms = 0.0;
    double cpu_route_ms = 0.0;
    double cpu_offload_ms = 0.0;
    double engram_ms = 0.0;
    double dspark_draft_ms = 0.0;
    double dspark_seed_ms = 0.0;
    uint64_t hot_hits = 0;
    uint64_t cold_hits = 0;
    uint64_t cpu_hits = 0;
    double tasq_sync_ms = 0.0;
    double tasq_query_ms = 0.0;
    uint64_t tasq_hits = 0;
    uint64_t tasq_calibs = 0;

    void reset() { *this = StageProfile{}; }
    void print(const char *tag) const {
        if (rounds == 0) return;
        const double inv = 1.0 / double(rounds);
        const uint64_t tot_exp = hot_hits + cold_hits + cpu_hits;
        std::fprintf(stderr,
                     "[moduqb2-prof] %s: rounds=%llu tok=%llu (%.2f tok/rnd) | total=%.2f ms/rnd (%.1f tok/s)\n"
                     "  bh_moe=%.2f bh_dense=%.2f bh_head=%.2f | cpu_mhc=%.2f cpu_attn=%.2f cpu_idx=%.2f cpu_route=%.2f cpu_offload=%.2f engram=%.2f | draft=%.2f seed=%.2f ms/rnd\n"
                     "  experts: hot=%.1f%% cold=%.1f%% cpu=%.1f%%\n",
                     tag, (unsigned long long)rounds, (unsigned long long)tokens,
                     double(tokens) / double(rounds), total_ms * inv,
                     total_ms > 0.0 ? (1000.0 * double(tokens) / total_ms) : 0.0,
                     bh_moe_ms * inv, bh_dense_ms * inv, bh_head_ms * inv,
                     cpu_mhc_ms * inv, cpu_attn_ms * inv, cpu_idx_ms * inv,
                     cpu_route_ms * inv, cpu_offload_ms * inv, engram_ms * inv,
                     dspark_draft_ms * inv, dspark_seed_ms * inv,
                     tot_exp ? 100.0 * double(hot_hits) / double(tot_exp) : 0.0,
                     tot_exp ? 100.0 * double(cold_hits) / double(tot_exp) : 0.0,
                     tot_exp ? 100.0 * double(cpu_hits) / double(tot_exp) : 0.0);
        if (tasq_hits > 0 || tasq_calibs > 0) {
            std::fprintf(stderr,
                         "  tasq128: hits=%llu calibs=%llu | sync=%.2f query=%.2f ms/rnd (sync_tot=%.1f ms)\n",
                         (unsigned long long)tasq_hits, (unsigned long long)tasq_calibs,
                         tasq_sync_ms * inv, tasq_query_ms * inv, tasq_sync_ms);
        }
    }
};

// Host RAM KV cache snapshot (FastSlotBuf)
struct PrefixSnapshot {
    std::vector<int32_t> tokens;
    std::vector<std::array<uint16_t, kWindow * kHeadDim>> win_ring;
    std::vector<std::vector<uint16_t>> ckv;
    std::vector<std::vector<uint16_t>> ik;
    std::vector<std::array<float, 4u * kHeadDim>> cmp_state;
    std::array<std::array<uint16_t, kWindow * kHeadDim>, kDsparkBlocks> dspark_ring{};
    uint32_t dspark_seeded_len = 0;
};

class Ds41Tp4Engine {
public:
    Ds41Tp4Engine() = default;
    ~Ds41Tp4Engine() { close(); }

    void open(const uint8_t *fw_bytes, size_t fw_size, const EngineOptions &opt) {
        opt_ = opt;
        opt_.prefill_chunk = std::clamp<uint32_t>(opt_.prefill_chunk, 16u, 4096u);
        if (opt_.tasq_idx && !opt_.kv_fp4) {
            std::fprintf(stderr, "[moduqb2] WARNING: --tasq-idx requires --kv-fmt fp4; disabling TaSQ indexer\n");
            opt_.tasq_idx = false;
        }
        model_spec_ = moduqb2::make_ds41_spec();
        model_spec_.n_layers = opt_.n_layers;
        model_spec_.max_context = opt_.max_ctx;
        const auto t_start = std::chrono::steady_clock::now();

        // Ensure OpenMP uses physical Zen 5 cores 0..7 cleanly (disjoint from chip workers 12..15!)
        if (omp_get_max_threads() > 8) omp_set_num_threads(8);
        lane_pool_ = ds41_lane_pool_create(8u);

        open_pack();
        read_meta();
        rope_.init(theta_, cmp_theta_, factor_, beta_fast_, beta_slow_, orig_ctx_);

        if (!opt_.dspark_path.empty()) {
            dspark_gguf_ = std::make_unique<GgufFile>(opt_.dspark_path.c_str());
            dspark_enabled_ = true;
            const uint32_t gf_blk = uint32_t(dspark_gguf_->integer("dflash.block_size"));
            dspark_block_ = std::max<uint32_t>(1u, std::min<uint32_t>(5u, std::min<uint32_t>(opt_.dspark_block, gf_blk)));
            dspark_noise_tok_ = dspark_gguf_->find("tokenizer.ggml.mask_token_id")
                                    ? uint32_t(dspark_gguf_->integer("tokenizer.ggml.mask_token_id"))
                                    : 128003u;
            dspark_eps_ = float(dspark_gguf_->number("dflash.attention.layer_norm_rms_epsilon"));
            dspark_hc_eps_ = float(dspark_gguf_->number("dflash.hyper_connection.epsilon"));
            dspark_hc_iters_ = uint32_t(dspark_gguf_->integer("dflash.hyper_connection.sinkhorn_iterations"));
        }
        model_spec_.has_dspark = dspark_enabled_;

        quant_plan_ = moduqb2::QuantPlan{};
        quant_plan_.dense_fmt = (opt_.dense_fmt == BH_FMT_BFP8) ? moduqb2::QuantFormat::Bfp8 : moduqb2::QuantFormat::Bfp4;
        switch (opt_.expert_mode) {
            case ExpertMode::Hybrid:
                quant_plan_.hot_fmt = moduqb2::QuantFormat::Bfp2;
                quant_plan_.cold_fmt = moduqb2::QuantFormat::BhTq1_75;
                break;
            case ExpertMode::RcoAsym:
                quant_plan_.hot_fmt = moduqb2::QuantFormat::Bfp2;
                quant_plan_.cold_fmt = moduqb2::QuantFormat::BhTq1_75;
                break;
            case ExpertMode::Bfp4Tq1:
                quant_plan_.hot_fmt = moduqb2::QuantFormat::Bfp4;
                quant_plan_.cold_fmt = moduqb2::QuantFormat::BhTq1_75;
                break;
            case ExpertMode::Bfp4Offload:
                quant_plan_.hot_fmt = moduqb2::QuantFormat::Bfp4;
                quant_plan_.cold_fmt = moduqb2::QuantFormat::Bfp2;
                break;
            case ExpertMode::Iq3Offload:
                quant_plan_.hot_fmt = moduqb2::QuantFormat::Bfp4;
                quant_plan_.cold_fmt = moduqb2::QuantFormat::BhIq3;
                break;
        }
        quant_plan_.host_fmt = moduqb2::QuantFormat::HostIq;
        quant_plan_.rco_policy = (opt_.dense_fmt == BH_FMT_BFP8) ? moduqb2::RcoPolicy::Tier1bDenseBfp8 : moduqb2::RcoPolicy::ImatrixGsq;
        quant_plan_.vram_budget_pct = opt_.vram_budget_pct;
        quant_plan_.gsq_opt_dense = opt_.gsq_opt_dense;
        quant_plan_.gsq_opt_expert = opt_.gsq_opt_exp;

        spec_cfg_ = moduqb2::SpecConfig{};
        spec_cfg_.drafter = dspark_enabled_ ? moduqb2::DrafterKind::DSpark3
                                            : (opt_.suffix_lookahead ? moduqb2::DrafterKind::VerbatimSuffix : moduqb2::DrafterKind::None);
        spec_cfg_.topology = moduqb2::VerifyTopology::Chain;
        spec_cfg_.sampling = moduqb2::SamplingMode::Greedy;
        spec_cfg_.draft_block = dspark_block_;
        spec_cfg_.min_token_conf = opt_.dspark_conf;
        spec_cfg_.min_cum_conf = opt_.dspark_cum;
        spec_cfg_.enable_suffix_extension = opt_.suffix_lookahead;

        const uint64_t dense_lim_mib =
            (opt_.tier1b_dense || opt_.dense_fmt == BH_FMT_BFP8) ? 312ull : (opt_.bh_router ? 160ull : 152ull);
        tp4_.open(fw_bytes, fw_size, dense_lim_mib);

        load_cpu_weights();
        load_or_pack_bh_weights();
        warm_embd_ram();
        if (opt_.warm_engram && engram_gguf_) start_async_engram_warm();
        alloc_kv_state();
        model_fp_ = compute_model_layout_fingerprint(pack_tag_, opt_.n_layers, kHeadDim, kIdxDim, kWindow,
                                                     opt_.kv_fp4 ? 2u : 0u);
        {
            PrefixStoreConfig pcfg;
            pcfg.max_ram_slots = opt_.prefix_slots_ram;
            pcfg.nvme_dir = opt_.prefix_dir;
            pcfg.model_fingerprint = model_fp_;
            pcfg.spill_evicted_to_nvme = !opt_.prefix_dir.empty();
            pcfg.enable_fadvise_dontneed = true;
            prefix_store_ = std::make_unique<PrefixStore>(pcfg);
        }
        sampler_ = std::make_unique<Sampler>(kVocab);

        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::fprintf(stderr,
                     "[moduqb2] READY in %.1f s | pack=%s | mode=%s | dense=%s | router=%s | kv=%s(idx=%s,yoco=%s) | max_ctx=%u | dspark=%s(blk=%u,conf=%.2f)\n",
                     load_s, pack_tag_.c_str(), expert_mode_name(opt_.expert_mode),
                     opt_.tier1b_dense ? "tier1b(BFP8+BFP4draft)" : bh_gsq::fmt_name(opt_.dense_fmt),
                     opt_.bh_router ? "BH-BFP8" : "CPU-VNNI",
                     opt_.kv_fp4 ? "fp4" : "bf16",
                     opt_.tasq_idx
                         ? ("tasq128(M=" + std::to_string(opt_.tasq_rerank) + ",>=" + std::to_string(opt_.tasq_thresh) + ")").c_str()
                         : (opt_.bh_idx_thresh > 0u ? ("bh>=" + std::to_string(opt_.bh_idx_thresh)).c_str() : "cpu"),
                     opt_.yoco_kv_only ? "on" : "off",
                     opt_.max_ctx, dspark_enabled_ ? "on" : "off", dspark_block_, opt_.dspark_conf);
    }

    void close() {
        stop_engram_warm_.store(true, std::memory_order_release);
        if (engram_warm_thread_.joinable()) {
            engram_warm_thread_.join();
        }
        if (!opt_.dump_heat_file.empty() && !exp_hits_.empty()) {
            save_heat_profile(opt_.dump_heat_file);
            opt_.dump_heat_file.clear();
        }
        tp4_.close();
        if (lane_pool_) {
            ds41_lane_pool_destroy(lane_pool_);
            lane_pool_ = nullptr;
        }
    }

    void save_heat_profile(const std::string &path) const {
        if (exp_hits_.empty()) return;
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        if (!os) {
            std::fprintf(stderr, "[moduqb2] WARNING: cannot write heat profile to %s\n", path.c_str());
            return;
        }
        // Standard 32B-header HEAT v1 format (compatible with ModuQB2 & bh-gsq tools)
        struct HeatHdr {
            uint32_t magic;
            uint32_t version;
            uint32_t count;
            uint32_t reserved;
            uint64_t model_fp;
            uint64_t total_hits;
        };
        HeatHdr hdr{};
        hdr.magic = 0x54414548u; // "HEAT"
        hdr.version = 1u;
        hdr.count = uint32_t(exp_hits_.size());
        uint64_t fp = 14695981039346656037ull;
        for (char ch : pack_tag_) { fp ^= uint8_t(ch); fp *= 1099511628211ull; }
        hdr.model_fp = fp;
        uint64_t tot = 0;
        for (uint64_t h : exp_hits_) tot += h;
        hdr.total_hits = tot;
        os.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        os.write(reinterpret_cast<const char *>(exp_hits_.data()), std::streamsize(exp_hits_.size() * sizeof(uint64_t)));
        std::fprintf(stderr, "[moduqb2] Saved native expert heat profile (%u experts, %llu hits) to %s\n",
                     hdr.count, (unsigned long long)tot, path.c_str());
    }

    uint32_t eos_id() const { return eos_; }
    uint32_t max_ctx() const { return opt_.max_ctx; }
    bool has_dspark() const { return dspark_enabled_; }
    StageProfile &prof() { return prof_; }
    const moduqb2::ModelSpec &model_spec() const { return model_spec_; }
    const moduqb2::QuantPlan &quant_plan() const { return quant_plan_; }
    const moduqb2::SlotAliasMap &kv_alias_map() const { return kv_alias_map_; }
    const moduqb2::SpecConfig &spec_config() const { return spec_cfg_; }

    // Clear active KV state (0 cost)
    void reset_kv() {
        seq_len_ = 0;
        dspark_seeded_len_ = 0;
        ++kv_epoch_;
        active_tokens_.clear();
        for (uint32_t l = 0; l < opt_.n_layers; ++l) {
            ckv_len_[l] = 0;
            ik_len_[l] = 0;
            std::fill(cmp_state_[l].begin(), cmp_state_[l].end(), 0.0f);
            if (l < tasq_idx_.size() && tasq_idx_[l]) tasq_idx_[l]->reset();
        }
    }

    // Build compact CompressedKvBlob from current active KV state for first `n_toks` forwarded tokens.
    std::shared_ptr<CompressedKvBlob> build_kv_blob(const std::vector<int32_t> &toks, uint32_t n_toks) const {
        if (n_toks == 0u || n_toks > seq_len_ || n_toks > toks.size()) return nullptr;
        auto blob = std::make_shared<CompressedKvBlob>();
        blob->model_fingerprint = model_fp_;
        blob->n_layers = opt_.n_layers;
        blob->window_len = kWindow;
        blob->head_dim = kHeadDim;
        blob->idx_dim = kIdxDim;
        blob->dspark_blocks = kDsparkBlocks;
        blob->dspark_seeded_len = std::min(dspark_seeded_len_, n_toks);
        blob->tokens.assign(toks.begin(), toks.begin() + n_toks);
        blob->win_ring.resize(opt_.n_layers);
        blob->ckv_fp4.resize(opt_.n_layers);
        blob->ik_fp4p.resize(opt_.n_layers);
        blob->cmp_state.resize(opt_.n_layers);
        for (uint32_t l = 0; l < opt_.n_layers; ++l) {
            blob->win_ring[l].assign(win_ring_[l].begin(), win_ring_[l].end());
            blob->cmp_state[l].assign(cmp_state_[l].begin(), cmp_state_[l].end());
            if (is_kv_src_[l]) {
                const uint32_t rows = n_toks / uint32_t(ratios_[l]);
                blob->ckv_fp4[l].resize(size_t(rows) * kKvFp4RowBytes);
                if (opt_.kv_fp4) {
                    if (rows > 0u) std::memcpy(blob->ckv_fp4[l].data(), ckv_fp4_[l].data(), size_t(rows) * kKvFp4RowBytes);
                } else {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        quantize_ckv_fp4_row512(ckv_[l].data() + size_t(r) * kHeadDim,
                                                blob->ckv_fp4[l].data() + size_t(r) * kKvFp4RowBytes);
                    }
                }
                if (is_ix_src_[l]) {
                    blob->ik_fp4p[l].resize(size_t(rows) * kKvFp4pRowBytes);
                    if (opt_.kv_fp4) {
                        if (rows > 0u) std::memcpy(blob->ik_fp4p[l].data(), ik_fp4p_[l].data(), size_t(rows) * kKvFp4pRowBytes);
                    } else {
                        for (uint32_t r = 0u; r < rows; ++r) {
                            quantize_ik_fp4p_row128(ik_[l].data() + size_t(r) * kIdxDim,
                                                    blob->ik_fp4p[l].data() + size_t(r) * kKvFp4pRowBytes);
                        }
                    }
                }
            }
        }
        blob->dspark_ring.resize(kDsparkBlocks);
        for (uint32_t b = 0; b < kDsparkBlocks; ++b) {
            blob->dspark_ring[b].assign(dspark_ring_[b].begin(), dspark_ring_[b].end());
        }
        return blob;
    }

    // Apply a CompressedKvBlob into active engine KV state (bit-exact in fp4 mode).
    bool apply_kv_blob(const CompressedKvBlob &blob) {
        if (blob.n_layers != opt_.n_layers || !blob.valid_row_strides() || blob.tokens.empty()) return false;
        reset_kv();
        for (uint32_t l = 0; l < opt_.n_layers; ++l) {
            if (blob.win_ring[l].size() == win_ring_[l].size()) {
                std::memcpy(win_ring_[l].data(), blob.win_ring[l].data(), win_ring_[l].size() * sizeof(uint16_t));
            }
            if (blob.cmp_state[l].size() == cmp_state_[l].size()) {
                std::memcpy(cmp_state_[l].data(), blob.cmp_state[l].data(), cmp_state_[l].size() * sizeof(float));
            }
            if (is_kv_src_[l]) {
                const uint32_t rows = uint32_t(blob.ckv_fp4[l].size() / kKvFp4RowBytes);
                ensure_ckv_cap(l, rows + 64u);
                if (opt_.kv_fp4) {
                    if (rows > 0u) std::memcpy(ckv_fp4_[l].data(), blob.ckv_fp4[l].data(), size_t(rows) * kKvFp4RowBytes);
                    if (is_ix_src_[l] && rows > 0u && blob.ik_fp4p[l].size() >= size_t(rows) * kKvFp4pRowBytes) {
                        std::memcpy(ik_fp4p_[l].data(), blob.ik_fp4p[l].data(), size_t(rows) * kKvFp4pRowBytes);
                    }
                } else {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        dequantize_ckv_fp4_row512_bf16(blob.ckv_fp4[l].data() + size_t(r) * kKvFp4RowBytes,
                                                       ckv_[l].data() + size_t(r) * kHeadDim);
                    }
                    if (is_ix_src_[l] && blob.ik_fp4p[l].size() >= size_t(rows) * kKvFp4pRowBytes) {
                        for (uint32_t r = 0u; r < rows; ++r) {
                            dequantize_ik_fp4p_row128_bf16(blob.ik_fp4p[l].data() + size_t(r) * kKvFp4pRowBytes,
                                                           ik_[l].data() + size_t(r) * kIdxDim);
                        }
                    }
                }
                ckv_len_[l] = rows;
                ik_len_[l] = is_ix_src_[l] ? rows : 0u;
            }
        }
        for (uint32_t b = 0; b < kDsparkBlocks && b < blob.dspark_ring.size(); ++b) {
            if (blob.dspark_ring[b].size() == dspark_ring_[b].size()) {
                std::memcpy(dspark_ring_[b].data(), blob.dspark_ring[b].data(), dspark_ring_[b].size() * sizeof(uint16_t));
            }
        }
        dspark_seeded_len_ = blob.dspark_seeded_len;
        seq_len_ = uint32_t(blob.tokens.size());
        active_tokens_ = blob.tokens;
        return true;
    }

    // Explicit NVMe *.pfx SAVE/RESTORE for --serve session persistence.
    bool save_session_pfx(const std::string &path, uint32_t *n_tokens_out = nullptr) const {
        if (!prefix_store_ || active_tokens_.empty() || seq_len_ == 0u) return false;
        const uint32_t n_toks = std::min<uint32_t>(uint32_t(active_tokens_.size()), seq_len_);
        auto blob = build_kv_blob(active_tokens_, n_toks);
        if (!blob) return false;
        if (!prefix_store_->save_session_file(path, *blob)) return false;
        if (n_tokens_out) *n_tokens_out = n_toks;
        return true;
    }

    bool restore_session_pfx(const std::string &path, uint32_t *n_tokens_out = nullptr) {
        if (!prefix_store_) return false;
        auto blob = prefix_store_->load_session_file(path);
        if (!blob) return false;
        if (!apply_kv_blob(*blob)) return false;
        const uint32_t n_toks = uint32_t(blob->tokens.size());
        prefix_store_->put(std::move(blob), /*persist_nvme=*/false);
        if (n_tokens_out) *n_tokens_out = n_toks;
        return true;
    }

    // Save current KV state into 3-tier PrefixStore (RAM LRU + optional NVMe *.pfx) or legacy BF16 pool.
    size_t save_prefix_ram(const std::vector<int32_t> &toks) {
        const uint32_t n_snap = std::min<uint32_t>(uint32_t(toks.size()), seq_len_);
        if (n_snap < 32u) return 0;
        if (opt_.kv_fp4 && prefix_store_) {
            if (opt_.prefix_slots_ram == 0u && opt_.prefix_dir.empty()) return 0;
            auto blob = build_kv_blob(toks, n_snap);
            if (!blob) return 0;
            const size_t bytes = blob->memory_bytes();
            prefix_store_->put(std::move(blob), /*persist_nvme=*/!opt_.prefix_dir.empty());
            return bytes;
        }
        if (opt_.prefix_slots_ram == 0u) return 0;
        PrefixSnapshot snap;
        snap.tokens.assign(toks.begin(), toks.begin() + n_snap);
        snap.win_ring = win_ring_;
        snap.ckv.resize(opt_.n_layers);
        snap.ik.resize(opt_.n_layers);
        for (uint32_t l = 0; l < opt_.n_layers; ++l) {
            if (is_kv_src_[l]) {
                const uint32_t rows = n_snap / uint32_t(ratios_[l]);
                snap.ckv[l].assign(ckv_[l].begin(), ckv_[l].begin() + size_t(rows) * kHeadDim);
                if (is_ix_src_[l]) snap.ik[l].assign(ik_[l].begin(), ik_[l].begin() + size_t(rows) * kIdxDim);
            }
        }
        snap.cmp_state = cmp_state_;
        snap.dspark_ring = dspark_ring_;
        snap.dspark_seeded_len = std::min(dspark_seeded_len_, n_snap);

        size_t bytes = snap.win_ring.size() * sizeof(snap.win_ring[0]);
        for (uint32_t l = 0; l < opt_.n_layers; ++l) {
            bytes += snap.ckv[l].size() * 2u + snap.ik[l].size() * 2u;
        }
        if (prefix_pool_.size() >= opt_.prefix_slots_ram) prefix_pool_.erase(prefix_pool_.begin());
        prefix_pool_.push_back(std::move(snap));
        return bytes;
    }

    // Try restoring longest exact prefix (< prompt.size()) from 3-tier PrefixStore (RAM LRU -> NVMe *.pfx).
    uint32_t try_restore_prefix_ram(const std::vector<int32_t> &prompt) {
        if (prompt.size() < 34u) return 0u;
        if (opt_.kv_fp4 && prefix_store_) {
            auto hit = prefix_store_->find_longest_prefix(prompt, 32u, /*strict_prefix=*/true);
            if (!hit) return 0u;
            if (!apply_kv_blob(*hit)) return 0u;
            return uint32_t(hit->tokens.size());
        }
        if (prefix_pool_.empty()) return 0u;
        int best_idx = -1;
        uint32_t best_len = 0u;
        for (size_t i = 0; i < prefix_pool_.size(); ++i) {
            const auto &st = prefix_pool_[i].tokens;
            const size_t lim = std::min(st.size(), prompt.size() - 1u);
            if (lim < 32u || st.size() > prompt.size() - 1u) continue;
            if (std::memcmp(st.data(), prompt.data(), st.size() * sizeof(int32_t)) == 0) {
                if (st.size() > best_len) {
                    best_len = uint32_t(st.size());
                    best_idx = int(i);
                }
            }
        }
        if (best_idx < 0) return 0u;
        const auto &snap = prefix_pool_[size_t(best_idx)];
        reset_kv();
        win_ring_ = snap.win_ring;
        for (uint32_t l = 0; l < opt_.n_layers; ++l) {
            if (is_kv_src_[l]) {
                const uint32_t rows = uint32_t(snap.ckv[l].size() / kHeadDim);
                ensure_ckv_cap(l, rows + 64u);
                if (rows > 0u) {
                    std::memcpy(ckv_[l].data(), snap.ckv[l].data(), snap.ckv[l].size() * 2u);
                    if (is_ix_src_[l]) std::memcpy(ik_[l].data(), snap.ik[l].data(), snap.ik[l].size() * 2u);
                }
                ckv_len_[l] = rows;
                ik_len_[l] = is_ix_src_[l] ? rows : 0u;
            }
        }
        cmp_state_ = snap.cmp_state;
        dspark_ring_ = snap.dspark_ring;
        dspark_seeded_len_ = snap.dspark_seeded_len;
        seq_len_ = best_len;
        active_tokens_ = snap.tokens;
        return best_len;
    }

    // -------------------------------------------------------------------------
    // Core Forward Pass: T tokens at positions [p0 .. p0 + T - 1]
    // Supports T = 1..8 (decode / DSpark verify) AND T up to prefill_chunk (prefill)!
    // When `yoco_kv_only == true`, stops immediately after last KV-producing layer (L20)
    // Step 2 (win_ring[20] + ckv[20] + ik[20]), skipping L20b..L39 bit-exactly!
    // -------------------------------------------------------------------------
    void forward_batch(const std::vector<int32_t> &hist, uint32_t p0, uint32_t T,
                       bool compute_head, bool capture_taps, bool save_backup,
                       uint16_t *logits_bf16_out, uint32_t *greedy_out, float *taps_out,
                       bool yoco_kv_only = false,
                       TopKLogits64 *top64_out = nullptr,
                       float sample_temp = 0.0f, float sample_top_p = 1.0f,
                       uint32_t sample_top_k = 0u, float sample_min_p = 0.0f) {
        using Clock = std::chrono::steady_clock;
        const auto t_fwd0 = Clock::now();
        const uint32_t L = opt_.n_layers;
        const bool is_prefill = (T > 16u);

        // 1. Zero-malloc persistent working buffers (reused across all decode rounds!)
        auto &H = fwd_sc_.H;
        auto &pre = fwd_sc_.pre;
        auto &eng_in_bf16 = fwd_sc_.eng_in_bf16;
        auto &mhc_p = fwd_sc_.mhc_p;
        auto &mhc_prev = fwd_sc_.mhc_prev;
        auto &x_bf16 = fwd_sc_.x_bf16;
        auto &x_f32 = fwd_sc_.x_f32;
        auto &y_f32 = fwd_sc_.y_f32;
        auto &wa_out = fwd_sc_.wa_out;
        auto &q_norm_bf16 = fwd_sc_.q_norm_bf16;
        auto &q_64h_bf16 = fwd_sc_.q_64h_bf16;
        auto &o_64h_bf16 = fwd_sc_.o_64h_bf16;
        auto &router_logits = fwd_sc_.router_logits;
        auto &wptrs_buf = fwd_sc_.wptrs_buf;
        auto &nwin_buf = fwd_sc_.nwin_buf;
        auto &cur_sel = fwd_sc_.cur_sel;
        auto &cur_nsel = fwd_sc_.cur_nsel;
        auto &cur_cand = fwd_sc_.cur_cand;
        auto &cur_ncand = fwd_sc_.cur_ncand;
        auto &ekv = fwd_sc_.ekv;
        auto &cs_plain = fwd_sc_.cs_plain;
        auto &cs_yarn = fwd_sc_.cs_yarn;
        auto &cs_yarn_prev = fwd_sc_.cs_yarn_prev;
        fwd_sc_.ensure(T);

        std::memset(pre.data(), 0, size_t(T) * kHc * sizeof(float));
        #pragma omp parallel for schedule(static) if (T >= 2u)
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t tok = uint32_t(hist.at(p0 + t));
            float *ht = H.data() + size_t(t) * kHc * kDim;
            ds41_dequant(embd_->type, reinterpret_cast<const uint8_t *>(embd_->data) + size_t(tok) * embd_rb_, ht, kDim);
            for (uint32_t j = 1u; j < kHc; ++j) std::memcpy(ht + size_t(j) * kDim, ht, kDim * sizeof(float));
            pre[size_t(t) * kHc] = 1.0f;
        }

        // Pre-gather Engram inputs if engram layers are within L
        {
            const auto te0 = Clock::now();
            for (uint32_t k = 0; k < 2u; ++k) {
                if (engram_layers_[k] >= L) continue;
                #pragma omp parallel for schedule(static)
                for (uint32_t t = 0; t < T; ++t) {
                    int64_t rows[2][kEngramRows];
                    engram_rows(hist, p0 + t, rows);
                    float rbuf[kEngramDim];
                    for (uint32_t j = 0; j < kEngramRows; ++j) {
                        ds41_dequant(etab_type_[k], etab_data_[k] + size_t(rows[k][j]) * etab_rb_[k], rbuf, kEngramDim);
                        f32_to_bf16_avx512(rbuf, eng_in_bf16[k].data() + size_t(t) * kEngramIn + size_t(j) * kEngramDim, kEngramDim);
                    }
                }
            }
            prof_.engram_ms += ms_since(te0);
        }

        const bool use_chunk_kv = (T > kWindow);
        const bool need_ring_bak = (T > 1u && !use_chunk_kv);
        if (save_backup || need_ring_bak) {
            if (save_backup) {
                bak_p0_ = p0;
                bak_T_ = T;
            }
            for (uint32_t l = 0; l < L; ++l) {
                if (need_ring_bak) {
                    ring_bak_[l].resize(size_t(T) * kHeadDim);
                    for (uint32_t t = 0; t < T; ++t) {
                        const uint32_t sl = (p0 + t) % kWindow;
                        std::memcpy(ring_bak_[l].data() + size_t(t) * kHeadDim,
                                    win_ring_[l].data() + size_t(sl) * kHeadDim, kHeadDim * 2u);
                    }
                }
                if (save_backup && is_kv_src_[l] && ratios_[l] == 2) {
                    cmp_bak_init_[l] = cmp_state_[l];
                    cmp_snap_[l].resize(T);
                }
            }
        }

        // Cache RoPE pointers for tokens 0..T-1
        for (uint32_t t = 0; t < T; ++t) {
            cs_plain[t] = rope_.row(p0 + t, false);
            cs_yarn[t] = rope_.row(p0 + t, true);
            cs_yarn_prev[t] = rope_.row((p0 + t > 0u) ? (p0 + t - 1u) : 0u, true);
        }

        bool pending_ffn_post = false;
        for (uint32_t l = 0; l < L; ++l) {
            const LayerW &lw = layers_[l];
            const bool is_engram_l = (l == engram_layers_[0] || l == engram_layers_[1]);
            const bool is_tap_l = (capture_taps && taps_out && l >= 37u && l <= 39u);

            // If Engram or DSpark tap capture needs H before Attn entry, flush previous layer's FFN post first!
            if (pending_ffn_post && (is_engram_l || is_tap_l)) {
                const auto tm = Clock::now();
                mhc_post_batch_avx512(H.data(), pre.data(), y_f32.data(), mhc_prev.data(), T);
                prof_.cpu_mhc_ms += ms_since(tm);
                pending_ffn_post = false;
            }

            // Optional Engram add (layers 1 & 14)
            for (uint32_t k = 0; k < 2u; ++k) {
                if (l == engram_layers_[k]) {
                    const auto te = Clock::now();
                    tp4_.exec_col_to_f32(eng_wkv_run_[k], eng_in_bf16[k].data(), kEngramIn, kEngramOut / kChips, T, ekv.data());
                    engram_gate_add_batch_avx512(H.data(), ekv.data(), eng_qk_[k].data(), T, eps_);
                    prof_.engram_ms += ms_since(te);
                }
            }

            // Capture DSpark taps entering layers 37, 38, 39: mean across 4 mHC streams!
            if (is_tap_l) {
                const uint32_t ti = l - 37u;
                for (uint32_t t = 0; t < T; ++t) {
                    const float *ht = H.data() + size_t(t) * kHc * kDim;
                    float *dst = taps_out + (size_t(t) * 3u + ti) * kDim;
                    for (uint32_t d = 0; d < kDim; ++d) {
                        dst[d] = 0.25f * (ht[d] + ht[kDim + d] + ht[2u * kDim + d] + ht[3u * kDim + d]);
                    }
                }
            }

            // ----------------- ATTENTION SUB-BLOCK (fused with prev layer's FFN post when pending!) -----------------
            {
                const auto tm = Clock::now();
                mhc_post_pre_fused_avx512(H.data(), pre.data(),
                                          pending_ffn_post ? y_f32.data() : nullptr,
                                          pending_ffn_post ? mhc_prev.data() : nullptr,
                                          T, lw.hc_attn_fn, lw.hc_attn_scale.data(),
                                          lw.hc_attn_base.data(), lw.attn_norm.data(), eps_, hc_eps_, hc_iters_,
                                          opt_.cpu_quant_f32, mhc_p.data(), x_bf16.data(),
                                          lw.ix_src ? x_f32.data() : nullptr);
                pending_ffn_post = false;
                prof_.cpu_mhc_ms += ms_since(tm);
            }

            // Step 1: Fused wq_a + wkv [+ cmp_kv + cmp_gate] on 4x Blackhole TP=4 (zero malloc!)
            const uint32_t wa_rows_chip = lw.wqa_kv_rows_chip;
            {
                const auto td = Clock::now();
                tp4_.exec_col_to_f32(lw.run_wqa_kv, x_bf16.data(), kDim, wa_rows_chip, T, wa_out.data());
                prof_.bh_dense_ms += ms_since(td);
            }

            // Step 2: CPU AVX-512 q_norm, kv_norm + RoPE -> Host RAM win_ring, compressor -> ckv / ik
            const bool compressed = (lw.ratio > 0u);
            const auto &cs_use = compressed ? cs_yarn : cs_plain;
            const uint32_t pre_nw = use_chunk_kv ? std::min(p0, kWindow) : 0u;
            const uint32_t pre_start = p0 - pre_nw;
            {
                const auto ta = Clock::now();
                if (use_chunk_kv && pre_nw > 0u) {
                    for (uint32_t i = 0; i < pre_nw; ++i) {
                        std::memcpy(fwd_sc_.pre_win_bf16.data() + size_t(i) * kHeadDim,
                                    win_ring_[l].data() + size_t((pre_start + i) % kWindow) * kHeadDim,
                                    kHeadDim * sizeof(uint16_t));
                    }
                }
                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t pos = p0 + t;
                    // Reassemble per-chip slices [q_a(320), kv(128), cmp_kv(128), cmp_gate(128)]
                    alignas(64) float qa[kQLora], kv[kHeadDim], ckv_v[kHeadDim], cgate_v[kHeadDim];
                    for (uint32_t c = 0; c < kChips; ++c) {
                        const float *sc = wa_out.data() + (size_t(t) * kChips + c) * wa_rows_chip;
                        std::memcpy(qa + c * 320u, sc, 320u * sizeof(float));
                        std::memcpy(kv + c * 128u, sc + 320u, 128u * sizeof(float));
                        if (lw.kv_src) {
                            std::memcpy(ckv_v + c * 128u, sc + 448u, 128u * sizeof(float));
                            if (lw.ratio == 2u) std::memcpy(cgate_v + c * 128u, sc + 576u, 128u * sizeof(float));
                        }
                    }
                    rms_norm_f32_to_bf16_avx512(qa, lw.q_norm.data(), q_norm_bf16.data() + size_t(t) * kQLora, kQLora, eps_);

                    // Window KV -> full chunk_kv (when T > kWindow) + Host RAM win_ring tail
                    rms_norm_f32_avx512(kv, lw.kv_norm.data(), kv, kHeadDim, eps_);
                    rope_tail_inplace(kv, kHeadDim, cs_use[t], false);
                    if (use_chunk_kv) {
                        uint16_t *ck = fwd_sc_.chunk_kv_bf16.data() + size_t(t) * kHeadDim;
                        f32_to_bf16_avx512(kv, ck, kHeadDim);
                        if (t + kWindow >= T) {
                            std::memcpy(win_ring_[l].data() + size_t(pos % kWindow) * kHeadDim, ck, kHeadDim * sizeof(uint16_t));
                        }
                    } else {
                        f32_to_bf16_avx512(kv, win_ring_[l].data() + size_t(pos % kWindow) * kHeadDim, kHeadDim);
                    }

                    // Compressor (kv_src layers: 2, 8, 14, 20)
                    if (lw.kv_src) {
                        alignas(64) float lat[kHeadDim];
                        bool emit = false;
                        if (lw.ratio == 2u) {
                            const uint32_t slot = pos & 1u;
                            std::memcpy(cmp_state_[l].data() + size_t(slot) * kHeadDim, ckv_v, kHeadDim * sizeof(float));
                            std::memcpy(cmp_state_[l].data() + size_t(2u + slot) * kHeadDim, cgate_v, kHeadDim * sizeof(float));
                            if (save_backup) cmp_snap_[l][t] = cmp_state_[l];
                            if (slot == 1u) {
                                cmp_pool2_avx512(cmp_state_[l].data(), cmp_state_[l].data() + kHeadDim,
                                                 cmp_state_[l].data() + 2u * kHeadDim, cmp_state_[l].data() + 3u * kHeadDim, lat);
                                emit = true;
                            }
                        } else {
                            std::memcpy(lat, ckv_v, kHeadDim * sizeof(float));
                            emit = true;
                        }
                        if (emit) {
                            rms_norm_f32_avx512(lat, lw.cmp_norm.data(), lat, kHeadDim, eps_);
                            const uint32_t row = pos / lw.ratio;
                            ensure_ckv_cap(l, row + 64u);
                            const float *cs_g = (lw.ratio == 2u) ? cs_yarn_prev[t] : cs_yarn[t];
                            if (lw.ix_src) {
                                alignas(64) float key[kIdxDim];
                                for (uint32_t i = 0; i < kIdxDim; ++i) {
                                    key[i] = dot_f32_avx512(lw.ix_wk.data() + size_t(i) * kHeadDim, lat, kHeadDim);
                                }
                                rms_norm_f32_avx512(key, lw.ix_k_norm.data(), key, kIdxDim, eps_);
                                rope_tail_inplace(key, kIdxDim, cs_g, false);
                                if (opt_.kv_fp4) {
                                    quantize_ik_fp4p_row128(key, ik_fp4p_[l].data() + size_t(row) * kKvFp4pRowBytes);
                                    if (l < tasq_idx_.size() && tasq_idx_[l] && row < tasq_idx_[l]->num_encoded()) {
                                        tasq_idx_[l]->truncate(row);
                                    }
                                } else {
                                    f32_to_bf16_avx512(key, ik_[l].data() + size_t(row) * kIdxDim, kIdxDim);
                                }
                                if (row + 1u > ik_len_[l]) ik_len_[l] = row + 1u;
                            }
                            rope_tail_inplace(lat, kHeadDim, cs_g, false);
                            if (opt_.kv_fp4) {
                                quantize_ckv_fp4_row512(lat, ckv_fp4_[l].data() + size_t(row) * kKvFp4RowBytes);
                            } else {
                                f32_to_bf16_avx512(lat, ckv_[l].data() + size_t(row) * kHeadDim, kHeadDim);
                            }
                            if (row + 1u > ckv_len_[l]) ckv_len_[l] = row + 1u;
                        }
                    }
                }
                prof_.cpu_attn_ms += ms_since(ta);
            }

            // M2 Bit-Exact YOCO kv_only=1 Fast Path: after L20 writes win_ring[20] + ckv[20] + ik[20],
            // L20's output and L21..L39 are strictly outside the sliding-window causal cone for chunks <= N - 2414!
            if (yoco_kv_only && l == last_kv_src_layer_) {
                break;
            }

            // Step 3: wq_b [T, 64, 512] directly in BF16 on 4x Blackhole TP=4 (zero BF16->F32->BF16 bounce!)
            {
                const auto td = Clock::now();
                tp4_.exec_col_bf16(lw.run_wqb, q_norm_bf16.data(), kQLora, (kHeads * kHeadDim) / kChips, T, q_64h_bf16.data());
                prof_.bh_dense_ms += ms_since(td);
            }

            // Step 3b: Indexer (on 8 ix_src layers: 2, 8, 14, 20, 24, 28, 32, 36)
            if (lw.ix_src) {
                const uint32_t key_l = lw.ik_owner_layer;
                const uint32_t max_ncmp = (p0 + T) / lw.ratio;
                const bool need_score = (max_ncmp > kIdxTopK);
                if (!need_score) {
                    for (uint32_t t = 0; t < T; ++t) {
                        const uint32_t nc = (p0 + t + 1u) / lw.ratio;
                        cur_nsel[t] = nc;
                        for (uint32_t r = 0; r < nc; ++r) cur_sel[size_t(t) * kIdxTopK + r] = r;
                    }
                } else {
                    std::vector<float> ix_q(size_t(T) * kIdxHeads * kIdxDim);
                    {
                        const auto td = Clock::now();
                        tp4_.exec_col_to_f32(lw.run_ix_wqb, q_norm_bf16.data(), kQLora, (kIdxHeads * kIdxDim) / kChips, T, ix_q.data());
                        prof_.bh_dense_ms += ms_since(td);
                    }
                    const auto ti = Clock::now();
                    const bool is_cand_src = (int32_t(l) == cand_src_);
                    const bool is_cand_flt = (cand_src_ >= 0 && int32_t(l) > cand_src_);
                    const uint32_t eff_tasq_thresh =
                        std::max<uint32_t>(opt_.tasq_thresh,
                                           std::max<uint32_t>(kIdxTopK + 1u, opt_.tasq_rerank > 0u ? (opt_.tasq_rerank + 1u) : (kIdxTopK + 1u)));
                    const bool use_bh_idx = opt_.kv_fp4 && (opt_.bh_idx_thresh > 0u) &&
                                            (!opt_.tasq_idx || T > 16u) &&
                                            (max_ncmp >= opt_.bh_idx_thresh) && (max_ncmp <= 1413120u);
                    const bool use_tasq_batch = !use_bh_idx && opt_.kv_fp4 && opt_.tasq_idx &&
                                                (key_l < tasq_idx_.size()) && (tasq_idx_[key_l] != nullptr) &&
                                                (max_ncmp >= eff_tasq_thresh);
                    if (use_tasq_batch) {
                        // Live TaSQ-128 Two-Stage Zen 5 AVX-512 Indexer (18 B/row L3-resident + exact kKvFp4p rerank!)
                        const auto ts0 = Clock::now();
                        auto &tidx = *tasq_idx_[key_l];
                        const bool was_fitted = tidx.is_fitted();
                        tidx.ensure_synced(ik_fp4p_[key_l].data(), max_ncmp);
                        if (!was_fitted && tidx.is_fitted()) ++prof_.tasq_calibs;
                        prof_.tasq_sync_ms += ms_since(ts0);

                        std::vector<float> sc_buf;
                        std::vector<uint32_t> rid_buf;
                        for (uint32_t t = 0; t < T; ++t) {
                            const uint32_t nc = (p0 + t + 1u) / lw.ratio;
                            if (nc <= kIdxTopK) {
                                cur_nsel[t] = nc;
                                for (uint32_t r = 0; r < nc; ++r) cur_sel[size_t(t) * kIdxTopK + r] = r;
                                if (is_cand_src) cur_ncand[t] = 0u;
                                continue;
                            }
                            float w32[kIdxHeads];
                            const float *xt = x_f32.data() + size_t(t) * kDim;
                            for (uint32_t h = 0; h < kIdxHeads; ++h) {
                                w32[h] = dot_f32_avx512(lw.ix_proj.data() + size_t(h) * kDim, xt, kDim) * kIdxWScale;
                            }
                            alignas(64) uint16_t qb[kIdxHeads * kIdxDim];
                            for (uint32_t h = 0; h < kIdxHeads; ++h) {
                                float *qh = ix_q.data() + (size_t(t) * kIdxHeads + h) * kIdxDim;
                                rope_tail_inplace(qh, kIdxDim, cs_use[t], false);
                                f32_to_bf16_avx512(qh, qb + size_t(h) * kIdxDim, kIdxDim);
                            }
                            if (nc >= eff_tasq_thresh) {
                                const auto tq0 = Clock::now();
                                cur_nsel[t] = tidx.select_topk_two_stage(
                                    qb, w32, ik_fp4p_[key_l].data(), nc, kIdxTopK, opt_.tasq_rerank,
                                    cur_sel.data() + size_t(t) * kIdxTopK);
                                prof_.tasq_query_ms += ms_since(tq0);
                                ++prof_.tasq_hits;
                                if (is_cand_src) cur_ncand[t] = 0u;
                            } else {
                                if (sc_buf.size() < nc) { sc_buf.resize(nc); rid_buf.resize(nc); }
                                uint32_t cnt = 0u;
                                const bool use_flt = is_cand_flt && (nc > kCandRows) && (cur_ncand[t] > 0u);
                                index_score_fp4p_one_query_avx512(
                                    qb, w32, ik_fp4p_[key_l].data(), nc,
                                    use_flt ? (cur_cand.data() + size_t(t) * kCandBlocks) : nullptr,
                                    use_flt ? cur_ncand[t] : 0u, sc_buf.data(), rid_buf.data(), cnt);
                                cur_nsel[t] = select_topk_ascending(sc_buf.data(), rid_buf.data(), cnt, kIdxTopK,
                                                                    cur_sel.data() + size_t(t) * kIdxTopK);
                                if (is_cand_src && nc > kCandRows) {
                                    cur_ncand[t] = select_cand_blocks_2048(sc_buf.data(), nc, cur_cand.data() + size_t(t) * kCandBlocks);
                                } else if (is_cand_src) {
                                    cur_ncand[t] = 0u;
                                }
                            }
                        }
                    } else if (use_bh_idx) {
                        // M10c: 4-chip 480-tile BFP8_K Indexer Top-K (73 TFLOP/s, exact full-context top-512!)
                        std::vector<uint16_t> ix_q_bf16(size_t(T) * kIdxHeads * kIdxDim);
                        std::vector<float> ix_w32(size_t(T) * kIdxHeads);
                        std::vector<int32_t> q_lims(T);
                        #pragma omp parallel for schedule(static) if (T >= 8u)
                        for (uint32_t t = 0; t < T; ++t) {
                            q_lims[t] = int32_t((p0 + t + 1u) / lw.ratio);
                            const float *xt = x_f32.data() + size_t(t) * kDim;
                            float *wt = ix_w32.data() + size_t(t) * kIdxHeads;
                            for (uint32_t h = 0; h < kIdxHeads; ++h) {
                                wt[h] = dot_f32_avx512(lw.ix_proj.data() + size_t(h) * kDim, xt, kDim) * kIdxWScale;
                            }
                            uint16_t *qb = ix_q_bf16.data() + size_t(t) * kIdxHeads * kIdxDim;
                            for (uint32_t h = 0; h < kIdxHeads; ++h) {
                                float *qh = ix_q.data() + (size_t(t) * kIdxHeads + h) * kIdxDim;
                                rope_tail_inplace(qh, kIdxDim, cs_use[t], false);
                                f32_to_bf16_avx512(qh, qb + size_t(h) * kIdxDim, kIdxDim);
                            }
                            if (is_cand_src) cur_ncand[t] = 0u;
                        }
                        tp4_.exec_index_topk_fp4p_tp4(key_l, kv_epoch_, ik_fp4p_[key_l].data(), max_ncmp,
                                                      ix_q_bf16.data(), ix_w32.data(), q_lims.data(),
                                                      T, kIdxTopK, cur_sel.data(), cur_nsel.data());
                    } else {
                        std::vector<float> sc_buf(max_ncmp);
                        std::vector<uint32_t> rid_buf(max_ncmp);
                        for (uint32_t t = 0; t < T; ++t) {
                            const uint32_t nc = (p0 + t + 1u) / lw.ratio;
                            if (nc <= kIdxTopK) {
                                cur_nsel[t] = nc;
                                for (uint32_t r = 0; r < nc; ++r) cur_sel[size_t(t) * kIdxTopK + r] = r;
                                if (is_cand_src) cur_ncand[t] = 0u;
                                continue;
                            }
                            float w32[kIdxHeads];
                            const float *xt = x_f32.data() + size_t(t) * kDim;
                            for (uint32_t h = 0; h < kIdxHeads; ++h) {
                                w32[h] = dot_f32_avx512(lw.ix_proj.data() + size_t(h) * kDim, xt, kDim) * kIdxWScale;
                            }
                            alignas(64) uint16_t qb[kIdxHeads * kIdxDim];
                            for (uint32_t h = 0; h < kIdxHeads; ++h) {
                                float *qh = ix_q.data() + (size_t(t) * kIdxHeads + h) * kIdxDim;
                                rope_tail_inplace(qh, kIdxDim, cs_use[t], false);
                                f32_to_bf16_avx512(qh, qb + size_t(h) * kIdxDim, kIdxDim);
                            }
                            uint32_t cnt = 0;
                            const bool use_flt = is_cand_flt && (nc > kCandRows) && (cur_ncand[t] > 0u);
                            if (opt_.kv_fp4) {
                                index_score_fp4p_one_query_avx512(
                                    qb, w32, ik_fp4p_[key_l].data(), nc,
                                    use_flt ? (cur_cand.data() + size_t(t) * kCandBlocks) : nullptr,
                                    use_flt ? cur_ncand[t] : 0u,
                                    sc_buf.data(), rid_buf.data(), cnt);
                            } else {
                                index_score_one_query_avx512(
                                    qb, w32, ik_[key_l].data(), nc,
                                    use_flt ? (cur_cand.data() + size_t(t) * kCandBlocks) : nullptr,
                                    use_flt ? cur_ncand[t] : 0u,
                                    sc_buf.data(), rid_buf.data(), cnt);
                            }
                            cur_nsel[t] = select_topk_ascending(sc_buf.data(), rid_buf.data(), cnt, kIdxTopK,
                                                                cur_sel.data() + size_t(t) * kIdxTopK);
                            if (is_cand_src && nc > kCandRows) {
                                cur_ncand[t] = select_cand_blocks_2048(sc_buf.data(), nc, cur_cand.data() + size_t(t) * kCandBlocks);
                            } else if (is_cand_src) {
                                cur_ncand[t] = 0u;
                            }
                        }
                    }
                    prof_.cpu_idx_ms += ms_since(ti);
                }
            }

            // Step 4+5: Zen 5 AVX512_BF16 Flash Sparse Attention over Host RAM KV cache (kKvFp4 288 B/r or BF16!)
            {
                const auto ta = Clock::now();
                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t pos = p0 + t;
                    const uint32_t nw = std::min(pos + 1u, kWindow);
                    const uint32_t w_start = (pos + 1u > kWindow) ? (pos + 1u - kWindow) : 0u;
                    nwin_buf[t] = nw;
                    for (uint32_t i = 0; i < nw; ++i) {
                        const uint32_t w_abs = w_start + i;
                        if (use_chunk_kv) {
                            if (w_abs >= p0) {
                                wptrs_buf[size_t(t) * kWindow + i] = fwd_sc_.chunk_kv_bf16.data() + size_t(w_abs - p0) * kHeadDim;
                            } else {
                                wptrs_buf[size_t(t) * kWindow + i] = fwd_sc_.pre_win_bf16.data() + size_t(w_abs - pre_start) * kHeadDim;
                            }
                        } else if (need_ring_bak && w_abs < p0 && w_abs + kWindow >= p0 && w_abs + kWindow < p0 + T) {
                            wptrs_buf[size_t(t) * kWindow + i] = ring_bak_[l].data() + size_t(w_abs + kWindow - p0) * kHeadDim;
                        } else {
                            wptrs_buf[size_t(t) * kWindow + i] = win_ring_[l].data() + size_t(w_abs % kWindow) * kHeadDim;
                        }
                    }
                }
                const uint32_t ckv_l = lw.ckv_owner_layer;
                if (opt_.kv_fp4) {
                    sparse_attn_fp4_batch_avx512(q_64h_bf16.data(), T, wptrs_buf.data(), nwin_buf.data(), kWindow,
                                                 compressed ? ckv_fp4_[ckv_l].data() : nullptr,
                                                 compressed ? cur_sel.data() : nullptr,
                                                 compressed ? cur_nsel.data() : nullptr, kIdxTopK,
                                                 lw.sinks.data(), cs_use.data(), o_64h_bf16.data());
                } else {
                    sparse_attn_bf16_batch_avx512(q_64h_bf16.data(), T, wptrs_buf.data(), nwin_buf.data(), kWindow,
                                                  compressed ? ckv_[ckv_l].data() : nullptr,
                                                  compressed ? cur_sel.data() : nullptr,
                                                  compressed ? cur_nsel.data() : nullptr, kIdxTopK,
                                                  lw.sinks.data(), cs_use.data(), o_64h_bf16.data());
                }
                prof_.cpu_attn_ms += ms_since(ta);
            }

            // Step 6+7+8: Fused per-chip (2x wo_a) -> K-sharded wo_b (5120 x 2048/ch, 120/120 tiles, 1 barrier!)
            {
                const auto td = Clock::now();
                tp4_.exec_woa_wob_kshard_tp4(lw.run_woa0, lw.run_woa1, lw.run_wob, o_64h_bf16.data(), T, y_f32.data());
                prof_.bh_dense_ms += ms_since(td);
            }

            // ----------------- MoE SUB-BLOCK (fused Post-Attn mHC + Pre-FFN mHC in 1 OpenMP region!) -----------------
            {
                const auto tm = Clock::now();
                const bool need_x_f32 = (!opt_.bh_router || T > 256u || opt_.vram_budget_pct < 100u ||
                                         opt_.expert_mode == ExpertMode::Bfp4Offload || opt_.expert_mode == ExpertMode::Iq3Offload);
                mhc_post_pre_fused_avx512(H.data(), pre.data(), y_f32.data(), mhc_p.data(), T,
                                          lw.hc_ffn_fn, lw.hc_ffn_scale.data(), lw.hc_ffn_base.data(),
                                          lw.ffn_norm.data(), eps_, hc_eps_, hc_iters_,
                                          opt_.cpu_quant_f32, mhc_prev.data(), x_bf16.data(),
                                          need_x_f32 ? x_f32.data() : nullptr);
                prof_.cpu_mhc_ms += ms_since(tm);
            }

            // Router (BH BFP8 when --bh-router && T<=256, else BT=6 Zen 5 AVX-512 VNNI Q8) -> top-6 per token
            if (!is_prefill) {
                // Zero-malloc fixed-size fast decode path (T <= 16 -> eliminates ~2,000 malloc/free per round!)
                BhMoeExpertEntry hot_ent[128], cold_ent[128];
                uint32_t n_hot_e = 0, n_cold_e = 0;
                Ds41LaneBatchExpert cpu_ent[64];
                uint32_t n_cpu_e = 0;
                const uint32_t hot_st = tp4_.n_hot_slots() ? tp4_.hot_pool(0).slot_stride : 0u;
                const uint32_t cold_st = tp4_.n_cold_slots() ? tp4_.cold_pool(0).slot_stride : 0u;
                const uint16_t eflag = (lw.clamp <= 0.0f) ? BH_MOE_ENTRY_FLAG_NO_CLAMP : 0u;
                {
                    const auto tr = Clock::now();
                    if (opt_.bh_router && T <= 256u) {
                        tp4_.exec_col_to_f32(lw.run_router, x_bf16.data(), kDim, kExperts / kChips, T, router_logits.data());
                    } else {
                        gemv_q8_batch_avx512(lw.router_w, x_f32.data(), T, router_logits.data(), opt_.cpu_quant_f32);
                    }
                    int16_t gmap[kExperts];
                    std::memset(gmap, 0xFF, sizeof(gmap));
                    uint32_t ids[kTopK];
                    float wts[kTopK];
                    for (uint32_t t = 0; t < T; ++t) {
                        route_topk_generic(router_logits.data() + size_t(t) * kExperts, lw.router_bias.data(),
                                           kExperts, kTopK, ids, wts);
                        for (uint32_t q = 0; q < kTopK; ++q) {
                            const uint32_t e = ids[q];
                            const uint32_t gid = l * kExperts + e;
                            if (gid < exp_hits_.size()) ++exp_hits_[gid];
                            lfu_tracker_.record_hit(gid);
                            const ExpertSlotLoc loc = exp_loc_[gid];
                            if (loc.tier == ExpertTier::Hot) {
                                ++prof_.hot_hits;
                                int16_t idx = gmap[e];
                                if (idx < 0) {
                                    idx = int16_t(n_hot_e++);
                                    gmap[e] = idx;
                                    auto &en = hot_ent[idx];
                                    en = BhMoeExpertEntry{};
                                    en.run_gu = Tp4Accel::kRunHotGu;
                                    en.run_dn = Tp4Accel::kRunHotDn;
                                    en.dram_delta_gu = loc.slot * hot_st;
                                    en.dram_delta_dn = loc.slot * hot_st;
                                    en.flags = eflag;
                                }
                                auto &en = hot_ent[idx];
                                en.tok_idx[en.n_tok] = uint8_t(t);
                                en.weight[en.n_tok] = wts[q];
                                ++en.n_tok;
                            } else if (loc.tier == ExpertTier::Cold) {
                                ++prof_.cold_hits;
                                int16_t idx = gmap[e];
                                if (idx < 0) {
                                    idx = int16_t(n_cold_e++);
                                    gmap[e] = idx;
                                    auto &en = cold_ent[idx];
                                    en = BhMoeExpertEntry{};
                                    en.run_gu = Tp4Accel::kRunColdGu;
                                    en.run_dn = Tp4Accel::kRunColdDn;
                                    en.dram_delta_gu = loc.slot * cold_st;
                                    en.dram_delta_dn = loc.slot * cold_st;
                                    en.flags = eflag;
                                }
                                auto &en = cold_ent[idx];
                                en.tok_idx[en.n_tok] = uint8_t(t);
                                en.weight[en.n_tok] = wts[q];
                                ++en.n_tok;
                            } else {
                                ++prof_.cpu_hits;
                                int16_t idx = gmap[e];
                                if (idx < 0) {
                                    idx = int16_t(n_cpu_e++);
                                    gmap[e] = idx;
                                    auto &be = cpu_ent[idx];
                                    be = Ds41LaneBatchExpert{};
                                    be.exp.w1 = reinterpret_cast<const uint8_t *>(lw.t_w1->data) + size_t(e) * lw.w13_exp_bytes;
                                    be.exp.w3 = reinterpret_cast<const uint8_t *>(lw.t_w3->data) + size_t(e) * lw.w13_exp_bytes;
                                    be.exp.w2 = reinterpret_cast<const uint8_t *>(lw.t_w2->data) + size_t(e) * lw.w2_exp_bytes;
                                    be.exp.t13 = lw.t_w1->type;
                                    be.exp.t2 = lw.t_w2->type;
                                }
                                auto &be = cpu_ent[idx];
                                be.tok_idx[be.tok_count] = t;
                                be.tok_wt[be.tok_count] = wts[q];
                                ++be.tok_count;
                            }
                        }
                    }
                    prof_.cpu_route_ms += ms_since(tr);
                }

                // Assemble format-sorted [HOT -> COLD -> Shared] in stack array (zero heap alloc!)
                const auto tmo = Clock::now();
                BhMoeExpertEntry ment[128];
                uint32_t n_ment = 0;
                if (n_hot_e) { std::memcpy(ment, hot_ent, n_hot_e * sizeof(BhMoeExpertEntry)); n_ment += n_hot_e; }
                if (n_cold_e) { std::memcpy(ment + n_ment, cold_ent, n_cold_e * sizeof(BhMoeExpertEntry)); n_ment += n_cold_e; }
                {
                    BhMoeExpertEntry &sh = ment[n_ment++];
                    sh = BhMoeExpertEntry{};
                    sh.run_gu = uint16_t(lw.run_sh_gu);
                    sh.run_dn = uint16_t(lw.run_sh_dn);
                    sh.n_tok = uint16_t(T);
                    sh.flags = (lw.clamp_sh <= 0.0f) ? BH_MOE_ENTRY_FLAG_NO_CLAMP : 0u;
                    for (uint32_t t = 0; t < T; ++t) {
                        sh.tok_idx[t] = uint8_t(t);
                        sh.weight[t] = 1.0f;
                    }
                }
                if (n_cpu_e == 0u) {
                    tp4_.exec_moe_layer_tp4(x_bf16.data(), T, ment, n_ment, y_f32.data(), lw.clamp, nullptr);
                    prof_.bh_moe_ms += ms_since(tmo);
                } else {
                    std::vector<float> cpu_y(size_t(T) * kDim, 0.0f);
                    double cpu_ms = 0.0;
                    const float *xs[8]{};
                    float *ys[8]{};
                    for (uint32_t t = 0; t < T; ++t) {
                        xs[t] = x_f32.data() + size_t(t) * kDim;
                        ys[t] = cpu_y.data() + size_t(t) * kDim;
                    }
                    tp4_.exec_moe_layer_tp4(x_bf16.data(), T, ment, n_ment, y_f32.data(), lw.clamp, [&]() {
                        const auto tc0 = Clock::now();
                        ds41_lane_layer_batch(lane_pool_, cpu_ent, n_cpu_e, xs, T, lw.clamp, ys);
                        cpu_ms = ms_since(tc0);
                    });
                    add_f32_inplace_avx512(y_f32.data(), cpu_y.data(), size_t(T) * kDim);
                    prof_.bh_moe_ms += ms_since(tmo);
                    prof_.cpu_offload_ms += cpu_ms;
                }
            } else {
                // Prefill path (T > 16): M10a GDDR6-resident BH_CMD_PREFILL_MOE
                struct ExpGroup {
                    uint32_t exp_id;
                    ExpertSlotLoc loc;
                    std::vector<uint16_t> toks;
                    std::vector<float> wts;
                };
                std::vector<ExpGroup> bh_hot, bh_cold, cpu_off;
                {
                    if (opt_.bh_router && T <= 256u) {
                        tp4_.exec_col_to_f32(lw.run_router, x_bf16.data(), kDim, kExperts / kChips, T, router_logits.data());
                    } else {
                        gemv_q8_batch_avx512(lw.router_w, x_f32.data(), T, router_logits.data(), opt_.cpu_quant_f32);
                    }
                    std::array<int32_t, kExperts> gmap;
                    gmap.fill(-1);
                    std::vector<ExpGroup> groups;
                    groups.reserve(kExperts);
                    uint32_t ids[kTopK];
                    float wts[kTopK];
                    for (uint32_t t = 0; t < T; ++t) {
                        route_topk_generic(router_logits.data() + size_t(t) * kExperts, lw.router_bias.data(),
                                           kExperts, kTopK, ids, wts);
                        for (uint32_t q = 0; q < kTopK; ++q) {
                            const uint32_t e = ids[q];
                            const uint32_t gid = l * kExperts + e;
                            lfu_tracker_.record_hit(gid, 0.25f);
                            const ExpertSlotLoc loc = exp_loc_[gid];
                            int32_t gi = gmap[e];
                            if (gi < 0) {
                                gi = int32_t(groups.size());
                                gmap[e] = gi;
                                groups.push_back(ExpGroup{e, loc, {}, {}});
                            }
                            groups[size_t(gi)].toks.push_back(uint16_t(t));
                            groups[size_t(gi)].wts.push_back(wts[q]);
                        }
                    }
                    for (auto &g : groups) {
                        if (g.loc.tier == ExpertTier::Hot) bh_hot.push_back(std::move(g));
                        else if (g.loc.tier == ExpertTier::Cold) bh_cold.push_back(std::move(g));
                        else cpu_off.push_back(std::move(g));
                    }
                }
                std::vector<BhPrefillMoeEntry> pent;
                std::vector<uint16_t> pids;
                std::vector<float> pwts;
                const uint32_t hot_st = tp4_.n_hot_slots() ? tp4_.hot_pool(0).slot_stride : 0u;
                const uint32_t cold_st = tp4_.n_cold_slots() ? tp4_.cold_pool(0).slot_stride : 0u;
                auto push_pf = [&](const std::vector<ExpGroup> &vec, uint16_t rgu, uint16_t rdn, uint32_t st) {
                    for (const auto &g : vec) {
                        BhPrefillMoeEntry pe{};
                        pe.run_gu = rgu;
                        pe.run_dn = rdn;
                        pe.dram_delta_gu = g.loc.slot * st;
                        pe.dram_delta_dn = g.loc.slot * st;
                        pe.pair_offset = uint32_t(pids.size());
                        pe.n_tok = uint32_t(g.toks.size());
                        pe.flags = (lw.clamp <= 0.0f) ? BH_MOE_ENTRY_FLAG_NO_CLAMP : 0u;
                        for (size_t i = 0; i < g.toks.size(); ++i) {
                            pids.push_back(g.toks[i]);
                            pwts.push_back(g.wts[i]);
                        }
                        pent.push_back(pe);
                    }
                };
                push_pf(bh_hot, Tp4Accel::kRunHotGu, Tp4Accel::kRunHotDn, hot_st);
                push_pf(bh_cold, Tp4Accel::kRunColdGu, Tp4Accel::kRunColdDn, cold_st);
                {
                    BhPrefillMoeEntry sh{};
                    sh.run_gu = uint16_t(lw.run_sh_gu);
                    sh.run_dn = uint16_t(lw.run_sh_dn);
                    sh.pair_offset = uint32_t(pids.size());
                    sh.n_tok = T;
                    sh.flags = (lw.clamp_sh <= 0.0f) ? BH_MOE_ENTRY_FLAG_NO_CLAMP : 0u;
                    for (uint32_t t = 0; t < T; ++t) {
                        pids.push_back(uint16_t(t));
                        pwts.push_back(1.0f);
                    }
                    pent.push_back(sh);
                }
                tp4_.exec_prefill_moe_tp4(x_bf16.data(), T, pent.data(), uint32_t(pent.size()),
                                          pids.data(), pwts.data(), uint32_t(pids.size()), y_f32.data(), lw.clamp);
                if (!cpu_off.empty()) {
                    run_cpu_offload_prefill(l, cpu_off, x_f32.data(), T, lw.clamp, y_f32.data());
                }
            }

            // Defer Post-FFN mHC to fuse into Layer l+1 Attn entry (or flush after last layer L-1)
            pending_ffn_post = true;
        }
        if (pending_ffn_post) {
            const auto tm = Clock::now();
            mhc_post_batch_avx512(H.data(), pre.data(), y_f32.data(), mhc_prev.data(), T);
            prof_.cpu_mhc_ms += ms_since(tm);
        }

        if (p0 + T > seq_len_) seq_len_ = p0 + T;
        if (active_tokens_.size() < seq_len_) active_tokens_.resize(seq_len_);
        for (uint32_t t = 0; t < T; ++t) active_tokens_[p0 + t] = hist[p0 + t];

        // Final collapse + output_norm + zero-copy 4-chip parallel LM Head & 4-way AVX-512 Argmax / Top-64!
        if (compute_head) {
            const auto th = Clock::now();
            collapse_norm_batch_avx512(H.data(), pre.data(), out_norm_w_.data(), T, eps_, x_bf16.data());
            if (top64_out != nullptr && sample_temp > 0.0f) {
                tp4_.exec_head_top64_tp4(run_lm_head_, x_bf16.data(), kDim, kVocab / kChips, T,
                                         sample_temp, sample_top_p, sample_top_k, sample_min_p, top64_out);
            } else {
                tp4_.exec_head_argmax_tp4(run_lm_head_, x_bf16.data(), kDim, kVocab / kChips, T, logits_bf16_out, greedy_out);
            }
            prof_.bh_head_ms += ms_since(th);
        }

        if (!is_prefill) {
            prof_.total_ms += ms_since(t_fwd0);
        }
    }

    // Exact KV rollback after DSpark speculative verify accepted `keep` (< T) tokens
    void rollback_verify(uint32_t p0, uint32_t keep, uint32_t T) {
        if (keep >= T) return;
        const uint32_t L = opt_.n_layers;
        for (uint32_t l = 0; l < L; ++l) {
            for (uint32_t t = keep; t < T; ++t) {
                const uint32_t sl = (p0 + t) % kWindow;
                std::memcpy(win_ring_[l].data() + size_t(sl) * kHeadDim,
                            ring_bak_[l].data() + size_t(t) * kHeadDim, kHeadDim * 2u);
            }
            if (is_kv_src_[l]) {
                const uint32_t valid_rows = (p0 + keep) / uint32_t(ratios_[l]);
                ckv_len_[l] = valid_rows;
                if (is_ix_src_[l]) {
                    ik_len_[l] = valid_rows;
                    if (l < tasq_idx_.size() && tasq_idx_[l]) tasq_idx_[l]->truncate(valid_rows);
                }
                if (ratios_[l] == 2) {
                    cmp_state_[l] = (keep > 0u) ? cmp_snap_[l][keep - 1u] : cmp_bak_init_[l];
                }
            }
        }
        seq_len_ = p0 + keep;
        active_tokens_.resize(seq_len_);
        ++kv_epoch_;
    }

    // -------------------------------------------------------------------------
    // DSpark-3 Speculative Drafter: Seed & Draft (4x Blackhole TP=4 + Zen 5 AVX-512)
    // -------------------------------------------------------------------------
    void dspark_seed(uint32_t p0, uint32_t n, const float *taps_n_3_5120) {
        if (!dspark_enabled_ || n == 0u) return;
        const auto ts = std::chrono::steady_clock::now();
        // K-sharded dspark.fc (5120 x 3840/ch): 7.5 KiB/tok -> up to 12 tokens/call in BH_INPUT_BYTES=96 KiB!
        for (uint32_t a = 0; a < n; a += 12u) {
            const uint32_t na = std::min(12u, n - a);
            ds_sc_.ensure_seed(na);
            f32_to_bf16_avx512(taps_n_3_5120 + size_t(a) * 3u * kDim, ds_sc_.seed_in.data(), size_t(na) * 3u * kDim);
            tp4_.exec_kshard_to_f32(ds_run_fc_, ds_sc_.seed_in.data(), 3u * kDim, kDim, na, ds_sc_.seed_proj.data());
            for (uint32_t t = 0; t < na; ++t) {
                rms_norm_f32_to_bf16_avx512(ds_sc_.seed_proj.data() + size_t(t) * kDim, ds_enc_norm_.data(),
                                            ds_sc_.seed_enc.data() + size_t(t) * kDim, kDim, dspark_eps_);
            }
            for (uint32_t b = 0; b < kDsparkBlocks; ++b) {
                tp4_.exec_col_to_f32(ds_blks_[b].run_wqa_kv, ds_sc_.seed_enc.data(), kDim, 448u, na, ds_sc_.seed_wa.data());
                for (uint32_t t = 0; t < na; ++t) {
                    alignas(64) float kv[kHeadDim];
                    for (uint32_t c = 0; c < kChips; ++c) {
                        std::memcpy(kv + c * 128u, ds_sc_.seed_wa.data() + (size_t(t) * kChips + c) * 448u + 320u, 128u * sizeof(float));
                    }
                    rms_norm_f32_avx512(kv, ds_blks_[b].kv_norm.data(), kv, kHeadDim, dspark_eps_);
                    rope_tail_inplace(kv, kHeadDim, rope_.row(p0 + a + t, false), false);
                    f32_to_bf16_avx512(kv, dspark_ring_[b].data() + size_t((p0 + a + t) % kWindow) * kHeadDim, kHeadDim);
                }
            }
        }
        dspark_seeded_len_ = p0 + n;
        prof_.dspark_seed_ms += ms_since(ts);
    }

    uint32_t dspark_draft(uint32_t p0, uint32_t anchor_tok, uint32_t *draft_toks_out,
                          TopKLogits64 *draft_q_out = nullptr,
                          float sample_temp = 0.0f, float sample_top_p = 1.0f,
                          uint32_t sample_top_k = 0u, float sample_min_p = 0.0f,
                          uint64_t *rng_state = nullptr,
                          uint32_t max_depth_ov = 0u, float conf_ov = -1.0f, float cum_ov = -1.0f) {
        if (!dspark_enabled_) return 0u;
        const auto td = std::chrono::steady_clock::now();
        const uint32_t T = (max_depth_ov > 0u) ? std::min(dspark_block_, max_depth_ov) : dspark_block_;
        const uint32_t nw_ring = std::min(p0, kWindow);
        const uint32_t w_start = (p0 > kWindow) ? (p0 - kWindow) : 0u;
        const uint32_t n_tot = nw_ring + T;
        ds_sc_.ensure_draft(T, n_tot);

        auto &H = ds_sc_.H;
        auto &pre = ds_sc_.pre;
        auto &mhc_p = ds_sc_.mhc_p;
        auto &mhc_prev = ds_sc_.mhc_prev;
        auto &x_bf16 = ds_sc_.x_bf16;
        auto &x_f32 = ds_sc_.x_f32;
        auto &y_f32 = ds_sc_.y_f32;
        auto &q_norm_bf16 = ds_sc_.q_norm_bf16;
        auto &q_64h_bf16 = ds_sc_.q_64h_bf16;
        auto &o_64h_bf16 = ds_sc_.o_64h_bf16;
        auto &cur_kv = ds_sc_.cur_kv;
        auto &rtr_lg = ds_sc_.rtr_lg;
        auto &wa_out = ds_sc_.wa_out;
        auto &wptrs = ds_sc_.wptrs;
        auto &nwin = ds_sc_.nwin;
        auto &cs_tok = ds_sc_.cs_tok;
        auto &xh = ds_sc_.xh;

        std::memset(pre.data(), 0, size_t(T) * kHc * sizeof(float));
        {
            float *h0 = H.data();
            ds41_dequant(embd_->type, reinterpret_cast<const uint8_t *>(embd_->data) + size_t(anchor_tok) * embd_rb_, h0, kDim);
            for (uint32_t j = 1u; j < kHc; ++j) std::memcpy(h0 + size_t(j) * kDim, h0, kDim * sizeof(float));
            pre[0] = 1.0f;
            for (uint32_t t = 1u; t < T; ++t) {
                float *ht = H.data() + size_t(t) * kHc * kDim;
                for (uint32_t j = 0u; j < kHc; ++j) std::memcpy(ht + size_t(j) * kDim, ds_noise_emb_.data(), kDim * sizeof(float));
                pre[size_t(t) * kHc] = 1.0f;
            }
        }
        for (uint32_t t = 0; t < T; ++t) {
            cs_tok[t] = rope_.row(p0 + t, false);
            nwin[t] = n_tot;
        }

        for (uint32_t b = 0; b < kDsparkBlocks; ++b) {
            const DsparkBlockW &bw = ds_blks_[b];
            mhc_post_pre_fused_avx512(H.data(), pre.data(),
                                      (b > 0u) ? y_f32.data() : nullptr,
                                      (b > 0u) ? mhc_prev.data() : nullptr,
                                      T, bw.hc_attn_fn, bw.hc_attn_scale.data(),
                                      bw.hc_attn_base.data(), bw.attn_norm.data(), dspark_eps_, dspark_hc_eps_, dspark_hc_iters_,
                                      opt_.cpu_quant_f32, mhc_p.data(), x_bf16.data());

            tp4_.exec_col_to_f32(bw.run_wqa_kv, x_bf16.data(), kDim, 448u, T, wa_out.data());
            for (uint32_t t = 0; t < T; ++t) {
                alignas(64) float qa[kQLora], kv[kHeadDim];
                for (uint32_t c = 0; c < kChips; ++c) {
                    const float *sc = wa_out.data() + (size_t(t) * kChips + c) * 448u;
                    std::memcpy(qa + c * 320u, sc, 320u * sizeof(float));
                    std::memcpy(kv + c * 128u, sc + 320u, 128u * sizeof(float));
                }
                rms_norm_f32_to_bf16_avx512(qa, bw.q_norm.data(), q_norm_bf16.data() + size_t(t) * kQLora, kQLora, dspark_eps_);
                rms_norm_f32_avx512(kv, bw.kv_norm.data(), kv, kHeadDim, dspark_eps_);
                rope_tail_inplace(kv, kHeadDim, cs_tok[t], false);
                f32_to_bf16_avx512(kv, cur_kv.data() + size_t(t) * kHeadDim, kHeadDim);
            }

            tp4_.exec_col_bf16(bw.run_wqb, q_norm_bf16.data(), kQLora, (kHeads * kHeadDim) / kChips, T, q_64h_bf16.data());

            // Bidirectional sliding-window attention: all T tokens see ring[w_start..p0-1] + cur_kv[0..T-1]!
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t i = 0; i < nw_ring; ++i)
                    wptrs[size_t(t) * n_tot + i] = dspark_ring_[b].data() + size_t((w_start + i) % kWindow) * kHeadDim;
                for (uint32_t i = 0; i < T; ++i)
                    wptrs[size_t(t) * n_tot + nw_ring + i] = cur_kv.data() + size_t(i) * kHeadDim;
            }
            sparse_attn_bf16_batch_avx512(q_64h_bf16.data(), T, wptrs.data(), nwin.data(), n_tot,
                                          nullptr, nullptr, nullptr, 0u, bw.sinks.data(), cs_tok.data(), o_64h_bf16.data());

            tp4_.exec_woa_wob_kshard_tp4(bw.run_woa0, bw.run_woa1, bw.run_wob, o_64h_bf16.data(), T, y_f32.data());

            // DSpark MoE (fused Post-Attn + Pre-FFN mHC, zero heap alloc!)
            mhc_post_pre_fused_avx512(H.data(), pre.data(), y_f32.data(), mhc_p.data(), T,
                                      bw.hc_ffn_fn, bw.hc_ffn_scale.data(), bw.hc_ffn_base.data(),
                                      bw.ffn_norm.data(), dspark_eps_, dspark_hc_eps_, dspark_hc_iters_,
                                      opt_.cpu_quant_f32, mhc_prev.data(), x_bf16.data(),
                                      opt_.bh_router ? nullptr : x_f32.data());
            if (opt_.bh_router) {
                tp4_.exec_col_to_f32(bw.run_router, x_bf16.data(), kDim, kDsparkExperts / kChips, T, rtr_lg.data());
            } else {
                gemv_q8_batch_avx512(bw.router_w, x_f32.data(), T, rtr_lg.data(), opt_.cpu_quant_f32);
            }

            int16_t gmap[kDsparkExperts];
            std::memset(gmap, 0xFF, sizeof(gmap));
            BhMoeExpertEntry hot_e[32], cold_e[32];
            uint32_t n_hot_e = 0, n_cold_e = 0;
            const uint32_t hot_st = tp4_.n_hot_slots() ? tp4_.hot_pool(0).slot_stride : 0u;
            const uint32_t cold_st = tp4_.n_cold_slots() ? tp4_.cold_pool(0).slot_stride : 0u;
            uint32_t ids[kDsparkTopK];
            float wts[kDsparkTopK];
            for (uint32_t t = 0; t < T; ++t) {
                route_topk_generic(rtr_lg.data() + size_t(t) * kDsparkExperts, bw.router_bias.data(),
                                   kDsparkExperts, kDsparkTopK, ids, wts);
                for (uint32_t q = 0; q < kDsparkTopK; ++q) {
                    const uint32_t e = ids[q];
                    const uint32_t gid = kLayers * kExperts + b * kDsparkExperts + e;
                    const ExpertSlotLoc loc = exp_loc_[gid];
                    const bool is_cold = (loc.tier == ExpertTier::Cold);
                    int16_t idx = gmap[e];
                    if (idx < 0) {
                        idx = is_cold ? int16_t(n_cold_e++) : int16_t(n_hot_e++);
                        gmap[e] = idx;
                        auto &ent = is_cold ? cold_e[idx] : hot_e[idx];
                        ent = BhMoeExpertEntry{};
                        ent.run_gu = is_cold ? Tp4Accel::kRunColdGu : Tp4Accel::kRunHotGu;
                        ent.run_dn = is_cold ? Tp4Accel::kRunColdDn : Tp4Accel::kRunHotDn;
                        const uint32_t st = is_cold ? cold_st : hot_st;
                        ent.dram_delta_gu = loc.slot * st;
                        ent.dram_delta_dn = loc.slot * st;
                    }
                    auto &ent = is_cold ? cold_e[idx] : hot_e[idx];
                    ent.tok_idx[ent.n_tok] = uint8_t(t);
                    ent.weight[ent.n_tok] = wts[q];
                    ++ent.n_tok;
                }
            }
            // Format-sorted [HOT -> COLD -> Shared]
            BhMoeExpertEntry ment[64];
            uint32_t n_ment = 0;
            if (n_hot_e) { std::memcpy(ment, hot_e, n_hot_e * sizeof(BhMoeExpertEntry)); n_ment += n_hot_e; }
            if (n_cold_e) { std::memcpy(ment + n_ment, cold_e, n_cold_e * sizeof(BhMoeExpertEntry)); n_ment += n_cold_e; }
            {
                BhMoeExpertEntry &sh = ment[n_ment++];
                sh = BhMoeExpertEntry{};
                sh.run_gu = uint16_t(bw.run_sh_gu);
                sh.run_dn = uint16_t(bw.run_sh_dn);
                sh.n_tok = uint16_t(T);
                for (uint32_t t = 0; t < T; ++t) {
                    sh.tok_idx[t] = uint8_t(t);
                    sh.weight[t] = 1.0f;
                }
            }
            tp4_.exec_moe_layer_tp4(x_bf16.data(), T, ment, n_ment, y_f32.data(), 10.0f, nullptr);
        }
        mhc_post_batch_avx512(H.data(), pre.data(), y_f32.data(), mhc_prev.data(), T);

        // Collapse + DSpark out_norm + zero-copy 4-chip sharded Draft LM Head!
        collapse_norm_batch_avx512(H.data(), pre.data(), ds_out_norm_.data(), T, dspark_eps_, x_bf16.data(), xh.data());
        tp4_.exec_dspark_head_store_tp4(run_draft_head_, x_bf16.data(), kDim, kVocab / kChips, T);

        // T sequential Markov bias + 4-chip parallel AVX-512 argmax / Top-64 + confidence gating (incl. t == 0 -> keep=0!)
        const float min_cf = (conf_ov >= 0.0f) ? conf_ov : opt_.dspark_conf;
        const float min_cum = (cum_ov >= 0.0f) ? cum_ov : opt_.dspark_cum;
        const bool sampled_mode = (draft_q_out != nullptr && sample_temp > 0.0f && rng_state != nullptr);
        uint32_t prev_tok = anchor_tok;
        uint32_t n_emit = 0;
        float cum_conf = 1.0f;
        for (uint32_t t = 0; t < T; ++t) {
            const uint16_t *mk_e = ds_mk_w1_bf16_.data() + size_t(prev_tok) * kDsparkRank;
            float dot = dot_f32_avx512(xh.data() + size_t(t) * kDim, ds_conf_proj_.data(), kDim);
            for (uint32_t j = 0; j < kDsparkRank; ++j) {
                dot += bf16_to_f32_scalar(mk_e[j]) * ds_conf_proj_[kDim + j];
            }
            const float cf = fast_sigmoid(dot);
            cum_conf *= cf;
            if (cf < min_cf || (min_cum > 0.0f && cum_conf < min_cum)) {
                break; // Skips unnecessary markov_w2 + avoids low-confidence multi-token verify!
            }
            uint32_t best_tok = 0u;
            if (sampled_mode) {
                draft_q_out[n_emit] = tp4_.exec_dspark_markov_top64_tp4(
                    ds_run_mk_w2_, mk_e, kDsparkRank, kVocab / kChips, t,
                    sample_temp, sample_top_p, sample_top_k, sample_min_p);
                best_tok = draft_q_out[n_emit].sample(*rng_state);
            } else {
                best_tok = tp4_.exec_dspark_markov_argmax_tp4(ds_run_mk_w2_, mk_e, kDsparkRank, kVocab / kChips, t);
            }
            draft_toks_out[n_emit++] = best_tok;
            prev_tok = best_tok;
        }
        prof_.dspark_draft_ms += ms_since(td);
        return n_emit;
    }

    // -------------------------------------------------------------------------
    // High-Level Generate (Prefill + Speculative DSpark/Suffix Decode)
    // -------------------------------------------------------------------------
    struct GenStats {
        std::vector<int32_t> generated;
        uint32_t reused_tokens = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        uint32_t rounds = 0;
        uint32_t drafts_offered = 0;
        uint32_t drafts_accepted = 0;
        bool hit_eos = false;
    };

    GenStats generate(const std::vector<int32_t> &prompt_ids, uint32_t max_new,
                      const SamplingParams &sp = SamplingParams{},
                      const std::function<bool(int32_t)> &on_token = nullptr,
                      const std::vector<int32_t> &stop_ids = {}) {
        using Clock = std::chrono::steady_clock;
        GenStats st;
        if (prompt_ids.empty() || prompt_ids.size() >= opt_.max_ctx) return st;

        const auto tp0 = Clock::now();
        std::vector<int32_t> hist = prompt_ids;
        const uint32_t N = uint32_t(prompt_ids.size());
        const uint32_t reused = try_restore_prefix_ram(prompt_ids);
        st.reused_tokens = reused;
        if (reused == 0u) reset_kv();

        sampler_->begin(sp, std::span<const int32_t>(prompt_ids.data(), prompt_ids.size()), 42ull);

        // Prefill prompt[reused .. N - 2] in chunks, then compute logits on position N - 1!
        // M2 Bit-Exact YOCO kv_only=1 skip: for chunks strictly before tail_start = N - yoco_tail,
        // stop after L20 Step 2 (win_ring[20] + ckv[20] + ik[20]), skipping L20b..L39 (~49% compute)!
        const uint32_t before = N - 1u;
        const uint32_t L = opt_.n_layers;
        const bool can_yoco = opt_.yoco_kv_only && (L > last_kv_src_layer_ + 1u);
        const uint32_t yoco_tail = can_yoco
                                       ? (kWindow + ((L - 1u) - (last_kv_src_layer_ + 1u)) * (kWindow - 1u))
                                       : N;
        const uint32_t tail_start = (can_yoco && N > yoco_tail) ? (N - yoco_tail) : 0u;
        uint32_t p = reused;
        double chunk_scale = 1.0;
        std::vector<float> pf_taps;
        while (p < before) {
            const uint32_t rem = before - p;
            const bool do_yoco = can_yoco && (p < tail_start);
            const uint32_t cur_chunk_cap = std::max<uint32_t>(
                256u, std::min<uint32_t>(opt_.prefill_chunk, uint32_t(std::lround(double(opt_.prefill_chunk) * chunk_scale))));
            uint32_t ch = (rem > 16u) ? std::min(rem, cur_chunk_cap) : std::min(rem, 8u);
            if (do_yoco && p + ch > tail_start) {
                ch = tail_start - p;
                if (ch > 8u && ch <= 16u) ch = 8u;
            }
            const bool want_taps = !do_yoco && dspark_enabled_ && (p + ch + kWindow > N);
            if (want_taps) pf_taps.resize(size_t(ch) * 3u * kDim);
            forward_batch(hist, p, ch, /*compute_head=*/false, /*capture_taps=*/want_taps, /*save_backup=*/false,
                          nullptr, nullptr, want_taps ? pf_taps.data() : nullptr, /*yoco_kv_only=*/do_yoco);
            if (want_taps) {
                const uint32_t keep_from = (p + kWindow >= N) ? 0u : (N - kWindow - p);
                if (keep_from < ch) {
                    dspark_seed(p + keep_from, ch - keep_from, pf_taps.data() + size_t(keep_from) * 3u * kDim);
                }
            }
            p += ch;
            if (p < before && opt_.thermal_pace && ch >= 64u) {
                const PaceAction act = thermal_pacer_.pace_prefill_chunk(opt_.soft_temp_c, opt_.hard_temp_c, 2000u);
                if (act.should_abort) {
                    throw std::runtime_error("moduqb2: ThermalPacer hard abort (>= 85 C or new thermal trip during prefill)");
                }
                if (act.pause_ms > 0u) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(act.pause_ms));
                }
                chunk_scale = act.recommended_chunk_scale;
            }
        }

        // Last prompt position N - 1 -> first generated token
        std::vector<uint16_t> logits_buf(size_t(8u) * kVocab);
        uint32_t greedy_arr[8]{};
        std::vector<float> ver_taps(size_t(8u) * 3u * kDim);
        forward_batch(hist, before, 1u, /*compute_head=*/true, /*capture_taps=*/dspark_enabled_, /*save_backup=*/false,
                      sampler_->needs_logits() ? logits_buf.data() : nullptr, greedy_arr,
                      dspark_enabled_ ? ver_taps.data() : nullptr);
        if (dspark_enabled_) dspark_seed(before, 1u, ver_taps.data());

        int32_t tok = sampler_->pick(sampler_->needs_logits() ? logits_buf.data() : nullptr, int32_t(greedy_arr[0]));
        st.prefill_ms = ms_since(tp0);

        auto is_stop = [&](int32_t id) {
            if (uint32_t(id) == eos_) return true;
            for (int32_t s : stop_ids) if (id == s) return true;
            return false;
        };

        if (is_stop(tok)) {
            st.hit_eos = true;
            save_prefix_ram(hist);
            return st;
        }
        st.generated.push_back(tok);
        hist.push_back(tok);
        if (on_token && !on_token(tok)) return st;

        // Reset profiler after prefill so stage breakdown reflects pure decode ms/round!
        prof_.reset();
        const auto td0 = Clock::now();
        const bool can_spec_greedy = dspark_enabled_ && !sampler_->needs_logits();
        const bool can_spec_lossless_temp =
            dspark_enabled_ && (sp.temperature > 0.0) && (std::fabs(sp.repetition_penalty - 1.0) < 1e-6);
        uint64_t spec_rng = sp.seeded ? (sp.seed ^ 0x9E3779B97F4A7C15ull) : 0x517CC1B727220A95ull;
        PriceController price_ctrl;
        if (opt_.price_adaptive) {
            PriceConfig pc{};
            pc.min_depth = 1u;
            pc.max_depth_cap = dspark_block_;
            pc.init_acc_ema = 0.65f;
            price_ctrl.reset(pc);
        }

        while (st.generated.size() < max_new && hist.size() < opt_.max_ctx) {
            const uint32_t pos = uint32_t(hist.size()) - 1u;
            const uint32_t rem = std::min<uint32_t>(max_new - uint32_t(st.generated.size()),
                                                    opt_.max_ctx - uint32_t(hist.size()));
            if (can_spec_greedy && rem >= 2u) {
                const auto trnd0 = Clock::now();
                uint32_t drafts[8]{};
                uint32_t max_d_ov = 0u;
                float cf_ov = -1.0f, cum_ov = -1.0f;
                if (opt_.price_adaptive) {
                    const PriceBudget pb = price_ctrl.recommend();
                    max_d_ov = pb.max_depth;
                    cf_ov = pb.min_token_conf;
                    cum_ov = pb.min_cum_conf;
                }
                uint32_t n_d = dspark_draft(pos, uint32_t(hist.back()), drafts, nullptr,
                                            0.0f, 1.0f, 0u, 0.0f, nullptr, max_d_ov, cf_ov, cum_ov);
                // Optional verbatim suffix lookahead extension (lossless, min_len = 6, up to T = 8)
                if (opt_.suffix_lookahead && n_d < 7u) {
                    n_d = extend_verbatim_suffix(hist, drafts, n_d, std::min<uint32_t>(7u, rem - 1u));
                }
                if (n_d > rem - 1u) n_d = rem - 1u;

                const uint32_t T = 1u + n_d;
                for (uint32_t i = 0; i < n_d; ++i) hist.push_back(int32_t(drafts[i]));
                forward_batch(hist, pos, T, /*compute_head=*/true, /*capture_taps=*/true, /*save_backup=*/(T > 1u),
                              nullptr, greedy_arr, ver_taps.data());
                st.rounds++;
                st.drafts_offered += n_d;

                uint32_t keep = 0u;
                uint32_t rnd_acc = 0u;
                bool stopped = false;
                for (uint32_t i = 0; i < T; ++i) {
                    const int32_t target = int32_t(greedy_arr[i]);
                    if (is_stop(target)) {
                        keep = i + 1u;
                        st.hit_eos = true;
                        stopped = true;
                        break;
                    }
                    st.generated.push_back(target);
                    if (on_token && !on_token(target)) {
                        keep = i + 1u;
                        stopped = true;
                        break;
                    }
                    if (i < n_d && uint32_t(target) == drafts[i]) {
                        st.drafts_accepted++;
                        rnd_acc++;
                    } else {
                        // Mismatch or final bonus token: replace tail and stop accepting
                        hist.resize(size_t(pos) + i + 1u);
                        hist.push_back(target);
                        keep = i + 1u;
                        break;
                    }
                    if (i == n_d) {
                        // All n_d drafts accepted + bonus token!
                        hist.push_back(target);
                        keep = T;
                    }
                }
                if (stopped) hist.resize(size_t(pos) + keep);
                if (keep < T) rollback_verify(pos, keep, T);
                dspark_seed(pos, keep, ver_taps.data());
                if (opt_.price_adaptive) price_ctrl.observe_round(n_d, rnd_acc, ms_since(trnd0));
                lfu_tracker_.step(keep);
                prof_.rounds++;
                prof_.tokens += keep;
                if (stopped) break;
            } else if (can_spec_lossless_temp && rem >= 2u) {
                // M3.3: Lossless T > 0 Leviathan Speculative Verification via compact TopKLogits64 (512 B/tok)!
                const auto trnd0 = Clock::now();
                uint32_t drafts[8]{};
                TopKLogits64 draft_q[8]{};
                TopKLogits64 target_p[8]{};
                uint32_t max_d_ov = 0u;
                float cf_ov = -1.0f, cum_ov = -1.0f;
                if (opt_.price_adaptive) {
                    const PriceBudget pb = price_ctrl.recommend();
                    max_d_ov = pb.max_depth;
                    cf_ov = pb.min_token_conf;
                    cum_ov = pb.min_cum_conf;
                }
                uint32_t n_d = dspark_draft(pos, uint32_t(hist.back()), drafts, draft_q,
                                            float(sp.temperature), float(sp.top_p), uint32_t(sp.top_k),
                                            float(sp.min_p), &spec_rng, max_d_ov, cf_ov, cum_ov);
                if (n_d > rem - 1u) n_d = rem - 1u;

                const uint32_t T = 1u + n_d;
                for (uint32_t i = 0; i < n_d; ++i) hist.push_back(int32_t(drafts[i]));
                forward_batch(hist, pos, T, /*compute_head=*/true, /*capture_taps=*/true, /*save_backup=*/(T > 1u),
                              nullptr, nullptr, ver_taps.data(), /*yoco_kv_only=*/false,
                              target_p, float(sp.temperature), float(sp.top_p), uint32_t(sp.top_k), float(sp.min_p));
                st.rounds++;
                st.drafts_offered += n_d;

                const SpecVerifyResult vres =
                    LeviathanVerifier::verify_chain_top64(target_p, draft_q, drafts, n_d, spec_rng);
                uint32_t keep = 0u;
                bool stopped = false;
                for (uint32_t i = 0; i < vres.n_emitted; ++i) {
                    const int32_t tok_i = int32_t(vres.tokens[i]);
                    if (is_stop(tok_i)) {
                        keep = i + 1u;
                        st.hit_eos = true;
                        stopped = true;
                        break;
                    }
                    st.generated.push_back(tok_i);
                    if (on_token && !on_token(tok_i)) {
                        keep = i + 1u;
                        stopped = true;
                        break;
                    }
                    if (i < vres.n_accepted_drafts) {
                        st.drafts_accepted++;
                    } else {
                        hist.resize(size_t(pos) + i + 1u);
                        hist.push_back(tok_i);
                        keep = i + 1u;
                        break;
                    }
                }
                if (stopped) hist.resize(size_t(pos) + keep);
                if (keep < T) rollback_verify(pos, keep, T);
                dspark_seed(pos, keep, ver_taps.data());
                if (opt_.price_adaptive) price_ctrl.observe_round(n_d, vres.n_accepted_drafts, ms_since(trnd0));
                lfu_tracker_.step(keep);
                prof_.rounds++;
                prof_.tokens += keep;
                if (stopped) break;
            } else {
                // Single-token step (greedy or sampled)
                forward_batch(hist, pos, 1u, /*compute_head=*/true, /*capture_taps=*/dspark_enabled_, /*save_backup=*/false,
                              sampler_->needs_logits() ? logits_buf.data() : nullptr, greedy_arr,
                              dspark_enabled_ ? ver_taps.data() : nullptr);
                if (dspark_enabled_) dspark_seed(pos, 1u, ver_taps.data());
                lfu_tracker_.step(1u);
                st.rounds++;
                prof_.rounds++;
                prof_.tokens++;
                int32_t next_tok = sampler_->pick(sampler_->needs_logits() ? logits_buf.data() : nullptr, int32_t(greedy_arr[0]));
                if (is_stop(next_tok)) {
                    st.hit_eos = true;
                    break;
                }
                st.generated.push_back(next_tok);
                hist.push_back(next_tok);
                if (on_token && !on_token(next_tok)) break;
            }
        }
        st.decode_ms = ms_since(td0);
        save_prefix_ram(hist);
        return st;
    }

    // =========================================================================
    // M6 TRUE CONTINUOUS BATCHING (B = 1..32 Independent Multi-Sequence KV Slots)
    // =========================================================================
    static constexpr uint32_t kMaxBatchSlots = 32u;

    struct BatchBenchResult {
        uint32_t B = 0u;
        uint32_t total_gen_tokens = 0u;
        double   prefill_ms = 0.0;
        double   decode_ms = 0.0;
        double   agg_tok_s = 0.0;
        double   user_tok_s = 0.0;
        std::vector<std::vector<int32_t>> generated;
    };

    void slot_open(uint32_t slot_id) {
        if (slot_id >= kMaxBatchSlots) throw std::out_of_range("slot_open: slot_id >= kMaxBatchSlots");
        MultiSeqSlot &s = slots_[slot_id];
        const uint32_t L = opt_.n_layers;
        if (s.win_ring.size() != L) {
            s.win_ring.resize(L);
            s.cmp_state.resize(L);
            s.ckv_fp4.resize(L);
            s.ik_fp4p.resize(L);
            s.tasq_idx.resize(L);
            s.ckv.resize(L);
            s.ik.resize(L);
            s.ckv_len.assign(L, 0u);
            s.ik_len.assign(L, 0u);
            s.dspark_ring.resize(kDsparkBlocks);
            for (uint32_t l = 0u; l < L; ++l) {
                if (opt_.tasq_idx && opt_.kv_fp4 && is_kv_src_[l] && is_ix_src_[l]) {
                    s.tasq_idx[l] = std::make_unique<TasqLive128Indexer>();
                }
            }
        }
        for (uint32_t l = 0u; l < L; ++l) {
            s.win_ring[l].fill(0u);
            s.cmp_state[l].fill(0.0f);
            s.ckv_len[l] = 0u;
            s.ik_len[l] = 0u;
            if (is_kv_src_[l]) ensure_slot_ckv_cap(s, l, 4096u);
            if (l < s.tasq_idx.size() && s.tasq_idx[l]) s.tasq_idx[l]->reset();
        }
        for (uint32_t b = 0u; b < kDsparkBlocks; ++b) s.dspark_ring[b].fill(0u);
        s.dspark_seeded_len = 0u;
        s.tokens.clear();
        s.seq_len = 0u;
        s.active = true;
    }

    void slot_free(uint32_t slot_id) {
        if (slot_id >= kMaxBatchSlots) return;
        slots_[slot_id].active = false;
        slots_[slot_id].seq_len = 0u;
        slots_[slot_id].tokens.clear();
        for (auto &ti : slots_[slot_id].tasq_idx) {
            if (ti) ti->reset();
        }
    }

    uint32_t slot_seq_len(uint32_t slot_id) const {
        return (slot_id < kMaxBatchSlots && slots_[slot_id].active) ? slots_[slot_id].seq_len : 0u;
    }

    bool slot_active(uint32_t slot_id) const {
        return (slot_id < kMaxBatchSlots) && slots_[slot_id].active;
    }

    // Chunked prefill for slot `slot_id`: O(1) vector-header swap into active KV -> reuses full M10a/M9c/M10c/YOCO prefill!
    void slot_prefill_chunk(uint32_t slot_id, const std::vector<int32_t> &all_tokens,
                            uint32_t p0, uint32_t chunk_len, bool compute_head,
                            uint32_t *greedy_out = nullptr, TopKLogits64 *top64_out = nullptr,
                            float sample_temp = 0.0f, float sample_top_p = 1.0f,
                            uint32_t sample_top_k = 0u, float sample_min_p = 0.0f) {
        if (slot_id >= kMaxBatchSlots || !slots_[slot_id].active) {
            throw std::runtime_error("slot_prefill_chunk: invalid or inactive slot");
        }
        if (chunk_len == 0u) return;
        MultiSeqSlot &s = slots_[slot_id];
        swap_slot_with_active(s);
        // Optional prefix reuse when starting from pos 0
        uint32_t eff_p0 = p0;
        if (p0 == 0u && all_tokens.size() >= 32u) {
            const uint32_t reused = try_restore_prefix_ram(all_tokens);
            if (reused > 0u && reused < all_tokens.size()) {
                eff_p0 = reused;
            }
        }
        const uint32_t p_end = std::min<uint32_t>(uint32_t(all_tokens.size()), p0 + chunk_len);
        const uint32_t run_len = (p_end > eff_p0) ? (p_end - eff_p0) : 0u;
        const uint32_t seed_from = (dspark_enabled_ && p_end > kWindow) ? (p_end - kWindow) : 0u;
        if (run_len > 0u) {
            const uint32_t step_sz = std::max(16u, std::min(opt_.prefill_chunk, 4096u));
            const uint32_t yoco_safe_end =
                (opt_.yoco_kv_only && !compute_head && all_tokens.size() > (kWindow + 128u))
                    ? uint32_t(all_tokens.size() - (kWindow + 128u))
                    : 0u;
            std::vector<float> pf_taps;
            for (uint32_t p = eff_p0; p < p_end; ) {
                const uint32_t ch = std::min(step_sz, p_end - p);
                const bool is_last_sub = (p + ch == p_end);
                const bool want_head = compute_head && is_last_sub;
                const bool kv_only = (!want_head && yoco_safe_end > 0u && (p + ch) <= yoco_safe_end);
                const bool want_taps = dspark_enabled_ && !kv_only && (p + ch > seed_from);
                if (want_taps) pf_taps.resize(size_t(ch) * 3u * kDim);
                if (want_head && ch > 1u) {
                    forward_batch(all_tokens, p, ch - 1u, false, want_taps, false, nullptr, nullptr,
                                  want_taps ? pf_taps.data() : nullptr, false);
                    forward_batch(all_tokens, p + ch - 1u, 1u, true, want_taps, false, nullptr, greedy_out,
                                  want_taps ? (pf_taps.data() + size_t(ch - 1u) * 3u * kDim) : nullptr,
                                  false, top64_out, sample_temp, sample_top_p, sample_top_k, sample_min_p);
                } else {
                    forward_batch(all_tokens, p, ch, want_head, want_taps, false, nullptr, want_head ? greedy_out : nullptr,
                                  want_taps ? pf_taps.data() : nullptr, kv_only, want_head ? top64_out : nullptr,
                                  sample_temp, sample_top_p, sample_top_k, sample_min_p);
                }
                if (want_taps) {
                    const uint32_t off = (p < seed_from) ? (seed_from - p) : 0u;
                    dspark_seed(p + off, ch - off, pf_taps.data() + size_t(off) * 3u * kDim);
                }
                p += ch;
            }
        } else if (compute_head && !all_tokens.empty()) {
            const uint32_t last_p = uint32_t(all_tokens.size() - 1u);
            std::vector<float> tap1(dspark_enabled_ ? (3u * kDim) : 0u);
            forward_batch(all_tokens, last_p, 1u, true, dspark_enabled_, false, nullptr, greedy_out,
                          dspark_enabled_ ? tap1.data() : nullptr,
                          false, top64_out, sample_temp, sample_top_p, sample_top_k, sample_min_p);
            if (dspark_enabled_) dspark_seed(last_p, 1u, tap1.data());
        }
        swap_slot_with_active(s);
    }

    // TRUE Multi-Sequence Continuous Batching + Batched Speculative Verification Forward Pass!
    // Accepts B <= 32 tokens across ANY slots:
    //   - Distinct slot_ids[0..B-1] -> plain continuous batching (1 token per active sequence)
    //   - Repeated consecutive slot_ids -> batched causal speculative verification (e.g. B=2 x 4=8 or B=4 x 3=12 tokens!)
    void forward_multi_seq(const uint32_t *slot_ids, const int32_t *toks, uint32_t B,
                           uint32_t *greedy_out,
                           TopKLogits64 *top64_out = nullptr,
                           float sample_temp = 0.0f, float sample_top_p = 1.0f,
                           uint32_t sample_top_k = 0u, float sample_min_p = 0.0f,
                           bool capture_taps = false, float *taps_out = nullptr,
                           bool save_backup = false,
                           const float *slot_temps = nullptr, const float *slot_top_ps = nullptr,
                           const uint32_t *slot_top_ks = nullptr, const float *slot_min_ps = nullptr,
                           const float *slot_rep_pens = nullptr) {
        using Clock = std::chrono::steady_clock;
        if (B == 0u) return;
        if (B > kMaxBatchSlots) throw std::invalid_argument("forward_multi_seq: B > kMaxBatchSlots");
        const auto t_fwd0 = Clock::now();
        const uint32_t L = opt_.n_layers;

        MultiSeqSlot *sl[kMaxBatchSlots];
        uint32_t pos_arr[kMaxBatchSlots];
        uint32_t local_j[kMaxBatchSlots];
        uint32_t slot_p0[kMaxBatchSlots]{};
        uint32_t slot_cnt[kMaxBatchSlots]{};
        uint32_t slot_cur[kMaxBatchSlots]{};
        bool slot_touched[kMaxBatchSlots]{};
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sid = slot_ids[b];
            if (sid >= kMaxBatchSlots || !slots_[sid].active) {
                throw std::runtime_error("forward_multi_seq: invalid or inactive slot " + std::to_string(sid));
            }
            sl[b] = &slots_[sid];
            if (!slot_touched[sid]) {
                slot_touched[sid] = true;
                slot_p0[sid] = sl[b]->seq_len;
                slot_cur[sid] = sl[b]->seq_len;
                slot_cnt[sid] = 0u;
            }
            pos_arr[b] = slot_cur[sid]++;
            local_j[b] = slot_cnt[sid]++;
            if (sl[b]->tokens.size() <= pos_arr[b]) sl[b]->tokens.resize(pos_arr[b] + 1u);
            sl[b]->tokens[pos_arr[b]] = toks[b];
        }

        if (save_backup) {
            for (uint32_t sid = 0u; sid < kMaxBatchSlots; ++sid) {
                if (!slot_touched[sid]) continue;
                MultiSeqSlot &s = slots_[sid];
                const uint32_t k_s = slot_cnt[sid];
                const uint32_t p0_s = slot_p0[sid];
                if (s.ring_bak.size() != L) {
                    s.ring_bak.resize(L);
                    s.cmp_bak_init.resize(L);
                    s.cmp_snap.resize(L);
                }
                for (uint32_t l = 0u; l < L; ++l) {
                    if (s.ring_bak[l].size() < size_t(k_s) * kHeadDim) s.ring_bak[l].resize(size_t(k_s) * kHeadDim);
                    for (uint32_t j = 0u; j < k_s; ++j) {
                        std::memcpy(s.ring_bak[l].data() + size_t(j) * kHeadDim,
                                    s.win_ring[l].data() + size_t((p0_s + j) % kWindow) * kHeadDim,
                                    kHeadDim * sizeof(uint16_t));
                    }
                    if (is_kv_src_[l] && ratios_[l] == 2) {
                        s.cmp_bak_init[l] = s.cmp_state[l];
                        if (s.cmp_snap[l].size() < k_s) s.cmp_snap[l].resize(k_s);
                    }
                }
            }
        }

        auto &H = fwd_sc_.H;
        auto &pre = fwd_sc_.pre;
        auto &eng_in_bf16 = fwd_sc_.eng_in_bf16;
        auto &mhc_p = fwd_sc_.mhc_p;
        auto &mhc_prev = fwd_sc_.mhc_prev;
        auto &x_bf16 = fwd_sc_.x_bf16;
        auto &x_f32 = fwd_sc_.x_f32;
        auto &y_f32 = fwd_sc_.y_f32;
        auto &wa_out = fwd_sc_.wa_out;
        auto &q_norm_bf16 = fwd_sc_.q_norm_bf16;
        auto &q_64h_bf16 = fwd_sc_.q_64h_bf16;
        auto &o_64h_bf16 = fwd_sc_.o_64h_bf16;
        auto &router_logits = fwd_sc_.router_logits;
        auto &wptrs_buf = fwd_sc_.wptrs_buf;
        auto &nwin_buf = fwd_sc_.nwin_buf;
        auto &cur_sel = fwd_sc_.cur_sel;
        auto &cur_nsel = fwd_sc_.cur_nsel;
        auto &cur_cand = fwd_sc_.cur_cand;
        auto &cur_ncand = fwd_sc_.cur_ncand;
        auto &ekv = fwd_sc_.ekv;
        auto &cs_plain = fwd_sc_.cs_plain;
        auto &cs_yarn = fwd_sc_.cs_yarn;
        auto &cs_yarn_prev = fwd_sc_.cs_yarn_prev;
        fwd_sc_.ensure(B);

        // 1. Batched Token Embeddings across B sequences
        std::memset(pre.data(), 0, size_t(B) * kHc * sizeof(float));
        #pragma omp parallel for schedule(static) if (B >= 2u)
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t tok = uint32_t(toks[b]);
            float *ht = H.data() + size_t(b) * kHc * kDim;
            ds41_dequant(embd_->type, reinterpret_cast<const uint8_t *>(embd_->data) + size_t(tok) * embd_rb_, ht, kDim);
            for (uint32_t j = 1u; j < kHc; ++j) std::memcpy(ht + size_t(j) * kDim, ht, kDim * sizeof(float));
            pre[size_t(b) * kHc] = 1.0f;
        }

        // 2. Batched Engram lookups across each slot's own token history
        {
            const auto te0 = Clock::now();
            for (uint32_t k = 0u; k < 2u; ++k) {
                if (engram_layers_[k] >= L) continue;
                #pragma omp parallel for schedule(static) if (B >= 2u)
                for (uint32_t b = 0u; b < B; ++b) {
                    int64_t rows[2][kEngramRows];
                    engram_rows(sl[b]->tokens, pos_arr[b], rows);
                    float rbuf[kEngramDim];
                    for (uint32_t j = 0u; j < kEngramRows; ++j) {
                        ds41_dequant(etab_type_[k], etab_data_[k] + size_t(rows[k][j]) * etab_rb_[k], rbuf, kEngramDim);
                        f32_to_bf16_avx512(rbuf, eng_in_bf16[k].data() + size_t(b) * kEngramIn + size_t(j) * kEngramDim, kEngramDim);
                    }
                }
            }
            prof_.engram_ms += ms_since(te0);
        }

        for (uint32_t b = 0u; b < B; ++b) {
            cs_plain[b] = rope_.row(pos_arr[b], false);
            cs_yarn[b] = rope_.row(pos_arr[b], true);
            cs_yarn_prev[b] = rope_.row((pos_arr[b] > 0u) ? (pos_arr[b] - 1u) : 0u, true);
        }

        bool pending_ffn_post = false;
        const uint8_t *ckv_fp4_ptrs[kMaxBatchSlots]{};
        const uint16_t *ckv_bf16_ptrs[kMaxBatchSlots]{};

        for (uint32_t l = 0u; l < L; ++l) {
            const LayerW &lw = layers_[l];
            const bool is_engram_l = (l == engram_layers_[0] || l == engram_layers_[1]);
            const bool is_tap_l = (capture_taps && taps_out != nullptr && l >= 37u && l <= 39u);
            if (pending_ffn_post && (is_engram_l || is_tap_l)) {
                const auto tm = Clock::now();
                mhc_post_batch_avx512(H.data(), pre.data(), y_f32.data(), mhc_prev.data(), B);
                prof_.cpu_mhc_ms += ms_since(tm);
                pending_ffn_post = false;
            }
            for (uint32_t k = 0u; k < 2u; ++k) {
                if (l == engram_layers_[k]) {
                    const auto te = Clock::now();
                    tp4_.exec_col_to_f32(eng_wkv_run_[k], eng_in_bf16[k].data(), kEngramIn, kEngramOut / kChips, B, ekv.data());
                    engram_gate_add_batch_avx512(H.data(), ekv.data(), eng_qk_[k].data(), B, eps_);
                    prof_.engram_ms += ms_since(te);
                }
            }
            if (is_tap_l) {
                const uint32_t ti = l - 37u;
                for (uint32_t b = 0u; b < B; ++b) {
                    const float *ht = H.data() + size_t(b) * kHc * kDim;
                    float *dst = taps_out + (size_t(b) * 3u + ti) * kDim;
                    for (uint32_t d = 0u; d < kDim; ++d) {
                        dst[d] = 0.25f * (ht[d] + ht[kDim + d] + ht[2u * kDim + d] + ht[3u * kDim + d]);
                    }
                }
            }

            // Attention Pre-mHC + RMSNorm
            {
                const auto tm = Clock::now();
                mhc_post_pre_fused_avx512(H.data(), pre.data(),
                                          pending_ffn_post ? y_f32.data() : nullptr,
                                          pending_ffn_post ? mhc_prev.data() : nullptr,
                                          B, lw.hc_attn_fn, lw.hc_attn_scale.data(),
                                          lw.hc_attn_base.data(), lw.attn_norm.data(), eps_, hc_eps_, hc_iters_,
                                          opt_.cpu_quant_f32, mhc_p.data(), x_bf16.data(),
                                          lw.ix_src ? x_f32.data() : nullptr);
                pending_ffn_post = false;
                prof_.cpu_mhc_ms += ms_since(tm);
            }

            // Batched 4-chip wq_a + wkv (+ cmp_kv + cmp_gate)
            const uint32_t wa_rows_chip = lw.wqa_kv_rows_chip;
            {
                const auto td = Clock::now();
                tp4_.exec_col_to_f32(lw.run_wqa_kv, x_bf16.data(), kDim, wa_rows_chip, B, wa_out.data());
                prof_.bh_dense_ms += ms_since(td);
            }

            // Per-slot KV + compressor update
            const bool compressed = (lw.ratio > 0u);
            const auto &cs_use = compressed ? cs_yarn : cs_plain;
            {
                const auto ta = Clock::now();
                for (uint32_t b = 0u; b < B; ++b) {
                    MultiSeqSlot &sb = *sl[b];
                    const uint32_t pos = pos_arr[b];
                    alignas(64) float qa[kQLora], kv[kHeadDim], ckv_v[kHeadDim], cgate_v[kHeadDim];
                    for (uint32_t c = 0u; c < kChips; ++c) {
                        const float *sc = wa_out.data() + (size_t(b) * kChips + c) * wa_rows_chip;
                        std::memcpy(qa + c * 320u, sc, 320u * sizeof(float));
                        std::memcpy(kv + c * 128u, sc + 320u, 128u * sizeof(float));
                        if (lw.kv_src) {
                            std::memcpy(ckv_v + c * 128u, sc + 448u, 128u * sizeof(float));
                            if (lw.ratio == 2u) std::memcpy(cgate_v + c * 128u, sc + 576u, 128u * sizeof(float));
                        }
                    }
                    rms_norm_f32_to_bf16_avx512(qa, lw.q_norm.data(), q_norm_bf16.data() + size_t(b) * kQLora, kQLora, eps_);
                    rms_norm_f32_avx512(kv, lw.kv_norm.data(), kv, kHeadDim, eps_);
                    rope_tail_inplace(kv, kHeadDim, cs_use[b], false);
                    f32_to_bf16_avx512(kv, sb.win_ring[l].data() + size_t(pos % kWindow) * kHeadDim, kHeadDim);

                    if (lw.kv_src) {
                        alignas(64) float lat[kHeadDim];
                        bool emit = false;
                        if (lw.ratio == 2u) {
                            const uint32_t st = pos & 1u;
                            std::memcpy(sb.cmp_state[l].data() + size_t(st) * kHeadDim, ckv_v, kHeadDim * sizeof(float));
                            std::memcpy(sb.cmp_state[l].data() + size_t(2u + st) * kHeadDim, cgate_v, kHeadDim * sizeof(float));
                            if (save_backup) sb.cmp_snap[l][local_j[b]] = sb.cmp_state[l];
                            if (st == 1u) {
                                cmp_pool2_avx512(sb.cmp_state[l].data(), sb.cmp_state[l].data() + kHeadDim,
                                                 sb.cmp_state[l].data() + 2u * kHeadDim, sb.cmp_state[l].data() + 3u * kHeadDim, lat);
                                emit = true;
                            }
                        } else {
                            std::memcpy(lat, ckv_v, kHeadDim * sizeof(float));
                            emit = true;
                        }
                        if (emit) {
                            rms_norm_f32_avx512(lat, lw.cmp_norm.data(), lat, kHeadDim, eps_);
                            const uint32_t row = pos / lw.ratio;
                            ensure_slot_ckv_cap(sb, l, row + 64u);
                            const float *cs_g = (lw.ratio == 2u) ? cs_yarn_prev[b] : cs_yarn[b];
                            if (lw.ix_src) {
                                alignas(64) float key[kIdxDim];
                                for (uint32_t i = 0u; i < kIdxDim; ++i) {
                                    key[i] = dot_f32_avx512(lw.ix_wk.data() + size_t(i) * kHeadDim, lat, kHeadDim);
                                }
                                rms_norm_f32_avx512(key, lw.ix_k_norm.data(), key, kIdxDim, eps_);
                                rope_tail_inplace(key, kIdxDim, cs_g, false);
                                if (opt_.kv_fp4) {
                                    quantize_ik_fp4p_row128(key, sb.ik_fp4p[l].data() + size_t(row) * kKvFp4pRowBytes);
                                    if (l < sb.tasq_idx.size() && sb.tasq_idx[l] && row < sb.tasq_idx[l]->num_encoded()) {
                                        sb.tasq_idx[l]->truncate(row);
                                    }
                                } else {
                                    f32_to_bf16_avx512(key, sb.ik[l].data() + size_t(row) * kIdxDim, kIdxDim);
                                }
                                if (row + 1u > sb.ik_len[l]) sb.ik_len[l] = row + 1u;
                            }
                            rope_tail_inplace(lat, kHeadDim, cs_g, false);
                            if (opt_.kv_fp4) {
                                quantize_ckv_fp4_row512(lat, sb.ckv_fp4[l].data() + size_t(row) * kKvFp4RowBytes);
                            } else {
                                f32_to_bf16_avx512(lat, sb.ckv[l].data() + size_t(row) * kHeadDim, kHeadDim);
                            }
                            if (row + 1u > sb.ckv_len[l]) sb.ckv_len[l] = row + 1u;
                        }
                    }
                }
                prof_.cpu_attn_ms += ms_since(ta);
            }

            // Batched 4-chip wq_b [B, 64, 512]
            {
                const auto td = Clock::now();
                tp4_.exec_col_bf16(lw.run_wqb, q_norm_bf16.data(), kQLora, (kHeads * kHeadDim) / kChips, B, q_64h_bf16.data());
                prof_.bh_dense_ms += ms_since(td);
            }

            // Per-slot Indexer across B sequences
            if (lw.ix_src) {
                const uint32_t key_l = lw.ik_owner_layer;
                uint32_t max_nc = 0u;
                for (uint32_t b = 0u; b < B; ++b) {
                    max_nc = std::max(max_nc, (pos_arr[b] + 1u) / lw.ratio);
                }
                if (max_nc <= kIdxTopK) {
                    for (uint32_t b = 0u; b < B; ++b) {
                        const uint32_t nc = (pos_arr[b] + 1u) / lw.ratio;
                        cur_nsel[b] = nc;
                        for (uint32_t r = 0u; r < nc; ++r) cur_sel[size_t(b) * kIdxTopK + r] = r;
                    }
                } else {
                    std::vector<float> ix_q(size_t(B) * kIdxHeads * kIdxDim);
                    {
                        const auto td = Clock::now();
                        tp4_.exec_col_to_f32(lw.run_ix_wqb, q_norm_bf16.data(), kQLora, (kIdxHeads * kIdxDim) / kChips, B, ix_q.data());
                        prof_.bh_dense_ms += ms_since(td);
                    }
                    const auto ti = Clock::now();
                    const bool is_cand_src = (int32_t(l) == cand_src_);
                    const bool is_cand_flt = (cand_src_ >= 0 && int32_t(l) > cand_src_);
                    std::vector<float> sc_buf;
                    std::vector<uint32_t> rid_buf;
                    const uint32_t eff_tasq_thresh =
                        std::max<uint32_t>(opt_.tasq_thresh,
                                           std::max<uint32_t>(kIdxTopK + 1u, opt_.tasq_rerank > 0u ? (opt_.tasq_rerank + 1u) : (kIdxTopK + 1u)));
                    for (uint32_t b = 0u; b < B; ++b) {
                        const uint32_t nc = (pos_arr[b] + 1u) / lw.ratio;
                        if (nc <= kIdxTopK) {
                            cur_nsel[b] = nc;
                            for (uint32_t r = 0u; r < nc; ++r) cur_sel[size_t(b) * kIdxTopK + r] = r;
                            if (is_cand_src) cur_ncand[b] = 0u;
                            continue;
                        }
                        float w32[kIdxHeads];
                        const float *xt = x_f32.data() + size_t(b) * kDim;
                        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                            w32[h] = dot_f32_avx512(lw.ix_proj.data() + size_t(h) * kDim, xt, kDim) * kIdxWScale;
                        }
                        alignas(64) uint16_t qb[kIdxHeads * kIdxDim];
                        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                            float *qh = ix_q.data() + (size_t(b) * kIdxHeads + h) * kIdxDim;
                            rope_tail_inplace(qh, kIdxDim, cs_use[b], false);
                            f32_to_bf16_avx512(qh, qb + size_t(h) * kIdxDim, kIdxDim);
                        }
                        const bool use_tasq = opt_.kv_fp4 && opt_.tasq_idx &&
                                              (key_l < sl[b]->tasq_idx.size()) && (sl[b]->tasq_idx[key_l] != nullptr) &&
                                              (nc >= eff_tasq_thresh);
                        if (use_tasq) {
                            const auto ts0 = Clock::now();
                            auto &tidx = *sl[b]->tasq_idx[key_l];
                            const bool was_fitted = tidx.is_fitted();
                            tidx.ensure_synced(sl[b]->ik_fp4p[key_l].data(), nc);
                            if (!was_fitted && tidx.is_fitted()) ++prof_.tasq_calibs;
                            prof_.tasq_sync_ms += ms_since(ts0);
                            const auto tq0 = Clock::now();
                            cur_nsel[b] = tidx.select_topk_two_stage(
                                qb, w32, sl[b]->ik_fp4p[key_l].data(), nc, kIdxTopK, opt_.tasq_rerank,
                                cur_sel.data() + size_t(b) * kIdxTopK);
                            prof_.tasq_query_ms += ms_since(tq0);
                            ++prof_.tasq_hits;
                            if (is_cand_src) cur_ncand[b] = 0u;
                            continue;
                        }
                        uint32_t cnt = 0u;
                        const bool use_bh_idx = !opt_.tasq_idx && opt_.kv_fp4 && (opt_.bh_idx_thresh > 0u) &&
                                                (nc >= opt_.bh_idx_thresh) && (nc <= 1413120u);
                        if (use_bh_idx) {
                            const int32_t qlim = int32_t(nc);
                            const uint64_t slot_ep = (kv_epoch_ << 8) | uint64_t(slot_ids[b] + 1u);
                            tp4_.exec_index_topk_fp4p_tp4(key_l, slot_ep, sl[b]->ik_fp4p[key_l].data(), nc,
                                                          qb, w32, &qlim, 1u, kIdxTopK,
                                                          cur_sel.data() + size_t(b) * kIdxTopK, &cur_nsel[b]);
                            if (is_cand_src) cur_ncand[b] = 0u;
                            continue;
                        }
                        if (sc_buf.size() < nc) { sc_buf.resize(nc); rid_buf.resize(nc); }
                        const bool use_flt = is_cand_flt && (nc > kCandRows) && (cur_ncand[b] > 0u);
                        if (opt_.kv_fp4) {
                            index_score_fp4p_one_query_avx512(
                                qb, w32, sl[b]->ik_fp4p[key_l].data(), nc,
                                use_flt ? (cur_cand.data() + size_t(b) * kCandBlocks) : nullptr,
                                use_flt ? cur_ncand[b] : 0u, sc_buf.data(), rid_buf.data(), cnt);
                        } else {
                            index_score_one_query_avx512(
                                qb, w32, sl[b]->ik[key_l].data(), nc,
                                use_flt ? (cur_cand.data() + size_t(b) * kCandBlocks) : nullptr,
                                use_flt ? cur_ncand[b] : 0u, sc_buf.data(), rid_buf.data(), cnt);
                        }
                        cur_nsel[b] = select_topk_ascending(sc_buf.data(), rid_buf.data(), cnt, kIdxTopK,
                                                            cur_sel.data() + size_t(b) * kIdxTopK);
                        if (is_cand_src && nc > kCandRows) {
                            cur_ncand[b] = select_cand_blocks_2048(sc_buf.data(), nc, cur_cand.data() + size_t(b) * kCandBlocks);
                        } else if (is_cand_src) {
                            cur_ncand[b] = 0u;
                        }
                    }
                    prof_.cpu_idx_ms += ms_since(ti);
                }
            }

            // Unified OpenMP Multi-Sequence Flash Sparse Attention across all B slots!
            {
                const auto ta = Clock::now();
                const uint32_t ckv_l = lw.ckv_owner_layer;
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t sid = slot_ids[b];
                    const uint32_t p0_s = slot_p0[sid];
                    const uint32_t k_s = slot_cnt[sid];
                    const uint32_t pos = pos_arr[b];
                    const uint32_t nw = std::min(pos + 1u, kWindow);
                    const uint32_t w_start = (pos + 1u > kWindow) ? (pos + 1u - kWindow) : 0u;
                    nwin_buf[b] = nw;
                    for (uint32_t i = 0u; i < nw; ++i) {
                        const uint32_t w_abs = w_start + i;
                        if (save_backup && w_abs < p0_s && w_abs + kWindow >= p0_s && w_abs + kWindow < p0_s + k_s) {
                            wptrs_buf[size_t(b) * kWindow + i] =
                                sl[b]->ring_bak[l].data() + size_t(w_abs + kWindow - p0_s) * kHeadDim;
                        } else {
                            wptrs_buf[size_t(b) * kWindow + i] =
                                sl[b]->win_ring[l].data() + size_t(w_abs % kWindow) * kHeadDim;
                        }
                    }
                    if (compressed) {
                        ckv_fp4_ptrs[b] = opt_.kv_fp4 ? sl[b]->ckv_fp4[ckv_l].data() : nullptr;
                        ckv_bf16_ptrs[b] = opt_.kv_fp4 ? nullptr : sl[b]->ckv[ckv_l].data();
                    } else {
                        ckv_fp4_ptrs[b] = nullptr;
                        ckv_bf16_ptrs[b] = nullptr;
                    }
                }
                if (opt_.kv_fp4) {
                    sparse_attn_fp4_batch_avx512(q_64h_bf16.data(), B, wptrs_buf.data(), nwin_buf.data(), kWindow,
                                                 nullptr, compressed ? cur_sel.data() : nullptr,
                                                 compressed ? cur_nsel.data() : nullptr, kIdxTopK,
                                                 lw.sinks.data(), cs_use.data(), o_64h_bf16.data(),
                                                 compressed ? ckv_fp4_ptrs : nullptr);
                } else {
                    sparse_attn_bf16_batch_avx512(q_64h_bf16.data(), B, wptrs_buf.data(), nwin_buf.data(), kWindow,
                                                  nullptr, compressed ? cur_sel.data() : nullptr,
                                                  compressed ? cur_nsel.data() : nullptr, kIdxTopK,
                                                  lw.sinks.data(), cs_use.data(), o_64h_bf16.data(),
                                                  compressed ? ckv_bf16_ptrs : nullptr);
                }
                prof_.cpu_attn_ms += ms_since(ta);
            }

            // Batched 4-chip wo_a + wo_b
            {
                const auto td = Clock::now();
                tp4_.exec_woa_wob_kshard_tp4(lw.run_woa0, lw.run_woa1, lw.run_wob, o_64h_bf16.data(), B, y_f32.data());
                prof_.bh_dense_ms += ms_since(td);
            }

            // Post-Attn + Pre-FFN mHC
            {
                const auto tm = Clock::now();
                const bool need_x_f32 = (!opt_.bh_router || opt_.vram_budget_pct < 100u ||
                                         opt_.expert_mode == ExpertMode::Bfp4Offload || opt_.expert_mode == ExpertMode::Iq3Offload);
                mhc_post_pre_fused_avx512(H.data(), pre.data(), y_f32.data(), mhc_p.data(), B,
                                          lw.hc_ffn_fn, lw.hc_ffn_scale.data(), lw.hc_ffn_base.data(),
                                          lw.ffn_norm.data(), eps_, hc_eps_, hc_iters_,
                                          opt_.cpu_quant_f32, mhc_prev.data(), x_bf16.data(),
                                          need_x_f32 ? x_f32.data() : nullptr);
                prof_.cpu_mhc_ms += ms_since(tm);
            }

            // Batched Router + Batched 4-chip MoE:
            //   - B <= 8: zero-malloc L1-resident BH_CMD_MOE_LAYER (dist_swi + 8-row SrcB xpack, 1 doorbell!)
            //   - B >= 9: M10a BH_CMD_PREFILL_MOE (Y_L1 + WCACHE + SUB64, 100% expert coalescing across ALL B<=32 users!)
            const uint32_t hot_st = tp4_.n_hot_slots() ? tp4_.hot_pool(0).slot_stride : 0u;
            const uint32_t cold_st = tp4_.n_cold_slots() ? tp4_.cold_pool(0).slot_stride : 0u;
            const uint16_t eflag = (lw.clamp <= 0.0f) ? BH_MOE_ENTRY_FLAG_NO_CLAMP : 0u;
    // Switch crossover to B <= 16 BH_CMD_MOE_LAYER (8+8 xpack) vs B >= 17 M10a PREFILL_MOE (213+ tok/s @ B=32)
            if (B <= 16u) {
                BhMoeExpertEntry hot_ent[128], cold_ent[128];
                uint32_t n_hot_e = 0u, n_cold_e = 0u;
                struct CpuGrp { uint32_t exp_id; std::vector<uint16_t> toks; std::vector<float> wts; };
                std::vector<CpuGrp> cpu_off;
                {
                    const auto tr = Clock::now();
                    if (opt_.bh_router) {
                        tp4_.exec_col_to_f32(lw.run_router, x_bf16.data(), kDim, kExperts / kChips, B, router_logits.data());
                    } else {
                        gemv_q8_batch_avx512(lw.router_w, x_f32.data(), B, router_logits.data(), opt_.cpu_quant_f32);
                    }
                    int16_t gmap[kExperts];
                    std::memset(gmap, 0xFF, sizeof(gmap));
                    uint32_t ids[kTopK];
                    float wts[kTopK];
                    for (uint32_t b = 0u; b < B; ++b) {
                        route_topk_generic(router_logits.data() + size_t(b) * kExperts, lw.router_bias.data(),
                                           kExperts, kTopK, ids, wts);
                        for (uint32_t q = 0u; q < kTopK; ++q) {
                            const uint32_t e = ids[q];
                            const uint32_t gid = l * kExperts + e;
                            if (gid < exp_hits_.size()) ++exp_hits_[gid];
                            lfu_tracker_.record_hit(gid);
                            const ExpertSlotLoc loc = exp_loc_[gid];
                            if (loc.tier == ExpertTier::Hot) {
                                ++prof_.hot_hits;
                                int16_t idx = gmap[e];
                                if (idx < 0) {
                                    idx = int16_t(n_hot_e++);
                                    gmap[e] = idx;
                                    auto &en = hot_ent[idx];
                                    en = BhMoeExpertEntry{};
                                    en.run_gu = Tp4Accel::kRunHotGu;
                                    en.run_dn = Tp4Accel::kRunHotDn;
                                    en.dram_delta_gu = loc.slot * hot_st;
                                    en.dram_delta_dn = loc.slot * hot_st;
                                    en.flags = eflag;
                                }
                                auto &en = hot_ent[idx];
                                en.tok_idx[en.n_tok] = uint8_t(b);
                                en.weight[en.n_tok] = wts[q];
                                ++en.n_tok;
                            } else if (loc.tier == ExpertTier::Cold) {
                                ++prof_.cold_hits;
                                int16_t idx = gmap[e];
                                if (idx < 0) {
                                    idx = int16_t(n_cold_e++);
                                    gmap[e] = idx;
                                    auto &en = cold_ent[idx];
                                    en = BhMoeExpertEntry{};
                                    en.run_gu = Tp4Accel::kRunColdGu;
                                    en.run_dn = Tp4Accel::kRunColdDn;
                                    en.dram_delta_gu = loc.slot * cold_st;
                                    en.dram_delta_dn = loc.slot * cold_st;
                                    en.flags = eflag;
                                }
                                auto &en = cold_ent[idx];
                                en.tok_idx[en.n_tok] = uint8_t(b);
                                en.weight[en.n_tok] = wts[q];
                                ++en.n_tok;
                            } else {
                                ++prof_.cpu_hits;
                                int16_t idx = gmap[e];
                                if (idx < 0) {
                                    idx = int16_t(cpu_off.size());
                                    gmap[e] = idx;
                                    cpu_off.push_back(CpuGrp{e, {}, {}});
                                }
                                cpu_off[size_t(idx)].toks.push_back(uint16_t(b));
                                cpu_off[size_t(idx)].wts.push_back(wts[q]);
                            }
                        }
                    }
                    prof_.cpu_route_ms += ms_since(tr);
                }
                {
                    const auto tmo = Clock::now();
                    BhMoeExpertEntry ment[128];
                    uint32_t n_ment = 0u;
                    if (n_hot_e) { std::memcpy(ment, hot_ent, n_hot_e * sizeof(BhMoeExpertEntry)); n_ment += n_hot_e; }
                    if (n_cold_e) { std::memcpy(ment + n_ment, cold_ent, n_cold_e * sizeof(BhMoeExpertEntry)); n_ment += n_cold_e; }
                    {
                        BhMoeExpertEntry &sh = ment[n_ment++];
                        sh = BhMoeExpertEntry{};
                        sh.run_gu = uint16_t(lw.run_sh_gu);
                        sh.run_dn = uint16_t(lw.run_sh_dn);
                        sh.n_tok = uint16_t(B);
                        sh.flags = (lw.clamp_sh <= 0.0f) ? BH_MOE_ENTRY_FLAG_NO_CLAMP : 0u;
                        for (uint32_t b = 0u; b < B; ++b) {
                            sh.tok_idx[b] = uint8_t(b);
                            sh.weight[b] = 1.0f;
                        }
                    }
                    tp4_.exec_moe_layer_tp4(x_bf16.data(), B, ment, n_ment, y_f32.data(), lw.clamp, nullptr);
                    if (!cpu_off.empty()) {
                        run_cpu_offload_prefill(l, cpu_off, x_f32.data(), B, lw.clamp, y_f32.data());
                    }
                    prof_.bh_moe_ms += ms_since(tmo);
                }
            } else {
                // B = 9..32: M10a GDDR6-resident BH_CMD_PREFILL_MOE (Y_L1 + WCACHE + 100% expert coalescing across ALL B users!)
                struct ExpGroup {
                    uint32_t exp_id;
                    ExpertSlotLoc loc;
                    std::vector<uint16_t> toks;
                    std::vector<float> wts;
                };
                std::vector<ExpGroup> bh_hot, bh_cold, cpu_off;
                {
                    const auto tr = Clock::now();
                    if (opt_.bh_router) {
                        tp4_.exec_col_to_f32(lw.run_router, x_bf16.data(), kDim, kExperts / kChips, B, router_logits.data());
                    } else {
                        gemv_q8_batch_avx512(lw.router_w, x_f32.data(), B, router_logits.data(), opt_.cpu_quant_f32);
                    }
                    int32_t gmap[kExperts];
                    std::memset(gmap, 0xFF, sizeof(gmap));
                    uint32_t ids[kTopK];
                    float wts[kTopK];
                    for (uint32_t b = 0u; b < B; ++b) {
                        route_topk_generic(router_logits.data() + size_t(b) * kExperts, lw.router_bias.data(),
                                           kExperts, kTopK, ids, wts);
                        for (uint32_t q = 0u; q < kTopK; ++q) {
                            const uint32_t e = ids[q];
                            const uint32_t gid = l * kExperts + e;
                            if (gid < exp_hits_.size()) ++exp_hits_[gid];
                            lfu_tracker_.record_hit(gid);
                            const ExpertSlotLoc loc = exp_loc_[gid];
                            auto &vec = (loc.tier == ExpertTier::Hot) ? bh_hot
                                        : ((loc.tier == ExpertTier::Cold) ? bh_cold : cpu_off);
                            if (loc.tier == ExpertTier::Hot) ++prof_.hot_hits;
                            else if (loc.tier == ExpertTier::Cold) ++prof_.cold_hits;
                            else ++prof_.cpu_hits;
                            if (gmap[e] < 0) {
                                gmap[e] = int32_t(vec.size());
                                vec.push_back(ExpGroup{e, loc, {}, {}});
                            }
                            auto &g = vec[size_t(gmap[e])];
                            g.toks.push_back(uint16_t(b));
                            g.wts.push_back(wts[q]);
                        }
                    }
                    prof_.cpu_route_ms += ms_since(tr);
                }
                const auto tmo = Clock::now();
                std::vector<BhPrefillMoeEntry> pent;
                std::vector<uint16_t> pids;
                std::vector<float> pwts;
                pent.reserve(bh_hot.size() + bh_cold.size() + 1u);
                pids.reserve(size_t(B) * (kTopK + 1u));
                pwts.reserve(size_t(B) * (kTopK + 1u));
                auto append_groups = [&](const std::vector<ExpGroup> &gs, uint16_t r_gu, uint16_t r_dn, uint32_t stride) {
                    for (const auto &g : gs) {
                        BhPrefillMoeEntry pe{};
                        pe.run_gu = r_gu;
                        pe.run_dn = r_dn;
                        pe.dram_delta_gu = g.loc.slot * stride;
                        pe.dram_delta_dn = g.loc.slot * stride;
                        pe.pair_offset = uint32_t(pids.size());
                        pe.n_tok = uint32_t(g.toks.size());
                        pe.flags = eflag;
                        pids.insert(pids.end(), g.toks.begin(), g.toks.end());
                        pwts.insert(pwts.end(), g.wts.begin(), g.wts.end());
                        pent.push_back(pe);
                    }
                };
                append_groups(bh_hot, Tp4Accel::kRunHotGu, Tp4Accel::kRunHotDn, hot_st);
                append_groups(bh_cold, Tp4Accel::kRunColdGu, Tp4Accel::kRunColdDn, cold_st);
                {
                    BhPrefillMoeEntry sh{};
                    sh.run_gu = uint16_t(lw.run_sh_gu);
                    sh.run_dn = uint16_t(lw.run_sh_dn);
                    sh.pair_offset = uint32_t(pids.size());
                    sh.n_tok = B;
                    sh.flags = (lw.clamp_sh <= 0.0f) ? BH_MOE_ENTRY_FLAG_NO_CLAMP : 0u;
                    for (uint32_t b = 0u; b < B; ++b) { pids.push_back(uint16_t(b)); pwts.push_back(1.0f); }
                    pent.push_back(sh);
                }
                tp4_.exec_prefill_moe_tp4(x_bf16.data(), B, pent.data(), uint32_t(pent.size()),
                                          pids.data(), pwts.data(), uint32_t(pids.size()), y_f32.data(), lw.clamp);
                if (!cpu_off.empty()) {
                    run_cpu_offload_prefill(l, cpu_off, x_f32.data(), B, lw.clamp, y_f32.data());
                }
                prof_.bh_moe_ms += ms_since(tmo);
            }
            pending_ffn_post = true;
        }
        if (pending_ffn_post) {
            const auto tm = Clock::now();
            mhc_post_batch_avx512(H.data(), pre.data(), y_f32.data(), mhc_prev.data(), B);
            prof_.cpu_mhc_ms += ms_since(tm);
        }

        for (uint32_t sid = 0u; sid < kMaxBatchSlots; ++sid) {
            if (slot_touched[sid]) slots_[sid].seq_len = slot_cur[sid];
        }

        // Batched 4-chip LM Head across all B sequences in 1 doorbell!
        {
            const auto th = Clock::now();
            collapse_norm_batch_avx512(H.data(), pre.data(), out_norm_w_.data(), B, eps_, x_bf16.data());
            if (slot_temps != nullptr || slot_rep_pens != nullptr) {
                const std::vector<int32_t> *hist_ptrs[kMaxBatchSlots]{};
                for (uint32_t b = 0u; b < B; ++b) hist_ptrs[b] = &sl[b]->tokens;
                tp4_.exec_head_per_slot_tp4(run_lm_head_, x_bf16.data(), kDim, kVocab / kChips, B,
                                            slot_temps, slot_top_ps, slot_top_ks, slot_min_ps,
                                            slot_rep_pens, hist_ptrs, greedy_out, top64_out);
            } else if (top64_out != nullptr && sample_temp > 0.0f) {
                tp4_.exec_head_top64_tp4(run_lm_head_, x_bf16.data(), kDim, kVocab / kChips, B,
                                         sample_temp, sample_top_p, sample_top_k, sample_min_p, top64_out);
            } else {
                tp4_.exec_head_argmax_tp4(run_lm_head_, x_bf16.data(), kDim, kVocab / kChips, B, nullptr, greedy_out);
            }
            prof_.bh_head_ms += ms_since(th);
        }
        prof_.total_ms += ms_since(t_fwd0);
        prof_.rounds++;
        prof_.tokens += B;
    }

    // Exact per-slot KV rollback after batched DSpark-3 speculative verification accepted `keep` (< k_s) tokens
    void slot_rollback_verify(uint32_t sid, uint32_t p0, uint32_t keep, uint32_t k_s) {
        if (sid >= kMaxBatchSlots || keep >= k_s) return;
        MultiSeqSlot &s = slots_[sid];
        const uint32_t L = opt_.n_layers;
        for (uint32_t l = 0u; l < L; ++l) {
            for (uint32_t j = keep; j < k_s; ++j) {
                std::memcpy(s.win_ring[l].data() + size_t((p0 + j) % kWindow) * kHeadDim,
                            s.ring_bak[l].data() + size_t(j) * kHeadDim, kHeadDim * sizeof(uint16_t));
            }
            if (is_kv_src_[l]) {
                const uint32_t valid_rows = (p0 + keep) / uint32_t(ratios_[l]);
                s.ckv_len[l] = valid_rows;
                if (is_ix_src_[l]) {
                    s.ik_len[l] = valid_rows;
                    if (l < s.tasq_idx.size() && s.tasq_idx[l]) s.tasq_idx[l]->truncate(valid_rows);
                }
                if (ratios_[l] == 2) {
                    s.cmp_state[l] = (keep > 0u) ? s.cmp_snap[l][keep - 1u] : s.cmp_bak_init[l];
                }
            }
        }
        s.seq_len = p0 + keep;
        s.tokens.resize(s.seq_len);
        ++kv_epoch_;
    }

    uint32_t slot_dspark_draft(uint32_t sid, uint32_t anchor_tok, uint32_t *drafts_out, uint32_t max_depth) {
        if (!dspark_enabled_ || sid >= kMaxBatchSlots || !slots_[sid].active) return 0u;
        MultiSeqSlot &s = slots_[sid];
        for (uint32_t b = 0u; b < kDsparkBlocks; ++b) std::swap(dspark_ring_[b], s.dspark_ring[b]);
        std::swap(dspark_seeded_len_, s.dspark_seeded_len);
        const uint32_t nd = dspark_draft(s.seq_len, anchor_tok, drafts_out, nullptr, 0.0f, 1.0f, 0u, 0.0f, nullptr, max_depth);
        for (uint32_t b = 0u; b < kDsparkBlocks; ++b) std::swap(dspark_ring_[b], s.dspark_ring[b]);
        std::swap(dspark_seeded_len_, s.dspark_seeded_len);
        return nd;
    }

    void slot_dspark_seed(uint32_t sid, uint32_t p0, uint32_t n, const float *taps) {
        if (!dspark_enabled_ || n == 0u || sid >= kMaxBatchSlots || !slots_[sid].active) return;
        MultiSeqSlot &s = slots_[sid];
        for (uint32_t b = 0u; b < kDsparkBlocks; ++b) std::swap(dspark_ring_[b], s.dspark_ring[b]);
        std::swap(dspark_seeded_len_, s.dspark_seeded_len);
        dspark_seed(p0, n, taps);
        for (uint32_t b = 0u; b < kDsparkBlocks; ++b) std::swap(dspark_ring_[b], s.dspark_ring[b]);
        std::swap(dspark_seeded_len_, s.dspark_seeded_len);
    }

    // End-to-end Continuous Batching Benchmark & Parity Driver (B = 1..32 concurrent requests)
    // Automatically engages Batched DSpark-3 Speculative Decoding for B <= 4 when DSpark is enabled!
    BatchBenchResult run_continuous_batch_bench(const std::vector<std::vector<int32_t>> &prompts,
                                                uint32_t B, uint32_t max_new) {
        using Clock = std::chrono::steady_clock;
        if (B == 0u || B > kMaxBatchSlots || prompts.empty()) {
            throw std::invalid_argument("run_continuous_batch_bench: invalid B or empty prompts");
        }
        BatchBenchResult res{};
        res.B = B;
        res.generated.resize(B);

        std::vector<uint32_t> active_slots(B);
        std::vector<int32_t> cur_toks(B, 0);
        std::vector<bool> done(B, false);

        const auto tp0 = Clock::now();
        for (uint32_t b = 0u; b < B; ++b) {
            const auto &pr = prompts[b % prompts.size()];
            slot_open(b);
            uint32_t first_tok = 0u;
            slot_prefill_chunk(b, pr, 0u, uint32_t(pr.size()), /*compute_head=*/true, &first_tok);
            active_slots[b] = b;
            if (int32_t(first_tok) == int32_t(eos_)) {
                done[b] = true;
            } else {
                res.generated[b].push_back(int32_t(first_tok));
                cur_toks[b] = int32_t(first_tok);
                ++res.total_gen_tokens;
            }
        }
        res.prefill_ms = ms_since(tp0);

        const bool use_batch_spec = dspark_enabled_ && (B <= 4u);
        // Keep B * (1 + max_d) <= 8 for B >= 2 so Batched DSpark-3 ALWAYS fits in 1 single BH_CMD_MOE_LAYER 8-row xpack window!
        const uint32_t max_d = (B == 1u) ? dspark_block_ : std::min(dspark_block_, std::max(1u, (8u / B) - 1u));
        std::vector<float> ver_taps(use_batch_spec ? (size_t(kMaxBatchSlots) * 3u * kDim) : 0u);
        uint32_t total_offered = 0u, total_accepted = 0u;

        const auto td0 = Clock::now();
        uint32_t dec_tokens = 0u;
        for (;;) {
            uint32_t act_b[kMaxBatchSlots];
            uint32_t n_act = 0u;
            for (uint32_t b = 0u; b < B; ++b) {
                if (!done[b] && res.generated[b].size() < max_new) act_b[n_act++] = b;
            }
            if (n_act == 0u) break;

            if (use_batch_spec) {
                // Batched DSpark-3 Speculative Decoding across all active users (B = 1..4) in ONE 4-chip verify pass!
                uint32_t flat_slots[kMaxBatchSlots];
                int32_t flat_toks[kMaxBatchSlots];
                uint32_t off_b[4]{}, k_b[4]{}, p0_b[4]{}, nd_b[4]{};
                uint32_t drafts_b[4][8]{};
                uint32_t T_tot = 0u;

                for (uint32_t i = 0u; i < n_act; ++i) {
                    const uint32_t b = act_b[i];
                    const uint32_t sid = active_slots[b];
                    const uint32_t rem = max_new - uint32_t(res.generated[b].size());
                    const uint32_t d_lim = (rem > 1u) ? std::min(max_d, rem - 1u) : 0u;
                    uint32_t nd = 0u;
                    if (d_lim > 0u) {
                        nd = slot_dspark_draft(sid, uint32_t(cur_toks[b]), drafts_b[i], d_lim);
                        if (opt_.suffix_lookahead && nd < d_lim) {
                            nd = extend_verbatim_suffix(slots_[sid].tokens, drafts_b[i], nd, d_lim);
                        }
                    }
                    off_b[i] = T_tot;
                    p0_b[i] = slots_[sid].seq_len;
                    nd_b[i] = nd;
                    k_b[i] = 1u + nd;
                    total_offered += nd;
                    flat_slots[T_tot] = sid;
                    flat_toks[T_tot++] = cur_toks[b];
                    for (uint32_t d = 0u; d < nd; ++d) {
                        flat_slots[T_tot] = sid;
                        flat_toks[T_tot++] = int32_t(drafts_b[i][d]);
                    }
                }

                uint32_t greedy_out[kMaxBatchSlots]{};
                forward_multi_seq(flat_slots, flat_toks, T_tot, greedy_out, nullptr, 0.0f, 1.0f, 0u, 0.0f,
                                  /*capture_taps=*/true, ver_taps.data(), /*save_backup=*/true);

                for (uint32_t i = 0u; i < n_act; ++i) {
                    const uint32_t b = act_b[i];
                    const uint32_t sid = active_slots[b];
                    const uint32_t off = off_b[i];
                    const uint32_t nd = nd_b[i];
                    uint32_t keep = 0u;
                    bool stopped = false;
                    for (uint32_t j = 0u; j <= nd; ++j) {
                        const int32_t target_tok = int32_t(greedy_out[off + j]);
                        ++keep;
                        ++dec_tokens;
                        if (target_tok == int32_t(eos_)) {
                            stopped = true;
                            break;
                        }
                        res.generated[b].push_back(target_tok);
                        cur_toks[b] = target_tok;
                        ++res.total_gen_tokens;
                        if (res.generated[b].size() >= max_new) {
                            stopped = true;
                            break;
                        }
                        if (j < nd) {
                            if (target_tok == int32_t(drafts_b[i][j])) {
                                ++total_accepted;
                            } else {
                                break;
                            }
                        }
                    }
                    if (keep < k_b[i]) slot_rollback_verify(sid, p0_b[i], keep, k_b[i]);
                    slot_dspark_seed(sid, p0_b[i], keep, ver_taps.data() + size_t(off) * 3u * kDim);
                    if (stopped) {
                        done[b] = true;
                        slot_free(sid);
                    }
                }
            } else {
                uint32_t step_slots[kMaxBatchSlots];
                int32_t step_toks[kMaxBatchSlots];
                for (uint32_t i = 0u; i < n_act; ++i) {
                    const uint32_t b = act_b[i];
                    step_slots[i] = active_slots[b];
                    step_toks[i] = cur_toks[b];
                }
                uint32_t next_out[kMaxBatchSlots]{};
                forward_multi_seq(step_slots, step_toks, n_act, next_out);
                for (uint32_t i = 0u; i < n_act; ++i) {
                    const uint32_t b = act_b[i];
                    const int32_t nt = int32_t(next_out[i]);
                    ++dec_tokens;
                    if (nt == int32_t(eos_)) {
                        done[b] = true;
                        slot_free(active_slots[b]);
                    } else {
                        res.generated[b].push_back(nt);
                        cur_toks[b] = nt;
                        ++res.total_gen_tokens;
                        if (res.generated[b].size() >= max_new) {
                            done[b] = true;
                            slot_free(active_slots[b]);
                        }
                    }
                }
            }
        }
        res.decode_ms = ms_since(td0);
        if (use_batch_spec && total_offered > 0u) {
            std::fprintf(stderr, "[moduqb2-CB-spec] B=%u max_d=%u | drafts accepted %u/%u (%.1f%%)\n",
                         B, max_d, total_accepted, total_offered, 100.0 * double(total_accepted) / double(total_offered));
        }
        for (uint32_t b = 0u; b < B; ++b) slot_free(b);
        res.agg_tok_s = (res.decode_ms > 0.0) ? (1000.0 * double(dec_tokens) / res.decode_ms) : 0.0;
        res.user_tok_s = res.agg_tok_s / double(B);
        return res;
    }

private:
    static double ms_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Lossless verbatim suffix match (min_len=6) extending draft tokens up to max_drafts
    static uint32_t extend_verbatim_suffix(const std::vector<int32_t> &hist, uint32_t *drafts,
                                           uint32_t cur_d, uint32_t max_d) {
        constexpr size_t kMinMatch = 6u;
        if (hist.size() < kMinMatch + 2u || cur_d >= max_d) return cur_d;
        // Build combined tail: last kMinMatch tokens (including any DSpark drafts)
        std::vector<int32_t> tail;
        tail.reserve(hist.size() + cur_d);
        const size_t base_n = hist.size();
        const size_t total_n = base_n + cur_d;
        auto get_tok = [&](size_t idx) -> int32_t {
            return (idx < base_n) ? hist[idx] : int32_t(drafts[idx - base_n]);
        };
        const size_t search_lim = (base_n > 8192u) ? (base_n - 8192u) : 0u;
        for (size_t pos = base_n - kMinMatch; pos > search_lim; --pos) {
            bool ok = true;
            for (size_t j = 0; j < kMinMatch; ++j) {
                if (hist[pos - 1u + j] != get_tok(total_n - kMinMatch + j)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                size_t src = pos - 1u + kMinMatch;
                while (cur_d < max_d && src < base_n) {
                    drafts[cur_d++] = uint32_t(hist[src++]);
                }
                break;
            }
        }
        return cur_d;
    }

    // -------------------------------------------------------------------------
    // GGUF Multi-Shard Loader & Metadata
    // -------------------------------------------------------------------------
    void open_pack() {
        DIR *d = opendir(opt_.pack_dir.c_str());
        if (!d) throw std::runtime_error("moduqb2: cannot open pack dir " + opt_.pack_dir);
        std::vector<std::string> names;
        while (dirent *e = readdir(d)) {
            const std::string n = e->d_name;
            if (n.size() > 5 && n.substr(n.size() - 5) == ".gguf") names.push_back(n);
        }
        closedir(d);
        std::sort(names.begin(), names.end());
        pack_tag_ = std::filesystem::path(opt_.pack_dir).filename().string();
        for (const auto &n : names) {
            std::string nl = n;
            for (char &ch : nl) ch = char(std::tolower(static_cast<unsigned char>(ch)));
            if (nl.find("dspark") != std::string::npos || nl.find("mmproj") != std::string::npos) continue;
            const std::string full = opt_.pack_dir + "/" + n;
            auto f = std::make_unique<GgufFile>(full.c_str());
            const bool has_arch = f->find("general.architecture") != nullptr;
            const bool is_ds41 = has_arch && f->string("general.architecture") == "deepseek41";
            if (nl.find("engram") != std::string::npos || (!has_arch && f->tensor("per_layer_token_embd.weight") != nullptr)) {
                engram_gguf_ = std::move(f);
            } else {
                if (is_ds41) meta_ = f.get();
                shards_.push_back(std::move(f));
            }
        }
        if (!meta_) throw std::runtime_error("moduqb2: missing shard 1 (general.architecture == deepseek41)");
        for (const auto &f : shards_) {
            for (const auto &t : f->tensors()) tmap_gguf_[std::string(t.name)] = &t;
        }
    }

    const GgufTensor *find_tensor(const std::string &name) const {
        auto it = tmap_gguf_.find(name);
        return (it != tmap_gguf_.end()) ? it->second : nullptr;
    }

    const GgufTensor &req_tensor(const std::string &name) const {
        const GgufTensor *t = find_tensor(name);
        if (!t) throw std::runtime_error("moduqb2: missing tensor " + name);
        return *t;
    }

    const GgufTensor *find_engram_tensor(const std::string &name) const {
        if (engram_gguf_) {
            if (const GgufTensor *t = engram_gguf_->tensor(name)) return t;
        }
        return find_tensor(name);
    }

    template <typename T>
    std::vector<T> meta_array(const std::string &key) const {
        const GgufValue *v = meta_->find(key);
        if (!v || v->type != GgufType::array) throw std::runtime_error("moduqb2: missing meta array " + key);
        std::vector<T> out(v->count);
        for (uint64_t i = 0; i < v->count; ++i) {
            if (v->element_type == GgufType::i32) { int32_t x; std::memcpy(&x, v->data + i * 4, 4); out[i] = T(x); }
            else if (v->element_type == GgufType::u32) { uint32_t x; std::memcpy(&x, v->data + i * 4, 4); out[i] = T(x); }
            else if (v->element_type == GgufType::f32) { float x; std::memcpy(&x, v->data + i * 4, 4); out[i] = T(x); }
            else if (v->element_type == GgufType::i64) { int64_t x; std::memcpy(&x, v->data + i * 8, 8); out[i] = T(x); }
            else if (v->element_type == GgufType::u64) { uint64_t x; std::memcpy(&x, v->data + i * 8, 8); out[i] = T(x); }
            else throw std::runtime_error("moduqb2: unsupported meta element type for " + key);
        }
        return out;
    }

    template <typename T>
    std::vector<T> meta_array_any(const std::string &k1, const std::string &k2) const {
        return meta_->find(k1) ? meta_array<T>(k1) : meta_array<T>(k2);
    }

    uint64_t meta_int_any(const std::string &k1, const std::string &k2) const {
        return meta_->find(k1) ? meta_->integer(k1) : meta_->integer(k2);
    }

    static std::vector<float> tensor_to_f32(const GgufTensor &t, size_t n) {
        std::vector<float> out(n);
        if (t.type == 0u) std::memcpy(out.data(), t.data, n * sizeof(float));
        else ds41_dequant(t.type, t.data, out.data(), int64_t(n));
        return out;
    }

    static std::vector<int64_t> tensor_to_i64(const GgufTensor &t) {
        size_t n = 1;
        for (uint64_t d : t.shape) n *= size_t(d);
        std::vector<int64_t> out(n);
        if (t.type == 26u) { // I32
            const auto *p = reinterpret_cast<const int32_t *>(t.data);
            for (size_t i = 0; i < n; ++i) out[i] = p[i];
        } else if (t.type == 27u) { // I64
            std::memcpy(out.data(), t.data, n * 8u);
        } else {
            throw std::runtime_error("moduqb2: unsupported int tensor type " + std::to_string(t.type));
        }
        return out;
    }

    void read_meta() {
        const std::string A = "deepseek41.";
        ratios_ = meta_array<int32_t>(A + "attention.compress_ratios");
        kv_src_ = meta_array_any<int32_t>(A + "kv_source_layer_ids", A + "attention.kv_source_layers");
        ix_src_ = meta_array_any<int32_t>(A + "index_source_layer_ids", A + "attention.indexer.source_layers");
        clamp_ = meta_array<float>(A + "swiglu_clamp_exp");
        clamp_sh_ = meta_array<float>(A + "swiglu_clamp_shexp");
        cand_src_ = int32_t(meta_int_any(A + "attention.candidate_source_layer_id", A + "attention.indexer.candidate_source_layer"));
        const auto el = meta_array_any<int32_t>(A + "engram.layer_ids", A + "ple.layers");
        engram_layers_[0] = uint32_t(el.at(0));
        engram_layers_[1] = uint32_t(el.at(1));
        eps_ = float(meta_->number(A + "attention.layer_norm_rms_epsilon"));
        hc_eps_ = float(meta_->number(A + "hyper_connection.epsilon"));
        hc_iters_ = uint32_t(meta_->integer(A + "hyper_connection.sinkhorn_iterations"));
        theta_ = meta_->number(A + "rope.freq_base");
        cmp_theta_ = meta_->number(A + "attention.compress_rope_freq_base");
        factor_ = meta_->number(A + "rope.scaling.factor");
        beta_fast_ = meta_->number(A + "rope.scaling.yarn_beta_fast");
        beta_slow_ = meta_->number(A + "rope.scaling.yarn_beta_slow");
        orig_ctx_ = double(meta_->integer(A + "rope.scaling.original_context_length"));
        ngram_ = uint32_t(meta_int_any(A + "engram_max_ngram_size", A + "ple.ngram_size"));
        eheads_ = uint32_t(meta_int_any(A + "engram_n_heads", A + "ple.heads_per_ngram"));
        pad_id_ = uint32_t(meta_int_any(A + "engram_pad_token_id", A + "engram.pad_token_id"));
        eos_ = meta_->find("tokenizer.ggml.eos_token_id") ? uint32_t(meta_->integer("tokenizer.ggml.eos_token_id")) : 1u;

        // Engram hash tables (either 1017 tensors or 1214 --ple KV metadata arrays)
        if (const GgufTensor *t = find_tensor("engram_token_map.weight")) tmap_ = tensor_to_i64(*t);
        else tmap_ = meta_array<int64_t>(A + "engram.token_map");

        if (const GgufTensor *t = find_tensor("engram_multipliers.weight")) mult_ = tensor_to_i64(*t);
        else mult_ = meta_array_any<int64_t>(A + "ple.layer_multipliers", A + "engram.multipliers");

        if (const GgufTensor *t = find_tensor("engram_primes.weight")) primes_ = tensor_to_i64(*t);
        else primes_ = meta_array_any<int64_t>(A + "ple.head_vocab_sizes", A + "engram.primes");

        if (const GgufTensor *t = find_tensor("engram_offsets.weight")) {
            offs_ = tensor_to_i64(*t);
        } else if (meta_->find(A + "ple.head_offsets")) {
            offs_ = meta_array<int64_t>(A + "ple.head_offsets");
            // Normalize per-layer offsets to 0-based (matching ds_ref.py:694)
            const uint32_t cols = (ngram_ - 1u) * eheads_;
            for (uint32_t L = 0; L < 2u; ++L) {
                const int64_t base = offs_[L * cols];
                for (uint32_t c = 0; c < cols; ++c) offs_[L * cols + c] -= base;
            }
        } else {
            offs_ = meta_array<int64_t>(A + "engram.offsets");
        }

        // Engram embedding table (mmap)
        embd_ = &req_tensor("token_embd.weight");
        embd_rb_ = ds41_ggml_row_bytes(embd_->type, kDim);
        const GgufTensor *comb_ple = find_engram_tensor("per_layer_token_embd.weight");
        uint64_t ple_layer_off[2] = {0ull, 0ull};
        if (comb_ple != nullptr) {
            if (meta_->find(A + "ple.head_offsets")) {
                const auto ho = meta_array<uint64_t>(A + "ple.head_offsets");
                if (ho.size() >= 2u * kEngramRows) {
                    ple_layer_off[0] = ho[0];
                    ple_layer_off[1] = ho[kEngramRows];
                }
            } else if (meta_->find(A + "engram.num_embeddings")) {
                const auto ne = meta_array<uint64_t>(A + "engram.num_embeddings");
                if (!ne.empty()) ple_layer_off[1] = ne[0];
            }
        }
        for (uint32_t k = 0; k < 2u; ++k) {
            const GgufTensor *t = find_engram_tensor("blk." + std::to_string(engram_layers_[k]) + ".engram_embd.weight");
            if (t) {
                etab_type_[k] = t->type;
                etab_rb_[k] = ds41_ggml_row_bytes(t->type, kEngramDim);
                etab_data_[k] = reinterpret_cast<const uint8_t *>(t->data);
            } else if (comb_ple) {
                etab_type_[k] = comb_ple->type;
                etab_rb_[k] = ds41_ggml_row_bytes(comb_ple->type, kEngramDim);
                etab_data_[k] = reinterpret_cast<const uint8_t *>(comb_ple->data) + size_t(ple_layer_off[k]) * etab_rb_[k];
            } else {
                throw std::runtime_error("moduqb2: Engram table missing in " + opt_.pack_dir);
            }
        }
    }

    void engram_rows(const std::vector<int32_t> &hist, uint32_t pos, int64_t rows[2][kEngramRows]) const {
        const int64_t pad = tmap_.at(pad_id_);
        int64_t toks[8];
        for (uint32_t s = 0; s < ngram_; ++s) toks[s] = (pos >= s) ? tmap_.at(size_t(hist.at(pos - s))) : pad;
        for (uint32_t L = 0; L < 2u; ++L) {
            uint64_t rolling = uint64_t(toks[0]) * uint64_t(mult_[L * ngram_]);
            for (uint32_t k = 1u; k < ngram_; ++k) {
                rolling ^= uint64_t(toks[k]) * uint64_t(mult_[L * ngram_ + k]);
                for (uint32_t h = 0; h < eheads_; ++h) {
                    const uint32_t col = (k - 1u) * eheads_ + h;
                    const int64_t p = primes_[L * (ngram_ - 1u) * eheads_ + col];
                    int64_t r = int64_t(rolling) % p;
                    if (r < 0) r += p;
                    rows[L][col] = r + offs_[L * (ngram_ - 1u) * eheads_ + col];
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Host CPU Non-MoE Weights + GGUF Pointers for Optional CPU Expert Offload
    // -------------------------------------------------------------------------
    struct LayerW {
        uint32_t ratio = 0;
        bool kv_src = false;
        bool ix_src = false;
        uint32_t ckv_owner_layer = 0;
        uint32_t ik_owner_layer = 0;
        float clamp = 10.0f;
        float clamp_sh = 10.0f;
        uint32_t wqa_kv_rows_chip = 448u;

        // Blackhole TP=4 run IDs
        uint32_t run_wqa_kv = 0, run_wqb = 0, run_ix_wqb = 0;
        uint32_t run_woa0 = 0, run_woa1 = 0, run_wob = 0;
        uint32_t run_sh_gu = 0, run_sh_dn = 0, run_router = 0;

        // Host CPU Non-MoE weights
        Q8Matrix hc_attn_fn, hc_ffn_fn, router_w;
        std::vector<float> hc_attn_base, hc_attn_scale, attn_norm;
        std::vector<float> hc_ffn_base, hc_ffn_scale, ffn_norm;
        std::vector<float> q_norm, kv_norm, cmp_norm, ix_k_norm, sinks;
        std::vector<float> ix_proj, ix_wk, router_bias;

        // Raw GGUF pointers for zero-copy Host CPU/RAM AVX-512 Cold Expert Offloading
        const GgufTensor *t_w1 = nullptr, *t_w3 = nullptr, *t_w2 = nullptr;
        size_t w13_exp_bytes = 0, w2_exp_bytes = 0;
    };

    struct DsparkBlockW {
        uint32_t run_wqa_kv = 0, run_wqb = 0, run_woa0 = 0, run_woa1 = 0, run_wob = 0;
        uint32_t run_sh_gu = 0, run_sh_dn = 0, run_router = 0;
        Q8Matrix hc_attn_fn, hc_ffn_fn, router_w;
        std::vector<float> hc_attn_base, hc_attn_scale, attn_norm;
        std::vector<float> hc_ffn_base, hc_ffn_scale, ffn_norm;
        std::vector<float> q_norm, kv_norm, sinks, router_bias;
    };

    void load_cpu_weights() {
        const uint32_t L = opt_.n_layers;
        layers_.resize(L);
        is_kv_src_.assign(L, false);
        is_ix_src_.assign(L, false);
        auto in_vec = [](const std::vector<int32_t> &v, uint32_t x) {
            return std::find(v.begin(), v.end(), int32_t(x)) != v.end();
        };

        uint32_t cmp_owner = 0, ik_owner = 0;
        std::vector<uint32_t> ckv_owners(L, 0u);
        std::vector<uint8_t> ckv_ratios(L, 1u);
        for (uint32_t l = 0; l < L; ++l) {
            LayerW &lw = layers_[l];
            const std::string b = "blk." + std::to_string(l) + ".";
            lw.ratio = uint32_t(ratios_.at(l));
            lw.kv_src = (lw.ratio > 0u) && in_vec(kv_src_, l);
            lw.ix_src = (lw.ratio > 0u) && in_vec(ix_src_, l);
            is_kv_src_[l] = lw.kv_src;
            is_ix_src_[l] = lw.ix_src;
            if (lw.kv_src) {
                cmp_owner = l;
                if (lw.ix_src) ik_owner = l;
            }
            lw.ckv_owner_layer = lw.ratio ? cmp_owner : l;
            lw.ik_owner_layer = lw.kv_src ? l : ik_owner;
            ckv_owners[l] = lw.ckv_owner_layer;
            ckv_ratios[l] = static_cast<uint8_t>(lw.ratio > 0u ? lw.ratio : 1u);
            lw.clamp = clamp_.at(l);
            lw.clamp_sh = clamp_sh_.at(l);
            lw.wqa_kv_rows_chip = 448u + (lw.kv_src ? (lw.ratio == 2u ? 256u : 128u) : 0u);

            auto fn_a = tensor_to_f32(req_tensor(b + "hc_attn_fn.weight"), size_t(kHcMix) * kHc * kDim);
            lw.hc_attn_fn.build(fn_a.data(), kHcMix, kHc * kDim, opt_.cpu_quant_f32);
            lw.hc_attn_base = tensor_to_f32(req_tensor(b + "hc_attn_base.weight"), kHcMix);
            lw.hc_attn_scale = tensor_to_f32(req_tensor(b + "hc_attn_scale.weight"), 3u);
            lw.attn_norm = tensor_to_f32(req_tensor(b + "attn_norm.weight"), kDim);

            auto fn_f = tensor_to_f32(req_tensor(b + "hc_ffn_fn.weight"), size_t(kHcMix) * kHc * kDim);
            lw.hc_ffn_fn.build(fn_f.data(), kHcMix, kHc * kDim, opt_.cpu_quant_f32);
            lw.hc_ffn_base = tensor_to_f32(req_tensor(b + "hc_ffn_base.weight"), kHcMix);
            lw.hc_ffn_scale = tensor_to_f32(req_tensor(b + "hc_ffn_scale.weight"), 3u);
            lw.ffn_norm = tensor_to_f32(req_tensor(b + "ffn_norm.weight"), kDim);

            lw.q_norm = tensor_to_f32(req_tensor(b + "attn_q_a_norm.weight"), kQLora);
            lw.kv_norm = tensor_to_f32(req_tensor(b + "attn_kv_a_norm.weight"), kHeadDim);
            lw.sinks = tensor_to_f32(req_tensor(b + "attn_sinks.weight"), kHeads);
            if (lw.kv_src) lw.cmp_norm = tensor_to_f32(req_tensor(b + "attn_compressor_norm.weight"), kHeadDim);
            if (lw.kv_src && lw.ix_src) {
                lw.ix_k_norm = tensor_to_f32(req_tensor(b + "indexer.k_norm.weight"), kIdxDim);
                lw.ix_wk = tensor_to_f32(req_tensor(b + "indexer.attn_k.weight"), size_t(kIdxDim) * kHeadDim);
            }
            if (lw.ix_src) lw.ix_proj = tensor_to_f32(req_tensor(b + "indexer.proj.weight"), size_t(kIdxHeads) * kDim);

            auto rtr = tensor_to_f32(req_tensor(b + "ffn_gate_inp.weight"), size_t(kExperts) * kDim);
            lw.router_w.build(rtr.data(), kExperts, kDim, opt_.cpu_quant_f32);
            lw.router_bias = tensor_to_f32(req_tensor(b + "exp_probs_b.bias"), kExperts);

            lw.t_w1 = &req_tensor(b + "ffn_gate_exps.weight");
            lw.t_w3 = &req_tensor(b + "ffn_up_exps.weight");
            lw.t_w2 = &req_tensor(b + "ffn_down_exps.weight");
            lw.w13_exp_bytes = size_t(kMoeInter) * ds41_ggml_row_bytes(lw.t_w1->type, kDim);
            lw.w2_exp_bytes = size_t(kDim) * ds41_ggml_row_bytes(lw.t_w2->type, kMoeInter);
        }
        kv_alias_map_ = moduqb2::SlotAliasMap::make_yoco(
            ckv_owners, ckv_ratios, moduqb2::KvTier::HostRam,
            opt_.kv_fp4 ? moduqb2::KvFormat::Fp4Latent : moduqb2::KvFormat::Bf16);
        last_kv_src_layer_ = cmp_owner;

        // Engram qk weights (layers 1 & 14)
        for (uint32_t k = 0; k < 2u; ++k) {
            if (engram_layers_[k] >= L) continue;
            const std::string b = "blk." + std::to_string(engram_layers_[k]) + ".";
            if (const GgufTensor *g = find_tensor(b + "engram_gate.weight")) {
                eng_qk_[k] = tensor_to_f32(*g, size_t(kHc) * kDim);
            } else {
                auto q = tensor_to_f32(req_tensor(b + "engram_q.weight"), size_t(kHc) * kDim);
                auto kv = tensor_to_f32(req_tensor(b + "engram_k.weight"), size_t(kHc) * kDim);
                eng_qk_[k].resize(size_t(kHc) * kDim);
                for (size_t i = 0; i < eng_qk_[k].size(); ++i) eng_qk_[k][i] = q[i] * kv[i];
            }
        }
        out_norm_w_ = tensor_to_f32(req_tensor("output_norm.weight"), kDim);

        // DSpark CPU weights
        if (dspark_enabled_) {
            auto req_ds = [&](const std::string &name) -> const GgufTensor & {
                const GgufTensor *t = dspark_gguf_->tensor(name);
                if (!t) throw std::runtime_error("moduqb2: missing dspark tensor " + name);
                return *t;
            };
            ds_noise_emb_.resize(kDim);
            ds41_dequant(embd_->type, reinterpret_cast<const uint8_t *>(embd_->data) + size_t(dspark_noise_tok_) * embd_rb_,
                         ds_noise_emb_.data(), kDim);
            ds_enc_norm_ = tensor_to_f32(req_ds("enc.output_norm.weight"), kDim);
            ds_out_norm_ = tensor_to_f32(req_ds("output_norm.weight"), kDim);
            ds_conf_proj_ = tensor_to_f32(req_ds("conf_proj.weight"), kDim + kDsparkRank);
            const GgufTensor &mw1 = req_ds("markov_w1.weight");
            ds_mk_w1_bf16_.resize(size_t(kVocab) * kDsparkRank);
            if (mw1.type == 30u) { // BF16
                std::memcpy(ds_mk_w1_bf16_.data(), mw1.data, ds_mk_w1_bf16_.size() * 2u);
            } else {
                auto f = tensor_to_f32(mw1, ds_mk_w1_bf16_.size());
                f32_to_bf16_avx512(f.data(), ds_mk_w1_bf16_.data(), f.size());
            }
            for (uint32_t b = 0; b < kDsparkBlocks; ++b) {
                const std::string p = "blk." + std::to_string(b) + ".";
                DsparkBlockW &bw = ds_blks_[b];
                auto fn_a = tensor_to_f32(req_ds(p + "hc_attn_fn.weight"), size_t(kHcMix) * kHc * kDim);
                bw.hc_attn_fn.build(fn_a.data(), kHcMix, kHc * kDim, opt_.cpu_quant_f32);
                bw.hc_attn_base = tensor_to_f32(req_ds(p + "hc_attn_base.weight"), kHcMix);
                bw.hc_attn_scale = tensor_to_f32(req_ds(p + "hc_attn_scale.weight"), 3u);
                bw.attn_norm = tensor_to_f32(req_ds(p + "attn_norm.weight"), kDim);

                auto fn_f = tensor_to_f32(req_ds(p + "hc_ffn_fn.weight"), size_t(kHcMix) * kHc * kDim);
                bw.hc_ffn_fn.build(fn_f.data(), kHcMix, kHc * kDim, opt_.cpu_quant_f32);
                bw.hc_ffn_base = tensor_to_f32(req_ds(p + "hc_ffn_base.weight"), kHcMix);
                bw.hc_ffn_scale = tensor_to_f32(req_ds(p + "hc_ffn_scale.weight"), 3u);
                bw.ffn_norm = tensor_to_f32(req_ds(p + "ffn_norm.weight"), kDim);

                bw.q_norm = tensor_to_f32(req_ds(p + "attn_q_a_norm.weight"), kQLora);
                bw.kv_norm = tensor_to_f32(req_ds(p + "attn_kv_a_norm.weight"), kHeadDim);
                bw.sinks = tensor_to_f32(req_ds(p + "attn_sinks.weight"), kHeads);
                auto rtr = tensor_to_f32(req_ds(p + "ffn_gate_inp.weight"), size_t(kDsparkExperts) * kDim);
                bw.router_w.build(rtr.data(), kDsparkExperts, kDim, opt_.cpu_quant_f32);
                bw.router_bias = tensor_to_f32(req_ds(p + "exp_probs_b.bias"), kDsparkExperts);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Blackhole TP=4 Weight Packing & Persistent NVMe Cache
    // -------------------------------------------------------------------------
    // Pack rows [row0 .. row0 + n_rows) of GGUF matrix [*, k] into BH strips (OpenMP parallel across strips!)
    std::vector<uint8_t> pack_gguf_rows(const GgufTensor &t, uint32_t row0, uint32_t n_rows, uint32_t k,
                                        uint32_t fmt, bool gsq_opt) const {
        const uint32_t n_strips = n_rows / 16u;
        const uint32_t sbytes = bh_strip_bytes(fmt, k);
        const size_t rb = ds41_ggml_row_bytes(t.type, k);
        std::vector<uint8_t> out(size_t(n_strips) * sbytes);
        const auto *base = reinterpret_cast<const uint8_t *>(t.data);
        #pragma omp parallel for schedule(static)
        for (uint32_t s = 0; s < n_strips; ++s) {
            std::vector<float> w16(16u * k);
            for (uint32_t r = 0; r < 16u; ++r) {
                ds41_dequant(t.type, base + size_t(row0 + s * 16u + r) * rb, w16.data() + size_t(r) * k, k);
            }
            auto sp = pack_strip_fmt(w16.data(), k, fmt, gsq_opt, &tp4_.iq3_codebook());
            std::memcpy(out.data() + size_t(s) * sbytes, sp.data(), sbytes);
        }
        return out;
    }

    // Pack K-sharded matrix [out_rows, full_k] sliced to cols [k0 .. k0 + k_chip) for chip c
    std::vector<uint8_t> pack_gguf_kshard(const GgufTensor &t, uint32_t out_rows, uint32_t full_k,
                                          uint32_t k0, uint32_t k_chip, uint32_t fmt, bool gsq_opt) const {
        const uint32_t n_strips = out_rows / 16u;
        const uint32_t sbytes = bh_strip_bytes(fmt, k_chip);
        const size_t rb = ds41_ggml_row_bytes(t.type, full_k);
        std::vector<uint8_t> out(size_t(n_strips) * sbytes);
        const auto *base = reinterpret_cast<const uint8_t *>(t.data);
        #pragma omp parallel for schedule(static)
        for (uint32_t s = 0; s < n_strips; ++s) {
            std::vector<float> full(full_k), w16(16u * k_chip);
            for (uint32_t r = 0; r < 16u; ++r) {
                ds41_dequant(t.type, base + size_t(s * 16u + r) * rb, full.data(), full_k);
                std::memcpy(w16.data() + size_t(r) * k_chip, full.data() + k0, k_chip * sizeof(float));
            }
            auto sp = pack_strip_fmt(w16.data(), k_chip, fmt, gsq_opt, &tp4_.iq3_codebook());
            std::memcpy(out.data() + size_t(s) * sbytes, sp.data(), sbytes);
        }
        return out;
    }

    // Pack one routed expert (w1, w3, w2 raw pointers) into per-chip gu[4] & dn[4] strips (supports M5 asymmetric GU != DN!)
    void pack_one_expert_tp4(const uint8_t *w1_ptr, uint32_t t1, const uint8_t *w3_ptr, uint32_t t3,
                             const uint8_t *w2_ptr, uint32_t t2, uint32_t fmt, bool gsq_opt,
                             std::array<std::vector<uint8_t>, kChips> &gu_c,
                             std::array<std::vector<uint8_t>, kChips> &dn_c,
                             uint32_t dn_fmt_in = 0u) const {
        constexpr uint32_t kFfC = kMoeInter / kChips; // 576
        const uint32_t eff_dn_fmt = (dn_fmt_in != 0u) ? dn_fmt_in : fmt;
        const bool gsq_dn = gsq_opt && (eff_dn_fmt != BH_FMT_TQ1_75);
        const uint32_t s_gu = bh_strip_bytes(fmt, kDim);
        const uint32_t s_dn = bh_strip_bytes(eff_dn_fmt, kFfC);
        const size_t rb1 = ds41_ggml_row_bytes(t1, kDim);
        const size_t rb3 = ds41_ggml_row_bytes(t3, kDim);
        const size_t rb2 = ds41_ggml_row_bytes(t2, kMoeInter);
        for (uint32_t c = 0; c < kChips; ++c) {
            gu_c[c].resize(72u * s_gu);
            dn_c[c].resize(320u * s_dn);
        }
        // Pack gate (0..35) + up (36..71) per chip
        std::vector<float> w16(16u * kDim);
        for (uint32_t c = 0; c < kChips; ++c) {
            for (uint32_t s = 0; s < 36u; ++s) {
                for (uint32_t r = 0; r < 16u; ++r)
                    ds41_dequant(t1, w1_ptr + size_t(c * kFfC + s * 16u + r) * rb1, w16.data() + size_t(r) * kDim, kDim);
                auto sp = pack_strip_fmt(w16.data(), kDim, fmt, gsq_opt, &tp4_.iq3_codebook());
                std::memcpy(gu_c[c].data() + size_t(s) * s_gu, sp.data(), s_gu);
            }
            for (uint32_t s = 0; s < 36u; ++s) {
                for (uint32_t r = 0; r < 16u; ++r)
                    ds41_dequant(t3, w3_ptr + size_t(c * kFfC + s * 16u + r) * rb3, w16.data() + size_t(r) * kDim, kDim);
                auto sp = pack_strip_fmt(w16.data(), kDim, fmt, gsq_opt, &tp4_.iq3_codebook());
                std::memcpy(gu_c[c].data() + size_t(36u + s) * s_gu, sp.data(), s_gu);
            }
        }
        // Pack down [5120, 2304] sliced into 4 x [5120, 576] (dequant each row ONCE for all 4 chips!)
        std::vector<float> row_f(kMoeInter);
        std::array<std::vector<float>, kChips> d16;
        for (uint32_t c = 0; c < kChips; ++c) d16[c].resize(16u * kFfC);
        for (uint32_t s = 0; s < 320u; ++s) {
            for (uint32_t r = 0; r < 16u; ++r) {
                ds41_dequant(t2, w2_ptr + size_t(s * 16u + r) * rb2, row_f.data(), kMoeInter);
                for (uint32_t c = 0; c < kChips; ++c) {
                    std::memcpy(d16[c].data() + size_t(r) * kFfC, row_f.data() + size_t(c) * kFfC, kFfC * sizeof(float));
                }
            }
            for (uint32_t c = 0; c < kChips; ++c) {
                auto sp = pack_strip_fmt(d16[c].data(), kFfC, eff_dn_fmt, gsq_dn, &tp4_.iq3_codebook());
                std::memcpy(dn_c[c].data() + size_t(s) * s_dn, sp.data(), s_dn);
            }
        }
    }

    // Helper: drop file from Linux page cache so 126 GiB TP=4 cache never evicts Engram/DSpark/Embd!
    static void drop_file_page_cache(const std::string &path, bool do_sync) {
        const int fd = ::open(path.c_str(), do_sync ? O_RDWR : O_RDONLY);
        if (fd < 0) return;
        if (do_sync) ::fdatasync(fd);
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
    }

    // Load Zipf expert frequency scores (supports both 64-bit HEAT v1 files and legacy uint32[40*384] profiles)
    // Also uses ISTA-DASLab GSQ-RCO per-layer GGUF type as a tie-breaker / sensitivity multiplier!
    std::vector<double> load_zipf_scores(uint32_t total_exp) const {
        std::vector<double> sc(total_exp, 1.0);
        // Per-layer RCO sensitivity multiplier from upstream ISTA-DASLab GGUF tensor types (e.g. IQ2_XS > IQ2_XXS > IQ1_M > IQ1_S)
        auto ggml_rco_weight = [](uint32_t ty) -> double {
            // Higher upstream RCO bit-width => higher layer sensitivity
            switch (ty) {
                case 29u: return 1.00; // IQ1_M
                case 19u: return 0.95; // IQ1_S
                case 16u: return 1.08; // IQ2_XXS
                case 17u: return 1.15; // IQ2_XS
                case 28u: return 1.18; // IQ2_S
                default:  return 1.05;
            }
        };
        std::vector<std::string> cands;
        if (!opt_.heat_file.empty()) cands.push_back(opt_.heat_file);
        cands.push_back("profiles/ds41_1214_heat.bin");
        cands.push_back("../profiles/ds41_1214_heat.bin");
        cands.push_back("profiles/ds41_default_heat.bin");
        cands.push_back("../profiles/ds41_default_heat.bin");
        bool loaded_heat = false;
        for (const auto &p : cands) {
            if (FILE *fp = std::fopen(p.c_str(), "rb")) {
                uint32_t magic = 0u, ver = 0u, cnt = 0u, res = 0u;
                uint64_t fp64 = 0ull, tot = 0ull;
                if (std::fread(&magic, 4u, 1u, fp) == 1u && magic == 0x54414548u) {
                    if (std::fread(&ver, 4u, 1u, fp) == 1u && std::fread(&cnt, 4u, 1u, fp) == 1u &&
                        std::fread(&res, 4u, 1u, fp) == 1u && std::fread(&fp64, 8u, 1u, fp) == 1u &&
                        std::fread(&tot, 8u, 1u, fp) == 1u && ver == 1u && cnt > 0u) {
                        const uint32_t rd = std::min(cnt, total_exp);
                        std::vector<uint64_t> buf(rd, 0ull);
                        if (std::fread(buf.data(), 8u, rd, fp) == rd) {
                            for (uint32_t i = 0; i < rd; ++i) sc[i] = double(buf[i]) + 1.0;
                            std::fprintf(stderr, "[moduqb2] Loaded native HEAT v1 profile (%u experts, %llu hits) from %s\n",
                                         rd, (unsigned long long)tot, p.c_str());
                            loaded_heat = true;
                        }
                    }
                } else {
                    std::rewind(fp);
                    std::vector<uint32_t> buf(kLayers * kExperts, 0u);
                    if (std::fread(buf.data(), 4u, buf.size(), fp) == buf.size()) {
                        for (uint32_t i = 0; i < kLayers * kExperts; ++i) sc[i] = double(buf[i]) + 1.0;
                        std::fprintf(stderr, "[moduqb2] Loaded Zipf expert heat profile from %s\n", p.c_str());
                        loaded_heat = true;
                    }
                }
                std::fclose(fp);
                if (loaded_heat) break;
            }
        }
        // Apply mild RCO sensitivity bias when no native heat file was provided (preserves upstream ISTA-DASLab RCO)
        if (!loaded_heat) {
            for (uint32_t l = 0; l < opt_.n_layers && l < layers_.size(); ++l) {
                const double w = layers_[l].t_w1 ? ggml_rco_weight(layers_[l].t_w1->type) : 1.0;
                for (uint32_t e = 0; e < kExperts; ++e) sc[l * kExperts + e] *= w;
            }
        }
        // By default (--dspark-pin OFF), do NOT waste 384 main-trunk HOT BFP2 slots on DSpark experts!
        if (opt_.dspark_pin) {
            for (uint32_t i = kLayers * kExperts; i < total_exp; ++i) sc[i] = 1e18;
        } else {
            for (uint32_t i = kLayers * kExperts; i < total_exp; ++i) sc[i] = 0.0;
        }
        return sc;
    }

    std::string cache_key() const {
        uint32_t heat_hash = 0u;
        if (!opt_.heat_file.empty()) {
            uint32_t h = 2166136261u;
            for (char ch : opt_.heat_file) { h ^= uint8_t(ch); h *= 16777619u; }
            heat_hash = h & 0xFFFFu;
        } else if (std::filesystem::exists("profiles/ds41_1214_heat.bin")) {
            heat_hash = 0x1214u;
        }
        char buf[320];
        std::snprintf(buf, sizeof(buf), "%s_%s_df%u_t1b%d_bhr%d_dp%d_gsq%d_v%u_ds%d_L%u_h%04x_m1v2",
                      pack_tag_.c_str(), expert_mode_name(opt_.expert_mode),
                      opt_.dense_fmt, int(opt_.tier1b_dense), int(opt_.bh_router), int(opt_.dspark_pin),
                      int(opt_.gsq_opt_exp), opt_.vram_budget_pct, int(dspark_enabled_), opt_.n_layers, heat_hash);
        std::string s(buf);
        for (char &ch : s) if (ch == '(' || ch == ')' || ch == '+' || ch == '/') ch = '_';
        return s;
    }

    void load_or_pack_bh_weights() {
        const uint32_t L = opt_.n_layers;
        const uint32_t n_main_exp = L * kExperts;
        const uint32_t n_ds_exp = dspark_enabled_ ? (kDsparkBlocks * kDsparkExperts) : 0u;
        const uint32_t total_exp = n_main_exp + n_ds_exp;

        uint32_t hot_fmt = BH_FMT_BFP2, hot_dn_fmt = BH_FMT_BFP2;
        uint32_t cold_fmt = BH_FMT_TQ1_75, cold_dn_fmt = BH_FMT_TQ1_75;
        switch (opt_.expert_mode) {
            case ExpertMode::Hybrid:      hot_fmt = BH_FMT_BFP2; hot_dn_fmt = BH_FMT_BFP2; cold_fmt = BH_FMT_TQ1_75; cold_dn_fmt = BH_FMT_TQ1_75; break;
            case ExpertMode::RcoAsym:     hot_fmt = BH_FMT_BFP2; hot_dn_fmt = BH_FMT_BFP4; cold_fmt = BH_FMT_TQ1_75; cold_dn_fmt = BH_FMT_TQ1_75; break;
            case ExpertMode::Bfp4Tq1:     hot_fmt = BH_FMT_BFP4; hot_dn_fmt = BH_FMT_BFP4; cold_fmt = BH_FMT_TQ1_75; cold_dn_fmt = BH_FMT_TQ1_75; break;
            case ExpertMode::Bfp4Offload: hot_fmt = BH_FMT_BFP4; hot_dn_fmt = BH_FMT_BFP4; cold_fmt = BH_FMT_BFP2;   cold_dn_fmt = BH_FMT_BFP2;   break;
            case ExpertMode::Iq3Offload:  hot_fmt = BH_FMT_BFP4; hot_dn_fmt = BH_FMT_BFP4; cold_fmt = BH_FMT_IQ3;    cold_dn_fmt = BH_FMT_IQ3;    break;
        }

        const std::string cdir = opt_.cache_dir.empty() ? "" : (opt_.cache_dir + "/" + cache_key());
        const bool have_cache = !cdir.empty() && std::filesystem::exists(cdir + "/DONE");

        std::array<std::ofstream, kChips> wf;
        std::array<std::ifstream, kChips> rf;
        const bool write_cache = !cdir.empty() && !have_cache;
        if (write_cache) {
            std::filesystem::create_directories(cdir);
            for (uint32_t c = 0; c < kChips; ++c) {
                wf[c].open(cdir + "/chip" + std::to_string(c) + ".bin", std::ios::binary | std::ios::trunc);
            }
        } else if (have_cache) {
            std::fprintf(stderr, "[moduqb2] Warm-reloading packed TP=4 cache from %s ...\n", cdir.c_str());
            for (uint32_t c = 0; c < kChips; ++c) {
                rf[c].open(cdir + "/chip" + std::to_string(c) + ".bin", std::ios::binary);
            }
        }

        // Helper: upload (or warm-reload from cache) one per-chip dense matrix across all 4 chips
        auto upload_dense_4 = [&](uint32_t out_rows_c, uint32_t k_c, uint32_t fmt, uint32_t phases_ov,
                                  const std::function<std::vector<uint8_t>(uint32_t)> &packer) -> uint32_t {
            const size_t nbytes = size_t(out_rows_c / 16u) * bh_strip_bytes(fmt, k_c);
            std::array<std::vector<uint8_t>, kChips> bufs;
            if (have_cache) {
                tp4_.pool().run([&](uint32_t c) {
                    bufs[c].resize(nbytes);
                    rf[c].read(reinterpret_cast<char *>(bufs[c].data()), std::streamsize(nbytes));
                });
            } else {
                for (uint32_t c = 0; c < kChips; ++c) {
                    bufs[c] = packer(c);
                    if (write_cache) wf[c].write(reinterpret_cast<const char *>(bufs[c].data()), std::streamsize(nbytes));
                }
            }
            const uint8_t *ptrs[4] = {bufs[0].data(), bufs[1].data(), bufs[2].data(), bufs[3].data()};
            return tp4_.register_dense(out_rows_c, k_c, fmt, ptrs, phases_ov);
        };

        const uint32_t dfmt = opt_.tier1b_dense ? BH_FMT_BFP8 : opt_.dense_fmt;
        const bool dgsq = opt_.tier1b_dense ? false : opt_.gsq_opt_dense;
        const uint32_t ds_dfmt = opt_.tier1b_dense ? BH_FMT_BFP4 : dfmt;
        const bool ds_dgsq = opt_.tier1b_dense ? true : dgsq;

        // 1. Dense weights of all L main layers
        for (uint32_t l = 0; l < L; ++l) {
            LayerW &lw = layers_[l];
            const std::string b = "blk." + std::to_string(l) + ".";
            // Fused {q_a(320), kv(128), [cmp_kv(128)], [cmp_gate(128)]}
            lw.run_wqa_kv = upload_dense_4(lw.wqa_kv_rows_chip, kDim, dfmt, 0u, [&](uint32_t c) {
                auto s = pack_gguf_rows(req_tensor(b + "attn_q_a.weight"), c * 320u, 320u, kDim, dfmt, dgsq);
                auto kv = pack_gguf_rows(req_tensor(b + "attn_kv.weight"), c * 128u, 128u, kDim, dfmt, dgsq);
                s.insert(s.end(), kv.begin(), kv.end());
                if (lw.kv_src) {
                    auto ck = pack_gguf_rows(req_tensor(b + "attn_compressor_kv.weight"), c * 128u, 128u, kDim, dfmt, dgsq);
                    s.insert(s.end(), ck.begin(), ck.end());
                    if (lw.ratio == 2u) {
                        auto cg = pack_gguf_rows(req_tensor(b + "attn_compressor_gate.weight"), c * 128u, 128u, kDim, dfmt, dgsq);
                        s.insert(s.end(), cg.begin(), cg.end());
                    }
                }
                return s;
            });
            lw.run_wqb = upload_dense_4(8192u, kQLora, dfmt, 0u, [&](uint32_t c) {
                return pack_gguf_rows(req_tensor(b + "attn_q_b.weight"), c * 8192u, 8192u, kQLora, dfmt, dgsq);
            });
            if (lw.ix_src) {
                lw.run_ix_wqb = upload_dense_4(1024u, kQLora, dfmt, 0u, [&](uint32_t c) {
                    return pack_gguf_rows(req_tensor(b + "indexer.attn_q_b.weight"), c * 1024u, 1024u, kQLora, dfmt, dgsq);
                });
            }
            lw.run_woa0 = upload_dense_4(1024u, 4096u, dfmt, 0u, [&](uint32_t c) {
                return pack_gguf_rows(req_tensor(b + "attn_output_a.weight"), (2u * c) * 1024u, 1024u, 4096u, dfmt, dgsq);
            });
            lw.run_woa1 = upload_dense_4(1024u, 4096u, dfmt, 0u, [&](uint32_t c) {
                return pack_gguf_rows(req_tensor(b + "attn_output_a.weight"), (2u * c + 1u) * 1024u, 1024u, 4096u, dfmt, dgsq);
            });
            // M1 K-sharded wo_b (5120 x 2048/ch -> 120/120 tiles active + 4x less input DMA + fused per-chip woa->wob!)
            lw.run_wob = upload_dense_4(kDim, 2048u, dfmt, 0u, [&](uint32_t c) {
                return pack_gguf_kshard(req_tensor(b + "attn_output_b.weight"), kDim, 8192u, c * 2048u, 2048u, dfmt, dgsq);
            });
            if (opt_.bh_router) {
                lw.run_router = upload_dense_4(kExperts / kChips, kDim, BH_FMT_BFP8, 0u, [&](uint32_t c) {
                    return pack_gguf_rows(req_tensor(b + "ffn_gate_inp.weight"), c * (kExperts / kChips), kExperts / kChips, kDim, BH_FMT_BFP8, false);
                });
            }
            // Shared expert: Col-sharded gate+up (1152 x 5120), Row-sharded down (5120 x 576) -> fused in BH_CMD_MOE_LAYER!
            lw.run_sh_gu = upload_dense_4(1152u, kDim, dfmt, 0u, [&](uint32_t c) {
                auto g = pack_gguf_rows(req_tensor(b + "ffn_gate_shexp.weight"), c * 576u, 576u, kDim, dfmt, dgsq);
                auto u = pack_gguf_rows(req_tensor(b + "ffn_up_shexp.weight"), c * 576u, 576u, kDim, dfmt, dgsq);
                g.insert(g.end(), u.begin(), u.end());
                return g;
            });
            lw.run_sh_dn = upload_dense_4(kDim, 576u, dfmt, 0u, [&](uint32_t c) {
                return pack_gguf_kshard(req_tensor(b + "ffn_down_shexp.weight"), kDim, kMoeInter, c * 576u, 576u, dfmt, dgsq);
            });
        }

        // 2. Engram wkv (layers 1 & 14) + Main LM Head (+ optional separate BFP4 Draft LM Head in Tier 1b!)
        for (uint32_t k = 0; k < 2u; ++k) {
            if (engram_layers_[k] >= L) continue;
            const std::string b = "blk." + std::to_string(engram_layers_[k]) + ".";
            const GgufTensor *et = find_tensor(b + "engram_wkv.weight");
            if (!et) et = &req_tensor(b + "engram_kv.weight");
            eng_wkv_run_[k] = upload_dense_4(kEngramOut / kChips, kEngramIn, dfmt, 0u, [&](uint32_t c) {
                return pack_gguf_rows(*et, c * (kEngramOut / kChips), kEngramOut / kChips, kEngramIn, dfmt, dgsq);
            });
        }
        run_lm_head_ = upload_dense_4(kVocab / kChips, kDim, dfmt, 0u, [&](uint32_t c) {
            return pack_gguf_rows(req_tensor("output.weight"), c * (kVocab / kChips), kVocab / kChips, kDim, dfmt, dgsq);
        });
        if (opt_.tier1b_dense && dspark_enabled_) {
            // Tier 1b: keep main LM head in BFP8 while giving DSpark a 1.89x faster dedicated BFP4 draft LM head (+11.1 MiB/ch)!
            run_draft_head_ = upload_dense_4(kVocab / kChips, kDim, BH_FMT_BFP4, 0u, [&](uint32_t c) {
                return pack_gguf_rows(req_tensor("output.weight"), c * (kVocab / kChips), kVocab / kChips, kDim, BH_FMT_BFP4, true);
            });
        } else {
            run_draft_head_ = run_lm_head_;
        }

        // 3. DSpark dense weights (K-sharded fc 5120 x 3840/ch & wo_b 5120 x 2048/ch!)
        if (dspark_enabled_) {
            auto req_ds = [&](const std::string &name) -> const GgufTensor & {
                const GgufTensor *t = dspark_gguf_->tensor(name);
                if (!t) throw std::runtime_error("moduqb2: missing dspark tensor " + name);
                return *t;
            };
            ds_run_fc_ = upload_dense_4(kDim, (3u * kDim) / kChips, ds_dfmt, 0u, [&](uint32_t c) {
                return pack_gguf_kshard(req_ds("fc.weight"), kDim, 3u * kDim, c * ((3u * kDim) / kChips), (3u * kDim) / kChips, ds_dfmt, ds_dgsq);
            });
            ds_run_mk_w2_ = upload_dense_4(kVocab / kChips, kDsparkRank, BH_FMT_BFP8, 1u, [&](uint32_t c) {
                return pack_gguf_rows(req_ds("markov_w2.weight"), c * (kVocab / kChips), kVocab / kChips, kDsparkRank, BH_FMT_BFP8, false);
            });
            for (uint32_t b = 0; b < kDsparkBlocks; ++b) {
                const std::string p = "blk." + std::to_string(b) + ".";
                DsparkBlockW &bw = ds_blks_[b];
                bw.run_wqa_kv = upload_dense_4(448u, kDim, ds_dfmt, 0u, [&](uint32_t c) {
                    auto s = pack_gguf_rows(req_ds(p + "attn_q_a.weight"), c * 320u, 320u, kDim, ds_dfmt, ds_dgsq);
                    auto kv = pack_gguf_rows(req_ds(p + "attn_kv.weight"), c * 128u, 128u, kDim, ds_dfmt, ds_dgsq);
                    s.insert(s.end(), kv.begin(), kv.end());
                    return s;
                });
                bw.run_wqb = upload_dense_4(8192u, kQLora, ds_dfmt, 0u, [&](uint32_t c) {
                    return pack_gguf_rows(req_ds(p + "attn_q_b.weight"), c * 8192u, 8192u, kQLora, ds_dfmt, ds_dgsq);
                });
                bw.run_woa0 = upload_dense_4(1024u, 4096u, ds_dfmt, 0u, [&](uint32_t c) {
                    return pack_gguf_rows(req_ds(p + "attn_output_a.weight"), (2u * c) * 1024u, 1024u, 4096u, ds_dfmt, ds_dgsq);
                });
                bw.run_woa1 = upload_dense_4(1024u, 4096u, ds_dfmt, 0u, [&](uint32_t c) {
                    return pack_gguf_rows(req_ds(p + "attn_output_a.weight"), (2u * c + 1u) * 1024u, 1024u, 4096u, ds_dfmt, ds_dgsq);
                });
                bw.run_wob = upload_dense_4(kDim, 2048u, ds_dfmt, 0u, [&](uint32_t c) {
                    return pack_gguf_kshard(req_ds(p + "attn_output_b.weight"), kDim, 8192u, c * 2048u, 2048u, ds_dfmt, ds_dgsq);
                });
                if (opt_.bh_router) {
                    bw.run_router = upload_dense_4(kDsparkExperts / kChips, kDim, BH_FMT_BFP8, 0u, [&](uint32_t c) {
                        return pack_gguf_rows(req_ds(p + "ffn_gate_inp.weight"), c * (kDsparkExperts / kChips), kDsparkExperts / kChips, kDim, BH_FMT_BFP8, false);
                    });
                }
                bw.run_sh_gu = upload_dense_4(1152u, kDim, ds_dfmt, 0u, [&](uint32_t c) {
                    auto g = pack_gguf_rows(req_ds(p + "ffn_gate_shexp.weight"), c * 576u, 576u, kDim, ds_dfmt, ds_dgsq);
                    auto u = pack_gguf_rows(req_ds(p + "ffn_up_shexp.weight"), c * 576u, 576u, kDim, ds_dfmt, ds_dgsq);
                    g.insert(g.end(), u.begin(), u.end());
                    return g;
                });
                bw.run_sh_dn = upload_dense_4(kDim, 576u, ds_dfmt, 0u, [&](uint32_t c) {
                    return pack_gguf_kshard(req_ds(p + "ffn_down_shexp.weight"), kDim, kMoeInter, c * 576u, 576u, ds_dfmt, ds_dgsq);
                });
            }
        }

        // 4. Initialize 2-tier GDDR6 expert pools + assign HOT / COLD / CPU-Offload tiers by Zipf heat
        uint32_t n_hot = 0, n_cold = 0;
        tp4_.init_expert_pools(total_exp, kMoeInter / kChips, kDim, hot_fmt, cold_fmt, opt_.vram_budget_pct,
                               n_hot, n_cold, false, hot_dn_fmt, cold_dn_fmt);

        exp_hits_.assign(total_exp, 0ull);
        lfu_tracker_ = LfuExpertTracker(total_exp, 0.93f, 32u);
        exp_loc_.assign(total_exp, ExpertSlotLoc{ExpertTier::CpuOffload, 0u});
        std::vector<uint32_t> order(total_exp);
        for (uint32_t i = 0; i < total_exp; ++i) order[i] = i;
        auto scores = load_zipf_scores(total_exp);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
        for (uint32_t rank = 0; rank < total_exp; ++rank) {
            const uint32_t gid = order[rank];
            if (rank < n_hot) exp_loc_[gid] = {ExpertTier::Hot, rank};
            else if (rank < n_hot + n_cold) exp_loc_[gid] = {ExpertTier::Cold, rank - n_hot};
            else exp_loc_[gid] = {ExpertTier::CpuOffload, 0u};
        }

        // 5. Stream-pack (or warm-reload) all resident experts in batches of 32 for fast parallel packing + low RAM
        const size_t hot_gu_b  = 72u * bh_strip_bytes(hot_fmt, kDim);
        const size_t hot_dn_b  = 320u * bh_strip_bytes(hot_dn_fmt, kMoeInter / kChips);
        const size_t cold_gu_b = 72u * bh_strip_bytes(cold_fmt, kDim);
        const size_t cold_dn_b = 320u * bh_strip_bytes(cold_dn_fmt, kMoeInter / kChips);

        const uint32_t n_res = n_hot + n_cold;
        const auto t_exp0 = std::chrono::steady_clock::now();
        constexpr uint32_t kPackBatch = 32u;

        // Pre-fetch DSpark expert tensor pointers
        std::array<const GgufTensor *, kDsparkBlocks> ds_tw1{}, ds_tw3{}, ds_tw2{};
        std::array<size_t, kDsparkBlocks> ds_w13_b{}, ds_w2_b{};
        if (dspark_enabled_) {
            for (uint32_t b = 0; b < kDsparkBlocks; ++b) {
                const std::string p = "blk." + std::to_string(b) + ".";
                ds_tw1[b] = dspark_gguf_->tensor(p + "ffn_gate_exps.weight");
                ds_tw3[b] = dspark_gguf_->tensor(p + "ffn_up_exps.weight");
                ds_tw2[b] = dspark_gguf_->tensor(p + "ffn_down_exps.weight");
                ds_w13_b[b] = size_t(kMoeInter) * ds41_ggml_row_bytes(ds_tw1[b]->type, kDim);
                ds_w2_b[b] = size_t(kDim) * ds41_ggml_row_bytes(ds_tw2[b]->type, kMoeInter);
            }
        }

        if (have_cache) {
            // Fast 4-chip parallel NVMe -> GDDR6 stream reload (~15-25 s!)
            tp4_.pool().run([&](uint32_t c) {
                std::vector<uint8_t> gu_h(hot_gu_b), dn_h(hot_dn_b), gu_c(cold_gu_b), dn_c(cold_dn_b);
                for (uint32_t rank = 0; rank < n_res; ++rank) {
                    const bool is_hot = (rank < n_hot);
                    const uint32_t slot = is_hot ? rank : (rank - n_hot);
                    if (is_hot) {
                        rf[c].read(reinterpret_cast<char *>(gu_h.data()), std::streamsize(hot_gu_b));
                        rf[c].read(reinterpret_cast<char *>(dn_h.data()), std::streamsize(hot_dn_b));
                        tp4_.dev(c).write_expert_slot(tp4_.hot_pool(c), slot, gu_h.data(), dn_h.data());
                    } else {
                        rf[c].read(reinterpret_cast<char *>(gu_c.data()), std::streamsize(cold_gu_b));
                        rf[c].read(reinterpret_cast<char *>(dn_c.data()), std::streamsize(cold_dn_b));
                        tp4_.dev(c).write_expert_slot(tp4_.cold_pool(c), slot, gu_c.data(), dn_c.data());
                    }
                }
            });
            for (uint32_t c = 0; c < kChips; ++c) {
                rf[c].close();
                drop_file_page_cache(cdir + "/chip" + std::to_string(c) + ".bin", false);
            }
            std::fprintf(stderr, "[moduqb2] Warm cache reload of %u experts finished in %.1f s!\n",
                         n_res, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_exp0).count());
        } else {
            struct PackedSlot {
                bool is_hot = false;
                uint32_t slot = 0;
                std::array<std::vector<uint8_t>, kChips> gu, dn;
            };
            std::vector<PackedSlot> batch(kPackBatch);
            for (uint32_t r0 = 0; r0 < n_res; r0 += kPackBatch) {
                const uint32_t bn = std::min(kPackBatch, n_res - r0);
                #pragma omp parallel for schedule(dynamic, 1)
                for (uint32_t bi = 0; bi < bn; ++bi) {
                    const uint32_t rank = r0 + bi;
                    const uint32_t gid = order[rank];
                    const bool is_hot = (rank < n_hot);
                    const uint32_t fmt = is_hot ? hot_fmt : cold_fmt;
                    batch[bi].is_hot = is_hot;
                    batch[bi].slot = is_hot ? rank : (rank - n_hot);
                    const uint8_t *w1 = nullptr, *w3 = nullptr, *w2 = nullptr;
                    uint32_t t1 = 0, t3 = 0, t2 = 0;
                    if (gid < n_main_exp) {
                        const uint32_t l = gid / kExperts, e = gid % kExperts;
                        const LayerW &lw = layers_[l];
                        w1 = reinterpret_cast<const uint8_t *>(lw.t_w1->data) + size_t(e) * lw.w13_exp_bytes;
                        w3 = reinterpret_cast<const uint8_t *>(lw.t_w3->data) + size_t(e) * lw.w13_exp_bytes;
                        w2 = reinterpret_cast<const uint8_t *>(lw.t_w2->data) + size_t(e) * lw.w2_exp_bytes;
                        t1 = lw.t_w1->type; t3 = lw.t_w3->type; t2 = lw.t_w2->type;
                    } else {
                        const uint32_t dg = gid - n_main_exp;
                        const uint32_t b = dg / kDsparkExperts, e = dg % kDsparkExperts;
                        w1 = reinterpret_cast<const uint8_t *>(ds_tw1[b]->data) + size_t(e) * ds_w13_b[b];
                        w3 = reinterpret_cast<const uint8_t *>(ds_tw3[b]->data) + size_t(e) * ds_w13_b[b];
                        w2 = reinterpret_cast<const uint8_t *>(ds_tw2[b]->data) + size_t(e) * ds_w2_b[b];
                        t1 = ds_tw1[b]->type; t3 = ds_tw3[b]->type; t2 = ds_tw2[b]->type;
                    }
                    // Apply Lloyd GSQ-opt on BFP2_b/BFP4_b HOT slots (+0.5..1.2 dB), O(1) analytical Lloyd on TQ1_75 COLD (4x faster pack!)
                    const bool use_gsq = opt_.gsq_opt_exp && (fmt != BH_FMT_TQ1_75);
                    const uint32_t dn_f = is_hot ? hot_dn_fmt : cold_dn_fmt;
                    pack_one_expert_tp4(w1, t1, w3, t3, w2, t2, fmt, use_gsq, batch[bi].gu, batch[bi].dn, dn_f);
                }
                // Upload batch to all 4 chips + write NVMe cache in parallel!
                tp4_.pool().run([&](uint32_t c) {
                    for (uint32_t bi = 0; bi < bn; ++bi) {
                        const auto &ps = batch[bi];
                        if (ps.is_hot) {
                            tp4_.dev(c).write_expert_slot(tp4_.hot_pool(c), ps.slot, ps.gu[c].data(), ps.dn[c].data());
                        } else {
                            tp4_.dev(c).write_expert_slot(tp4_.cold_pool(c), ps.slot, ps.gu[c].data(), ps.dn[c].data());
                        }
                        if (write_cache) {
                            wf[c].write(reinterpret_cast<const char *>(ps.gu[c].data()), std::streamsize(ps.gu[c].size()));
                            wf[c].write(reinterpret_cast<const char *>(ps.dn[c].data()), std::streamsize(ps.dn[c].size()));
                        }
                    }
                });
                if (((r0 + bn) % 1024u) < kPackBatch || r0 + bn == n_res) {
                    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_exp0).count();
                    std::fprintf(stderr, "[moduqb2] Packed & uploaded %u / %u experts (%.1f s, %.0f exp/s)\n",
                                 r0 + bn, n_res, el, (r0 + bn) / std::max(el, 1e-3));
                }
            }
            if (write_cache) {
                for (uint32_t c = 0; c < kChips; ++c) {
                    wf[c].close();
                    // Flush & release 126 GiB cache pages from OS page cache so Engram/DSpark/Embd stay DDR5-hot!
                    drop_file_page_cache(cdir + "/chip" + std::to_string(c) + ".bin", true);
                }
                std::ofstream done_f(cdir + "/DONE");
                done_f << "ok\n";
                std::fprintf(stderr, "[moduqb2] Saved persistent TP=4 cache to %s\n", cdir.c_str());
            }
        }

        // Release 113-132 GiB of raw GGUF expert pages from Linux page cache once 100% of experts live in GDDR6!
        // Leaves >140 GiB of clean DDR5 RAM so the 103 GiB Engram table never suffers SSD page faults.
        if (n_hot + n_cold == total_exp) {
            for (uint32_t l = 0; l < L; ++l) {
                const LayerW &lw = layers_[l];
                for (const auto &sh : shards_) {
                    if (lw.t_w1 && lw.t_w1->data) sh->drop_range(lw.t_w1->data, size_t(kExperts) * lw.w13_exp_bytes);
                    if (lw.t_w3 && lw.t_w3->data) sh->drop_range(lw.t_w3->data, size_t(kExperts) * lw.w13_exp_bytes);
                    if (lw.t_w2 && lw.t_w2->data) sh->drop_range(lw.t_w2->data, size_t(kExperts) * lw.w2_exp_bytes);
                }
            }
            if (dspark_gguf_) {
                for (uint32_t b = 0; b < kDsparkBlocks; ++b) {
                    if (ds_tw1[b] && ds_tw1[b]->data) dspark_gguf_->drop_range(ds_tw1[b]->data, size_t(kDsparkExperts) * ds_w13_b[b]);
                    if (ds_tw3[b] && ds_tw3[b]->data) dspark_gguf_->drop_range(ds_tw3[b]->data, size_t(kDsparkExperts) * ds_w13_b[b]);
                    if (ds_tw2[b] && ds_tw2[b]->data) dspark_gguf_->drop_range(ds_tw2[b]->data, size_t(kDsparkExperts) * ds_w2_b[b]);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Host CPU/RAM AVX-512 Offloaded Cold Expert Execution (via cpu_lane)
    // -------------------------------------------------------------------------
    template <typename GroupVec>
    void run_cpu_offload_batch(uint32_t l, const GroupVec &cpu_off, const float *x_f32, uint32_t T,
                               float lim, float *y_out) {
        const LayerW &lw = layers_[l];
        std::vector<Ds41LaneBatchExpert> batch;
        batch.reserve(cpu_off.size());
        for (const auto &g : cpu_off) {
            Ds41LaneBatchExpert be{};
            be.exp.w1 = reinterpret_cast<const uint8_t *>(lw.t_w1->data) + size_t(g.exp_id) * lw.w13_exp_bytes;
            be.exp.w3 = reinterpret_cast<const uint8_t *>(lw.t_w3->data) + size_t(g.exp_id) * lw.w13_exp_bytes;
            be.exp.w2 = reinterpret_cast<const uint8_t *>(lw.t_w2->data) + size_t(g.exp_id) * lw.w2_exp_bytes;
            be.exp.t13 = lw.t_w1->type;
            be.exp.t2 = lw.t_w2->type;
            be.tok_count = uint32_t(g.toks.size());
            for (size_t i = 0; i < g.toks.size(); ++i) {
                be.tok_idx[i] = g.toks[i];
                be.tok_wt[i] = g.wts[i];
            }
            batch.push_back(be);
        }
        const float *xs[8]{};
        float *ys[8]{};
        for (uint32_t t = 0; t < T; ++t) {
            xs[t] = x_f32 + size_t(t) * kDim;
            ys[t] = y_out + size_t(t) * kDim;
        }
        ds41_lane_layer_batch(lane_pool_, batch.data(), uint32_t(batch.size()), xs, T, lim, ys);
    }

    template <typename GroupVec>
    void run_cpu_offload_prefill(uint32_t l, const GroupVec &cpu_off, const float *x_f32, uint32_t T,
                                 float lim, float *y_out) {
        const LayerW &lw = layers_[l];
        for (const auto &g : cpu_off) {
            Ds41LaneExpert le{};
            le.w1 = reinterpret_cast<const uint8_t *>(lw.t_w1->data) + size_t(g.exp_id) * lw.w13_exp_bytes;
            le.w3 = reinterpret_cast<const uint8_t *>(lw.t_w3->data) + size_t(g.exp_id) * lw.w13_exp_bytes;
            le.w2 = reinterpret_cast<const uint8_t *>(lw.t_w2->data) + size_t(g.exp_id) * lw.w2_exp_bytes;
            le.t13 = lw.t_w1->type;
            le.t2 = lw.t_w2->type;
            for (size_t off = 0; off < g.toks.size(); off += 8u) {
                const uint32_t cnt = uint32_t(std::min<size_t>(8u, g.toks.size() - off));
                Ds41LaneBatchExpert be{};
                be.exp = le;
                be.tok_count = cnt;
                const float *xs[8]{};
                float *ys[8]{};
                for (uint32_t i = 0; i < cnt; ++i) {
                    const uint32_t tok = g.toks[off + i];
                    be.tok_idx[i] = i;
                    be.tok_wt[i] = g.wts[off + i];
                    xs[i] = x_f32 + size_t(tok) * kDim;
                    ys[i] = y_out + size_t(tok) * kDim;
                }
                ds41_lane_layer_batch(lane_pool_, &be, 1u, xs, cnt, lim, ys);
            }
        }
    }

    std::atomic<bool> engram_warm_done_{false};
    std::atomic<bool> stop_engram_warm_{false};
    std::thread engram_warm_thread_;

    void start_async_engram_warm() {
        const GgufTensor *comb = find_engram_tensor("per_layer_token_embd.weight");
        if (!comb || !comb->data) { engram_warm_done_.store(true); return; }
        stop_engram_warm_.store(false);
        engram_warm_thread_ = std::thread([this, comb]() {
            size_t total_rows = 1;
            for (size_t i = 1; i < comb->shape.size(); ++i) total_rows *= size_t(comb->shape[i]);
            const size_t nbytes = total_rows * ds41_ggml_row_bytes(comb->type, kEngramDim);
            const auto tw0 = std::chrono::steady_clock::now();
            const auto *base = reinterpret_cast<const uint8_t *>(comb->data);
            uint64_t sink = 0;
            constexpr size_t kStep = 16ull << 20;
            for (size_t off = 0; off < nbytes && !stop_engram_warm_.load(std::memory_order_relaxed); off += kStep) {
                const size_t end = std::min(nbytes, off + kStep);
                for (size_t p = off; p < end; p += 4096u) sink ^= base[p];
            }
            volatile uint64_t keep = sink;
            (void)keep;
            if (!stop_engram_warm_.load(std::memory_order_relaxed)) {
                std::fprintf(stderr, "[moduqb2] Background-warmed Engram (%.1f GiB) into Host DDR5 in %.1f s\n",
                             double(nbytes) / (1024.0 * 1024.0 * 1024.0),
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count());
            }
            engram_warm_done_.store(true, std::memory_order_release);
        });
    }

    // Pre-fault token_embd.weight (~455 MiB) so main trunk + DSpark anchor lookup never hits NVMe page faults!
    void warm_embd_ram() {
        if (!embd_ || !embd_->data) return;
        const size_t nbytes = size_t(kVocab) * embd_rb_;
        const auto *base = reinterpret_cast<const uint8_t *>(embd_->data);
        uint64_t sink = 0;
        for (size_t p = 0; p < nbytes; p += 4096u) sink ^= base[p];
        volatile uint64_t keep = sink;
        (void)keep;
    }

    // -------------------------------------------------------------------------
    // Host RAM 1M KV Cache Allocation (Lazy Growth -> 0 GDDR6!)
    // -------------------------------------------------------------------------
    void warm_engram_ram() {
        const GgufTensor *comb = find_engram_tensor("per_layer_token_embd.weight");
        if (!comb || !comb->data) return;
        size_t total_rows = 1;
        for (size_t i = 1; i < comb->shape.size(); ++i) total_rows *= size_t(comb->shape[i]);
        const size_t nbytes = total_rows * ds41_ggml_row_bytes(comb->type, kEngramDim);
        const auto tw0 = std::chrono::steady_clock::now();
        const auto *base = reinterpret_cast<const uint8_t *>(comb->data);
        // Parallel stride-4096 read pulls the 103 GiB Engram table into DDR5 page cache once (~15 s cold, ~0.5 s warm!)
        uint64_t sink = 0;
        constexpr size_t kChunk = 64ull << 20;
        const size_t nchunks = (nbytes + kChunk - 1u) / kChunk;
        #pragma omp parallel for schedule(dynamic, 1) reduction(^:sink)
        for (size_t ci = 0; ci < nchunks; ++ci) {
            const size_t off0 = ci * kChunk;
            const size_t off1 = std::min(nbytes, off0 + kChunk);
            uint64_t acc = 0;
            for (size_t p = off0; p < off1; p += 4096u) acc ^= base[p];
            sink ^= acc;
        }
        volatile uint64_t keep = sink;
        (void)keep;
        std::fprintf(stderr, "[moduqb2] Warmed Engram table (%.1f GiB) into Host DDR5 RAM in %.1f s\n",
                     double(nbytes) / (1024.0 * 1024.0 * 1024.0),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count());
    }

    void alloc_kv_state() {
        const uint32_t L = opt_.n_layers;
        win_ring_.resize(L);
        ring_bak_.resize(L);
        ckv_.resize(L);
        ik_.resize(L);
        ckv_fp4_.resize(L);
        ik_fp4p_.resize(L);
        tasq_idx_.resize(L);
        ckv_len_.assign(L, 0u);
        ik_len_.assign(L, 0u);
        cmp_state_.resize(L);
        cmp_bak_init_.resize(L);
        cmp_snap_.resize(L);
        for (uint32_t l = 0; l < L; ++l) {
            win_ring_[l].fill(0u);
            cmp_state_[l].fill(0.0f);
            if (is_kv_src_[l]) ensure_ckv_cap(l, 4096u);
            if (opt_.tasq_idx && opt_.kv_fp4 && is_kv_src_[l] && is_ix_src_[l]) {
                tasq_idx_[l] = std::make_unique<TasqLive128Indexer>();
            }
        }
        for (uint32_t b = 0; b < kDsparkBlocks; ++b) dspark_ring_[b].fill(0u);
    }

    void ensure_ckv_cap(uint32_t l, uint32_t need_rows) {
        if (opt_.kv_fp4) {
            const uint32_t cur = uint32_t(ckv_fp4_[l].size() / kKvFp4RowBytes);
            if (cur >= need_rows) return;
            uint32_t nxt = std::max(cur * 2u, 4096u);
            while (nxt < need_rows) nxt *= 2u;
            ckv_fp4_[l].resize(size_t(nxt) * kKvFp4RowBytes, 0u);
            if (ckv_fp4_[l].size() >= (2ull << 20)) {
                ::madvise(ckv_fp4_[l].data(), ckv_fp4_[l].size(), MADV_HUGEPAGE);
            }
            if (is_ix_src_[l]) {
                ik_fp4p_[l].resize(size_t(nxt) * kKvFp4pRowBytes, 0u);
                if (ik_fp4p_[l].size() >= (2ull << 20)) {
                    ::madvise(ik_fp4p_[l].data(), ik_fp4p_[l].size(), MADV_HUGEPAGE);
                }
            }
            return;
        }
        const uint32_t cur = uint32_t(ckv_[l].size() / kHeadDim);
        if (cur >= need_rows) return;
        uint32_t nxt = std::max(cur * 2u, 4096u);
        while (nxt < need_rows) nxt *= 2u;
        ckv_[l].resize(size_t(nxt) * kHeadDim, 0u);
        if (ckv_[l].size() * 2u >= (2ull << 20)) {
            ::madvise(ckv_[l].data(), ckv_[l].size() * 2u, MADV_HUGEPAGE);
        }
        if (is_ix_src_[l]) {
            ik_[l].resize(size_t(nxt) * kIdxDim, 0u);
            if (ik_[l].size() * 2u >= (2ull << 20)) {
                ::madvise(ik_[l].data(), ik_[l].size() * 2u, MADV_HUGEPAGE);
            }
        }
    }

    struct ForwardScratch {
        uint32_t cap_T = 0;
        std::vector<float> H, pre, x_f32, y_f32, wa_out, router_logits, ekv;
        std::array<std::vector<uint16_t>, 2> eng_in_bf16;
        std::vector<MhcParams> mhc_p, mhc_prev;
        std::vector<uint16_t> x_bf16, q_norm_bf16, q_64h_bf16, o_64h_bf16, chunk_kv_bf16;
        std::array<uint16_t, kWindow * kHeadDim> pre_win_bf16{};
        std::vector<const uint16_t *> wptrs_buf;
        std::vector<uint32_t> nwin_buf, cur_sel, cur_nsel, cur_cand, cur_ncand;
        std::vector<const float *> cs_plain, cs_yarn, cs_yarn_prev;

        void ensure(uint32_t T) {
            if (T <= cap_T) return;
            cap_T = T;
            H.resize(size_t(T) * kHc * kDim);
            pre.resize(size_t(T) * kHc);
            for (uint32_t k = 0; k < 2u; ++k) eng_in_bf16[k].resize(size_t(T) * kEngramIn);
            ekv.resize(size_t(T) * kEngramOut);
            mhc_p.resize(T);
            mhc_prev.resize(T);
            x_bf16.resize(size_t(T) * kDim);
            x_f32.resize(size_t(T) * kDim);
            y_f32.resize(size_t(T) * kDim);
            wa_out.resize(size_t(T) * kChips * 704u);
            q_norm_bf16.resize(size_t(T) * kQLora);
            q_64h_bf16.resize(size_t(T) * kHeads * kHeadDim);
            o_64h_bf16.resize(size_t(T) * kHeads * kHeadDim);
            chunk_kv_bf16.resize(size_t(T) * kHeadDim);
            router_logits.resize(size_t(T) * kExperts);
            wptrs_buf.resize(size_t(T) * kWindow, nullptr);
            nwin_buf.resize(T, 0u);
            cur_sel.resize(size_t(T) * kIdxTopK, 0u);
            cur_nsel.resize(T, 0u);
            cur_cand.resize(size_t(T) * kCandBlocks, 0u);
            cur_ncand.resize(T, 0u);
            cs_plain.resize(T);
            cs_yarn.resize(T);
            cs_yarn_prev.resize(T);
        }
    };

    struct DsparkScratch {
        uint32_t cap_seed = 0, cap_T = 0, cap_ntot = 0;
        std::vector<uint16_t> seed_in, seed_enc;
        std::vector<float> seed_proj, seed_wa;
        std::vector<float> H, pre, x_f32, y_f32, rtr_lg, wa_out, xh;
        std::vector<MhcParams> mhc_p, mhc_prev;
        std::vector<uint16_t> x_bf16, q_norm_bf16, q_64h_bf16, o_64h_bf16, cur_kv;
        std::vector<const uint16_t *> wptrs;
        std::vector<uint32_t> nwin;
        std::vector<const float *> cs_tok;

        void ensure_seed(uint32_t na) {
            if (na <= cap_seed) return;
            cap_seed = na;
            seed_in.resize(size_t(na) * 3u * kDim);
            seed_proj.resize(size_t(na) * kDim);
            seed_enc.resize(size_t(na) * kDim);
            seed_wa.resize(size_t(na) * kChips * 448u);
        }
        void ensure_draft(uint32_t T, uint32_t ntot) {
            if (T > cap_T) {
                cap_T = T;
                H.resize(size_t(T) * kHc * kDim);
                pre.resize(size_t(T) * kHc);
                mhc_p.resize(T);
                mhc_prev.resize(T);
                x_bf16.resize(size_t(T) * kDim);
                x_f32.resize(size_t(T) * kDim);
                y_f32.resize(size_t(T) * kDim);
                q_norm_bf16.resize(size_t(T) * kQLora);
                q_64h_bf16.resize(size_t(T) * kHeads * kHeadDim);
                o_64h_bf16.resize(size_t(T) * kHeads * kHeadDim);
                cur_kv.resize(size_t(T) * kHeadDim);
                rtr_lg.resize(size_t(T) * kDsparkExperts);
                wa_out.resize(size_t(T) * kChips * 448u);
                xh.resize(size_t(T) * kDim);
                nwin.resize(T);
                cs_tok.resize(T);
            }
            if (size_t(T) * ntot > cap_ntot) {
                cap_ntot = size_t(T) * ntot;
                wptrs.resize(cap_ntot);
            }
        }
    };

    EngineOptions opt_;
    ForwardScratch fwd_sc_;
    DsparkScratch ds_sc_;
    moduqb2::ModelSpec model_spec_ = moduqb2::make_ds41_spec();
    moduqb2::QuantPlan quant_plan_{};
    moduqb2::SlotAliasMap kv_alias_map_{};
    moduqb2::SpecConfig spec_cfg_{};
    std::string pack_tag_;
    Tp4Accel tp4_;
    Ds41LanePool *lane_pool_ = nullptr;
    RopeCache1M rope_;
    std::unique_ptr<Sampler> sampler_;
    StageProfile prof_;

    std::vector<std::unique_ptr<GgufFile>> shards_;
    std::unique_ptr<GgufFile> engram_gguf_, dspark_gguf_;
    const GgufFile *meta_ = nullptr;
    std::unordered_map<std::string, const GgufTensor *> tmap_gguf_;

    // Metadata
    std::vector<int32_t> ratios_, kv_src_, ix_src_;
    std::vector<float> clamp_, clamp_sh_;
    int32_t cand_src_ = -1;
    uint32_t engram_layers_[2] = {1u, 14u};
    float eps_ = 1e-6f, hc_eps_ = 1e-6f;
    uint32_t hc_iters_ = 20u, ngram_ = 4u, eheads_ = 8u, pad_id_ = 0u, eos_ = 1u;
    double theta_ = 10000.0, cmp_theta_ = 1000000.0, factor_ = 32.0, beta_fast_ = 32.0, beta_slow_ = 1.0, orig_ctx_ = 4096.0;
    std::vector<int64_t> tmap_, mult_, primes_, offs_;
    const GgufTensor *embd_ = nullptr;
    size_t embd_rb_ = 0;
    const uint8_t *etab_data_[2] = {nullptr, nullptr};
    uint32_t etab_type_[2] = {0u, 0u};
    size_t etab_rb_[2] = {0u, 0u};

    // Model weights
    std::vector<LayerW> layers_;
    std::vector<bool> is_kv_src_, is_ix_src_;
    uint32_t eng_wkv_run_[2] = {0u, 0u};
    std::vector<float> eng_qk_[2];
    uint32_t run_lm_head_ = 0u, run_draft_head_ = 0u;
    std::vector<float> out_norm_w_;
    std::vector<ExpertSlotLoc> exp_loc_;
    std::vector<uint64_t> exp_hits_;

    // DSpark state
    bool dspark_enabled_ = false;
    uint32_t dspark_block_ = 5u, dspark_noise_tok_ = 128003u, dspark_hc_iters_ = 20u;
    float dspark_eps_ = 1e-6f, dspark_hc_eps_ = 1e-6f;
    uint32_t ds_run_fc_ = 0u, ds_run_mk_w2_ = 0u;
    std::vector<float> ds_noise_emb_, ds_enc_norm_, ds_out_norm_, ds_conf_proj_;
    std::vector<uint16_t> ds_mk_w1_bf16_;
    std::array<DsparkBlockW, kDsparkBlocks> ds_blks_;

    // Host RAM KV cache (M2 kKvFp4 288 B/r + kKvFp4p 80 B/r or legacy BF16) + 3-Tier PrefixStore + ThermalPacer
    uint32_t seq_len_ = 0u, dspark_seeded_len_ = 0u;
    uint32_t last_kv_src_layer_ = 20u;
    uint64_t kv_epoch_ = 1ull;
    uint64_t model_fp_ = 0ull;
    std::vector<int32_t> active_tokens_;
    std::vector<std::array<uint16_t, kWindow * kHeadDim>> win_ring_;
    std::vector<std::vector<uint16_t>> ring_bak_;
    std::vector<std::vector<uint16_t>> ckv_, ik_;
    std::vector<std::vector<uint8_t>> ckv_fp4_, ik_fp4p_;
    std::vector<std::unique_ptr<TasqLive128Indexer>> tasq_idx_;
    std::vector<uint32_t> ckv_len_, ik_len_;
    std::vector<std::array<float, 4u * kHeadDim>> cmp_state_, cmp_bak_init_;
    std::vector<std::vector<std::array<float, 4u * kHeadDim>>> cmp_snap_;
    uint32_t bak_p0_ = 0u, bak_T_ = 0u;
    std::array<std::array<uint16_t, kWindow * kHeadDim>, kDsparkBlocks> dspark_ring_;
    std::vector<PrefixSnapshot> prefix_pool_;
    std::unique_ptr<PrefixStore> prefix_store_;
    LfuExpertTracker lfu_tracker_;
    StreamPlanner stream_planner_;
    ThermalPacer thermal_pacer_;

    // Multi-sequence continuous batching slot pool (B = 1..16 independent KV caches)
    struct MultiSeqSlot {
        bool active = false;
        uint32_t seq_len = 0u;
        std::vector<int32_t> tokens;
        std::vector<std::array<uint16_t, kWindow * kHeadDim>> win_ring;
        std::vector<std::array<float, 4u * kHeadDim>> cmp_state;
        std::vector<std::vector<uint8_t>> ckv_fp4, ik_fp4p;
        std::vector<std::unique_ptr<TasqLive128Indexer>> tasq_idx;
        std::vector<std::vector<uint16_t>> ckv, ik;
        std::vector<uint32_t> ckv_len, ik_len;
        std::vector<std::array<uint16_t, kWindow * kHeadDim>> dspark_ring;
        uint32_t dspark_seeded_len = 0u;
        std::vector<std::vector<uint16_t>> ring_bak;
        std::vector<std::array<float, 4u * kHeadDim>> cmp_bak_init;
        std::vector<std::vector<std::array<float, 4u * kHeadDim>>> cmp_snap;
    };
    std::array<MultiSeqSlot, kMaxBatchSlots> slots_{};

    void ensure_slot_ckv_cap(MultiSeqSlot &s, uint32_t l, uint32_t need_rows) {
        if (opt_.kv_fp4) {
            const uint32_t cur = uint32_t(s.ckv_fp4[l].size() / kKvFp4RowBytes);
            if (cur >= need_rows) return;
            uint32_t nxt = std::max(cur * 2u, 4096u);
            while (nxt < need_rows) nxt *= 2u;
            s.ckv_fp4[l].resize(size_t(nxt) * kKvFp4RowBytes, 0u);
            if (is_ix_src_[l]) s.ik_fp4p[l].resize(size_t(nxt) * kKvFp4pRowBytes, 0u);
        } else {
            const uint32_t cur = uint32_t(s.ckv[l].size() / kHeadDim);
            if (cur >= need_rows) return;
            uint32_t nxt = std::max(cur * 2u, 4096u);
            while (nxt < need_rows) nxt *= 2u;
            s.ckv[l].resize(size_t(nxt) * kHeadDim, 0u);
            if (is_ix_src_[l]) s.ik[l].resize(size_t(nxt) * kIdxDim, 0u);
        }
    }

    void swap_slot_with_active(MultiSeqSlot &s) {
        std::swap(win_ring_, s.win_ring);
        std::swap(cmp_state_, s.cmp_state);
        std::swap(ckv_fp4_, s.ckv_fp4);
        std::swap(ik_fp4p_, s.ik_fp4p);
        std::swap(tasq_idx_, s.tasq_idx);
        std::swap(ckv_, s.ckv);
        std::swap(ik_, s.ik);
        std::swap(ckv_len_, s.ckv_len);
        std::swap(ik_len_, s.ik_len);
        std::swap(active_tokens_, s.tokens);
        std::swap(seq_len_, s.seq_len);
        if (s.dspark_ring.size() == kDsparkBlocks) {
            for (uint32_t b = 0u; b < kDsparkBlocks; ++b) std::swap(dspark_ring_[b], s.dspark_ring[b]);
        }
        std::swap(dspark_seeded_len_, s.dspark_seeded_len);
        ++kv_epoch_;
    }
};

} // namespace moduqb2
