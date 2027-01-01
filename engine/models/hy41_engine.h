// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Full E2E Engine for Hy4.1-Flash (220B backbone + 63.4B DDR5 Engram, 42L):
//   - 4-stream iHC (identity cross-stream comb, pre/post/head gated reductions)
//   - 4-layer Lazy-Read DDR5 Engram (layers 1, 11, 21, 31: ngram=3, 8H/ngram, d=96, HY_V4_FLASH_ENGRAM_EPS,
//     lookup RMSNorm, engram_kv+b, copysign(sqrt(max(|dot|,1e-6)),dot) gate, pre_gamma, additive hc_scale)
//   - 12 DSA Sparse Gated-MLA (32H, kpool=4 compressed Lightning Indexer top-2048, freq_base=1e7) +
//     30 SWA Gated-MLA (64H, window=512, freq_base_swa=1e4) with absorbed wk_b/wv_b, attn_sinks, sigmoid gate, sandwich norms
//   - Layer 0 Dense SwiGLU (13824) + Layers 1..41 Latent-1536 512E top-16 + 1 Shared SwiGLU-clamp(10.0) MoE
//     100% GDDR6-resident on 4x Blackhole P300c (all 20,992 experts fit in pure BFP4_b or BFP2_b!)
//   - Native B = 1..16 Multi-Sequence Continuous Batching + streaming generate()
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
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace moduqb2 {

struct Hy41Options {
    std::string pack_path;       // GGUF file path OR directory containing Hy4.1-flash-*.gguf + optional Engram GGUF
    std::string cache_dir;       // Optional persistent NVMe TP=4 weight cache dir
    uint32_t dense_fmt = BH_FMT_BFP8;
    uint32_t exp_fmt   = BH_FMT_BFP4; // All 20,992 experts fit in 19.5 GiB/ch BFP4_b (or 10.8 GiB/ch BFP2_b)!
    bool     gsq_opt   = false;
    uint32_t max_ctx   = 32768u;
    bool     profile   = false;
};

class Hy41Tp4Engine {
public:
    static constexpr uint32_t kMaxLayers     = 64u;
    static constexpr uint32_t kDim           = 3072u;
    static constexpr uint32_t kHc            = 4u;
    static constexpr uint32_t kQLora         = 1024u;
    static constexpr uint32_t kKvLora        = 512u;
    static constexpr uint32_t kHeadK         = 256u;
    static constexpr uint32_t kHeadV         = 256u;
    static constexpr uint32_t kRopeDim       = 64u;
    static constexpr uint32_t kHeadNope      = kHeadK - kRopeDim; // 192
    static constexpr uint32_t kKvTotal       = kKvLora + kRopeDim; // 576
    static constexpr uint32_t kDenseInter    = 13824u;
    static constexpr uint32_t kExperts       = 512u;
    static constexpr uint32_t kTopK          = 16u;
    static constexpr uint32_t kMoeLatent     = 1536u;
    static constexpr uint32_t kExpInter      = 1536u;
    static constexpr uint32_t kExpInterChip  = kExpInter / kChips; // 384
    static constexpr uint32_t kIdxHeads      = 16u;
    static constexpr uint32_t kIdxDim        = 128u;
    static constexpr uint32_t kIdxNope       = kIdxDim - kRopeDim; // 64
    static constexpr uint32_t kIdxKpool      = 4u;
    static constexpr uint32_t kIdxTopK       = 2048u;
    static constexpr uint32_t kSwaWin        = 512u;
    static constexpr uint32_t kEngramNgram   = 3u;
    static constexpr uint32_t kEngramHpn     = 8u;
    static constexpr uint32_t kEngramCols    = 16u; // (3 - 1) * 8
    static constexpr uint32_t kEngramHdim    = 96u;
    static constexpr uint32_t kEngramIn      = kEngramCols * kEngramHdim; // 1536
    static constexpr float    kEngramEps     = 1.1920929e-07f; // fp32 machine epsilon per hy-v4-flash.cpp!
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
        double cpu_attn_ms = 0.0, cpu_misc_ms = 0.0, engram_ms = 0.0, total_ms = 0.0;
        uint32_t rounds = 0u, tokens = 0u;
        void reset() { *this = ProfileStats{}; }
        void print(const char *tag) const {
            if (!rounds) return;
            const double inv = 1.0 / double(rounds);
            const double tps = total_ms > 0.0 ? (1000.0 * double(tokens) / total_ms) : 0.0;
            std::fprintf(stderr,
                         "[hy41-prof] %s: rnd=%u tok=%u | total=%.2f ms/rnd (%.1f tok/s) | "
                         "bh_dense=%.2f bh_moe=%.2f bh_head=%.2f cpu_attn=%.2f cpu_misc=%.2f engram=%.2f ms/rnd\n",
                         tag, rounds, tokens, total_ms * inv, tps,
                         bh_dense_ms * inv, bh_moe_ms * inv, bh_head_ms * inv,
                         cpu_attn_ms * inv, cpu_misc_ms * inv, engram_ms * inv);
        }
    };

    Hy41Tp4Engine() = default;
    ~Hy41Tp4Engine() { close(); }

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
                    lo.find("engram") == std::string::npos &&
                    lo.find("dfly") == std::string::npos &&
                    lo.find("mmproj") == std::string::npos) {
                    cand.push_back(e.path().string());
                }
            }
            std::sort(cand.begin(), cand.end());
            if (!cand.empty()) return cand[0];
        }
        throw std::runtime_error("Hy41Tp4Engine: no model GGUF found at " + path);
    }

    // -------------------------------------------------------------------------
    // Public Pure-Math Primitives (also directly unit-tested by test_hy41_math.cpp)
    // -------------------------------------------------------------------------
    // Exact hy-v4-flash.cpp:595-631 build_hc_pre (identity comb iHC)
    static void ihc_pre_f32(const float *H_4xD, const float *hc_fn_8x4D,
                            const float *hc_scale_2, const float *hc_base_8,
                            uint32_t D, float rms_eps, float hc_eps, float hc_mag,
                            float *cur_out_D, float *post_out_4) {
        const uint32_t flat_n = kHc * D;
        const float ss = dot_f32_avx512(H_4xD, H_4xD, flat_n);
        const float inv_rms = 1.0f / std::sqrt(ss / float(flat_n) + rms_eps);
        float mixes[2u * kHc];
        for (uint32_t r = 0u; r < 2u * kHc; ++r) {
            mixes[r] = dot_f32_avx512(hc_fn_8x4D + size_t(r) * flat_n, H_4xD, flat_n) * inv_rms;
        }
        float pre[kHc];
        for (uint32_t i = 0u; i < kHc; ++i) {
            const float p_in = mixes[i] * hc_scale_2[0] + hc_base_8[i];
            pre[i] = 1.0f / (1.0f + std::exp(-p_in)) + hc_eps;
            const float q_in = mixes[kHc + i] * hc_scale_2[1] + hc_base_8[kHc + i];
            post_out_4[i] = (1.0f / (1.0f + std::exp(-q_in))) * hc_mag + hc_eps;
        }
        std::memset(cur_out_D, 0, size_t(D) * sizeof(float));
        for (uint32_t i = 0u; i < kHc; ++i) {
            const float wi = pre[i];
            const float *hi = H_4xD + size_t(i) * D;
            for (uint32_t d = 0u; d < D; ++d) cur_out_D[d] += wi * hi[d];
        }
    }

    // Exact hy-v4-flash.cpp:633-660 build_hc_post (identity cross-stream comb: H_i += post_i * y)
    static void ihc_post_f32(float *H_4xD, const float *y_D, const float *post_4, uint32_t D) {
        for (uint32_t i = 0u; i < kHc; ++i) {
            const float pi = post_4[i];
            float *hi = H_4xD + size_t(i) * D;
            for (uint32_t d = 0u; d < D; ++d) hi[d] += pi * y_D[d];
        }
    }

    // Exact hy-v4-flash.cpp:662-683 build_hc_head
    static void ihc_head_f32(const float *H_4xD, const float *hc_fn_4x4D,
                             const float *hc_scale_1, const float *hc_base_4,
                             uint32_t D, float rms_eps, float hc_eps, float *cur_out_D) {
        const uint32_t flat_n = kHc * D;
        const float ss = dot_f32_avx512(H_4xD, H_4xD, flat_n);
        const float inv_rms = 1.0f / std::sqrt(ss / float(flat_n) + rms_eps);
        std::memset(cur_out_D, 0, size_t(D) * sizeof(float));
        for (uint32_t i = 0u; i < kHc; ++i) {
            const float m = dot_f32_avx512(hc_fn_4x4D + size_t(i) * flat_n, H_4xD, flat_n) * inv_rms;
            const float pre_i = 1.0f / (1.0f + std::exp(-(m * hc_scale_1[0] + hc_base_4[i]))) + hc_eps;
            const float *hi = H_4xD + size_t(i) * D;
            for (uint32_t d = 0u; d < D; ++d) cur_out_D[d] += pre_i * hi[d];
        }
    }

    // Exact hy-v4-flash.cpp:351-392 Engram rolling XOR hash for 1 token at `pos` in `tokens`
    static void engram_hash_one(uint32_t mod_idx, const std::vector<int32_t> &tokens, uint32_t pos,
                                const std::vector<int32_t> &tok_map, uint32_t pad_id,
                                const std::vector<uint64_t> &mults,
                                const std::vector<uint32_t> &primes,
                                const std::vector<uint32_t> &offs,
                                int32_t *out_ids_16, float *out_valid_16) {
        const uint64_t *m = mults.data() + size_t(mod_idx) * kEngramNgram;
        const uint32_t *p = primes.data() + size_t(mod_idx) * kEngramCols;
        const uint32_t *o = offs.data() + size_t(mod_idx) * kEngramCols;
        const int64_t pad_c = (pad_id < tok_map.size()) ? int64_t(tok_map[pad_id]) : 0ll;
        auto cid = [&](int32_t t) -> int64_t {
            return (t < 0 || size_t(t) >= tok_map.size()) ? -1ll : int64_t(tok_map[size_t(t)]);
        };
        const int64_t c0 = (pos < tokens.size()) ? cid(tokens[pos]) : -1ll;
        const bool dead = (c0 == -1ll);
        uint64_t tks[kEngramNgram];
        tks[0] = uint64_t(dead ? pad_c : c0);
        for (uint32_t s = 1u; s < kEngramNgram; ++s) {
            int64_t cs = (pos >= s && (pos - s) < tokens.size()) ? cid(tokens[pos - s]) : -1ll;
            tks[s] = uint64_t(cs == -1ll ? pad_c : cs);
        }
        uint64_t rolling = tks[0] * m[0];
        for (uint32_t ng = 1u; ng < kEngramNgram; ++ng) {
            rolling ^= tks[ng] * m[ng];
            for (uint32_t h = 0u; h < kEngramHpn; ++h) {
                const uint32_t col = (ng - 1u) * kEngramHpn + h;
                out_ids_16[col] = int32_t(rolling % uint64_t(p[col]) + uint64_t(o[col]));
                out_valid_16[col] = dead ? 0.0f : 1.0f;
            }
        }
    }

    // Exact hy-v4-flash.cpp:509-566 Engram gate + delta add given projected kv[(hc+1)*D] (already includes engram_kv_b)
    static void engram_apply_kv_f32(float *H_4xD, const float *kv_5xD, const float *engram_gate_4xD,
                                    const float *pre_gamma_D, const float *hc_scale_4xD,
                                    bool any_valid, uint32_t D) {
        if (!any_valid) return;
        const float *val = kv_5xD + size_t(kHc) * D;
        const float ss_v = dot_f32_avx512(val, val, D);
        const float inv_v = 1.0f / std::sqrt(ss_v / float(D) + kEngramEps);
        std::vector<float> sig(D);
        for (uint32_t d = 0u; d < D; ++d) sig[d] = (val[d] * inv_v) * pre_gamma_D[d];

        const float inv_sqrt_d = 1.0f / std::sqrt(float(D));
        for (uint32_t i = 0u; i < kHc; ++i) {
            float *hi = H_4xD + size_t(i) * D;
            const float *ki = kv_5xD + size_t(i) * D;
            const float *gi = engram_gate_4xD + size_t(i) * D;
            const float *si = hc_scale_4xD + size_t(i) * D;
            const float inv_x = 1.0f / std::sqrt(dot_f32_avx512(hi, hi, D) / float(D) + kEngramEps);
            const float inv_k = 1.0f / std::sqrt(dot_f32_avx512(ki, ki, D) / float(D) + kEngramEps);
            float dot_val = 0.0f;
            for (uint32_t d = 0u; d < D; ++d) dot_val += (hi[d] * inv_x) * (ki[d] * inv_k) * gi[d];
            dot_val *= inv_sqrt_d;
            const float mag = std::sqrt(std::max(std::fabs(dot_val), 1e-6f));
            const float sgn = (dot_val < 0.0f) ? -1.0f : 1.0f; // copysign(mag, dot): sign(0) = +1
            const float gate_i = 1.0f / (1.0f + std::exp(-(mag * sgn)));
            for (uint32_t d = 0u; d < D; ++d) {
                hi[d] += sig[d] * (gate_i + si[d]);
            }
        }
    }

    // Exact hy-v4-flash.cpp:800-826 kpool=4 compressed indexer pool aggregation for 1 pool of `kpool` members
    static void kpool_compress_one(const float *pv_kpool_x_d, const float *pg_kpool_x_d,
                                   const float *ape_kpool_x_d, const float *comp_norm_d,
                                   uint32_t kpool, uint32_t n_idx, float rms_eps, float *pooled_out_d) {
        for (uint32_t c = 0u; c < n_idx; ++c) {
            float lg[8];
            float mx = -1e30f;
            for (uint32_t m = 0u; m < kpool; ++m) {
                lg[m] = pg_kpool_x_d[size_t(m) * n_idx + c] + ape_kpool_x_d[size_t(m) * n_idx + c];
                if (lg[m] > mx) mx = lg[m];
            }
            float sum = 0.0f;
            for (uint32_t m = 0u; m < kpool; ++m) { lg[m] = std::exp(lg[m] - mx); sum += lg[m]; }
            const float inv = 1.0f / sum;
            float acc = 0.0f;
            for (uint32_t m = 0u; m < kpool; ++m) acc += (lg[m] * inv) * pv_kpool_x_d[size_t(m) * n_idx + c];
            pooled_out_d[c] = acc;
        }
        rms_norm_f32_avx512(pooled_out_d, comp_norm_d, pooled_out_d, n_idx, rms_eps);
    }

    // Interleaved RoPE on last `n_rot` elements of vector `v` of length `dim`
    static void rope_tail_interleaved(float *v, uint32_t dim, uint32_t n_rot, uint32_t pos, double freq_base) {
        float *t = v + (dim - n_rot);
        for (uint32_t i = 0u; i < n_rot / 2u; ++i) {
            const double inv_f = std::pow(freq_base, -2.0 * double(i) / double(n_rot));
            const double ang = double(pos) * inv_f;
            const float c = float(std::cos(ang)), s = float(std::sin(ang));
            const float a = t[2u * i], b = t[2u * i + 1u];
            t[2u * i]      = a * c - b * s;
            t[2u * i + 1u] = a * s + b * c;
        }
    }

    void open(const uint8_t *fw_bytes, size_t fw_size, const Hy41Options &opt) {
        const auto t0 = std::chrono::steady_clock::now();
        opt_ = opt;
        if (omp_get_max_threads() > 8) omp_set_num_threads(8);

        const std::string gguf_path = resolve_gguf_path(opt_.pack_path);
        gguf_ = std::make_unique<GgufFile>(gguf_path.c_str());
        const std::string arch(gguf_->string("general.architecture"));
        if (arch != "hy_v4_flash") {
            throw std::runtime_error("Hy41Tp4Engine: expected hy_v4_flash GGUF, got " + arch);
        }

        n_layers_       = uint32_t(gguf_->integer("hy_v4_flash.block_count"));
        vocab_          = uint32_t(gguf_->integer("hy_v4_flash.vocab_size"));
        eos_            = uint32_t(gguf_->integer("tokenizer.ggml.eos_token_id"));
        n_dense_lead_   = uint32_t(gguf_->integer("hy_v4_flash.leading_dense_block_count"));
        rms_eps_        = float(gguf_->number("hy_v4_flash.attention.layer_norm_rms_epsilon"));
        hc_eps_         = float(gguf_->number("hy_v4_flash.hyper_connection.epsilon"));
        hc_mag_         = float(gguf_->number("hy_v4_flash.hyper_connection.magnitude"));
        route_scale_    = float(gguf_->number("hy_v4_flash.expert_weights_scale"));
        rope_base_full_ = double(gguf_->number("hy_v4_flash.rope.freq_base"));
        rope_base_swa_  = double(gguf_->number("hy_v4_flash.rope.freq_base_swa"));

        auto read_u64_arr = [&](const char *key) -> std::vector<uint64_t> {
            std::vector<uint64_t> out;
            const GgufValue *v = gguf_->find(key);
            if (!v || v->type != GgufType::array || !v->data) return out;
            out.resize(size_t(v->count));
            for (size_t i = 0u; i < size_t(v->count); ++i) {
                switch (v->element_type) {
                    case GgufType::u8:  { uint8_t x;  std::memcpy(&x, v->data + i * 1u, 1u); out[i] = x; break; }
                    case GgufType::i8:  { int8_t x;   std::memcpy(&x, v->data + i * 1u, 1u); out[i] = uint64_t(int64_t(x)); break; }
                    case GgufType::u16: { uint16_t x; std::memcpy(&x, v->data + i * 2u, 2u); out[i] = x; break; }
                    case GgufType::i16: { int16_t x;  std::memcpy(&x, v->data + i * 2u, 2u); out[i] = uint64_t(int64_t(x)); break; }
                    case GgufType::u32: { uint32_t x; std::memcpy(&x, v->data + i * 4u, 4u); out[i] = x; break; }
                    case GgufType::i32: { int32_t x;  std::memcpy(&x, v->data + i * 4u, 4u); out[i] = uint64_t(int64_t(x)); break; }
                    case GgufType::u64: { uint64_t x; std::memcpy(&x, v->data + i * 8u, 8u); out[i] = x; break; }
                    case GgufType::i64: { int64_t x;  std::memcpy(&x, v->data + i * 8u, 8u); out[i] = uint64_t(x); break; }
                    case GgufType::boolean: { uint8_t x; std::memcpy(&x, v->data + i * 1u, 1u); out[i] = x ? 1ull : 0ull; break; }
                    default: out[i] = 0ull; break;
                }
            }
            return out;
        };
        auto read_f32_arr = [&](const char *key) -> std::vector<float> {
            std::vector<float> out;
            const GgufValue *v = gguf_->find(key);
            if (!v || v->type != GgufType::array || !v->data) return out;
            out.resize(size_t(v->count));
            for (size_t i = 0u; i < size_t(v->count); ++i) {
                if (v->element_type == GgufType::f32) { float x; std::memcpy(&x, v->data + i * 4u, 4u); out[i] = x; }
                else if (v->element_type == GgufType::f64) { double x; std::memcpy(&x, v->data + i * 8u, 8u); out[i] = float(x); }
                else out[i] = 0.0f;
            }
            return out;
        };

        // Per-layer patterns from GGUF metadata
        n_heads_.assign(n_layers_, 32u);
        is_swa_.assign(n_layers_, false);
        is_idx_.assign(n_layers_, false);
        clamp_exp_.assign(n_layers_, 10.0f);
        {
            const auto hc_arr = read_u64_arr("hy_v4_flash.attention.head_count");
            for (uint32_t l = 0u; l < n_layers_ && l < hc_arr.size(); ++l) n_heads_[l] = uint32_t(hc_arr[l]);
        }
        {
            const auto sw_arr = read_u64_arr("hy_v4_flash.attention.sliding_window_pattern");
            for (uint32_t l = 0u; l < n_layers_ && l < sw_arr.size(); ++l) is_swa_[l] = (sw_arr[l] != 0ull);
        }
        {
            const auto ix_arr = read_u64_arr("hy_v4_flash.attention.indexer.types");
            for (uint32_t l = 0u; l < n_layers_ && l < ix_arr.size(); ++l) is_idx_[l] = (ix_arr[l] != 0ull);
        }
        if (gguf_->find("hy_v4_flash.swiglu_clamp_exp") != nullptr) {
            const auto cl_arr = read_f32_arr("hy_v4_flash.swiglu_clamp_exp");
            for (uint32_t l = 0u; l < n_layers_ && l < cl_arr.size(); ++l) clamp_exp_[l] = cl_arr[l];
        }

        // Engram metadata & optional external 118 GiB Engram GGUF (lazy mmap!)
        engram_mod_idx_.assign(n_layers_, -1);
        if (gguf_->find("hy_v4_flash.ple.layers") != nullptr) {
            const auto pl = read_u64_arr("hy_v4_flash.ple.layers");
            for (size_t e = 0u; e < pl.size(); ++e) {
                const uint32_t l = uint32_t(pl[e]);
                if (l < n_layers_) engram_mod_idx_[l] = int32_t(e);
            }
            engram_pad_id_ = uint32_t(gguf_->integer("hy_v4_flash.engram.pad_token_id"));
            {
                const auto tm = read_u64_arr("hy_v4_flash.engram.token_map");
                engram_tok_map_.resize(tm.size());
                for (size_t i = 0u; i < tm.size(); ++i) engram_tok_map_[i] = int32_t(int64_t(tm[i]));
            }
            engram_mults_ = read_u64_arr("hy_v4_flash.ple.layer_multipliers");
            {
                const auto of = read_u64_arr("hy_v4_flash.ple.head_offsets");
                engram_offs_.resize(of.size());
                for (size_t i = 0u; i < of.size(); ++i) engram_offs_[i] = uint32_t(of[i]);
            }
            {
                const auto pr = read_u64_arr("hy_v4_flash.ple.head_vocab_sizes");
                engram_primes_.resize(pr.size());
                for (size_t i = 0u; i < pr.size(); ++i) engram_primes_[i] = uint32_t(pr[i]);
            }
            namespace fs = std::filesystem;
            const fs::path pack_dir = fs::is_directory(opt_.pack_path) ? fs::path(opt_.pack_path)
                                                                       : fs::path(gguf_path).parent_path();
            const std::string ple_fn = (gguf_->find("hy_v4_flash.ple.file") != nullptr)
                                           ? std::string(gguf_->string("hy_v4_flash.ple.file"))
                                           : "Hy4.1-flash-Engram-BF16.gguf";
            const fs::path ple_path = pack_dir / ple_fn;
            if (fs::is_regular_file(ple_path)) {
                engram_gguf_ = std::make_unique<GgufFile>(ple_path.c_str());
                engram_table_ = engram_gguf_->tensor("per_layer_token_embd.weight");
                if (engram_table_) {
                    engram_table_rb_ = ds41_ggml_row_bytes(engram_table_->type, kEngramHdim);
                    std::fprintf(stderr, "[hy41] Mounted lazy-read DDR5 Engram table %s (type=%u)\n",
                                 ple_path.c_str(), engram_table_->type);
                }
            } else {
                std::fprintf(stderr, "[hy41] WARNING: %s not found; running backbone without Engram delta\n",
                             ple_path.c_str());
            }
        }

        // Dense ~1.2 GiB/ch in BFP8 + 20,992 experts = 19.5 GiB/ch in BFP4 (or 10.8 GiB/ch in BFP2) -> 100% GDDR6!
        tp4_.open(fw_bytes, fw_size, /*dense_lim_mib=*/1536ull);

        auto req_t = [&](const std::string &name) -> const GgufTensor & {
            const GgufTensor *t = gguf_->tensor(name);
            if (!t) throw std::runtime_error("Hy41Tp4Engine: missing tensor " + name);
            return *t;
        };
        auto to_f32 = [&](const GgufTensor &t, size_t n) -> std::vector<float> {
            std::vector<float> out(n);
            if (t.type == 0u) std::memcpy(out.data(), t.data, n * sizeof(float));
            else ds41_dequant(t.type, t.data, out.data(), int64_t(n));
            return out;
        };

        embd_          = &req_t("token_embd.weight");
        embd_rb_       = ds41_ggml_row_bytes(embd_->type, kDim);
        out_norm_      = to_f32(req_t("output_norm.weight"), kDim);
        hc_head_fn_    = to_f32(req_t("output_hc_fn.weight"), size_t(kHc) * kHc * kDim);
        hc_head_base_  = to_f32(req_t("output_hc_base.weight"), kHc);
        hc_head_scale_ = to_f32(req_t("output_hc_scale.weight"), 1u);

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

        layers_.resize(n_layers_);
        uint32_t n_moe_layers = 0u;
        for (uint32_t l = 0u; l < n_layers_; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            LayerW &lw = layers_[l];
            lw.n_head   = n_heads_[l];
            lw.is_swa   = is_swa_[l];
            lw.has_idx  = is_idx_[l];
            lw.is_moe   = (l >= n_dense_lead_);
            lw.clamp    = clamp_exp_[l];
            lw.eng_mod  = engram_mod_idx_[l];
            if (lw.is_moe) lw.moe_idx = n_moe_layers++;

            // iHC weights
            lw.hc_attn_fn    = to_f32(req_t(p + "hc_attn_fn.weight"), size_t(2u * kHc) * kHc * kDim);
            lw.hc_attn_base  = to_f32(req_t(p + "hc_attn_base.weight"), 2u * kHc);
            lw.hc_attn_scale = to_f32(req_t(p + "hc_attn_scale.weight"), 2u);
            lw.hc_ffn_fn     = to_f32(req_t(p + "hc_ffn_fn.weight"), size_t(2u * kHc) * kHc * kDim);
            lw.hc_ffn_base   = to_f32(req_t(p + "hc_ffn_base.weight"), 2u * kHc);
            lw.hc_ffn_scale  = to_f32(req_t(p + "hc_ffn_scale.weight"), 2u);

            // Norms & sinks
            lw.attn_norm      = to_f32(req_t(p + "attn_norm.weight"), kDim);
            lw.attn_q_a_norm  = to_f32(req_t(p + "attn_q_a_norm.weight"), kQLora);
            lw.attn_kv_a_norm = to_f32(req_t(p + "attn_kv_a_norm.weight"), kKvLora);
            lw.attn_post_norm = to_f32(req_t(p + "post_attention_norm.weight"), kDim);
            lw.attn_sinks     = to_f32(req_t(p + "attn_sinks.weight"), lw.n_head);
            lw.ffn_norm       = to_f32(req_t(p + "ffn_norm.weight"), kDim);
            lw.ffn_post_norm  = to_f32(req_t(p + "post_ffw_norm.weight"), kDim);

            // Fused [wq_a(256/ch) + wkv_a_mqa(144/ch) + attn_gate(n_head*256/4)] on 4x Blackhole!
            const uint32_t gate_c = (lw.n_head * kHeadV) / kChips; // 2048 (32H) or 4096 (64H)
            lw.run_qkvg = upload_dense_4(256u + 144u + gate_c, kDim, opt_.dense_fmt, [&](uint32_t c) {
                auto qa = pack_rows(req_t(p + "attn_q_a.weight"), c * 256u, 256u, kDim, opt_.dense_fmt);
                auto kv = pack_rows(req_t(p + "attn_kv_a_mqa.weight"), c * 144u, 144u, kDim, opt_.dense_fmt);
                auto gt = pack_rows(req_t(p + "attn_gate.weight"), c * gate_c, gate_c, kDim, opt_.dense_fmt);
                qa.insert(qa.end(), kv.begin(), kv.end());
                qa.insert(qa.end(), gt.begin(), gt.end());
                return qa;
            });
            // wq_b [1024 -> n_head*256] (2048/ch or 4096/ch) on 4x Blackhole!
            const uint32_t qb_c = (lw.n_head * kHeadK) / kChips;
            lw.run_wqb = upload_dense_4(qb_c, kQLora, opt_.dense_fmt, [&](uint32_t c) {
                return pack_rows(req_t(p + "attn_q_b.weight"), c * qb_c, qb_c, kQLora, opt_.dense_fmt);
            });
            // K-sharded attn_output [3072 x (n_head*256/4)] on 4x Blackhole!
            lw.run_wo = upload_dense_4(kDim, gate_c, opt_.dense_fmt, [&](uint32_t c) {
                return pack_kshard(req_t(p + "attn_output.weight"), kDim, lw.n_head * kHeadV, c * gate_c, gate_c, opt_.dense_fmt);
            });

            // Per-head absorbed MLA matrices wk_b [n_head, 512, 192] & wv_b [n_head, 256, 512] stored in BF16 (2x less DDR5 BW, AVX512_BF16!)
            {
                auto to_bf16 = [&](const GgufTensor &t, size_t n) -> std::vector<uint16_t> {
                    std::vector<uint16_t> out(n);
                    if (t.type == 30u) { // GGML_TYPE_BF16 direct zero-loss copy!
                        std::memcpy(out.data(), t.data, n * sizeof(uint16_t));
                    } else {
                        std::vector<float> tmp(n);
                        ds41_dequant(t.type, t.data, tmp.data(), int64_t(n));
                        f32_to_bf16_avx512(tmp.data(), out.data(), n);
                    }
                    return out;
                };
                lw.wk_b_bf16 = to_bf16(req_t(p + "attn_k_b.weight"), size_t(lw.n_head) * kKvLora * kHeadNope);
                lw.wv_b_bf16 = to_bf16(req_t(p + "attn_v_b.weight"), size_t(lw.n_head) * kHeadV * kKvLora);
            }

            // Compressed kpool=4 Indexer weights on DSA sparse layers
            if (lw.has_idx) {
                lw.run_idx_qb = upload_dense_4((kIdxHeads * kIdxDim) / kChips, kQLora, opt_.dense_fmt, [&](uint32_t c) {
                    return pack_rows(req_t(p + "indexer.attn_q_b.weight"), c * 512u, 512u, kQLora, opt_.dense_fmt);
                });
                lw.idx_wk       = to_f32(req_t(p + "indexer.attn_k.weight"), size_t(kIdxDim) * kDim);
                lw.idx_knorm    = to_f32(req_t(p + "indexer.k_norm.weight"), kIdxDim);
                lw.idx_proj     = to_f32(req_t(p + "indexer.proj.weight"), size_t(kIdxHeads) * kDim);
                lw.idx_kp_val   = to_f32(req_t(p + "indexer_compressor_value.weight"), size_t(kIdxDim) * kIdxDim);
                lw.idx_kp_gate  = to_f32(req_t(p + "indexer_compressor_gate.weight"), size_t(kIdxDim) * kIdxDim);
                lw.idx_kp_ape   = to_f32(req_t(p + "indexer_compressor_ape.weight"), size_t(kIdxKpool) * kIdxDim);
                lw.idx_comp_nrm = to_f32(req_t(p + "indexer_compressor_norm.weight"), kIdxDim);
            }

            // Optional Engram projections on ple layers [1, 11, 21, 31]
            if (lw.eng_mod >= 0) {
                lw.run_eng_kv = upload_dense_4((5u * kDim) / kChips, kEngramIn, opt_.dense_fmt, [&](uint32_t c) {
                    return pack_rows(req_t(p + "engram_kv.weight"), c * 3840u, 3840u, kEngramIn, opt_.dense_fmt);
                });
                lw.eng_kv_b       = to_f32(req_t(p + "engram_kv_b.weight"), 5u * kDim);
                lw.eng_gate       = to_f32(req_t(p + "engram_gate.weight"), size_t(kHc) * kDim);
                lw.eng_lookup_nrm = to_f32(req_t(p + "engram_lookup_norm.weight"), size_t(kEngramCols) * kEngramHdim);
                lw.eng_pre_gamma  = to_f32(req_t(p + "engram_pre_gamma.weight"), kDim);
                lw.eng_hc_scale   = to_f32(req_t(p + "engram_hc_scale.weight"), size_t(kHc) * kDim);
            }

            // FFN: Layer 0 Dense SwiGLU vs Layers 1..41 Latent-1536 512E top-16 + 1 Shared
            if (!lw.is_moe) {
                const uint32_t df_c = kDenseInter / kChips; // 3456
                lw.run_dense_gu = upload_dense_4(2u * df_c, kDim, opt_.dense_fmt, [&](uint32_t c) {
                    auto g = pack_rows(req_t(p + "ffn_gate.weight"), c * df_c, df_c, kDim, opt_.dense_fmt);
                    auto u = pack_rows(req_t(p + "ffn_up.weight"),   c * df_c, df_c, kDim, opt_.dense_fmt);
                    g.insert(g.end(), u.begin(), u.end());
                    return g;
                });
                lw.run_dense_dn = upload_dense_4(kDim, df_c, opt_.dense_fmt, [&](uint32_t c) {
                    return pack_kshard(req_t(p + "ffn_down.weight"), kDim, kDenseInter, c * df_c, df_c, opt_.dense_fmt);
                });
            } else {
                // Fused [router(128/ch) + ffn_routed_down(384/ch) + sh_gate(384/ch) + sh_up(384/ch)] = 1280 rows/ch!
                lw.run_moe_pre = upload_dense_4(128u + 384u + 384u + 384u, kDim, BH_FMT_BFP8, [&](uint32_t c) {
                    auto rt = pack_rows(req_t(p + "ffn_gate_inp.weight"),    c * 128u, 128u, kDim, BH_FMT_BFP8);
                    auto ld = pack_rows(req_t(p + "ffn_routed_down.weight"), c * 384u, 384u, kDim, BH_FMT_BFP8);
                    auto sg = pack_rows(req_t(p + "ffn_gate_shexp.weight"),  c * 384u, 384u, kDim, BH_FMT_BFP8);
                    auto su = pack_rows(req_t(p + "ffn_up_shexp.weight"),    c * 384u, 384u, kDim, BH_FMT_BFP8);
                    rt.insert(rt.end(), ld.begin(), ld.end());
                    rt.insert(rt.end(), sg.begin(), sg.end());
                    rt.insert(rt.end(), su.begin(), su.end());
                    return rt;
                });
                lw.run_routed_up = upload_dense_4(kDim / kChips, kMoeLatent, opt_.dense_fmt, [&](uint32_t c) {
                    return pack_rows(req_t(p + "ffn_routed_up.weight"), c * (kDim / kChips), kDim / kChips, kMoeLatent, opt_.dense_fmt);
                });
                lw.run_sh_dn = upload_dense_4(kDim, kExpInterChip, opt_.dense_fmt, [&](uint32_t c) {
                    return pack_kshard(req_t(p + "ffn_down_shexp.weight"), kDim, kExpInter, c * kExpInterChip, kExpInterChip, opt_.dense_fmt);
                });
                if (const GgufTensor *tb = gguf_->tensor(p + "exp_probs_b.bias")) {
                    lw.router_bias = to_f32(*tb, kExperts);
                } else {
                    lw.router_bias.assign(kExperts, 0.0f);
                }
                lw.t_g = &req_t(p + "ffn_gate_exps.weight");
                lw.t_u = &req_t(p + "ffn_up_exps.weight");
                lw.t_d = &req_t(p + "ffn_down_exps.weight");
            }
        }

        // LM Head (120832 / 4 = 30208 rows/ch, 30208 % 16 == 0 exact!)
        const uint32_t vocab_chip = vocab_ / kChips;
        run_lm_head_ = upload_dense_4(vocab_chip, kDim, opt_.dense_fmt, [&](uint32_t c) {
            return pack_rows(req_t("output.weight"), c * vocab_chip, vocab_chip, kDim, opt_.dense_fmt);
        });

        // 100% GDDR6-resident expert pool for all 41 x 512 = 20,992 experts!
        const uint32_t total_exp = n_moe_layers * kExperts;
        uint32_t n_hot = 0u, n_cold = 0u;
        tp4_.init_expert_pools(total_exp, kExpInterChip, kMoeLatent, opt_.exp_fmt, opt_.exp_fmt, 100u, n_hot, n_cold);
        if (n_hot + n_cold < total_exp) {
            throw std::runtime_error("Hy41Tp4Engine: insufficient GDDR6 for 100% resident experts (try --exp-bfp2)");
        }
        n_hot_ = n_hot;

        const uint32_t s_gu = bh_strip_bytes(opt_.exp_fmt, kMoeLatent);
        const uint32_t s_dn = bh_strip_bytes(opt_.exp_fmt, kExpInterChip);
        const uint32_t gu_strips_c = (2u * kExpInterChip) / 16u; // 48 strips (24 gate + 24 up)
        const uint32_t dn_strips_c = kMoeLatent / 16u;           // 96 strips

        struct PackedExp {
            uint32_t slot = 0u;
            std::array<std::vector<uint8_t>, kChips> gu, dn;
        };
        constexpr uint32_t kBatch = 32u;
        std::vector<PackedExp> batch(kBatch);
        const auto te0 = std::chrono::steady_clock::now();
        for (uint32_t e0 = 0u; e0 < total_exp; e0 += kBatch) {
            const uint32_t bn = std::min(kBatch, total_exp - e0);
            #pragma omp parallel for schedule(dynamic, 1)
            for (uint32_t bi = 0u; bi < bn; ++bi) {
                const uint32_t gid = e0 + bi;
                const uint32_t ml = gid / kExperts;
                const uint32_t e  = gid % kExperts;
                const LayerW &lw = layers_[n_dense_lead_ + ml];
                const size_t rb_g = ds41_ggml_row_bytes(lw.t_g->type, kMoeLatent);
                const size_t rb_u = ds41_ggml_row_bytes(lw.t_u->type, kMoeLatent);
                const size_t rb_d = ds41_ggml_row_bytes(lw.t_d->type, kExpInter);
                const uint8_t *gp = reinterpret_cast<const uint8_t *>(lw.t_g->data) + size_t(e) * kExpInter * rb_g;
                const uint8_t *up = reinterpret_cast<const uint8_t *>(lw.t_u->data) + size_t(e) * kExpInter * rb_u;
                const uint8_t *dp = reinterpret_cast<const uint8_t *>(lw.t_d->data) + size_t(e) * kMoeLatent * rb_d;

                batch[bi].slot = gid;
                for (uint32_t c = 0u; c < kChips; ++c) {
                    batch[bi].gu[c].resize(size_t(gu_strips_c) * s_gu);
                    batch[bi].dn[c].resize(size_t(dn_strips_c) * s_dn);
                }
                const bool use_gsq = opt_.gsq_opt && (opt_.exp_fmt == BH_FMT_BFP4 || opt_.exp_fmt == BH_FMT_BFP2);
                std::vector<float> w16(16u * kMoeLatent);
                for (uint32_t c = 0u; c < kChips; ++c) {
                    for (uint32_t s = 0u; s < 24u; ++s) {
                        for (uint32_t r = 0u; r < 16u; ++r) {
                            ds41_dequant(lw.t_g->type, gp + size_t(c * kExpInterChip + s * 16u + r) * rb_g,
                                         w16.data() + size_t(r) * kMoeLatent, kMoeLatent);
                        }
                        auto sp = pack_strip_fmt(w16.data(), kMoeLatent, opt_.exp_fmt, use_gsq, &tp4_.iq3_codebook());
                        std::memcpy(batch[bi].gu[c].data() + size_t(s) * s_gu, sp.data(), s_gu);
                    }
                    for (uint32_t s = 0u; s < 24u; ++s) {
                        for (uint32_t r = 0u; r < 16u; ++r) {
                            ds41_dequant(lw.t_u->type, up + size_t(c * kExpInterChip + s * 16u + r) * rb_u,
                                         w16.data() + size_t(r) * kMoeLatent, kMoeLatent);
                        }
                        auto sp = pack_strip_fmt(w16.data(), kMoeLatent, opt_.exp_fmt, use_gsq, &tp4_.iq3_codebook());
                        std::memcpy(batch[bi].gu[c].data() + size_t(24u + s) * s_gu, sp.data(), s_gu);
                    }
                }
                std::vector<float> row_f(kExpInter);
                std::array<std::vector<float>, kChips> d16;
                for (uint32_t c = 0u; c < kChips; ++c) d16[c].resize(16u * kExpInterChip);
                for (uint32_t s = 0u; s < dn_strips_c; ++s) {
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        ds41_dequant(lw.t_d->type, dp + size_t(s * 16u + r) * rb_d, row_f.data(), kExpInter);
                        for (uint32_t c = 0u; c < kChips; ++c) {
                            std::memcpy(d16[c].data() + size_t(r) * kExpInterChip,
                                        row_f.data() + size_t(c) * kExpInterChip, kExpInterChip * sizeof(float));
                        }
                    }
                    for (uint32_t c = 0u; c < kChips; ++c) {
                        auto sp = pack_strip_fmt(d16[c].data(), kExpInterChip, opt_.exp_fmt, use_gsq, &tp4_.iq3_codebook());
                        std::memcpy(batch[bi].dn[c].data() + size_t(s) * s_dn, sp.data(), s_dn);
                    }
                }
            }
            tp4_.pool().run([&](uint32_t c) {
                for (uint32_t bi = 0u; bi < bn; ++bi) {
                    const uint32_t sl = batch[bi].slot;
                    if (sl < n_hot) tp4_.dev(c).write_expert_slot(tp4_.hot_pool(c), sl, batch[bi].gu[c].data(), batch[bi].dn[c].data());
                    else tp4_.dev(c).write_expert_slot(tp4_.cold_pool(c), sl - n_hot, batch[bi].gu[c].data(), batch[bi].dn[c].data());
                }
            });
            if (((e0 + bn) % 2048u) < kBatch || e0 + bn == total_exp) {
                const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
                std::fprintf(stderr, "[hy41] Packed & uploaded %u / %u experts (%.1f s)\n", e0 + bn, total_exp, el);
            }
        }

        // Release raw GGUF expert pages from OS page cache once 100% of experts live in GDDR6,
        // preserving clean Host DDR5 headroom for the 118 GiB Engram table!
        for (uint32_t l = n_dense_lead_; l < n_layers_; ++l) {
            const LayerW &lw = layers_[l];
            if (lw.t_g && lw.t_g->data) gguf_->drop_range(lw.t_g->data, size_t(kExperts) * kExpInter * ds41_ggml_row_bytes(lw.t_g->type, kMoeLatent));
            if (lw.t_u && lw.t_u->data) gguf_->drop_range(lw.t_u->data, size_t(kExperts) * kExpInter * ds41_ggml_row_bytes(lw.t_u->type, kMoeLatent));
            if (lw.t_d && lw.t_d->data) gguf_->drop_range(lw.t_d->data, size_t(kExperts) * kMoeLatent * ds41_ggml_row_bytes(lw.t_d->type, kExpInter));
        }

        slot_open(0u);
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
                     "[hy41] READY in %.1f s | %uL (12 DSA + 30 SWA, 1 dense + %u MoE x 512E top-16) | "
                     "dense=%s exp=%s (%u/%u GDDR6, %.1f MiB/ch) | engram=%s | vocab=%u eos=%u\n",
                     load_s, n_layers_, n_moe_layers,
                     bh_gsq::fmt_name(opt_.dense_fmt), bh_gsq::fmt_name(opt_.exp_fmt),
                     total_exp, total_exp, double(tp4_.dev(0).dram_used_bytes()) / (1024.0 * 1024.0),
                     engram_table_ ? "DDR5-lazy" : "off", vocab_, eos_);
    }

    void slot_open(uint32_t sid) {
        if (sid >= kMaxBatchSlots) throw std::out_of_range("hy41 slot_open: sid >= 16");
        if (!seqs_[sid]) seqs_[sid] = std::make_unique<SeqState>();
        SeqState &st = *seqs_[sid];
        if (!st.initialized) {
            st.kv_cache.resize(n_layers_);
            st.kv_cap.assign(n_layers_, 0u);
            st.idx_vg.resize(n_layers_);
            st.idx_cap.assign(n_layers_, 0u);
            for (uint32_t l = 0u; l < n_layers_; ++l) {
                const uint32_t cap = is_swa_[l] ? kSwaWin : std::min(opt_.max_ctx, 2048u);
                st.kv_cache[l].resize(size_t(cap) * kKvTotal, 0u);
                st.kv_cap[l] = cap;
                if (is_idx_[l]) {
                    st.idx_vg[l].resize(size_t(cap) * (2u * kIdxDim), 0.0f);
                    st.idx_cap[l] = cap;
                }
            }
            st.initialized = true;
        }
        st.tokens.clear();
        st.seq_len = 0u;
        st.active = true;
    }

    void slot_free(uint32_t sid) {
        if (sid >= kMaxBatchSlots || !seqs_[sid]) return;
        seqs_[sid]->active = false;
        seqs_[sid]->seq_len = 0u;
        seqs_[sid]->tokens.clear();
    }

    void reset_kv() { slot_open(0u); }

    void forward_multi_seq(const uint32_t *slot_ids, const int32_t *toks, uint32_t B,
                           bool compute_head, uint32_t *greedy_out,
                           TopKLogits64 *top64_out = nullptr,
                           float sample_temp = 0.0f, float sample_top_p = 1.0f,
                           uint32_t sample_top_k = 0u, float sample_min_p = 0.0f) {
        using Clock = std::chrono::steady_clock;
        if (B == 0u || B > kMaxBatchSlots) throw std::invalid_argument("hy41 forward_multi_seq: B in 1..16");
        const auto t_all0 = Clock::now();

        uint32_t cur_pos[kMaxBatchSlots]{};
        for (uint32_t s = 0u; s < kMaxBatchSlots; ++s) {
            if (seqs_[s] && seqs_[s]->active) cur_pos[s] = seqs_[s]->seq_len;
        }
        uint32_t pos_arr[kMaxBatchSlots]{};
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sid = slot_ids[b];
            if (sid >= kMaxBatchSlots || !seqs_[sid] || !seqs_[sid]->active) {
                throw std::runtime_error("hy41 forward_multi_seq: invalid or inactive slot");
            }
            pos_arr[b] = cur_pos[sid]++;
            if (seqs_[sid]->tokens.size() <= pos_arr[b]) seqs_[sid]->tokens.resize(pos_arr[b] + 1u);
            seqs_[sid]->tokens[pos_arr[b]] = toks[b];
        }

        // 1. Embeddings -> 4 parallel iHC streams
        std::vector<float> H(size_t(B) * kHc * kDim);
        for (uint32_t b = 0u; b < B; ++b) {
            float *hb = H.data() + size_t(b) * kHc * kDim;
            ds41_dequant(embd_->type, reinterpret_cast<const uint8_t *>(embd_->data) + size_t(uint32_t(toks[b])) * embd_rb_,
                         hb, kDim);
            for (uint32_t s = 1u; s < kHc; ++s) std::memcpy(hb + size_t(s) * kDim, hb, kDim * sizeof(float));
        }

        // Pre-scratch buffers
        std::vector<float> cur(size_t(B) * kDim), y_f(size_t(B) * kDim);
        std::vector<float> post_w(size_t(B) * kHc);
        std::vector<uint16_t> x_bf16(size_t(B) * kDim);

        for (uint32_t l = 0u; l < n_layers_; ++l) {
            const LayerW &lw = layers_[l];

            // 1. Optional Engram injection BEFORE attention pre-mix (layers 1, 11, 21, 31)
            if (lw.eng_mod >= 0 && engram_table_ != nullptr) {
                const auto te = Clock::now();
                std::vector<uint16_t> eng_in_bf16(size_t(B) * kEngramIn);
                std::vector<uint8_t> any_val(B, 0u);
                for (uint32_t b = 0u; b < B; ++b) {
                    int32_t ids[kEngramCols];
                    float val[kEngramCols];
                    engram_hash_one(uint32_t(lw.eng_mod), seqs_[slot_ids[b]]->tokens, pos_arr[b],
                                    engram_tok_map_, engram_pad_id_, engram_mults_, engram_primes_, engram_offs_,
                                    ids, val);
                    float any_s = 0.0f;
                    alignas(64) float row_f[kEngramHdim];
                    for (uint32_t col = 0u; col < kEngramCols; ++col) {
                        any_s += val[col];
                        ds41_dequant(engram_table_->type,
                                     reinterpret_cast<const uint8_t *>(engram_table_->data) + size_t(ids[col]) * engram_table_rb_,
                                     row_f, kEngramHdim);
                        const float inv_r = 1.0f / std::sqrt(dot_f32_avx512(row_f, row_f, kEngramHdim) / float(kEngramHdim) + kEngramEps);
                        const float *ln = lw.eng_lookup_nrm.data() + size_t(col) * kEngramHdim;
                        const float scale = inv_r * val[col];
                        for (uint32_t d = 0u; d < kEngramHdim; ++d) row_f[d] = row_f[d] * scale * ln[d];
                        f32_to_bf16_avx512(row_f, eng_in_bf16.data() + size_t(b) * kEngramIn + size_t(col) * kEngramHdim, kEngramHdim);
                    }
                    any_val[b] = (any_s > 0.0f) ? 1u : 0u;
                }
                std::vector<float> ekv(size_t(B) * 5u * kDim);
                tp4_.exec_col_to_f32(lw.run_eng_kv, eng_in_bf16.data(), kEngramIn, (5u * kDim) / kChips, B, ekv.data());
                for (uint32_t b = 0u; b < B; ++b) {
                    float *kvb = ekv.data() + size_t(b) * 5u * kDim;
                    for (uint32_t i = 0u; i < 5u * kDim; ++i) kvb[i] += lw.eng_kv_b[i];
                    engram_apply_kv_f32(H.data() + size_t(b) * kHc * kDim, kvb, lw.eng_gate.data(),
                                        lw.eng_pre_gamma.data(), lw.eng_hc_scale.data(), any_val[b] != 0u, kDim);
                }
                prof_.engram_ms += ms_since(te);
            }

            // 2. Attention iHC pre-mix + attn_norm
            {
                const auto tc = Clock::now();
                for (uint32_t b = 0u; b < B; ++b) {
                    ihc_pre_f32(H.data() + size_t(b) * kHc * kDim, lw.hc_attn_fn.data(),
                                lw.hc_attn_scale.data(), lw.hc_attn_base.data(),
                                kDim, rms_eps_, hc_eps_, hc_mag_,
                                cur.data() + size_t(b) * kDim, post_w.data() + size_t(b) * kHc);
                    rms_norm_f32_avx512(cur.data() + size_t(b) * kDim, lw.attn_norm.data(),
                                        cur.data() + size_t(b) * kDim, kDim, rms_eps_);
                    f32_to_bf16_avx512(cur.data() + size_t(b) * kDim, x_bf16.data() + size_t(b) * kDim, kDim);
                }
                prof_.cpu_misc_ms += ms_since(tc);
            }

            // 3. Fused 4-chip [wq_a(1024) + wkv_a_mqa(576) + attn_gate(n_head*256)]
            const uint32_t gate_c = (lw.n_head * kHeadV) / kChips;
            const uint32_t qkvg_c = 256u + 144u + gate_c;
            std::vector<float> qkvg(size_t(B) * kChips * qkvg_c);
            {
                const auto td = Clock::now();
                tp4_.exec_col_to_f32(lw.run_qkvg, x_bf16.data(), kDim, qkvg_c, B, qkvg.data());
                prof_.bh_dense_ms += ms_since(td);
            }

            // Reassemble qr (normed), kv_cmpr (normed) + k_pe (RoPE), gate
            std::vector<uint16_t> qr_bf16(size_t(B) * kQLora);
            std::vector<float> gate_all(size_t(B) * lw.n_head * kHeadV);
            const double rbase = lw.is_swa ? rope_base_swa_ : rope_base_full_;
            {
                const auto ta = Clock::now();
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t sid = slot_ids[b];
                    const uint32_t pos = pos_arr[b];
                    SeqState &st = *seqs_[sid];

                    alignas(64) float qa[kQLora], kva[kKvTotal];
                    float *gb = gate_all.data() + size_t(b) * lw.n_head * kHeadV;
                    for (uint32_t c = 0u; c < kChips; ++c) {
                        const float *sc = qkvg.data() + (size_t(b) * kChips + c) * qkvg_c;
                        std::memcpy(qa + c * 256u, sc, 256u * sizeof(float));
                        std::memcpy(kva + c * 144u, sc + 256u, 144u * sizeof(float));
                        std::memcpy(gb + c * gate_c, sc + 400u, gate_c * sizeof(float));
                    }
                    rms_norm_f32_to_bf16_avx512(qa, lw.attn_q_a_norm.data(), qr_bf16.data() + size_t(b) * kQLora, kQLora, rms_eps_);
                    rms_norm_f32_avx512(kva, lw.attn_kv_a_norm.data(), kva, kKvLora, rms_eps_);
                    rope_tail_interleaved(kva, kKvTotal, kRopeDim, pos, rbase);

                    ensure_slot_kv_cap(st, l, pos + 1u);
                    const uint32_t kv_idx = lw.is_swa ? (pos % kSwaWin) : pos;
                    f32_to_bf16_avx512(kva, st.kv_cache[l].data() + size_t(kv_idx) * kKvTotal, kKvTotal);

                    // Update kpool=4 indexer key cache on DSA layers
                    if (lw.has_idx) {
                        const float *xb = cur.data() + size_t(b) * kDim;
                        alignas(64) float ik[kIdxDim], iv[kIdxDim], ig[kIdxDim];
                        for (uint32_t i = 0u; i < kIdxDim; ++i) {
                            ik[i] = dot_f32_avx512(lw.idx_wk.data() + size_t(i) * kDim, xb, kDim);
                        }
                        rms_norm_f32_avx512(ik, lw.idx_knorm.data(), ik, kIdxDim, rms_eps_);
                        for (uint32_t i = 0u; i < kIdxDim; ++i) {
                            iv[i] = dot_f32_avx512(lw.idx_kp_val.data() + size_t(i) * kIdxDim, ik, kIdxDim);
                            ig[i] = dot_f32_avx512(lw.idx_kp_gate.data() + size_t(i) * kIdxDim, ik, kIdxDim);
                        }
                        float *dst = st.idx_vg[l].data() + size_t(pos) * (2u * kIdxDim);
                        std::memcpy(dst, iv, kIdxDim * sizeof(float));
                        std::memcpy(dst + kIdxDim, ig, kIdxDim * sizeof(float));
                    }
                }
                prof_.cpu_attn_ms += ms_since(ta);
            }

            // 4. 4-chip wq_b [1024 -> n_head*256]
            const uint32_t qb_c = (lw.n_head * kHeadK) / kChips;
            std::vector<float> q_raw(size_t(B) * lw.n_head * kHeadK);
            {
                const auto td = Clock::now();
                tp4_.exec_col_to_f32(lw.run_wqb, qr_bf16.data(), kQLora, qb_c, B, q_raw.data());
                prof_.bh_dense_ms += ms_since(td);
            }

            // Optional kpool=4 DSA Indexer top-2048 selection (only when pos + 1 > 2048!)
            std::vector<std::vector<uint32_t>> sel_pos(B);
            if (lw.has_idx) {
                bool need_idx = false;
                for (uint32_t b = 0u; b < B; ++b) if (pos_arr[b] + 1u > kIdxTopK) need_idx = true;
                if (need_idx) {
                    std::vector<float> iq_all(size_t(B) * kIdxHeads * kIdxDim);
                    {
                        const auto td = Clock::now();
                        tp4_.exec_col_to_f32(lw.run_idx_qb, qr_bf16.data(), kQLora, (kIdxHeads * kIdxDim) / kChips, B, iq_all.data());
                        prof_.bh_dense_ms += ms_since(td);
                    }
                    const auto ta = Clock::now();
                    const float w_scale = 1.0f / std::sqrt(float(kIdxDim * kIdxHeads));
                    for (uint32_t b = 0u; b < B; ++b) {
                        const uint32_t pos = pos_arr[b];
                        if (pos + 1u <= kIdxTopK) continue;
                        const SeqState &st = *seqs_[slot_ids[b]];
                        const float *xb = cur.data() + size_t(b) * kDim;
                        float iw[kIdxHeads];
                        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                            iw[h] = dot_f32_avx512(lw.idx_proj.data() + size_t(h) * kDim, xb, kDim) * w_scale;
                        }
                        float *iqb = iq_all.data() + size_t(b) * kIdxHeads * kIdxDim;
                        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                            rope_tail_interleaved(iqb + size_t(h) * kIdxDim, kIdxDim, kRopeDim, pos, rbase);
                        }
                        const uint32_t n_full_pools = (pos + 1u) / kIdxKpool;
                        const uint32_t own_pool = pos / kIdxKpool;
                        const uint32_t n_pick = std::min(n_full_pools, kIdxTopK / kIdxKpool - 1u);
                        std::vector<std::pair<float, uint32_t>> psc;
                        psc.reserve(n_full_pools);
                        alignas(64) float pv[kIdxKpool * kIdxDim], pg[kIdxKpool * kIdxDim], pooled[kIdxDim];
                        for (uint32_t pi = 0u; pi < n_full_pools; ++pi) {
                            if (pi == own_pool) continue;
                            for (uint32_t m = 0u; m < kIdxKpool; ++m) {
                                const float *src = st.idx_vg[l].data() + size_t(pi * kIdxKpool + m) * (2u * kIdxDim);
                                std::memcpy(pv + size_t(m) * kIdxDim, src, kIdxDim * sizeof(float));
                                std::memcpy(pg + size_t(m) * kIdxDim, src + kIdxDim, kIdxDim * sizeof(float));
                            }
                            kpool_compress_one(pv, pg, lw.idx_kp_ape.data(), lw.idx_comp_nrm.data(),
                                               kIdxKpool, kIdxDim, rms_eps_, pooled);
                            rope_tail_interleaved(pooled, kIdxDim, kRopeDim, pi * kIdxKpool, rbase);
                            float s = 0.0f;
                            for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                                const float d = dot_f32_avx512(iqb + size_t(h) * kIdxDim, pooled, kIdxDim);
                                if (d > 0.0f) s += d * iw[h];
                            }
                            psc.push_back({s, pi});
                        }
                        if (psc.size() > n_pick) {
                            std::nth_element(psc.begin(), psc.begin() + n_pick, psc.end(),
                                             [](const auto &a, const auto &b) { return a.first > b.first; });
                            psc.resize(n_pick);
                        }
                        sel_pos[b].reserve(kIdxTopK);
                        for (const auto &pr : psc) {
                            for (uint32_t m = 0u; m < kIdxKpool; ++m) sel_pos[b].push_back(pr.second * kIdxKpool + m);
                        }
                        // Always keep own tail pool up to pos!
                        for (uint32_t p = own_pool * kIdxKpool; p <= pos; ++p) sel_pos[b].push_back(p);
                        std::sort(sel_pos[b].begin(), sel_pos[b].end());
                    }
                    prof_.cpu_attn_ms += ms_since(ta);
                }
            }

            // 5. Parallel Absorbed Gated-MLA Attention across (B x n_head)
            std::vector<uint16_t> gated_bf16(size_t(B) * lw.n_head * kHeadV);
            {
                const auto ta = Clock::now();
                const float kq_scale = 1.0f / std::sqrt(float(kHeadK));
                const uint32_t total_jobs = B * lw.n_head;
                #pragma omp parallel for schedule(static)
                for (uint32_t job = 0u; job < total_jobs; ++job) {
                    const uint32_t b = job / lw.n_head;
                    const uint32_t h = job % lw.n_head;
                    const uint32_t pos = pos_arr[b];
                    const SeqState &st = *seqs_[slot_ids[b]];

                    // Build absorbed Qcur[576] = [wk_b[h] @ q_nope(192) -> 512, RoPE(q_pe(64))] via AVX512_BF16 dot!
                    const float *qh_raw = q_raw.data() + (size_t(b) * lw.n_head + h) * kHeadK;
                    alignas(64) uint16_t qn_bf16[kHeadNope];
                    f32_to_bf16_avx512(qh_raw, qn_bf16, kHeadNope);
                    alignas(64) float q_cur[kKvTotal];
                    const uint16_t *wkb_h = lw.wk_b_bf16.data() + size_t(h) * kKvLora * kHeadNope;
                    for (uint32_t j = 0u; j < kKvLora; ++j) {
                        q_cur[j] = dot_bf16_avx512(wkb_h + size_t(j) * kHeadNope, qn_bf16, kHeadNope);
                    }
                    std::memcpy(q_cur + kKvLora, qh_raw + kHeadNope, kRopeDim * sizeof(float));
                    rope_tail_interleaved(q_cur, kKvTotal, kRopeDim, pos, rbase);

                    // Online softmax over causal window / DSA top-2048 with learned attn_sinks[h]
                    alignas(64) uint16_t q_cur_bf16[kKvTotal];
                    f32_to_bf16_avx512(q_cur, q_cur_bf16, kKvTotal);
                    float m = lw.attn_sinks[h];
                    float den = 1.0f; // exp(sink - sink)
                    alignas(64) float v_lat[kKvLora]{};
                    alignas(64) float kf[kKvLora];

                    auto attend_pos = [&](uint32_t p) {
                        const uint32_t kv_idx = lw.is_swa ? (p % kSwaWin) : p;
                        const uint16_t *kp = st.kv_cache[l].data() + size_t(kv_idx) * kKvTotal;
                        const float lg = dot_bf16_avx512(q_cur_bf16, kp, kKvTotal) * kq_scale;
                        bf16_to_f32_avx512(kp, kf, kKvLora);
                        if (lg > m) {
                            const float sc = std::exp(m - lg);
                            den = den * sc + 1.0f;
                            for (uint32_t d = 0u; d < kKvLora; ++d) v_lat[d] = v_lat[d] * sc + kf[d];
                            m = lg;
                        } else {
                            const float w = std::exp(lg - m);
                            den += w;
                            for (uint32_t d = 0u; d < kKvLora; ++d) v_lat[d] += w * kf[d];
                        }
                    };

                    if (lw.is_swa) {
                        const uint32_t p0 = (pos + 1u > kSwaWin) ? (pos + 1u - kSwaWin) : 0u;
                        for (uint32_t p = p0; p <= pos; ++p) attend_pos(p);
                    } else if (!sel_pos[b].empty()) {
                        for (uint32_t p : sel_pos[b]) attend_pos(p);
                    } else {
                        for (uint32_t p = 0u; p <= pos; ++p) attend_pos(p);
                    }

                    const float inv_d = 1.0f / den;
                    for (uint32_t d = 0u; d < kKvLora; ++d) v_lat[d] *= inv_d;

                    // Expand latent V[512] -> [256] via AVX512_BF16 wv_b[h] and apply sigmoid(gate)
                    alignas(64) uint16_t vl_bf16[kKvLora];
                    f32_to_bf16_avx512(v_lat, vl_bf16, kKvLora);
                    const uint16_t *wvb_h = lw.wv_b_bf16.data() + size_t(h) * kHeadV * kKvLora;
                    const float *gh = gate_all.data() + (size_t(b) * lw.n_head + h) * kHeadV;
                    alignas(64) float oh[kHeadV];
                    for (uint32_t j = 0u; j < kHeadV; ++j) {
                        const float v = dot_bf16_avx512(wvb_h + size_t(j) * kKvLora, vl_bf16, kKvLora);
                        oh[j] = v * (1.0f / (1.0f + std::exp(-gh[j])));
                    }
                    f32_to_bf16_avx512(oh, gated_bf16.data() + (size_t(b) * lw.n_head + h) * kHeadV, kHeadV);
                }
                prof_.cpu_attn_ms += ms_since(ta);
            }

            // 6. K-sharded attn_output + post_attention_norm + iHC post-attn add
            {
                const auto td = Clock::now();
                tp4_.exec_kshard_to_f32(lw.run_wo, gated_bf16.data(), lw.n_head * kHeadV, kDim, B, y_f.data());
                prof_.bh_dense_ms += ms_since(td);
            }
            {
                const auto tc = Clock::now();
                for (uint32_t b = 0u; b < B; ++b) {
                    float *yb = y_f.data() + size_t(b) * kDim;
                    rms_norm_f32_avx512(yb, lw.attn_post_norm.data(), yb, kDim, rms_eps_);
                    ihc_post_f32(H.data() + size_t(b) * kHc * kDim, yb, post_w.data() + size_t(b) * kHc, kDim);
                }
                prof_.cpu_misc_ms += ms_since(tc);
            }

            // 7. FFN iHC pre-mix + ffn_norm
            {
                const auto tc = Clock::now();
                for (uint32_t b = 0u; b < B; ++b) {
                    ihc_pre_f32(H.data() + size_t(b) * kHc * kDim, lw.hc_ffn_fn.data(),
                                lw.hc_ffn_scale.data(), lw.hc_ffn_base.data(),
                                kDim, rms_eps_, hc_eps_, hc_mag_,
                                cur.data() + size_t(b) * kDim, post_w.data() + size_t(b) * kHc);
                    rms_norm_f32_to_bf16_avx512(cur.data() + size_t(b) * kDim, lw.ffn_norm.data(),
                                                x_bf16.data() + size_t(b) * kDim, kDim, rms_eps_);
                }
                prof_.cpu_misc_ms += ms_since(tc);
            }

            // 8. FFN: Layer 0 Dense SwiGLU vs Layers 1..41 Latent-1536 512E top-16 + 1 Shared
            if (!lw.is_moe) {
                const uint32_t df_c = kDenseInter / kChips;
                std::vector<float> gu(size_t(B) * kChips * 2u * df_c);
                std::vector<uint16_t> h_bf16(size_t(B) * kDenseInter);
                const auto td = Clock::now();
                tp4_.exec_col_to_f32(lw.run_dense_gu, x_bf16.data(), kDim, 2u * df_c, B, gu.data());
                for (uint32_t b = 0u; b < B; ++b) {
                    for (uint32_t c = 0u; c < kChips; ++c) {
                        const float *gc = gu.data() + (size_t(b) * kChips + c) * 2u * df_c;
                        const float *uc = gc + df_c;
                        std::vector<float> hc(df_c);
                        for (uint32_t i = 0u; i < df_c; ++i) hc[i] = (gc[i] / (1.0f + std::exp(-gc[i]))) * uc[i];
                        f32_to_bf16_avx512(hc.data(), h_bf16.data() + size_t(b) * kDenseInter + size_t(c) * df_c, df_c);
                    }
                }
                tp4_.exec_kshard_to_f32(lw.run_dense_dn, h_bf16.data(), kDenseInter, kDim, B, y_f.data());
                prof_.bh_dense_ms += ms_since(td);
            } else {
                // Fused [router(512) + routed_down(1536) + sh_gate(1536) + sh_up(1536)] in 1 doorbell!
                constexpr uint32_t kPreC = 128u + 384u + 384u + 384u; // 1280
                std::vector<float> pre_out(size_t(B) * kChips * kPreC);
                {
                    const auto td = Clock::now();
                    tp4_.exec_col_to_f32(lw.run_moe_pre, x_bf16.data(), kDim, kPreC, B, pre_out.data());
                    prof_.bh_dense_ms += ms_since(td);
                }

                std::vector<uint16_t> lat_bf16(size_t(B) * kMoeLatent);
                std::vector<uint16_t> sh_h_bf16(size_t(B) * kExpInter);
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
                        alignas(64) float rtr[kExperts], lat[kMoeLatent], sh_h[kExpInter];
                        for (uint32_t c = 0u; c < kChips; ++c) {
                            const float *sc = pre_out.data() + (size_t(b) * kChips + c) * kPreC;
                            std::memcpy(rtr + c * 128u, sc, 128u * sizeof(float));
                            std::memcpy(lat + c * 384u, sc + 128u, 384u * sizeof(float));
                            const float *sg = sc + 512u, *su = sc + 896u;
                            for (uint32_t i = 0u; i < 384u; ++i) {
                                sh_h[c * 384u + i] = (sg[i] / (1.0f + std::exp(-sg[i]))) * su[i];
                            }
                        }
                        f32_to_bf16_avx512(lat, lat_bf16.data() + size_t(b) * kMoeLatent, kMoeLatent);
                        f32_to_bf16_avx512(sh_h, sh_h_bf16.data() + size_t(b) * kExpInter, kExpInter);

                        // Exact hy-v4-flash.cpp sigmoid routing (expert_gating_func=2, norm=true, scale=3.998)
                        {
                            float probs[kExperts], sel[kExperts];
                            uint32_t ord[kExperts];
                            for (uint32_t ei = 0u; ei < kExperts; ++ei) {
                                probs[ei] = 1.0f / (1.0f + std::exp(-rtr[ei]));
                                sel[ei] = probs[ei] + lw.router_bias[ei];
                                ord[ei] = ei;
                            }
                            std::partial_sort(ord, ord + kTopK, ord + kExperts,
                                              [&](uint32_t a, uint32_t b) { return (sel[a] != sel[b]) ? (sel[a] > sel[b]) : (a < b); });
                            float wsum = 0.0f;
                            for (uint32_t q = 0u; q < kTopK; ++q) {
                                ids[q] = ord[q];
                                wts[q] = probs[ord[q]];
                                wsum += wts[q];
                            }
                            const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
                            for (uint32_t q = 0u; q < kTopK; ++q) wts[q] *= inv_w;
                        }
                        for (uint32_t q = 0u; q < kTopK; ++q) {
                            const uint32_t e = ids[q];
                            const uint32_t gid = lw.moe_idx * kExperts + e;
                            int16_t idx = gmap[e];
                            if (idx < 0) {
                                if (n_ment >= 128u) continue;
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

                // 4-chip Latent-1536 512E top-16 Hardware-SFPU Clamped-SwiGLU MoE + ffn_routed_up + shared down
                std::vector<float> lat_out(size_t(B) * kMoeLatent), sh_out(size_t(B) * kDim);
                std::vector<uint16_t> lat_out_bf16(size_t(B) * kMoeLatent);
                {
                    const auto tm = Clock::now();
                    tp4_.exec_moe_layer_tp4(lat_bf16.data(), B, ment, n_ment, lat_out.data(), lw.clamp, nullptr, kMoeLatent);
                    prof_.bh_moe_ms += ms_since(tm);
                }
                {
                    const auto td = Clock::now();
                    f32_to_bf16_avx512(lat_out.data(), lat_out_bf16.data(), size_t(B) * kMoeLatent);
                    tp4_.exec_col_to_f32(lw.run_routed_up, lat_out_bf16.data(), kMoeLatent, kDim / kChips, B, y_f.data());
                    tp4_.exec_kshard_to_f32(lw.run_sh_dn, sh_h_bf16.data(), kExpInter, kDim, B, sh_out.data());
                    for (size_t i = 0u; i < size_t(B) * kDim; ++i) y_f[i] += sh_out[i];
                    prof_.bh_dense_ms += ms_since(td);
                }
            }

            // 9. post_ffw_norm + iHC post-FFN add
            {
                const auto tc = Clock::now();
                for (uint32_t b = 0u; b < B; ++b) {
                    float *yb = y_f.data() + size_t(b) * kDim;
                    rms_norm_f32_avx512(yb, lw.ffn_post_norm.data(), yb, kDim, rms_eps_);
                    ihc_post_f32(H.data() + size_t(b) * kHc * kDim, yb, post_w.data() + size_t(b) * kHc, kDim);
                }
                prof_.cpu_misc_ms += ms_since(tc);
            }
        }

        // Advance seq_len for touched slots
        for (uint32_t s = 0u; s < kMaxBatchSlots; ++s) {
            if (seqs_[s] && seqs_[s]->active) seqs_[s]->seq_len = cur_pos[s];
        }

        // 10. iHC Head collapse + output_norm + 4-chip parallel 120,832 LM Head!
        if (compute_head) {
            const auto th = Clock::now();
            for (uint32_t b = 0u; b < B; ++b) {
                ihc_head_f32(H.data() + size_t(b) * kHc * kDim, hc_head_fn_.data(),
                             hc_head_scale_.data(), hc_head_base_.data(),
                             kDim, rms_eps_, hc_eps_, cur.data() + size_t(b) * kDim);
                rms_norm_f32_to_bf16_avx512(cur.data() + size_t(b) * kDim, out_norm_.data(),
                                            x_bf16.data() + size_t(b) * kDim, kDim, rms_eps_);
            }
            if (top64_out != nullptr && sample_temp > 0.0f) {
                tp4_.exec_head_top64_tp4(run_lm_head_, x_bf16.data(), kDim, vocab_ / kChips, B,
                                         sample_temp, sample_top_p, sample_top_k, sample_min_p, top64_out);
            } else {
                tp4_.exec_head_argmax_tp4(run_lm_head_, x_bf16.data(), kDim, vocab_ / kChips, B, nullptr, greedy_out);
            }
            prof_.bh_head_ms += ms_since(th);
        }

        prof_.total_ms += ms_since(t_all0);
        prof_.rounds++;
        prof_.tokens += B;
    }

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
        for (uint32_t p = 0u; p < n_p; p += 6u) {
            const uint32_t ch = std::min(6u, n_p - p);
            const bool last = (p + ch == n_p);
            uint32_t sids[8]{}, g[8]{};
            forward_multi_seq(sids, prompt_ids.data() + p, ch, last, last ? g : nullptr,
                              (last && sp.temperature > 0.0) ? top64 : nullptr,
                              float(sp.temperature), float(sp.top_p), uint32_t(sp.top_k), float(sp.min_p));
            if (last) {
                first_tok = (sp.temperature > 0.0 && top64[ch - 1u].count > 0u) ? top64[ch - 1u].sample(rng) : g[ch - 1u];
            }
        }
        st.prefill_ms = ms_since(tp0);
        if (is_stop(int32_t(first_tok))) { st.hit_eos = true; return st; }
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
            if (is_stop(nt)) { st.hit_eos = true; break; }
            st.generated.push_back(nt);
            cur_tok = nt;
            if (on_token && !on_token(nt)) break;
        }
        st.decode_ms = ms_since(td0);
        return st;
    }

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
                uint32_t g[8]{};
                forward_multi_seq(sids, pr.data() + p, ch, last, last ? g : nullptr);
                if (last) first_tok = g[ch - 1u];
            }
            if (int32_t(first_tok) == int32_t(eos_)) done[b] = true;
            else { res.generated[b].push_back(int32_t(first_tok)); cur_toks[b] = int32_t(first_tok); ++res.total_gen_tokens; }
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
                if (nt == int32_t(eos_)) { done[b] = true; slot_free(b); }
                else { res.generated[b].push_back(nt); cur_toks[b] = nt; ++res.total_gen_tokens; }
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

    static inline float dot_bf16_avx512(const uint16_t *__restrict__ a, const uint16_t *__restrict__ b, uint32_t n) {
#if defined(__AVX512BF16__) && defined(__AVX512F__)
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        uint32_t i = 0u;
        for (; i + 64u <= n; i += 64u) {
            acc0 = _mm512_dpbf16_ps(acc0, reinterpret_cast<__m512bh>(_mm512_loadu_si512(a + i)),
                                    reinterpret_cast<__m512bh>(_mm512_loadu_si512(b + i)));
            acc1 = _mm512_dpbf16_ps(acc1, reinterpret_cast<__m512bh>(_mm512_loadu_si512(a + i + 32u)),
                                    reinterpret_cast<__m512bh>(_mm512_loadu_si512(b + i + 32u)));
        }
        for (; i + 32u <= n; i += 32u) {
            acc0 = _mm512_dpbf16_ps(acc0, reinterpret_cast<__m512bh>(_mm512_loadu_si512(a + i)),
                                    reinterpret_cast<__m512bh>(_mm512_loadu_si512(b + i)));
        }
        float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        for (; i < n; ++i) sum += bf16_to_f32_scalar(a[i]) * bf16_to_f32_scalar(b[i]);
        return sum;
#else
        float sum = 0.0f;
        for (uint32_t i = 0u; i < n; ++i) sum += bf16_to_f32_scalar(a[i]) * bf16_to_f32_scalar(b[i]);
        return sum;
#endif
    }

    struct LayerW {
        uint32_t n_head = 32u, moe_idx = 0u;
        bool is_swa = false, has_idx = false, is_moe = false;
        float clamp = 10.0f;
        int32_t eng_mod = -1;
        uint32_t run_qkvg = 0u, run_wqb = 0u, run_wo = 0u;
        uint32_t run_idx_qb = 0u, run_eng_kv = 0u;
        uint32_t run_dense_gu = 0u, run_dense_dn = 0u;
        uint32_t run_moe_pre = 0u, run_routed_up = 0u, run_sh_dn = 0u;
        std::vector<float> hc_attn_fn, hc_attn_base, hc_attn_scale;
        std::vector<float> hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
        std::vector<float> attn_norm, attn_q_a_norm, attn_kv_a_norm, attn_post_norm, attn_sinks;
        std::vector<float> ffn_norm, ffn_post_norm, router_bias;
        std::vector<uint16_t> wk_b_bf16, wv_b_bf16;
        std::vector<float> idx_wk, idx_knorm, idx_proj, idx_kp_val, idx_kp_gate, idx_kp_ape, idx_comp_nrm;
        std::vector<float> eng_kv_b, eng_gate, eng_lookup_nrm, eng_pre_gamma, eng_hc_scale;
        const GgufTensor *t_g = nullptr, *t_u = nullptr, *t_d = nullptr;
    };

    struct SeqState {
        bool initialized = false, active = false;
        uint32_t seq_len = 0u;
        std::vector<int32_t> tokens;
        std::vector<std::vector<uint16_t>> kv_cache;
        std::vector<uint32_t> kv_cap;
        std::vector<std::vector<float>> idx_vg;
        std::vector<uint32_t> idx_cap;
    };

    void ensure_slot_kv_cap(SeqState &st, uint32_t l, uint32_t need) {
        if (is_swa_[l] || st.kv_cap[l] >= need) return;
        uint32_t nxt = std::max(st.kv_cap[l] * 2u, 2048u);
        while (nxt < need) nxt *= 2u;
        st.kv_cache[l].resize(size_t(nxt) * kKvTotal, 0u);
        st.kv_cap[l] = nxt;
        if (is_idx_[l]) {
            st.idx_vg[l].resize(size_t(nxt) * (2u * kIdxDim), 0.0f);
            st.idx_cap[l] = nxt;
        }
    }

    Hy41Options opt_;
    std::unique_ptr<GgufFile> gguf_, engram_gguf_;
    Tp4Accel tp4_;
    ProfileStats prof_;

    uint32_t n_layers_ = 42u, vocab_ = 120832u, eos_ = 120025u, n_dense_lead_ = 1u;
    float rms_eps_ = 1e-5f, hc_eps_ = 1e-6f, hc_mag_ = 2.0f, route_scale_ = 3.998f;
    double rope_base_full_ = 10000000.0, rope_base_swa_ = 10000.0;
    std::vector<uint32_t> n_heads_;
    std::vector<bool> is_swa_, is_idx_;
    std::vector<float> clamp_exp_;

    std::vector<int32_t> engram_mod_idx_, engram_tok_map_;
    std::vector<uint64_t> engram_mults_;
    std::vector<uint32_t> engram_offs_, engram_primes_;
    uint32_t engram_pad_id_ = 120002u;
    const GgufTensor *engram_table_ = nullptr;
    size_t engram_table_rb_ = 0u;

    const GgufTensor *embd_ = nullptr;
    size_t embd_rb_ = 0u;
    std::vector<float> out_norm_, hc_head_fn_, hc_head_base_, hc_head_scale_;
    std::vector<LayerW> layers_;
    uint32_t run_lm_head_ = 0u, n_hot_ = 0u;
    std::array<std::unique_ptr<SeqState>, kMaxBatchSlots> seqs_{};
};

} // namespace moduqb2
