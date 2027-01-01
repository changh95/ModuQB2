// SPDX-License-Identifier: Apache-2.0
// Full 52-layer Muse-Glimmer-1.5-30B-Uncensored 4-chip TP=4 bare-metal Blackhole decoder.
#include "bh_glimmer.h"
#include "bh_gsq_abi.h"
#include "bh_gsq_device.h"
#include "bh_gsq_quant.h"
#include "brisc_bh_gsq.inc"
#include "safetensors.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace bh_gsq {
namespace {

constexpr uint32_t kNumChips = 4u;
constexpr uint32_t kLayers = 52u;
constexpr uint32_t kHidden = 6656u;
constexpr uint32_t kInter = 19968u;
constexpr uint32_t kInterShard = kInter / kNumChips;               // 4992
constexpr uint32_t kNumQHeads = 32u;
constexpr uint32_t kQHeadsShard = kNumQHeads / kNumChips;          // 8
constexpr uint32_t kNumKVHeads = 2u;
constexpr uint32_t kHeadDim = 128u;
constexpr uint32_t kQShardRows = kQHeadsShard * kHeadDim;          // 1024
constexpr uint32_t kKVRows = kNumKVHeads * kHeadDim;               // 256
constexpr uint32_t kQKVGateRows = kQShardRows * 2u + kKVRows * 2u; // 2560
constexpr uint32_t kGateUpRows = kInterShard * 2u;                 // 9984
constexpr uint32_t kVocab = 202048u;
constexpr uint32_t kVocabShard = kVocab / kNumChips;               // 50512
constexpr uint32_t kRunsPerLayer = 4u;
constexpr uint32_t kTotalRuns = kLayers * kRunsPerLayer + 1u;      // 209
constexpr uint32_t kSlideWindow = 2048u;
constexpr uint32_t kMaxSeqLen = 8192u;
constexpr float kRmsEps = 1e-5f;
constexpr float kPostNormEps = 1e-8f;
constexpr float kQkScale = 3.87f;
constexpr float kRopeTheta = 500000.0f;
constexpr float kOutMult = 0.19611613513818404f;
constexpr float kSoftcap = 20.0f;
constexpr uint32_t kEosId = 200001u;
constexpr uint32_t kEomId = 200007u, kEotId = 200008u;

struct RunMeta {
    uint32_t rows;
    uint32_t k;
    uint32_t fmt;
    uint64_t chip_offset;
    uint64_t chip_bytes;
};

struct MetaHeader {
    char magic[8];
    uint32_t version;
    uint32_t layers;
    uint32_t total_runs;
    uint32_t reserved;
    char hf_dir[512];
    char preset[64];
};

static inline bool is_sliding_layer(uint32_t l) {
    return (l % 4u) != 3u;
}

static inline void rms_norm(const float *x, const float *w, float *y, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = 1.0f / std::sqrt(float(ss / double(n)) + eps);
    if (w) {
        for (uint32_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    } else {
        for (uint32_t i = 0; i < n; ++i) y[i] = x[i] * inv;
    }
}

static inline void rms_norm_to_bf16(const float *x, const float *w, uint16_t *y_bf16, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = 1.0f / std::sqrt(float(ss / double(n)) + eps);
    if (w) {
        for (uint32_t i = 0; i < n; ++i) y_bf16[i] = f32_to_bf16(x[i] * inv * w[i]);
    } else {
        for (uint32_t i = 0; i < n; ++i) y_bf16[i] = f32_to_bf16(x[i] * inv);
    }
}

static inline void rms_norm_head_inplace(float *v, uint32_t d, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < d; ++i) ss += v[i] * v[i];
    const float inv = 1.0f / std::sqrt(ss / float(d) + eps);
    for (uint32_t i = 0; i < d; ++i) v[i] *= inv;
}

static inline void apply_rope_half(float *v, uint32_t d, const float *cos_row, const float *sin_row) {
    const uint32_t half = d / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        const float x0 = v[i];
        const float x1 = v[i + half];
        const float c = cos_row[i];
        const float s = sin_row[i];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x1 * c + x0 * s;
    }
}

static std::vector<uint8_t> pack_matrix_slice_bf16(const uint16_t *src_bf16, uint64_t src_stride,
                                                   uint32_t row0, uint32_t rows,
                                                   uint32_t col0, uint32_t k,
                                                   uint32_t fmt, bool gsq_opt) {
    const uint32_t n_strips = rows / 16u;
    const uint32_t sbytes = bh_strip_bytes(fmt, k);
    std::vector<uint8_t> out(size_t(n_strips) * sbytes);

    const uint32_t n_threads = std::min<uint32_t>(16u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
    std::atomic<uint32_t> next_strip{0u};
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (uint32_t tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&]() {
            std::vector<float> buf(16u * size_t(k));
            for (;;) {
                uint32_t st = next_strip.fetch_add(1u, std::memory_order_relaxed);
                if (st >= n_strips) break;
                for (uint32_t r = 0; r < 16u; ++r) {
                    const uint16_t *srow = src_bf16 + size_t(row0 + st * 16u + r) * src_stride + col0;
                    float *drow = buf.data() + size_t(r) * k;
                    for (uint32_t c = 0; c < k; ++c) drow[c] = bf16_to_f32(srow[c]);
                }
                std::vector<uint8_t> sp;
                if (fmt == BH_FMT_BFP8) sp = pack_strip_bfp8(buf.data(), k);
                else if (fmt == BH_FMT_BFP4) sp = pack_strip_bfp4(buf.data(), k, gsq_opt);
                else if (fmt == BH_FMT_BFP2) sp = pack_strip_bfp2(buf.data(), k, gsq_opt);
                else sp = pack_strip_bf16(buf.data(), k);
                std::memcpy(out.data() + size_t(st) * sbytes, sp.data(), sbytes);
            }
        });
    }
    for (auto &w : workers) w.join();
    return out;
}

static std::vector<float> read_norm_1d(const SafetensorsCheckpoint &ckpt, const std::string &name, bool add_one) {
    const SafetensorsTensor *t = ckpt.tensor(name);
    if (!t || t->shape.size() != 1 || t->shape[0] != kHidden) {
        throw std::runtime_error("Missing or invalid norm tensor: " + name);
    }
    std::vector<float> out(kHidden);
    if (t->dtype == "BF16") {
        const auto *src = reinterpret_cast<const uint16_t *>(t->data);
        for (uint32_t i = 0; i < kHidden; ++i) out[i] = bf16_to_f32(src[i]) + (add_one ? 1.0f : 0.0f);
    } else if (t->dtype == "F32") {
        const auto *src = reinterpret_cast<const float *>(t->data);
        for (uint32_t i = 0; i < kHidden; ++i) out[i] = src[i] + (add_one ? 1.0f : 0.0f);
    } else {
        throw std::runtime_error("Unsupported norm dtype " + t->dtype + " for " + name);
    }
    return out;
}

static double qtype_sens(const std::string &qt) {
    if (qt == "Q8_0" || qt == "BF16") return 10.0;
    if (qt == "Q6_K") return 8.0;
    if (qt == "Q5_K" || qt == "Q5_0") return 7.0;
    if (qt == "Q4_K" || qt == "IQ4_XS" || qt == "IQ4_NL") return 6.0;
    if (qt == "Q3_K" || qt == "IQ3_S") return 4.5;
    if (qt == "IQ3_XXS") return 3.2;
    if (qt == "Q2_K" || qt == "IQ2_S") return 2.2;
    if (qt == "IQ2_XS") return 1.7;
    if (qt == "IQ2_XXS") return 1.3;
    return 1.0;
}

static void choose_rco_mlp_formats(const std::string &rco_alloc_path, double target_bpw,
                                   std::array<uint32_t, kLayers> &gu_fmt,
                                   std::array<uint32_t, kLayers> &down_fmt) {
    gu_fmt.fill(BH_FMT_BFP4);
    down_fmt.fill(BH_FMT_BFP4);
    if (rco_alloc_path.empty()) {
        for (uint32_t l = 4; l < kLayers - 4; ++l) {
            gu_fmt[l] = BH_FMT_BFP2;
            if (l >= 8 && l < kLayers - 8 && (l % 2 == 0)) down_fmt[l] = BH_FMT_BFP2;
        }
        return;
    }
    std::ifstream f(rco_alloc_path);
    if (!f) throw std::runtime_error("Cannot open RCO alloc file: " + rco_alloc_path);
    std::vector<RcoTensorEntry> entries;
    std::string line;
    while (std::getline(f, line)) {
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string name = line.substr(0, colon);
        std::string qt = line.substr(colon + 1);
        while (!qt.empty() && (qt.front() == ' ' || qt.front() == '\t')) qt.erase(qt.begin());
        while (!qt.empty() && (qt.back() == ' ' || qt.back() == '\r' || qt.back() == '\n')) qt.pop_back();
        uint64_t r = 0, c = 0;
        if (name.find("ffn_gate.weight") != std::string::npos || name.find("ffn_up.weight") != std::string::npos) {
            r = kInter; c = kHidden;
        } else if (name.find("ffn_down.weight") != std::string::npos) {
            r = kHidden; c = kInter;
        } else continue;
        entries.push_back({name, qt, r, c, qtype_sens(qt), 0});
    }
    solve_rco_allocation(entries, target_bpw, false);
    std::array<uint32_t, kLayers> g_f{}, u_f{};
    g_f.fill(BH_FMT_BFP2);
    u_f.fill(BH_FMT_BFP2);
    down_fmt.fill(BH_FMT_BFP2);
    for (const auto &e : entries) {
        uint32_t l = 0;
        if (std::sscanf(e.name.c_str(), "blk.%u.", &l) == 1 && l < kLayers) {
            uint32_t fmt = (e.assigned_fmt == BH_FMT_BFP8) ? BH_FMT_BFP4 : e.assigned_fmt;
            if (e.name.find("ffn_gate") != std::string::npos) g_f[l] = fmt;
            else if (e.name.find("ffn_up") != std::string::npos) u_f[l] = fmt;
            else if (e.name.find("ffn_down") != std::string::npos) down_fmt[l] = fmt;
        }
    }
    for (uint32_t l = 0; l < kLayers; ++l) {
        gu_fmt[l] = (g_f[l] == BH_FMT_BFP4 || u_f[l] == BH_FMT_BFP4) ? BH_FMT_BFP4 : BH_FMT_BFP2;
    }
    gu_fmt[0] = BH_FMT_BFP4; down_fmt[0] = BH_FMT_BFP4;
    gu_fmt[kLayers - 1] = BH_FMT_BFP4; down_fmt[kLayers - 1] = BH_FMT_BFP4;
}

class SpinBarrier {
  public:
    explicit SpinBarrier(uint32_t count) : count_(count) {}
    void arrive_and_wait() {
        uint32_t gen = gen_.load(std::memory_order_acquire);
        if (arrived_.fetch_add(1u, std::memory_order_acq_rel) + 1u == count_) {
            arrived_.store(0u, std::memory_order_relaxed);
            gen_.store(gen + 1u, std::memory_order_release);
        } else {
            while (gen_.load(std::memory_order_acquire) == gen) {
                __builtin_ia32_pause();
            }
        }
    }
  private:
    uint32_t count_;
    std::atomic<uint32_t> arrived_{0u};
    std::atomic<uint32_t> gen_{0u};
};

} // namespace

void glimmer_pack_checkpoint(const std::string &hf_dir, const std::string &out_dir, const std::string &preset,
                             const std::string &rco_alloc_path) {
    auto t_start = std::chrono::steady_clock::now();
    std::filesystem::create_directories(out_dir);
    std::printf("=== Packing Muse-Glimmer-1.5-30B [%s] -> %s ===\n", preset.c_str(), out_dir.c_str());

    SafetensorsCheckpoint ckpt(hf_dir.c_str());
    std::array<uint32_t, kLayers> gu_fmt{}, down_fmt{};
    if (preset == "bfp4") {
        gu_fmt.fill(BH_FMT_BFP4);
        down_fmt.fill(BH_FMT_BFP4);
    } else if (preset == "rco35") {
        choose_rco_mlp_formats(rco_alloc_path, 3.20, gu_fmt, down_fmt);
    } else if (preset == "rco30") {
        choose_rco_mlp_formats(rco_alloc_path, 2.75, gu_fmt, down_fmt);
    } else {
        throw std::runtime_error("Unknown preset (use bfp4, rco35, rco30): " + preset);
    }

    int n_bfp2_gu = 0, n_bfp2_dn = 0;
    for (uint32_t l = 0; l < kLayers; ++l) {
        if (gu_fmt[l] == BH_FMT_BFP2) ++n_bfp2_gu;
        if (down_fmt[l] == BH_FMT_BFP2) ++n_bfp2_dn;
    }
    std::printf("  Attention QKVGate/O + LMHead: BFP8_b (42.5 dB lossless)\n");
    std::printf("  MLP GateUp: %d BFP4_b / %d BFP2_b GSQ | MLP Down: %d BFP4_b / %d BFP2_b GSQ\n",
                int(kLayers) - n_bfp2_gu, n_bfp2_gu, int(kLayers) - n_bfp2_dn, n_bfp2_dn);

    std::array<std::ofstream, kNumChips> chip_files;
    std::array<uint64_t, kNumChips> chip_pos{};
    for (uint32_t c = 0; c < kNumChips; ++c) {
        std::string p = out_dir + "/chip" + std::to_string(c) + ".bin";
        chip_files[c].open(p, std::ios::binary | std::ios::trunc);
        if (!chip_files[c]) throw std::runtime_error("Cannot open for write: " + p);
    }

    std::vector<RunMeta> runs(kTotalRuns);
    std::vector<float> norms_blob;
    norms_blob.reserve((kLayers * 4u + 1u) * kHidden);

    auto get_bf16_tensor = [&](const std::string &name, uint64_t exp_r, uint64_t exp_c) -> const uint16_t * {
        const SafetensorsTensor *t = ckpt.tensor(name);
        if (!t || t->dtype != "BF16" || t->shape.size() != 2 || t->shape[0] != exp_r || t->shape[1] != exp_c) {
            throw std::runtime_error("Invalid tensor " + name);
        }
        return reinterpret_cast<const uint16_t *>(t->data);
    };

    for (uint32_t l = 0; l < kLayers; ++l) {
        const std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
        auto in_ln = read_norm_1d(ckpt, pfx + "input_layernorm.weight", true);
        auto pa_ln = read_norm_1d(ckpt, pfx + "post_attention_layernorm.weight", true);
        auto pf_ln = read_norm_1d(ckpt, pfx + "pre_feedforward_layernorm.weight", true);
        auto po_ln = read_norm_1d(ckpt, pfx + "post_feedforward_layernorm.weight", true);
        norms_blob.insert(norms_blob.end(), in_ln.begin(), in_ln.end());
        norms_blob.insert(norms_blob.end(), pa_ln.begin(), pa_ln.end());
        norms_blob.insert(norms_blob.end(), pf_ln.begin(), pf_ln.end());
        norms_blob.insert(norms_blob.end(), po_ln.begin(), po_ln.end());

        const uint16_t *wq = get_bf16_tensor(pfx + "self_attn.q_proj.weight", kNumQHeads * kHeadDim, kHidden);
        const uint16_t *wg = get_bf16_tensor(pfx + "self_attn.gate_proj.weight", kNumQHeads * kHeadDim, kHidden);
        const uint16_t *wk = get_bf16_tensor(pfx + "self_attn.k_proj.weight", kKVRows, kHidden);
        const uint16_t *wv = get_bf16_tensor(pfx + "self_attn.v_proj.weight", kKVRows, kHidden);
        auto pk = pack_matrix_slice_bf16(wk, kHidden, 0, kKVRows, 0, kHidden, BH_FMT_BFP8, false);
        auto pv = pack_matrix_slice_bf16(wv, kHidden, 0, kKVRows, 0, kHidden, BH_FMT_BFP8, false);
        const uint32_t r0 = l * 4u + 0u;
        runs[r0] = {kQKVGateRows, kHidden, BH_FMT_BFP8, chip_pos[0], 0};
        for (uint32_t c = 0; c < kNumChips; ++c) {
            auto pq = pack_matrix_slice_bf16(wq, kHidden, c * kQShardRows, kQShardRows, 0, kHidden, BH_FMT_BFP8, false);
            auto pg = pack_matrix_slice_bf16(wg, kHidden, c * kQShardRows, kQShardRows, 0, kHidden, BH_FMT_BFP8, false);
            chip_files[c].write(reinterpret_cast<const char *>(pq.data()), std::streamsize(pq.size()));
            chip_files[c].write(reinterpret_cast<const char *>(pg.data()), std::streamsize(pg.size()));
            chip_files[c].write(reinterpret_cast<const char *>(pk.data()), std::streamsize(pk.size()));
            chip_files[c].write(reinterpret_cast<const char *>(pv.data()), std::streamsize(pv.size()));
            uint64_t bytes = pq.size() + pg.size() + pk.size() + pv.size();
            chip_pos[c] += bytes;
            runs[r0].chip_bytes = bytes;
        }

        const uint16_t *wo = get_bf16_tensor(pfx + "self_attn.o_proj.weight", kHidden, kNumQHeads * kHeadDim);
        const uint32_t r1 = l * 4u + 1u;
        runs[r1] = {kHidden, kQShardRows, BH_FMT_BFP8, chip_pos[0], 0};
        for (uint32_t c = 0; c < kNumChips; ++c) {
            auto po = pack_matrix_slice_bf16(wo, kNumQHeads * kHeadDim, 0, kHidden, c * kQShardRows, kQShardRows, BH_FMT_BFP8, false);
            chip_files[c].write(reinterpret_cast<const char *>(po.data()), std::streamsize(po.size()));
            chip_pos[c] += po.size();
            runs[r1].chip_bytes = po.size();
        }

        const uint16_t *wmg = get_bf16_tensor(pfx + "mlp.gate_proj.weight", kInter, kHidden);
        const uint16_t *wmu = get_bf16_tensor(pfx + "mlp.up_proj.weight", kInter, kHidden);
        const uint32_t r2 = l * 4u + 2u;
        runs[r2] = {kGateUpRows, kHidden, gu_fmt[l], chip_pos[0], 0};
        for (uint32_t c = 0; c < kNumChips; ++c) {
            auto pmg = pack_matrix_slice_bf16(wmg, kHidden, c * kInterShard, kInterShard, 0, kHidden, gu_fmt[l], true);
            auto pmu = pack_matrix_slice_bf16(wmu, kHidden, c * kInterShard, kInterShard, 0, kHidden, gu_fmt[l], true);
            chip_files[c].write(reinterpret_cast<const char *>(pmg.data()), std::streamsize(pmg.size()));
            chip_files[c].write(reinterpret_cast<const char *>(pmu.data()), std::streamsize(pmu.size()));
            uint64_t bytes = pmg.size() + pmu.size();
            chip_pos[c] += bytes;
            runs[r2].chip_bytes = bytes;
        }

        const uint16_t *wmd = get_bf16_tensor(pfx + "mlp.down_proj.weight", kHidden, kInter);
        const uint32_t r3 = l * 4u + 3u;
        runs[r3] = {kHidden, kInterShard, down_fmt[l], chip_pos[0], 0};
        for (uint32_t c = 0; c < kNumChips; ++c) {
            auto pmd = pack_matrix_slice_bf16(wmd, kInter, 0, kHidden, c * kInterShard, kInterShard, down_fmt[l], true);
            chip_files[c].write(reinterpret_cast<const char *>(pmd.data()), std::streamsize(pmd.size()));
            chip_pos[c] += pmd.size();
            runs[r3].chip_bytes = pmd.size();
        }

        if ((l + 1u) % 13u == 0u || l == 0u) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            std::printf("  Packed layer %2u / %u (%.2f GB/chip, %.1fs)\n", l + 1u, kLayers, double(chip_pos[0]) / 1e9, dt);
            std::fflush(stdout);
        }
    }

    auto final_ln = read_norm_1d(ckpt, "model.language_model.norm.weight", false);
    norms_blob.insert(norms_blob.end(), final_ln.begin(), final_ln.end());

    const uint16_t *wlm = get_bf16_tensor("lm_head.weight", kVocab, kHidden);
    const uint32_t r_lm = kLayers * 4u;
    runs[r_lm] = {kVocabShard, kHidden, BH_FMT_BFP8, chip_pos[0], 0};
    for (uint32_t c = 0; c < kNumChips; ++c) {
        auto plm = pack_matrix_slice_bf16(wlm, kHidden, c * kVocabShard, kVocabShard, 0, kHidden, BH_FMT_BFP8, false);
        chip_files[c].write(reinterpret_cast<const char *>(plm.data()), std::streamsize(plm.size()));
        chip_pos[c] += plm.size();
        runs[r_lm].chip_bytes = plm.size();
    }
    for (auto &cf : chip_files) cf.close();

    MetaHeader hdr{};
    std::memcpy(hdr.magic, "BHGLIM01", 8);
    hdr.version = 1u;
    hdr.layers = kLayers;
    hdr.total_runs = kTotalRuns;
    std::snprintf(hdr.hf_dir, sizeof(hdr.hf_dir), "%s", hf_dir.c_str());
    std::snprintf(hdr.preset, sizeof(hdr.preset), "%s", preset.c_str());

    std::ofstream mf(out_dir + "/meta.bin", std::ios::binary | std::ios::trunc);
    mf.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    mf.write(reinterpret_cast<const char *>(runs.data()), std::streamsize(runs.size() * sizeof(RunMeta)));
    mf.write(reinterpret_cast<const char *>(norms_blob.data()), std::streamsize(norms_blob.size() * sizeof(float)));
    mf.close();

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("=== Pack Complete: %.2f GB/chip (%.2f GB total across 4 chips) in %.1fs ===\n",
                double(chip_pos[0]) / 1e9, double(chip_pos[0]) * 4.0 / 1e9, dt);
}

class Glimmer4ChipEngine {
  public:
    explicit Glimmer4ChipEngine(const std::string &cache_dir) {
        auto t0 = std::chrono::steady_clock::now();
        std::ifstream mf(cache_dir + "/meta.bin", std::ios::binary);
        if (!mf) throw std::runtime_error("Cannot open " + cache_dir + "/meta.bin");
        mf.read(reinterpret_cast<char *>(&hdr_), sizeof(hdr_));
        if (std::memcmp(hdr_.magic, "BHGLIM01", 8) != 0) throw std::runtime_error("Invalid meta.bin magic");
        runs_.resize(hdr_.total_runs);
        mf.read(reinterpret_cast<char *>(runs_.data()), std::streamsize(runs_.size() * sizeof(RunMeta)));
        norms_.resize((kLayers * 4u + 1u) * kHidden);
        mf.read(reinterpret_cast<char *>(norms_.data()), std::streamsize(norms_.size() * sizeof(float)));

        std::string embed_shard = std::string(hdr_.hf_dir) + "/model-00002-of-00012.safetensors";
        embed_ckpt_ = std::make_unique<SafetensorsCheckpoint>(std::vector<std::string>{embed_shard});
        const SafetensorsTensor *et = embed_ckpt_->tensor("model.language_model.embed_tokens.weight");
        if (!et || et->dtype != "BF16") throw std::runtime_error("embed_tokens.weight not found");
        embed_bf16_ = reinterpret_cast<const uint16_t *>(et->data);

        rope_cos_.resize(size_t(kMaxSeqLen) * (kHeadDim / 2u));
        rope_sin_.resize(size_t(kMaxSeqLen) * (kHeadDim / 2u));
        double inv_freq[kHeadDim / 2u];
        for (uint32_t i = 0; i < kHeadDim / 2u; ++i) {
            inv_freq[i] = 1.0 / std::pow(double(kRopeTheta), double(2u * i) / double(kHeadDim));
        }
        for (uint32_t pos = 0; pos < kMaxSeqLen; ++pos) {
            for (uint32_t i = 0; i < kHeadDim / 2u; ++i) {
                double ang = double(pos) * inv_freq[i];
                rope_cos_[size_t(pos) * (kHeadDim / 2u) + i] = float(std::cos(ang));
                rope_sin_[size_t(pos) * (kHeadDim / 2u) + i] = float(std::sin(ang));
            }
        }

        std::vector<std::thread> loaders;
        std::atomic<int> err_flag{0};
        std::string err_msg;
        for (uint32_t c = 0; c < kNumChips; ++c) {
            loaders.emplace_back([&, c]() {
                try {
                    devs_[c] = std::make_unique<BlackholeDevice>(c);
                    devs_[c]->load_firmware(brisc_bh_gsq_bin, sizeof(brisc_bh_gsq_bin));
                    devs_[c]->reset_dram_allocator();

                    std::ifstream cf(cache_dir + "/chip" + std::to_string(c) + ".bin", std::ios::binary);
                    if (!cf) throw std::runtime_error("Missing chip" + std::to_string(c) + ".bin");
                    std::vector<uint8_t> buf;
                    for (uint32_t r = 0; r < kTotalRuns; ++r) {
                        const auto &rm = runs_[r];
                        buf.resize(rm.chip_bytes);
                        cf.read(reinterpret_cast<char *>(buf.data()), std::streamsize(rm.chip_bytes));
                        devs_[c]->upload_matrix_strips(r, rm.rows, rm.k, rm.fmt, buf.data());
                    }
                } catch (const std::exception &ex) {
                    if (err_flag.exchange(1) == 0) err_msg = ex.what();
                }
            });
        }
        for (auto &th : loaders) th.join();
        if (err_flag.load()) throw std::runtime_error("Chip load failed: " + err_msg);

        for (uint32_t c = 0; c < kNumChips; ++c) {
            kv_k_[c].resize(size_t(kLayers) * kMaxSeqLen * kHeadDim, 0.0f);
            kv_v_[c].resize(size_t(kLayers) * kMaxSeqLen * kHeadDim, 0.0f);
            qkvg_[c].resize(kQKVGateRows);
            o_part_[c].resize(kHidden);
            gu_[c].resize(kGateUpRows);
            d_part_[c].resize(kHidden);
            logits_[c].resize(kVocabShard);
            attn_bf16_[c].resize(kQShardRows);
            mlp_bf16_[c].resize(kInterShard);
        }
        x_.resize(kHidden);
        h_bf16_.resize(kHidden);

        for (uint32_t c = 0; c < kNumChips; ++c) {
            workers_[c] = std::thread([this, c]() { worker_loop(c); });
        }

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[Glimmer4Chip] Loaded [%s] across 4 Blackhole chips (%.2f GB/chip) in %.2fs -> READY\n",
                     hdr_.preset, double(devs_[0]->dram_used_bytes()) / 1e9, dt);
    }

    ~Glimmer4ChipEngine() {
        stop_flag_.store(true, std::memory_order_release);
        start_seq_.fetch_add(1u, std::memory_order_release);
        for (uint32_t c = 0; c < kNumChips; ++c) {
            if (workers_[c].joinable()) workers_[c].join();
            if (devs_[c]) devs_[c]->park();
        }
    }

    void reset_kv() { cur_pos_ = 0u; }

    uint32_t forward_token(uint32_t tok_id, bool need_logits, float temperature, float top_p, std::mt19937 &rng) {
        if (cur_pos_ >= kMaxSeqLen) throw std::runtime_error("Sequence exceeds kMaxSeqLen");
        if (tok_id >= kVocab) tok_id = 0u;

        const uint16_t *erow = embed_bf16_ + size_t(tok_id) * kHidden;
        for (uint32_t i = 0; i < kHidden; ++i) x_[i] = bf16_to_f32(erow[i]);
        rms_norm(x_.data(), nullptr, x_.data(), kHidden, kRmsEps);
        rms_norm_to_bf16(x_.data(), norm_ptr(0, 0), h_bf16_.data(), kHidden, kRmsEps);

        step_pos_ = cur_pos_;
        step_need_logits_ = need_logits;
        step_done_.store(0u, std::memory_order_relaxed);
        start_seq_.fetch_add(1u, std::memory_order_release);

        while (step_done_.load(std::memory_order_acquire) < kNumChips) {
            __builtin_ia32_pause();
        }
        ++cur_pos_;

        if (!need_logits) return 0u;
        return sample_from_logits(temperature, top_p, rng);
    }

  private:
    const float *norm_ptr(uint32_t l, uint32_t which) const {
        return norms_.data() + (size_t(l) * 4u + which) * kHidden;
    }
    const float *final_norm_ptr() const {
        return norms_.data() + size_t(kLayers) * 4u * kHidden;
    }

    void worker_loop(uint32_t c) {
        uint32_t last_seq = 0u;
        std::vector<float> scores(kMaxSeqLen);
        std::vector<float> attn_out(kQShardRows);
        const float attn_scale = kQkScale / std::sqrt(float(kHeadDim));

        for (;;) {
            uint32_t seq;
            while ((seq = start_seq_.load(std::memory_order_acquire)) == last_seq) {
                __builtin_ia32_pause();
            }
            if (stop_flag_.load(std::memory_order_acquire)) return;
            last_seq = seq;

            const uint32_t pos = step_pos_;
            const uint32_t kv_h = c / 2u;

            for (uint32_t l = 0; l < kLayers; ++l) {
                devs_[c]->exec_run_fast(l * 4u + 0u, h_bf16_.data(), kHidden, qkvg_[c].data(), kQKVGateRows);

                float *q = qkvg_[c].data();
                const float *ag = qkvg_[c].data() + kQShardRows;
                float *k_h = qkvg_[c].data() + 2u * kQShardRows + kv_h * kHeadDim;
                const float *v_h = qkvg_[c].data() + 2u * kQShardRows + kKVRows + kv_h * kHeadDim;

                rms_norm_head_inplace(k_h, kHeadDim, kRmsEps);
                const bool sliding = is_sliding_layer(l);
                const float *rc = rope_cos_.data() + size_t(pos) * (kHeadDim / 2u);
                const float *rs = rope_sin_.data() + size_t(pos) * (kHeadDim / 2u);
                if (sliding) apply_rope_half(k_h, kHeadDim, rc, rs);

                float *kc_base = kv_k_[c].data() + size_t(l) * kMaxSeqLen * kHeadDim;
                float *vc_base = kv_v_[c].data() + size_t(l) * kMaxSeqLen * kHeadDim;
                std::memcpy(kc_base + size_t(pos) * kHeadDim, k_h, kHeadDim * sizeof(float));
                std::memcpy(vc_base + size_t(pos) * kHeadDim, v_h, kHeadDim * sizeof(float));

                const uint32_t t0 = (sliding && pos >= kSlideWindow) ? (pos - kSlideWindow + 1u) : 0u;
                const uint32_t t_len = pos - t0 + 1u;

                for (uint32_t h = 0; h < kQHeadsShard; ++h) {
                    float *qh = q + h * kHeadDim;
                    rms_norm_head_inplace(qh, kHeadDim, kRmsEps);
                    if (sliding) apply_rope_half(qh, kHeadDim, rc, rs);

                    float max_s = -1e30f;
                    for (uint32_t ti = 0; ti < t_len; ++ti) {
                        const float *kt = kc_base + size_t(t0 + ti) * kHeadDim;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < kHeadDim; ++d) dot += qh[d] * kt[d];
                        float s = dot * attn_scale;
                        scores[ti] = s;
                        if (s > max_s) max_s = s;
                    }
                    float sum_e = 0.0f;
                    for (uint32_t ti = 0; ti < t_len; ++ti) {
                        float e = std::exp(scores[ti] - max_s);
                        scores[ti] = e;
                        sum_e += e;
                    }
                    const float inv_e = 1.0f / sum_e;
                    float *oh = attn_out.data() + h * kHeadDim;
                    std::memset(oh, 0, kHeadDim * sizeof(float));
                    for (uint32_t ti = 0; ti < t_len; ++ti) {
                        const float p = scores[ti] * inv_e;
                        const float *vt = vc_base + size_t(t0 + ti) * kHeadDim;
                        for (uint32_t d = 0; d < kHeadDim; ++d) oh[d] += p * vt[d];
                    }
                }
                for (uint32_t i = 0; i < kQShardRows; ++i) {
                    const float sig = 1.0f / (1.0f + std::exp(-ag[i]));
                    attn_bf16_[c][i] = f32_to_bf16(attn_out[i] * sig);
                }

                devs_[c]->exec_run_fast(l * 4u + 1u, attn_bf16_[c].data(), kQShardRows, o_part_[c].data(), kHidden);
                bar_.arrive_and_wait();

                if (c == 0u) {
                    float o_sum[kHidden];
                    for (uint32_t i = 0; i < kHidden; ++i) {
                        o_sum[i] = o_part_[0][i] + o_part_[1][i] + o_part_[2][i] + o_part_[3][i];
                    }
                    rms_norm(o_sum, norm_ptr(l, 1), o_sum, kHidden, kPostNormEps);
                    for (uint32_t i = 0; i < kHidden; ++i) x_[i] += o_sum[i];
                    rms_norm_to_bf16(x_.data(), norm_ptr(l, 2), h_bf16_.data(), kHidden, kRmsEps);
                }
                bar_.arrive_and_wait();

                devs_[c]->exec_run_fast(l * 4u + 2u, h_bf16_.data(), kHidden, gu_[c].data(), kGateUpRows);
                const float *mg = gu_[c].data();
                const float *mu = gu_[c].data() + kInterShard;
                for (uint32_t i = 0; i < kInterShard; ++i) {
                    const float g = mg[i];
                    const float silu = g / (1.0f + std::exp(-g));
                    mlp_bf16_[c][i] = f32_to_bf16(silu * mu[i]);
                }

                devs_[c]->exec_run_fast(l * 4u + 3u, mlp_bf16_[c].data(), kInterShard, d_part_[c].data(), kHidden);
                bar_.arrive_and_wait();

                if (c == 0u) {
                    float d_sum[kHidden];
                    for (uint32_t i = 0; i < kHidden; ++i) {
                        d_sum[i] = d_part_[0][i] + d_part_[1][i] + d_part_[2][i] + d_part_[3][i];
                    }
                    rms_norm(d_sum, norm_ptr(l, 3), d_sum, kHidden, kPostNormEps);
                    for (uint32_t i = 0; i < kHidden; ++i) x_[i] += d_sum[i];
                    if (l + 1u < kLayers) {
                        rms_norm_to_bf16(x_.data(), norm_ptr(l + 1u, 0), h_bf16_.data(), kHidden, kRmsEps);
                    } else if (step_need_logits_) {
                        rms_norm_to_bf16(x_.data(), final_norm_ptr(), h_bf16_.data(), kHidden, kRmsEps);
                    }
                }
                bar_.arrive_and_wait();
            }

            if (step_need_logits_) {
                devs_[c]->exec_run_fast(kLayers * 4u, h_bf16_.data(), kHidden, logits_[c].data(), kVocabShard);
            }
            step_done_.fetch_add(1u, std::memory_order_release);
        }
    }

    uint32_t sample_from_logits(float temperature, float top_p, std::mt19937 &rng) {
        const float pre_scale = kOutMult / kSoftcap;
        if (temperature <= 1e-5f) {
            float best_v = -1e30f;
            uint32_t best_id = 0u;
            for (uint32_t c = 0; c < kNumChips; ++c) {
                const float *lg = logits_[c].data();
                for (uint32_t i = 0; i < kVocabShard; ++i) {
                    if (lg[i] > best_v) {
                        best_v = lg[i];
                        best_id = c * kVocabShard + i;
                    }
                }
            }
            return best_id;
        }
        struct Cand { float val; uint32_t id; };
        std::vector<Cand> top;
        top.reserve(256);
        float max_v = -1e30f;
        for (uint32_t c = 0; c < kNumChips; ++c) {
            const float *lg = logits_[c].data();
            for (uint32_t i = 0; i < kVocabShard; ++i) {
                float v = kSoftcap * std::tanh(lg[i] * pre_scale);
                if (v > max_v) max_v = v;
            }
        }
        const float thresh = max_v - 12.0f * temperature;
        for (uint32_t c = 0; c < kNumChips; ++c) {
            const float *lg = logits_[c].data();
            for (uint32_t i = 0; i < kVocabShard; ++i) {
                float v = kSoftcap * std::tanh(lg[i] * pre_scale);
                if (v >= thresh) top.push_back({v, c * kVocabShard + i});
            }
        }
        std::sort(top.begin(), top.end(), [](const Cand &a, const Cand &b) { return a.val > b.val; });
        if (top.size() > 128u) top.resize(128u);
        double sum = 0.0;
        std::vector<double> probs(top.size());
        for (size_t i = 0; i < top.size(); ++i) {
            probs[i] = std::exp(double(top[i].val - top[0].val) / double(temperature));
            sum += probs[i];
        }
        double cum = 0.0;
        size_t cut = top.size();
        for (size_t i = 0; i < top.size(); ++i) {
            probs[i] /= sum;
            cum += probs[i];
            if (cum >= double(top_p)) { cut = i + 1; break; }
        }
        std::uniform_real_distribution<double> u01(0.0, cum);
        double r = u01(rng);
        double acc = 0.0;
        for (size_t i = 0; i < cut; ++i) {
            acc += probs[i];
            if (r <= acc) return top[i].id;
        }
        return top[0].id;
    }

    MetaHeader hdr_{};
    std::vector<RunMeta> runs_;
    std::vector<float> norms_;
    std::unique_ptr<SafetensorsCheckpoint> embed_ckpt_;
    const uint16_t *embed_bf16_ = nullptr;
    std::vector<float> rope_cos_, rope_sin_;

    std::array<std::unique_ptr<BlackholeDevice>, kNumChips> devs_;
    std::array<std::thread, kNumChips> workers_;
    SpinBarrier bar_{kNumChips};
    std::atomic<uint32_t> start_seq_{0u};
    std::atomic<uint32_t> step_done_{0u};
    std::atomic<bool> stop_flag_{false};

    uint32_t cur_pos_ = 0u;
    uint32_t step_pos_ = 0u;
    bool step_need_logits_ = false;

    std::vector<float> x_;
    std::vector<uint16_t> h_bf16_;
    std::array<std::vector<float>, kNumChips> kv_k_, kv_v_, qkvg_, o_part_, gu_, d_part_, logits_;
    std::array<std::vector<uint16_t>, kNumChips> attn_bf16_, mlp_bf16_;
};

int cmd_glimmer_run(const std::string &cache_dir, const std::vector<uint32_t> &prompt_tokens,
                    const GlimmerGenParams &params, bool daemon_mode) {
    Glimmer4ChipEngine engine(cache_dir);
    std::mt19937 rng(params.seed);

    if (!daemon_mode) {
        if (prompt_tokens.empty()) throw std::runtime_error("Empty prompt tokens");
        engine.reset_kv();
        auto t0 = std::chrono::steady_clock::now();
        uint32_t next_tok = 0u;
        for (size_t i = 0; i < prompt_tokens.size(); ++i) {
            bool last = (i + 1u == prompt_tokens.size());
            next_tok = engine.forward_token(prompt_tokens[i], last, params.temperature, params.top_p, rng);
        }
        auto t1 = std::chrono::steady_clock::now();
        double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::vector<uint32_t> gen;
        gen.push_back(next_tok);
        auto td0 = std::chrono::steady_clock::now();
        for (uint32_t s = 1u; s < params.max_new_tokens; ++s) {
            if (next_tok == kEosId || next_tok == kEomId || next_tok == kEotId) break;
            next_tok = engine.forward_token(next_tok, true, params.temperature, params.top_p, rng);
            gen.push_back(next_tok);
        }
        auto td1 = std::chrono::steady_clock::now();
        double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        uint32_t dec_n = gen.size() > 1u ? uint32_t(gen.size() - 1u) : 1u;

        std::printf("PREFILL_MS=%.2f PREFILL_TOKS=%.1f DECODE_MS=%.2f DECODE_N=%zu DECODE_TOKS=%.2f\n",
                    prefill_ms, double(prompt_tokens.size()) * 1000.0 / std::max(prefill_ms, 0.01),
                    decode_ms, gen.size(), double(dec_n) * 1000.0 / std::max(decode_ms, 0.01));
        std::printf("TOKENS:");
        for (uint32_t tk : gen) std::printf(" %u", tk);
        std::printf("\n");
        std::fflush(stdout);
        return 0;
    }

    std::printf("READY\n");
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string op;
        iss >> op;
        if (op == "QUIT") break;
        if (op != "GEN") continue;
        uint32_t max_tok = 256;
        float temp = 0.7f, tp = 0.95f;
        iss >> max_tok >> temp >> tp;
        std::vector<uint32_t> ptoks;
        uint32_t tk;
        while (iss >> tk) ptoks.push_back(tk);
        if (ptoks.empty()) {
            std::printf("DONE 0 0 0\n");
            std::fflush(stdout);
            continue;
        }
        engine.reset_kv();
        auto t0 = std::chrono::steady_clock::now();
        uint32_t next_tok = 0u;
        for (size_t i = 0; i < ptoks.size(); ++i) {
            next_tok = engine.forward_token(ptoks[i], i + 1u == ptoks.size(), temp, tp, rng);
        }
        auto t1 = std::chrono::steady_clock::now();
        double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("TOK %u\n", next_tok);
        std::fflush(stdout);
        uint32_t n_gen = 1u;
        auto td0 = std::chrono::steady_clock::now();
        for (uint32_t s = 1u; s < max_tok; ++s) {
            if (next_tok == kEosId || next_tok == kEomId || next_tok == kEotId) break;
            next_tok = engine.forward_token(next_tok, true, temp, tp, rng);
            ++n_gen;
            std::printf("TOK %u\n", next_tok);
            std::fflush(stdout);
        }
        double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        std::printf("DONE %.2f %.2f %u\n", prefill_ms, decode_ms, n_gen);
        std::fflush(stdout);
    }
    return 0;
}

} // namespace bh_gsq
