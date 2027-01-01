// SPDX-License-Identifier: Apache-2.0
// BH-GSQ-Engine CLI: offline GSQ-RCO quantization benchmark, RCO allocation planner,
// safetensors real-weight evaluator, and 120-tile Blackhole silicon microbenchmark.

#include "bh_gsq_abi.h"
#include "bh_gsq_device.h"
#include "bh_glimmer.h"
#include "bh_gsq_quant.h"
#include "safetensors.h"
#include "brisc_bh_gsq.inc"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace bh_gsq;

static double gguf_qtype_sensitivity(const std::string &qt) {
    if (qt == "Q8_0" || qt == "BF16" || qt == "F32") return 10.0;
    if (qt == "Q4_K" || qt == "IQ4_XS") return 6.0;
    if (qt == "Q3_K" || qt == "IQ3_S") return 4.0;
    if (qt == "IQ3_XXS") return 3.0;
    if (qt == "Q2_K" || qt == "IQ2_S") return 2.0;
    if (qt == "IQ2_XS" || qt == "IQ2_XXS" || qt == "Q2_0") return 1.3;
    return 1.0; // IQ1_S / IQ1_M
}

static std::vector<RcoTensorEntry> parse_rco_allocation(const std::string &path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("Cannot open RCO allocation file: " + path);
    }
    // Muse-Glimmer-1.5-30B projection shapes
    auto infer_shape = [](const std::string &name) -> std::pair<uint64_t, uint64_t> {
        if (name == "output.weight") return {202048, 6656};
        if (name.find("attn_q.weight") != std::string::npos) return {4096, 6656};
        if (name.find("attn_gate.weight") != std::string::npos) return {4096, 6656};
        if (name.find("attn_k.weight") != std::string::npos) return {256, 6656};
        if (name.find("attn_v.weight") != std::string::npos) return {256, 6656};
        if (name.find("attn_output.weight") != std::string::npos) return {6656, 4096};
        if (name.find("ffn_gate.weight") != std::string::npos) return {19968, 6656};
        if (name.find("ffn_up.weight") != std::string::npos) return {19968, 6656};
        if (name.find("ffn_down.weight") != std::string::npos) return {6656, 19968};
        return {0, 0};
    };

    std::vector<RcoTensorEntry> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string name = line.substr(0, colon);
        std::string qt = line.substr(colon + 1);
        while (!qt.empty() && (qt.front() == ' ' || qt.front() == '\t')) qt.erase(qt.begin());
        while (!qt.empty() && (qt.back() == ' ' || qt.back() == '\r' || qt.back() == '\n')) qt.pop_back();
        auto [r, c] = infer_shape(name);
        if (r == 0 || c == 0) continue;
        RcoTensorEntry e{};
        e.name = name;
        e.gguf_qtype = qt;
        e.rows = r;
        e.cols = c;
        e.sensitivity = gguf_qtype_sensitivity(qt);
        out.push_back(std::move(e));
    }
    return out;
}

static int cmd_rco_plan(const std::string &alloc_path, double target_bpw, bool allow_iq3) {
    auto entries = parse_rco_allocation(alloc_path);
    double actual_bpw = solve_rco_allocation(entries, target_bpw, allow_iq3);
    std::map<uint32_t, int> counts;
    std::map<uint32_t, uint64_t> params_by_fmt;
    uint64_t total_params = 0;
    uint64_t total_bytes = 0;
    for (const auto &e : entries) {
        counts[e.assigned_fmt]++;
        uint64_t p = e.rows * e.cols;
        params_by_fmt[e.assigned_fmt] += p;
        total_params += p;
        total_bytes += (p / 256u) * bh_tile_bytes(e.assigned_fmt);
    }

    const double gb_total = double(total_bytes) / 1e9;
    const double gb_tp4 = gb_total / 4.0;
    // Bandwidth model: 420 GB/s effective DRAM BW per Blackhole chip; ~3.0 ms ETH ring overhead for 52L TP=4
    const double ms_dp1 = (gb_total / 420.0) * 1000.0 + 1.5;
    const double ms_tp4 = (gb_tp4 / 420.0) * 1000.0 + 3.0;

    std::printf("=== BH-GSQ RCO Plan (target=%.2f bpw, allow_iq3=%s) ===\n", target_bpw, allow_iq3 ? "yes" : "no");
    std::printf("Projection tensors: %zu | Total non-embed params: %.2fB | Realized: %.3f bpw\n",
                entries.size(), double(total_params) / 1e9, actual_bpw);
    for (uint32_t f : {BH_FMT_BF16, BH_FMT_BFP8, BH_FMT_BFP4, BH_FMT_BFP2, BH_FMT_IQ3}) {
        if (counts[f] > 0) {
            std::printf("  %-7s : %3d tensors (%5.1f%% of weights)\n",
                        fmt_name(f), counts[f], 100.0 * double(params_by_fmt[f]) / double(total_params));
        }
    }
    std::printf("Packed size: %.2f GB total (DP=4: %.2f GB/chip, %.2f GiB KV headroom | TP=4: %.2f GB/chip, %.2f GiB headroom)\n",
                gb_total, gb_total, 32.64 - gb_total / 1.07374, gb_tp4, 32.64 - gb_tp4 / 1.07374);
    std::printf("Modeled plain decode: DP=4 %.1f tok/s/chip (4-chip agg %.0f tok/s) | TP=4 %.1f tok/s (DFlash-2 ~%.0f tok/s)\n",
                1000.0 / ms_dp1, 4000.0 / ms_dp1, 1000.0 / ms_tp4, 3.2 * 1000.0 / ms_tp4);
    return 0;
}

static int cmd_eval_safetensor(const std::string &st_path, const std::string &tensor_name, uint32_t max_rows) {
    SafetensorsCheckpoint ckpt = (st_path.size() >= 12 && st_path.ends_with(".safetensors")) ? SafetensorsCheckpoint(std::vector<std::string>{st_path}) : SafetensorsCheckpoint(st_path.c_str());
    const SafetensorsTensor *t = ckpt.tensor(tensor_name);
    if (!t) {
        std::fprintf(stderr, "Tensor not found: %s\n", tensor_name.c_str());
        return 1;
    }
    if (t->shape.size() != 2 || t->dtype != "BF16") {
        std::fprintf(stderr, "Expected 2D BF16 tensor, got dtype=%s rank=%zu\n", t->dtype.c_str(), t->shape.size());
        return 1;
    }
    uint32_t rows = uint32_t(std::min<uint64_t>(t->shape[0], max_rows)) & ~15u;
    uint32_t cols = uint32_t(t->shape[1]) & ~63u;
    std::vector<float> w(size_t(rows) * cols);
    const auto *src = reinterpret_cast<const uint16_t *>(t->data);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            w[size_t(r) * cols + c] = bf16_to_f32(src[size_t(r) * t->shape[1] + c]);
        }
    }

    std::printf("\n=== Real Weight Quant Eval: %s [%u x %u] ===\n", tensor_name.c_str(), rows, cols);
    std::printf("%-16s | %6s | %8s | %8s | %9s | %8s\n", "Format", "bpw", "SQNR(dB)", "CosSim", "RMSE", "Pack(ms)");
    std::printf("-----------------+--------+----------+----------+-----------+---------\n");

    struct Case { const char *label; uint32_t fmt; bool gsq; };
    Case cases[] = {
        {"BFP2_b (RTN)",   BH_FMT_BFP2, false},
        {"BFP2_b (GSQ)",   BH_FMT_BFP2, true},
        {"BH-IQ3 (GSQ)",   BH_FMT_IQ3,  true},
        {"BFP4_b (RTN)",   BH_FMT_BFP4, false},
        {"BFP4_b (GSQ)",   BH_FMT_BFP4, true},
        {"BFP8_b (HW)",    BH_FMT_BFP8, false},
    };
    for (const auto &cs : cases) {
        auto t0 = std::chrono::steady_clock::now();
        QuantMetrics m = evaluate_matrix_quant(w.data(), rows, cols, cs.fmt, cs.gsq);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%-16s | %6.2f | %8.2f | %8.5f | %9.6f | %8.1f\n",
                    cs.label, m.bpw, m.sqnr_db, m.cosine_sim, m.rmse, ms);
    }
    return 0;
}

static int cmd_silicon_bench(uint32_t dev_id, uint32_t strips, uint32_t k, uint32_t reps) {
    BlackholeDevice dev(dev_id);
    std::printf("Opened Blackhole chip %u: %zu usable Tensix tiles (strips=%u, k=%u, reps=%u)\n",
                dev_id, dev.usable_tiles(), strips, k, reps);
    dev.load_firmware(brisc_bh_gsq_bin, sizeof(brisc_bh_gsq_bin));
    std::printf("Loaded persistent BRISC firmware (%zu bytes) -> READY\n", sizeof(brisc_bh_gsq_bin));

    for (uint32_t fmt : {BH_FMT_BF16, BH_FMT_BFP8, BH_FMT_BFP4, BH_FMT_BFP2, BH_FMT_IQ3}) {
        auto r = dev.benchmark_format(fmt, strips, k, reps);
        const double eff_bf16_gbs = r.dram_gb_s * (512.0 / double(bh_tile_bytes(fmt)));
        std::printf("  %-7s | %7.2f ms | %6.1f GB/s | eff_BF16=%6.1f GB/s | fp32_diff=%.2e | hw_diff=%.2e | canary=%s\n",
                    fmt_name(fmt), r.elapsed_ms, r.dram_gb_s, eff_bf16_gbs, r.max_abs_diff, r.max_hw_diff,
                    r.canary_ok ? "OK" : "FAIL");
    }
    dev.park();
    return 0;
}


static int cmd_fast_bench(uint32_t dev_id) {
    BlackholeDevice dev(dev_id);
    std::printf("Opened Blackhole chip %u (%zu tiles) for NoC-Broadcast/Gather fast-bench\n", dev_id, dev.usable_tiles());
    dev.load_firmware(brisc_bh_gsq_bin, sizeof(brisc_bh_gsq_bin));
    dev.reset_dram_allocator();

    struct Shape { const char *name; uint32_t rows; uint32_t k; uint32_t fmt; };
    // Exact Muse-Glimmer-1.5 TP=4 per-chip shapes + full-chip shapes
    Shape shapes[] = {
        {"TP4_QKVGate  (2560x6656) BFP4_b",  2560, 6656, BH_FMT_BFP4},
        {"TP4_O_proj   (6656x1024) BFP4_b",  6656, 1024, BH_FMT_BFP4},
        {"TP4_GateUp   (9984x6656) BFP2_b",  9984, 6656, BH_FMT_BFP2},
        {"TP4_Down     (6656x4992) BFP2_b",  6656, 4992, BH_FMT_BFP2},
        {"TP4_LMHead  (50512x6656) BFP4_b", 50512, 6656, BH_FMT_BFP4},
        {"DP1_GateUp  (19968x6656) BFP2_b", 19968, 6656, BH_FMT_BFP2},
    };

    uint32_t run_id = 0u;
    for (const auto &sh : shapes) {
        std::vector<float> w(size_t(sh.rows) * sh.k);
        for (size_t i = 0; i < w.size(); ++i) w[i] = 0.04f * std::sin(float((i * 13u + 5u) & 1023u) * 0.017f);
        std::vector<uint16_t> x_bf16(sh.k);
        for (uint32_t i = 0; i < sh.k; ++i) x_bf16[i] = f32_to_bf16(0.5f * std::cos(float(i * 7u + 1u) * 0.019f));

        const uint32_t n_strips = sh.rows / 16u;
        const uint32_t sbytes = bh_strip_bytes(sh.fmt, sh.k);
        std::vector<uint8_t> packed(size_t(n_strips) * sbytes);
        std::vector<float> exp_hw(sh.rows, 0.0f);
        for (uint32_t st = 0; st < n_strips; ++st) {
            const float *sw = w.data() + size_t(st) * 16u * sh.k;
            std::vector<uint8_t> sp = (sh.fmt == BH_FMT_BFP2) ? pack_strip_bfp2(sw, sh.k, true)
                                    : (sh.fmt == BH_FMT_BFP4) ? pack_strip_bfp4(sw, sh.k, true)
                                    : pack_strip_bfp8(sw, sh.k);
            std::memcpy(packed.data() + size_t(st) * sbytes, sp.data(), sbytes);
            if (st == 0 || st == n_strips - 1 || st == n_strips / 2) {
                matvec_strip_proxy(sp.data(), sh.fmt, sh.k, x_bf16.data(), exp_hw.data() + size_t(st) * 16u, nullptr, true);
            }
        }

        dev.upload_matrix_strips(run_id, sh.rows, sh.k, sh.fmt, packed.data());
        std::vector<float> act(sh.rows, 0.0f);
        // Warmup + correctness check
        dev.exec_run_fast(run_id, x_bf16.data(), sh.k, act.data(), sh.rows);
        double max_hw_diff = 0.0;
        for (uint32_t st : {0u, n_strips / 2u, n_strips - 1u}) {
            for (uint32_t r = 0; r < 16u; ++r) {
                max_hw_diff = std::max(max_hw_diff, double(std::fabs(act[st * 16u + r] - exp_hw[st * 16u + r])));
            }
        }
        // Latency over 100 timed single-shot calls (includes full host PCIe write + NoC bcast + compute + gather + PCIe read!)
        constexpr int kIters = 100;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            dev.exec_run_fast(run_id, x_bf16.data(), sh.k, act.data(), sh.rows);
        }
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;
        double gbs = (double(packed.size()) / 1e9) / (us / 1e6);
        std::printf("  %-34s | %6.1f us/call | %5.1f GB/s end-to-end | hw_diff=%.2e\n",
                    sh.name, us, gbs, max_hw_diff);
        ++run_id;
    }
    dev.park();
    return 0;
}

int main(int argc, char **argv) {
    try {
        if (argc < 2) {
            std::printf("BH-GSQ-Engine (Blackhole BRISC fw %zu bytes embedded)\n", sizeof(brisc_bh_gsq_bin));
            std::printf("Usage:\n");
            std::printf("  bh-gsq rco-plan <rco-allocation.txt> <target_bpw> [0|1 allow_iq3]\n");
            std::printf("  bh-gsq eval-tensor <file.safetensors> <tensor_name> [max_rows]\n");
            std::printf("  bh-gsq silicon-bench <device_id>\n");
            return 0;
        }
        std::string cmd = argv[1];
        if (cmd == "rco-plan" && argc >= 4) {
            bool allow_iq3 = (argc >= 5) ? (std::atoi(argv[4]) != 0) : true;
            return cmd_rco_plan(argv[2], std::atof(argv[3]), allow_iq3);
        }
        if (cmd == "eval-tensor" && argc >= 4) {
            uint32_t max_rows = (argc >= 5) ? uint32_t(std::atoi(argv[4])) : 1024u;
            return cmd_eval_safetensor(argv[2], argv[3], max_rows);
        }
        if (cmd == "glimmer-pack" && argc >= 5) {
            std::string rco = (argc >= 6) ? argv[5] : "";
            glimmer_pack_checkpoint(argv[2], argv[3], argv[4], rco);
            return 0;
        }
        if (cmd == "glimmer-daemon" && argc >= 3) {
            GlimmerGenParams gp{};
            return cmd_glimmer_run(argv[2], {}, gp, true);
        }
        if (cmd == "glimmer-run" && argc >= 5) {
            GlimmerGenParams gp{};
            gp.max_new_tokens = uint32_t(std::atoi(argv[3]));
            gp.temperature = float(std::atof(argv[4]));
            std::vector<uint32_t> toks;
            for (int i = 5; i < argc; ++i) toks.push_back(uint32_t(std::stoul(argv[i])));
            return cmd_glimmer_run(argv[2], toks, gp, false);
        }
        if (cmd == "fast-bench" && argc >= 3) {
            return cmd_fast_bench(uint32_t(std::atoi(argv[2])));
        }
        if (cmd == "silicon-bench" && argc >= 3) {
            uint32_t strips = (argc >= 4) ? uint32_t(std::atoi(argv[3])) : 8u;
            uint32_t k = (argc >= 5) ? uint32_t(std::atoi(argv[4])) : 4096u;
            uint32_t reps = (argc >= 6) ? uint32_t(std::atoi(argv[5])) : 50u;
            return cmd_silicon_bench(uint32_t(std::atoi(argv[2])), strips, k, reps);
        }
        std::fprintf(stderr, "Unknown command or missing arguments.\n");
        return 1;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "ERROR: %s\n", ex.what());
        return 1;
    }
}
