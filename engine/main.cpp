// SPDX-License-Identifier: Apache-2.0
// moduqb2: ModuQB2 Heterogeneous MoE Engine (4x Blackhole P300c + Zen 5 AVX-512) CLI & line-protocol --serve mode.
// Supports BOTH IQ1_M and IQ2_XXS GGUF packs, 100% GDDR6 hybrid experts (BFP2_b + BH-TQ1_75) AND
// Host CPU/RAM AVX-512 expert offloading, Host RAM 1M KV cache, and DSpark-3 MXFP4 speculative decoding.
#include "ds41_engine.h"
#include "json.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "brisc_bh_gsq.inc"

using namespace moduqb2;

static void print_usage() {
    std::fprintf(stderr,
                 "Usage: moduqb2 --pack <GGUF_DIR> [options]\n"
                 "  --pack DIR              GGUF directory (IQ1_M or IQ2_XXS 5-shard + Engram-IQ4_NL.gguf)\n"
                 "  --dspark FILE           DSpark-3 MXFP4 GGUF drafter path\n"
                 "  --cache-dir DIR         Persistent NVMe TP=4 weight cache dir (~20s warm reload)\n"
                 "  --heat-file FILE        Zipf/HEAT expert heat file (default: auto profiles/ds41_1214_heat.bin -> default)\n"
                 "  --dump-heat FILE        Dump native 1214 HEAT v1 expert hit profile on exit\n"
                 "  --dspark-pin            Pin 384 DSpark experts HOT (default off -> +384 HOT slots for main trunk)\n"
                 "  --expert-mode MODE      hybrid (BFP2+TQ1_75, 100%% GDDR6) | bfp4-tq1 | bfp4-offload | iq3-offload\n"
                 "  --vram-budget-pct N     GDDR6 expert budget 5..100%% (default 100; <100 offloads cold to Host RAM CPU)\n"
                 "  --dense-fmt FMT         bfp4 (default, ~141 MiB/ch) | bfp8 | tier1b (BFP8 dense/main-head + BFP4 draft-head)\n"
                 "  --bh-router             Run all 43 routers in BFP8_b on 4x Blackhole for T <= 256\n"
                 "  --gsq-opt               Enable Lloyd-optimal GSQ exponent search on expert packing\n"
                 "  --cpu-quant f32|q8      Host CPU mHC/router precision (default q8 AVX-512 VNNI)\n"
                 "  --kv-fmt fp4|bf16       Compressed KV format (default fp4: kKvFp4 288 B/r + kKvFp4p 80 B/r)\n"
                 "  --bh-idx-thresh N       M10c 4x Blackhole BFP8_K indexer threshold (default 4096; 0=CPU)\n"
                 "  --no-yoco-skip          Disable bit-exact YOCO L20b..39 kv_only=1 prefill skip\n"
                 "  --prefix-dir DIR        Persistent NVMe *.pfx prefix cache tier directory\n"
                 "  --no-thermal-pace       Disable dynamic tt_aiclk/temp prefill pacing\n"
                 "  --max-ctx N             Max context length up to 1048576 (Host RAM KV, default 65536)\n"
                 "  --prefill-chunk N       Prefill chunk size 16..4096 (default 512)\n"
                 "  --dspark-block N        DSpark draft block size 1..5 (default 5)\n"
                 "  --dspark-conf F         DSpark confidence threshold (default 0.50)\n"
                 "  --price                 Enable M3.3 PRICE adaptive speculation depth & confidence\n"
                 "  --temp F                Sampling temperature (default 0 = greedy; >0 uses lossless Leviathan spec!)\n"
                 "  --top-p F               Nucleus sampling top-p (default 1.0)\n"
                 "  --seed N                Deterministic RNG seed for sampled generation\n"
                 "  --no-suffix             Disable verbatim suffix lookahead\n"
                 "  --prompts FILE.jsonl    Run JSONL prompts {\"name\", \"prompt_ids\"}\n"
                 "  --out FILE.jsonl        Write generated token IDs JSONL\n"
                 "  --max-new N             Max new tokens per prompt (default 128)\n"
                 "  --profile               Print detailed BH vs CPU stage breakdown\n"
                 "  --serve                 Run line-protocol --serve stdin/stdout mode\n"
                 "  --version               Print ModuQB2 version and exit\n");
}

// Line-protocol --serve driver (stdin/stdout READY/GEN/TOK/DONE/PING/RESET/QUIT)
static int run_serve(Ds41Tp4Engine &eng) {
    std::fprintf(stdout, "READY %u\n", eng.max_ctx());
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "QUIT" || cmd == "EXIT") {
            break;
        } else if (cmd == "PING") {
            std::fprintf(stdout, "PONG\n");
            std::fflush(stdout);
        } else if (cmd == "RESET") {
            eng.reset_kv();
            std::fprintf(stdout, "OK\n");
            std::fflush(stdout);
        } else if (cmd == "SAVE") {
            std::string path;
            iss >> path;
            uint32_t n_toks = 0u;
            if (!path.empty() && eng.save_session_pfx(path, &n_toks)) {
                std::fprintf(stdout, "OK %u\n", n_toks);
            } else {
                std::fprintf(stdout, "ERR save_failed\n");
            }
            std::fflush(stdout);
        } else if (cmd == "RESTORE") {
            std::string path;
            iss >> path;
            uint32_t n_toks = 0u;
            if (!path.empty() && eng.restore_session_pfx(path, &n_toks)) {
                std::fprintf(stdout, "OK %u\n", n_toks);
            } else {
                std::fprintf(stdout, "ERR restore_failed\n");
            }
            std::fflush(stdout);
        } else if (cmd == "GEN") {
            uint32_t max_new = 128u;
            iss >> max_new;
            SamplingParams sp{};
            std::vector<int32_t> stop_ids;
            std::string kv;
            while (iss >> kv) {
                auto eq = kv.find('=');
                if (eq == std::string::npos) continue;
                const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
                if (k == "temp" || k == "temperature") sp.temperature = std::stod(v);
                else if (k == "top_p") sp.top_p = std::stod(v);
                else if (k == "top_k") sp.top_k = std::stoul(v);
                else if (k == "min_p") sp.min_p = std::stod(v);
                else if (k == "rep" || k == "repetition_penalty") sp.repetition_penalty = std::stod(v);
                else if (k == "seed") { sp.seeded = true; sp.seed = std::stoull(v); }
                else if (k == "stop") {
                    std::istringstream ss(v);
                    std::string item;
                    while (std::getline(ss, item, ',')) {
                        if (!item.empty()) stop_ids.push_back(std::stoi(item));
                    }
                }
            }
            // Next line: space-separated prompt token IDs
            std::string tok_line;
            if (!std::getline(std::cin, tok_line)) break;
            std::vector<int32_t> prompt;
            std::istringstream tiss(tok_line);
            int32_t id = 0;
            while (tiss >> id) prompt.push_back(id);

            auto st = eng.generate(
                prompt, max_new, sp,
                [](int32_t tok) -> bool {
                    std::fprintf(stdout, "TOK %d\n", tok);
                    std::fflush(stdout);
                    return true;
                },
                stop_ids);
            const double dec_tps = (st.decode_ms > 0.0 && st.generated.size() > 1u)
                                       ? (1000.0 * double(st.generated.size() - 1u) / st.decode_ms)
                                       : 0.0;
            std::fprintf(stdout, "DONE %zu %.1f %.1f %u %s\n",
                         st.generated.size(), st.prefill_ms, dec_tps, st.reused_tokens,
                         st.hit_eos ? "stop" : "length");
            std::fflush(stdout);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    EngineOptions opt;
    SamplingParams cli_sp{};
    std::string prompts_path, out_path;
    uint32_t max_new = 128u;
    bool serve_mode = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool hv = (i + 1 < argc);
        if (a == "--pack" && hv) opt.pack_dir = argv[++i];
        else if (a == "--dspark" && hv) opt.dspark_path = argv[++i];
        else if (a == "--cache-dir" && hv) opt.cache_dir = argv[++i];
        else if (a == "--heat-file" && hv) opt.heat_file = argv[++i];
        else if (a == "--dump-heat" && hv) opt.dump_heat_file = argv[++i];
        else if (a == "--dspark-pin") opt.dspark_pin = true;
        else if (a == "--bh-router") opt.bh_router = true;
        else if (a == "--expert-mode" && hv) {
            const std::string m = argv[++i];
            if (m == "hybrid") opt.expert_mode = ExpertMode::Hybrid;
            else if (m == "bfp4-tq1") opt.expert_mode = ExpertMode::Bfp4Tq1;
            else if (m == "bfp4-offload") opt.expert_mode = ExpertMode::Bfp4Offload;
            else if (m == "iq3-offload") opt.expert_mode = ExpertMode::Iq3Offload;
            else { std::fprintf(stderr, "Unknown --expert-mode: %s\n", m.c_str()); return 1; }
        } else if (a == "--vram-budget-pct" && hv) opt.vram_budget_pct = uint32_t(std::stoul(argv[++i]));
        else if (a == "--dense-fmt" && hv) {
            const std::string f = argv[++i];
            if (f == "bfp4") { opt.dense_fmt = BH_FMT_BFP4; opt.gsq_opt_dense = true; opt.tier1b_dense = false; }
            else if (f == "bfp8") { opt.dense_fmt = BH_FMT_BFP8; opt.gsq_opt_dense = false; opt.tier1b_dense = false; }
            else if (f == "tier1b") { opt.dense_fmt = BH_FMT_BFP8; opt.gsq_opt_dense = false; opt.tier1b_dense = true; }
            else { std::fprintf(stderr, "Unknown --dense-fmt: %s\n", f.c_str()); return 1; }
        } else if (a == "--gsq-opt") opt.gsq_opt_exp = true;
        else if (a == "--cpu-quant" && hv) {
            const std::string q = argv[++i];
            opt.cpu_quant_f32 = (q == "f32");
        } else if (a == "--kv-fmt" && hv) {
            const std::string f = argv[++i];
            if (f == "fp4") opt.kv_fp4 = true;
            else if (f == "bf16") opt.kv_fp4 = false;
            else { std::fprintf(stderr, "Unknown --kv-fmt: %s\n", f.c_str()); return 1; }
        } else if (a == "--bh-idx-thresh" && hv) opt.bh_idx_thresh = uint32_t(std::stoul(argv[++i]));
        else if (a == "--no-yoco-skip") opt.yoco_kv_only = false;
        else if (a == "--prefix-dir" && hv) opt.prefix_dir = argv[++i];
        else if (a == "--no-thermal-pace") opt.thermal_pace = false;
        else if (a == "--max-ctx" && hv) opt.max_ctx = uint32_t(std::stoul(argv[++i]));
        else if (a == "--prefill-chunk" && hv) opt.prefill_chunk = uint32_t(std::stoul(argv[++i]));
        else if (a == "--dspark-block" && hv) opt.dspark_block = uint32_t(std::stoul(argv[++i]));
        else if (a == "--dspark-conf" && hv) opt.dspark_conf = std::stof(argv[++i]);
        else if (a == "--dspark-cum" && hv) opt.dspark_cum = std::stof(argv[++i]);
        else if (a == "--price") opt.price_adaptive = true;
        else if (a == "--temp" && hv) cli_sp.temperature = std::stod(argv[++i]);
        else if (a == "--top-p" && hv) cli_sp.top_p = std::stod(argv[++i]);
        else if (a == "--seed" && hv) { cli_sp.seeded = true; cli_sp.seed = std::stoull(argv[++i]); }
        else if (a == "--no-suffix") opt.suffix_lookahead = false;
        else if (a == "--layers" && hv) opt.n_layers = uint32_t(std::stoul(argv[++i]));
        else if (a == "--prompts" && hv) prompts_path = argv[++i];
        else if (a == "--out" && hv) out_path = argv[++i];
        else if (a == "--max-new" && hv) max_new = uint32_t(std::stoul(argv[++i]));
        else if (a == "--profile") opt.profile = true;
        else if (a == "--serve") serve_mode = true;
        else if (a == "--version" || a == "-V") {
            std::fprintf(stdout, "ModuQB2 0.1.0 (QuietBox 2 Heterogeneous MoE Framework)\n");
            return 0;
        }
        else if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else { std::fprintf(stderr, "Unknown option: %s\n", a.c_str()); print_usage(); return 1; }
    }

    if (opt.pack_dir.empty()) {
        print_usage();
        return 1;
    }

    try {
        Ds41Tp4Engine eng;
        eng.open(brisc_bh_gsq_bin, sizeof(brisc_bh_gsq_bin), opt);

        if (serve_mode) return run_serve(eng);

        if (prompts_path.empty()) {
            std::fprintf(stderr, "[moduqb2] Engine opened cleanly; pass --prompts FILE.jsonl or --serve to run.\n");
            return 0;
        }

        std::ifstream pin(prompts_path);
        if (!pin) {
            std::fprintf(stderr, "Cannot open prompts file: %s\n", prompts_path.c_str());
            return 1;
        }
        std::ofstream pout;
        if (!out_path.empty()) pout.open(out_path);

        std::string line;
        double sum_tps = 0.0, peak_tps = 0.0;
        uint32_t n_prompts = 0u;
        while (std::getline(pin, line)) {
            if (line.empty()) continue;
            Json j = parse_json(line);
            std::string name = "prompt_" + std::to_string(n_prompts);
            if (const Json *jn = j.find("name"); jn && jn->type == Json::Type::string) name = jn->text;
            const Json *jp = j.find("prompt_ids");
            if (!jp || jp->type != Json::Type::array) continue;
            std::vector<int32_t> pids;
            pids.reserve(jp->items.size());
            for (const auto &it : jp->items) pids.push_back(int32_t(it.number));
            uint32_t cur_max = max_new;
            if (const Json *jm = j.find("max_new"); jm && jm->type == Json::Type::number) cur_max = uint32_t(jm->number);

            eng.prof().reset();
            auto st = eng.generate(pids, cur_max, cli_sp);
            const uint32_t dec_toks = (st.generated.size() > 1u) ? uint32_t(st.generated.size() - 1u) : 0u;
            const double dec_tps = (st.decode_ms > 0.0 && dec_toks > 0u) ? (1000.0 * double(dec_toks) / st.decode_ms) : 0.0;
            const double acc_pct = st.drafts_offered ? (100.0 * double(st.drafts_accepted) / double(st.drafts_offered)) : 0.0;
            const double tok_per_rnd = st.rounds ? (double(dec_toks) / double(st.rounds)) : 0.0;
            std::fprintf(stderr,
                         "[moduqb2] %-14s | prompt=%5zu (+reused %u) pf=%.1f ms | gen=%3zu tok in %.1f ms = %6.2f tok/s | "
                         "rnd=%u (%.2f tok/rnd, acc %u/%u = %.1f%%) eos=%d\n",
                         name.c_str(), pids.size(), st.reused_tokens, st.prefill_ms,
                         st.generated.size(), st.decode_ms, dec_tps,
                         st.rounds, tok_per_rnd, st.drafts_accepted, st.drafts_offered, acc_pct, int(st.hit_eos));
            if (opt.profile) eng.prof().print(name.c_str());

            if (dec_tps > 0.0) {
                sum_tps += dec_tps;
                if (dec_tps > peak_tps) peak_tps = dec_tps;
                ++n_prompts;
            }
            if (pout) {
                pout << "{\"name\": ";
                std::string s_name;
                append_json(s_name, name);
                pout << s_name << ", \"prompt_ids\": [";
                for (size_t i = 0; i < pids.size(); ++i) pout << (i ? "," : "") << pids[i];
                pout << "], \"ids\": [";
                for (size_t i = 0; i < st.generated.size(); ++i) pout << (i ? "," : "") << st.generated[i];
                pout << "], \"eos\": " << (st.hit_eos ? "true" : "false")
                     << ", \"prefill_ms\": " << st.prefill_ms
                     << ", \"decode_ms\": " << st.decode_ms
                     << ", \"decode_tps\": " << dec_tps << "}\n";
                pout.flush();
            }
        }
        if (n_prompts > 0u) {
            std::fprintf(stderr, "[moduqb2] SUMMARY (%u prompts): avg = %.2f tok/s | peak = %.2f tok/s\n",
                         n_prompts, sum_tps / double(n_prompts), peak_tps);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[moduqb2] FATAL: %s\n", e.what());
        return 2;
    }
}
