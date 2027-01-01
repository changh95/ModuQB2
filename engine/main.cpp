// SPDX-License-Identifier: Apache-2.0
// moduqb2: ModuQB2 Heterogeneous MoE Engine (4x Blackhole P300c + Zen 5 AVX-512) CLI & line-protocol --serve mode.
// Supports BOTH IQ1_M and IQ2_XXS GGUF packs, 100% GDDR6 hybrid experts (BFP2_b + BH-TQ1_75) AND
// Host CPU/RAM AVX-512 expert offloading, Host RAM 1M KV cache, and DSpark-3 MXFP4 speculative decoding.
#include "ds41_engine.h"
#include "inkling2_engine.h"
#include "nemochonk_engine.h"
#include "hy41_engine.h"
#include "json.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "brisc_bh_gsq.inc"

using namespace moduqb2;

static std::string detect_pack_arch(const std::string &pack_path) {
    namespace fs = std::filesystem;
    std::string target;
    if (fs::is_regular_file(pack_path)) {
        target = pack_path;
    } else if (fs::is_directory(pack_path)) {
        std::vector<std::string> cand;
        for (const auto &e : fs::directory_iterator(pack_path)) {
            if (!e.is_regular_file()) continue;
            std::string fn = e.path().filename().string();
            std::string lo = fn;
            for (char &ch : lo) ch = char(std::tolower(static_cast<unsigned char>(ch)));
            if (lo.size() > 5 && lo.substr(lo.size() - 5) == ".gguf" &&
                lo.find("dspark") == std::string::npos &&
                lo.find("dfly") == std::string::npos &&
                lo.find("mtp") == std::string::npos &&
                lo.find("engram") == std::string::npos &&
                lo.find("mmproj") == std::string::npos) {
                cand.push_back(e.path().string());
            }
        }
        std::sort(cand.begin(), cand.end());
        if (!cand.empty()) target = cand[0];
    }
    if (target.empty()) return "";
    GgufFile g(target.c_str());
    return std::string(g.string("general.architecture"));
}

// Generic CLI / --serve / --batch-bench runner for ModuQB2 non-DS4.1 engines (Inkling2, NemoChonk, Hy4.1-Flash)
template <typename Eng>
static int run_alt_engine(Eng &eng, bool serve_mode, const std::string &prompts_path,
                          const std::string &batch_bench_list, const std::string &out_path,
                          uint32_t max_new, const SamplingParams &cli_sp, bool profile) {
    if (serve_mode) {
        std::fprintf(stdout, "READY %u\n", eng.max_ctx());
        std::fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            std::string cmd;
            iss >> cmd;
            if (cmd == "QUIT" || cmd == "EXIT") break;
            else if (cmd == "PING") { std::fprintf(stdout, "PONG\n"); std::fflush(stdout); }
            else if (cmd == "RESET") { eng.reset_kv(); std::fprintf(stdout, "OK\n"); std::fflush(stdout); }
            else if (cmd == "SLOT_OPEN") {
                uint32_t sid = 0u; iss >> sid;
                eng.slot_open(sid);
                std::fprintf(stdout, "OK\n"); std::fflush(stdout);
            } else if (cmd == "SLOT_FREE") {
                uint32_t sid = 0u; iss >> sid;
                eng.slot_free(sid);
                std::fprintf(stdout, "OK\n"); std::fflush(stdout);
            } else if (cmd == "SLOT_PREFILL") {
                uint32_t sid = 0u, p0 = 0u, ch = 0u, comp = 0u;
                iss >> sid >> p0 >> ch >> comp;
                float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
                uint32_t top_k = 0u; uint64_t seed = 0ull; bool seeded = false;
                std::string kv;
                while (iss >> kv) {
                    auto eq = kv.find('='); if (eq == std::string::npos) continue;
                    const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
                    if (k == "temp" || k == "temperature") temp = std::stof(v);
                    else if (k == "top_p") top_p = std::stof(v);
                    else if (k == "top_k") top_k = uint32_t(std::stoul(v));
                    else if (k == "min_p") min_p = std::stof(v);
                    else if (k == "seed") { seeded = true; seed = std::stoull(v); }
                }
                std::string tok_line; if (!std::getline(std::cin, tok_line)) break;
                std::vector<int32_t> pr; std::istringstream tiss(tok_line); int32_t id = 0;
                while (tiss >> id) pr.push_back(id);
                const uint32_t p_end = std::min<uint32_t>(uint32_t(pr.size()), p0 + ch);
                int32_t out_tok = -1;
                for (uint32_t p = p0; p < p_end; p += 6u) {
                    const uint32_t sub = std::min(6u, p_end - p);
                    const bool want = (comp != 0u) && (p + sub == p_end);
                    uint32_t sids[8]; for (uint32_t i = 0u; i < sub; ++i) sids[i] = sid;
                    uint32_t g[8]{}; TopKLogits64 t64[8]{};
                    eng.forward_multi_seq(sids, pr.data() + p, sub, want, want ? g : nullptr,
                                          (want && temp > 0.0f) ? t64 : nullptr, temp, top_p, top_k, min_p);
                    if (want) {
                        if (temp > 0.0f && t64[sub - 1u].count > 0u) {
                            uint64_t rng = seeded ? seed : (uint64_t(sid + 1u) * 0x9E3779B97F4A7C15ull ^ uint64_t(pr.size()));
                            out_tok = int32_t(t64[sub - 1u].sample(rng));
                        } else {
                            out_tok = int32_t(g[sub - 1u]);
                        }
                    }
                }
                std::fprintf(stdout, "PREFILLED %u %d\n", sid, out_tok); std::fflush(stdout);
            } else if (cmd == "BATCH_STEP") {
                uint32_t B = 0u; iss >> B;
                uint32_t sids[16]{}; int32_t toks[16]{};
                for (uint32_t b = 0u; b < B && b < 16u; ++b) iss >> sids[b] >> toks[b];
                float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
                uint32_t top_k = 0u; uint64_t seed = 0ull; bool seeded = false;
                std::string kv;
                while (iss >> kv) {
                    auto eq = kv.find('='); if (eq == std::string::npos) continue;
                    const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
                    if (k == "temp" || k == "temperature") temp = std::stof(v);
                    else if (k == "top_p") top_p = std::stof(v);
                    else if (k == "top_k") top_k = uint32_t(std::stoul(v));
                    else if (k == "min_p") min_p = std::stof(v);
                    else if (k == "seed") { seeded = true; seed = std::stoull(v); }
                }
                uint32_t g[16]{}; TopKLogits64 t64[16]{};
                eng.forward_multi_seq(sids, toks, B, true, g, (temp > 0.0f) ? t64 : nullptr, temp, top_p, top_k, min_p);
                std::fprintf(stdout, "BTOK");
                for (uint32_t b = 0u; b < B; ++b) {
                    int32_t nt = int32_t(g[b]);
                    if (temp > 0.0f && t64[b].count > 0u) {
                        uint64_t rng = seeded ? (seed ^ uint64_t(sids[b] + 1u) * 0xBF58476D1CE4E5B9ull) : (uint64_t(sids[b] + 1u) * 0x9E3779B97F4A7C15ull);
                        nt = int32_t(t64[b].sample(rng));
                    }
                    std::fprintf(stdout, " %d", nt);
                }
                std::fprintf(stdout, "\n"); std::fflush(stdout);
            } else if (cmd == "GEN") {
                uint32_t mn = 128u; iss >> mn;
                SamplingParams sp{}; std::vector<int32_t> stops; std::string kv;
                while (iss >> kv) {
                    auto eq = kv.find('='); if (eq == std::string::npos) continue;
                    const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
                    if (k == "temp" || k == "temperature") sp.temperature = std::stod(v);
                    else if (k == "top_p") sp.top_p = std::stod(v);
                    else if (k == "top_k") sp.top_k = std::stoul(v);
                    else if (k == "min_p") sp.min_p = std::stod(v);
                    else if (k == "seed") { sp.seeded = true; sp.seed = std::stoull(v); }
                    else if (k == "stop") {
                        std::istringstream ss(v); std::string item;
                        while (std::getline(ss, item, ',')) if (!item.empty()) stops.push_back(std::stoi(item));
                    }
                }
                std::string tok_line; if (!std::getline(std::cin, tok_line)) break;
                std::vector<int32_t> pr; std::istringstream tiss(tok_line); int32_t id = 0;
                while (tiss >> id) pr.push_back(id);
                auto st = eng.generate(pr, mn, sp, [](int32_t tok) {
                    std::fprintf(stdout, "TOK %d\n", tok); std::fflush(stdout); return true;
                }, stops);
                const double tps = (st.decode_ms > 0.0 && st.generated.size() > 1u)
                                       ? (1000.0 * double(st.generated.size() - 1u) / st.decode_ms) : 0.0;
                std::fprintf(stdout, "DONE %zu %.1f %.1f %u %s\n",
                             st.generated.size(), st.prefill_ms, tps, st.reused_tokens, st.hit_eos ? "stop" : "length");
                std::fflush(stdout);
            }
        }
        return 0;
    }

    if (!batch_bench_list.empty()) {
        std::vector<std::vector<int32_t>> all_prompts;
        std::vector<std::string> all_names;
        std::ifstream pin(prompts_path);
        if (!pin) { std::fprintf(stderr, "Cannot open prompts file: %s\n", prompts_path.c_str()); return 1; }
        std::string pl;
        while (std::getline(pin, pl)) {
            if (pl.empty()) continue;
            Json j = parse_json(pl);
            const Json *jp = j.find("prompt_ids");
            if (!jp || jp->type != Json::Type::array) continue;
            std::string nm = "p" + std::to_string(all_prompts.size());
            if (const Json *jn = j.find("name"); jn && jn->type == Json::Type::string) nm = jn->text;
            std::vector<int32_t> pids;
            for (const auto &it : jp->items) pids.push_back(int32_t(it.number));
            all_prompts.push_back(std::move(pids));
            all_names.push_back(std::move(nm));
        }
        std::vector<int32_t> ref_b1;
        std::istringstream bss(batch_bench_list);
        std::string tok;
        std::vector<uint32_t> bs;
        while (std::getline(bss, tok, ',')) if (!tok.empty()) bs.push_back(uint32_t(std::stoul(tok)));
        for (uint32_t B : bs) {
            eng.prof().reset();
            auto r = eng.run_continuous_batch_bench(all_prompts, B, max_new);
            uint32_t exact = 0u, chk = 0u;
            if (B == 1u) ref_b1 = r.generated[0];
            else if (!ref_b1.empty()) { chk = 1u; if (r.generated[0] == ref_b1) exact = 1u; }
            std::fprintf(stderr,
                         "[moduqb2-CB] B=%2u | prefill=%.1f ms | decode=%.1f ms (%u tok) | "
                         "agg=%7.2f tok/s | per_user=%6.2f tok/s | parity_vs_B1=%u/%u\n",
                         B, r.prefill_ms, r.decode_ms, r.total_gen_tokens,
                         r.agg_tok_s, r.user_tok_s, exact, chk);
            if (profile) { std::string tag = "CB_B" + std::to_string(B); eng.prof().print(tag.c_str()); }
            if (!out_path.empty() && B == bs.back()) {
                std::ofstream pout(out_path);
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t pi = b % uint32_t(all_prompts.size());
                    std::string sn; append_json(sn, all_names[pi] + "_slot" + std::to_string(b));
                    pout << "{\"name\": " << sn << ", \"ids\": [";
                    for (size_t i = 0; i < r.generated[b].size(); ++i) pout << (i ? "," : "") << r.generated[b][i];
                    pout << "]}\n";
                }
            }
        }
        return 0;
    }

    if (prompts_path.empty()) {
        std::fprintf(stderr, "[moduqb2] Engine opened cleanly; pass --prompts FILE.jsonl or --serve to run.\n");
        return 0;
    }
    std::ifstream pin(prompts_path);
    if (!pin) { std::fprintf(stderr, "Cannot open prompts file: %s\n", prompts_path.c_str()); return 1; }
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
        for (const auto &it : jp->items) pids.push_back(int32_t(it.number));
        uint32_t cur_max = max_new;
        if (const Json *jm = j.find("max_new"); jm && jm->type == Json::Type::number) cur_max = uint32_t(jm->number);

        eng.prof().reset();
        auto st = eng.generate(pids, cur_max, cli_sp);
        const uint32_t dec_toks = (st.generated.size() > 1u) ? uint32_t(st.generated.size() - 1u) : 0u;
        const double dec_tps = (st.decode_ms > 0.0 && dec_toks > 0u) ? (1000.0 * double(dec_toks) / st.decode_ms) : 0.0;
        std::fprintf(stderr,
                     "[moduqb2] %-14s | prompt=%5zu pf=%.1f ms | gen=%3zu tok in %.1f ms = %6.2f tok/s | eos=%d\n",
                     name.c_str(), pids.size(), st.prefill_ms, st.generated.size(), st.decode_ms, dec_tps, int(st.hit_eos));
        if (profile) eng.prof().print(name.c_str());
        if (dec_tps > 0.0) { sum_tps += dec_tps; peak_tps = std::max(peak_tps, dec_tps); ++n_prompts; }
        if (pout) {
            std::string sn; append_json(sn, name);
            pout << "{\"name\": " << sn << ", \"prompt_ids\": [";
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
}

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
                 "  --tasq-idx              Enable live TaSQ-128 two-stage Zen 5 AVX-512 indexer (18 B/row)\n"
                 "  --tasq-rerank M         TaSQ-128 Stage-2 exact kKvFp4p rerank candidates (default 2048)\n"
                 "  --tasq-thresh N         TaSQ-128 engagement threshold in compressed rows (default 4096)\n"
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
                 "  --batch-bench LIST      Run true multi-sequence continuous batching bench (e.g. 1,4,8,16)\n"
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
        } else if (cmd == "SLOT_OPEN") {
            uint32_t sid = 0u;
            iss >> sid;
            try {
                eng.slot_open(sid);
                std::fprintf(stdout, "OK\n");
            } catch (const std::exception &e) {
                std::fprintf(stdout, "ERR %s\n", e.what());
            }
            std::fflush(stdout);
        } else if (cmd == "SLOT_FREE") {
            uint32_t sid = 0u;
            iss >> sid;
            eng.slot_free(sid);
            std::fprintf(stdout, "OK\n");
            std::fflush(stdout);
        } else if (cmd == "SLOT_PREFILL") {
            // SLOT_PREFILL <slot_id> <p0> <chunk_n> <compute_head> [temp=F top_p=F top_k=N min_p=F seed=N]
            // Next line: full space-separated prompt token IDs
            uint32_t sid = 0u, p0 = 0u, chunk_n = 0u, comp_head = 0u;
            iss >> sid >> p0 >> chunk_n >> comp_head;
            float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
            uint32_t top_k = 0u;
            uint64_t seed = 0ull;
            bool seeded = false;
            std::string kv;
            while (iss >> kv) {
                auto eq = kv.find('=');
                if (eq == std::string::npos) continue;
                const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
                if (k == "temp" || k == "temperature") temp = std::stof(v);
                else if (k == "top_p") top_p = std::stof(v);
                else if (k == "top_k") top_k = uint32_t(std::stoul(v));
                else if (k == "min_p") min_p = std::stof(v);
                else if (k == "seed") { seeded = true; seed = std::stoull(v); }
            }
            std::string tok_line;
            if (!std::getline(std::cin, tok_line)) break;
            std::vector<int32_t> prompt;
            std::istringstream tiss(tok_line);
            int32_t id = 0;
            while (tiss >> id) prompt.push_back(id);
            uint32_t greedy = 0u;
            TopKLogits64 top64{};
            eng.slot_prefill_chunk(sid, prompt, p0, chunk_n, comp_head != 0u,
                                   &greedy, (comp_head != 0u && temp > 0.0f) ? &top64 : nullptr,
                                   temp, top_p, top_k, min_p);
            int32_t out_tok = -1;
            if (comp_head != 0u) {
                if (temp > 0.0f && top64.count > 0u) {
                    uint64_t rng_st = seeded ? seed : (uint64_t(sid + 1u) * 0x9E3779B97F4A7C15ull ^ uint64_t(prompt.size()));
                    out_tok = int32_t(top64.sample(rng_st));
                } else {
                    out_tok = int32_t(greedy);
                }
            }
            std::fprintf(stdout, "PREFILLED %u %d\n", sid, out_tok);
            std::fflush(stdout);
        } else if (cmd == "BATCH_STEP_P") {
            // Per-slot independent sampling: BATCH_STEP_P <B> (<sid> <tok> <temp> <top_p> <top_k> <min_p> <rep> <seed>) x B
            uint32_t B = 0u;
            iss >> B;
            if (B > Ds41Tp4Engine::kMaxBatchSlots) B = Ds41Tp4Engine::kMaxBatchSlots;
            uint32_t sids[Ds41Tp4Engine::kMaxBatchSlots]{};
            int32_t toks[Ds41Tp4Engine::kMaxBatchSlots]{};
            float temps[Ds41Tp4Engine::kMaxBatchSlots]{};
            float top_ps[Ds41Tp4Engine::kMaxBatchSlots]{};
            uint32_t top_ks[Ds41Tp4Engine::kMaxBatchSlots]{};
            float min_ps[Ds41Tp4Engine::kMaxBatchSlots]{};
            float reps[Ds41Tp4Engine::kMaxBatchSlots]{};
            uint64_t seeds[Ds41Tp4Engine::kMaxBatchSlots]{};
            for (uint32_t b = 0u; b < B; ++b) {
                iss >> sids[b] >> toks[b] >> temps[b] >> top_ps[b] >> top_ks[b] >> min_ps[b] >> reps[b] >> seeds[b];
            }
            uint32_t greedy[Ds41Tp4Engine::kMaxBatchSlots]{};
            TopKLogits64 top64[Ds41Tp4Engine::kMaxBatchSlots]{};
            eng.forward_multi_seq(sids, toks, B, greedy, top64, 0.0f, 1.0f, 0u, 0.0f, false, nullptr, false,
                                  temps, top_ps, top_ks, min_ps, reps);
            std::fprintf(stdout, "BTOK");
            for (uint32_t b = 0u; b < B; ++b) {
                int32_t nt = int32_t(greedy[b]);
                if (temps[b] > 0.0f && top64[b].count > 0u) {
                    uint64_t rng_st = seeds[b]
                                          ? (seeds[b] ^ (uint64_t(sids[b] + 1u) * 0xBF58476D1CE4E5B9ull) ^ uint64_t(eng.slot_seq_len(sids[b])))
                                          : (uint64_t(sids[b] + 1u) * 0x9E3779B97F4A7C15ull ^ uint64_t(eng.slot_seq_len(sids[b]) * 2654435761ull));
                    nt = int32_t(top64[b].sample(rng_st));
                }
                std::fprintf(stdout, " %d", nt);
            }
            std::fprintf(stdout, "\n");
            std::fflush(stdout);
        } else if (cmd == "BATCH_STEP") {
            // BATCH_STEP <B> <slot_0> <tok_0> ... <slot_{B-1}> <tok_{B-1}> [temp=F top_p=F top_k=N min_p=F seed=N]
            uint32_t B = 0u;
            iss >> B;
            uint32_t sids[Ds41Tp4Engine::kMaxBatchSlots]{};
            int32_t toks[Ds41Tp4Engine::kMaxBatchSlots]{};
            for (uint32_t b = 0u; b < B && b < Ds41Tp4Engine::kMaxBatchSlots; ++b) {
                iss >> sids[b] >> toks[b];
            }
            float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
            uint32_t top_k = 0u;
            uint64_t seed = 0ull;
            bool seeded = false;
            std::string kv;
            while (iss >> kv) {
                auto eq = kv.find('=');
                if (eq == std::string::npos) continue;
                const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
                if (k == "temp" || k == "temperature") temp = std::stof(v);
                else if (k == "top_p") top_p = std::stof(v);
                else if (k == "top_k") top_k = uint32_t(std::stoul(v));
                else if (k == "min_p") min_p = std::stof(v);
                else if (k == "seed") { seeded = true; seed = std::stoull(v); }
            }
            uint32_t greedy[Ds41Tp4Engine::kMaxBatchSlots]{};
            TopKLogits64 top64[Ds41Tp4Engine::kMaxBatchSlots]{};
            eng.forward_multi_seq(sids, toks, B, greedy, (temp > 0.0f) ? top64 : nullptr,
                                  temp, top_p, top_k, min_p);
            std::fprintf(stdout, "BTOK");
            for (uint32_t b = 0u; b < B; ++b) {
                int32_t nt = int32_t(greedy[b]);
                if (temp > 0.0f && top64[b].count > 0u) {
                    uint64_t rng_st = seeded ? (seed ^ (uint64_t(sids[b] + 1u) * 0xBF58476D1CE4E5B9ull) ^ uint64_t(eng.slot_seq_len(sids[b])))
                                             : (uint64_t(sids[b] + 1u) * 0x9E3779B97F4A7C15ull ^ uint64_t(eng.slot_seq_len(sids[b]) * 2654435761ull));
                    nt = int32_t(top64[b].sample(rng_st));
                }
                std::fprintf(stdout, " %d", nt);
            }
            std::fprintf(stdout, "\n");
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
    std::string prompts_path, out_path, batch_bench_list;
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
            else if (m == "rco-asym") opt.expert_mode = ExpertMode::RcoAsym;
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
        else if (a == "--tasq-idx") opt.tasq_idx = true;
        else if (a == "--tasq-rerank" && hv) opt.tasq_rerank = uint32_t(std::stoul(argv[++i]));
        else if (a == "--tasq-thresh" && hv) opt.tasq_thresh = uint32_t(std::stoul(argv[++i]));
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
        else if (a == "--batch-bench" && hv) batch_bench_list = argv[++i];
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
        const std::string arch = detect_pack_arch(opt.pack_dir);
        if (arch == "inkling2_loop") {
            Inkling2Options iopt{};
            iopt.pack_path = opt.pack_dir;
            iopt.cache_dir = opt.cache_dir;
            iopt.dense_fmt = BH_FMT_BFP8;
            iopt.exp_fmt   = (opt.dense_fmt == BH_FMT_BFP8 && opt.tier1b_dense) ? BH_FMT_BFP8 : BH_FMT_BFP4;
            iopt.gsq_opt   = opt.gsq_opt_exp;
            iopt.max_ctx   = opt.max_ctx;
            iopt.profile   = opt.profile;
            auto ieng = std::make_unique<Inkling2Tp4Engine>();
            ieng->open(brisc_bh_gsq_bin, sizeof(brisc_bh_gsq_bin), iopt);
            return run_alt_engine(*ieng, serve_mode, prompts_path, batch_bench_list, out_path, max_new, cli_sp, opt.profile);
        }
        if (arch == "nemochonk") {
            NemoChonkOptions nopt{};
            nopt.pack_path = opt.pack_dir;
            nopt.cache_dir = opt.cache_dir;
            nopt.dense_fmt = BH_FMT_BFP8;
            nopt.exp_fmt   = (opt.dense_fmt == BH_FMT_BFP8 && opt.tier1b_dense) ? BH_FMT_BFP8 : BH_FMT_BFP4;
            nopt.gsq_opt   = opt.gsq_opt_exp;
            nopt.max_ctx   = opt.max_ctx;
            nopt.profile   = opt.profile;
            auto neng = std::make_unique<NemoChonkTp4Engine>();
            neng->open(brisc_bh_gsq_bin, sizeof(brisc_bh_gsq_bin), nopt);
            return run_alt_engine(*neng, serve_mode, prompts_path, batch_bench_list, out_path, max_new, cli_sp, opt.profile);
        }
        if (arch == "hy_v4_flash") {
            Hy41Options hopt{};
            hopt.pack_path = opt.pack_dir;
            hopt.cache_dir = opt.cache_dir;
            hopt.dense_fmt = BH_FMT_BFP8;
            hopt.exp_fmt   = (opt.expert_mode == ExpertMode::Hybrid) ? BH_FMT_BFP2 : BH_FMT_BFP4;
            hopt.gsq_opt   = opt.gsq_opt_exp;
            hopt.max_ctx   = opt.max_ctx;
            hopt.profile   = opt.profile;
            auto heng = std::make_unique<Hy41Tp4Engine>();
            heng->open(brisc_bh_gsq_bin, sizeof(brisc_bh_gsq_bin), hopt);
            return run_alt_engine(*heng, serve_mode, prompts_path, batch_bench_list, out_path, max_new, cli_sp, opt.profile);
        }

        Ds41Tp4Engine eng;
        eng.open(brisc_bh_gsq_bin, sizeof(brisc_bh_gsq_bin), opt);

        if (serve_mode) return run_serve(eng);

        if (!batch_bench_list.empty()) {
            std::vector<std::vector<int32_t>> all_prompts;
            std::vector<std::string> all_names;
            if (!prompts_path.empty()) {
                std::ifstream pin(prompts_path);
                if (!pin) {
                    std::fprintf(stderr, "Cannot open prompts file: %s\n", prompts_path.c_str());
                    return 1;
                }
                std::string pl;
                while (std::getline(pin, pl)) {
                    if (pl.empty()) continue;
                    Json j = parse_json(pl);
                    const Json *jp = j.find("prompt_ids");
                    if (!jp || jp->type != Json::Type::array) continue;
                    std::string nm = "p" + std::to_string(all_prompts.size());
                    if (const Json *jn = j.find("name"); jn && jn->type == Json::Type::string) nm = jn->text;
                    std::vector<int32_t> pids;
                    for (const auto &it : jp->items) pids.push_back(int32_t(it.number));
                    all_prompts.push_back(std::move(pids));
                    all_names.push_back(std::move(nm));
                }
            }
            if (all_prompts.empty()) {
                std::fprintf(stderr, "--batch-bench requires --prompts FILE.jsonl\n");
                return 1;
            }
            // Collect B=1 reference outputs for exact multi-sequence parity verification!
            std::vector<std::vector<int32_t>> ref_b1(all_prompts.size());
            std::vector<uint32_t> bs;
            {
                std::istringstream bss(batch_bench_list);
                std::string tok;
                while (std::getline(bss, tok, ',')) {
                    if (!tok.empty()) bs.push_back(uint32_t(std::stoul(tok)));
                }
            }
            for (uint32_t B : bs) {
                eng.prof().reset();
                auto r = eng.run_continuous_batch_bench(all_prompts, B, max_new);
                uint32_t exact_matches = 0u, ref_checked = 0u;
                if (B == 1u) {
                    ref_b1[0] = r.generated[0];
                } else {
                    if (!ref_b1[0].empty()) {
                        ++ref_checked;
                        if (r.generated[0] == ref_b1[0]) ++exact_matches;
                    }
                }
                std::fprintf(stderr,
                             "[moduqb2-CB] B=%2u | prefill=%.1f ms | decode=%.1f ms (%u tok) | "
                             "agg=%7.2f tok/s | per_user=%6.2f tok/s | parity_vs_B1=%u/%u\n",
                             B, r.prefill_ms, r.decode_ms, r.total_gen_tokens,
                             r.agg_tok_s, r.user_tok_s, exact_matches, ref_checked);
                if (opt.profile) {
                    std::string tag = "CB_B" + std::to_string(B);
                    eng.prof().print(tag.c_str());
                }
                if (!out_path.empty() && B == bs.back()) {
                    std::ofstream pout(out_path);
                    for (uint32_t b = 0u; b < B; ++b) {
                        const uint32_t pi = b % uint32_t(all_prompts.size());
                        pout << "{\"name\": ";
                        std::string sn;
                        append_json(sn, all_names[pi] + "_slot" + std::to_string(b));
                        pout << sn << ", \"ids\": [";
                        for (size_t i = 0; i < r.generated[b].size(); ++i) pout << (i ? "," : "") << r.generated[b][i];
                        pout << "]}\n";
                    }
                }
            }
            return 0;
        }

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
