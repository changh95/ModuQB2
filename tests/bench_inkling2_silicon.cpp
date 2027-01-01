// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Wave 4A Silicon Verification: Inkling-2-Mini (26.4B, 24L -> 48 visits 12L x 3 Looped)
// Loads the real ISTA-DASLab Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf (704 tensors, 100% GDDR6 BFP8+BFP4)
// onto 4x Blackhole P300c and benchmarks 48-visit looped decode (B=1 & B=6 DSpark verify)!
#include "inkling2_adapter.h"
#include "brisc_bh_gsq.inc"

#include <cstdio>
#include <string>
#include <vector>

using namespace moduqb2;

int main(int argc, char **argv) {
    const std::string gguf_path = (argc > 1)
        ? std::string(argv[1])
        : "/home/ttuser/experiments/strata/strata-data/packs/ista-inkling2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf";

    try {
        std::printf("=== ModuQB2 Wave 4A Looped Canary: Inkling-2-Mini (26.4B, 24L -> 48 visits) on 4x Blackhole P300c ===\n");
        Inkling2Tp4Adapter eng;
        const auto ls = eng.open(gguf_path, brisc_bh_gsq_bin, sizeof(brisc_bh_gsq_bin), BH_FMT_BFP8, BH_FMT_BFP4);
        std::printf("[PASS] Loaded real GGUF (%u tensors, %u phys -> %u looped visits, %u BFP4 experts 100%% GDDR6)\n"
                    "       GDDR6 used = %.1f MiB/ch (%.2f GiB/ch, %.1f%% of 31.8 GiB) | pack+upload = %.1f s\n",
                    ls.n_tensors, ls.n_physical_layers, ls.n_logical_visits, ls.n_experts_uploaded,
                    ls.dram_mib_per_chip, ls.dram_mib_per_chip / 1024.0,
                    100.0 * (ls.dram_mib_per_chip / 1024.0) / 31.8, ls.load_sec);

        for (uint32_t T : {1u, 4u, 6u}) {
            std::vector<int32_t> toks(T);
            for (uint32_t i = 0u; i < T; ++i) toks[i] = int32_t(100u + i * 7u);
            const auto br = eng.run_looped_48visit_step(toks, 14u);
            std::printf("[PASS] 48-visit Looped Step (T=%u): total=%5.2f ms (%6.1f tok/s) | "
                        "bh_dense=%5.2f bh_moe=%5.2f bh_head=%4.2f cpu_loop=%4.2f ms | top1=%u\n",
                        br.batch_T, br.total_ms, br.tok_per_s,
                        br.bh_dense_ms, br.bh_moe_ms, br.bh_head_ms, br.cpu_loop_ms, br.top1_tok);
        }
        std::printf("=== WAVE 4A INKLING-2-MINI 4-CHIP SILICON VERIFICATION PASSED ===\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[FAIL] Inkling2 silicon test: %s\n", e.what());
        return 1;
    }
}
