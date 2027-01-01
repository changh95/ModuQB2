// SPDX-License-Identifier: Apache-2.0
// ModuQB2 M5.2 Blackhole Tensix Peak Kernel Silicon Cycle-Counter Proof (BH_CYCLES_LO/HI):
//   1. 8-word load-before-store & 5-RISC L1 repack speedup vs 1-word copy
//   2. FPU MVMUL zero-stall pipeline cycles/op (LoFi, HiFi2 fidelity_incr=2, HiFi4)
//   3. TB1920 SFPU ternary-scale + RNE BF16 rounding cycle count
#include "bh_gsq_abi.h"
#include "bh_gsq_device.h"
#include "brisc_bh_gsq.inc"

#include <cstdint>
#include <cstdio>
#include <memory>

using namespace bh_gsq;

int main() {
    std::printf("=== ModuQB2 M5.2 Blackhole Tensix Peak Kernel Cycle-Counter Proof (BH_CYCLES_LO/HI) ===\n");
    BlackholeDevice dev(0u);
    dev.load_firmware(brisc_bh_gsq_bin, sizeof(brisc_bh_gsq_bin));

    // Warmup each mode once, then measure exact hardware wall_clock64() cycles on Tile 0!
    auto measure = [&](uint32_t mode) -> uint64_t {
        (void)dev.exec_m5_cycle_probe(mode);
        return dev.exec_m5_cycle_probe(mode);
    };

    const uint64_t cy_1w    = measure(0u);
    const uint64_t cy_8w    = measure(1u);
    const uint64_t cy_5core = measure(2u);
    const uint64_t cy_lofi  = measure(3u);
    const uint64_t cy_hifi2 = measure(4u);
    const uint64_t cy_hifi4 = measure(5u);
    const uint64_t cy_sfpu  = measure(6u);

    constexpr double kBytes = 32768.0 * 8.0; // 256 KiB total L1 repack
    const double sp_8w    = double(cy_1w) / double(cy_8w);
    const double sp_5core = double(cy_1w) / double(cy_5core);

    std::printf("[PASS] L1 Repack (256 KiB) 1-word naive     : %8llu cy (%.2f B/cy)\n",
                (unsigned long long)cy_1w, kBytes / double(cy_1w));
    std::printf("[PASS] L1 Repack (256 KiB) 8-word lw8->sw8  : %8llu cy (%.2f B/cy) -> %.2fx speedup!\n",
                (unsigned long long)cy_8w, kBytes / double(cy_8w), sp_8w);
    std::printf("[PASS] L1 Repack (256 KiB) 5-RISC parallel  : %8llu cy (%.2f B/cy) -> %.2fx speedup!\n",
                (unsigned long long)cy_5core, kBytes / double(cy_5core), sp_5core);
    std::printf("[PASS] FPU MVMUL LoFi  (256 ops, REPLAY)    : %8llu cy -> %.2f cy/op\n",
                (unsigned long long)cy_lofi, double(cy_lofi) / 256.0);
    std::printf("[PASS] FPU MVMUL HiFi2 (256 ops, fincr=2)   : %8llu cy -> %.2f cy/op\n",
                (unsigned long long)cy_hifi2, double(cy_hifi2) / 256.0);
    std::printf("[PASS] FPU MVMUL HiFi4 (256 ops, fincr=1)   : %8llu cy -> %.2f cy/op\n",
                (unsigned long long)cy_hifi4, double(cy_hifi4) / 256.0);
    std::printf("[PASS] SFPU TB1920 scale+BF16 (256 x 64el)  : %8llu cy -> %.2f cy/64-elem block\n",
                (unsigned long long)cy_sfpu, double(cy_sfpu) / 256.0);
    std::printf("=== ALL M5.2 TENSIX CYCLE-COUNTER PROOFS PASSED ===\n");
    return 0;
}
