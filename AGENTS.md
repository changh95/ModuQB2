# AGENTS.md

Developer and AI-agent operating manual for **ModuQB2**, an open-source 5-tier heterogeneous MoE inference framework purpose-built for Tenstorrent QuietBox 2 (`2× P300c = 4× Blackhole ASICs`, 480 Tensix tiles, 127.5 GiB GDDR6, 400G ERISC1 Ring, 16× on-die SiFive X280 RVV 1.0 cores, AMD Ryzen 7 9700X Zen 5 AVX-512, 249 GiB DDR5, 3.6 TB NVMe SSD).

Read `docs/ARCHITECTURE.md` before modifying runtime ABIs or memory maps, and `docs/ROADMAP.md` before planning new subsystem work.

## Repository Layout

```text
runtime/
  blackhole/   Bare-metal 5-RISC Blackhole Tensix & 400G ERISC1 firmware, SFPU assembler, PCIe/DMA driver
  x280/        On-die 16x SiFive X280 RVV 1.0 sidecar plane (M3+)
engine/
  common/      GGUF parser, tensor helpers, fast math, sampling, JSON, Unicode/BPE utilities
  host/        Zen 5 AVX-512/VNNI SIMD kernels, TP=4 worker pool, host execution lanes, IQ tables
  quant/       Blackhole-native GSQ/RCO packers & calibration (BFP8/BFP4/BFP2_b/TQ1_75/IQ3/TB1920/MXFP4)
  kv/          Unified kv-engine (Slot-Aliased Paged KV Arena, OptR, TaSQ, LoopVQ, 3-tier prefix cache)
  spec/        Universal speculative engine (DSpark/MTP/DFlash2/suffix, Comb Tree + PRICE, lossless T>0)
  models/      LoopGraph IR and Flash/Looped MoE family adapters
tools/         Thermal guard (thermal_log.py), eval grader (grade_eval.py), profiling & calibration scripts
tests/         Host unit tests (SIMD, quant, KV, spec, graph) and integration harnesses
third_party/
  ggml/        Vendored CPU-only ggml math/quant primitives (MIT License)
docs/          ROADMAP.md, ARCHITECTURE.md
```

## Build & Test Commands

```sh
# Build ModuQB2 engine + Blackhole firmware
make

# Run host unit & verification test suite (no hardware required)
make test

# Build and statically audit Blackhole firmware directly
make -C runtime/blackhole
```

Firmware builds run static safety checks (`runtime/blackhole/tools/check_tp.py`, `check_reads.py`, `check_stack.py`) to catch thread-pointer hazards, unguarded MMIO reads, and BRISC/TRISC stack overflow. Never disable or bypass these checks.

## QuietBox 2 Hardware Safety Rules

QuietBox 2 hosts bare-metal Blackhole silicon. Follow every rule without exception:

1. **Single device process**: Never run more than one process opening `/dev/tenstorrent/*` concurrently. Check for existing device holders before launching any silicon test or benchmark.
2. **Thermal guard (`< 85 °C`)**: Always run device workloads under `tools/thermal_log.py log --abort-c 85 ...`. Before starting a timed speed run, wait for cool silicon (`tools/thermal_log.py wait-cool --below 50`). Never trust a benchmark run with a non-zero `tt_therm_trip_count`.
3. **Forbidden commands**: **NEVER** run `tt-flash` or `tt-smi -glx_reset*` (or any destructive SPI/board-level flash command).
4. **Clean firmware handoff**: Run `tt-smi -r` when switching between ModuQB2 bare-metal firmware and any other firmware stack.
5. **Protected L1 & DRAM regions**: Never clobber the ARC throttle scratch region `BH_L1_ARC_SCRATCH_ADDR` (`[0x000010, 0x000020)`) on any Tensix tile. Respect 64-byte alignment on all GDDR6 NoC transfers.

## Coding Style & Engineering Standards

- **Languages**: Host code targets C++20 (`g++ -std=gnu++20`, AVX-512/VNNI enabled on Zen 5); Blackhole firmware targets freestanding RISC-V (`riscv-tt-elf-g++`, `-fno-exceptions -fno-rtti`).
- **ABI discipline**: Keep shared host/device layouts in `runtime/blackhole/src/bh_gsq_abi.h` and `runtime/blackhole/erisc/qb2_eth.h` with explicit `static_assert` size and alignment checks.
- **Hot-path hygiene**: Zero dynamic heap allocations, zero blocking I/O, and zero unnecessary synchronization inside per-token decode loops.
- **Licensing**: Use `// SPDX-License-Identifier: Apache-2.0` on all new C/C++/assembly files and `# SPDX-License-Identifier: Apache-2.0` on scripts.
- **Documentation tone**: Sharp, concise technical English. Plain sentences, exact numbers, zero marketing fluff.

## Measurement & Verification Discipline

- **Verify before claiming**: Never report a speed, memory, or accuracy result without running it.
- **State full conditions**: Record model family, quantization pack, CLI flags, prompt suite, `tt_aiclk` MHz, peak ASIC temperature, thermal trip count, and quality score (`tools/grade_eval.py`).
- **Separate facts from estimates**: Label cycle-model calculations or code-reading insights explicitly as unconfirmed static analysis until verified on QuietBox 2 silicon.
- **No silent regressions**: Speed optimizations must preserve evaluation accuracy (e.g., `CORE7` and `GSM8K-10`) and clean stack-canary/error-register status.
