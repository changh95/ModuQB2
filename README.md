# ModuQB2

**QB2 for everyone - ModuQB2**

Modular 5-tier heterogeneous Mixture-of-Experts (MoE) inference framework purpose-built for Tenstorrent QuietBox 2.

ModuQB2 orchestrates the entire QuietBox 2 workstation as a single unified compute fabric:

- **Tier 0**: `2× P300c = 4× Blackhole ASICs` (`480` Tensix tiles, `127.5 GiB` GDDR6, `400G ERISC1` 2-link bidirectional ring)
- **Tier 1**: `16×` on-die **SiFive X280 RVV 1.0** cores (`4×` per ASIC) for routing, SSM recurrence, sampling, and async KV flush
- **Tier 2**: **AMD Ryzen 7 9700X** (Zen 5 AVX-512/VNNI) for Stage-1 compressed KV scanning, Engram lookup, cold experts, and speculative tree orchestration
- **Tier 3**: `249 GiB` **Host DDR5** for warm/cold experts, Engram tables, and compressed 1M+ KV arenas
- **Tier 4**: `3.6 TB` **NVMe SSD** for persistent TP=4 weight caches, `io_uring` cold expert swap, and position-independent `*.pfx` KV prefix caches

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the complete L1/DMA/ERISC ABI and dataflow blueprint, and **[docs/ROADMAP.md](docs/ROADMAP.md)** for the M1–M6 engineering roadmap and research-backed `kv-engine` (`OptR`, `TaSQ`, `LoopVQ`).

---

## Verified QuietBox 2 4-Chip Silicon Baseline

Measured on **DeepSeek-V4.1-Flash-1214 (748.5B, 40L, 384E top-6 + 1 shared)** running **100% GDDR6 hybrid experts** (`BFP2_b` HOT + `BH-TQ1_75` COLD) with **DSpark-3 MXFP4** speculative decoding on `4× Blackhole P300c` (`1,350 MHz` `tt_aiclk`, `0` thermal trips):

| Configuration | `CORE7` Pass | `CORE7` Decode (`avg / peak`) | `CODE2` Verify-Only | `GSM8K-10` Accuracy | `GSM8K-10` Decode (`avg / peak`) | Peak ASIC Temp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1 Speed (`IQ1_M` hybrid, `bfp4` dense, `--bh-router`, 1214 heat, `L2CPU=0`)** | **7 / 7** | **`114.94 / 150.49 tok/s`** | **`162.2 tok/s`** *(DSpark acc `86.3%`)* | **9 / 10** | **`116.78 / 135.28 tok/s`** | `62.6 °C` |
| **M3 Speed+Quality (`IQ1_M` hybrid, `kKvFp4`, `--bh-router`, `--price`)** | **7 / 7** | **`110.59 / 138.22 tok/s`** | `147.6 tok/s` | **10 / 10** | **`115.79 / 131.32 tok/s`** | `50.1 °C` |
| **M1 Quality (`IQ2_XXS` hybrid, `tier1b` `BFP8` dense/head + `BFP4` draft, `--bh-router`)** | **7 / 7** | **`97.52 / 127.09 tok/s`** | `135.9 tok/s` *(gsm8k-006 `146.3`)* | **10 / 10** | **`106.44 / 134.35 tok/s`** | `58.9 °C` |
| **M3 Lossless `T=0.6` (`IQ2_XXS` `tier1b`, `kKvFp4`, Leviathan `TopKLogits64`, `--price`)** | **7 / 7** | **`99.15 / 126.62 tok/s`** | `135.0 tok/s` *(acc **`93.7%`**)* | 7 / 10 *(T=0.6)* | **`103.26 / 116.49 tok/s`** | `50.1 °C` |
| **M2 Compressed KV (`IQ2_XXS` `tier1b`, `kKvFp4 288 B/r` + `kKvFp4p 80 B/r`, `3.4×` smaller KV)** | **7 / 7** | **`96.25 / 119.57 tok/s`** | `127.9 tok/s` *(gsm8k-006 **`150.7`**)* | **9 / 10** | **`105.10 / 138.59 tok/s`** | `58.7 °C` |
| Pre-M1 Baseline (`IQ1_M` hybrid) | **7 / 7** | `94.19 / 132.18 tok/s` | `141.4 tok/s` | 8 / 10 | `97.28 / 118.80 tok/s` | `51.6 °C` |

### Verified M3 400G `ERISC1` Ring & `16× SiFive X280` Gate 0 (`4× Blackhole P300c`)

Measured on `4× Blackhole P300c` (`16` active `ERISC1` cores discovered dynamically `dev 0→1→2→3→0`, `ERISC0` untouched, `1,350 MHz`, peak ASIC **`48.8 °C`**, `0` thermal trips):

| Collective / Bring-Up Check | Payload | Latency | Per-Chip Ring BW | Verification |
| :--- | :---: | :---: | :---: | :--- |
| **L1 All-Gather** (`T=1` / `T=6` / `160 KiB`) | `10 / 60 / 160 KiB` | **`2.75 / 4.45 / 8.05 us`** | `11.2 / 41.4 / 61.1 GB/s` | Bit-exact across `4×3` peers |
| **GDDR6 `STRIPED8` All-Gather** | `1 / 8 / 32 MiB/ch` | `44.7 / 346.6 / 1395.6 us` | **`70.43 / 72.60 / 72.13 GB/s`** | Bit-exact across `4×3×8` channels |
| **GDDR6 `RS_STRIPED8` Reduce-Scatter** | `4 MiB/shard` | `205.3 us` | **`61.30 GB/s`** | Bit-exact across `4×3×8` channels |
| **`16× SiFive X280` RVV 1.0 Firmware + Gate 0** | `x280_fw.elf` (`9,096 B`) | `Q2Queue` `119.6 Mops/s` | `14/14` `vrgather.vv` **`LMUL=1`** | `L2CPU_ENABLE` ON→OFF toggle PASS |

### Verified M4 Multi-Model Looped Canary (`Inkling-2-Mini` 48-Visit) & Advanced `kv-engine` (`OptR` / `LoopVQ`)

Measured on **Wave 4A `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`** (`26.4B`, `704` tensors, `24L → 48` looped visits `12L×3`, `3,072/3,072` `BFP4_b` experts + `BFP8_b` dense 100% GDDR6-resident, `15.8 s` pack+upload on `4× Blackhole P300c`, `1,350 MHz`, peak ASIC **`43.8 °C`**, `0` thermal trips):

| M4 Benchmark | Batch / Context | Latency | Throughput / Speedup | Quality / Parity |
| :--- | :---: | :---: | :---: | :--- |
| **Wave 4A `Inkling-2-Mini` 48-Visit Looped (`T=1`)** | `T = 1` (`48` visits) | **`6.70 ms`** | **`149.2 tok/s`** | `100%` GDDR6 (`BFP8+BFP4`), `top1` consistent |
| **Wave 4A `Inkling-2-Mini` 48-Visit Looped (`T=4 / T=6`)** | `T = 4 / 6` | **`14.59 / 18.76 ms`** | **`274.2 / 319.8 tok/s`** | `bh_dense=3.72, bh_moe=12.80, bh_head=0.52 ms` |
| **`OptR-INT2` (`2.25 BPE`) vs `OptR-BFP2_b` vs BF16** | `L=16K, 32H, d=128` | **`216.5 us`** *(vs `2611 us`)* | **`12.06×`** vs BF16 *(vs `5.80×` `BFP2_b`)* | **`10.12 dB`** SQNR (`+4.70 dB`), `best_held` `24/24` (`100%`) |
| **`LoopVQ` (`T_c=2/3`, `0.50 BPE`, `32×` / `64×`)** | `L=16K, 32H` No-RoPE | **`294.9 us`** Hist `P·V` | **`8.69×`** vs BF16 `P·V` | STE-free KL **`5.63×`↓** / MSE **`716×`↓**, err `3.28e-7` |
| **`SharedCosSinRoPE` Multi-Request Batch** | `B=8, H=64, d=128` | **`1.35 / 1.96 us`** | **`1.88–2.20×`** unshared / **`100–141×`** trig | `0 ULP` bit-exact (`memcmp == 0`) |

### Verified M5 Blackhole-Native `GSQ-RCO v2` & Tensix `BH_CYCLES_LO/HI` Peak Kernel Proofs

| M5 Kernel / Quantizer | Hardware / Workload | Measured Result | Improvement / Comparison |
| :--- | :--- | :--- | :--- |
| **`H32 + LDLQ + TB1920` (`1.875 bpw`)** | Heavy-tailed MoE `[512×2048]` | **`9.34 dB` SQNR**, `cos=0.9400` | **`+3.82 dB`** vs `BH-TQ1_75` (`5.52 dB`) & **`+2.87 dB`** vs `2.50b BFP2_b` |
| **`H32 + MXFP4 Along-K` (`4.25 bpw`)** | Heavy-tailed MoE `[512×2048]` | **`19.40 dB` SQNR**, `cos=0.9942` | **`+2.27 dB`** vs `4.50b BFP4_b` (`17.13 dB`), `1.375B-0.375A` FPU-native |
| **`AsymmetricRcoSolver` `(GU, DN)`** | `40L×384E` (`30,720` jobs, `120 GiB`) | **`3.61 ms`** solve, `100.0%` fit | **`2.96×`** lower distortion vs unif `TQ1_75` (`hot DN 4.19b` vs `cold GU 1.75b`) |
| **Blackhole L1 Repack (`256 KiB`, `BH_CYCLES`)** | `1w` vs `8w lw8→sw8` vs `5-RISC` | `737.8k` → **`308.5k`** → **`55.0k cy`** | **`2.39×`** (`8-word`) / **`13.40×`** (`5-RISC` parallel = `4.76 B/cy`) |
| **Blackhole FPU `MVMUL` (`BH_CYCLES`, 256 ops)** | `LoFi` / `HiFi2 (fincr=2)` / `HiFi4` | **`4.92`** / **`10.20`** / **`21.80 cy/op`** | Zero DST stall via `TTI_REPLAY`; `TB1920` SFPU = **`12.52 cy/64-elem`** |

### Verified M6 Multi-Tenant Serving (`SmartQueue` 4-Lane), Multi-Topology & Extended TTC

| M6 Deliverable | Verification Scope | Measured Result |
| :--- | :--- | :--- |
| **`SmartQueue` 4-Lane + Continuous Batching (`B=1..16`)** | `tests/test_server.py` (`11/11` endpoints + `32` concurrent) | Exact `INTERACTIVE > SPEC_BATCH > LONG_PREFILL > PREFIX_WARMUP`, `97.3%` prefix hit, `0` leaked slots |
| **Live 5-Tier Telemetry Dashboard (`/dashboard`, `/v1/telemetry`)** | Live `748.5B` `4× Blackhole` HTTP/SSE soak (OpenAI + Anthropic `T=0` & `T=0.6`) | `4/4` concurrent live requests OK (`104.7` peak tok/s, `44.4 °C`, `0` trips, `0` leaked slots) |
| **`TopologyPlanner` (`1× P150a`, `QB2 4× BH`, `8× BH`)** | `44` plans (`11` models × `4` topologies) | `44/44` valid (`%64`/`%16` aligned, `<= 95%` GDDR6, automatic DDR5 spill & `ERISC` ring/torus) |
| **Extended Adaptive-Depth TTC (`Ouro`, `Huginn`)** | `LoopGraph` + `SlotAliasMap` + `TtcAdaptiveRunner` | `Huginn` `132` visits in `8` physical KV slots (`16.5×` sharing), **`82.3%`** TTC compute saved (`Ouro`: **`53.6%`**) |

### Verified M2 Long-Context Prefill, NIAH & 3-Tier `*.pfx` Prefix Reuse (`4× Blackhole P300c`)

Measured on `DeepSeek-V4.1-Flash-1214` (`IQ2_XXS` hybrid, `tier1b`, `kKvFp4 288 B/r` + `kKvFp4p 80 B/r`, `M9c WO_CHAIN`, `M10c` 4-chip `BFP8_K` Indexer, bit-exact YOCO `kv_only=1`, `--prefill-chunk 2048`, `0` thermal trips, peak ASIC **`58.67 °C`**):

| Test | Context | Prefill Time / Speed | Decode Speed | Verification Result |
| :--- | :---: | :---: | :---: | :--- |
| **4K NIAH (no YOCO skip)** | `4,096` | `22.45 s` (`182.5 tok/s`) | `61.67 tok/s` | Exact needle `QB2-ALPHA-7391` (`eos=1`) |
| **4K NIAH (YOCO `kv_only=1`)** | `4,096` | **`18.17 s` (`225.4 tok/s`, `1.24×`)** | `60.36 tok/s` | **100% bit-exact** token-ID match vs no-YOCO (`QB2-ALPHA-7391`) |
| **16K NIAH (`M10c` 4-chip `BFP8_K`)** | `16,384` | **`49.58 s` (`330.5 tok/s`)** | **`78.80 tok/s`** *(95.8 verify)* | Exact needle `QB2-SIGMA-4829` (`eos=1`, `cpu_idx=4.84 ms`) |
| **32K NIAH (`M10c` 4-chip `BFP8_K`)** | `32,768` | **`92.72 s` (`353.4 tok/s`)** | `48.65 tok/s` *(58.9 verify)* | Exact needle `QB2-OMEGA-9156` (`eos=1`, `cpu_idx=6.10 ms`) |
| **`--serve SAVE/RESTORE *.pfx`** | `4,105` | **`123.7 ms` (`147×` vs cold)** | **`90.0 tok/s`** | `4,105/4,105` tokens reused bit-exactly across `RESET` (`QB2-ALPHA-7391`) |

---

## Target Model Roster (8 + 1 Flash & Looped MoE Families)

Full specifications and milestone assignments live in **[docs/ROADMAP.md](docs/ROADMAP.md#4-target-model-roster-8--1-flash--looped-moe-families)**.

| Model Family | Role | Key Architectural Features |
| :--- | :--- | :--- |
| **DeepSeek-V4.1-Flash-1214** | Flagship #1 | 748.5B, 40L, 384E top-6 + 1 shared, MLA (`K=V`) + Sparse Indexer, YOCO `L2/8/14/20`, mHC, 103 GiB Engram, DSpark-3 MXFP4 |
| **GLM-5.4** | Flagship #2 | 744B/754B (MTP+Vision), `78L→106` visits (`28L×2` Looped, `loop_damp_gates`), 256E top-8 + 1 shared, MLA + DSA top-2048 + `IndexShare` + Pass-2 SWA, 1M ctx |
| **Inkling-2-Mini** | Looped Canary | 26.4B (~20 GiB NVFP4+MXFP8), `24L→48` visits (`12L×3` Looped, `varloop`), No RoPE RelPos + 20 SWA / 4 Global + Short Conv `k=4` + rank-64 `messages` + Block `AttnRes`, 128E top-8 SITU |
| **Mistral 5 Flash (`NemoChonk`)** | High-Speed Hybrid | 95B+ Hybrid Mamba-2/SSM + GQA + MoE (`Tier 1b BFP8/BFP4` + `Along-K`, target `300+` B=1 / `1,500+` B=8 tok/s) |
| **K-EXAONE 2.0** | Hybrid GQA MoE | Hybrid SWA + Full GQA + fine-grained MoE |
| **Ling 3.3 Flash** | Ultra-Sparse Flash | High-sparsity Flash MoE + MTP + MLA/GQA |
| **Hy4 Flash** | Linear+Full Hybrid | Hybrid Linear / Full Attention + MoE |
| **Motif-3** | Hybrid MoE | MoE / Hybrid Attention |
| **Qwen3.8-Flash-Next** *(Optional)* | Unified Adapter | GDN + QSA + PLE + MTP-4 |

---

## Quickstart

### 1. Build & Run Host Tests

```sh
# Build the ModuQB2 engine and bare-metal Blackhole firmware
make

# Run host unit tests (SIMD, quantization, ABI checks — no hardware needed)
make test
```

### 2. Run on QuietBox 2 with Thermal Guard & Evaluation Grader

Always verify silicon temperature before a benchmark run and keep `tools/thermal_log.py` running beside every device process:

```sh
# Wait until all 4 Blackhole ASICs are cool (< 50 C)
python3 tools/thermal_log.py wait-cool --below 50

# Start sysfs-only thermal & clock guard (auto-aborts at 85 C)
rm -f /tmp/moduqb2.stop
python3 tools/thermal_log.py log \
  --out /tmp/thermal.jsonl \
  --interval 1 \
  --abort-c 85 \
  --stop-file /tmp/moduqb2.stop &
THERM_PID=$!

# Execute 4-chip inference on DeepSeek-V4.1-Flash-1214
./build/moduqb2 \
  --pack /path/to/ds41-gguf-dir \
  --dspark /path/to/dspark3-mxfp4.gguf \
  --cache-dir /path/to/nvme-tp4-cache \
  --expert-mode hybrid \
  --gsq-opt \
  --prompts /path/to/eval17.jsonl \
  --out /tmp/eval_out.jsonl \
  --max-new 384

# Stop thermal logger and print summary
touch /tmp/moduqb2.stop
wait "$THERM_PID"
python3 tools/thermal_log.py summary /tmp/thermal.jsonl

# Decode and grade CORE7 + GSM8K-10 accuracy and throughput
python3 tools/grade_eval.py /tmp/eval_out.jsonl /path/to/eval17.jsonl
```

---

## QuietBox 2 Hardware Safety Guidelines

ModuQB2 programs Blackhole Tensix and ERISC cores directly on bare metal. Follow these operational rules strictly:

1. **One device process at a time**: Never run multiple processes accessing `/dev/tenstorrent/*` simultaneously.
2. **Mandatory `< 85 °C` thermal guard**: Always run silicon workloads alongside `tools/thermal_log.py log --abort-c 85` (reads sysfs only; never opens device nodes) and discard any speed run where `tt_therm_trip_count > 0`.
3. **Never flash or hard-reset boards**: **NEVER** run `tt-flash` or `tt-smi -glx_reset*`.
4. **Reset cleanly between firmware stacks**: Run `tt-smi -r` whenever switching between ModuQB2 bare-metal firmware and another Tenstorrent firmware stack.

---

## License

ModuQB2 is licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for third-party attributions (`tt-lab` / `bh-gsq-tp4` Apache-2.0 components and vendored CPU-only `ggml` MIT components).
