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
| **M1 Flagship (`IQ1_M` hybrid, `--bh-router`, K-shard `wo_b`/`fc`, fused mHC, 1214 heat, `L2CPU=0`)** | **7 / 7** | **`114.94 / 150.49 tok/s`** | **`162.2 tok/s`** *(DSpark acc `86.3%`)* | **9 / 10** | **`116.78 / 135.28 tok/s`** | `62.6 °C` |
| Baseline (`IQ1_M` hybrid, pre-M1) | **7 / 7** | `94.19 / 132.18 tok/s` | `141.4 tok/s` | 8 / 10 | `97.28 / 118.80 tok/s` | `51.6 °C` |
| Baseline (`IQ2_XXS` hybrid `--gsq-opt`, pre-M1) | **7 / 7** | `80.57 / 121.80 tok/s` | `148.5 tok/s` *(DSpark acc `87.7%`)* | 6 / 10 strict-384 *(9/10 CoT)* | `93.23 / 115.71 tok/s` | `58.7 °C` |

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
