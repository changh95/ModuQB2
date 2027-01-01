# ModuQB2 Master Roadmap

## 1. Vision

**ModuQB2** is a modular, model-agnostic **5-tier heterogeneous Mixture-of-Experts (MoE) inference framework** purpose-built for the **Tenstorrent QuietBox 2** workstation:

- **Accelerators**: `2× P300c = 4× Blackhole ASICs` (`480` usable Tensix tiles across 4 chips; `120` tiles/chip)
- **Device Memory**: `127.5 GiB` usable GDDR6 (`8` channels × `4,080 MiB` per ASIC; ~2 TB/s aggregate bandwidth)
- **Inter-Chip Fabric**: `400G ERISC1 Ring` (`4×` chips × 2-link bidirectional Ethernet ring)
- **On-Die Control & Vector Plane**: `16×` on-die **SiFive X280 RVV 1.0** cores (`4×` per Blackhole ASIC)
- **Host Compute**: **AMD Ryzen 7 9700X** (Zen 5, full-width 512-bit AVX-512 & VNNI)
- **Host Memory**: `249 GiB` DDR5
- **Non-Volatile Storage**: `3.6 TB` NVMe SSD

Frontier open-weight LLMs have converged on **Flash MoEs** (hundreds of fine-grained experts, sub-10% active parameters), **Hybrid SSM/Linear + Sparse/MLA Attention**, **Multi-Token Prediction / Block Drafting**, and **Looped / Test-Time-Compute (TTC) depth recurrence**. ModuQB2 treats QuietBox 2 as a single cohesive 5-tier computer—keeping hot weights, dense/MLA math, and compressed attention indices in Blackhole GDDR6 + Tensix L1, delegating stateful routing/SSM/control loops to the 16× on-die X280 RVV cores, overlapping cold experts, Engram tables, and Stage-1 compressed KV scanning on Zen 5 AVX-512 + 249 GiB DDR5, and backing multi-million-token prefix caches and ultra-cold experts with 3.6 TB NVMe.

---

## 2. 5-Tier Compute & Memory Fabric

| Tier | Hardware Resource | Capacity / Scale | Primary Workload in ModuQB2 |
| :--- | :--- | :--- | :--- |
| **Tier 0** | **Blackhole Tensix + 400G ERISC1 Ring** | `4×` ASICs, `480` Tensix tiles, `720 MiB` aggregate L1 (`1.5 MiB/tile`), `127.5 GiB` GDDR6, `400G` 2-link bidirectional ring (`~73 GB/s` target) | Hot/hybrid MoE experts (`BFP8`/`BFP4`/`BFP2_b`/`BH-TQ1_75`/`TB1920`/`MXFP4`), dense MLA/GQA projections, fused `WO_CHAIN`, 120-tile `INDEX_TOPK`, `TaSQ-VQ8` 1M Sparse Indexer, `SPARSE_ATTN`, on-chip TP=4 collectives |
| **Tier 1** | **16× On-Die SiFive X280 RVV 1.0** | `4×` RVV 1.0 cores per Blackhole ASIC (`L2CPU`), low-latency NoC access to tile L1 & GDDR6 | Lockless `Q2Queue` command plane, MoE router / Sinkhorn / top-k & sampling, stateful Mamba-2 / GDN / Short Conv (`k=4`) recurrence, async 8-token KV flush to DDR5 |
| **Tier 2** | **Zen 5 AVX-512 Host CPU** | AMD Ryzen 7 9700X (512-bit AVX-512, VNNI, `vpermi2b`/`vpshufb`/`vpternlogd`/`vpopcntq`, 32 MiB L3) | L3-resident Stage-1 compressed KV pilot (`K=64` / `2×4-bit` / NoPE-64 binary), cold-expert AVX-512 fallback, mHC/Engram lookup, speculative tree & `PRICE` orchestration, HTTP serving |
| **Tier 3** | **Host DDR5** | `249 GiB` | Warm/cold expert pool (`0.5 ms` DMA swap to GDDR6), 103 GiB Engram tables, 1M-context compressed KV arenas (`OptR`/`TaSQ`/`LoopVQ`/`kKvFp4`), Two-Stage `0.5b` PQ coarse retrieval indices |
| **Tier 4** | **NVMe SSD** | `3.6 TB` | Persistent pre-packed TP=4 weight cache (`~20–40 s` warm boot), `io_uring` Tier-2 cold expert streaming, position-independent `*.pfx` KV prefix cache, 1M–10M cold PQ KV archives |

---

## 3. Core Subsystems

ModuQB2 is decomposed into **6 core subsystems** unified by a declarative graph layer and standalone serving frontend:

1. **`bh-runtime`** (`runtime/blackhole/`): Bare-metal 5-RISC (`BRISC` + `TRISC0/1/2` + `NCRISC`) Blackhole Tensix runtime, custom SFPU microcode assembler (`sfpu.py`), 120-tile multicast/gather/K-split execution engine, PCIe BAR4 + 1 MiB/chip pinned DMA transport, and `400G ERISC1` 2-link bidirectional ring collectives.
2. **`x280-plane`** (`runtime/x280/`): On-die `16× SiFive X280` RVV 1.0 execution plane with lockless `Q2Queue` messaging between Tensix tiles, X280 cores, and host CPU for sub-microsecond routing, SSM recurrence, sampling, and async KV streaming.
3. **`host-hetero`** (`engine/host/`): Zen 5 AVX-512/VNNI SIMD lanes, pinned TP=4 thread pool, Level-2 CPU/Blackhole overlap scheduler, dynamic LFU 3-tier expert residency manager (`GDDR6 ↔ DDR5 ↔ NVMe`), and `io_uring` async storage backend.
4. **`quant-rco`** (`engine/quant/`): Blackhole-native Group-Shared Quantization & Rate-Constrained Optimization (`GSQ-RCO`): `Tier 1b BFP8`/`BFP4`, `Imatrix-GSQ`, `BFP2_b`, `BH-TQ1_75`, `BH-IQ3`, plus M5 `H32` Hadamard + Block-16 `LDLQ` + `TB1920` (`1.875 bpw`) + asymmetric `(GU, DN)` Lagrange RCO + native `MXFP4` FPU (`1.375B-0.375A`) + `Along-K`.
5. **`kv-engine`** (`engine/kv/`): Unified multi-tier compressed KV architecture integrating **OptR**, **TaSQ**, and **LoopVQ** over a single **`Slot-Aliased Paged KV Arena`** with transparent `GDDR6 ↔ DDR5 ↔ NVMe (*.pfx)` paging.
6. **`spec-engine`** (`engine/spec/`): Model-agnostic speculative decoding supporting external block drafters (DSpark-3), native MTP/DFlash2 heads, verbatim suffix lookahead, Isotonic Comb Tree + `PRICE` adaptive tree sizing, `e^-7` sparse logits/Top-64, and lossless `T > 0` Gumbel-Max / Leviathan verification.
7. **`model-graph` & Standalone HTTP Server** (`engine/models/`, `engine/server/`): Declarative **`LoopGraph` IR** natively representing standard, hybrid SSM/GQA/MLA, and multi-pass looped (`varloop`, `loop_damp_gates`, cross-pass messages) architectures, paired with a standalone **OpenAI- and Anthropic-compatible HTTP server** (`SmartQueue` 4-lane continuous batching).

---

## 4. Target Model Roster (8 + 1 Flash & Looped MoE Families)

| # | Model Family | Role | Architecture & Verified Specs | ModuQB2 Quant / KV / Spec Strategy |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **DeepSeek-V4.1-Flash-1214** | **Flagship #1** | **748.5B**, `40L`, `384E` top-6 + 1 shared; MLA (`K=V`, `448` NoPE + `64` RoPE) + Sparse Indexer (`64` NoPE + `64` RoPE); YOCO (`L2/8/14/20`); mHC; `103 GiB` Engram; **DSpark-3 MXFP4** drafter | 100% GDDR6 hybrid (`BFP2_b` + `BH-TQ1_75` → `TB1920`), `Tier 1b BFP8` dense/main-head + `BFP4` draft-head, `TaSQ-VQ8` 1M Indexer (`360 MiB` GDDR6), DDR5 Engram, Comb Tree + `PRICE` |
| 2 | **GLM-5.4** | **Flagship #2** | **744B / 754B** w/ MTP+Vision; **78L → 106 visits (`28L×2` Looped)** with `loop_damp_gates`; `256E` top-8 + 1 shared; MLA + DSA top-2048 + `IndexShare` + Pass-2 SWA; **1M ctx**; **MTP / DFlash2** | `LoopGraph` multi-visit IR, `LoopVQ` (`T_c=2` looped MLA), `TaSQ-VQ8` 1M Indexer, 3-tier dynamic LFU expert fabric, native MTP / DFlash2 |
| 3 | **Inkling-2-Mini** | **Looped Canary** | **26.4B** (`ISTA-DASLab` GSQ-RCO `IQ3_S` `11.43 GB` @ `99.2%` recovery, AIME25 `98.33%`, + `dspark` `0.40 GB`); **24L → 48 visits (`12L×3` Looped)** with `varloop`; **No RoPE** (RelPos) + `20` SWA / `4` Global (`L11/L17` looped `×3`) + Short Conv (`k=4`) + cross-pass rank-64 `messages` + Block `AttnRes`; `128E` top-8 SITU; **DSpark** | `LoopGraph` canary; **`LoopVQ`** (`0.50/0.25 BPE`) with pure `Q·C` LUT + Histogram `P·V` (zero RoPE overhead!); X280 Short Conv `k=4`; 100% GDDR6 resident |
| 4 | **Mistral 5 Flash (`NemoChonk`)** | **High-Speed Hybrid** | **95.2B / 6.7B active** (`ISTA-DASLab` GSQ-RCO `IQ3_S` `39.97 GB` / `IQ2_XXS..IQ3_S`); `40` blocks (`32` Gated Recurrent + `8` Sparse MQA), `28` MoE × `512E` top-10 + 1 shared; **1M ctx** | `Tier 1b BFP8/BFP4` + `Along-K`, X280 gated-recurrent state, asymmetric `TaSQ-K (1.27b) + BFP4/OptR-INT2-V`, target **`300+` B=1 / `1,500+` B=8 tok/s** |
| 5 | **K-EXAONE 2.0** | **Hybrid GQA MoE** | Hybrid **SWA + Full GQA** + fine-grained MoE | SWA kept `BF16/FP8`, Full GQA via `OptR` INT2 or `TaSQ-K + BFP4-V`, `GSQ-RCO` experts |
| 6 | **Ling 3.3 Flash** | **Ultra-Sparse Flash** | High-sparsity **Flash MoE** + **MTP** + MLA/GQA | `GSQ-RCO` GDDR6/DDR5 hybrid experts, `TaSQ`/`OptR` KV, native MTP + `PRICE` |
| 7 | **Hy4.1-flash** | **Engram + Sparse/SWA MoE** | **220B / 12B active** (`ISTA-DASLab` GSQ-RCO `IQ2_XXS..Q3_K_S`); `42L` (`12` Sparse + `30` SWA), `41` MoE × `512E` top-16 + 1 shared + **`63.5B` Engram** (bigram/trigram); **1M ctx** | Shared DDR5 Engram engine with DS4.1; SWA `BF16/FP8` + Sparse `OptR`/`TaSQ`, `GSQ-RCO` RCO-aware Blackhole packing |
| 8 | **Motif-3** | **Hybrid MoE** | **MoE / Hybrid Attention** | `LoopGraph` unified adapter, `GSQ-RCO` experts, `OptR`/`TaSQ` compressed KV |
| +1 | **Qwen3.8-Flash-Next** *(Optional)* | **Unified Adapter** | **GDN** (Gated DeltaNet) + **QSA** + **PLE** + **MTP-4** | X280 GDN recurrence, `TaSQ`/`OptR` QSA KV, DDR5 PLE table, native MTP-4 speculation |

---

## 5. Research-Backed `kv-engine` Compressed KV Architecture

Long-context serving at `128K–10M` tokens on QuietBox 2 requires compressing KV caches without breaking RoPE geometry, retrieval accuracy, prefix-cache reusability, or Blackhole/Zen 5 kernel speed. ModuQB2's `kv-engine` unifies three complementary 2026–2027 compression breakthroughs behind a single paged arena:

### 5.1 OptR — Post-RoPE Optimal Rotation & Absorbed Value Compression
*Reference: OptR (AAAI 2027, `arXiv:2608.02691`)*

- **Post-RoPE key centering + per-head Lie-algebra rotations** $(R_K, R_V)$ optimized directly on **post-$W_O$ MSE + output KL divergence**, achieving **`2.32 BPE`** with near-lossless long-context quality.
- **Zero-overhead $R_V$ absorption**: $R_V$ is **100% absorbed into $W_V$ and $W_O$** offline—zero extra runtime matrix multiplies for values.
- **`BFP4`/`BFP8`-calibrated $W_O$**: Calibration accounts for Blackhole native `BFP4`/`BFP8` $W_O$ quantization error jointly with KV quantization.
- **`(s, m)` algebraic shortcut**: Per-token scale and mean terms $(s, m)$ are folded algebraically into the query inner product instead of materializing dequantized FP16/BF16 keys.
- **Silicon bake-off**: Systematic QB2 kernel bake-off between hardware-unpacked **`OptR-BFP2_b`** (`2.50 bpw`) and SFPU/AVX-512 **bit-plane INT2** (`2.00 bpw` payload + scale/mean metadata).
- **Needle-in-a-Haystack protection**: Per-head **`best_held` INT4 protection** preserves retrieval-critical heads at `128K+` context.
- **Sliding-Window Preservation**: Short SWA layers stay in **`BF16`/`FP8`** (tiny fixed footprint, zero quality risk).

### 5.2 TaSQ — Pre-RoPE Coupled Product Vector Quantization
*Reference: TaSQ (ICLR 2027, `arXiv:2610.03027`)*

- **Pre-RoPE Coupled Product VQ** at **`1.266 BPE`** for keys using diagonal sensitivity weighting $W_h^{1/2}$, cross-head RMS normalization $s_p$, and **RoPE-preserving subspace grouping** minimizing $\det(\Sigma[G, G])^{1/|G|}$.
- **`TaSQ-VQ8` 1M Sparse Indexer (`360 MiB` 100% GDDR6)**: Configuration **`K=256, g=8, 18 B/row`** with a **`64 KiB` L1-resident codebook** shrinks the entire 1M-token Sparse Indexer for **DeepSeek-V4.1-Flash-1214** and **GLM-5.4** down to **`360 MiB`**—fitting **100% inside Blackhole GDDR6** with zero PCIe round-trips during index scoring.
- **Zen 5 L3-Resident Stage-1 Pilot**: Host-side ultra-fast coarse filtering exploiting Zen 5 AVX-512 instructions:
  - `K=64` codebook lookups via **`vpermi2b`**
  - `2×4-bit` nibble LUT scans via **`vpshufb`**
  - NoPE-64 binary Hamming scoring via **`vpternlogd` + `vpopcntq`**
- **Asymmetric GQA Flash Mode (`TaSQ-K + BFP4/OptR-INT2-V`)**: Pairs `1.27 b` pre-RoPE `TaSQ-K` with `BFP4` or `OptR-INT2` values for GQA Flash MoEs (`Mistral 5`, `K-EXAONE 2.0`, `Ling 3.3`, `Hy4`, `Motif-3`). Because `TaSQ-K` is quantized **pre-RoPE**, cached KV blocks are **100% position-independent and safe for NVMe `*.pfx` prefix-cache reuse** across arbitrary prompt offsets.

### 5.3 LoopVQ — Loop-Axis Coupled PQ & Slot-Aliased Paged Arena
*Reference: LoopVQ (`arXiv:2611.05304`)*

- **Loop-axis coupled Product Quantization** across recurrent depth passes (`0.50 / 0.25 BPE`, delivering **`32×–64×`** KV storage reduction).
- **STE-free exact-gradient Output-KL codebook fine-tuning**: Codebooks are refined with exact analytical gradients on attention output KL divergence (no Straight-Through Estimator bias).
- **Multi-request shared `CosSin` kernel**: Deduplicates trigonometric RoPE tables and applies shared `CosSin` transforms across batched queries (`-37~48%` decode attention latency).
- **`Slot-Aliased Paged KV Arena`**: Unifies all KV formats via `logical_slot -> (physical_row, codebook_slice)`, enabling zero-copy sharing across looped visits, YOCO shared-KV layers, `IndexShare`, and speculative branches.
- **Direct Looped Production Targets**:
  - **Inkling-2-Mini** (No RoPE): Pure **`Q·C` LUT** attention scoring + **Histogram `P·V`** value accumulation—zero RoPE transform, zero weight dequantization on the decode critical path!
  - **GLM-5.4** (`T_c=2` looped MLA): Couples Pass-1 and Pass-2 MLA latents across the `28L×2` looped block.
- **Two-Stage `0.5b` PQ Coarse Retrieval Index**: Powers **`1M–10M` token DDR5/NVMe cold KV archives** by retrieving top-k candidate pages at `0.50 BPE` before fine-grained attention evaluation.

---

## 6. Milestones (M1 → M6)

Each milestone has explicit engineering deliverables and silicon verification gates on QuietBox 2 (`< 85 °C`, `0` thermal trips, verified accuracy via `tools/grade_eval.py`).

### Milestone M1 — Engine Core Refactor, Flagship DS4.1 Speed & Silicon Hardening
**Target**: DeepSeek-V4.1-Flash-1214 **`130+ avg / 160+ peak tok/s`** (`CORE7 7/7`, `GSM8K-10 >= 8/10`), clean modular architecture, standalone HTTP serving.

- **Engine Core Refactor**: Split monolithic prototypes into `runtime/blackhole`, `engine/{common,host,quant,kv,spec,models}`, unified `Makefile` + `make test` CI suite.
- **Silicon Hardening**:
  - Enforce `NIU_CFG_0` bit 16 ordering/coherency, canonical `TENSIX_CFG_BASE` addressing, and `SYS-1419` errata mitigation.
  - Route high-priority sync/control traffic on **NoC VC 3**.
  - Enable **Near-channel min-hop DRAM placement** (`+13~21%` effective GDDR6 bandwidth).
  - Activate **3-EP AXI** DRAM endpoints and **Write-Combining (WC) BAR4** host MMIO writes.
- **`GSQ-RCO v1` Quantization**:
  - **`Tier 1b BFP8`** for dense projections and main LM head + **`BFP4`** for speculative draft head.
  - **`Imatrix-GSQ`** importance-weighted exponent/centroid search improving `IQ2_XXS` / `IQ1_M` hybrid accuracy without sacrificing GDDR6 residency.
- **`LoopGraph` IR & Standalone Server**:
  - First-class `LoopGraph` IR supporting DS4.1 YOCO (`L2/8/14/20`), mHC, and Engram nodes.
  - Standalone **OpenAI-compatible (`/v1/chat/completions`) & Anthropic-compatible (`/v1/messages`) HTTP server**.
- **Verification Gate**: `CORE7 7/7`, `GSM8K-10 >= 8/10`, `130+ avg / 160+ peak tok/s` at `1,350 MHz`, `0` thermal trips, clean stack canaries across all 480 tiles.

---

### Milestone M2 — Unified `kv-engine`, 1M Prefill & 3-Tier Expert Fabric
**Target**: Production 1M-context prefill + decode, 100% GDDR6 1M Sparse Indexer, zero-stall 3-tier expert residency.

- **Unified `kv-engine`**:
  - Implement **`Slot-Aliased Paged KV Arena`** (`logical_slot -> physical_row + codebook_slice`) and `kKvFp4` baseline format.
  - Deploy **`TaSQ-VQ8`** (`K=256, g=8, 18 B/row`, `64 KiB` L1 codebook) 1M Sparse Indexer (`360 MiB` 100% GDDR6).
  - Implement **Zen 5 Stage-1 Pilot** (`vpermi2b` `K=64`, `vpshufb` `2×4-bit`, `vpternlogd`+`vpopcntq` NoPE-64 binary).
  - Build **Two-Stage `0.5b` PQ Coarse Retrieval Index** for `1M–10M` DDR5/NVMe cold KV archives.
  - Deliver **3-Tier `GDDR6 ↔ DDR5 ↔ NVMe (*.pfx)`** prefix-cache paging with content-addressed persistence.
- **1M-Context Prefill Engine**:
  - **`M9c WO_CHAIN`**: Fused on-chip `2× wo_a -> pack_km -> K-sharded wo_b` streaming chain.
  - **`M10c INDEX_TOPK`** targeting **`73 TFLOP/s`** aggregate 120-tile fused `ReLU(Q·K^T)·W` + exact 2-pass radix Top-K.
  - **Level-2 CPU/Blackhole overlap** pipelining host attention/Engram with Tensix MoE & dense chains.
  - **YOCO `kv_only=1`** prefill fast path (skipping unused output projections on KV-producing passes) and dynamic **`tt_aiclk` thermal pacing** for sustained multi-minute 1M prefills below `85 °C`.
- **3-Tier Expert Fabric**:
  - Dynamic **LFU hot-set tracker** + **`0.5 ms` asynchronous DMA swap** between DDR5 and GDDR6.
  - Ahead-of-time **`stream_plan`** prefetch scheduler + **`io_uring` SSD Tier-2** cold expert streaming.
- **Verification Gate**: Sustained 128K–1M prefill with `< 85 °C` peak (`0` thermal trips), `TaSQ-VQ8` recall ≥ 99% vs FP16 top-2048 indexer, `*.pfx` bit-identical prefix reuse.

---

### Milestone M3 — 400G `ERISC1` Ring, 16× SiFive X280 Plane & Universal Speculative Engine
**Target**: Eliminate PCIe All-Gather bottleneck (`~73 GB/s` on-chip ring), bring up all 16× on-die X280 RVV cores, push DS4.1 peak throughput to **`180–210+ tok/s`**.

- **400G `ERISC1` 2-Link Bidirectional Ring (`~73 GB/s`)**:
  - Integrate 4-chip CW+CCW 2-link credit-flow `ERISC1` ring (`TT_ETH_FLAG_STRIPED8`, `RS_STRIPED8`, `L1_QUAD`, `HOP1_NOTIFY`) directly into TP=4 decode & prefill collectives, replacing host PCIe bounce-back.
- **On-Die `16× SiFive X280` RVV 1.0 Bring-Up**:
  - **Gate 0 (Silicon Bring-Up)**: Validate Firmware `19.15` X280 boot, freestanding RVV 1.0 cross-toolchain, microbenchmark **`LMUL=1` vs `LMUL=4` `vrgather`** throughput, and verify **`L2CPU_ENABLE`** power/thermal policy under full Tensix load.
  - **Gate 1 (Production Plane)**: Deploy lockless **`Q2Queue`** ring buffers; offload **MoE Router / Sinkhorn / Top-K & Sampling**, stateful **Mamba-2 / GDN / ShortConv** kernels, and **async 8-token KV flush** (`GDDR6 → DDR5`) to X280 cores.
- **Universal Speculative Engine (`spec-engine`)**:
  - **Isotonic Comb Tree + `PRICE`** adaptive speculation budget (`+15~30%` effective throughput → **`180~210+ peak tok/s`** on DS4.1).
  - **Lossless `T > 0` verification** via Gumbel-Max / Leviathan rejection sampling.
  - **`e^-7` sparse logits / Top-64** compact transfer between Tensix LM head and host/X280 verifier.
- **Verification Gate**: `ERISC1` ring sustained `>= 70 GB/s` with zero packet drops across 10M collectives; X280 Gate 0 + Gate 1 pass at `< 85 °C`; lossless `T > 0` statistical chi-squared parity test passes; DS4.1 peak `180–210+ tok/s`.

---

### Milestone M4 — Multi-Model Flash & Looped Expansion
**Target**: Prove true model-agnostic modularity across 8 Flash & Looped MoE families in three structured waves.

- **Wave 4A — Looped Canary: Inkling-2-Mini (`26.4B`, `24L→48 visits 12L×3`)**:
  - Exercise `LoopGraph` `varloop`, cross-pass rank-64 `messages`, Block `AttnRes`, Short Conv `k=4` on X280, and `128E` top-8 SITU MoE.
  - Productionize **`LoopVQ`** (`0.50/0.25 BPE`) with pure **`Q·C` LUT + Histogram `P·V`** (No RoPE) and DSpark speculation.
- **Wave 4B — Hybrid & Flash MoE Fleet**:
  - **Mistral 5 Flash (`NemoChonk`)**: Mamba-2/SSM on X280 + `Tier 1b BFP8/BFP4` + `Along-K` targeting **`300+` B=1 / `1,500+` B=8 tok/s**.
  - **K-EXAONE 2.0**, **Ling 3.3 Flash**, **Hy4 Flash**, **Motif-3** *(+ optional Qwen3.8-Flash-Next)*.
  - Ship full **`OptR` INT2** (absorbed $R_V$, `(s,m)` shortcut, `best_held` INT4) and asymmetric **`TaSQ-K + BFP4-V`**, **multi-request shared `CosSin`** (`-37~48%` decode attention), and **STE-free exact-gradient Output-KL codebook fine-tuning**.
- **Wave 4C — Flagship #2: GLM-5.4 (`744B/754B`, `78L→106 visits 28L×2` Looped)**:
  - Full `loop_damp_gates`, MLA + DSA top-2048 + `IndexShare` + Pass-2 SWA, `LoopVQ` (`T_c=2` looped MLA), `TaSQ-VQ8` 1M Indexer, 3-tier dynamic LFU expert fabric, and native **MTP / DFlash2** speculative decoding.
- **Verification Gate**: All 8 roster families boot, pass model-specific quality suites (`CORE7` + `GSM8K` + 128K needle retrieval), and hit target B=1 / B=8 throughput budgets.

---

### Milestone M5 — Blackhole-Native `GSQ-RCO v2` & Tensix Peak Kernels
**Target**: Push Blackhole silicon utilization and sub-2-bit quantization fidelity to hardware limits.

- **Blackhole-Native `GSQ-RCO v2`**:
  - **`H32` Hadamard** incoherence rotation + **Block-16 `LDLQ`** Hessian-aware quantization.
  - **`TB1920` (`1.875 bpw`)**: Custom **174-op SFPU** ternary/block dequantization kernel replacing `BH-TQ1_75` with significantly lower perplexity at sub-2-bit density.
  - **Asymmetric `(GU, DN)` Lagrange RCO**: Allocates bit-budget optimally across Gate/Up vs. Down projections and across Zipfian expert heat buckets under exact GDDR6 byte constraints.
  - **Native `MXFP4` FPU (`1.375B-0.375A`) + `Along-K`** tile layout unlocking direct hardware FPU throughput on MXFP4 weights.
- **Tensix Peak Kernels**:
  - **FPU 6-cycle DST stall removal**: Pipeline FPU scheduling down to **`HiFi2 17cy` / `HiFi4 21cy`** per tile op.
  - **`fidelity_incr=2`** fast HiFi stepping and **`NN_PACKER_SFPU`** direct packer-SFPU chaining.
  - **True 5-RISC pipeline** (`BRISC` DMA/NoC + `NCRISC` prefetch/metadata + `TRISC0` unpack + `TRISC1` math + `TRISC2` pack/SFPU concurrently saturated).
  - **8-word load-before-store L1** micro-optimization delivering **`3.5×`** L1 scalar/repack bandwidth.
- **Verification Gate**: Cycle-counter proofs (`BH_CYCLES_LO/HI`) verifying `17cy/21cy` FPU throughput and `3.5×` L1 repack speedup; `TB1920` beats `BH-TQ1_75` in perplexity and `GSM8K` at equal or smaller GDDR6 footprint.

---

### Milestone M6 — Production Multi-Tenant Serving, Multi-Topology & Extended TTC
**Target**: Turn ModuQB2 into a turnkey, multi-user workstation & rack inference platform.

- **Production Multi-Tenant Serving**:
  - **`SmartQueue` 4-lane scheduler** (interactive low-latency, speculative batch, long-context prefill, background prefix warm-up).
  - **Continuous Batching (`B=1..16`)** with slot-aliased KV sharing, chunked prefill interleaving, and OpenAI/Anthropic streaming SSE.
  - **Live 5-Tier Telemetry Dashboard**: Real-time observability across all 4 Blackhole ASICs (clocks, temps, power, Tensix/ERISC/GDDR6 utilization), 16× X280 cores, Zen 5 AVX-512 lanes, DDR5 residency, and NVMe IOPS.
- **Multi-Topology Scaling**:
  - Unified topology planner supporting **`1× P150a`**, **`QB2 4× BH`**, and **`8× BH`** multi-card rings without model-code changes.
- **Extended Looped / Test-Time-Compute (TTC) Models**:
  - First-class adapters for **`Ouro`** and **`Huginn`** adaptive-depth recurrent transformers leveraging `LoopGraph` + `LoopVQ`.
- **Verification Gate**: 24-hour multi-tenant soak test (`B=1..16`, mixed 4K–256K contexts, `< 85 °C`, `0` thermal trips, zero memory/slot leaks) across supported topologies.
