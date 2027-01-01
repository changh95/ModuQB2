# ModuQB2 Architecture

ModuQB2 is a bare-metal, 5-tier heterogeneous Mixture-of-Experts (MoE) inference engine engineered around the exact memory hierarchy, NoC topology, and ISA primitives of the **Tenstorrent QuietBox 2** (`4× Blackhole ASICs` + `16× SiFive X280 RVV 1.0` + `Zen 5 AVX-512` + `249 GiB DDR5` + `3.6 TB NVMe`).

---

## 1. Repository & Subsystem Layout

```text
.
├── runtime/
│   ├── blackhole/                # Tier 0: Bare-metal Blackhole Tensix + 400G ERISC1 runtime
│   │   ├── src/
│   │   │   ├── bh_gsq_abi.h      # Shared host/firmware L1 map, formats, command & DMA ABI
│   │   │   ├── brisc_bh_gsq.cpp  # 5-RISC Tensix BRISC/TRISC/NCRISC execution kernel
│   │   │   ├── bh_gsq_kernels.sfpu # Custom SFPU microcode (SwiGLU, dequant, packing)
│   │   │   ├── bh_gsq_device.*   # PCIe BAR4 MMIO, 1 MiB/chip pinned DMA, 4-chip orchestration
│   │   │   ├── bh_gsq_quant.*    # Hardware-native BFP8/BFP4/BFP2_b/IQ3/TQ1_75 tile packers
│   │   │   ├── bh_glimmer.*      # Low-level KMD ioctl, TLB/ATU mapping, reset/telemetry
│   │   │   └── tensix.h / fw.h / mmio_fence.h / ckernel_ops.h
│   │   ├── erisc/                # 4-chip 2-link bidirectional 400G ERISC1 ring firmware
│   │   │   ├── qb2_eth.h         # Ring slot map, config/trigger structs, completion ABI
│   │   │   └── erisc_qb2.cpp     # Credit-based CW/CCW all-gather & reduce-scatter kernel
│   │   ├── tools/                # sfpu.py assembler + static safety checkers (tp/reads/stack)
│   │   └── tests/                # Silicon & ABI microbenchmarks
│   └── x280/                     # Tier 1 (M3+): 16x SiFive X280 RVV 1.0 sidecar plane
│                                 # (Q2Queue mailboxes, router/Sinkhorn, Mamba-2/GDN/ShortConv, async KV flush)
├── engine/
│   ├── main.cpp                  # CLI entrypoint & serving harness
│   ├── common/                   # GGUF loader, tensor views, fast math, sampling, JSON, Unicode/BPE
│   ├── host/                     # Tier 2/3: Zen 5 AVX-512/VNNI SIMD lanes, TP=4 thread pool, IQ tables
│   ├── quant/                    # GSQ-RCO packers, calibration (Imatrix-GSQ, H32/LDLQ/TB1920/MXFP4)
│   ├── kv/                       # Unified kv-engine (Slot-Aliased Arena, OptR, TaSQ, LoopVQ, *.pfx)
│   ├── spec/                     # Speculative decoding (DSpark/MTP/DFlash2/suffix, Comb Tree + PRICE)
│   └── models/                   # Declarative LoopGraph IR & model family adapters (DS4.1, GLM-5.4, ...)
├── tools/
│   ├── thermal_log.py            # Sysfs-only thermal/clock/power logger & <85 C safety abort guard
│   └── grade_eval.py             # Automated CORE7 & GSM8K evaluation decoder and grader
├── tests/                        # Host CPU SIMD, quantization, KV, spec, and graph unit tests
├── third_party/
│   └── ggml/                     # Vendored CPU-only ggml primitives (MIT License)
└── docs/
    ├── ARCHITECTURE.md           # This document
    └── ROADMAP.md                # ModuQB2 Master Roadmap (M1 -> M6)
```

---

## 2. Five-Tier Execution Dataflow

```text
+----------------------------------------------------------------------------------+
| Tier 4: 3.6 TB NVMe SSD                                                          |
|   - Pre-packed TP=4 weight cache (~20-40 s warm reload)                          |
|   - Position-independent *.pfx KV prefix cache & 1M-10M PQ cold archives         |
|   - io_uring Tier-2 cold expert swap                                             |
+---------------------------------------+------------------------------------------+
                                        | async io_uring / warm load
+---------------------------------------v------------------------------------------+
| Tier 2 & 3: Zen 5 AVX-512 Host CPU + 249 GiB DDR5                                |
|   - Tokenization, LoopGraph scheduler, SmartQueue, OpenAI/Anthropic HTTP server  |
|   - Speculative draft tree (DSpark / MTP / suffix / Comb Tree + PRICE)           |
|   - Engram lookup (103 GiB), Stage-1 L3-resident KV pilot, cold-expert fallback  |
|   - Warm/cold expert pool (0.5 ms DMA swap) & Slot-Aliased DDR5 KV Arena         |
+---------------------------+-----------------------------------+------------------+
                            | 1 MiB/chip pinned PCIe DMA        | BAR4 WC Doorbell
+---------------------------v-----------------------------------v------------------+
| Tier 0: 4x Blackhole ASICs (480 Tensix Tiles, 127.5 GiB GDDR6)                   |
|                                                                                  |
|   Chip 0 <==== 400G ERISC1 2-Link Bidirectional Ring (~73 GB/s) ====> Chip 1     |
|     ^                                                                    ^       |
|     |  [120 Tensix Tiles/chip: 1.5 MiB L1/tile, 8 GDDR6 ch x 4080 MiB]   |       |
|     v                                                                    v       |
|   Chip 3 <==== 400G ERISC1 2-Link Bidirectional Ring (~73 GB/s) ====> Chip 2     |
|                                                                                  |
|   +----------------------------------------------------------------------------+ |
|   | Tier 1 (On-Die): 16x SiFive X280 RVV 1.0 Cores (4/chip, Q2Queue Plane)     | |
|   |   Router/Sinkhorn/Sampling | Mamba-2/GDN/ShortConv | Async 8-tok KV Flush  | |
|   +----------------------------------------------------------------------------+ |
+----------------------------------------------------------------------------------+
```

### 2.1 Decode Step (Single Token or Speculative Block `B = 1..16`)

1. **Speculative Draft (`spec-engine` + Tier 0/2)**: External drafter (e.g., DSpark-3 MXFP4), native MTP/DFlash2 head, or verbatim suffix matcher proposes a candidate block or Isotonic Comb Tree sized dynamically by `PRICE`.
2. **Input Broadcast (`BH_CMD_EXEC_RING` / `BH_CMD_EXEC_RUN_FAST`)**: Host writes BF16 activations (or pre-packed 8-row SrcB groups) to each chip's pinned DMA input buffer (`BH_DMA_IN_OFFSET`) and rings Tile 0 via a single BAR4 doorbell. Tile 0 reads PCIe DMA and hardware-multicasts across all 120 Tensix tiles via up to 4 2D NoC0 rectangles (`BH_MCAST_RECTS_ADDR`).
3. **Attention & Compressed KV (`kv-engine` + Tier 0/1/2/3)**:
   - Dense Q/K/V/MLA projections run fused in one `BH_CMD_EXEC_RING` doorbell with zero inter-run host barriers.
   - For sparse long-context models (DS4.1, GLM-5.4), `TaSQ-VQ8` (`360 MiB` GDDR6) or `BH_CMD_INDEX_TOPK` selects top-k pages; Zen 5 Stage-1 pilot or `BH_CMD_SPARSE_ATTN` evaluates attention over the `Slot-Aliased Paged KV Arena` (`OptR` / `TaSQ` / `LoopVQ`).
   - Hybrid SSM/Linear/ShortConv layers execute stateful recurrence on the on-die X280 plane (or Zen 5 AVX-512 fallback).
4. **Fused MoE Super-Wave (`BH_CMD_MOE_LAYER`)**:
   - Router / Sinkhorn top-k (X280 or Zen 5) dispatches active routed + shared experts in a single doorbell.
   - Each chip computes `gate_up` (with 5-tile/3-strip K-split `BH_RUN_FLAG_KSPLIT_5T3S` and triple-buffered GDDR6 staging), fused SFPU `SwiGLU`, and `down` (with channel-local strip-stealing `BH_RUN_FLAG_DN_STEAL`) directly into L1 accumulators (`BH_MOE_ACC_ADDR`).
   - Any cold experts outside the GDDR6 residency set execute concurrently on Zen 5 AVX-512 (`host-hetero`) and merge cleanly during TP=4 reduction.
5. **TP=4 Reduction & Verification**:
   - Partial outputs reduce across the 4 chips via the `400G ERISC1` bidirectional ring (`TT_ETH_FLAG_RS_STRIPED8` / `L1_QUAD`) or pinned PCIe DMA gather (`BH_DMA_OUT_OFFSET`).
   - LM head (`Tier 1b BFP8`) emits compact `e^-7` sparse logits / Top-64; verifier accepts longest valid draft prefix (exact greedy or lossless `T > 0` Gumbel-Max / Leviathan) and commits accepted slots in `kv-engine`.

### 2.2 Prefill Step (Chunked `T = 512..4096`, up to `1M` Context)

1. **Streaming Dense Chains (`BH_CMD_STREAM_DENSE`, `BH_CMD_STREAM_WO_CHAIN`)**: Double-buffered ping-pong PCIe DMA (`BH_BATCH_FLAG_WIDE_IN`, `384 KiB` L1 input at `BH_WIDE_IN_ADDR`) streams wide `K`-major (`BH_BATCH_FLAG_KM_PACKED`) chunks through dense projections and fused `wo_a -> pack_km -> wo_b` chains with SrcA weight reuse.
2. **GDDR6-Resident Prefill MoE (`BH_CMD_PREFILL_MOE`)**: Activations land in GDDR6 workspace (`BH_DRAM_PREFILL_BASE`, `[4064..4080 MiB)`) once per layer; all 120 tiles stream `SUB_B=64` sub-batches (`BH_PF_MOE_SUB_B_MAX`), cache hot weights in L1 across sub-batches, accumulate `Y` directly in per-tile L1 (`BH_PF_MOE_FLAG_Y_L1`), and stream completed bursts straight back to host PCIe DMA in parallel (`BH_PF_MOE_FLAG_DIRECT_DMA`)—zero per-expert PCIe activation round-trips.
3. **120-Tile Fused Indexer & Sparse Attention (`BH_CMD_INDEX_TOPK`, `BH_CMD_SPARSE_ATTN`)**: Computes `ReLU(Q·K^T)·W` + exact 2-pass radix Top-K on GDDR6 keys and executes token-parallel Flash Sparse Attention while overlapping host Engram/KV paging (Level-2 overlap) and YOCO `kv_only=1` skips.

---

## 3. Key ABI & Memory Invariants

All shared host/device layouts live in `runtime/blackhole/src/bh_gsq_abi.h` and `runtime/blackhole/erisc/qb2_eth.h` and are compiled identically by host `g++ -std=gnu++20` and freestanding `riscv-tt-elf-g++`.

### 3.1 Per-Tile Blackhole L1 SRAM Map (`1.5 MiB` = `0x000000..0x180000`)

| Address Range | Size | Symbol / Purpose | Invariant |
| :--- | ---: | :--- | :--- |
| `0x000000..0x024000` | `144 KiB` | `BH_FW_BASE..BH_FW_END` (`.text`..`.bss`) | **MUST preserve ARC scratch `[0x000010, 0x000020)`** (`BH_L1_ARC_SCRATCH_ADDR`) |
| `0x024000..0x026000` | `8 KiB` | `BH_ONCE_ADDR` (`.once` `hw_init`) | One-time post-reset tile init |
| `0x026000..0x02E000` | `32 KiB` | `BH_CTRL_BASE` (control block, run table, LUTs, sync slots, `BH_MOE_CMD_ADDR` 16 KiB) | 16 B-aligned mailboxes (`seq` written last); stack canary `0x5A5A3C3C` checked |
| `0x02E000..0x046000` | `96 KiB` | `BH_INPUT_ADDR` (BF16 activation input / `SUB_B=64` `h_pack`) | Broadcast target for all 120 tiles |
| `0x046000..0x076000` | `192 KiB` | `BH_STAGE_ADDR` (`3 × 64 KiB` triple-buffered GDDR6 staging) | Overlaps NoC DRAM read with UNPACR/FPU/SFPU |
| `0x076000..0x096000` | `128 KiB` | `BH_IQ3_UNPACK_ADDR` (`2 × 64 KiB` ping-pong dequant buffer) | Software-unpacked BF16/BFP2_b tiles (`BH-IQ3`, `BH-TQ1_75`) |
| `0x096000..0x0B0000` | `104 KiB` | `BH_OUTPUT_ADDR` (local FP32 matvec out, K-split partials, `x_pack`/`h_pack` scratch) | Persistent K-split sync slots live in `BH_CTRL_BASE + 0x3B00`, never clobbered here |
| `0x0B0000..0x0C0000` | `64 KiB` | `BH_EXT_RUN_TABLE_ADDR` (`2,048 × 32 B` persistent model run descriptors) | Loaded once at model load |
| `0x0C0000..0x180000` | `768 KiB` | `BH_GATHER_ADDR` (mode-aliased upper L1) | **Standard**: Tile 0 gathered FP32 output.<br>**`WIDE_IN`**: `[0x0C0000..0x120000)` 384 KiB out + `[0x120000..0x180000)` 384 KiB wide in.<br>**`MOE_LAYER`**: `0x0C0000` `608 KiB` gate_up gather, `0x158000` `96 KiB` SwiGLU `h_c`, `0x170000` `64 KiB` FP32 acc + peer slots.<br>**`PREFILL_MOE Y_L1`**: Top-down per-tile `Y` accumulator below `0x180000`. |

### 3.2 Host Pinned PCIe DMA Buffer (`1 MiB` per Blackhole ASIC)

| Offset | Size | Symbol | Usage |
| :--- | ---: | :--- | :--- |
| `0x00000` | `128 KiB` (`384 KiB` wide) | `BH_DMA_IN_OFFSET` | Host → Tile 0 activation input (`[0x00000..0x60000)` in `WIDE_IN` prefill) |
| `0x20000` | `768 KiB` | `BH_DMA_OUT_OFFSET` | Tile 0 → Host standard gathered output |
| `0x60000` | `384 KiB` | `BH_DMA_WIDE_OUT_OFFSET` | Device → Host output in `WIDE_IN` / `DIRECT_DMA` prefill mode |
| `0xE0000` | `16 B` | `BH_DMA_DONE_OFFSET` | Hardware-written completion sequence flag (zero MMIO polling on host) |
| `0xE1000` | `60 KiB` | `BH_DMA_CMD_OFFSET` | MoE layer / `EXEC_RING` / `PREFILL_MOE` command payload |

### 3.3 GDDR6 & Weight Format Invariants

- **Channel Capacity**: `8` GDDR6 channels per chip × `4,080 MiB` (`BH_DRAM_CHANNEL_BYTES`) = `31.875 GiB/chip`, **`127.5 GiB`** total across 4 chips.
- **Prefill Workspace**: `[4,064 MiB, 4,080 MiB)` (`16 MiB/ch`, `BH_DRAM_PREFILL_BASE`) reserved for GDDR6-resident prefill activations.
- **Alignment**: Every GDDR6 NoC read/write address and stride **must be 64-byte aligned**.

| Format ID | Enum | Effective `bpw` | Bytes / `16×16` Tile | Decode Path |
| :---: | :--- | :---: | :---: | :--- |
| `5` | `BH_FMT_BF16` | `16.00` | `512 B` | Hardware `UNPACR` |
| `6` | `BH_FMT_BFP8` | `8.50` | `272 B` (`16` exp + `256` data) | Hardware `UNPACR` (`Tier 1b` dense & LM head) |
| `7` | `BH_FMT_BFP4` | `4.50` | `144 B` (`16` exp + `128` data) | Hardware `UNPACR` (dense & draft head) |
| `15` | `BH_FMT_BFP2` | `2.50` | `80 B` (`16` exp + `64` data) | Hardware `UNPACR` (`Bfp2_b` hot experts) |
| `32` | `BH_FMT_IQ3` | `3.75` | `120 B` (`16` exp + `8` fscale + `96` data) | Paired BFP8 LUT unpack in L1 |
| `33` | `BH_FMT_TQ1_75` | `1.75` | `56 B` (`4` exp + `52` base-3 ternary) | Software/SFPU base-3 → `BFP2_b` unpack (cold/warm GDDR6 experts) |
| *(M5)* | `TB1920` / `MXFP4` | `1.875` / `4.25` | `60 B` / `136 B` | 174-op SFPU (`TB1920`) / native FPU (`MXFP4`) |

### 3.4 400G `ERISC1` Ring ABI (`runtime/blackhole/erisc/qb2_eth.h`)

- **Topology**: `4` chips × `4` ERISC lanes (`2` CW + `2` CCW bidirectional links, `TT_ETH_COORD(ch)`).
- **Packet Framing**: `TT_ETH_CHUNK_MAX = 13,696 B` (`<= 16 KiB` single ETH transfer, `6` even chunks for `81,920 B`), `TT_ETH_SLOT_STRIDE = 13,760 B` (`64 B` trailer, 64B-aligned).
- **Zero-Stall Credit Slots**: `6` TX (`0x4000`), `6` RX0 Hop-1 VC0, `6` RX1 Hop-2 VC1, and `8` FWD partner-forwarding slots fit cleanly below `TT_ETH_TRIGGER_ADDR` (`0x5E000`), `TT_ETH_CONFIG_ADDR` (`0x5F000`), and `TT_ETH_FW_ADDR` (`0x60000`).
- **Collective Modes**: `TT_ETH_FLAG_STRIPED8` (8-ch DRAM All-Gather), `TT_ETH_FLAG_RS_STRIPED8` (8-ch DRAM Reduce-Scatter), `TT_ETH_FLAG_L1_QUAD` (4-quadrant L1 All-Gather), and `TT_ETH_FLAG_HOP1_NOTIFY` (early Hop-1 overlap notification).

### 3.5 Silicon Safety & Correctness Invariants

- **Static Firmware Verification**: Every firmware build runs `check_tp.py`, `check_reads.py`, and `check_stack.py` to enforce clean RISC-V thread-pointer usage, guarded MMIO reads, and bounded stack depth.
- **Runtime Canaries**: `BH_SENTINEL_READY` (`0x47535131` = `"GSQ1"`), `BH_ERROR_ADDR`, `BH_WAYPOINT_ADDR`, and `BH_STACK_CANARY_STATUS` (`0x5A5A3C3C`) report immediate fault isolation across all 480 tiles.
- **NoC & Hardware Hardening (M1)**: `NIU_CFG_0` bit 16, canonical `TENSIX_CFG_BASE`, `SYS-1419` workaround, NoC VC 3 priority separation, near-channel min-hop DRAM placement, 3-EP AXI, and WC BAR4.
- **Thermal Envelope**: Sysfs-only `tools/thermal_log.py` enforces `< 85 °C` auto-abort without opening `/dev/tenstorrent/*`, guaranteeing zero concurrent device-handle contention.
