# Blackhole On-Die SiFive X280 RVV 1.0 Co-Processor Plane (Subsystem 2 — M3.2)

This directory defines the bring-up plan and shared ABI (`x280_abi.h`) for **Subsystem 2** of ModuQB2: the on-die **SiFive X280** (`L2CPU`) RV64GCV co-processor plane across a 4-chip Tenstorrent Blackhole QuietBox 2 system.

## Hardware Profile (QuietBox 2)

- **Topology**: `4` Blackhole chips x `4` SiFive X280 cores per chip = **`16x` X280 cores** on-die, with direct NoC access to local GDDR6 channels and Tensix L1 SRAM (zero PCIe round-trip).
- **Vector ISA**: RVV 1.0 with **`VLEN = 512`** (`64` bytes per vector register), FP32/FP16/BF16/INT vector execution.
- **Power Management**: Controlled via `TENSTORRENT_IOCTL_SET_POWER_STATE` using **`TT_POWER_FLAG_L2CPU_ENABLE`** (`1U << 3`, defined in `runtime/blackhole/src/ioctl.h`). Policy transitions (clock-gated, on-demand, always-on, thermal-throttled) are governed by `X280PowerPolicy` in `x280_abi.h`.
- **Critical Microarchitectural Constraint (`LMUL=1` `vrgather.vv`)**:
  - On SiFive X280 (`VLEN=512`), `vrgather.vv` with `LMUL > 1` (`m2`/`m4`/`m8`) incurs quadratic micro-op expansion and severe throughput degradation.
  - All LUT lookups, quantized codebook unpacks, and index-gather kernels (`Q2Queue`, sparse top-k gathers, routing permutations) **MUST constrain `vrgather.vv` to `LMUL=1`** (`X280_VRGATHER_MAX_LMUL = 1`), keeping gather tables within single 64-byte `m1` vector registers or using explicit `m1` tiled slices.

## Target Co-Processor Workloads

1. **`Q2Queue` (`X280_OP_Q2_QUEUE`)**: Lock-free ring-queued 2-bit / sub-4-bit quantized weight & activation unpack/prefetch pipeline feeding Tensix L1 or GDDR6 staging buffers, using `LMUL=1` `vrgather.vv` codebook gathers.
2. **Router / Sinkhorn / Sampling (`X280_OP_ROUTER_TOPK`, `X280_OP_SINKHORN`, `X280_OP_SAMPLING`)**: MoE gate logit evaluation, Sinkhorn-Knopp balanced routing, top-k expert dispatch packing, and token sampling (temperature, top-k/top-p, penalties) kept entirely on-die to eliminate host CPU decode-loop stalls.
3. **Mamba-2 / GDN / ShortConv (`X280_OP_MAMBA2_STEP`, `X280_OP_GDN_STEP`, `X280_OP_SHORTCONV_STEP`)**: Decode-time sequential state-space and linear-attention recurrences (Mamba-2 SSD step, Gated DeltaNet state update, depthwise causal ShortConv1d) that under-utilize 2D Tensix MXUs at batch=1 but saturate 512-bit RVV 1.0 vector pipes with L2 cache locality.
4. **Async 8-tok KV Flush (`X280_OP_KV_FLUSH_ASYNC`)**: Background asynchronous quantization, striped packing, and GDDR6/host flush of 8-token KV-cache groups (`X280_KV_FLUSH_GROUP_TOKS = 8`), overlapped with active Tensix decode compute.

## M3.2 Bring-Up Plan

### Gate 0 — Silicon Power-Up, Mailbox ABI, and RVV Proof
1. **Power & Reset Verification**: Confirm `TT_POWER_FLAG_L2CPU_ENABLE` clock un-gating and clean re-gating (`X280_POWER_POLICY_CLOCK_GATED` <-> `X280_POWER_POLICY_ON_DEMAND`) across all 4 chips (`16` cores) without disturbing Tensix or ERISC1 stability.
2. **Mailbox Heartbeat**: Boot a minimal RV64GCV firmware shim on each X280 core that initializes `X280MailboxHeader` (`X280_ABI_MAGIC`, `vlen_bits = 512`), responds to `X280_OP_HEARTBEAT` with `X280CompletionEntry`, and verifies both host-driven and Tensix-BRISC-driven NoC doorbells.
3. **Microbenchmarks**: Measure host<->X280 and Tensix<->X280 doorbell round-trip latency, L2/GDDR6 streaming bandwidth, and confirm `LMUL=1` vs `LMUL>1` `vrgather.vv` cycle counts on silicon.

### Gate 1 — Production Offload Integration
1. **Control-Plane Offload**: Enable persistent `Router / Sinkhorn / Sampling` and `Async 8-tok KV flush` workers across the 16 X280 cores with bit/numerical parity tests against host reference implementations.
2. **Recurrent & Quantized Kernels**: Integrate `Mamba-2 / GDN / ShortConv` recurrent step kernels and `Q2Queue` streaming queues into the token execution schedule.
3. **Power & Thermal Telemetry**: Validate sustained decode latency, throughput gain, and board power under `X280_POWER_POLICY_ON_DEMAND` vs `X280_POWER_POLICY_ALWAYS_ON` and `X280_POWER_POLICY_THERMAL_THROTTLE`.
