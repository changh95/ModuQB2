// SPDX-License-Identifier: Apache-2.0
// Shared C11 / C++20 ABI between host, Tensix BRISC, and on-die SiFive X280 (L2CPU)
// RVV 1.0 co-processor cores on Tenstorrent Blackhole QuietBox 2 (M3.2).
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define X280_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define X280_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

// -----------------------------------------------------------------------------
// QuietBox 2 X280 hardware & ABI constants
#define X280_ABI_MAGIC              0x58323830u // "X280"
#define X280_ABI_VERSION            0x00010000u // v1.0 (M3.2 Gate 0/1)

#define X280_CHIPS_PER_QB2          4u
#define X280_CORES_PER_CHIP         4u
#define X280_TOTAL_CORES_QB2        (X280_CHIPS_PER_QB2 * X280_CORES_PER_CHIP)

#define X280_VLEN_BITS              512u
#define X280_VLEN_BYTES             (X280_VLEN_BITS / 8u)
#define X280_CACHELINE_BYTES        64u

// SiFive X280 microarchitectural constraint: vrgather.vv MUST use LMUL=1 to avoid
// quadratic micro-op expansion at VLEN=512.
#define X280_VRGATHER_MAX_LMUL      1u

// Async KV-cache background flush granularity (tokens per flush batch).
#define X280_KV_FLUSH_GROUP_TOKS    8u

// Default mailbox command ring capacity (power of 2).
#define X280_CMD_RING_SLOTS         16u

// -----------------------------------------------------------------------------
// Power management policy mapping to TENSTORRENT_IOCTL_SET_POWER_STATE
// (TT_POWER_FLAG_L2CPU_ENABLE = 1U << 3).
typedef enum X280PowerPolicy {
    X280_POWER_POLICY_CLOCK_GATED      = 0u, // L2CPU disabled (TT_POWER_FLAG_L2CPU_ENABLE cleared)
    X280_POWER_POLICY_ON_DEMAND        = 1u, // Enable L2CPU for active sessions, gate when idle
    X280_POWER_POLICY_ALWAYS_ON        = 2u, // Keep L2CPU continuously powered for lowest dispatch latency
    X280_POWER_POLICY_THERMAL_THROTTLE = 3u  // Powered with reduced active core mask under thermal limit
} X280PowerPolicy;

// -----------------------------------------------------------------------------
// Co-processor operation kinds dispatched through X280CmdDesc::op_kind.
typedef enum X280OpKind {
    // Gate 0 lifecycle & diagnostics
    X280_OP_NOP            = 0u,
    X280_OP_HEARTBEAT      = 1u, // Liveness probe, VLEN/ISA report, cycle sync
    X280_OP_SHUTDOWN       = 2u, // Drain in-flight work and park before clock-gating

    // Quantized streaming / decompression plane (LMUL=1 vrgather.vv)
    X280_OP_Q2_QUEUE       = 16u, // Q2Queue 2-bit / sub-4-bit unpack & streaming prefetch

    // MoE routing & decode control plane
    X280_OP_ROUTER_TOPK    = 32u, // MoE router gate scoring & top-k selection
    X280_OP_SINKHORN       = 33u, // Sinkhorn-Knopp balanced expert routing
    X280_OP_SAMPLING       = 34u, // Token sampling (temperature, top-k/top-p, penalties)

    // Sequential state-space & linear-attention recurrences (VLEN=512 RVV 1.0)
    X280_OP_MAMBA2_STEP    = 48u, // Mamba-2 SSD recurrent decode step
    X280_OP_GDN_STEP       = 49u, // Gated DeltaNet recurrent state update
    X280_OP_SHORTCONV_STEP = 50u, // Causal depthwise ShortConv1d state update

    // Background KV-cache management
    X280_OP_KV_FLUSH_ASYNC = 64u  // Async 8-token KV quantize, stripe-pack, and flush
} X280OpKind;

// -----------------------------------------------------------------------------
// Core lifecycle states & completion status codes.
typedef enum X280CoreState {
    X280_CORE_OFFLINE      = 0u,
    X280_CORE_BOOTING      = 1u,
    X280_CORE_READY        = 2u,
    X280_CORE_RUNNING      = 3u,
    X280_CORE_PARKED       = 4u,
    X280_CORE_FAULT        = 5u
} X280CoreState;

typedef enum X280Status {
    X280_STATUS_OK                 = 0u,
    X280_STATUS_BUSY               = 1u,
    X280_STATUS_ERR_BAD_MAGIC      = 2u,
    X280_STATUS_ERR_UNSUPPORTED_OP = 3u,
    X280_STATUS_ERR_INVALID_ARG    = 4u,
    X280_STATUS_ERR_TIMEOUT        = 5u,
    X280_STATUS_ERR_FAULT          = 6u
} X280Status;

// Optional per-command flags in X280CmdDesc::flags.
#define X280_CMD_FLAG_NOTIFY_NOC   (1u << 0) // Write X280CompletionEntry to notify_noc_xy:notify_addr
#define X280_CMD_FLAG_FENCE_AFTER  (1u << 1) // Full memory + NoC write fence before publishing ack_seq
#define X280_CMD_FLAG_ASYNC        (1u << 2) // Non-blocking background job (e.g., 8-tok KV flush)

// -----------------------------------------------------------------------------
// Cacheline-aligned (64 B) host/Tensix <-> X280 mailbox header (one per X280 core).
typedef struct X280MailboxHeader {
    uint32_t magic;           // X280_ABI_MAGIC once initialized by X280 firmware
    uint32_t abi_version;     // X280_ABI_VERSION
    uint32_t chip_id;         // 0..3 within QuietBox 2
    uint32_t core_id;         // 0..3 within chip's L2CPU cluster
    uint32_t power_policy;    // X280PowerPolicy value requested by host
    uint32_t core_state;      // X280CoreState published by X280 core
    uint32_t vlen_bits;       // Hardware RVV VLEN in bits (512 on Blackhole X280)
    uint32_t flags;           // Reserved / capability bitmask
    uint32_t cmd_seq;         // Monotonic producer sequence (written last by host/Tensix)
    uint32_t ack_seq;         // Monotonic consumer sequence (written last by X280 core)
    uint32_t last_status;     // X280Status of most recent completed command
    uint32_t active_op;       // X280OpKind currently executing (or last executed)
    uint32_t doorbell_noc_xy; // Packed NoC (x | (y << 6)) coordinate for Tensix<->X280 notify
    uint32_t reserved0;       // Zero-initialized padding for 8-byte alignment
    uint64_t cycles_last;     // Cycle count of most recent completed command
} X280MailboxHeader;

X280_STATIC_ASSERT(sizeof(X280MailboxHeader) == X280_CACHELINE_BYTES,
                   "X280MailboxHeader must be exactly 64 bytes (1 cacheline)");

// -----------------------------------------------------------------------------
// Cacheline-aligned (64 B) command descriptor placed in the mailbox command slot/ring.
typedef struct X280CmdDesc {
    uint32_t seq;           // Matches producer cmd_seq (1, 2, 3, ...)
    uint32_t op_kind;       // X280OpKind
    uint32_t flags;         // Bitmask of X280_CMD_FLAG_*
    uint32_t core_mask;     // Bitmask of participating X280 cores [3:0] on this chip
    uint64_t src_addr;      // Source buffer address (GDDR6 / L1 / host DMA)
    uint64_t dst_addr;      // Destination buffer address
    uint64_t aux_addr;      // Auxiliary metadata / state / codebook address
    uint32_t arg0;          // Op-specific parameter 0 (e.g., element/token count)
    uint32_t arg1;          // Op-specific parameter 1 (e.g., hidden dim / top-k)
    uint32_t arg2;          // Op-specific parameter 2 (e.g., stride / layer id)
    uint32_t arg3;          // Op-specific parameter 3 (e.g., seed / quant params)
    uint32_t notify_noc_xy; // Optional Tensix/host completion target NoC coord
    uint32_t notify_addr;   // Optional completion target L1/DMA offset
} X280CmdDesc;

X280_STATIC_ASSERT(sizeof(X280CmdDesc) == X280_CACHELINE_BYTES,
                   "X280CmdDesc must be exactly 64 bytes (1 cacheline)");

// -----------------------------------------------------------------------------
// 32-byte completion record written by X280 core on command completion.
typedef struct X280CompletionEntry {
    uint32_t seq;     // Completed X280CmdDesc::seq
    uint32_t status;  // X280Status
    uint32_t op_kind; // Completed X280OpKind
    uint32_t core_id; // Reporting X280 core (0..3)
    uint64_t cycles;  // Measured execution cycles
    uint32_t result0; // Op-specific scalar result 0 (e.g., sampled token id)
    uint32_t result1; // Op-specific scalar result 1 (e.g., bytes flushed)
} X280CompletionEntry;

X280_STATIC_ASSERT(sizeof(X280CompletionEntry) == 32u,
                   "X280CompletionEntry must be exactly 32 bytes");

#ifdef __cplusplus
} // extern "C"
#endif
