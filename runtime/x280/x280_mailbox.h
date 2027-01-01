// SPDX-License-Identifier: Apache-2.0
// Freestanding shared mailbox ring & per-opcode parameter ABI between host, Tensix,
// and on-die SiFive X280 (L2CPU) RV64GCV co-processor firmware.
#pragma once

#include "x280_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

// Default base address for bare-metal X280 core 0 mailbox when booted standalone.
#define X280_DEFAULT_MAILBOX_BASE   0x0000000080100000ULL

// Fixed ShortConv1d causal kernel width (Inkling-2-Mini).
#define X280_SHORTCONV_K            4u

// Maximum top-k supported in stack-only X280 router/sampling kernels.
#define X280_MAX_TOPK               64u

// kKvFp4 compressed KV format geometry (matches engine/kv/kv_fp4.h bit-for-bit).
#define X280_KV_FP4_GROUP_ELEMS     16u
#define X280_KV_FP4_ROW512_BYTES    288u

// Q2_QUEUE unpack output modes (X280CmdDesc::arg2).
#define X280_Q2_MODE_F32            0u // Unpack 2b/4b codes via FP32 LUT (vrgather_vv_f32m1)
#define X280_Q2_MODE_U8             1u // Unpack 2b/4b codes via U8 LUT   (vrgather_vv_u8m1)

// ROUTER_TOPK flags (X280CmdDesc::arg2).
#define X280_ROUTER_FLAG_NORMALIZE  (1u << 0) // Normalize selected top-k weights to sum to 1.0
#define X280_ROUTER_FLAG_ADD_BIAS_POST_SIGMOID (1u << 1) // Select by sigmoid(x)+bias, weight by sigmoid(x)

// -----------------------------------------------------------------------------
// Cacheline-aligned per-core mailbox container (1600 bytes = 25 cachelines).
typedef struct X280CoreMailbox {
    X280MailboxHeader   hdr;                            // [0x000..0x040)   64 B
    X280CmdDesc         cmd_ring[X280_CMD_RING_SLOTS];  // [0x040..0x440) 1024 B
    X280CompletionEntry comp_ring[X280_CMD_RING_SLOTS]; // [0x440..0x640)  512 B
} X280CoreMailbox;

X280_STATIC_ASSERT(sizeof(X280CoreMailbox) == 1600u,
                   "X280CoreMailbox must be exactly 1600 bytes (25 cachelines)");
X280_STATIC_ASSERT((sizeof(X280CoreMailbox) % X280_CACHELINE_BYTES) == 0u,
                   "X280CoreMailbox size must be a multiple of 64 bytes");

// -----------------------------------------------------------------------------
// X280_OP_ROUTER_TOPK output entry (8 bytes per selected expert).
typedef struct X280RouterTopKEntry {
    uint32_t expert_id;
    float    weight;
} X280RouterTopKEntry;

X280_STATIC_ASSERT(sizeof(X280RouterTopKEntry) == 8u,
                   "X280RouterTopKEntry must be 8 bytes");

// -----------------------------------------------------------------------------
// X280_OP_SAMPLING optional output record (16 bytes).
typedef struct X280SampleOut {
    uint32_t token_id;
    float    prob;
    float    logit;
    uint32_t reserved;
} X280SampleOut;

X280_STATIC_ASSERT(sizeof(X280SampleOut) == 16u,
                   "X280SampleOut must be 16 bytes");

// -----------------------------------------------------------------------------
// X280_OP_MAMBA2_STEP parameter block passed via X280CmdDesc::aux_addr (80 bytes).
// Recurrence per head h, channel p in [0..head_dim), state n in [0..d_state):
//   h_t[h,p,n] = exp(dt[h] * A[h]) * h_{t-1}[h,p,n] + dt[h] * B[g,n] * x[h,p]
//   y_t[h,p]   = sum_n(C[g,n] * h_t[h,p,n]) + D[h] * x[h,p]
typedef struct X280Mamba2Params {
    uint64_t state_addr; // float[n_heads * head_dim * d_state], updated in-place
    uint64_t x_addr;     // const float[n_heads * head_dim]
    uint64_t y_addr;     // float[n_heads * head_dim]
    uint64_t dt_addr;    // const float[n_heads]
    uint64_t a_addr;     // const float[n_heads]
    uint64_t b_addr;     // const float[n_groups * d_state]
    uint64_t c_addr;     // const float[n_groups * d_state]
    uint64_t d_addr;     // const float[n_heads] (optional; 0 => D = 0)
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t d_state;
    uint32_t n_groups;   // 0 or n_heads => per-head B/C; otherwise must divide n_heads
} X280Mamba2Params;

X280_STATIC_ASSERT(sizeof(X280Mamba2Params) == 80u,
                   "X280Mamba2Params must be 80 bytes");

// -----------------------------------------------------------------------------
// X280_OP_GDN_STEP parameter block passed via X280CmdDesc::aux_addr (72 bytes).
// Recurrence per head h on S[h, d_k, d_v]:
//   pred_j      = sum_i(S_{t-1}[h,i,j] * k_t[h,i])
//   S_t[h,i,j]  = alpha[h] * S_{t-1}[h,i,j] + beta[h] * k_t[h,i] * (v_t[h,j] - pred_j)
//   o_t[h,j]    = sum_i(S_t[h,i,j] * q_t[h,i])   (computed when q_addr and o_addr are non-zero)
typedef struct X280GdnParams {
    uint64_t state_addr; // float[n_heads * d_k * d_v], updated in-place
    uint64_t q_addr;     // const float[n_heads * d_k] (optional; 0 => skip output)
    uint64_t k_addr;     // const float[n_heads * d_k]
    uint64_t v_addr;     // const float[n_heads * d_v]
    uint64_t o_addr;     // float[n_heads * d_v]       (optional; 0 => skip output)
    uint64_t alpha_addr; // const float[n_heads]
    uint64_t beta_addr;  // const float[n_heads]
    uint32_t n_heads;
    uint32_t d_k;
    uint32_t d_v;
    uint32_t reserved;
} X280GdnParams;

X280_STATIC_ASSERT(sizeof(X280GdnParams) == 72u,
                   "X280GdnParams must be 72 bytes");

// -----------------------------------------------------------------------------
// X280_OP_SHORTCONV_STEP parameter block passed via X280CmdDesc::aux_addr (56 bytes).
// Depthwise causal ShortConv1d (k = 4) over channel-contiguous state[3, d_model]:
//   y_t[c] = bias[c] + w0[c]*s0[c] + w1[c]*s1[c] + w2[c]*s2[c] + w3[c]*x_t[c]
//   (s0, s1, s2) <- (s1, s2, x_t)
typedef struct X280ShortConvParams {
    uint64_t state_addr;  // float[3 * d_model], updated in-place
    uint64_t weight_addr; // const float[4 * d_model] (taps w0=t-3, w1=t-2, w2=t-1, w3=t)
    uint64_t bias_addr;   // const float[d_model] (optional; 0 => zero bias)
    uint64_t x_addr;      // const float[d_model]
    uint64_t y_addr;      // float[d_model]
    uint32_t d_model;
    uint32_t kernel_size; // must equal X280_SHORTCONV_K (4)
    uint32_t apply_silu;  // 0 = linear, 1 = SiLU(y)
    uint32_t reserved;
} X280ShortConvParams;

X280_STATIC_ASSERT(sizeof(X280ShortConvParams) == 56u,
                   "X280ShortConvParams must be 56 bytes");

#ifdef __cplusplus
} // extern "C"
#endif
