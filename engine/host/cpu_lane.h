// SPDX-License-Identifier: Apache-2.0
// ModuQB2 Host CPU Expert Offload Lane: runs on GGUF quantized tensors with vendored ggml-cpu + Zen 5 AVX-512 VNNI
// (`cpu_lane.cpp`): dequantizes rows of quantized tensors to F32 (embeddings, Engram rows) and computes host-offloaded
// routed experts directly from their quantized codes in host RAM.
#pragma once

#include <cstddef>
#include <cstdint>

// n values of a GGUF tensor of ggml type `type` starting at `src` (whole blocks) to F32.
void ds41_dequant(uint32_t type, const void *src, float *dst, int64_t n);

// Phase 4: byte size of a row of `n` elements of any ggml type `type` (delegates to ggml_row_size).
size_t ds41_ggml_row_bytes(uint32_t type, int64_t n);

// One routed expert's rows in the pack: w1 / w3 [2304 rows of 5120], w2 [5120 rows of 2304], their ggml types.
// D3-5b-5: with `part` set, the rows are read from the cold arenas instead: part[c] = chip c's entry (its 576 w1 rows from 576 c,
// then its 576 w3 rows, then its 1,280 w2 rows from 1,280 c), the same bytes as the pack's (w1 / w3 / w2 are ignored).
struct Ds41LaneExpert {
    const uint8_t *w1, *w3, *w2;
    uint32_t t13, t2;
    const uint8_t *const *part = nullptr;
};

// y[5120] += w2 . (wt * swiglu(w1 . x, w3 . x)) with ggml-cpu's vec_dot (x and the hidden quantized to each type's vec_dot type,
// Q8_K for the IQ types), rows split over `threads` threads. swiglu is ds41_swiglu with clamp lim.
void ds41_lane_expert(const Ds41LaneExpert &e, const float *x, float wt, float lim, float *y, uint32_t threads);

// D5-2: a persistent pool for the lane: `threads` compute threads in all (the caller and threads - 1 workers, created once; a worker
// spins briefly after a job, then sleeps).
struct Ds41LanePool;
Ds41LanePool *ds41_lane_pool_create(uint32_t threads);
void ds41_lane_pool_destroy(Ds41LanePool *pool);
// Phase 3: run a parallel callback on the warm lock-free pool (used for Engram dequant & cold-slot streaming).
void ds41_lane_pool_run(Ds41LanePool *pool, void (*fn)(uint32_t t, uint32_t nt, void *ctx), void *ctx);

// D5-2: one lane record at once: y[5120] += sum over the n experts, in the given order, of w2_e . (wt_e * swiglu(w1_e . x, w3_e . x)).
// Bit for bit what n calls of ds41_lane_expert in that order give: the same vec_dot for every row, x and each hidden quantized the
// same way, and y[r] takes the experts' terms in the same order. x is quantized once; the w1 / w3 rows of all n experts are one
// parallel phase, the w2 rows (each summing its n terms in order) a second.
void ds41_lane_layer(Ds41LanePool *pool, const Ds41LaneExpert *e, const float *wt, uint32_t n, const float *x, float lim, float *y);

// Multi-token batched CPU lane for T <= 8 tokens (DSpark verify & batching).
// `uniq[0..n_uniq-1]` are the unique missed experts across tokens 0..T-1 in ascending expert-id order; each entry lists the
// `tok_count` tokens (1..8) that picked it. Uses spill-free AVX-512 VNNI for IQ1_M and pure ggml-cpu vec_dot for all other
// quant types while staying bit-for-bit identical to calling ds41_lane_layer() per token.
struct Ds41LaneBatchExpert {
    Ds41LaneExpert exp;
    uint32_t tok_count;
    uint32_t tok_idx[8];
    float tok_wt[8];
};
void ds41_lane_layer_batch(Ds41LanePool *pool, const Ds41LaneBatchExpert *uniq, uint32_t n_uniq,
                           const float *const *xs, uint32_t T, float lim, float *const *ys);

// IQ codebooks (23,680 B) built from vendored ggml's tables (iq_tables.cpp).
void ds41_iq_tables_blob(uint8_t *out);
