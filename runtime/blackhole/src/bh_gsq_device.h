// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "bh_gsq_abi.h"
#include "bh_gsq_quant.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace bh_gsq {

struct DeviceBenchResult {
    uint32_t format = 0;
    uint32_t tiles = 0;
    uint32_t strips_per_tile = 0;
    uint32_t k = 0;
    uint32_t reps = 0;
    double elapsed_ms = 0.0;
    double dram_gb_s = 0.0;
    double max_abs_diff = 0.0;
    double max_hw_diff = 0.0;
    bool canary_ok = true;
};

struct MatrixPoolLayout {
    uint32_t run_a = 0;
    uint32_t run_b = 0;
    uint32_t n_a = 0;
    uint32_t k_a = 0;
    uint32_t n_b = 0;
    uint32_t k_b = 0;
    uint32_t fmt = 0;
    uint64_t pool_base = 0;
    uint32_t slot_stride = 0;
    uint32_t max_slots = 0;
    std::vector<uint32_t> a_tile_off;
    std::vector<uint32_t> a_tile_strip0;
    std::vector<uint32_t> a_tile_strips;
    std::vector<uint32_t> b_tile_off;
    std::vector<uint32_t> b_tile_strip0;
    std::vector<uint32_t> b_tile_strips;
};

struct ExpertPoolLayout {
    uint32_t run_gu = 0;
    uint32_t run_dn = 0;
    uint32_t n_ff = 0;
    uint32_t n_embd = 0;
    uint32_t fmt = 0;
    uint32_t dn_fmt = 0; // 0 => same as fmt; >0 => M5 asymmetric (GU, DN) RCO format!
    uint64_t pool_base = 0;
    uint32_t slot_stride = 0;
    uint32_t max_slots = 0;
    bool ksplit_gu = false;
    std::vector<uint32_t> gu_tile_off;
    std::vector<uint32_t> gu_tile_strip0;
    std::vector<uint32_t> gu_tile_strips;
    std::vector<uint32_t> dn_tile_off;
    std::vector<uint32_t> dn_tile_strip0;
    std::vector<uint32_t> dn_tile_strips;
};

// Bare-metal Blackhole P300c/P150b KMD + BAR0/BAR4 120-tile device runner.
// Safe: never opens /dev/tenstorrent/* unless explicitly constructed.
class BlackholeDevice {
public:
    explicit BlackholeDevice(uint32_t device_id);
    ~BlackholeDevice();

    BlackholeDevice(const BlackholeDevice &) = delete;
    BlackholeDevice &operator=(const BlackholeDevice &) = delete;

    uint32_t device_id() const { return id_; }
    size_t usable_tiles() const { return coords_.size(); }
    uint32_t tile_coord(size_t tile_idx) const { return coords_.at(tile_idx); }
    static constexpr uint32_t dram_coord_ep(uint32_t channel, uint32_t ep = 0u) noexcept {
        constexpr uint32_t kX[8] = {17u, 17u, 17u, 17u, 18u, 18u, 18u, 18u};
        constexpr uint32_t kY[8] = {12u, 15u, 18u, 21u, 12u, 15u, 18u, 21u};
        return kX[channel & 7u] | ((kY[channel & 7u] + (ep % 3u)) << 6);
    }

    void load_firmware(const uint8_t *fw_bytes, size_t fw_size);
    void write_dram(uint32_t channel, uint64_t offset, const void *src, size_t bytes);
    void read_dram(uint32_t channel, uint64_t offset, void *dst, size_t bytes);
    void write_tile_l1(size_t tile_idx, uint32_t l1_addr, const void *src, size_t bytes);
    void read_tile_l1(size_t tile_idx, uint32_t l1_addr, void *dst, size_t bytes);

    // Auxiliary BAR0 2 MiB TLB windows (slots 0..8 -> windows 190..198, strictly < 200) for ERISC1 / ETH tiles.
    void map_aux_tlb(uint32_t slot, uint32_t noc_coord, uint64_t local_addr = 0ull);
    void write_aux_l1(uint32_t slot, uint32_t l1_addr, const void *src, size_t bytes);
    void read_aux_l1(uint32_t slot, uint32_t l1_addr, void *dst, size_t bytes);
    void write_aux_l1_u32(uint32_t slot, uint32_t l1_addr, uint32_t val);
    uint32_t read_aux_l1_u32(uint32_t slot, uint32_t l1_addr);
    void write_noc_reg(uint32_t noc_coord, uint32_t reg_addr, uint32_t val);
    uint32_t read_noc_reg(uint32_t noc_coord, uint32_t reg_addr);
    void set_l2cpu_power(bool enable);
    uint64_t exec_m5_cycle_probe(uint32_t mode);

    // Run a verified 120-tile mixed-precision MatVec silicon check + bandwidth microbenchmark.

    // Fast NoC-broadcast/gather matrix registration and execution (Tile 0 host interface only!)
    void reset_dram_allocator();
    void set_dense_dram_limit(uint64_t per_channel_bytes);
    uint64_t max_dram_channel_off() const;
    uint64_t dram_used_bytes() const;
    ExpertPoolLayout init_expert_pool(uint32_t run_gu, uint32_t run_dn, uint32_t n_ff, uint32_t n_embd,
                                      uint32_t fmt, uint64_t pool_base_per_ch = 768ull * 1024ull * 1024ull,
                                      uint64_t pool_limit_per_ch = BH_DRAM_CHANNEL_BYTES,
                                      bool single_up = false, uint32_t dn_fmt = 0u);
    void write_expert_slot(const ExpertPoolLayout &pool, uint32_t slot,
                           const uint8_t *gu_strips, const uint8_t *dn_strips);
    MatrixPoolLayout init_matrix_pool(uint32_t run_a, uint32_t n_a, uint32_t k_a,
                                      uint32_t run_b, uint32_t n_b, uint32_t k_b,
                                      uint32_t fmt, uint64_t pool_base_per_ch = 1024ull * 1024ull * 1024ull);
    void write_matrix_pool_slot(const MatrixPoolLayout &pool, bool is_b, uint32_t slot,
                                const uint8_t *packed_strips);
    uint32_t upload_matrix_strips(uint32_t run_idx, uint32_t out_rows, uint32_t k, uint32_t fmt,
                                  const uint8_t *all_strips_bytes, uint32_t phases_override = 0u);
    void exec_run_fast(uint32_t run_idx, const uint16_t *x_bf16, uint32_t k, float *y_out_f32,
                       uint32_t out_rows, uint32_t dram_delta = 0u);
    void exec_run_batch(uint32_t run_idx, const uint16_t *x_bf16_batch, uint32_t k, float *y_out_f32_batch,
                        uint32_t out_rows, uint32_t batch_n, uint32_t dram_delta = 0u);
    void exec_run_batch_bf16(uint32_t run_idx, const uint16_t *x_bf16_batch, uint32_t k, uint16_t *y_out_bf16_batch,
                             uint32_t out_rows, uint32_t batch_n, uint32_t dram_delta = 0u);

#define BH_HAS_STREAM_DENSE_CB 1
    using StreamFillInFn = void (*)(uint32_t b0, uint32_t cb, uint16_t *dst_bf16, void *ctx);
    using StreamConsumeOutFn = void (*)(uint32_t b0, uint32_t cb, const uint16_t *src_bf16, void *ctx);
    void exec_run_batch_bf16_stream(uint32_t run_idx, const uint16_t *x_bf16_batch, uint32_t k,
                                    uint16_t *y_out_bf16_batch, uint32_t out_rows, uint32_t batch_n,
                                    uint32_t dram_delta = 0u,
                                    StreamFillInFn fill_in_fn = nullptr, void *fill_ctx = nullptr,
                                    StreamConsumeOutFn consume_out_fn = nullptr, void *consume_ctx = nullptr);
    // M9c: Fused on-chip 2x wo_a -> pack_km -> K-sharded wo_b streaming chain (eliminates oa PCIe bounce!).
    using StreamWoChainFillFn = void (*)(uint32_t b0, uint32_t cb, uint16_t *dst_a0, uint16_t *dst_a1, void *ctx);
    void exec_stream_wo_chain_bf16(uint32_t run_a0, uint32_t run_a1, uint32_t run_b,
                                   const uint16_t *x_a0_bf16, const uint16_t *x_a1_bf16, uint32_t k_a,
                                   uint32_t out_rows_a,
                                   uint16_t *y_out_bf16, uint32_t out_rows_b, uint32_t batch_n,
                                   StreamWoChainFillFn fill_fn = nullptr, void *fill_ctx = nullptr,
                                   StreamConsumeOutFn consume_out_fn = nullptr, void *consume_ctx = nullptr);
    void exec_expert_batch(uint32_t run_gu, uint32_t run_dn, const uint16_t *x_bf16_batch, uint32_t k_in,
                           float *y_out_f32_batch, uint32_t out_rows, uint32_t batch_n,
                           uint32_t dram_delta_gu = 0u, uint32_t dram_delta_dn = 0u, float swiglu_limit = 10.0f);
    void exec_expert_batch_bf16(uint32_t run_gu, uint32_t run_dn, const uint16_t *x_bf16_batch, uint32_t k_in,
                                uint16_t *y_out_bf16_batch, uint32_t out_rows, uint32_t batch_n,
                                uint32_t dram_delta_gu = 0u, uint32_t dram_delta_dn = 0u, float swiglu_limit = 10.0f);
    void exec_moe_layer(const uint16_t *x_bf16, uint32_t num_tokens, uint32_t k_in,
                        const BhMoeExpertEntry *entries, uint32_t num_experts,
                        float *y_out_f32, uint32_t out_rows,
                        bool accum_add = false, float swiglu_limit = 10.0f, uint32_t act_flags = 0u);
    void exec_moe_layer_bf16(const uint16_t *x_bf16, uint32_t num_tokens, uint32_t k_in,
                             const BhMoeExpertEntry *entries, uint32_t num_experts,
                             uint16_t *y_out_bf16, uint32_t out_rows,
                             float swiglu_limit = 10.0f, uint32_t act_flags = 0u);
    void exec_prefill_moe_layer_bf16(uint64_t dram_scratch_base, uint64_t dram_scratch_bytes,
                                     const uint16_t *x_bf16, uint32_t num_tokens, uint32_t k_in,
                                     const BhPrefillMoeEntry *entries, uint32_t num_experts,
                                     const uint16_t *tok_ids, const float *weights, uint32_t total_pairs,
                                     uint16_t *y_out_bf16, uint32_t out_rows,
                                     float swiglu_limit = 10.0f);
    // M9a: Upload striped per-tile BF16 index keys to GDDR6 pf_scratch via WC BAR4; returns tile_dram_stride.
    uint32_t upload_index_keys_bf16(uint64_t dram_scratch_base, uint64_t dram_scratch_bytes,
                                    const BhIndexKeyShadow &shadow);
    // M9a: 120-tile fused ReLU(Q*K^T)*W + exact 2-pass radix Top-K on GDDR6-resident BF16 keys.
    void exec_index_topk(uint64_t dram_scratch_base, uint32_t tile_dram_stride,
                         const uint16_t *q_bf16, const float *q_f32,
                         const float *w_f32, uint32_t w_stride,
                         const int32_t *q_lims, uint32_t num_q,
                         uint32_t k_len_total, uint32_t chip_id, uint32_t n_chips,
                         uint32_t topk_k, BhIndexPair *out_pairs, bool hifi2 = false);
    void exec_run_ring(const void *in_buf, uint32_t total_in_bytes,
                       const BhExecRingEntry *entries, uint32_t num_entries,
                       void *out_buf, uint32_t total_out_bytes);
    void exec_run_ring_bf16(const void *in_buf, uint32_t total_in_bytes,
                            const BhExecRingEntry *entries, uint32_t num_entries,
                            void *out_buf, uint32_t total_out_bytes);

    // M10b: 120-tile token-parallel 16-head Flash Sparse Attention (HD=512, shared K=V, BF16 win + FP4/BF16 ckv).
    void exec_sparse_attn(const uint16_t *q_bf16, uint32_t q_tok_stride_elems,
                          const uint16_t *win_bf16, uint32_t num_win_rows,
                          const uint32_t *win_row0, const uint32_t *win_counts,
                          const uint8_t *ckv_rows, uint32_t num_ckv_rows, uint32_t ckv_row_stride_bytes,
                          bool ckv_is_bf16,
                          const uint32_t *sel_indices, const uint32_t *sel_offsets, const uint32_t *sel_counts,
                          const float *sink_16, float scale,
                          uint32_t num_tokens,
                          void *o_out, uint32_t o_tok_stride_elems, bool out_fp32,
                          uint64_t dram_scratch_base, uint64_t dram_scratch_bytes,
                          bool lofi = false);

    friend void exec_sparse_attn_tp4(BlackholeDevice *const devs[4],
                                     const uint16_t *q_bf16_64h, uint32_t q_tok_stride_elems,
                                     const uint16_t *win_bf16, uint32_t num_win_rows,
                                     const uint32_t *win_row0, const uint32_t *win_counts,
                                     const uint8_t *ckv_rows, uint32_t num_ckv_rows, uint32_t ckv_row_stride_bytes,
                                     bool ckv_is_bf16,
                                     const uint32_t *sel_indices, const uint32_t *sel_offsets, const uint32_t *sel_counts,
                                     const float *sink_64, float scale,
                                     uint32_t num_tokens,
                                     void *o_out_64h, uint32_t o_tok_stride_elems, bool out_fp32,
                                     uint64_t dram_scratch_base, uint64_t dram_scratch_bytes,
                                     bool lofi);

    friend void exec_sparse_attn_tp4_pool(BlackholeDevice *const devs[4],
                                          const uint16_t *q_bf16_64h, uint32_t q_tok_stride_elems,
                                          const uint16_t *win_bf16, uint32_t num_win_rows,
                                          const uint32_t *win_row0, const uint32_t *win_counts,
                                          const uint8_t *ckv_rows, uint32_t num_ckv_rows, uint32_t ckv_row_stride_bytes,
                                          bool ckv_is_bf16,
                                          const uint32_t *sel_indices, const uint32_t *sel_offsets, const uint32_t *sel_counts,
                                          const float *sink_64, float scale,
                                          uint32_t num_tokens,
                                          void *o_out_64h, uint32_t o_tok_stride_elems, bool out_fp32,
                                          uint64_t dram_scratch_base, uint64_t dram_scratch_bytes,
                                          bool lofi,
                                          const std::function<void(int, const std::function<void(int)> &)> &parallel_chips,
                                          bool sel_pre_deduped,
                                          struct SaSlabWorkspace *workspace);
    void upload_iq3_lut(const BhGsqCodebook &cb);

    DeviceBenchResult benchmark_format(uint32_t fmt, uint32_t strips_per_tile, uint32_t k, uint32_t reps);
    void park();

private:
    struct Impl;
    uint32_t id_ = 0;
    std::unique_ptr<Impl> impl_;
    std::vector<uint32_t> coords_;
    std::vector<uint32_t> dram_coords_;
};

// M10b TP=4 helper: runs 4 chips in parallel on Q[num_tokens, 64, 512] -> O[num_tokens, 64, 512]
// sharing CPU slab deduplication + KV striping once across all 4 chips.
#define BH_HAS_SPARSE_ATTN_POOL 1

using Tp4ParallelFn = std::function<void(int, const std::function<void(int)> &)>;

struct SaPreparedSlab {
    uint32_t t0 = 0u;
    uint32_t cur_t = 0u;
    uint32_t sel_stride_bytes = 0u;
    uint32_t win_base_row = 0u;
    uint32_t n_win_slab = 0u;
    uint32_t n_ckv_slab = 0u;
    uint32_t q_dram_off = 0u;
    uint32_t meta_dram_off = 0u;
    uint32_t sel_dram_off = 0u;
    uint32_t win_dram_off = 0u;
    uint32_t ckv_dram_off = 0u;
    std::array<std::vector<uint8_t>, BH_DRAM_CHANNELS> meta_ch;
    std::array<std::vector<uint8_t>, BH_DRAM_CHANNELS> sel_ch;
    std::array<std::vector<uint8_t>, BH_DRAM_CHANNELS> win_ch;
    std::array<std::vector<uint8_t>, BH_DRAM_CHANNELS> ckv_ch;
    std::array<size_t, BH_DRAM_CHANNELS> meta_bytes{};
    std::array<size_t, BH_DRAM_CHANNELS> sel_bytes{};
    std::array<size_t, BH_DRAM_CHANNELS> win_bytes{};
    std::array<size_t, BH_DRAM_CHANNELS> ckv_bytes{};
};

struct SaSlabWorkspace {
    std::vector<uint32_t> seen_gen;
    std::vector<uint32_t> seen_id;
    std::vector<uint32_t> uniq_rows;
    uint32_t cur_gen = 0u;
    std::vector<SaPreparedSlab> slabs;
    size_t num_slabs = 0u;
};

// Host-only M10b slab preparation + 8-channel KV/meta/sel striping into reusable SaSlabWorkspace.
// When sel_pre_deduped=true and all tokens fit in 1 slab (<= dram_scratch_bytes), skips redundant
// dedup completely and stripes all 8 channels in parallel across parallel_chips(4, ...) with zero heap churn.
void prepare_sa_slabs_into(const uint16_t *win_bf16, uint32_t num_win_rows,
                           const uint32_t *win_row0, const uint32_t *win_counts,
                           const uint8_t *ckv_rows, uint32_t num_ckv_rows, uint32_t ckv_row_stride_bytes,
                           bool ckv_is_bf16,
                           const uint32_t *sel_indices, const uint32_t *sel_offsets, const uint32_t *sel_counts,
                           uint32_t num_tokens, uint64_t dram_scratch_bytes,
                           const Tp4ParallelFn &parallel_chips, bool sel_pre_deduped,
                           SaSlabWorkspace &ws);

void exec_sparse_attn_tp4(BlackholeDevice *const devs[4],
                          const uint16_t *q_bf16_64h, uint32_t q_tok_stride_elems,
                          const uint16_t *win_bf16, uint32_t num_win_rows,
                          const uint32_t *win_row0, const uint32_t *win_counts,
                          const uint8_t *ckv_rows, uint32_t num_ckv_rows, uint32_t ckv_row_stride_bytes,
                          bool ckv_is_bf16,
                          const uint32_t *sel_indices, const uint32_t *sel_offsets, const uint32_t *sel_counts,
                          const float *sink_64, float scale,
                          uint32_t num_tokens,
                          void *o_out_64h, uint32_t o_tok_stride_elems, bool out_fp32,
                          uint64_t dram_scratch_base, uint64_t dram_scratch_bytes,
                          bool lofi = false);

// M10b TP=4 zero-overhead pooled helper: dispatches 8-channel striping + all 4 chips through
// caller's pinned thread pool (zero std::thread spawn, zero OpenMP contention) and skips redundant
// dedup when sel_pre_deduped=true with reusable workspace.
void exec_sparse_attn_tp4_pool(BlackholeDevice *const devs[4],
                               const uint16_t *q_bf16_64h, uint32_t q_tok_stride_elems,
                               const uint16_t *win_bf16, uint32_t num_win_rows,
                               const uint32_t *win_row0, const uint32_t *win_counts,
                               const uint8_t *ckv_rows, uint32_t num_ckv_rows, uint32_t ckv_row_stride_bytes,
                               bool ckv_is_bf16,
                               const uint32_t *sel_indices, const uint32_t *sel_offsets, const uint32_t *sel_counts,
                               const float *sink_64, float scale,
                               uint32_t num_tokens,
                               void *o_out_64h, uint32_t o_tok_stride_elems, bool out_fp32,
                               uint64_t dram_scratch_base, uint64_t dram_scratch_bytes,
                               bool lofi = false,
                               const Tp4ParallelFn &parallel_chips = nullptr,
                               bool sel_pre_deduped = false,
                               SaSlabWorkspace *workspace = nullptr);

} // namespace bh_gsq
