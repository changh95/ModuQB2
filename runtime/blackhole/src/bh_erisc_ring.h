// SPDX-License-Identifier: Apache-2.0
// Host bring-up, topology discovery, and 400G 2-link bidirectional ring collective driver
// for Blackhole ERISC1 across Tenstorrent QuietBox 2 (4 chips x 4 active ETH tiles = 16 ERISC1s).
// Leaves ERISC0 base link firmware and NoC 0 completely untouched.
#pragma once

#include "bh_gsq_device.h"
#include "qb2_eth.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bh_gsq {

struct EthLinkEdge {
    uint32_t local_dev = 0u;
    uint32_t local_ch  = 0u;
    uint32_t remote_dev = 0u;
    uint32_t remote_ch  = 0u;
    uint32_t train_speed = 0u;
};

struct Qb2RingTopology {
    // Device IDs ordered around the 4-chip bidirectional ring: ring_dev[0] <-> [1] <-> [2] <-> [3] <-> [0].
    std::array<uint32_t, TT_QB2_CHIPS> ring_dev{};
    // Per ring-position r in 0..3: cw_ch[r][link] connects to ccw_ch[(r+1)%4][link].
    std::array<std::array<uint32_t, TT_QB2_ETH_LINKS>, TT_QB2_CHIPS> cw_ch{};
    std::array<std::array<uint32_t, TT_QB2_ETH_LINKS>, TT_QB2_CHIPS> ccw_ch{};
    std::vector<EthLinkEdge> all_live_links;
};

struct RingCollectiveStats {
    double   wall_us        = 0.0;
    uint32_t max_cycles     = 0u;
    uint32_t min_cycles     = 0u;
    double   ring_bw_gb_s   = 0.0; // Aggregate ring payload throughput (3 * per_chip_bytes / time)
};

class EriscRing4 {
public:
    EriscRing4() = default;
    ~EriscRing4() { close(); }

    EriscRing4(const EriscRing4 &) = delete;
    EriscRing4 &operator=(const EriscRing4 &) = delete;

    // Strictly read-only discovery of all active 400G links and 2-link bidirectional ring ordering.
    static Qb2RingTopology discover_topology(BlackholeDevice *const devs[TT_QB2_CHIPS]);

    // Upload erisc_qb2 firmware & configs to all 16 active ERISC1 cores (leaving ERISC0 untouched)
    // and verify boot handshake (0xB007E71C) on every lane.
    void open(BlackholeDevice *const devs[TT_QB2_CHIPS], const uint8_t *erisc_fw, size_t erisc_fw_bytes);

    // Send TT_ETH_STOP to all 16 ERISC1 cores, drain all TXQ/NoC1 transactions, and re-assert ERISC1 reset.
    void close();

    bool is_open() const noexcept { return opened_; }
    const Qb2RingTopology &topology() const noexcept { return topo_; }

    // 8-channel striped GDDR6 All-Gather across 4 chips (TT_ETH_FLAG_STRIPED8):
    //   Each chip r starts with `total_bytes_per_chip` striped evenly across its 8 GDDR6 channels
    //   at `src_off_per_ch` (ch_bytes = total_bytes_per_chip / 8, must be multiple of 64 B).
    //   After completion, chip r has all 4 chips' shards at `dst_off_per_ch + c * dst_stride_per_ch`
    //   for c = 0..3 (local chip r's own shard is copied locally or pre-placed at slot r).
    RingCollectiveStats exec_allgather_dram_striped8(uint32_t src_off_per_ch,
                                                     uint32_t dst_off_per_ch,
                                                     uint32_t dst_stride_per_ch,
                                                     uint32_t total_bytes_per_chip,
                                                     uint32_t repeat_iters = 1u);

    // 8-channel striped GDDR6 Reduce-Scatter transfer phase (TT_ETH_FLAG_RS_STRIPED8):
    //   Each chip r holds 4 shard partials at `src_off_per_ch + target * stride_per_ch` (`ch_bytes` per channel).
    //   Sends peer/opp partials to the owning chip's `dst_off_per_ch + sender * stride_per_ch`.
    RingCollectiveStats exec_reduce_scatter_dram_striped8(uint32_t src_off_per_ch,
                                                          uint32_t dst_off_per_ch,
                                                          uint32_t stride_per_ch,
                                                          uint32_t ch_bytes,
                                                          uint32_t repeat_iters = 1u);

    // Contiguous Tensix Tile-0 L1 All-Gather across 4 chips (total_bytes_per_chip must be multiple of 256 B).
    RingCollectiveStats exec_allgather_l1(uint32_t src_l1_addr,
                                          uint32_t dst_l1_base,
                                          uint32_t dst_stride,
                                          uint32_t total_bytes_per_chip,
                                          uint32_t repeat_iters = 1u);

private:
    RingCollectiveStats run_trigger_all(const std::array<TtQb2EthTrigger, TT_QB2_CHIPS> &trigs,
                                        double payload_bytes_per_iter,
                                        uint32_t repeat_iters);

    BlackholeDevice *ring_devs_[TT_QB2_CHIPS] = {};
    Qb2RingTopology topo_{};
    uint32_t seq_ = 1u;
    bool opened_ = false;
};

} // namespace bh_gsq
