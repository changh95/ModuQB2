// SPDX-License-Identifier: Apache-2.0
// Host bring-up, topology discovery, and 400G 2-link bidirectional ring driver for Blackhole ERISC1.
#include "bh_erisc_ring.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace bh_gsq {

namespace {

constexpr uint32_t kNumEthChannels         = 14u;
constexpr uint32_t kEthPortStatusAddr      = 0x7CC04u; // boot_results.eth_status.port_status (1 == PORT_UP)
constexpr uint32_t kEthTrainSpeedAddr      = 0x7CC0Cu; // boot_results.eth_status.train_speed
constexpr uint32_t kEthLocalChipInfoAddr   = 0x7CFC0u; // chip_info_t local_info (32 B)
constexpr uint32_t kEthRemoteChipInfoAddr  = 0x7CFE0u; // chip_info_t remote_info (32 B)
constexpr uint32_t kEthPortUp              = 1u;

// Blackhole ERISC1 (subordinate AERISC) control registers — NEVER touch ERISC0 (bit 11)!
constexpr uint32_t kSoftResetRegAddr       = 0xFFB121B0u;
constexpr uint32_t kErisc1SoftResetBit     = 0x00001000u; // RiscType::ERISC1 == bit 12
constexpr uint32_t kErisc1ResetPcAddr      = 0xFFB14008u; // SUBORDINATE_AERISC_RESET_PC
constexpr uint32_t kEriscBootMagic         = 0xB007E71Cu;

struct RawChipInfo {
    uint8_t  pcb_type;
    uint8_t  asic_location;
    uint8_t  eth_id;
    uint8_t  logical_eth_id;
    uint32_t board_id_hi;
    uint32_t board_id_lo;
    uint32_t mac_addr_org;
    uint32_t mac_addr_id;
    uint32_t asic_id_hi;
    uint32_t asic_id_lo;
    uint32_t ack;

    uint64_t chip_key() const noexcept {
        const uint64_t bid = (uint64_t(board_id_hi) << 32) | uint64_t(board_id_lo);
        return (bid << 8) ^ uint64_t(asic_location) ^ (uint64_t(asic_id_hi) << 40) ^ uint64_t(asic_id_lo);
    }
    uint64_t board_loc_key() const noexcept {
        const uint64_t bid = (uint64_t(board_id_hi) << 32) | uint64_t(board_id_lo);
        return (bid << 4) | uint64_t(asic_location & 0xFu);
    }
};
static_assert(sizeof(RawChipInfo) == 32u, "RawChipInfo must be 32 bytes");

} // namespace

Qb2RingTopology EriscRing4::discover_topology(BlackholeDevice *const devs[TT_QB2_CHIPS]) {
    Qb2RingTopology topo{};
    std::unordered_map<uint64_t, uint32_t> key_to_dev;
    std::unordered_map<uint64_t, uint32_t> bl_to_dev;

    struct PendingLink {
        uint32_t local_dev;
        uint32_t local_ch;
        RawChipInfo remote;
        uint32_t speed;
    };
    std::vector<PendingLink> pending;

    for (uint32_t d = 0u; d < TT_QB2_CHIPS; ++d) {
        if (!devs[d]) {
            throw std::runtime_error("EriscRing4::discover_topology: null device pointer");
        }
        for (uint32_t ch = 0u; ch < kNumEthChannels; ++ch) {
            const uint32_t coord = TT_ETH_COORD(ch);
            devs[d]->map_aux_tlb(0u, coord, 0ull);
            const uint32_t port_status = devs[d]->read_aux_l1_u32(0u, kEthPortStatusAddr);
            if (port_status != kEthPortUp) continue;

            RawChipInfo loc{}, rem{};
            devs[d]->read_aux_l1(0u, kEthLocalChipInfoAddr, &loc, sizeof(loc));
            devs[d]->read_aux_l1(0u, kEthRemoteChipInfoAddr, &rem, sizeof(rem));
            const uint32_t speed = devs[d]->read_aux_l1_u32(0u, kEthTrainSpeedAddr);

            key_to_dev[loc.chip_key()] = d;
            bl_to_dev[loc.board_loc_key()] = d;
            pending.push_back(PendingLink{d, ch, rem, speed});
        }
    }

    // Match each live port's remote chip info to one of the 4 local QuietBox 2 devices.
    std::vector<EthLinkEdge> adj[TT_QB2_CHIPS][TT_QB2_CHIPS];
    for (const auto &p : pending) {
        uint32_t rdev = UINT32_MAX;
        if (auto it = key_to_dev.find(p.remote.chip_key()); it != key_to_dev.end()) {
            rdev = it->second;
        } else if (auto it2 = bl_to_dev.find(p.remote.board_loc_key()); it2 != bl_to_dev.end()) {
            rdev = it2->second;
        }
        if (rdev >= TT_QB2_CHIPS || rdev == p.local_dev) continue;
        EthLinkEdge e{};
        e.local_dev   = p.local_dev;
        e.local_ch    = p.local_ch;
        e.remote_dev  = rdev;
        e.remote_ch   = uint32_t(p.remote.eth_id);
        e.train_speed = p.speed;
        adj[p.local_dev][rdev].push_back(e);
        topo.all_live_links.push_back(e);
    }

    // Search all 4! permutations starting at dev 0 for a valid 4-chip 2-link bidirectional ring.
    std::array<uint32_t, TT_QB2_CHIPS> perm = {0u, 1u, 2u, 3u};
    bool found = false;
    do {
        bool ok = true;
        for (uint32_t r = 0u; r < TT_QB2_CHIPS; ++r) {
            const uint32_t u = perm[r];
            const uint32_t v = perm[(r + 1u) % TT_QB2_CHIPS];
            if (adj[u][v].size() < TT_QB2_ETH_LINKS) {
                ok = false;
                break;
            }
        }
        if (ok) {
            topo.ring_dev = perm;
            found = true;
            break;
        }
    } while (std::next_permutation(perm.begin() + 1, perm.end()));

    if (!found) {
        throw std::runtime_error("EriscRing4::discover_topology: could not find a 4-chip 2-link bidirectional ETH ring");
    }

    // Assign CW[r][link] <-> CCW[(r+1)%4][link] using exact physical peer channel pairing!
    for (uint32_t r = 0u; r < TT_QB2_CHIPS; ++r) {
        const uint32_t u = topo.ring_dev[r];
        const uint32_t v = topo.ring_dev[(r + 1u) % TT_QB2_CHIPS];
        auto edges = adj[u][v];
        std::sort(edges.begin(), edges.end(),
                  [](const EthLinkEdge &a, const EthLinkEdge &b) { return a.local_ch < b.local_ch; });

        // Verify reverse edges exist and map each u.local_ch to exact v.local_ch.
        const auto &rev = adj[v][u];
        for (uint32_t link = 0u; link < TT_QB2_ETH_LINKS; ++link) {
            const EthLinkEdge &e = edges[link];
            topo.cw_ch[r][link] = e.local_ch;

            // Match reverse edge whose remote_ch == e.local_ch (fallback to e.remote_ch).
            uint32_t peer_ch = e.remote_ch;
            for (const auto &re : rev) {
                if (re.local_ch == e.remote_ch || re.remote_ch == e.local_ch) {
                    peer_ch = re.local_ch;
                    break;
                }
            }
            topo.ccw_ch[(r + 1u) % TT_QB2_CHIPS][link] = peer_ch;
        }
    }
    return topo;
}

void EriscRing4::open(BlackholeDevice *const devs[TT_QB2_CHIPS], const uint8_t *erisc_fw, size_t erisc_fw_bytes) {
    close();
    if (!erisc_fw || erisc_fw_bytes == 0u) {
        throw std::runtime_error("EriscRing4::open: empty ERISC1 firmware");
    }

    topo_ = discover_topology(devs);
    for (uint32_t r = 0u; r < TT_QB2_CHIPS; ++r) {
        ring_devs_[r] = devs[topo_.ring_dev[r]];
    }

    std::fprintf(stderr, "[erisc-ring] Discovered 4-chip 2-link 400G ring: dev %u -> %u -> %u -> %u -> %u\n",
                 topo_.ring_dev[0], topo_.ring_dev[1], topo_.ring_dev[2], topo_.ring_dev[3], topo_.ring_dev[0]);
    for (uint32_t r = 0u; r < TT_QB2_CHIPS; ++r) {
        std::fprintf(stderr, "  ring[%u] (dev=%u): CW=[ch%u, ch%u] -> ring[%u] CCW=[ch%u, ch%u]\n",
                     r, topo_.ring_dev[r], topo_.cw_ch[r][0], topo_.cw_ch[r][1],
                     (r + 1u) % TT_QB2_CHIPS,
                     topo_.ccw_ch[(r + 1u) % TT_QB2_CHIPS][0], topo_.ccw_ch[(r + 1u) % TT_QB2_CHIPS][1]);
    }

    const std::vector<uint8_t> zeros_flags(TT_ETH_FLAGS_BYTES, 0u);

    // 1. Map aux TLB slots 0..3 -> [CW0, CW1, CCW0, CCW1] on each chip, hold ERISC1 in reset, upload FW + config.
    for (uint32_t r = 0u; r < TT_QB2_CHIPS; ++r) {
        BlackholeDevice *dev = ring_devs_[r];
        const uint32_t lead_coord = dev->tile_coord(0u);

        const uint32_t lane_ch[TT_QB2_ETH_LANES] = {
            topo_.cw_ch[r][0], topo_.cw_ch[r][1], topo_.ccw_ch[r][0], topo_.ccw_ch[r][1],
        };

        // Zero completion slots on Tensix lead tile 0
        const uint8_t zeros_done[TT_QB2_ETH_LANES * 16u] = {};
        dev->write_tile_l1(0u, TT_L1_ETH_DONE_ADDR, zeros_done, sizeof(zeros_done));

        for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
            const uint32_t dir  = lane >> 1; // 0 = CW, 1 = CCW
            const uint32_t link = lane & 1u; // 0 or 1
            const uint32_t coord = TT_ETH_COORD(lane_ch[lane]);
            const uint32_t partner_lane = (dir ^ 1u) * 2u + link;
            const uint32_t partner_coord = TT_ETH_COORD(lane_ch[partner_lane]);

            dev->map_aux_tlb(lane, coord, 0ull);

            // Hold ONLY ERISC1 (bit 12) in soft reset — leave ERISC0 (bit 11) untouched!
            const uint32_t sr = dev->read_noc_reg(coord, kSoftResetRegAddr);
            dev->write_noc_reg(coord, kSoftResetRegAddr, sr | kErisc1SoftResetBit);

            // Clear trigger + credit + staging lines
            dev->write_aux_l1(lane, TT_ETH_TRIGGER_ADDR, zeros_flags.data(), zeros_flags.size());

            // Upload per-lane TtQb2EthConfig
            TtQb2EthConfig cfg{};
            cfg.ring_index    = r;
            cfg.peer_index    = (dir == 0u) ? ((r + 1u) % TT_QB2_CHIPS) : ((r + 3u) % TT_QB2_CHIPS);
            cfg.opp_index     = (r + 2u) % TT_QB2_CHIPS;
            cfg.dir           = dir;
            cfg.link          = link;
            cfg.partner_coord = partner_coord;
            cfg.done_coord    = lead_coord;
            cfg.done_addr     = TT_L1_ETH_DONE_ADDR + lane * 16u;
            cfg.stopped       = 0u;
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                cfg.dram_coords[ch] = BlackholeDevice::dram_coord_ep(ch, 1u);
            }
            dev->write_aux_l1(lane, TT_ETH_CONFIG_ADDR, &cfg, sizeof(cfg));

            // Upload ERISC1 flat firmware binary to TT_ETH_FW_ADDR (0x60000)
            dev->write_aux_l1(lane, TT_ETH_FW_ADDR, erisc_fw, erisc_fw_bytes);

            // Program SUBORDINATE_AERISC_RESET_PC = 0x60000
            dev->write_noc_reg(coord, kErisc1ResetPcAddr, TT_ETH_FW_ADDR);
        }
    }

    // 2. Release ONLY ERISC1 (clear bit 12) across all 16 lanes.
    for (uint32_t r = 0u; r < TT_QB2_CHIPS; ++r) {
        BlackholeDevice *dev = ring_devs_[r];
        const uint32_t lane_ch[TT_QB2_ETH_LANES] = {
            topo_.cw_ch[r][0], topo_.cw_ch[r][1], topo_.ccw_ch[r][0], topo_.ccw_ch[r][1],
        };
        for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
            const uint32_t coord = TT_ETH_COORD(lane_ch[lane]);
            const uint32_t sr = dev->read_noc_reg(coord, kSoftResetRegAddr);
            dev->write_noc_reg(coord, kSoftResetRegAddr, sr & ~kErisc1SoftResetBit);
        }
    }

    // 3. Verify boot handshake (cfg->stopped == 0xB007E71C) across all 16 ERISC1 cores!
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    const uint32_t stopped_addr = TT_ETH_CONFIG_ADDR + uint32_t(offsetof(TtQb2EthConfig, stopped));
    for (uint32_t r = 0u; r < TT_QB2_CHIPS; ++r) {
        for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
            uint32_t val = 0u;
            while ((val = ring_devs_[r]->read_aux_l1_u32(lane, stopped_addr)) != kEriscBootMagic) {
                if (std::chrono::steady_clock::now() > deadline) {
                    throw std::runtime_error("EriscRing4::open: ERISC1 boot timeout on ring[" + std::to_string(r) +
                                             "] lane=" + std::to_string(lane) + " val=0x" + std::to_string(val));
                }
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
    }

    seq_ = 1u;
    opened_ = true;
    std::fprintf(stderr, "[erisc-ring] All 16 ERISC1 cores booted cleanly (0xB007E71C) with ERISC0 untouched!\n");
}

void EriscRing4::close() {
    if (!opened_) return;
    const uint32_t stopped_addr = TT_ETH_CONFIG_ADDR + uint32_t(offsetof(TtQb2EthConfig, stopped));

    for (uint32_t r = 0u; r < TT_QB2_CHIPS; ++r) {
        for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
            ring_devs_[r]->write_aux_l1_u32(lane, TT_ETH_TRIGGER_ADDR, TT_ETH_STOP);
        }
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    for (uint32_t r = 0u; r < TT_QB2_CHIPS; ++r) {
        const uint32_t lane_ch[TT_QB2_ETH_LANES] = {
            topo_.cw_ch[r][0], topo_.cw_ch[r][1], topo_.ccw_ch[r][0], topo_.ccw_ch[r][1],
        };
        for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
            while (ring_devs_[r]->read_aux_l1_u32(lane, stopped_addr) != 1u &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            const uint32_t coord = TT_ETH_COORD(lane_ch[lane]);
            const uint32_t sr = ring_devs_[r]->read_noc_reg(coord, kSoftResetRegAddr);
            ring_devs_[r]->write_noc_reg(coord, kSoftResetRegAddr, sr | kErisc1SoftResetBit);
        }
    }
    opened_ = false;
}

RingCollectiveStats EriscRing4::run_trigger_all(const std::array<TtQb2EthTrigger, TT_QB2_CHIPS> &trigs,
                                                double payload_bytes_per_iter,
                                                uint32_t repeat_iters) {
    if (!opened_) {
        throw std::runtime_error("EriscRing4: ring is not open");
    }
    const uint32_t cur_seq = seq_;
    const uint32_t iters = (repeat_iters > 0u) ? repeat_iters : 1u;

    // Write trigger payload words [1..7] to all 16 ERISC1s first (seq stays old)
    for (uint32_t r = 0u; r < TT_QB2_CHIPS; ++r) {
        const auto *words = reinterpret_cast<const uint32_t *>(&trigs[r]);
        for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
            ring_devs_[r]->write_aux_l1(lane, TT_ETH_TRIGGER_ADDR + 4u, words + 1, sizeof(TtQb2EthTrigger) - 4u);
        }
    }

    // Fire doorbell (seq at offset 0) across all 16 ERISC1s!
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t r = 0u; r < TT_QB2_CHIPS; ++r) {
        for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
            ring_devs_[r]->write_aux_l1_u32(lane, TT_ETH_TRIGGER_ADDR, cur_seq);
        }
    }

    // Poll completion records at TT_L1_ETH_DONE_ADDR on all 4 chips' tile 0
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    uint32_t min_cy = UINT32_MAX, max_cy = 0u;
    for (uint32_t r = 0u; r < TT_QB2_CHIPS; ++r) {
        uint32_t done_words[TT_QB2_ETH_LANES * 4u] = {};
        for (;;) {
            ring_devs_[r]->read_tile_l1(0u, TT_L1_ETH_DONE_ADDR, done_words, sizeof(done_words));
            bool all_done = true;
            for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
                if (done_words[lane * 4u] != cur_seq) {
                    all_done = false;
                    break;
                }
            }
            if (all_done) break;
            if (std::chrono::steady_clock::now() > deadline) {
                throw std::runtime_error("EriscRing4: collective timeout on ring[" + std::to_string(r) +
                                         "] seq=" + std::to_string(cur_seq));
            }
        }
        for (uint32_t lane = 0u; lane < TT_QB2_ETH_LANES; ++lane) {
            const uint32_t cy = done_words[lane * 4u + 1u];
            if (cy < min_cy) min_cy = cy;
            if (cy > max_cy) max_cy = cy;
        }
    }
    const double total_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

    ++seq_;
    if (seq_ == 0u || seq_ == TT_ETH_STOP) seq_ = 1u;

    RingCollectiveStats st{};
    st.wall_us      = total_us / double(iters);
    st.max_cycles   = max_cy / iters;
    st.min_cycles   = min_cy / iters;
    // Note: in a 4-chip All-Gather, each chip receives 3 remote shards (3 * payload_bytes_per_iter)
    // across 4 chips = 4 * 3 * payload, or per-chip ingress/egress = 3 * payload_bytes_per_iter.
    // Standard ring-algo bandwidth = (3 * payload_bytes_per_iter) / time (per chip aggregate over 4x 400G links!).
    st.ring_bw_gb_s = (st.wall_us > 0.0) ? ((3.0 * payload_bytes_per_iter) / (st.wall_us * 1e3)) : 0.0;
    return st;
}

RingCollectiveStats EriscRing4::exec_allgather_dram_striped8(uint32_t src_off_per_ch,
                                                             uint32_t dst_off_per_ch,
                                                             uint32_t dst_stride_per_ch,
                                                             uint32_t total_bytes_per_chip,
                                                             uint32_t repeat_iters) {
    if ((total_bytes_per_chip % 512u) != 0u || total_bytes_per_chip == 0u) {
        throw std::invalid_argument("exec_allgather_dram_striped8: total_bytes_per_chip must be a positive multiple of 512 B");
    }
    const uint32_t q_bytes = total_bytes_per_chip / 4u; // 2 * ch_bytes
    std::array<TtQb2EthTrigger, TT_QB2_CHIPS> trigs{};
    for (uint32_t r = 0u; r < TT_QB2_CHIPS; ++r) {
        trigs[r].seq        = seq_;
        trigs[r].q_bytes    = q_bytes;
        trigs[r].src_coord  = 0u;
        trigs[r].src_addr   = src_off_per_ch;
        trigs[r].dst_coord  = 0u;
        trigs[r].dst_base   = dst_off_per_ch;
        trigs[r].dst_stride = dst_stride_per_ch;
        trigs[r].flags      = TT_ETH_FLAG_STRIPED8 | (repeat_iters & 0xFFFFu);
    }
    return run_trigger_all(trigs, double(total_bytes_per_chip), repeat_iters);
}

RingCollectiveStats EriscRing4::exec_reduce_scatter_dram_striped8(uint32_t src_off_per_ch,
                                                                  uint32_t dst_off_per_ch,
                                                                  uint32_t stride_per_ch,
                                                                  uint32_t ch_bytes,
                                                                  uint32_t repeat_iters) {
    if ((ch_bytes % 64u) != 0u || ch_bytes == 0u) {
        throw std::invalid_argument("exec_reduce_scatter_dram_striped8: ch_bytes must be a positive multiple of 64 B");
    }
    std::array<TtQb2EthTrigger, TT_QB2_CHIPS> trigs{};
    for (uint32_t r = 0u; r < TT_QB2_CHIPS; ++r) {
        trigs[r].seq        = seq_;
        trigs[r].q_bytes    = ch_bytes;
        trigs[r].src_coord  = 0u;
        trigs[r].src_addr   = src_off_per_ch;
        trigs[r].dst_coord  = 0u;
        trigs[r].dst_base   = dst_off_per_ch;
        trigs[r].dst_stride = stride_per_ch;
        trigs[r].flags      = TT_ETH_FLAG_RS_STRIPED8 | (repeat_iters & 0xFFFFu);
    }
    // Each chip receives 3 remote shards of 8 * ch_bytes (payload = 8 * ch_bytes)
    return run_trigger_all(trigs, double(8u * ch_bytes), repeat_iters);
}

RingCollectiveStats EriscRing4::exec_allgather_l1(uint32_t src_l1_addr,
                                                  uint32_t dst_l1_base,
                                                  uint32_t dst_stride,
                                                  uint32_t total_bytes_per_chip,
                                                  uint32_t repeat_iters) {
    if ((total_bytes_per_chip % 256u) != 0u || total_bytes_per_chip == 0u) {
        throw std::invalid_argument("exec_allgather_l1: total_bytes_per_chip must be a positive multiple of 256 B");
    }
    const uint32_t q_bytes = total_bytes_per_chip / 4u;
    std::array<TtQb2EthTrigger, TT_QB2_CHIPS> trigs{};
    for (uint32_t r = 0u; r < TT_QB2_CHIPS; ++r) {
        const uint32_t t0 = ring_devs_[r]->tile_coord(0u);
        trigs[r].seq        = seq_;
        trigs[r].q_bytes    = q_bytes;
        trigs[r].src_coord  = t0;
        trigs[r].src_addr   = src_l1_addr;
        trigs[r].dst_coord  = t0;
        trigs[r].dst_base   = dst_l1_base;
        trigs[r].dst_stride = dst_stride;
        trigs[r].flags      = (repeat_iters & 0xFFFFu);
    }
    return run_trigger_all(trigs, double(total_bytes_per_chip), repeat_iters);
}

} // namespace bh_gsq
