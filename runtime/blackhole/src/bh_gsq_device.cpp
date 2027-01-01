#include <atomic>
// SPDX-License-Identifier: Apache-2.0
#include "bh_gsq_device.h"
#include "bh_gsq_quant.h"
#include "mmio_fence.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#include "ioctl.h"
#pragma GCC diagnostic pop

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace bh_gsq {

namespace {
constexpr uint64_t kBar0TlbCfg = 0x1FC00000ull;
constexpr uint64_t kWindowBytes = 2ull << 20;
constexpr uint64_t kRegWindowBase = 0xFFA00000ull;
constexpr uint32_t kRegWindow = 200u; // < 201 (201 is KMD kernel_tlb)
constexpr uint32_t kBar4FirstTlb = 202u;
constexpr uint64_t kBar4WindowBytes = 4ull << 30;
constexpr uint32_t kSoftResetAddr = 0xFFB121B0u;
constexpr uint32_t kAllRiscvReset = 0x47800u;
constexpr uint32_t kBriscRelease = 0x47000u;
constexpr uint32_t kDramX[8] = {17u, 17u, 17u, 17u, 18u, 18u, 18u, 18u};
constexpr uint32_t kDramY[8] = {12u, 15u, 18u, 21u, 12u, 15u, 18u, 21u};
} // namespace

namespace {
std::string hex32(uint32_t v) {
    char b[16];
    std::snprintf(b, sizeof(b), "%08x", v);
    return std::string(b);
}
} // namespace

struct BlackholeDevice::Impl {
    uint32_t fast_seq = 0u;
    uint8_t *dma_buf = nullptr;
    uint64_t dma_noc_addr = 0ull;
    size_t dma_size = 0u;
    std::array<uint64_t, BH_DRAM_CHANNELS> dram_off{};
    std::array<uint32_t, BH_MAX_EXT_RUNS> run_k{};
    std::array<uint8_t, BH_MAX_EXT_RUNS> run_ksplit{};
    std::array<uint64_t, BH_MAX_EXT_RUNS> run_ksplit_sig{};
    uint64_t dense_dram_limit = BH_DRAM_CHANNEL_BYTES;
    uint32_t mcast_rect_count = 0u;
    std::vector<uint8_t> pf_dl_cache_buf;
    std::vector<uint16_t> pf_stream_in_buf;
    std::vector<uint16_t> pf_stream_in_buf1;

    int fd = -1;
    uint8_t *map0 = nullptr;
    size_t size0 = 0;
    uint8_t *map4 = nullptr;
    size_t size4 = 0;

    void bar0_wr32(uint64_t off, uint32_t v) {
        *reinterpret_cast<volatile uint32_t *>(map0 + off) = v;
        fence_after_mmio_write();
    }
    uint32_t bar0_rd32(uint64_t off) {
        fence_before_mmio_read();
        uint32_t v = *reinterpret_cast<volatile uint32_t *>(map0 + off);
        fence_after_mmio_read();
        return v;
    }

    void tlb2m(uint32_t window, uint32_t coord, uint64_t local) {
        if (window >= 201u) {
            throw std::logic_error("Refusing BAR0 2 MiB TLB >= 201 (KMD kernel_tlb)");
        }
        const uint64_t cfg = kBar0TlbCfg + uint64_t(window) * 12u;
        const uint64_t bits = local >> 21;
        bar0_wr32(cfg + 0u, uint32_t(bits));
        bar0_wr32(cfg + 4u, uint32_t(bits >> 32) | (coord << 11));
        bar0_wr32(cfg + 8u, 0u);
    }

    void tlb4g(uint32_t window, uint32_t coord) {
        const uint64_t cfg = kBar0TlbCfg + uint64_t(kBar4FirstTlb + window) * 12u;
        bar0_wr32(cfg + 0u, 0u);
        bar0_wr32(cfg + 4u, coord);
        bar0_wr32(cfg + 8u, 0u);
    }

    void write_reg(uint32_t coord, uint32_t addr, uint32_t v) {
        tlb2m(kRegWindow, coord, kRegWindowBase);
        const uint64_t off = uint64_t(kRegWindow) * kWindowBytes + (addr - kRegWindowBase);
        bar0_wr32(off, v);
        (void)bar0_rd32(off);
    }

    uint32_t read_reg(uint32_t coord, uint32_t addr) {
        tlb2m(kRegWindow, coord, kRegWindowBase);
        const uint64_t off = uint64_t(kRegWindow) * kWindowBytes + (addr - kRegWindowBase);
        return bar0_rd32(off);
    }

    void write_l1(size_t tile, uint32_t addr, const void *src, size_t bytes) {
        std::memcpy(map0 + uint64_t(tile) * kWindowBytes + addr, src, bytes);
        fence_after_mmio_write();
    }

    void read_l1(size_t tile, uint32_t addr, void *dst, size_t bytes) {
        fence_before_mmio_read();
        std::memcpy(dst, map0 + uint64_t(tile) * kWindowBytes + addr, bytes);
        fence_after_mmio_read();
    }

    uint32_t read_l1_u32(size_t tile, uint32_t addr) {
        return bar0_rd32(uint64_t(tile) * kWindowBytes + addr);
    }

    void write_l1_u32(size_t tile, uint32_t addr, uint32_t v) {
        bar0_wr32(uint64_t(tile) * kWindowBytes + addr, v);
    }
};

BlackholeDevice::BlackholeDevice(uint32_t device_id) : id_(device_id), impl_(std::make_unique<Impl>()) {
    const std::string path = "/dev/tenstorrent/" + std::to_string(device_id);
    impl_->fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (impl_->fd < 0) {
        throw std::runtime_error("Cannot open " + path);
    }

    tenstorrent_get_device_info info{};
    info.in.output_size_bytes = sizeof(info.out);
    if (::ioctl(impl_->fd, TENSTORRENT_IOCTL_GET_DEVICE_INFO, &info) != 0 || info.out.device_id != 0xb140) {
        throw std::runtime_error("Device " + path + " is not Blackhole (0xb140)");
    }

    tenstorrent_power_state pwr{};
    pwr.argsz = sizeof(pwr);
    pwr.validity = TT_POWER_VALIDITY(4, 0);
    // Keep L2CPU (SiFive X280) clock-gated by default (-3 W/chip = -12 W across QB2) until opted in via MODUQB2_L2CPU_ENABLE=1.
    const char *en_l2 = std::getenv("MODUQB2_L2CPU_ENABLE");
    const uint32_t l2_flag = (en_l2 && en_l2[0] == '1') ? TT_POWER_FLAG_L2CPU_ENABLE : 0u;
    pwr.power_flags = TT_POWER_FLAG_MAX_AI_CLK | TT_POWER_FLAG_MRISC_PHY_WAKEUP | TT_POWER_FLAG_TENSIX_ENABLE | l2_flag;
    if (::ioctl(impl_->fd, TENSTORRENT_IOCTL_SET_POWER_STATE, &pwr) != 0) {
        throw std::runtime_error("TENSTORRENT_IOCTL_SET_POWER_STATE failed");
    }

    constexpr uint32_t mapping_count = 8;
    alignas(tenstorrent_mapping) unsigned char storage[sizeof(tenstorrent_query_mappings_in) +
                                                       mapping_count * sizeof(tenstorrent_mapping)] = {};
    auto *query = reinterpret_cast<tenstorrent_query_mappings *>(storage);
    auto *maps = reinterpret_cast<tenstorrent_mapping *>(storage + sizeof(tenstorrent_query_mappings_in));
    query->in.output_mapping_count = mapping_count;
    if (::ioctl(impl_->fd, TENSTORRENT_IOCTL_QUERY_MAPPINGS, query) != 0) {
        throw std::runtime_error("TENSTORRENT_IOCTL_QUERY_MAPPINGS failed");
    }
    for (uint32_t i = 0; i < mapping_count; ++i) {
        if (maps[i].mapping_id == TENSTORRENT_MAPPING_RESOURCE0_UC) {
            void *m = ::mmap(nullptr, maps[i].mapping_size, PROT_READ | PROT_WRITE, MAP_SHARED, impl_->fd,
                             off_t(maps[i].mapping_base));
            if (m != MAP_FAILED) {
                impl_->map0 = static_cast<uint8_t *>(m);
                impl_->size0 = maps[i].mapping_size;
            }
        } else if (maps[i].mapping_id == TENSTORRENT_MAPPING_RESOURCE2_WC) {
            void *m = ::mmap(nullptr, maps[i].mapping_size, PROT_READ | PROT_WRITE, MAP_SHARED, impl_->fd,
                             off_t(maps[i].mapping_base));
            if (m != MAP_FAILED) {
                impl_->map4 = static_cast<uint8_t *>(m);
                impl_->size4 = maps[i].mapping_size;
            }
        }
    }
    if (!impl_->map0 || !impl_->map4 || impl_->size4 < BH_DRAM_CHANNELS * kBar4WindowBytes) {
        throw std::runtime_error("Missing BAR0/BAR4 mappings on " + path);
    }

    // Configure 8 x 4 GiB BAR4 TLBs for the 8 GDDR6 channels
    for (uint32_t c = 0u; c < BH_DRAM_CHANNELS; ++c) {
        impl_->tlb4g(c, kDramX[c] | (kDramY[c] << 6));
    }

    // Discover usable Tensix tiles via coordinate translation + harvesting registers on (1, 2)
    const uint32_t probe = 1u | (2u << 6);
    auto reg = [&](uint32_t off) { return impl_->read_reg(probe, 0xFFB20000u + off); };
    if (!(reg(0x100u) & (1u << 14))) {
        throw std::runtime_error("NoC coordinate translation disabled on chip " + std::to_string(device_id));
    }
    const uint32_t harvested = reg(0x108u);
    const uint32_t rows_off = reg(0x110u);
    auto translated_x = [&](uint32_t x) { return (reg(0x118u + (x / 6u) * 4u) >> ((x % 6u) * 5u)) & 31u; };

    for (uint32_t y = 2u; y <= 11u; ++y) {
        for (uint32_t x : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 10u, 11u, 12u, 13u, 14u, 15u, 16u}) {
            const uint32_t phys = translated_x(x);
            const bool skip = phys < 1u || phys > 16u || phys == 8u || phys == 9u ||
                              (harvested & (1u << phys)) || (rows_off & (1u << y));
            if (!skip) {
                const uint32_t coord = x | (y << 6);
                const size_t tidx = coords_.size();
                coords_.push_back(coord);
                impl_->tlb2m(uint32_t(tidx), coord, 0ull);
                const uint32_t ch = uint32_t(tidx % BH_DRAM_CHANNELS);
                dram_coords_.push_back(kDramX[ch] | (kDramY[ch] << 6));
            }
        }
    }
    if (coords_.empty()) {
        throw std::runtime_error("No usable Tensix tiles discovered");
    }
    // Allocate 1 MiB physically contiguous pinned host DMA buffer for zero-MMIO fast inference I/O
    tenstorrent_allocate_dma_buf dma{};
    dma.in.requested_size = BH_DMA_TOTAL_BYTES;
    dma.in.buf_index = 0;
    dma.in.flags = TENSTORRENT_ALLOCATE_DMA_BUF_NOC_DMA;
    if (::ioctl(impl_->fd, TENSTORRENT_IOCTL_ALLOCATE_DMA_BUF, &dma) == 0) {
        void *p = ::mmap(nullptr, dma.out.size, PROT_READ | PROT_WRITE, MAP_SHARED, impl_->fd,
                         off_t(dma.out.mapping_offset));
        if (p != MAP_FAILED) {
            impl_->dma_buf = static_cast<uint8_t *>(p);
            impl_->dma_size = dma.out.size;
            impl_->dma_noc_addr = dma.out.noc_address ? dma.out.noc_address : dma.out.physical_address;
            std::memset(impl_->dma_buf, 0, impl_->dma_size);
            std::fprintf(stderr, "  [PCIe DMA] chip=%u mapped %u KiB host DMA buffer (noc_addr=0x%llx phys=0x%llx)\n",
                        id_, dma.out.size / 1024u, (unsigned long long)dma.out.noc_address,
                        (unsigned long long)dma.out.physical_address);
        }
    } else {
        std::fprintf(stderr, "  [WARN] chip=%u ALLOCATE_DMA_BUF failed (%s), falling back to BAR0 MMIO\n",
                     id_, std::strerror(errno));
    }
}

BlackholeDevice::~BlackholeDevice() {
    if (impl_) {
        if (impl_->dma_buf) ::munmap(impl_->dma_buf, impl_->dma_size);
        if (impl_->map0) ::munmap(impl_->map0, impl_->size0);
        if (impl_->map4) ::munmap(impl_->map4, impl_->size4);
        if (impl_->fd >= 0) ::close(impl_->fd);
    }
}

void BlackholeDevice::write_dram(uint32_t channel, uint64_t offset, const void *src, size_t bytes) {
    if (channel >= BH_DRAM_CHANNELS || offset + bytes > BH_DRAM_CHANNEL_BYTES) {
        throw std::runtime_error("DRAM write out of bounds");
    }
    std::memcpy(impl_->map4 + uint64_t(channel) * kBar4WindowBytes + offset, src, bytes);
    fence_after_mmio_write();
}

void BlackholeDevice::read_dram(uint32_t channel, uint64_t offset, void *dst, size_t bytes) {
    if (channel >= BH_DRAM_CHANNELS || offset + bytes > BH_DRAM_CHANNEL_BYTES) {
        throw std::runtime_error("DRAM read out of bounds");
    }
    fence_before_mmio_read();
    std::memcpy(dst, impl_->map4 + uint64_t(channel) * kBar4WindowBytes + offset, bytes);
    fence_after_mmio_read();
}

void BlackholeDevice::write_tile_l1(size_t tile_idx, uint32_t l1_addr, const void *src, size_t bytes) {
    impl_->write_l1(tile_idx, l1_addr, src, bytes);
}

void BlackholeDevice::read_tile_l1(size_t tile_idx, uint32_t l1_addr, void *dst, size_t bytes) {
    impl_->read_l1(tile_idx, l1_addr, dst, bytes);
}

void BlackholeDevice::map_aux_tlb(uint32_t slot, uint32_t noc_coord, uint64_t local_addr) {
    if (slot >= 9u) {
        throw std::runtime_error("map_aux_tlb slot out of range (0..8)");
    }
    impl_->tlb2m(190u + slot, noc_coord, local_addr);
}

void BlackholeDevice::write_aux_l1(uint32_t slot, uint32_t l1_addr, const void *src, size_t bytes) {
    if (slot >= 9u) {
        throw std::runtime_error("write_aux_l1 slot out of range");
    }
    impl_->write_l1(190u + slot, l1_addr, src, bytes);
}

void BlackholeDevice::read_aux_l1(uint32_t slot, uint32_t l1_addr, void *dst, size_t bytes) {
    if (slot >= 9u) {
        throw std::runtime_error("read_aux_l1 slot out of range");
    }
    impl_->read_l1(190u + slot, l1_addr, dst, bytes);
}

void BlackholeDevice::write_aux_l1_u32(uint32_t slot, uint32_t l1_addr, uint32_t val) {
    if (slot >= 9u) {
        throw std::runtime_error("write_aux_l1_u32 slot out of range");
    }
    impl_->write_l1_u32(190u + slot, l1_addr, val);
}

uint32_t BlackholeDevice::read_aux_l1_u32(uint32_t slot, uint32_t l1_addr) {
    if (slot >= 9u) {
        throw std::runtime_error("read_aux_l1_u32 slot out of range");
    }
    return impl_->read_l1_u32(190u + slot, l1_addr);
}

void BlackholeDevice::write_noc_reg(uint32_t noc_coord, uint32_t reg_addr, uint32_t val) {
    impl_->write_reg(noc_coord, reg_addr, val);
}

uint32_t BlackholeDevice::read_noc_reg(uint32_t noc_coord, uint32_t reg_addr) {
    return impl_->read_reg(noc_coord, reg_addr);
}

void BlackholeDevice::set_l2cpu_power(bool enable) {
    tenstorrent_power_state pwr{};
    pwr.argsz = sizeof(pwr);
    pwr.validity = TT_POWER_VALIDITY(4, 0);
    pwr.power_flags = TT_POWER_FLAG_MAX_AI_CLK | TT_POWER_FLAG_MRISC_PHY_WAKEUP | TT_POWER_FLAG_TENSIX_ENABLE |
                      (enable ? TT_POWER_FLAG_L2CPU_ENABLE : 0u);
    if (::ioctl(impl_->fd, TENSTORRENT_IOCTL_SET_POWER_STATE, &pwr) != 0) {
        throw std::runtime_error("TENSTORRENT_IOCTL_SET_POWER_STATE(L2CPU) failed");
    }
}

uint64_t BlackholeDevice::exec_m5_cycle_probe(uint32_t mode) {
    const uint32_t seq = ++impl_->fast_seq;
    impl_->write_l1_u32(0u, BH_ERROR_ADDR, 0u);
    impl_->write_l1_u32(0u, BH_CMD_ADDR, BH_CMD_M5_CYCLE_PROBE);
    impl_->write_l1_u32(0u, BH_ARG0_ADDR, mode);
    impl_->write_l1_u32(0u, BH_ARG1_ADDR, 0u);
    impl_->write_l1_u32(0u, BH_GO_ADDR, seq);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (impl_->read_l1_u32(0u, BH_SENTINEL_ADDR) != seq) {
        if (std::chrono::steady_clock::now() > deadline) {
            throw std::runtime_error("exec_m5_cycle_probe timeout mode=" + std::to_string(mode));
        }
    }
    const uint32_t lo = impl_->read_l1_u32(0u, BH_CYCLES_LO_ADDR);
    const uint32_t hi = impl_->read_l1_u32(0u, BH_CYCLES_HI_ADDR);
    return (uint64_t(hi) << 32) | uint64_t(lo);
}

void BlackholeDevice::load_firmware(const uint8_t *fw_bytes, size_t fw_size) {
    for (size_t t = 0; t < coords_.size(); ++t) {
        impl_->write_reg(coords_[t], kSoftResetAddr, kAllRiscvReset);
    }
    for (size_t t = 0; t < coords_.size(); ++t) {
        uint8_t arc_save[BH_L1_ARC_SCRATCH_SIZE];
        read_tile_l1(t, BH_L1_ARC_SCRATCH_ADDR, arc_save, sizeof(arc_save));
        write_tile_l1(t, BH_FW_BASE, fw_bytes, fw_size);
        write_tile_l1(t, BH_L1_ARC_SCRATCH_ADDR, arc_save, sizeof(arc_save));

        impl_->write_l1_u32(t, BH_SENTINEL_ADDR, 0u);
        impl_->write_l1_u32(t, BH_GO_ADDR, 0u);
        impl_->write_l1_u32(t, BH_ERROR_ADDR, 0u);
        impl_->write_l1_u32(t, BH_WAYPOINT_ADDR, 0u);
        impl_->write_l1_u32(t, BH_ARG1_ADDR, 0u);
        impl_->write_l1_u32(t, BH_TILE_INDEX_ADDR, uint32_t(t));
        impl_->write_l1_u32(t, BH_TILE_COUNT_ADDR, uint32_t(coords_.size()));
        impl_->write_l1_u32(t, BH_OWN_DRAM_COORD_ADDR, dram_coords_[t]);
        impl_->write_l1_u32(t, BH_TILE0_COORD_ADDR, coords_[0]);
        impl_->write_l1_u32(t, BH_NOC1_COORD_ADDR, 0u);
        impl_->write_l1_u32(t, BH_TILE0_NOC1_COORD_ADDR, 0u);
        impl_->write_l1_u32(t, BH_SLAVE_RUN_ADDR, 0u);
        impl_->write_l1_u32(t, BH_SLAVE_DELTA_ADDR, 0u);
        impl_->write_l1_u32(t, BH_SLAVE_SEQ_ADDR, 0u);
        impl_->write_l1_u32(t, BH_MOE_SYNC_ADDR + 0u, 0u);
        impl_->write_l1_u32(t, BH_MOE_SYNC_ADDR + 4u, 0u);
        impl_->write_l1_u32(t, BH_MCAST_COUNT_ADDR, 0u);
        for (uint32_t mr = 0u; mr < BH_MCAST_MAX_RECTS; ++mr) {
            impl_->write_l1_u32(t, BH_MCAST_RECTS_ADDR + mr * 4u, 0u);
        }
        write_tile_l1(t, BH_TILE_COORDS_ADDR, coords_.data(), coords_.size() * sizeof(uint32_t));
    }
    {
        std::array<uint32_t, BH_MAX_TILES * 4u> zeros{};
        write_tile_l1(0, BH_DONE_SLOTS_ADDR, zeros.data(), zeros.size() * sizeof(uint32_t));
    }
    impl_->fast_seq = 0u;
    for (size_t t = 0; t < coords_.size(); ++t) {
        impl_->write_reg(coords_[t], kSoftResetAddr, kBriscRelease);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    std::vector<uint32_t> hw_noc_coords(coords_.size(), 0u);
    for (size_t t = 0; t < coords_.size(); ++t) {
        while (impl_->read_l1_u32(t, BH_SENTINEL_ADDR) != BH_SENTINEL_READY) {
            uint32_t err = impl_->read_l1_u32(t, BH_ERROR_ADDR);
            if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                uint32_t wp = impl_->read_l1_u32(t, BH_WAYPOINT_ADDR);
                uint32_t a1 = impl_->read_l1_u32(t, BH_ARG1_ADDR);
                throw std::runtime_error("Firmware boot fail/timeout on tile " + std::to_string(t) +
                                         " err=0x" + hex32(err) + " wp=0x" + hex32(wp) + " arg1=0x" + hex32(a1));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        hw_noc_coords[t] = impl_->read_l1_u32(t, BH_WAYPOINT_ADDR);
    }
    uint32_t ncrisc_up = 0u;
    for (size_t t = 0; t < coords_.size(); ++t) {
        ncrisc_up += (impl_->read_l1_u32(t, BH_NCRISC_STATUS_ADDR) != 0u) ? 1u : 0u;
    }

    // Build exact Blackhole hardware 2D NoC0 multicast rectangles from verified hw_noc_coords[].
    // Enabled only when hw_noc_coords forms an exact Cartesian grid covered by <= BH_MCAST_MAX_RECTS rectangles.
    std::vector<uint32_t> mcast_rects;
    const char *mcast_dis = std::getenv("BH_MCAST_DISABLE");
    if (!(mcast_dis && mcast_dis[0] == '1')) {
        std::vector<uint32_t> xs, ys;
        for (uint32_t c : hw_noc_coords) {
            xs.push_back(c & 63u);
            ys.push_back((c >> 6) & 63u);
        }
        std::sort(xs.begin(), xs.end());
        xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
        std::sort(ys.begin(), ys.end());
        ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
        if (xs.size() * ys.size() == hw_noc_coords.size() && !xs.empty() && !ys.empty()) {
            std::vector<uint32_t> expected_grid;
            expected_grid.reserve(hw_noc_coords.size());
            for (uint32_t y : ys) {
                for (uint32_t x : xs) {
                    expected_grid.push_back(x | (y << 6));
                }
            }
            std::vector<uint32_t> actual_sorted = hw_noc_coords;
            std::sort(expected_grid.begin(), expected_grid.end());
            std::sort(actual_sorted.begin(), actual_sorted.end());
            if (expected_grid == actual_sorted) {
                auto make_runs = [](const std::vector<uint32_t> &vals) {
                    std::vector<std::pair<uint32_t, uint32_t>> runs;
                    uint32_t a = vals[0], b = vals[0];
                    for (size_t i = 1; i < vals.size(); ++i) {
                        if (vals[i] == b + 1u) {
                            b = vals[i];
                        } else {
                            runs.emplace_back(a, b);
                            a = b = vals[i];
                        }
                    }
                    runs.emplace_back(a, b);
                    return runs;
                };
                const auto col_runs = make_runs(xs);
                const auto row_runs = make_runs(ys);
                if (col_runs.size() * row_runs.size() <= BH_MCAST_MAX_RECTS) {
                    for (const auto &[y0, y1] : row_runs) {
                        for (const auto &[x0, x1] : col_runs) {
                            if (x0 == x1 && y0 == y1 && (x0 | (y0 << 6)) == hw_noc_coords[0]) {
                                continue;
                            }
                            mcast_rects.push_back(x1 | (y1 << 6) | (x0 << 12) | (y0 << 18));
                        }
                    }
                }
            }
        }
    }
    impl_->mcast_rect_count = uint32_t(mcast_rects.size());
    uint32_t tile0_noc1 = impl_->read_l1_u32(0, BH_NOC1_COORD_ADDR);
    const char *dual_noc_env = std::getenv("BH_DUAL_NOC_GATHER");
    if (dual_noc_env && dual_noc_env[0] == '0') {
        tile0_noc1 = 0u;
    }
    std::fprintf(stderr,
                 "  [NoC coords] tlb_c0=0x%03x hw_noc_c0=0x%03x noc1_c0=0x%03x | tlb_c1=0x%03x hw_noc_c1=0x%03x | ncrisc=%u/%zu | mcast=%u rects | dual_noc=%u\n",
                 coords_[0], hw_noc_coords[0], tile0_noc1, coords_[1], hw_noc_coords[1], ncrisc_up, coords_.size(),
                 impl_->mcast_rect_count, tile0_noc1 != 0u ? 1u : 0u);
    for (size_t t = 0; t < coords_.size(); ++t) {
        impl_->write_l1_u32(t, BH_TILE0_COORD_ADDR, hw_noc_coords[0]);
        impl_->write_l1_u32(t, BH_TILE0_NOC1_COORD_ADDR, tile0_noc1);
        impl_->write_l1_u32(t, BH_MCAST_COUNT_ADDR, impl_->mcast_rect_count);
        for (uint32_t mr = 0u; mr < impl_->mcast_rect_count; ++mr) {
            impl_->write_l1_u32(t, BH_MCAST_RECTS_ADDR + mr * 4u, mcast_rects[mr]);
        }
        write_tile_l1(t, BH_TILE_COORDS_ADDR, hw_noc_coords.data(), hw_noc_coords.size() * sizeof(uint32_t));
    }
    constexpr uint32_t kPcieTileCoord = 19u | (24u << 6);
    uint32_t dram_ch_coords[BH_DRAM_CHANNELS];
    for (uint32_t c = 0u; c < BH_DRAM_CHANNELS; ++c) {
        dram_ch_coords[c] = kDramX[c] | (kDramY[c] << 6);
    }
    for (size_t t = 0; t < coords_.size(); ++t) {
        write_tile_l1(t, BH_DRAM_COORDS_ADDR, dram_ch_coords, sizeof(dram_ch_coords));
        impl_->write_l1_u32(t, BH_HOST_PCIE_COORD_ADDR, kPcieTileCoord);
        impl_->write_l1_u32(t, BH_HOST_DMA_LO_ADDR, uint32_t(impl_->dma_noc_addr));
        impl_->write_l1_u32(t, BH_HOST_DMA_HI_ADDR, uint32_t(impl_->dma_noc_addr >> 32));
    }
    impl_->write_l1_u32(0, BH_HOST_OUT_BYTES_ADDR, 0u);
    impl_->write_l1_u32(0, BH_PF_HOST_ACK_ADDR, 0u);
    if (impl_->dma_buf) {
        std::memset(impl_->dma_buf + BH_DMA_DONE_OFFSET, 0, 64u);
    }
}

void BlackholeDevice::park() {
    for (size_t t = 0; t < coords_.size(); ++t) {
        impl_->write_reg(coords_[t], kSoftResetAddr, kAllRiscvReset);
    }
}

DeviceBenchResult BlackholeDevice::benchmark_format(uint32_t fmt, uint32_t strips_per_tile, uint32_t k, uint32_t reps) {
    const size_t n_tiles = coords_.size();
    const uint32_t sbytes = bh_strip_bytes(fmt, k);
    const uint32_t sstride = bh_strip_dram_stride(fmt, k);
    const uint32_t tile_bytes = strips_per_tile * sstride;
    const BhGsqCodebook cb = default_iq3_codebook();

    std::vector<float> w_tile(size_t(strips_per_tile) * 16u * k);
    for (size_t i = 0; i < w_tile.size(); ++i) {
        w_tile[i] = 0.05f * std::sin(float(i * 17u + 3u) * 0.013f);
    }
    std::vector<uint16_t> x_bf16(k);
    for (uint32_t i = 0; i < k; ++i) {
        x_bf16[i] = f32_to_bf16(0.5f * std::cos(float(i * 7u + 1u) * 0.019f));
    }

    std::vector<uint8_t> packed_tile;
    packed_tile.reserve(tile_bytes);
    std::vector<float> expected(size_t(strips_per_tile) * 16u, 0.0f);
    std::vector<float> expected_hw(size_t(strips_per_tile) * 16u, 0.0f);
    uint16_t iq3_pair_lut[16][64];
    build_iq3_pair_lut(cb, iq3_pair_lut);
    for (uint32_t s = 0; s < strips_per_tile; ++s) {
        const float *sw = w_tile.data() + size_t(s) * 16u * k;
        std::vector<uint8_t> sp;
        if (fmt == BH_FMT_BF16) sp = pack_strip_bf16(sw, k);
        else if (fmt == BH_FMT_BFP8) sp = pack_strip_bfp8(sw, k);
        else if (fmt == BH_FMT_BFP4) sp = pack_strip_bfp4(sw, k, true);
        else if (fmt == BH_FMT_BFP2) sp = pack_strip_bfp2(sw, k, true);
        else if (fmt == BH_FMT_TQ1_75) sp = pack_strip_tq1_75(sw, k, false);
        else sp = pack_strip_iq3(sw, k, cb);
        matvec_strip_proxy(sp.data(), fmt, k, x_bf16.data(), expected.data() + size_t(s) * 16u, &cb, false);
        matvec_strip_proxy(sp.data(), fmt, k, x_bf16.data(), expected_hw.data() + size_t(s) * 16u, &cb, true);
        packed_tile.insert(packed_tile.end(), sp.begin(), sp.end());
        if (sstride > sbytes) {
            packed_tile.insert(packed_tile.end(), sstride - sbytes, 0u);
        }
    }

    std::array<uint64_t, BH_DRAM_CHANNELS> ch_off{};
    std::vector<uint64_t> tile_dram_off(n_tiles, 0u);
    for (size_t t = 0; t < n_tiles; ++t) {
        uint32_t ch = uint32_t(t % BH_DRAM_CHANNELS);
        uint64_t off = (ch_off[ch] + 4095ull) & ~4095ull;
        write_dram(ch, off, packed_tile.data(), packed_tile.size());
        tile_dram_off[t] = off;
        ch_off[ch] = off + packed_tile.size();
    }

    for (size_t t = 0; t < n_tiles; ++t) {
        write_tile_l1(t, BH_INPUT_ADDR, x_bf16.data(), x_bf16.size() * 2u);
        write_tile_l1(t, BH_CODEBOOK_ADDR, &cb, sizeof(cb));
        write_tile_l1(t, BH_IQ3_LUT_ADDR, iq3_pair_lut, sizeof(iq3_pair_lut));
        BhGsqRun run{};
        run.dram_addr = uint32_t(tile_dram_off[t]);
        run.dram_coord = dram_coords_[t];
        run.k = k;
        run.strips = strips_per_tile;
        const uint32_t phases = (fmt == BH_FMT_BFP4 || fmt == BH_FMT_BFP2 || fmt == BH_FMT_TQ1_75) ? 1u : 2u;
        run.format_flags = fmt | (phases << 8);
        run.input_offset = 0u;
        run.output_offset = 0u;
        write_tile_l1(t, BH_RUN_TABLE_ADDR, &run, sizeof(run));
        impl_->write_l1_u32(t, BH_RUN_COUNT_ADDR, 1u);
    }

    const uint32_t go_val = impl_->read_l1_u32(0, BH_GO_ADDR) + 1u;
    impl_->fast_seq = std::max(impl_->fast_seq, go_val);
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t t = 0; t < n_tiles; ++t) {
        impl_->write_l1_u32(t, BH_ERROR_ADDR, 0u);
        impl_->write_l1_u32(t, BH_WAYPOINT_ADDR, 0u);
        impl_->write_l1_u32(t, BH_ARG1_ADDR, 0u);
        impl_->write_l1_u32(t, BH_CMD_ADDR, BH_CMD_BENCH_STREAM);
        impl_->write_l1_u32(t, BH_ARG0_ADDR, reps);
        impl_->write_l1_u32(t, BH_GO_ADDR, go_val);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    for (size_t t = 0; t < n_tiles; ++t) {
        while (impl_->read_l1_u32(t, BH_SENTINEL_ADDR) != go_val) {
            uint32_t err = impl_->read_l1_u32(t, BH_ERROR_ADDR);
            if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                uint32_t wp = impl_->read_l1_u32(t, BH_WAYPOINT_ADDR);
                uint32_t a1 = impl_->read_l1_u32(t, BH_ARG1_ADDR);
                throw std::runtime_error("Silicon bench fail/timeout tile " + std::to_string(t) +
                                         " err=0x" + hex32(err) + " wp=0x" + hex32(wp) + " arg1=0x" + hex32(a1));
            }
        }
    }
    const double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<float> actual(expected.size(), 0.0f);
    read_tile_l1(0, BH_OUTPUT_ADDR, actual.data(), actual.size() * sizeof(float));
    double max_diff = 0.0;
    double max_hw_diff = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        max_diff = std::max(max_diff, double(std::fabs(actual[i] - expected[i])));
        max_hw_diff = std::max(max_hw_diff, double(std::fabs(actual[i] - expected_hw[i])));
    }

    bool canary_ok = true;
    for (size_t t = 0; t < n_tiles; ++t) {
        if (impl_->read_l1_u32(t, BH_STACK_CANARY_STATUS) != 0u) {
            canary_ok = false;
        }
    }

    const double total_gb = (double(n_tiles) * double(packed_tile.size()) * double(reps)) / 1e9;
    DeviceBenchResult res{};
    res.format = fmt;
    res.tiles = uint32_t(n_tiles);
    res.strips_per_tile = strips_per_tile;
    res.k = k;
    res.reps = reps;
    res.elapsed_ms = dt_ms;
    res.dram_gb_s = total_gb / (dt_ms * 1e-3);
    res.max_abs_diff = max_diff;
    res.canary_ok = canary_ok;
    return res;
}



void BlackholeDevice::reset_dram_allocator() {
    impl_->dram_off.fill(0ull);
}

uint64_t BlackholeDevice::dram_used_bytes() const {
    uint64_t tot = 0ull;
    for (uint64_t v : impl_->dram_off) tot += v;
    return tot;
}

void BlackholeDevice::upload_iq3_lut(const BhGsqCodebook &cb) {
    uint16_t pair_lut[16][64];
    build_iq3_pair_lut(cb, pair_lut);
    for (size_t t = 0; t < coords_.size(); ++t) {
        write_tile_l1(t, BH_CODEBOOK_ADDR, &cb, sizeof(cb));
        write_tile_l1(t, BH_IQ3_LUT_ADDR, pair_lut, sizeof(pair_lut));
    }
}

void BlackholeDevice::set_dense_dram_limit(uint64_t per_channel_bytes) {
    impl_->dense_dram_limit = std::min<uint64_t>(per_channel_bytes, BH_DRAM_CHANNEL_BYTES);
}

uint64_t BlackholeDevice::max_dram_channel_off() const {
    uint64_t m = 0;
    for (auto v : impl_->dram_off) m = std::max(m, v);
    return m;
}

namespace {
bool ksplit_5t3s_enabled(size_t n_tiles, uint32_t out_rows, uint32_t k, uint32_t fmt) {
    if (n_tiles != 120u || out_rows != 1152u || k != 5120u || fmt == BH_FMT_IQ3) return false;
    const char *dis = std::getenv("BH_KSPLIT_DISABLE");
    return !(dis && dis[0] == '1');
}

bool dn_steal_enabled(size_t n_tiles, uint32_t n_embd, uint32_t fmt) {
    if (n_tiles != 120u || n_embd != 5120u || fmt == BH_FMT_IQ3) return false;
    const char *dis = std::getenv("BH_DN_STEAL_DISABLE");
    return !(dis && dis[0] == '1');
}

bool km_packed_enabled(uint32_t cur_b, uint32_t max_tile_strips, uint32_t k) {
    if (cur_b < 16u || (max_tile_strips < 3u && k < 2048u)) return false;
    const char *dis = std::getenv("BH_KM_PACKED_DISABLE");
    return !(dis && dis[0] == '1');
}

void build_ksplit_5t3s_tile(size_t t, uint32_t fmt, const uint8_t *all_strips, uint8_t *tile_buf) {
    const uint32_t g = uint32_t(t / 5u);
    const uint32_t role = uint32_t(t % 5u);
    const uint32_t sbytes = bh_strip_bytes(fmt, 5120u);
    const uint8_t *s0 = all_strips + size_t(3u * g + 0u) * sbytes;
    const uint8_t *s1 = all_strips + size_t(3u * g + 1u) * sbytes;
    const uint8_t *s2 = all_strips + size_t(3u * g + 2u) * sbytes;
    if (role == 0u) {
        slice_strip_k_range(s0, fmt, 5120u, 0u, 192u, tile_buf);
    } else if (role == 1u) {
        slice_strip_k_range(s0, fmt, 5120u, 192u, 128u, tile_buf);
        slice_strip_k_range(s1, fmt, 5120u, 0u, 64u, tile_buf + bh_strip_dram_stride(fmt, 2048u));
    } else if (role == 2u) {
        slice_strip_k_range(s1, fmt, 5120u, 64u, 192u, tile_buf);
    } else if (role == 3u) {
        slice_strip_k_range(s1, fmt, 5120u, 256u, 64u, tile_buf);
        slice_strip_k_range(s2, fmt, 5120u, 0u, 128u, tile_buf + bh_strip_dram_stride(fmt, 1024u));
    } else {
        slice_strip_k_range(s2, fmt, 5120u, 128u, 192u, tile_buf);
    }
}
} // namespace

ExpertPoolLayout BlackholeDevice::init_expert_pool(uint32_t run_gu, uint32_t run_dn, uint32_t n_ff, uint32_t n_embd,
                                                   uint32_t fmt, uint64_t pool_base_per_ch,
                                                   uint64_t pool_limit_per_ch, bool single_up, uint32_t dn_fmt_in) {
    if (run_gu >= BH_MAX_EXT_RUNS || run_dn >= BH_MAX_EXT_RUNS) {
        throw std::runtime_error("expert pool run_idx exceeds BH_MAX_EXT_RUNS");
    }
    const uint32_t eff_dn_fmt = (dn_fmt_in != 0u) ? dn_fmt_in : fmt;
    const size_t n_tiles = coords_.size();
    const uint32_t phases = (fmt == BH_FMT_BFP4 || fmt == BH_FMT_BFP2 || fmt == BH_FMT_TQ1_75) ? 1u : 2u;
    const uint32_t dn_phases = (eff_dn_fmt == BH_FMT_BFP4 || eff_dn_fmt == BH_FMT_BFP2 || eff_dn_fmt == BH_FMT_TQ1_75) ? 1u : 2u;
    const uint32_t gu_total_strips = ((single_up ? 1u : 2u) * n_ff) / 16u;
    const uint32_t dn_total_strips = n_embd / 16u;
    const uint32_t sstride_gu = bh_strip_dram_stride(fmt, n_embd);
    const uint32_t sstride_dn = bh_strip_dram_stride(eff_dn_fmt, n_ff);
    impl_->run_k[run_gu] = n_embd;
    impl_->run_k[run_dn] = n_ff;
    const bool use_ksplit_gu = !single_up && ksplit_5t3s_enabled(n_tiles, 2u * n_ff, n_embd, fmt);
    impl_->run_ksplit[run_gu] = use_ksplit_gu ? 1u : 0u;
    impl_->run_ksplit[run_dn] = 0u;
    impl_->run_ksplit_sig[run_gu] = use_ksplit_gu ? 1ull : 0ull;
    impl_->run_ksplit_sig[run_dn] = 0ull;

    ExpertPoolLayout lay{};
    lay.run_gu = run_gu;
    lay.run_dn = run_dn;
    lay.n_ff = n_ff;
    lay.n_embd = n_embd;
    lay.fmt = fmt;
    lay.dn_fmt = eff_dn_fmt;
    lay.ksplit_gu = use_ksplit_gu;
    lay.pool_base = (pool_base_per_ch + 4095ull) & ~4095ull;
    lay.gu_tile_off.resize(n_tiles);
    lay.gu_tile_strip0.resize(n_tiles);
    lay.gu_tile_strips.resize(n_tiles);
    lay.dn_tile_off.resize(n_tiles);
    lay.dn_tile_strip0.resize(n_tiles);
    lay.dn_tile_strips.resize(n_tiles);

    std::array<uint64_t, BH_DRAM_CHANNELS> ch_off{};
    // Layout gate_up across all tiles (120-tile 5T3S K-split for 1152x5120 -> 192 K-tiles/tile on ALL 120 tiles!)
    if (use_ksplit_gu) {
        const uint32_t tile_bytes_192 = bh_strip_dram_stride(fmt, 3072u);
        for (size_t t = 0; t < n_tiles; ++t) {
            const uint32_t g = uint32_t(t / 5u);
            const uint32_t role = uint32_t(t % 5u);
            const uint32_t ch = uint32_t(t % BH_DRAM_CHANNELS);
            const uint64_t off = (ch_off[ch] + 63ull) & ~63ull;
            lay.gu_tile_off[t] = uint32_t(off);
            lay.gu_tile_strip0[t] = 3u * g;
            lay.gu_tile_strips[t] = 1u;
            ch_off[ch] = off + tile_bytes_192;

            BhGsqRun run{};
            run.dram_addr = uint32_t(lay.pool_base + off);
            run.dram_coord = dram_coords_[t];
            run.strips = 1u;
            run.format_flags = fmt | (phases << 8) | BH_RUN_FLAG_KSPLIT_5T3S;
            if (role == 0u) {
                run.k = 3072u; run.input_offset = 0u; run.output_offset = (3u * g + 0u) * 16u;
            } else if (role == 1u) {
                run.k = 2048u; run.input_offset = 3072u; run.output_offset = 0u;
            } else if (role == 2u) {
                run.k = 3072u; run.input_offset = 1024u; run.output_offset = (3u * g + 1u) * 16u;
            } else if (role == 3u) {
                run.k = 1024u; run.input_offset = 4096u; run.output_offset = 0u;
            } else {
                run.k = 3072u; run.input_offset = 2048u; run.output_offset = (3u * g + 2u) * 16u;
            }
            write_tile_l1(t, BH_EXT_RUN_TABLE_ADDR + run_gu * sizeof(BhGsqRun), &run, sizeof(run));
        }
    } else {
        const uint32_t base_s = gu_total_strips / uint32_t(n_tiles);
        const uint32_t rem_s = gu_total_strips % uint32_t(n_tiles);
        uint32_t cursor = 0u;
        for (size_t t = 0; t < n_tiles; ++t) {
            const uint32_t ts = base_s + (t < rem_s ? 1u : 0u);
            const uint32_t ch = uint32_t(t % BH_DRAM_CHANNELS);
            const uint64_t off = (ch_off[ch] + 63ull) & ~63ull;
            lay.gu_tile_off[t] = uint32_t(off);
            lay.gu_tile_strip0[t] = cursor;
            lay.gu_tile_strips[t] = ts;
            ch_off[ch] = off + uint64_t(ts) * sstride_gu;

            BhGsqRun run{};
            run.dram_addr = uint32_t(lay.pool_base + off);
            run.dram_coord = dram_coords_[t];
            run.k = n_embd;
            run.strips = ts;
            run.format_flags = fmt | (phases << 8);
            run.input_offset = 0u;
            run.output_offset = cursor * 16u;
            write_tile_l1(t, BH_EXT_RUN_TABLE_ADDR + run_gu * sizeof(BhGsqRun), &run, sizeof(run));
            cursor += ts;
        }
    }
    // Layout down across all tiles
    {
        const uint32_t base_s = dn_total_strips / uint32_t(n_tiles);
        const uint32_t rem_s = dn_total_strips % uint32_t(n_tiles);
        const uint32_t dn_steal_flag = dn_steal_enabled(n_tiles, n_embd, eff_dn_fmt) ? BH_RUN_FLAG_DN_STEAL : 0u;
        uint32_t cursor = 0u;
        for (size_t t = 0; t < n_tiles; ++t) {
            const uint32_t ts = base_s + (t < rem_s ? 1u : 0u);
            const uint32_t ch = uint32_t(t % BH_DRAM_CHANNELS);
            const uint64_t off = (ch_off[ch] + 63ull) & ~63ull;
            lay.dn_tile_off[t] = uint32_t(off);
            lay.dn_tile_strip0[t] = cursor;
            lay.dn_tile_strips[t] = ts;
            ch_off[ch] = off + uint64_t(ts) * sstride_dn;

            BhGsqRun run{};
            run.dram_addr = uint32_t(lay.pool_base + off);
            run.dram_coord = dram_coords_[t];
            run.k = n_ff;
            run.strips = ts;
            run.format_flags = eff_dn_fmt | (dn_phases << 8) | dn_steal_flag;
            run.input_offset = 0u;
            run.output_offset = cursor * 16u;
            write_tile_l1(t, BH_EXT_RUN_TABLE_ADDR + run_dn * sizeof(BhGsqRun), &run, sizeof(run));
            cursor += ts;
        }
    }
    uint64_t max_ch = 0;
    for (auto v : ch_off) max_ch = std::max(max_ch, v);
    lay.slot_stride = uint32_t((max_ch + 63ull) & ~63ull);
    const uint64_t limit = std::min<uint64_t>(pool_limit_per_ch, BH_DRAM_CHANNEL_BYTES);
    const uint64_t avail = (limit > lay.pool_base) ? (limit - lay.pool_base) : 0ull;
    lay.max_slots = (lay.slot_stride > 0u) ? uint32_t(avail / lay.slot_stride) : 0u;
    if (lay.pool_base < impl_->dense_dram_limit) {
        set_dense_dram_limit(lay.pool_base);
    }
    return lay;
}

void BlackholeDevice::write_expert_slot(const ExpertPoolLayout &pool, uint32_t slot,
                                        const uint8_t *gu_strips, const uint8_t *dn_strips) {
    if (slot >= pool.max_slots) {
        throw std::runtime_error("expert slot out of range");
    }
    const size_t n_tiles = coords_.size();
    const uint64_t slot_base = pool.pool_base + uint64_t(slot) * pool.slot_stride;
    const uint32_t eff_dn_fmt = (pool.dn_fmt != 0u) ? pool.dn_fmt : pool.fmt;
    const uint32_t sbytes_gu = bh_strip_bytes(pool.fmt, pool.n_embd);
    const uint32_t sstride_gu = bh_strip_dram_stride(pool.fmt, pool.n_embd);
    const uint32_t sbytes_dn = bh_strip_bytes(eff_dn_fmt, pool.n_ff);
    const uint32_t sstride_dn = bh_strip_dram_stride(eff_dn_fmt, pool.n_ff);
    std::vector<uint8_t> ks_buf;
    if (pool.ksplit_gu) {
        ks_buf.resize(bh_strip_dram_stride(pool.fmt, 3072u));
    }
    for (size_t t = 0; t < n_tiles; ++t) {
        const uint32_t ch = uint32_t(t % BH_DRAM_CHANNELS);
        uint8_t *ch_base = impl_->map4 + uint64_t(ch) * kBar4WindowBytes + slot_base;
        if (pool.ksplit_gu) {
            build_ksplit_5t3s_tile(t, pool.fmt, gu_strips, ks_buf.data());
            std::memcpy(ch_base + pool.gu_tile_off[t], ks_buf.data(), ks_buf.size());
        } else if (pool.gu_tile_strips[t] > 0u) {
            const uint8_t *src = gu_strips + size_t(pool.gu_tile_strip0[t]) * sbytes_gu;
            uint8_t *dst = ch_base + pool.gu_tile_off[t];
            if (sstride_gu == sbytes_gu) {
                std::memcpy(dst, src, size_t(pool.gu_tile_strips[t]) * sbytes_gu);
            } else {
                for (uint32_t s = 0u; s < pool.gu_tile_strips[t]; ++s) {
                    std::memcpy(dst + size_t(s) * sstride_gu, src + size_t(s) * sbytes_gu, sbytes_gu);
                }
            }
        }
        if (pool.dn_tile_strips[t] > 0u) {
            const uint8_t *src = dn_strips + size_t(pool.dn_tile_strip0[t]) * sbytes_dn;
            uint8_t *dst = ch_base + pool.dn_tile_off[t];
            if (sstride_dn == sbytes_dn) {
                std::memcpy(dst, src, size_t(pool.dn_tile_strips[t]) * sbytes_dn);
            } else {
                for (uint32_t s = 0u; s < pool.dn_tile_strips[t]; ++s) {
                    std::memcpy(dst + size_t(s) * sstride_dn, src + size_t(s) * sbytes_dn, sbytes_dn);
                }
            }
        }
    }
    fence_after_mmio_write();
}

MatrixPoolLayout BlackholeDevice::init_matrix_pool(uint32_t run_a, uint32_t n_a, uint32_t k_a,
                                                   uint32_t run_b, uint32_t n_b, uint32_t k_b,
                                                   uint32_t fmt, uint64_t pool_base_per_ch) {
    if ((n_a % 16u) != 0u || (k_a % 64u) != 0u || (n_b % 16u) != 0u || (k_b % 64u) != 0u) {
        throw std::runtime_error("Matrix pool shapes must be multiples of 16 rows and 64 cols");
    }
    const size_t n_tiles = coords_.size();
    const uint32_t phases = (fmt == BH_FMT_BFP4 || fmt == BH_FMT_BFP2 || fmt == BH_FMT_TQ1_75) ? 1u : 2u;
    const uint32_t sstride_a = bh_strip_dram_stride(fmt, k_a);
    const uint32_t sstride_b = bh_strip_dram_stride(fmt, k_b);
    const uint32_t strips_a = n_a / 16u;
    const uint32_t strips_b = n_b / 16u;
    impl_->run_k[run_a] = k_a;
    impl_->run_k[run_b] = k_b;
    impl_->run_ksplit[run_a] = 0u;
    impl_->run_ksplit[run_b] = 0u;
    impl_->run_ksplit_sig[run_a] = 0ull;
    impl_->run_ksplit_sig[run_b] = 0ull;

    MatrixPoolLayout lay{};
    lay.run_a = run_a;
    lay.run_b = run_b;
    lay.n_a = n_a;
    lay.k_a = k_a;
    lay.n_b = n_b;
    lay.k_b = k_b;
    lay.fmt = fmt;
    lay.pool_base = (pool_base_per_ch + 4095ull) & ~4095ull;
    lay.a_tile_off.resize(n_tiles);
    lay.a_tile_strip0.resize(n_tiles);
    lay.a_tile_strips.resize(n_tiles);
    lay.b_tile_off.resize(n_tiles);
    lay.b_tile_strip0.resize(n_tiles);
    lay.b_tile_strips.resize(n_tiles);

    std::array<uint64_t, BH_DRAM_CHANNELS> ch_off_a{};
    {
        const uint32_t base_s = strips_a / uint32_t(n_tiles);
        const uint32_t rem_s = strips_a % uint32_t(n_tiles);
        uint32_t cursor = 0u;
        for (size_t t = 0; t < n_tiles; ++t) {
            const uint32_t ts = base_s + (t < rem_s ? 1u : 0u);
            const uint32_t ch = uint32_t(t % BH_DRAM_CHANNELS);
            const uint64_t off = (ch_off_a[ch] + 4095ull) & ~4095ull;
            lay.a_tile_off[t] = uint32_t(off);
            lay.a_tile_strip0[t] = cursor;
            lay.a_tile_strips[t] = ts;
            ch_off_a[ch] = off + uint64_t(ts) * sstride_a;

            BhGsqRun run{};
            run.dram_addr = uint32_t(lay.pool_base + off);
            run.dram_coord = dram_coords_[t];
            run.k = k_a;
            run.strips = ts;
            run.format_flags = fmt | (phases << 8);
            run.input_offset = 0u;
            run.output_offset = cursor * 16u;
            write_tile_l1(t, BH_EXT_RUN_TABLE_ADDR + run_a * sizeof(BhGsqRun), &run, sizeof(run));
            cursor += ts;
        }
    }

    std::array<uint64_t, BH_DRAM_CHANNELS> ch_off_b{};
    {
        const uint32_t base_s = strips_b / uint32_t(n_tiles);
        const uint32_t rem_s = strips_b % uint32_t(n_tiles);
        uint32_t cursor = 0u;
        for (size_t t = 0; t < n_tiles; ++t) {
            const uint32_t ts = base_s + (t < rem_s ? 1u : 0u);
            const uint32_t ch = uint32_t(t % BH_DRAM_CHANNELS);
            const uint64_t off = (ch_off_b[ch] + 4095ull) & ~4095ull;
            lay.b_tile_off[t] = uint32_t(off);
            lay.b_tile_strip0[t] = cursor;
            lay.b_tile_strips[t] = ts;
            ch_off_b[ch] = off + uint64_t(ts) * sstride_b;

            BhGsqRun run{};
            run.dram_addr = uint32_t(lay.pool_base + off);
            run.dram_coord = dram_coords_[t];
            run.k = k_b;
            run.strips = ts;
            run.format_flags = fmt | (phases << 8);
            run.input_offset = 0u;
            run.output_offset = cursor * 16u;
            write_tile_l1(t, BH_EXT_RUN_TABLE_ADDR + run_b * sizeof(BhGsqRun), &run, sizeof(run));
            cursor += ts;
        }
    }

    uint64_t max_ch = 0;
    for (auto v : ch_off_a) max_ch = std::max(max_ch, v);
    for (auto v : ch_off_b) max_ch = std::max(max_ch, v);
    lay.slot_stride = uint32_t((max_ch + 4095ull) & ~4095ull);
    const uint64_t avail = (BH_DRAM_CHANNEL_BYTES > lay.pool_base) ? (BH_DRAM_CHANNEL_BYTES - lay.pool_base) : 0ull;
    lay.max_slots = (lay.slot_stride > 0u) ? uint32_t(avail / lay.slot_stride) : 0u;
    set_dense_dram_limit(lay.pool_base);
    return lay;
}

void BlackholeDevice::write_matrix_pool_slot(const MatrixPoolLayout &pool, bool is_b, uint32_t slot,
                                             const uint8_t *packed_strips) {
    if (slot >= pool.max_slots) {
        throw std::runtime_error("matrix pool slot out of range");
    }
    const size_t n_tiles = coords_.size();
    const uint64_t slot_base = pool.pool_base + uint64_t(slot) * pool.slot_stride;
    const uint32_t k = is_b ? pool.k_b : pool.k_a;
    const uint32_t sbytes = bh_strip_bytes(pool.fmt, k);
    const uint32_t sstride = bh_strip_dram_stride(pool.fmt, k);
    const auto &offs = is_b ? pool.b_tile_off : pool.a_tile_off;
    const auto &s0   = is_b ? pool.b_tile_strip0 : pool.a_tile_strip0;
    const auto &scnt = is_b ? pool.b_tile_strips : pool.a_tile_strips;
    for (size_t t = 0; t < n_tiles; ++t) {
        if (scnt[t] > 0u) {
            const uint32_t ch = uint32_t(t % BH_DRAM_CHANNELS);
            if (sstride == sbytes) {
                write_dram(ch, slot_base + offs[t], packed_strips + size_t(s0[t]) * sbytes, size_t(scnt[t]) * sbytes);
            } else {
                for (uint32_t s = 0u; s < scnt[t]; ++s) {
                    write_dram(ch, slot_base + offs[t] + uint64_t(s) * sstride,
                               packed_strips + size_t(s0[t] + s) * sbytes, sbytes);
                }
            }
        }
    }
}

uint32_t BlackholeDevice::upload_matrix_strips(uint32_t run_idx, uint32_t out_rows, uint32_t k, uint32_t fmt,
                                               const uint8_t *all_strips_bytes, uint32_t phases_override) {
    if (run_idx >= BH_MAX_EXT_RUNS) {
        throw std::runtime_error("run_idx exceeds BH_MAX_EXT_RUNS");
    }
    if ((out_rows % 16u) != 0u || (k % 64u) != 0u) {
        throw std::runtime_error("Matrix shape must be multiples of 16 rows and 64 cols");
    }
    const size_t n_tiles = coords_.size();
    const uint32_t total_strips = out_rows / 16u;
    const uint32_t sbytes = bh_strip_bytes(fmt, k);
    const uint32_t sstride = bh_strip_dram_stride(fmt, k);
    const uint32_t phases = phases_override ? phases_override : ((fmt == BH_FMT_BFP4 || fmt == BH_FMT_BFP2 || fmt == BH_FMT_TQ1_75) ? 1u : 2u);
    impl_->run_k[run_idx] = k;
    const bool use_ksplit = ksplit_5t3s_enabled(n_tiles, out_rows, k, fmt);
    const bool use_ksplit_gen = !use_ksplit && ksplit_gen_enabled(n_tiles, out_rows, k, fmt);
    impl_->run_ksplit[run_idx] = use_ksplit ? 1u : (use_ksplit_gen ? 2u : 0u);
    impl_->run_ksplit_sig[run_idx] =
        use_ksplit ? 1ull : (use_ksplit_gen ? ((uint64_t(out_rows) << 32) | uint64_t(k)) : 0ull);
    if (use_ksplit) {
        const uint32_t t_bytes = bh_strip_dram_stride(fmt, 3072u);
        std::vector<uint8_t> ks_buf(t_bytes);
        for (size_t t = 0; t < n_tiles; ++t) {
            const uint32_t g = uint32_t(t / 5u);
            const uint32_t role = uint32_t(t % 5u);
            const uint32_t ch = uint32_t(t % BH_DRAM_CHANNELS);
            const uint64_t off = (impl_->dram_off[ch] + 63ull) & ~63ull;
            if (off + t_bytes > impl_->dense_dram_limit) {
                throw std::runtime_error("Blackhole DRAM channel " + std::to_string(ch) + " OOM on chip " +
                                         std::to_string(id_));
            }
            if (all_strips_bytes) {
                build_ksplit_5t3s_tile(t, fmt, all_strips_bytes, ks_buf.data());
                write_dram(ch, off, ks_buf.data(), t_bytes);
            }
            impl_->dram_off[ch] = off + t_bytes;

            BhGsqRun run{};
            run.dram_addr = uint32_t(off);
            run.dram_coord = dram_coords_[t];
            run.strips = 1u;
            run.format_flags = fmt | (phases << 8) | BH_RUN_FLAG_KSPLIT_5T3S;
            if (role == 0u) {
                run.k = 3072u; run.input_offset = 0u; run.output_offset = (3u * g + 0u) * 16u;
            } else if (role == 1u) {
                run.k = 2048u; run.input_offset = 3072u; run.output_offset = 0u;
            } else if (role == 2u) {
                run.k = 3072u; run.input_offset = 1024u; run.output_offset = (3u * g + 1u) * 16u;
            } else if (role == 3u) {
                run.k = 1024u; run.input_offset = 4096u; run.output_offset = 0u;
            } else {
                run.k = 3072u; run.input_offset = 2048u; run.output_offset = (3u * g + 2u) * 16u;
            }
            write_tile_l1(t, BH_EXT_RUN_TABLE_ADDR + run_idx * sizeof(BhGsqRun), &run, sizeof(run));
        }
        return t_bytes;
    }

    if (use_ksplit_gen) {
        const auto plan = build_ksplit_gen_plan(out_rows, k);
        uint32_t max_tile_bytes = 0u;
        std::vector<uint8_t> tile_buf;
        for (size_t t = 0; t < n_tiles; ++t) {
            const KsGenTilePlan &p = plan[t];
            const uint32_t base_bytes = p.base_strips * sstride;
            const uint32_t a_bytes = (p.kA > 0u) ? bh_strip_dram_stride(fmt, p.kA) : 0u;
            const uint32_t b_bytes = (p.kB > 0u) ? bh_strip_dram_stride(fmt, p.kB) : 0u;
            const uint32_t t_bytes = base_bytes + a_bytes + b_bytes;
            const uint32_t ch = uint32_t(t % BH_DRAM_CHANNELS);
            const uint64_t off = (impl_->dram_off[ch] + 63ull) & ~63ull;
            if (t_bytes > 0u) {
                if (off + t_bytes > impl_->dense_dram_limit) {
                    throw std::runtime_error("Blackhole DRAM channel " + std::to_string(ch) + " OOM on chip " +
                                             std::to_string(id_));
                }
                if (all_strips_bytes) {
                    tile_buf.assign(t_bytes, 0u);
                    for (uint32_t s = 0u; s < p.base_strips; ++s) {
                        const uint32_t abs_s = uint32_t(t) * p.base_strips + s;
                        std::memcpy(tile_buf.data() + size_t(s) * sstride,
                                    all_strips_bytes + size_t(abs_s) * sbytes, sbytes);
                    }
                    if (p.kA > 0u) {
                        slice_strip_k_range(all_strips_bytes + size_t(p.stripA) * sbytes, fmt, k,
                                            uint32_t(p.in_offA) / 16u, uint32_t(p.kA) / 16u,
                                            tile_buf.data() + base_bytes);
                    }
                    if (p.kB > 0u) {
                        slice_strip_k_range(all_strips_bytes + size_t(p.stripB) * sbytes, fmt, k,
                                            0u, uint32_t(p.kB) / 16u,
                                            tile_buf.data() + base_bytes + a_bytes);
                    }
                    write_dram(ch, off, tile_buf.data(), t_bytes);
                }
                impl_->dram_off[ch] = off + t_bytes;
                max_tile_bytes = std::max(max_tile_bytes, t_bytes);
            }

            BhGsqRun run{};
            run.dram_addr = uint32_t(off);
            run.dram_coord = dram_coords_[t];
            run.k = uint32_t(p.kA) | (uint32_t(p.kB) << 16);
            run.strips = uint32_t(p.peerA) | (uint32_t(p.peerB) << 8) |
                         (uint32_t(p.peerA_slot) << 16) | (uint32_t(p.peerB_slot) << 18) |
                         (uint32_t(p.num_recv) << 20);
            run.format_flags = fmt | (phases << 8) | BH_RUN_FLAG_KSPLIT_GEN |
                               ((p.base_strips << BH_RUN_BASE_STRIPS_SHIFT) & BH_RUN_BASE_STRIPS_MASK);
            run.input_offset = uint32_t(p.in_offA) | (k << 16);
            run.output_offset = p.out_row_off;
            run.reserved = uint32_t(p.recv_tile[0]) | (uint32_t(p.recv_tile[1]) << 8) |
                           (uint32_t(p.recv_tile[2]) << 16) | (uint32_t(p.recv_ack_mask) << 24);
            write_tile_l1(t, BH_EXT_RUN_TABLE_ADDR + run_idx * sizeof(BhGsqRun), &run, sizeof(run));
        }
        return max_tile_bytes;
    }

    const uint32_t base_strips = total_strips / uint32_t(n_tiles);
    const uint32_t rem_strips = total_strips % uint32_t(n_tiles);
    uint32_t strip_cursor = 0u;
    uint32_t max_tile_bytes = 0u;

    for (size_t t = 0; t < n_tiles; ++t) {
        const uint32_t t_strips = base_strips + (t < rem_strips ? 1u : 0u);
        const uint32_t t_bytes = t_strips * sstride;
        uint32_t ch = uint32_t(t % BH_DRAM_CHANNELS);
        uint64_t off = (impl_->dram_off[ch] + 63ull) & ~63ull;
        if (t_bytes > 0u) {
            if (off + t_bytes > impl_->dense_dram_limit) {
                throw std::runtime_error("Blackhole DRAM channel " + std::to_string(ch) + " OOM on chip " +
                                         std::to_string(id_));
            }
            if (all_strips_bytes) {
                if (sstride == sbytes) {
                    write_dram(ch, off, all_strips_bytes + size_t(strip_cursor) * sbytes, t_bytes);
                } else {
                    for (uint32_t s = 0u; s < t_strips; ++s) {
                        write_dram(ch, off + uint64_t(s) * sstride,
                                   all_strips_bytes + size_t(strip_cursor + s) * sbytes, sbytes);
                    }
                }
            }
            impl_->dram_off[ch] = off + t_bytes;
            max_tile_bytes = std::max(max_tile_bytes, t_bytes);
        }

        BhGsqRun run{};
        run.dram_addr = uint32_t(off);
        run.dram_coord = dram_coords_[t];
        run.k = k;
        run.strips = t_strips;
        run.format_flags = fmt | (phases << 8);
        run.input_offset = 0u;
        run.output_offset = strip_cursor * 16u;
        write_tile_l1(t, BH_EXT_RUN_TABLE_ADDR + run_idx * sizeof(BhGsqRun), &run, sizeof(run));
        strip_cursor += t_strips;
    }
    return max_tile_bytes;
}

void BlackholeDevice::exec_run_fast(uint32_t run_idx, const uint16_t *x_bf16, uint32_t k, float *y_out_f32,
                                    uint32_t out_rows, uint32_t dram_delta) {
    const uint32_t out_bytes = out_rows * uint32_t(sizeof(float));
    if (out_bytes > BH_GATHER_BYTES) {
        throw std::runtime_error("out_rows exceeds BH_GATHER_BYTES");
    }
    const uint32_t seq = ++impl_->fast_seq;
    const bool use_dma = (impl_->dma_buf != nullptr && impl_->dma_noc_addr != 0ull);
    if (use_dma) {
        std::memcpy(impl_->dma_buf + BH_DMA_IN_OFFSET, x_bf16, size_t(k) * sizeof(uint16_t));
        std::atomic_thread_fence(std::memory_order_release);
        impl_->write_l1_u32(0, BH_HOST_OUT_BYTES_ADDR, out_bytes);
    } else {
        write_tile_l1(0, BH_INPUT_ADDR, x_bf16, size_t(k) * sizeof(uint16_t));
    }
    impl_->write_l1_u32(0, BH_HOST_BATCH_ADDR, 0u);
    impl_->write_l1_u32(0, BH_ERROR_ADDR, 0u);
    impl_->write_l1_u32(0, BH_CMD_ADDR, BH_CMD_EXEC_RUN_FAST);
    impl_->write_l1_u32(0, BH_ARG0_ADDR, run_idx);
    impl_->write_l1_u32(0, BH_ARG1_ADDR, dram_delta);
    impl_->write_l1_u32(0, BH_GO_ADDR, seq);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    if (use_dma) {
        volatile uint32_t *done_ptr = reinterpret_cast<volatile uint32_t *>(impl_->dma_buf + BH_DMA_DONE_OFFSET);
        uint32_t spins = 0u;
        while (*done_ptr != seq) {
            if ((++spins & 0xFFFFu) == 0u) {
                uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
                if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                    uint32_t wp = impl_->read_l1_u32(0, BH_WAYPOINT_ADDR);
                    throw std::runtime_error("exec_run_fast(DMA) fail/timeout chip=" + std::to_string(id_) +
                                             " run=" + std::to_string(run_idx) +
                                             " err=0x" + hex32(err) + " wp=0x" + hex32(wp) +
                                             " dma_done=" + std::to_string(*done_ptr));
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        std::memcpy(y_out_f32, impl_->dma_buf + BH_DMA_OUT_OFFSET, out_bytes);
    } else {
        while (impl_->read_l1_u32(0, BH_SENTINEL_ADDR) != seq) {
            uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
            if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                uint32_t wp = impl_->read_l1_u32(0, BH_WAYPOINT_ADDR);
                throw std::runtime_error("exec_run_fast(MMIO) fail/timeout chip=" + std::to_string(id_) +
                                         " run=" + std::to_string(run_idx) +
                                         " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
            }
        }
        read_tile_l1(0, BH_GATHER_ADDR, y_out_f32, out_bytes);
    }
}


namespace {
// Cache-tiled AVX2 8-row SrcB packer [g][kt][8][16] BF16 (eliminates 8 KiB/16 KiB L1D set aliasing on K=4096/8192!).
void pack_x_bf16_8row(const uint16_t *src, uint8_t *dst, uint32_t cur_b, uint32_t k) {
    const uint32_t k_tiles = k >> 4;
    const uint32_t n_groups = (cur_b + 7u) >> 3;
    const size_t group_bytes = size_t(k_tiles) * 256u;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t b0 = g * 8u;
        const uint32_t rows = std::min(8u, cur_b - b0);
        uint8_t *gdst = dst + size_t(g) * group_bytes;
        for (uint32_t kt0 = 0u; kt0 < k_tiles; kt0 += 16u) {
            const uint32_t kt1 = std::min(k_tiles, kt0 + 16u);
            for (uint32_t r = 0u; r < rows; ++r) {
                const uint8_t *srow = reinterpret_cast<const uint8_t *>(src + size_t(b0 + r) * k + kt0 * 16u);
                uint8_t *drow = gdst + size_t(kt0) * 256u + size_t(r) * 32u;
                uint32_t kt = kt0;
#if defined(__AVX2__)
                for (; kt + 1u < kt1; kt += 2u) {
                    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(srow));
                    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(srow + 32));
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(drow), v0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(drow + 256), v1);
                    srow += 64;
                    drow += 512;
                }
#endif
                for (; kt < kt1; ++kt) {
                    std::memcpy(drow, srow, 32u);
                    srow += 32;
                    drow += 256;
                }
            }
            if (rows < 8u) {
                const size_t zbytes = size_t(8u - rows) * 32u;
                for (uint32_t kt = kt0; kt < kt1; ++kt) {
                    std::memset(gdst + size_t(kt) * 256u + size_t(rows) * 32u, 0, zbytes);
                }
            }
        }
    }
}

// Cache-tiled L1D-friendly K-major SrcB packer [kt][g][8][16] BF16 for compute-bound multi-strip dense shapes.
// Tiles over 8-row groups and 16-K-tile (512 B) strips so only 4 KiB of source rows are live in L1D (zero set aliasing!).
void pack_x_bf16_km_fast(const uint16_t *src, uint8_t *dst, uint32_t cur_b, uint32_t k) {
    const uint32_t k_tiles = k >> 4;
    const uint32_t g8 = (cur_b + 7u) >> 3;
    const size_t kt_stride = size_t(g8) * 256u;
    for (uint32_t g = 0u; g < g8; ++g) {
        const uint32_t b0 = g * 8u;
        const uint32_t rows = std::min(8u, cur_b - b0);
        for (uint32_t kt0 = 0u; kt0 < k_tiles; kt0 += 16u) {
            const uint32_t kt1 = std::min(k_tiles, kt0 + 16u);
            for (uint32_t r = 0u; r < rows; ++r) {
                const uint8_t *srow = reinterpret_cast<const uint8_t *>(src + size_t(b0 + r) * k + kt0 * 16u);
                uint8_t *drow = dst + size_t(kt0) * kt_stride + size_t(g) * 256u + size_t(r) * 32u;
                uint32_t kt = kt0;
#if defined(__AVX2__)
                for (; kt + 1u < kt1; kt += 2u) {
                    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(srow));
                    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(srow + 32));
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(drow), v0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(drow + kt_stride), v1);
                    srow += 64;
                    drow += 2u * kt_stride;
                }
#endif
                for (; kt < kt1; ++kt) {
                    std::memcpy(drow, srow, 32u);
                    srow += 32;
                    drow += kt_stride;
                }
            }
            if (rows < 8u) {
                const size_t zbytes = size_t(8u - rows) * 32u;
                for (uint32_t kt = kt0; kt < kt1; ++kt) {
                    std::memset(dst + size_t(kt) * kt_stride + size_t(g) * 256u + size_t(rows) * 32u, 0, zbytes);
                }
            }
        }
    }
}
} // namespace

void BlackholeDevice::exec_run_batch(uint32_t run_idx, const uint16_t *x_bf16_batch, uint32_t k,
                                     float *y_out_f32_batch, uint32_t out_rows, uint32_t batch_n,
                                     uint32_t dram_delta) {
    if (batch_n == 0u) return;
    if (batch_n == 1u) {
        exec_run_fast(run_idx, x_bf16_batch, k, y_out_f32_batch, out_rows, dram_delta);
        return;
    }
    const size_t n_tiles = coords_.size();
    const uint32_t total_strips = out_rows / 16u;
    const uint32_t max_tile_strips = (total_strips + uint32_t(n_tiles) - 1u) / uint32_t(n_tiles);
    const uint32_t cap_in  = BH_INPUT_BYTES / (k * 2u);
    const uint32_t cap_out = BH_GATHER_BYTES / (out_rows * 4u);
    const uint32_t cap_loc = (max_tile_strips > 0u) ? ((BH_OUTPUT_BYTES - 512u) / (max_tile_strips * 64u)) : 64u;
    const uint32_t b_cap = (run_idx < BH_MAX_EXT_RUNS && impl_->run_ksplit[run_idx] == 1u) ? 32u : 64u;
    const uint32_t std_unpacked_b = std::min({b_cap, cap_in, cap_out, cap_loc});
    const uint32_t std_packed_b   = std::min({b_cap, (BH_INPUT_BYTES / (k * 16u)) * 8u, cap_out, cap_loc});
    const uint32_t wide_packed_b  = std::min({b_cap, (BH_WIDE_IN_BYTES / (k * 16u)) * 8u,
                                              BH_WIDE_OUT_MAX_BYTES / (out_rows * 4u), cap_loc});

    bool use_packed8 = false;
    bool use_wide_in = false;
    uint32_t max_b = std_unpacked_b;
    // With hardware 2D multicast enabled, +20 KiB at B=6 costs only ~1 us while 8-row MVMUL saves ~10-15 us!
    uint32_t p8_min_b = (impl_->mcast_rect_count > 0u) ? 6u : 7u;
    if (const char *env_p8 = std::getenv("BH_PACKED8_MIN_B")) {
        int v = std::atoi(env_p8);
        if (v >= 2 && v <= 64) p8_min_b = uint32_t(v);
    }
    if (batch_n >= p8_min_b && wide_packed_b >= p8_min_b && wide_packed_b > std_packed_b && batch_n > std_packed_b) {
        use_packed8 = true;
        use_wide_in = true;
        max_b = wide_packed_b;
    } else if (batch_n >= p8_min_b && std_packed_b >= p8_min_b) {
        use_packed8 = true;
        max_b = std_packed_b;
    }

    if (max_b < 2u) {
        for (uint32_t b = 0u; b < batch_n; ++b) {
            exec_run_fast(run_idx, x_bf16_batch + size_t(b) * k, k,
                          y_out_f32_batch + size_t(b) * out_rows, out_rows, dram_delta);
        }
        return;
    }

    std::vector<uint8_t> mmio_pack_buf;
    for (uint32_t b0 = 0u; b0 < batch_n; b0 += max_b) {
        const uint32_t cur_b = std::min(max_b, batch_n - b0);
        if (cur_b == 1u) {
            exec_run_fast(run_idx, x_bf16_batch + size_t(b0) * k, k,
                          y_out_f32_batch + size_t(b0) * out_rows, out_rows, dram_delta);
            continue;
        }
        const bool cur_packed8 = use_packed8 && (cur_b >= p8_min_b);
        const bool cur_km_packed = cur_packed8 && km_packed_enabled(cur_b, max_tile_strips, k);
        const bool cur_wide_in = cur_packed8 && use_wide_in && (((cur_b + 7u) >> 3) * k * 16u > BH_INPUT_BYTES);
        const uint32_t in_bytes = cur_packed8 ? (((cur_b + 7u) >> 3) * k * 16u) : (cur_b * k * uint32_t(sizeof(uint16_t)));
        const uint32_t out_bytes = cur_b * out_rows * uint32_t(sizeof(float));
        const uint32_t batch_pack = (cur_b & 0xFFu) | ((out_rows << 8) & BH_BATCH_ROWS_MASK) |
                                    (cur_km_packed ? BH_BATCH_FLAG_KM_PACKED : (cur_packed8 ? BH_BATCH_FLAG_PACKED8 : 0u)) |
                                    (cur_wide_in ? BH_BATCH_FLAG_WIDE_IN : 0u);
        const uint32_t seq = ++impl_->fast_seq;
        const bool use_dma = (impl_->dma_buf != nullptr && impl_->dma_noc_addr != 0ull);
        const uint32_t dma_out_off = cur_wide_in ? BH_DMA_WIDE_OUT_OFFSET : BH_DMA_OUT_OFFSET;
        const uint32_t l1_in_addr = cur_wide_in ? BH_WIDE_IN_ADDR : BH_INPUT_ADDR;

        if (use_dma) {
            if (cur_km_packed) {
                pack_x_bf16_km_fast(x_bf16_batch + size_t(b0) * k, impl_->dma_buf + BH_DMA_IN_OFFSET, cur_b, k);
            } else if (cur_packed8) {
                pack_x_bf16_8row(x_bf16_batch + size_t(b0) * k, impl_->dma_buf + BH_DMA_IN_OFFSET, cur_b, k);
            } else {
                std::memcpy(impl_->dma_buf + BH_DMA_IN_OFFSET, x_bf16_batch + size_t(b0) * k, in_bytes);
            }
            std::atomic_thread_fence(std::memory_order_release);
            impl_->write_l1_u32(0, BH_HOST_OUT_BYTES_ADDR, out_bytes);
        } else {
            if (cur_km_packed) {
                mmio_pack_buf.resize(in_bytes);
                pack_x_bf16_km_fast(x_bf16_batch + size_t(b0) * k, mmio_pack_buf.data(), cur_b, k);
                write_tile_l1(0, l1_in_addr, mmio_pack_buf.data(), in_bytes);
            } else if (cur_packed8) {
                mmio_pack_buf.resize(in_bytes);
                pack_x_bf16_8row(x_bf16_batch + size_t(b0) * k, mmio_pack_buf.data(), cur_b, k);
                write_tile_l1(0, l1_in_addr, mmio_pack_buf.data(), in_bytes);
            } else {
                write_tile_l1(0, l1_in_addr, x_bf16_batch + size_t(b0) * k, in_bytes);
            }
        }
        impl_->write_l1_u32(0, BH_HOST_BATCH_ADDR, batch_pack);
        impl_->write_l1_u32(0, BH_ERROR_ADDR, 0u);
        impl_->write_l1_u32(0, BH_CMD_ADDR, BH_CMD_EXEC_RUN_FAST);
        impl_->write_l1_u32(0, BH_ARG0_ADDR, run_idx);
        impl_->write_l1_u32(0, BH_ARG1_ADDR, dram_delta);
        impl_->write_l1_u32(0, BH_GO_ADDR, seq);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        if (use_dma) {
            volatile uint32_t *done_ptr = reinterpret_cast<volatile uint32_t *>(impl_->dma_buf + BH_DMA_DONE_OFFSET);
            uint32_t spins = 0u;
            while (*done_ptr != seq) {
                if ((++spins & 0xFFFFu) == 0u) {
                    uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
                    if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                        uint32_t wp = impl_->read_l1_u32(0, BH_WAYPOINT_ADDR);
                        throw std::runtime_error("exec_run_batch(DMA) fail/timeout chip=" + std::to_string(id_) +
                                                 " run=" + std::to_string(run_idx) + " b=" + std::to_string(cur_b) +
                                                 " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
                    }
                }
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(y_out_f32_batch + size_t(b0) * out_rows, impl_->dma_buf + dma_out_off, out_bytes);
        } else {
            while (impl_->read_l1_u32(0, BH_SENTINEL_ADDR) != seq) {
                uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
                if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                    throw std::runtime_error("exec_run_batch(MMIO) fail/timeout chip=" + std::to_string(id_));
                }
            }
            read_tile_l1(0, BH_GATHER_ADDR, y_out_f32_batch + size_t(b0) * out_rows, out_bytes);
        }
    }
}

void BlackholeDevice::exec_run_batch_bf16(uint32_t run_idx, const uint16_t *x_bf16_batch, uint32_t k,
                                          uint16_t *y_out_bf16_batch, uint32_t out_rows, uint32_t batch_n,
                                          uint32_t dram_delta) {
    exec_run_batch_bf16_stream(run_idx, x_bf16_batch, k, y_out_bf16_batch, out_rows, batch_n, dram_delta,
                               nullptr, nullptr, nullptr, nullptr);
}

void BlackholeDevice::exec_run_batch_bf16_stream(uint32_t run_idx, const uint16_t *x_bf16_batch, uint32_t k,
                                                 uint16_t *y_out_bf16_batch, uint32_t out_rows, uint32_t batch_n,
                                                 uint32_t dram_delta,
                                                 StreamFillInFn fill_in_fn, void *fill_ctx,
                                                 StreamConsumeOutFn consume_out_fn, void *consume_ctx) {
    if (batch_n == 0u) return;
    const size_t n_tiles = coords_.size();
    const uint32_t total_strips = out_rows / 16u;
    const uint32_t max_tile_strips = (total_strips + uint32_t(n_tiles) - 1u) / uint32_t(n_tiles);
    const uint32_t cap_in  = BH_INPUT_BYTES / (k * 2u);
    const uint32_t cap_out = BH_GATHER_BYTES / (out_rows * 2u);
    const uint32_t cap_loc = (max_tile_strips > 0u) ? ((BH_OUTPUT_BYTES - 512u) / (max_tile_strips * 64u)) : 64u;
    const uint32_t b_cap = (run_idx < BH_MAX_EXT_RUNS && impl_->run_ksplit[run_idx] == 1u) ? 32u : 64u;
    const bool has_dma = (impl_->dma_buf != nullptr && impl_->dma_noc_addr != 0ull);

    // M8d-v2: Double-buffered ping-pong streaming dense fast path (BH_CMD_STREAM_DENSE = 9u)
    // Uses full 896 KiB L1 (BH_INPUT 128 KiB + BH_GATHER 768 KiB) + zero-copy fill_in/consume_out callbacks
    // so host f16->bf16, pack_km, and scatter_dense_output_bf16 run L2-hot & 100% overlapped behind Blackhole!
    const char *env_sd = std::getenv("BH_STREAM_DENSE");
    const bool allow_stream = !(env_sd && env_sd[0] == '0');
    if (allow_stream && has_dma && impl_->mcast_rect_count > 0u &&
        run_idx < BH_MAX_EXT_RUNS && impl_->run_ksplit[run_idx] != 1u) {
        BhStreamDenseDesc sdesc{};
        uint32_t chosen_cb = 0u;
        for (uint32_t cand_b : {48u, 40u, 32u, 24u, 16u}) {
            if (batch_n < 2u * cand_b || cand_b > cap_loc || cand_b > b_cap) continue;
            const uint32_t in_b = ((cand_b + 7u) >> 3) * k * 16u;
            const uint32_t out_b = cand_b * out_rows * 2u;
            const uint32_t in_al = (in_b + 63u) & ~63u;
            const uint32_t out_al = (out_b + 63u) & ~63u;
            if (2u * in_al + 2u * out_al > BH_DMA_DONE_OFFSET) continue;
            uint32_t li0 = 0u, li1 = 0u, lo0 = 0u, lo1 = 0u;
            if (2u * in_al <= BH_INPUT_BYTES && 2u * out_al <= BH_GATHER_BYTES) {
                li0 = BH_INPUT_ADDR;
                li1 = BH_INPUT_ADDR + in_al;
                lo0 = BH_GATHER_ADDR;
                lo1 = BH_GATHER_ADDR + out_al;
            } else if (2u * out_al <= BH_INPUT_BYTES && 2u * in_al <= BH_GATHER_BYTES) {
                lo0 = BH_INPUT_ADDR;
                lo1 = BH_INPUT_ADDR + out_al;
                li0 = BH_GATHER_ADDR;
                li1 = BH_GATHER_ADDR + in_al;
            } else if (2u * out_al + 2u * in_al <= BH_GATHER_BYTES) {
                lo0 = BH_GATHER_ADDR;
                lo1 = BH_GATHER_ADDR + out_al;
                li0 = BH_GATHER_ADDR + 2u * out_al;
                li1 = BH_GATHER_ADDR + 2u * out_al + in_al;
            } else {
                continue;
            }
            const bool use_km = km_packed_enabled(cand_b, max_tile_strips, k);
            chosen_cb = cand_b;
            sdesc.run_idx = run_idx;
            sdesc.dram_delta = dram_delta;
            sdesc.total_b = batch_n;
            sdesc.chunk_b = cand_b;
            sdesc.out_rows = out_rows;
            sdesc.k_full = k;
            sdesc.flags = BH_BATCH_FLAG_OUT_BF16 | (use_km ? BH_BATCH_FLAG_KM_PACKED : BH_BATCH_FLAG_PACKED8);
            sdesc.sync_base = 0u;
            sdesc.l1_in[0] = li0;
            sdesc.l1_in[1] = li1;
            sdesc.l1_out[0] = lo0;
            sdesc.l1_out[1] = lo1;
            sdesc.dma_in[0] = 0u;
            sdesc.dma_in[1] = in_al;
            sdesc.dma_out[0] = 2u * in_al;
            sdesc.dma_out[1] = 2u * in_al + out_al;
            break;
        }
        if (chosen_cb > 0u) {
            const uint32_t num_chunks = (batch_n + chosen_cb - 1u) / chosen_cb;
            const bool use_km = (sdesc.flags & BH_BATCH_FLAG_KM_PACKED) != 0u;
            auto pack_chunk = [&](uint32_t c_idx, uint8_t *dst_ptr) {
                const uint32_t b0 = c_idx * chosen_cb;
                const uint32_t cb = std::min(chosen_cb, batch_n - b0);
                const uint16_t *src_ptr = x_bf16_batch ? (x_bf16_batch + size_t(b0) * k) : nullptr;
                if (fill_in_fn) {
                    impl_->pf_stream_in_buf.resize(size_t(cb) * k);
                    fill_in_fn(b0, cb, impl_->pf_stream_in_buf.data(), fill_ctx);
                    src_ptr = impl_->pf_stream_in_buf.data();
                }
                if (cb <= 1u) {
                    std::memcpy(dst_ptr, src_ptr, size_t(k) * sizeof(uint16_t));
                } else if (use_km && cb >= 9u) {
                    pack_x_bf16_km_fast(src_ptr, dst_ptr, cb, k);
                } else {
                    pack_x_bf16_8row(src_ptr, dst_ptr, cb, k);
                }
            };
            pack_chunk(0u, impl_->dma_buf + sdesc.dma_in[0]);
            pack_chunk(1u, impl_->dma_buf + sdesc.dma_in[1]);
            *reinterpret_cast<volatile uint32_t *>(impl_->dma_buf + BH_DMA_DONE_OFFSET + 16u) = 0u;
            *reinterpret_cast<volatile uint32_t *>(impl_->dma_buf + BH_DMA_DONE_OFFSET + 32u) = 0u;
            std::memcpy(impl_->dma_buf + BH_DMA_CMD_OFFSET, &sdesc, sizeof(sdesc));
            std::atomic_thread_fence(std::memory_order_release);

            const uint32_t seq = ++impl_->fast_seq;
            impl_->write_l1_u32(0, BH_PF_HOST_ACK_ADDR, 0u);
            impl_->write_l1_u32(0, BH_STREAM_IN_RDY_ADDR, 2u);
            impl_->write_l1_u32(0, BH_ERROR_ADDR, 0u);
            impl_->write_l1_u32(0, BH_CMD_ADDR, BH_CMD_STREAM_DENSE);
            impl_->write_l1_u32(0, BH_ARG0_ADDR, 0u);
            impl_->write_l1_u32(0, BH_ARG1_ADDR, 0u);
            impl_->write_l1_u32(0, BH_GO_ADDR, seq);

            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
            for (uint32_t c = 0u; c < num_chunks; ++c) {
                const uint32_t slot = c & 1u;
                volatile uint32_t *slot_done = reinterpret_cast<volatile uint32_t *>(
                    impl_->dma_buf + BH_DMA_DONE_OFFSET + 16u + slot * 16u);
                uint32_t spins = 0u;
                while (*slot_done != c + 1u) {
                    if ((++spins & 0xFFFFu) == 0u) {
                        uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
                        if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                            uint32_t wp = impl_->read_l1_u32(0, BH_WAYPOINT_ADDR);
                            throw std::runtime_error("exec_stream_dense(chunk) fail/timeout chip=" + std::to_string(id_) +
                                                     " run=" + std::to_string(run_idx) + " c=" + std::to_string(c) +
                                                     " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
                        }
                    }
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint32_t b0 = c * chosen_cb;
                const uint32_t cb = std::min(chosen_cb, batch_n - b0);
                const size_t out_bytes = size_t(cb) * out_rows * sizeof(uint16_t);
                if (consume_out_fn) {
                    impl_->pf_dl_cache_buf.resize(out_bytes);
                    std::memcpy(impl_->pf_dl_cache_buf.data(), impl_->dma_buf + sdesc.dma_out[slot], out_bytes);
                    impl_->write_l1_u32(0, BH_PF_HOST_ACK_ADDR, c + 1u);
                    if (c + 2u < num_chunks) {
                        pack_chunk(c + 2u, impl_->dma_buf + sdesc.dma_in[slot]);
                        std::atomic_thread_fence(std::memory_order_release);
                        impl_->write_l1_u32(0, BH_STREAM_IN_RDY_ADDR, c + 3u);
                    }
                    consume_out_fn(b0, cb, reinterpret_cast<const uint16_t *>(impl_->pf_dl_cache_buf.data()),
                                   consume_ctx);
                } else {
                    std::memcpy(y_out_bf16_batch + size_t(b0) * out_rows,
                                impl_->dma_buf + sdesc.dma_out[slot], out_bytes);
                    impl_->write_l1_u32(0, BH_PF_HOST_ACK_ADDR, c + 1u);
                    if (c + 2u < num_chunks) {
                        pack_chunk(c + 2u, impl_->dma_buf + sdesc.dma_in[slot]);
                        std::atomic_thread_fence(std::memory_order_release);
                        impl_->write_l1_u32(0, BH_STREAM_IN_RDY_ADDR, c + 3u);
                    }
                }
            }
            volatile uint32_t *done_ptr = reinterpret_cast<volatile uint32_t *>(impl_->dma_buf + BH_DMA_DONE_OFFSET);
            uint32_t spins = 0u;
            while (*done_ptr != seq) {
                if ((++spins & 0xFFFFu) == 0u) {
                    uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
                    if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                        uint32_t wp = impl_->read_l1_u32(0, BH_WAYPOINT_ADDR);
                        throw std::runtime_error("exec_stream_dense(done) fail/timeout chip=" + std::to_string(id_) +
                                                 " run=" + std::to_string(run_idx) +
                                                 " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
                    }
                }
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            return;
        }
    }

    const uint32_t std_unpacked_b = std::min({b_cap, cap_in, cap_out, cap_loc});
    const uint32_t std_packed_b   = std::min({b_cap, (BH_INPUT_BYTES / (k * 16u)) * 8u, cap_out, cap_loc});
    const uint32_t wide_packed_b  = std::min({b_cap, (BH_WIDE_IN_BYTES / (k * 16u)) * 8u,
                                              BH_WIDE_OUT_MAX_BYTES / (out_rows * 2u), cap_loc});

    bool use_packed8 = false;
    bool use_wide_in = false;
    uint32_t max_b = std::max(1u, std_unpacked_b);
    uint32_t p8_min_b = (impl_->mcast_rect_count > 0u) ? 6u : 7u;
    if (const char *env_p8 = std::getenv("BH_PACKED8_MIN_B")) {
        int v = std::atoi(env_p8);
        if (v >= 2 && v <= 64) p8_min_b = uint32_t(v);
    }
    if (batch_n >= p8_min_b && wide_packed_b >= p8_min_b && wide_packed_b > std_packed_b && batch_n > std_packed_b) {
        use_packed8 = true;
        use_wide_in = true;
        max_b = wide_packed_b;
    } else if (batch_n >= p8_min_b && std_packed_b >= p8_min_b) {
        use_packed8 = true;
        max_b = std_packed_b;
    }

    std::vector<uint8_t> mmio_pack_buf;
    for (uint32_t b0 = 0u; b0 < batch_n; b0 += max_b) {
        const uint32_t cur_b = std::min(max_b, batch_n - b0);
        const bool cur_packed8 = (cur_b >= 2u) && use_packed8 && (cur_b >= p8_min_b);
        const bool cur_km_packed = cur_packed8 && km_packed_enabled(cur_b, max_tile_strips, k);
        const bool cur_wide_in = cur_packed8 && use_wide_in && (((cur_b + 7u) >> 3) * k * 16u > BH_INPUT_BYTES);
        const uint32_t in_bytes = cur_packed8 ? (((cur_b + 7u) >> 3) * k * 16u) : (cur_b * k * uint32_t(sizeof(uint16_t)));
        const uint32_t out_bytes = cur_b * out_rows * uint32_t(sizeof(uint16_t));
        const uint32_t batch_pack = (cur_b & 0xFFu) | ((out_rows << 8) & BH_BATCH_ROWS_MASK) |
                                    BH_BATCH_FLAG_OUT_BF16 |
                                    (cur_km_packed ? BH_BATCH_FLAG_KM_PACKED : (cur_packed8 ? BH_BATCH_FLAG_PACKED8 : 0u)) |
                                    (cur_wide_in ? BH_BATCH_FLAG_WIDE_IN : 0u);
        const uint32_t seq = ++impl_->fast_seq;
        const bool use_dma = (impl_->dma_buf != nullptr && impl_->dma_noc_addr != 0ull);
        const uint32_t dma_out_off = cur_wide_in ? BH_DMA_WIDE_OUT_OFFSET : BH_DMA_OUT_OFFSET;
        const uint32_t l1_in_addr = cur_wide_in ? BH_WIDE_IN_ADDR : BH_INPUT_ADDR;

        const uint16_t *src_ptr = x_bf16_batch ? (x_bf16_batch + size_t(b0) * k) : nullptr;
        if (fill_in_fn) {
            impl_->pf_stream_in_buf.resize(size_t(cur_b) * k);
            fill_in_fn(b0, cur_b, impl_->pf_stream_in_buf.data(), fill_ctx);
            src_ptr = impl_->pf_stream_in_buf.data();
        }

        if (use_dma) {
            if (cur_km_packed) {
                pack_x_bf16_km_fast(src_ptr, impl_->dma_buf + BH_DMA_IN_OFFSET, cur_b, k);
            } else if (cur_packed8) {
                pack_x_bf16_8row(src_ptr, impl_->dma_buf + BH_DMA_IN_OFFSET, cur_b, k);
            } else {
                std::memcpy(impl_->dma_buf + BH_DMA_IN_OFFSET, src_ptr, in_bytes);
            }
            std::atomic_thread_fence(std::memory_order_release);
            impl_->write_l1_u32(0, BH_HOST_OUT_BYTES_ADDR, out_bytes);
        } else {
            if (cur_km_packed) {
                mmio_pack_buf.resize(in_bytes);
                pack_x_bf16_km_fast(src_ptr, mmio_pack_buf.data(), cur_b, k);
                write_tile_l1(0, l1_in_addr, mmio_pack_buf.data(), in_bytes);
            } else if (cur_packed8) {
                mmio_pack_buf.resize(in_bytes);
                pack_x_bf16_8row(src_ptr, mmio_pack_buf.data(), cur_b, k);
                write_tile_l1(0, l1_in_addr, mmio_pack_buf.data(), in_bytes);
            } else {
                write_tile_l1(0, l1_in_addr, src_ptr, in_bytes);
            }
        }
        impl_->write_l1_u32(0, BH_HOST_BATCH_ADDR, batch_pack);
        impl_->write_l1_u32(0, BH_ERROR_ADDR, 0u);
        impl_->write_l1_u32(0, BH_CMD_ADDR, BH_CMD_EXEC_RUN_FAST);
        impl_->write_l1_u32(0, BH_ARG0_ADDR, run_idx);
        impl_->write_l1_u32(0, BH_ARG1_ADDR, dram_delta);
        impl_->write_l1_u32(0, BH_GO_ADDR, seq);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        if (use_dma) {
            volatile uint32_t *done_ptr = reinterpret_cast<volatile uint32_t *>(impl_->dma_buf + BH_DMA_DONE_OFFSET);
            uint32_t spins = 0u;
            while (*done_ptr != seq) {
                if ((++spins & 0xFFFFu) == 0u) {
                    uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
                    if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                        uint32_t wp = impl_->read_l1_u32(0, BH_WAYPOINT_ADDR);
                        throw std::runtime_error("exec_run_batch_bf16(DMA) fail/timeout chip=" + std::to_string(id_) +
                                                 " run=" + std::to_string(run_idx) + " b=" + std::to_string(cur_b) +
                                                 " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
                    }
                }
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            if (consume_out_fn) {
                impl_->pf_dl_cache_buf.resize(out_bytes);
                std::memcpy(impl_->pf_dl_cache_buf.data(), impl_->dma_buf + dma_out_off, out_bytes);
                consume_out_fn(b0, cur_b, reinterpret_cast<const uint16_t *>(impl_->pf_dl_cache_buf.data()),
                               consume_ctx);
            } else {
                std::memcpy(y_out_bf16_batch + size_t(b0) * out_rows, impl_->dma_buf + dma_out_off, out_bytes);
            }
        } else {
            while (impl_->read_l1_u32(0, BH_SENTINEL_ADDR) != seq) {
                uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
                if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                    throw std::runtime_error("exec_run_batch_bf16(MMIO) fail/timeout chip=" + std::to_string(id_));
                }
            }
            if (consume_out_fn) {
                impl_->pf_dl_cache_buf.resize(out_bytes);
                read_tile_l1(0, BH_GATHER_ADDR, impl_->pf_dl_cache_buf.data(), out_bytes);
                consume_out_fn(b0, cur_b, reinterpret_cast<const uint16_t *>(impl_->pf_dl_cache_buf.data()),
                               consume_ctx);
            } else {
                read_tile_l1(0, BH_GATHER_ADDR, y_out_bf16_batch + size_t(b0) * out_rows, out_bytes);
            }
        }
    }
}

// M9c: Fused on-chip 2x wo_a -> 5-core pack_km -> K-sharded wo_b streaming chain (BH_CMD_STREAM_WO_CHAIN = 11u).
void BlackholeDevice::exec_stream_wo_chain_bf16(uint32_t run_a0, uint32_t run_a1, uint32_t run_b,
                                                const uint16_t *x_a0_bf16, const uint16_t *x_a1_bf16, uint32_t k_a,
                                                uint32_t out_rows_a,
                                                uint16_t *y_out_bf16, uint32_t out_rows_b, uint32_t batch_n,
                                                StreamWoChainFillFn fill_fn, void *fill_ctx,
                                                StreamConsumeOutFn consume_out_fn, void *consume_ctx) {
    if (batch_n == 0u || out_rows_a == 0u || out_rows_b == 0u) return;
    const uint32_t k_b = 2u * out_rows_a;
    if ((k_a % 64u) != 0u || (out_rows_a % 16u) != 0u || (k_b % 64u) != 0u || (out_rows_b % 16u) != 0u) {
        throw std::runtime_error("exec_stream_wo_chain_bf16 requires k_a%64==0, out_rows_a%16==0, 2*out_rows_a%64==0, out_rows_b%16==0");
    }
    if (run_a0 >= BH_MAX_EXT_RUNS || run_a1 >= BH_MAX_EXT_RUNS || run_b >= BH_MAX_EXT_RUNS) {
        throw std::runtime_error("exec_stream_wo_chain_bf16 run index out of range");
    }
    if (!fill_fn && (!x_a0_bf16 || !x_a1_bf16)) {
        throw std::runtime_error("exec_stream_wo_chain_bf16 requires x_a0/x_a1 pointers or fill_fn");
    }
    if (!consume_out_fn && !y_out_bf16) {
        throw std::runtime_error("exec_stream_wo_chain_bf16 requires y_out_bf16 or consume_out_fn");
    }

    const size_t n_tiles = coords_.size();
    const uint32_t a_strips = ((out_rows_a / 16u) + uint32_t(n_tiles) - 1u) / uint32_t(n_tiles);
    const uint32_t b_strips = ((out_rows_b / 16u) + uint32_t(n_tiles) - 1u) / uint32_t(n_tiles);
    const uint32_t max_tile_strips = std::max(a_strips, b_strips);
    const uint32_t cap_loc = (max_tile_strips > 0u) ? ((BH_OUTPUT_BYTES - 512u) / (max_tile_strips * 64u)) : 64u;
    const bool has_dma = (impl_->dma_buf != nullptr && impl_->dma_noc_addr != 0ull);
    const char *env_wc = std::getenv("BH_STREAM_WO_CHAIN");
    const bool allow_chain = !(env_wc && env_wc[0] == '0');

    if (allow_chain && has_dma && impl_->mcast_rect_count > 0u &&
        impl_->run_ksplit[run_a0] != 1u && impl_->run_ksplit[run_a1] != 1u && impl_->run_ksplit[run_b] != 1u) {
        BhStreamWoChainDesc cdesc{};
        uint32_t chosen_cb = 0u;
        uint32_t in_al_chosen = 0u;
        uint32_t out_al_chosen = 0u;
        for (uint32_t cand_b : {32u, 24u, 16u, 8u}) {
            if (cand_b > cap_loc) continue;
            const uint32_t g8 = (cand_b + 7u) >> 3;
            const uint32_t in_al = (g8 * k_a * 16u + 63u) & ~63u;
            const uint32_t oa_raw_al = (cand_b * k_b * 2u + 63u) & ~63u;
            const uint32_t oa_km_al = (g8 * k_b * 16u + 63u) & ~63u;
            const uint32_t out_al = (cand_b * out_rows_b * 2u + 63u) & ~63u;
            if (4u * in_al + 2u * out_al > BH_DMA_DONE_OFFSET) continue;
            const bool in0_in_input = (in_al <= BH_INPUT_BYTES) &&
                                      (in_al + oa_raw_al + oa_km_al + 2u * out_al <= BH_GATHER_BYTES);
            const bool both_in_gather = (2u * in_al + oa_raw_al + oa_km_al + 2u * out_al <= BH_GATHER_BYTES);
            if (!in0_in_input && !both_in_gather) continue;

            chosen_cb = cand_b;
            in_al_chosen = in_al;
            out_al_chosen = out_al;
            const bool use_km = km_packed_enabled(cand_b, a_strips, k_a);
            cdesc.run_a0 = run_a0;
            cdesc.run_a1 = run_a1;
            cdesc.run_b = run_b;
            cdesc.total_b = batch_n;
            cdesc.chunk_b = cand_b;
            cdesc.k_a = k_a;
            cdesc.out_rows_a = out_rows_a;
            cdesc.out_rows_b = out_rows_b;
            cdesc.flags = BH_BATCH_FLAG_OUT_BF16 | (use_km ? BH_BATCH_FLAG_KM_PACKED : BH_BATCH_FLAG_PACKED8);
            cdesc.sync_base = 0u;
            if (in0_in_input) {
                cdesc.l1_in[0] = BH_INPUT_ADDR;
                cdesc.l1_in[1] = BH_GATHER_ADDR;
                cdesc.l1_oa_raw = BH_GATHER_ADDR + in_al;
            } else {
                cdesc.l1_in[0] = BH_GATHER_ADDR;
                cdesc.l1_in[1] = BH_GATHER_ADDR + in_al;
                cdesc.l1_oa_raw = BH_GATHER_ADDR + 2u * in_al;
            }
            cdesc.l1_oa_km = cdesc.l1_oa_raw + oa_raw_al;
            cdesc.l1_out[0] = cdesc.l1_oa_km + oa_km_al;
            cdesc.l1_out[1] = cdesc.l1_out[0] + out_al;
            break;
        }

        if (chosen_cb > 0u) {
            const uint32_t num_chunks = (batch_n + chosen_cb - 1u) / chosen_cb;
            const bool use_km = (cdesc.flags & BH_BATCH_FLAG_KM_PACKED) != 0u;
            const uint32_t dma_in_a0[2] = {0u, 2u * in_al_chosen};
            const uint32_t dma_in_a1[2] = {in_al_chosen, 3u * in_al_chosen};
            const uint32_t dma_out[2] = {4u * in_al_chosen, 4u * in_al_chosen + out_al_chosen};

            auto pack_one = [&](const uint16_t *src_ptr, uint8_t *dst_ptr, uint32_t cb) {
                if (cb <= 1u) {
                    std::memcpy(dst_ptr, src_ptr, size_t(k_a) * sizeof(uint16_t));
                } else if (use_km && cb >= 9u) {
                    pack_x_bf16_km_fast(src_ptr, dst_ptr, cb, k_a);
                } else {
                    pack_x_bf16_8row(src_ptr, dst_ptr, cb, k_a);
                }
            };
            auto pack_chunk = [&](uint32_t c_idx, uint32_t slot) {
                const uint32_t b0 = c_idx * chosen_cb;
                const uint32_t cb = std::min(chosen_cb, batch_n - b0);
                const uint16_t *src0 = x_a0_bf16 ? (x_a0_bf16 + size_t(b0) * k_a) : nullptr;
                const uint16_t *src1 = x_a1_bf16 ? (x_a1_bf16 + size_t(b0) * k_a) : nullptr;
                if (fill_fn) {
                    impl_->pf_stream_in_buf.resize(size_t(cb) * k_a);
                    impl_->pf_stream_in_buf1.resize(size_t(cb) * k_a);
                    fill_fn(b0, cb, impl_->pf_stream_in_buf.data(), impl_->pf_stream_in_buf1.data(), fill_ctx);
                    src0 = impl_->pf_stream_in_buf.data();
                    src1 = impl_->pf_stream_in_buf1.data();
                }
                pack_one(src0, impl_->dma_buf + dma_in_a0[slot], cb);
                pack_one(src1, impl_->dma_buf + dma_in_a1[slot], cb);
            };

            pack_chunk(0u, 0u);
            if (num_chunks >= 2u) {
                pack_chunk(1u, 1u);
            }
            *reinterpret_cast<volatile uint32_t *>(impl_->dma_buf + BH_DMA_DONE_OFFSET + 16u) = 0u;
            *reinterpret_cast<volatile uint32_t *>(impl_->dma_buf + BH_DMA_DONE_OFFSET + 32u) = 0u;
            std::memcpy(impl_->dma_buf + BH_DMA_CMD_OFFSET, &cdesc, sizeof(cdesc));
            std::atomic_thread_fence(std::memory_order_release);

            const uint32_t seq = ++impl_->fast_seq;
            impl_->write_l1_u32(0, BH_PF_HOST_ACK_ADDR, 0u);
            impl_->write_l1_u32(0, BH_STREAM_IN_RDY_ADDR, std::min(2u, num_chunks));
            impl_->write_l1_u32(0, BH_ERROR_ADDR, 0u);
            impl_->write_l1_u32(0, BH_CMD_ADDR, BH_CMD_STREAM_WO_CHAIN);
            impl_->write_l1_u32(0, BH_ARG0_ADDR, 0u);
            impl_->write_l1_u32(0, BH_ARG1_ADDR, 0u);
            impl_->write_l1_u32(0, BH_GO_ADDR, seq);

            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
            for (uint32_t c = 0u; c < num_chunks; ++c) {
                const uint32_t slot = c & 1u;
                volatile uint32_t *slot_done = reinterpret_cast<volatile uint32_t *>(
                    impl_->dma_buf + BH_DMA_DONE_OFFSET + 16u + slot * 16u);
                uint32_t spins = 0u;
                while (*slot_done != c + 1u) {
                    if ((++spins & 0xFFFFu) == 0u) {
                        uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
                        if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                            uint32_t wp = impl_->read_l1_u32(0, BH_WAYPOINT_ADDR);
                            throw std::runtime_error("exec_stream_wo_chain(chunk) fail/timeout chip=" +
                                                     std::to_string(id_) + " c=" + std::to_string(c) +
                                                     " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
                        }
                    }
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint32_t b0 = c * chosen_cb;
                const uint32_t cb = std::min(chosen_cb, batch_n - b0);
                const size_t out_bytes = size_t(cb) * out_rows_b * sizeof(uint16_t);
                if (consume_out_fn) {
                    impl_->pf_dl_cache_buf.resize(out_bytes);
                    std::memcpy(impl_->pf_dl_cache_buf.data(), impl_->dma_buf + dma_out[slot], out_bytes);
                    impl_->write_l1_u32(0, BH_PF_HOST_ACK_ADDR, c + 1u);
                    if (c + 2u < num_chunks) {
                        pack_chunk(c + 2u, slot);
                        std::atomic_thread_fence(std::memory_order_release);
                        impl_->write_l1_u32(0, BH_STREAM_IN_RDY_ADDR, c + 3u);
                    }
                    consume_out_fn(b0, cb, reinterpret_cast<const uint16_t *>(impl_->pf_dl_cache_buf.data()),
                                   consume_ctx);
                } else {
                    std::memcpy(y_out_bf16 + size_t(b0) * out_rows_b,
                                impl_->dma_buf + dma_out[slot], out_bytes);
                    impl_->write_l1_u32(0, BH_PF_HOST_ACK_ADDR, c + 1u);
                    if (c + 2u < num_chunks) {
                        pack_chunk(c + 2u, slot);
                        std::atomic_thread_fence(std::memory_order_release);
                        impl_->write_l1_u32(0, BH_STREAM_IN_RDY_ADDR, c + 3u);
                    }
                }
            }
            volatile uint32_t *done_ptr = reinterpret_cast<volatile uint32_t *>(impl_->dma_buf + BH_DMA_DONE_OFFSET);
            uint32_t spins = 0u;
            while (*done_ptr != seq) {
                if ((++spins & 0xFFFFu) == 0u) {
                    uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
                    if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                        uint32_t wp = impl_->read_l1_u32(0, BH_WAYPOINT_ADDR);
                        throw std::runtime_error("exec_stream_wo_chain(done) fail/timeout chip=" +
                                                 std::to_string(id_) + " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
                    }
                }
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            return;
        }
    }

    // Fallback path (MMIO or non-standard dimensions): run separate A0, A1, concat, B.
    std::vector<uint16_t> xa0_tmp, xa1_tmp;
    const uint16_t *p0 = x_a0_bf16;
    const uint16_t *p1 = x_a1_bf16;
    if (fill_fn) {
        xa0_tmp.resize(size_t(batch_n) * k_a);
        xa1_tmp.resize(size_t(batch_n) * k_a);
        fill_fn(0u, batch_n, xa0_tmp.data(), xa1_tmp.data(), fill_ctx);
        p0 = xa0_tmp.data();
        p1 = xa1_tmp.data();
    }
    std::vector<uint16_t> oa0(size_t(batch_n) * out_rows_a);
    std::vector<uint16_t> oa1(size_t(batch_n) * out_rows_a);
    exec_run_batch_bf16(run_a0, p0, k_a, oa0.data(), out_rows_a, batch_n);
    exec_run_batch_bf16(run_a1, p1, k_a, oa1.data(), out_rows_a, batch_n);
    std::vector<uint16_t> oa_cat(size_t(batch_n) * k_b);
    for (uint32_t b = 0u; b < batch_n; ++b) {
        std::memcpy(oa_cat.data() + size_t(b) * k_b, oa0.data() + size_t(b) * out_rows_a,
                    size_t(out_rows_a) * sizeof(uint16_t));
        std::memcpy(oa_cat.data() + size_t(b) * k_b + out_rows_a, oa1.data() + size_t(b) * out_rows_a,
                    size_t(out_rows_a) * sizeof(uint16_t));
    }
    exec_run_batch_bf16_stream(run_b, oa_cat.data(), k_b, y_out_bf16, out_rows_b, batch_n, 0u,
                               nullptr, nullptr, consume_out_fn, consume_ctx);
}

namespace {
void run_expert_batch_dispatch(BlackholeDevice &dev, uint8_t *dma_buf, uint64_t dma_noc_addr, uint32_t &fast_seq,
                               uint32_t mcast_rect_count, size_t n_tiles, uint32_t chip_id,
                               auto read_u32, auto write_u32,
                               uint32_t run_gu, uint32_t run_dn, uint32_t n_ff_local,
                               const uint16_t *x_bf16_batch, uint32_t k_in, void *y_out_batch,
                               uint32_t out_rows, uint32_t batch_n,
                               uint32_t dram_delta_gu, uint32_t dram_delta_dn,
                               float swiglu_limit, bool out_bf16) {
    if (batch_n == 0u || out_rows == 0u) return;
    if (n_ff_local == 0u || (n_ff_local % 64u) != 0u || (k_in % 64u) != 0u || (out_rows % 16u) != 0u) {
        throw std::runtime_error("exec_expert_batch requires k_in%64==0, n_ff_local%64==0, out_rows%16==0");
    }
    const uint32_t out_elem_bytes = out_bf16 ? 2u : 4u;
    const uint32_t dn_strips = ((out_rows / 16u) + uint32_t(n_tiles) - 1u) / uint32_t(n_tiles);
    const uint32_t gu_strips = ((2u * n_ff_local / 16u) + uint32_t(n_tiles) - 1u) / uint32_t(n_tiles);
    const uint32_t max_tile_strips = std::max(dn_strips, gu_strips);
    const uint32_t cap_loc = (max_tile_strips > 0u) ? ((BH_OUTPUT_BYTES - 512u) / (max_tile_strips * 64u)) : 32u;
    const uint32_t cap_gu = BH_WIDE_OUT_MAX_BYTES / (2u * n_ff_local * 4u);
    const uint32_t cap_h = 0x10000u / (n_ff_local * 2u);
    const uint32_t cap_out_wide = BH_WIDE_OUT_MAX_BYTES / (out_rows * out_elem_bytes);
    const uint32_t cap_out_std = BH_GATHER_BYTES / (out_rows * out_elem_bytes);
    const uint32_t std_packed_b = std::min({32u, (BH_INPUT_BYTES / (k_in * 16u)) * 8u, cap_gu, cap_h, cap_out_std, cap_loc});
    const uint32_t wide_packed_b = std::min({32u, (BH_WIDE_IN_BYTES / (k_in * 16u)) * 8u, cap_gu, cap_h, cap_out_wide, cap_loc});
    const uint32_t std_unpacked_b = std::min({32u, BH_INPUT_BYTES / (k_in * 2u), cap_gu, cap_h, cap_out_std, cap_loc});

    uint32_t p8_min_b = (mcast_rect_count > 0u) ? 4u : 7u;
    if (const char *env_p8 = std::getenv("BH_PACKED8_MIN_B")) {
        int v = std::atoi(env_p8);
        if (v >= 2 && v <= 32) p8_min_b = uint32_t(v);
    }
    bool use_packed8 = false;
    bool use_wide_in = false;
    uint32_t max_b = std::max(1u, std_unpacked_b);
    if (batch_n >= p8_min_b && wide_packed_b >= p8_min_b && wide_packed_b > std_packed_b && batch_n > std_packed_b) {
        use_packed8 = true;
        use_wide_in = true;
        max_b = wide_packed_b;
    } else if (batch_n >= p8_min_b && std_packed_b >= p8_min_b) {
        use_packed8 = true;
        max_b = std_packed_b;
    }

    uint32_t lim_bits = 0u;
    if (swiglu_limit > 0.0f) {
        std::memcpy(&lim_bits, &swiglu_limit, 4u);
        lim_bits &= 0x7FFFFFFFu;
    }
    const bool use_dma = (dma_buf != nullptr && dma_noc_addr != 0ull);
    std::vector<uint8_t> mmio_pack_buf;
    uint8_t *out_bytes_ptr = static_cast<uint8_t *>(y_out_batch);

    for (uint32_t b0 = 0u; b0 < batch_n; b0 += max_b) {
        const uint32_t cur_b = std::min(max_b, batch_n - b0);
        const bool cur_packed8 = (cur_b >= 2u) && use_packed8 && (cur_b >= p8_min_b);
        const bool cur_wide_in = cur_packed8 && use_wide_in && (((cur_b + 7u) >> 3) * k_in * 16u > BH_INPUT_BYTES);
        const uint32_t in_bytes = cur_packed8 ? (((cur_b + 7u) >> 3) * k_in * 16u) : (cur_b * k_in * 2u);
        const uint32_t out_bytes = cur_b * out_rows * out_elem_bytes;
        const uint32_t dma_out_off = cur_wide_in ? BH_DMA_WIDE_OUT_OFFSET : BH_DMA_OUT_OFFSET;
        const uint32_t l1_in_addr = cur_wide_in ? BH_WIDE_IN_ADDR : BH_INPUT_ADDR;

        BhExpertBatchDesc desc{};
        desc.run_gu = uint16_t(run_gu);
        desc.run_dn = uint16_t(run_dn);
        desc.dram_delta_gu = dram_delta_gu;
        desc.dram_delta_dn = dram_delta_dn;
        desc.batch_n = cur_b;
        desc.out_rows = out_rows;
        desc.swiglu_lim_bits = lim_bits;
        desc.flags = (cur_packed8 ? BH_EXPB_FLAG_PACKED8_IN : 0u) |
                     (cur_wide_in ? BH_EXPB_FLAG_WIDE_IN : 0u) |
                     (out_bf16 ? BH_EXPB_FLAG_OUT_BF16 : 0u);

        const uint32_t seq = ++fast_seq;
        if (use_dma) {
            std::memcpy(dma_buf + BH_DMA_CMD_OFFSET, &desc, sizeof(desc));
            if (cur_packed8) {
                pack_x_bf16_8row(x_bf16_batch + size_t(b0) * k_in, dma_buf + BH_DMA_IN_OFFSET, cur_b, k_in);
            } else {
                std::memcpy(dma_buf + BH_DMA_IN_OFFSET, x_bf16_batch + size_t(b0) * k_in, in_bytes);
            }
            std::atomic_thread_fence(std::memory_order_release);
            write_u32(0, BH_HOST_OUT_BYTES_ADDR, out_bytes);
        } else {
            dev.write_tile_l1(0, BH_MOE_CMD_ADDR, &desc, sizeof(desc));
            if (cur_packed8) {
                mmio_pack_buf.resize(in_bytes);
                pack_x_bf16_8row(x_bf16_batch + size_t(b0) * k_in, mmio_pack_buf.data(), cur_b, k_in);
                dev.write_tile_l1(0, l1_in_addr, mmio_pack_buf.data(), in_bytes);
            } else {
                dev.write_tile_l1(0, l1_in_addr, x_bf16_batch + size_t(b0) * k_in, in_bytes);
            }
        }
        write_u32(0, BH_ERROR_ADDR, 0u);
        write_u32(0, BH_CMD_ADDR, BH_CMD_EXPERT_BATCH);
        write_u32(0, BH_ARG0_ADDR, 0u);
        write_u32(0, BH_ARG1_ADDR, 0u);
        write_u32(0, BH_GO_ADDR, seq);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        uint8_t *dst_ptr = out_bytes_ptr + size_t(b0) * out_rows * out_elem_bytes;
        if (use_dma) {
            volatile uint32_t *done_ptr = reinterpret_cast<volatile uint32_t *>(dma_buf + BH_DMA_DONE_OFFSET);
            uint32_t spins = 0u;
            while (*done_ptr != seq) {
                if ((++spins & 0xFFFFu) == 0u) {
                    uint32_t err = read_u32(0, BH_ERROR_ADDR);
                    if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                        uint32_t wp = read_u32(0, BH_WAYPOINT_ADDR);
                        throw std::runtime_error("exec_expert_batch(DMA) fail/timeout chip=" + std::to_string(chip_id) +
                                                 " b=" + std::to_string(cur_b) + " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
                    }
                }
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(dst_ptr, dma_buf + dma_out_off, out_bytes);
        } else {
            while (read_u32(0, BH_SENTINEL_ADDR) != seq) {
                uint32_t err = read_u32(0, BH_ERROR_ADDR);
                if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                    throw std::runtime_error("exec_expert_batch(MMIO) fail/timeout chip=" + std::to_string(chip_id));
                }
            }
            dev.read_tile_l1(0, BH_GATHER_ADDR, dst_ptr, out_bytes);
        }
    }
}
} // namespace

void BlackholeDevice::exec_expert_batch(uint32_t run_gu, uint32_t run_dn, const uint16_t *x_bf16_batch, uint32_t k_in,
                                        float *y_out_f32_batch, uint32_t out_rows, uint32_t batch_n,
                                        uint32_t dram_delta_gu, uint32_t dram_delta_dn, float swiglu_limit) {
    if (run_gu >= BH_MAX_EXT_RUNS || run_dn >= BH_MAX_EXT_RUNS) {
        throw std::runtime_error("exec_expert_batch run index out of range");
    }
    run_expert_batch_dispatch(
        *this, impl_->dma_buf, impl_->dma_noc_addr, impl_->fast_seq, impl_->mcast_rect_count, coords_.size(), id_,
        [this](size_t t, uint32_t a) { return impl_->read_l1_u32(t, a); },
        [this](size_t t, uint32_t a, uint32_t v) { impl_->write_l1_u32(t, a, v); },
        run_gu, run_dn, impl_->run_k[run_dn], x_bf16_batch, k_in, y_out_f32_batch, out_rows, batch_n,
        dram_delta_gu, dram_delta_dn, swiglu_limit, false);
}

void BlackholeDevice::exec_expert_batch_bf16(uint32_t run_gu, uint32_t run_dn, const uint16_t *x_bf16_batch,
                                             uint32_t k_in, uint16_t *y_out_bf16_batch, uint32_t out_rows,
                                             uint32_t batch_n, uint32_t dram_delta_gu, uint32_t dram_delta_dn,
                                             float swiglu_limit) {
    if (run_gu >= BH_MAX_EXT_RUNS || run_dn >= BH_MAX_EXT_RUNS) {
        throw std::runtime_error("exec_expert_batch_bf16 run index out of range");
    }
    run_expert_batch_dispatch(
        *this, impl_->dma_buf, impl_->dma_noc_addr, impl_->fast_seq, impl_->mcast_rect_count, coords_.size(), id_,
        [this](size_t t, uint32_t a) { return impl_->read_l1_u32(t, a); },
        [this](size_t t, uint32_t a, uint32_t v) { impl_->write_l1_u32(t, a, v); },
        run_gu, run_dn, impl_->run_k[run_dn], x_bf16_batch, k_in, y_out_bf16_batch, out_rows, batch_n,
        dram_delta_gu, dram_delta_dn, swiglu_limit, true);
}

namespace {
void run_moe_layer_dispatch(BlackholeDevice &dev, uint8_t *dma_buf, uint64_t dma_noc_addr, uint32_t &fast_seq,
                            const std::array<uint32_t, BH_MAX_EXT_RUNS> &run_k,
                            const std::array<uint8_t, BH_MAX_EXT_RUNS> &run_ksplit,
                            size_t n_tiles, uint32_t chip_id,
                            auto read_u32, auto write_u32,
                            const uint16_t *x_bf16, uint32_t num_tokens, uint32_t k_in,
                            const BhMoeExpertEntry *entries, uint32_t num_experts,
                            void *y_out, uint32_t out_rows,
                            bool accum_add, float swiglu_limit, bool out_bf16, uint32_t act_flags = 0u) {
    if (num_tokens == 0u || out_rows == 0u) {
        return;
    }
    const uint32_t out_elem_bytes = out_bf16 ? 2u : 4u;
    if (num_experts == 0u) {
        if (!accum_add) {
            std::memset(y_out, 0, size_t(num_tokens) * out_rows * out_elem_bytes);
        }
        return;
    }
    if ((k_in % 64u) != 0u || (out_rows % 16u) != 0u) {
        throw std::runtime_error("exec_moe_layer requires k_in % 64 == 0 and out_rows % 16 == 0");
    }

    uint32_t max_n_ff = 64u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        if (entries[e].run_gu >= BH_MAX_EXT_RUNS || entries[e].run_dn >= BH_MAX_EXT_RUNS) {
            throw std::runtime_error("exec_moe_layer run index exceeds BH_MAX_EXT_RUNS");
        }
        const uint32_t n_ff_e = run_k[entries[e].run_dn];
        if (n_ff_e > max_n_ff) {
            max_n_ff = n_ff_e;
        }
    }

    // M7a: Stably group entries by (ksplit_gu, run_gu, run_dn) so all HOT (BFP2) and COLD (TQ1_75) experts
    // run contiguously inside exec_moe_gu_wave / exec_moe_down_wave (2 Tensix configs instead of 50!).
    std::vector<BhMoeExpertEntry> sorted_entries;
    const BhMoeExpertEntry *base_entries = entries;
    const char *nosort = std::getenv("BH_MOE_NOSORT");
    if (num_experts > 1u && !(nosort && nosort[0] == '1')) {
        sorted_entries.assign(entries, entries + num_experts);
        std::stable_sort(sorted_entries.begin(), sorted_entries.end(),
                         [&](const BhMoeExpertEntry &a, const BhMoeExpertEntry &b) {
                             const uint8_t ka = run_ksplit[a.run_gu];
                             const uint8_t kb = run_ksplit[b.run_gu];
                             if (ka != kb) return ka < kb;
                             if (a.run_gu != b.run_gu) return a.run_gu > b.run_gu; // HOT (2046) before COLD (2044)
                             if (a.run_dn != b.run_dn) return a.run_dn > b.run_dn;
                             const uint8_t ma = (a.n_tok >= 2u) ? 1u : 0u;
                             const uint8_t mb = (b.n_tok >= 2u) ? 1u : 0u;
                             return ma > mb; // Keep 8-row vs 1-row modes contiguous (zero mid-wave reconfig!)
                         });
        base_entries = sorted_entries.data();
    }

    const uint32_t gu_mult = (act_flags & BH_MOE_FLAG_ACT_RELU2) ? 1u : 2u;
    const uint32_t dn_max_tile_strips = ((out_rows / 16u) + uint32_t(n_tiles) - 1u) / uint32_t(n_tiles);
    const uint32_t gu_max_tile_strips = ((gu_mult * max_n_ff / 16u) + uint32_t(n_tiles) - 1u) / uint32_t(n_tiles);
    const uint32_t cap_in_raw = BH_INPUT_BYTES / (k_in * 2u);
    // Avoid the cur_t=9 cliff where num_tokens > 8 disables 8-row SrcB xpack on K=5120!
    const uint32_t cap_in = (num_tokens > 8u && cap_in_raw > 8u && k_in * 16u <= BH_MOE_XPACK_BYTES) ? 8u : cap_in_raw;
    const uint32_t cap_out = BH_MOE_GATHER_MAX_BYTES / (out_rows * out_elem_bytes);
    const uint32_t cap_gu = BH_MOE_GU_BYTES / (gu_mult * max_n_ff * 4u);
    const uint32_t cap_h = BH_MOE_H_BYTES / (max_n_ff * 2u);
    const uint32_t cap_acc = (dn_max_tile_strips > 0u) ? (BH_MOE_ACC_BYTES / (dn_max_tile_strips * 64u)) : BH_MOE_MAX_TOKENS;
    const uint32_t cap_loc = (std::max(dn_max_tile_strips, gu_max_tile_strips) > 0u)
                                 ? ((BH_OUTPUT_BYTES - 64u) / (std::max(dn_max_tile_strips, gu_max_tile_strips) * 64u))
                                 : BH_MOE_MAX_TOKENS;
    const uint32_t max_t = std::min({BH_MOE_MAX_TOKENS, cap_in, cap_out, cap_gu, cap_h, cap_acc, cap_loc});
    if (max_t == 0u) {
        throw std::runtime_error("exec_moe_layer dimensions exceed L1 SRAM limits");
    }

    const bool use_dma = (dma_buf != nullptr && dma_noc_addr != 0ull);
    std::vector<BhMoeExpertEntry> win_entries;
    std::vector<float> tmp_out;
    uint8_t *out_bytes_base = static_cast<uint8_t *>(y_out);

    for (uint32_t t0 = 0u; t0 < num_tokens; t0 += max_t) {
        const uint32_t cur_t = std::min(max_t, num_tokens - t0);
        const uint32_t t1 = t0 + cur_t;
        const bool direct_window = (t0 == 0u && cur_t == num_tokens);

        const BhMoeExpertEntry *src_ptr = base_entries;
        uint32_t src_count = num_experts;
        if (!direct_window) {
            win_entries.clear();
            for (uint32_t e = 0u; e < num_experts; ++e) {
                BhMoeExpertEntry sub{};
                sub.run_gu = base_entries[e].run_gu;
                sub.run_dn = base_entries[e].run_dn;
                sub.dram_delta_gu = base_entries[e].dram_delta_gu;
                sub.dram_delta_dn = base_entries[e].dram_delta_dn;
                sub.flags = base_entries[e].flags;
                uint16_t cnt = 0u;
                for (uint32_t b = 0u; b < base_entries[e].n_tok; ++b) {
                    const uint32_t tok = base_entries[e].tok_idx[b];
                    if (tok >= t0 && tok < t1) {
                        sub.tok_idx[cnt] = uint8_t(tok - t0);
                        sub.weight[cnt] = base_entries[e].weight[b];
                        ++cnt;
                    }
                }
                if (cnt > 0u) {
                    sub.n_tok = cnt;
                    win_entries.push_back(sub);
                }
            }
            src_ptr = win_entries.data();
            src_count = uint32_t(win_entries.size());
        }

        const uint32_t win_elems = cur_t * out_rows;
        const uint32_t out_bytes = win_elems * out_elem_bytes;
        uint8_t *dst_win_bytes = out_bytes_base + size_t(t0) * out_rows * out_elem_bytes;
        if (src_count == 0u) {
            if (!accum_add) {
                std::memset(dst_win_bytes, 0, out_bytes);
            }
            continue;
        }

        const uint32_t in_bytes = cur_t * k_in * uint32_t(sizeof(uint16_t));
        for (uint32_t e0 = 0u; e0 < src_count; e0 += BH_MOE_MAX_EXPERTS) {
            const uint32_t cur_e = std::min(BH_MOE_MAX_EXPERTS, src_count - e0);
            const uint32_t cmd_bytes = uint32_t(sizeof(BhMoeLayerHeader)) + cur_e * uint32_t(sizeof(BhMoeExpertEntry));
            const bool is_last_chunk = (e0 + cur_e >= src_count);
            BhMoeLayerHeader hdr{};
            hdr.num_tokens = cur_t;
            hdr.num_experts = cur_e;
            hdr.k_in = k_in;
            hdr.out_rows = out_rows;
            hdr.flags = ((e0 == 0u) ? BH_MOE_FLAG_ACCUM_INIT : BH_MOE_FLAG_ACCUM_ADD) |
                        ((out_bf16 && is_last_chunk) ? BH_MOE_FLAG_OUT_BF16 : 0u) |
                        (act_flags & (BH_MOE_FLAG_ACT_SITU | BH_MOE_FLAG_ACT_RELU2));
            if (swiglu_limit > 0.0f) {
                uint32_t lim_bits = 0u;
                std::memcpy(&lim_bits, &swiglu_limit, sizeof(lim_bits));
                hdr.swiglu_lim_bits = lim_bits & 0x7FFFFFFFu;
            } else {
                hdr.swiglu_lim_bits = 0u;
            }

            const uint32_t seq = ++fast_seq;
            if (use_dma) {
                std::memcpy(dma_buf + BH_DMA_CMD_OFFSET, &hdr, sizeof(hdr));
                std::memcpy(dma_buf + BH_DMA_CMD_OFFSET + sizeof(hdr), src_ptr + e0,
                            size_t(cur_e) * sizeof(BhMoeExpertEntry));
                std::memcpy(dma_buf + BH_DMA_IN_OFFSET, x_bf16 + size_t(t0) * k_in, in_bytes);
                std::atomic_thread_fence(std::memory_order_release);
                write_u32(0, BH_HOST_OUT_BYTES_ADDR, out_bytes);
            } else {
                dev.write_tile_l1(0, BH_MOE_CMD_ADDR, &hdr, sizeof(hdr));
                dev.write_tile_l1(0, BH_MOE_CMD_ADDR + uint32_t(sizeof(hdr)), src_ptr + e0,
                                  size_t(cur_e) * sizeof(BhMoeExpertEntry));
                dev.write_tile_l1(0, BH_INPUT_ADDR, x_bf16 + size_t(t0) * k_in, in_bytes);
            }
            write_u32(0, BH_ERROR_ADDR, 0u);
            write_u32(0, BH_CMD_ADDR, BH_CMD_MOE_LAYER);
            write_u32(0, BH_ARG0_ADDR, cmd_bytes);
            write_u32(0, BH_ARG1_ADDR, 0u);
            write_u32(0, BH_GO_ADDR, seq);

            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            if (use_dma) {
                volatile uint32_t *done_ptr =
                    reinterpret_cast<volatile uint32_t *>(dma_buf + BH_DMA_DONE_OFFSET);
                uint32_t spins = 0u;
                while (*done_ptr != seq) {
                    if ((++spins & 0xFFFFu) == 0u) {
                        uint32_t err = read_u32(0, BH_ERROR_ADDR);
                        if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                            uint32_t wp = read_u32(0, BH_WAYPOINT_ADDR);
                            throw std::runtime_error("exec_moe_layer(DMA) fail/timeout chip=" + std::to_string(chip_id) +
                                                     " T=" + std::to_string(cur_t) + " E=" + std::to_string(cur_e) +
                                                     " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
                        }
                    }
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                if (is_last_chunk) {
                    if (out_bf16 || !accum_add) {
                        std::memcpy(dst_win_bytes, dma_buf + BH_DMA_OUT_OFFSET, out_bytes);
                    } else {
                        const float *src_f = reinterpret_cast<const float *>(dma_buf + BH_DMA_OUT_OFFSET);
                        float *dst_f = reinterpret_cast<float *>(dst_win_bytes);
                        for (uint32_t i = 0u; i < win_elems; ++i) dst_f[i] += src_f[i];
                    }
                }
            } else {
                while (read_u32(0, BH_SENTINEL_ADDR) != seq) {
                    uint32_t err = read_u32(0, BH_ERROR_ADDR);
                    if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                        uint32_t wp = read_u32(0, BH_WAYPOINT_ADDR);
                        throw std::runtime_error("exec_moe_layer(MMIO) fail/timeout chip=" + std::to_string(chip_id) +
                                                 " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
                    }
                }
                if (is_last_chunk) {
                    if (out_bf16 || !accum_add) {
                        dev.read_tile_l1(0, BH_GATHER_ADDR, dst_win_bytes, out_bytes);
                    } else {
                        tmp_out.resize(win_elems);
                        dev.read_tile_l1(0, BH_GATHER_ADDR, tmp_out.data(), out_bytes);
                        float *dst_f = reinterpret_cast<float *>(dst_win_bytes);
                        for (uint32_t i = 0u; i < win_elems; ++i) dst_f[i] += tmp_out[i];
                    }
                }
            }
        }
    }
}
} // namespace

void BlackholeDevice::exec_moe_layer(const uint16_t *x_bf16, uint32_t num_tokens, uint32_t k_in,
                                     const BhMoeExpertEntry *entries, uint32_t num_experts,
                                     float *y_out_f32, uint32_t out_rows,
                                     bool accum_add, float swiglu_limit, uint32_t act_flags) {
    run_moe_layer_dispatch(
        *this, impl_->dma_buf, impl_->dma_noc_addr, impl_->fast_seq, impl_->run_k, impl_->run_ksplit,
        coords_.size(), id_,
        [this](size_t t, uint32_t a) { return impl_->read_l1_u32(t, a); },
        [this](size_t t, uint32_t a, uint32_t v) { impl_->write_l1_u32(t, a, v); },
        x_bf16, num_tokens, k_in, entries, num_experts, y_out_f32, out_rows, accum_add, swiglu_limit, false, act_flags);
}

void BlackholeDevice::exec_moe_layer_bf16(const uint16_t *x_bf16, uint32_t num_tokens, uint32_t k_in,
                                          const BhMoeExpertEntry *entries, uint32_t num_experts,
                                          uint16_t *y_out_bf16, uint32_t out_rows,
                                          float swiglu_limit, uint32_t act_flags) {
    run_moe_layer_dispatch(
        *this, impl_->dma_buf, impl_->dma_noc_addr, impl_->fast_seq, impl_->run_k, impl_->run_ksplit,
        coords_.size(), id_,
        [this](size_t t, uint32_t a) { return impl_->read_l1_u32(t, a); },
        [this](size_t t, uint32_t a, uint32_t v) { impl_->write_l1_u32(t, a, v); },
        x_bf16, num_tokens, k_in, entries, num_experts, y_out_bf16, out_rows, false, swiglu_limit, true, act_flags);
}

void BlackholeDevice::exec_prefill_moe_layer_bf16(uint64_t dram_scratch_base, uint64_t dram_scratch_bytes,
                                                  const uint16_t *x_bf16, uint32_t num_tokens, uint32_t k_in,
                                                  const BhPrefillMoeEntry *entries, uint32_t num_experts,
                                                  const uint16_t *tok_ids, const float *weights, uint32_t total_pairs,
                                                  uint16_t *y_out_bf16, uint32_t out_rows,
                                                  float swiglu_limit) {
    if (num_tokens == 0u || out_rows == 0u) return;
    if (num_experts == 0u) {
        std::memset(y_out_bf16, 0, size_t(num_tokens) * out_rows * sizeof(uint16_t));
        return;
    }
    if ((k_in % 64u) != 0u || (out_rows % 16u) != 0u) {
        throw std::runtime_error("exec_prefill_moe_layer_bf16 requires k_in%64==0 and out_rows%16==0");
    }
    if ((dram_scratch_base & 63ull) != 0ull || dram_scratch_base + dram_scratch_bytes > BH_DRAM_CHANNEL_BYTES) {
        throw std::runtime_error("exec_prefill_moe_layer_bf16 dram_scratch out of bounds or unaligned");
    }
    for (uint32_t e = 0u; e < num_experts; ++e) {
        if (entries[e].run_gu >= BH_MAX_EXT_RUNS || entries[e].run_dn >= BH_MAX_EXT_RUNS) {
            throw std::runtime_error("exec_prefill_moe_layer_bf16 run index out of range");
        }
        if (entries[e].pair_offset + entries[e].n_tok > total_pairs) {
            throw std::runtime_error("exec_prefill_moe_layer_bf16 pair range exceeds total_pairs");
        }
    }

    const size_t n_tiles = coords_.size();
    const uint32_t total_strips = out_rows / 16u;
    const uint32_t base_s = total_strips / uint32_t(n_tiles);
    const uint32_t rem_s = total_strips % uint32_t(n_tiles);
    std::array<uint32_t, BH_DRAM_CHANNELS> ch_y_row_f32{};
    std::array<uint32_t, BH_DRAM_CHANNELS> ch_y_row_bf16{};
    for (size_t t = 0; t < n_tiles; ++t) {
        const uint32_t ts = base_s + (t < rem_s ? 1u : 0u);
        ch_y_row_f32[t & 7u] += ts * 64u;
        ch_y_row_bf16[t & 7u] += ((ts * 32u) + 63u) & ~63u;
    }
    uint32_t max_ch_y_row_f32 = 0u, max_ch_y_row_bf16 = 0u;
    for (uint32_t ch = 0u; ch < BH_DRAM_CHANNELS; ++ch) {
        max_ch_y_row_f32 = std::max(max_ch_y_row_f32, ch_y_row_f32[ch]);
        max_ch_y_row_bf16 = std::max(max_ch_y_row_bf16, ch_y_row_bf16[ch]);
    }

    // M8b: Tile-local GDDR6 x partition matching device my_kc/ch_kc_prefix (100% local DRAM channel reads!)
    const uint32_t k_chunks = k_in / 32u;
    const uint32_t kc_base = k_chunks / uint32_t(n_tiles);
    const uint32_t kc_rem = k_chunks % uint32_t(n_tiles);
    std::array<uint32_t, BH_DRAM_CHANNELS> ch_kc_tot{};
    std::vector<uint32_t> tile_kc_prefix(n_tiles, 0u);
    for (size_t t = 0; t < n_tiles; ++t) {
        const uint32_t ch = uint32_t(t & 7u);
        tile_kc_prefix[t] = ch_kc_tot[ch];
        ch_kc_tot[ch] += kc_base + (t < kc_rem ? 1u : 0u);
    }
    uint32_t max_ch_kc = 0u;
    for (uint32_t ck : ch_kc_tot) max_ch_kc = std::max(max_ch_kc, ck);

    auto calc_x_ch = [&](uint32_t t_cnt) -> uint64_t {
        return (uint64_t(max_ch_kc) * uint64_t(t_cnt) * 64ull + 63ull) & ~63ull;
    };
    auto calc_meta = [&](uint32_t e_cnt, uint32_t p_cnt) -> uint64_t {
        const uint64_t eb = (uint64_t(e_cnt) * sizeof(BhPrefillMoeEntry) + 63ull) & ~63ull;
        const uint64_t tb = (uint64_t(p_cnt) * sizeof(uint16_t) + 63ull) & ~63ull;
        const uint64_t wb = (uint64_t(p_cnt) * sizeof(float) + 63ull) & ~63ull;
        return eb + tb + wb;
    };

    const uint32_t chunk_e_cap = std::min(num_experts, BH_PF_MOE_MAX_EXPERTS);
    const uint32_t max_tile_strips = (total_strips + uint32_t(n_tiles) - 1u) / uint32_t(n_tiles);
    const char *env_yl1 = std::getenv("BH_PF_Y_L1");
    bool use_y_l1 = !(env_yl1 && env_yl1[0] == '0');
    uint32_t yl1_min_sub = 48u;
    if (const char *env_ms = std::getenv("BH_PF_Y_L1_MIN_SUB")) {
        int v = std::atoi(env_ms);
        if (v >= 16 && v <= 64) yl1_min_sub = uint32_t(v);
    }
    const char *env_nosub64 = std::getenv("BH_PF_NO_SUB64");
    const bool force_nosub64 = (env_nosub64 && env_nosub64[0] == '1');
    if (force_nosub64) yl1_min_sub = std::min(yl1_min_sub, 32u);

    const char *env_ybf16 = std::getenv("BH_PF_Y_BF16");
    bool use_y_bf16 = false;
    if (env_ybf16 && env_ybf16[0] == '1') {
        use_y_bf16 = true;
    } else if (env_ybf16 && env_ybf16[0] == '0') {
        use_y_bf16 = false;
    } else if (use_y_l1) {
        // M10a auto policy: keep exact FP32 L1 Y while SUB_B >= yl1_min_sub (T <= 1536), switch to BF16 L1 Y for T > 1536!
        use_y_bf16 = (bh_pf_y_l1_sub_lim(num_tokens, max_tile_strips, k_in, false) < yl1_min_sub);
    } else {
        const uint64_t need_f32 = calc_x_ch(num_tokens) +
                                  uint64_t(max_ch_y_row_f32) * uint64_t(num_tokens) +
                                  calc_meta(chunk_e_cap, total_pairs);
        use_y_bf16 = (need_f32 > dram_scratch_bytes);
    }

    if (use_y_l1) {
        const uint32_t test_flags = BH_PF_MOE_FLAG_Y_L1 | (use_y_bf16 ? BH_PF_MOE_FLAG_Y_BF16 : 0u);
        if (bh_pf_y_l1_sub_lim(1u, max_tile_strips, k_in, use_y_bf16) < 32u ||
            bh_pf_dl_burst_t(1u, out_rows, uint32_t(n_tiles), test_flags) < 1u) {
            use_y_l1 = false;
        }
    }

    const uint32_t max_ch_y_row = use_y_l1 ? 0u : (use_y_bf16 ? max_ch_y_row_bf16 : max_ch_y_row_f32);
    auto calc_y_ch = [&](uint32_t t_cnt) -> uint64_t {
        return uint64_t(max_ch_y_row) * uint64_t(t_cnt);
    };

    uint32_t yl1_cap_t = num_tokens;
    if (use_y_l1) {
        const uint32_t test_flags = BH_PF_MOE_FLAG_Y_L1 | (use_y_bf16 ? BH_PF_MOE_FLAG_Y_BF16 : 0u);
        uint32_t lo = 1u, hi = num_tokens;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo + 1u) >> 1);
            if (bh_pf_y_l1_sub_lim(mid, max_tile_strips, k_in, use_y_bf16) >= yl1_min_sub &&
                bh_pf_dl_burst_t(mid, out_rows, uint32_t(n_tiles), test_flags) >= 1u) {
                lo = mid;
            } else {
                hi = mid - 1u;
            }
        }
        yl1_cap_t = lo;
    }

    uint32_t max_slab_t = std::min(num_tokens, yl1_cap_t);
    if (calc_x_ch(max_slab_t) + calc_y_ch(max_slab_t) + calc_meta(chunk_e_cap, total_pairs) > dram_scratch_bytes) {
        const uint64_t est_k = std::max<uint64_t>(8ull, (uint64_t(total_pairs) + num_tokens - 1ull) / num_tokens + 2ull);
        const uint64_t e_bytes = (uint64_t(chunk_e_cap) * sizeof(BhPrefillMoeEntry) + 63ull) & ~63ull;
        uint32_t lo = 1u, hi = max_slab_t;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo + 1u) >> 1);
            const uint64_t need = calc_x_ch(mid) + calc_y_ch(mid) + e_bytes + ((uint64_t(mid) * est_k * 6ull + 256ull) & ~63ull);
            if (need <= dram_scratch_bytes) lo = mid;
            else hi = mid - 1u;
        }
        max_slab_t = (lo >= 8u) ? (lo & ~7u) : lo;
        if (max_slab_t == 0u) {
            throw std::runtime_error("exec_prefill_moe_layer_bf16 dram_scratch_bytes too small for even 1 token");
        }
    }
    if (max_slab_t < num_tokens) {
        // Balance multi-slab splits evenly (e.g. T=4096 -> 2048+2048 SUB56, T=8192 -> 2731+2731+2730 SUB48)!
        const uint32_t n_slabs = (num_tokens + max_slab_t - 1u) / max_slab_t;
        max_slab_t = (num_tokens + n_slabs - 1u) / n_slabs;
    }

    uint32_t lim_bits = 0u;
    if (swiglu_limit > 0.0f) {
        std::memcpy(&lim_bits, &swiglu_limit, 4u);
        lim_bits &= 0x7FFFFFFFu;
    }

    const bool use_dma = (impl_->dma_buf != nullptr && impl_->dma_noc_addr != 0ull);
    const size_t row_bytes = size_t(k_in) * sizeof(uint16_t);
    const char *env_nosteal = std::getenv("BH_PF_DN_STEAL_DISABLE");
    const uint32_t no_steal_flag = (env_nosteal && env_nosteal[0] == '1') ? BH_PF_MOE_FLAG_NO_STEAL : 0u;
    const char *env_nowc = std::getenv("BH_PF_NO_WCACHE");
    const char *env_direct_dma = std::getenv("BH_PF_DIRECT_DMA");
    const bool want_direct_dma = !(env_direct_dma && env_direct_dma[0] == '0');
    const uint32_t extra_pf_flags = no_steal_flag |
                                    (use_y_bf16 ? BH_PF_MOE_FLAG_Y_BF16 : 0u) |
                                    (use_y_l1 ? BH_PF_MOE_FLAG_Y_L1 : 0u) |
                                    ((env_nowc && env_nowc[0] == '1') ? BH_PF_MOE_FLAG_NO_WCACHE : 0u) |
                                    (force_nosub64 ? BH_PF_MOE_FLAG_NO_SUB64 : 0u) |
                                    ((use_dma && want_direct_dma) ? BH_PF_MOE_FLAG_DIRECT_DMA : 0u);
    std::vector<BhPrefillMoeEntry> slab_entries;
    std::vector<uint16_t> slab_tok_ids;
    std::vector<float> slab_weights;
    std::vector<uint8_t> &dl_cache_buf = impl_->pf_dl_cache_buf;

    // Precompute tile out_off & strip count for L2-cached tile-major -> row-major detile
    std::vector<uint32_t> tile_out_byte_off(n_tiles, 0u);
    std::vector<uint32_t> tile_bf16_bytes(n_tiles, 0u);
    {
        uint32_t s_cur = 0u;
        for (size_t t = 0; t < n_tiles; ++t) {
            const uint32_t ts = base_s + (t < rem_s ? 1u : 0u);
            tile_out_byte_off[t] = s_cur * 32u;
            tile_bf16_bytes[t] = ts * 32u;
            s_cur += ts;
        }
    }

    auto detile_tile_major_bf16 = [&](const uint8_t *src_u8, uint16_t *dst_y, uint32_t nb) {
        uint8_t *dst_u8 = reinterpret_cast<uint8_t *>(dst_y);
        const size_t out_row_bytes = size_t(out_rows) * 2u;
        for (uint32_t b = 0u; b < nb; ++b) {
            uint8_t *dptr = dst_u8 + size_t(b) * out_row_bytes;
            for (size_t t = 0; t < n_tiles; ++t) {
                const uint32_t tb = tile_bf16_bytes[t];
                if (tb == 0u) continue;
                const uint8_t *sptr = src_u8 + size_t(tile_out_byte_off[t]) * nb + size_t(b) * tb;
#if defined(__AVX2__)
                if (tb == 96u) {
                    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sptr + 0));
                    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sptr + 32));
                    __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sptr + 64));
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dptr + 0), v0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dptr + 32), v1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dptr + 64), v2);
                } else if (tb == 64u) {
                    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sptr + 0));
                    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sptr + 32));
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dptr + 0), v0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dptr + 32), v1);
                } else {
                    std::memcpy(dptr, sptr, tb);
                }
#else
                std::memcpy(dptr, sptr, tb);
#endif
                dptr += tb;
            }
        }
    };

    for (uint32_t t0 = 0u; t0 < num_tokens; t0 += max_slab_t) {
        const uint32_t cur_t = std::min(max_slab_t, num_tokens - t0);
        const uint32_t t1 = t0 + cur_t;
        const bool direct_slab = (t0 == 0u && cur_t == num_tokens);

        const uint16_t *cur_tok_ptr = tok_ids;
        const float *cur_wt_ptr = weights;
        uint32_t cur_total_pairs = total_pairs;

        slab_entries.clear();
        if (direct_slab) {
            for (uint32_t e = 0u; e < num_experts; ++e) {
                if (entries[e].n_tok > 0u) slab_entries.push_back(entries[e]);
            }
        } else {
            slab_tok_ids.clear();
            slab_weights.clear();
            for (uint32_t e = 0u; e < num_experts; ++e) {
                const uint32_t p0 = entries[e].pair_offset;
                const uint32_t pe = p0 + entries[e].n_tok;
                const uint32_t new_p0 = uint32_t(slab_tok_ids.size());
                for (uint32_t p = p0; p < pe; ++p) {
                    const uint32_t tok = tok_ids[p];
                    if (tok >= t0 && tok < t1) {
                        slab_tok_ids.push_back(uint16_t(tok - t0));
                        slab_weights.push_back(weights[p]);
                    }
                }
                const uint32_t cnt = uint32_t(slab_tok_ids.size()) - new_p0;
                if (cnt > 0u) {
                    BhPrefillMoeEntry sub = entries[e];
                    sub.pair_offset = new_p0;
                    sub.n_tok = cnt;
                    slab_entries.push_back(sub);
                }
            }
            cur_tok_ptr = slab_tok_ids.data();
            cur_wt_ptr = slab_weights.data();
            cur_total_pairs = uint32_t(slab_tok_ids.size());
        }

        if (slab_entries.empty()) {
            std::memset(y_out_bf16 + size_t(t0) * out_rows, 0, size_t(cur_t) * out_rows * sizeof(uint16_t));
            continue;
        }

        // Group experts by (run_gu, run_dn) so HOT (BFP2) and COLD (TQ1) run contiguously
        std::stable_sort(slab_entries.begin(), slab_entries.end(),
                         [](const BhPrefillMoeEntry &a, const BhPrefillMoeEntry &b) {
                             if (a.run_gu != b.run_gu) return a.run_gu > b.run_gu;
                             return a.run_dn > b.run_dn;
                         });

        const uint64_t x_ch_bytes = calc_x_ch(cur_t);
        const uint64_t y_ch_bytes = calc_y_ch(cur_t);
        const uint64_t y_dram_off = x_ch_bytes;
        const uint64_t entries_dram_off = (y_dram_off + y_ch_bytes + 63ull) & ~63ull;
        const uint64_t tok_ids_dram_off =
            (entries_dram_off + uint64_t(std::min<size_t>(slab_entries.size(), BH_PF_MOE_MAX_EXPERTS)) *
                                    sizeof(BhPrefillMoeEntry) +
             63ull) &
            ~63ull;
        const uint64_t weights_dram_off = (tok_ids_dram_off + uint64_t(cur_total_pairs) * sizeof(uint16_t) + 63ull) & ~63ull;
        const uint64_t total_need = weights_dram_off + ((uint64_t(cur_total_pairs) * sizeof(float) + 63ull) & ~63ull);
        if (total_need > dram_scratch_bytes) {
            throw std::runtime_error("exec_prefill_moe_layer_bf16 slab metadata exceeded dram_scratch_bytes (" +
                                     std::to_string(total_need) + " > " + std::to_string(dram_scratch_bytes) + ")");
        }

        // M8b-v3: Zero-alloc L2-tiled (TB=64) channel-grouped AVX-512 streaming directly into WC BAR4!
        // Eliminates 40 MiB/call mmap page faults + 120-stream 256/512 KiB power-of-2 cache-set aliasing.
        struct XChTile {
            uint8_t *dst_base;
            uint32_t src_off;
            uint32_t row_bytes;
        };
        std::vector<XChTile> x_ch_tiles;
        x_ch_tiles.reserve(n_tiles);
        for (uint32_t ch = 0u; ch < BH_DRAM_CHANNELS; ++ch) {
            uint8_t *ch_map = impl_->map4 + uint64_t(ch) * kBar4WindowBytes + dram_scratch_base;
            for (size_t t = ch; t < n_tiles; t += BH_DRAM_CHANNELS) {
                const uint32_t t_kc = kc_base + (t < kc_rem ? 1u : 0u);
                if (t_kc == 0u) continue;
                const uint32_t t_kc0 = uint32_t(t) * kc_base + uint32_t(std::min<size_t>(t, kc_rem));
                x_ch_tiles.push_back(XChTile{
                    ch_map + size_t(tile_kc_prefix[t]) * cur_t * 64u,
                    t_kc0 * 64u,
                    t_kc * 64u
                });
            }
        }
        const uint8_t *x_src_u8 = reinterpret_cast<const uint8_t *>(x_bf16 + size_t(t0) * k_in);
        constexpr uint32_t kXTileToks = 64u;
        for (uint32_t lt0 = 0u; lt0 < cur_t; lt0 += kXTileToks) {
            const uint32_t n = std::min(kXTileToks, cur_t - lt0);
            const uint8_t *blk_src = x_src_u8 + size_t(lt0) * row_bytes;
            for (const auto &td : x_ch_tiles) {
                const uint32_t rb = td.row_bytes;
                const uint8_t *sp = blk_src + td.src_off;
                uint8_t *dp = td.dst_base + size_t(lt0) * rb;
#if defined(__AVX512F__)
                if ((reinterpret_cast<uintptr_t>(dp) & 63u) == 0u) {
                    if (rb == 128u) {
                        for (uint32_t i = 0u; i < n; ++i) {
                            __m512i v0 = _mm512_loadu_si512(sp);
                            __m512i v1 = _mm512_loadu_si512(sp + 64);
                            _mm512_stream_si512(reinterpret_cast<__m512i *>(dp), v0);
                            _mm512_stream_si512(reinterpret_cast<__m512i *>(dp + 64), v1);
                            sp += row_bytes;
                            dp += 128u;
                        }
                    } else if (rb == 64u) {
                        for (uint32_t i = 0u; i < n; ++i) {
                            __m512i v0 = _mm512_loadu_si512(sp);
                            _mm512_stream_si512(reinterpret_cast<__m512i *>(dp), v0);
                            sp += row_bytes;
                            dp += 64u;
                        }
                    } else {
                        for (uint32_t i = 0u; i < n; ++i) {
                            for (uint32_t o = 0u; o < rb; o += 64u) {
                                __m512i v = _mm512_loadu_si512(sp + o);
                                _mm512_stream_si512(reinterpret_cast<__m512i *>(dp + o), v);
                            }
                            sp += row_bytes;
                            dp += rb;
                        }
                    }
                    continue;
                }
#elif defined(__AVX2__)
                if ((reinterpret_cast<uintptr_t>(dp) & 31u) == 0u) {
                    for (uint32_t i = 0u; i < n; ++i) {
                        for (uint32_t o = 0u; o < rb; o += 32u) {
                            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + o));
                            _mm256_stream_si256(reinterpret_cast<__m256i *>(dp + o), v);
                        }
                        sp += row_bytes;
                        dp += rb;
                    }
                    continue;
                }
#endif
                for (uint32_t i = 0u; i < n; ++i) {
                    std::memcpy(dp, sp, rb);
                    sp += row_bytes;
                    dp += rb;
                }
            }
        }
#if defined(__AVX512F__) || defined(__AVX2__)
        _mm_sfence();
#endif
        // Upload tok_ids and weights once per slab to Ch 0 GDDR6
        uint8_t *ch0_base = impl_->map4 + dram_scratch_base;
        if (cur_total_pairs > 0u) {
            std::memcpy(ch0_base + tok_ids_dram_off, cur_tok_ptr, size_t(cur_total_pairs) * sizeof(uint16_t));
            std::memcpy(ch0_base + weights_dram_off, cur_wt_ptr, size_t(cur_total_pairs) * sizeof(float));
        }

        for (size_t e0 = 0u; e0 < slab_entries.size(); e0 += BH_PF_MOE_MAX_EXPERTS) {
            const uint32_t cur_e = uint32_t(std::min<size_t>(BH_PF_MOE_MAX_EXPERTS, slab_entries.size() - e0));
            const bool is_last_chunk = (e0 + cur_e >= slab_entries.size());
            std::memcpy(ch0_base + entries_dram_off, slab_entries.data() + e0,
                        size_t(cur_e) * sizeof(BhPrefillMoeEntry));
            fence_after_mmio_write();

            BhPrefillMoeHeader hdr{};
            hdr.num_tokens = cur_t;
            hdr.num_experts = cur_e;
            hdr.k_in = k_in;
            hdr.out_rows = out_rows;
            hdr.swiglu_lim_bits = lim_bits;
            hdr.flags = ((e0 > 0u) ? BH_PF_MOE_FLAG_ACCUM_ADD : 0u) |
                        (is_last_chunk ? BH_PF_MOE_FLAG_OUT_BF16 : BH_PF_MOE_FLAG_SKIP_READ) |
                        extra_pf_flags;
            hdr.dram_scratch_base = uint32_t(dram_scratch_base);
            hdr.y_dram_off = uint32_t(y_dram_off);
            hdr.entries_dram_off = uint32_t(entries_dram_off);
            hdr.tok_ids_dram_off = uint32_t(tok_ids_dram_off);
            hdr.weights_dram_off = uint32_t(weights_dram_off);
            hdr.sync_base = 0u;

            const uint32_t seq = ++impl_->fast_seq;
            impl_->write_l1_u32(0, BH_PF_HOST_ACK_ADDR, 0u);
            if (use_dma) {
                *reinterpret_cast<volatile uint32_t *>(impl_->dma_buf + BH_DMA_DONE_OFFSET + 16u) = 0u;
                *reinterpret_cast<volatile uint32_t *>(impl_->dma_buf + BH_DMA_DONE_OFFSET + 32u) = 0u;
                std::memcpy(impl_->dma_buf + BH_DMA_CMD_OFFSET, &hdr, sizeof(hdr));
                std::atomic_thread_fence(std::memory_order_release);
            } else {
                write_tile_l1(0, BH_MOE_CMD_ADDR, &hdr, sizeof(hdr));
            }
            impl_->write_l1_u32(0, BH_ERROR_ADDR, 0u);
            impl_->write_l1_u32(0, BH_CMD_ADDR, BH_CMD_PREFILL_MOE);
            impl_->write_l1_u32(0, BH_ARG0_ADDR, 0u);
            impl_->write_l1_u32(0, BH_ARG1_ADDR, 0u);
            impl_->write_l1_u32(0, BH_GO_ADDR, seq);

            const uint32_t burst_t = bh_pf_dl_burst_t(cur_t, out_rows, uint32_t(n_tiles), hdr.flags);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            if (is_last_chunk) {
                uint32_t burst = 0u;
                for (uint32_t tb0 = 0u; tb0 < cur_t; tb0 += burst_t, ++burst) {
                    const uint32_t nb = std::min(burst_t, cur_t - tb0);
                    const uint32_t burst_bytes = nb * out_rows * uint32_t(sizeof(uint16_t));
                    uint16_t *dst_y = y_out_bf16 + size_t(t0 + tb0) * out_rows;
                    if (use_dma) {
                        const uint32_t slot = burst & 1u;
                        volatile uint32_t *slot_done = reinterpret_cast<volatile uint32_t *>(
                            impl_->dma_buf + BH_DMA_DONE_OFFSET + 16u + slot * 16u);
                        uint32_t spins = 0u;
                        while (*slot_done != burst + 1u) {
                            if ((++spins & 0xFFFFu) == 0u) {
                                uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
                                if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                                    uint32_t wp = impl_->read_l1_u32(0, BH_WAYPOINT_ADDR);
                                    throw std::runtime_error("exec_prefill_moe(DMA burst) fail/timeout chip=" +
                                                             std::to_string(id_) + " burst=" + std::to_string(burst) +
                                                             " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
                                }
                            }
                        }
                        std::atomic_thread_fence(std::memory_order_acquire);
                        // Fast sequential copy out of uncached DMA buf + IMMEDIATE ACK, then L2-hot detile overlapped with next burst!
                        dl_cache_buf.resize(burst_bytes);
                        std::memcpy(dl_cache_buf.data(), impl_->dma_buf + (slot ? 0x60000u : 0x00000u), burst_bytes);
                        impl_->write_l1_u32(0, BH_PF_HOST_ACK_ADDR, burst + 1u);
                        detile_tile_major_bf16(dl_cache_buf.data(), dst_y, nb);
                    } else {
                        while (impl_->read_l1_u32(0, BH_ARG1_ADDR) != burst + 1u) {
                            uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
                            if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                                throw std::runtime_error("exec_prefill_moe(MMIO burst) fail/timeout chip=" +
                                                         std::to_string(id_) + " err=0x" + hex32(err));
                            }
                        }
                        dl_cache_buf.resize(burst_bytes);
                        read_tile_l1(0, BH_GATHER_ADDR, dl_cache_buf.data(), burst_bytes);
                        impl_->write_l1_u32(0, BH_PF_HOST_ACK_ADDR, burst + 1u);
                        detile_tile_major_bf16(dl_cache_buf.data(), dst_y, nb);
                    }
                }
            }

            if (use_dma) {
                volatile uint32_t *done_ptr =
                    reinterpret_cast<volatile uint32_t *>(impl_->dma_buf + BH_DMA_DONE_OFFSET);
                uint32_t spins = 0u;
                while (*done_ptr != seq) {
                    if ((++spins & 0xFFFFu) == 0u) {
                        uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
                        if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                            uint32_t wp = impl_->read_l1_u32(0, BH_WAYPOINT_ADDR);
                            throw std::runtime_error("exec_prefill_moe(DMA done) fail/timeout chip=" +
                                                     std::to_string(id_) + " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
                        }
                    }
                }
                std::atomic_thread_fence(std::memory_order_acquire);
            } else {
                while (impl_->read_l1_u32(0, BH_SENTINEL_ADDR) != seq) {
                    uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
                    if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                        throw std::runtime_error("exec_prefill_moe(MMIO done) fail/timeout chip=" +
                                                 std::to_string(id_) + " err=0x" + hex32(err));
                    }
                }
            }
        }
    }
}

uint32_t BlackholeDevice::upload_index_keys_bf16(uint64_t dram_scratch_base, uint64_t dram_scratch_bytes,
                                                 const BhIndexKeyShadow &shadow) {
    const size_t n_tiles = coords_.size();
    if (shadow.n_tiles != n_tiles || shadow.tile_bf16.size() != n_tiles) {
        throw std::runtime_error("upload_index_keys_bf16 shadow tile count mismatch");
    }
    if ((dram_scratch_base & 63ull) != 0ull || dram_scratch_base + dram_scratch_bytes > BH_DRAM_CHANNEL_BYTES) {
        throw std::runtime_error("upload_index_keys_bf16 dram_scratch out of bounds or unaligned");
    }
    if (shadow.k_len_packed == 0u || shadow.n_strips_chip == 0u) {
        return 0u;
    }
    const uint64_t strip_b = shadow.bfp8 ? BH_IDX_STRIP_BYTES_BFP8 : BH_IDX_STRIP_BYTES;
    const uint64_t need_per_ch = bh_index_dram_bytes_per_ch(shadow.k_len_packed, shadow.chip_id, shadow.n_chips,
                                                            uint32_t(n_tiles), shadow.bfp8);
    if (need_per_ch > dram_scratch_bytes) {
        throw std::runtime_error("upload_index_keys_bf16 requires " + std::to_string(need_per_ch) +
                                 " B/ch > dram_scratch_bytes " + std::to_string(dram_scratch_bytes));
    }
    const uint32_t ret_stride = shadow.bfp8 ? BH_IDX_STRIDE_PACKED_BFP8 : BH_IDX_STRIDE_PACKED_BF16;
    if (!impl_->map4) {
        for (uint32_t ch = 0u; ch < BH_DRAM_CHANNELS; ++ch) {
            for (size_t tid = ch; tid < n_tiles; tid += BH_DRAM_CHANNELS) {
                const auto &buf = shadow.tile_bf16[tid];
                if (!buf.empty()) {
                    const uint64_t off = uint64_t(bh_index_tile_strip_prefix(uint32_t(tid), shadow.n_strips_chip,
                                                                             uint32_t(n_tiles))) * strip_b;
                    write_dram(ch, dram_scratch_base + off, buf.data(), buf.size());
                }
            }
        }
        return ret_stride;
    }

    for (uint32_t ch = 0u; ch < BH_DRAM_CHANNELS; ++ch) {
        uint8_t *ch_map = impl_->map4 + uint64_t(ch) * kBar4WindowBytes + dram_scratch_base;
        for (size_t tid = ch; tid < n_tiles; tid += BH_DRAM_CHANNELS) {
            const auto &buf = shadow.tile_bf16[tid];
            if (buf.empty()) continue;
            const uint64_t off = uint64_t(bh_index_tile_strip_prefix(uint32_t(tid), shadow.n_strips_chip,
                                                                     uint32_t(n_tiles))) * strip_b;
            const uint8_t *sp = buf.data();
            uint8_t *dp = ch_map + off;
            const size_t bytes = buf.size();
#if defined(__AVX512F__)
            if ((reinterpret_cast<uintptr_t>(dp) & 63u) == 0u && (bytes & 63u) == 0u) {
                for (size_t o = 0u; o < bytes; o += 64u) {
                    __m512i v = _mm512_loadu_si512(sp + o);
                    _mm512_stream_si512(reinterpret_cast<__m512i *>(dp + o), v);
                }
                continue;
            }
#elif defined(__AVX2__)
            if ((reinterpret_cast<uintptr_t>(dp) & 31u) == 0u && (bytes & 31u) == 0u) {
                for (size_t o = 0u; o < bytes; o += 32u) {
                    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + o));
                    _mm256_stream_si256(reinterpret_cast<__m256i *>(dp + o), v);
                }
                continue;
            }
#endif
            std::memcpy(dp, sp, bytes);
        }
    }
#if defined(__AVX512F__) || defined(__AVX2__)
    _mm_sfence();
#endif
    fence_after_mmio_write();
    return ret_stride;
}

void BlackholeDevice::exec_index_topk(uint64_t dram_scratch_base, uint32_t tile_dram_stride,
                                      const uint16_t *q_bf16, const float *q_f32,
                                      const float *w_f32, uint32_t w_stride,
                                      const int32_t *q_lims, uint32_t num_q,
                                      uint32_t k_len_total, uint32_t chip_id, uint32_t n_chips,
                                      uint32_t topk_k, BhIndexPair *out_pairs, bool hifi2) {
    if (num_q == 0u || topk_k == 0u) return;
    if (topk_k > BH_IDX_MAX_TOPK || w_stride < BH_IDX_HEADS || n_chips == 0u || chip_id >= n_chips) {
        throw std::runtime_error("exec_index_topk invalid parameters");
    }
    if ((!q_bf16 && !q_f32) || !w_f32 || !q_lims || !out_pairs) {
        throw std::runtime_error("exec_index_topk null pointer argument");
    }
    if (k_len_total == 0u || tile_dram_stride == 0u) {
        const float neg_inf = -std::numeric_limits<float>::infinity();
        for (size_t i = 0u; i < size_t(num_q) * topk_k; ++i) {
            out_pairs[i] = BhIndexPair{neg_inf, -1};
        }
        return;
    }
    if (!impl_->dma_buf || impl_->dma_noc_addr == 0ull) {
        throw std::runtime_error("exec_index_topk requires host DMA buffer");
    }

    const uint32_t s_tot = (k_len_total + 15u) >> 4;
    const uint32_t n_strips_chip = (s_tot > chip_id) ? ((s_tot - 1u - chip_id) / n_chips + 1u) : 0u;
    const uint32_t n_tiles = uint32_t(coords_.size());
    const uint32_t max_tile_strips = (n_strips_chip + n_tiles - 1u) / n_tiles;
    if (max_tile_strips * 16u > 2944u) {
        throw std::runtime_error("exec_index_topk exceeds per-tile L1 score capacity (max 2944 keys/tile)");
    }

    const uint32_t num_waves = (num_q + BH_IDX_WAVE_Q - 1u) / BH_IDX_WAVE_Q;
    std::array<uint16_t, 64u * BH_IDX_HD> pair_bf16{};

    auto pack_wave = [&](uint32_t w_idx, uint8_t *dst) {
        const uint32_t q0 = w_idx * BH_IDX_WAVE_Q;
        const uint32_t cur_q = std::min(BH_IDX_WAVE_Q, num_q - q0);
        const uint32_t n_pairs = (cur_q + 1u) >> 1;

        // [+0x00000 .. +0x01000): float W[32][32]
        auto *dst_w = reinterpret_cast<float *>(dst);
        for (uint32_t i = 0u; i < cur_q; ++i) {
            std::memcpy(dst_w + size_t(i) * BH_IDX_HEADS, w_f32 + size_t(q0 + i) * w_stride,
                        BH_IDX_HEADS * sizeof(float));
        }
        if (cur_q < BH_IDX_WAVE_Q) {
            std::memset(dst_w + size_t(cur_q) * BH_IDX_HEADS, 0,
                        size_t(BH_IDX_WAVE_Q - cur_q) * BH_IDX_HEADS * sizeof(float));
        }

        // [+0x01000 .. +0x01100): uint32_t q_lims[32] (clamped to [0, k_len_total])
        auto *dst_lim = reinterpret_cast<uint32_t *>(dst + 0x01000u);
        for (uint32_t i = 0u; i < cur_q; ++i) {
            const int32_t lim = q_lims[q0 + i];
            dst_lim[i] = (lim > 0) ? std::min<uint32_t>(uint32_t(lim), k_len_total) : 0u;
        }
        for (uint32_t i = cur_q; i < BH_IDX_WAVE_Q; ++i) {
            dst_lim[i] = 0u;
        }

        // [+0x01100 .. +0x01100 + n_pairs * 16384): Q_km[n_pairs][16 KiB]
        uint8_t *dst_q = dst + 0x01100u;
        for (uint32_t qp = 0u; qp < n_pairs; ++qp) {
            const uint32_t qa = q0 + qp * 2u;
            const uint32_t qb = qa + 1u;
            const bool has_qb = (qb < q0 + cur_q);
            const uint32_t rows = has_qb ? 64u : 32u;
            if (q_bf16) {
                std::memcpy(pair_bf16.data(), q_bf16 + size_t(qa) * BH_IDX_HEADS * BH_IDX_HD,
                            size_t(rows) * BH_IDX_HD * sizeof(uint16_t));
            } else {
                const float *src_f = q_f32 + size_t(qa) * BH_IDX_HEADS * BH_IDX_HD;
                const size_t n_elems = size_t(rows) * BH_IDX_HD;
                uint16_t *p16 = pair_bf16.data();
                size_t i = 0u;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
                for (; i + 31u < n_elems; i += 32u) {
                    __m512 f0 = _mm512_loadu_ps(src_f + i);
                    __m512 f1 = _mm512_loadu_ps(src_f + i + 16u);
                    _mm512_storeu_si512(p16 + i, reinterpret_cast<__m512i>(_mm512_cvtne2ps_pbh(f1, f0)));
                }
#endif
                for (; i < n_elems; ++i) {
                    p16[i] = f32_to_bf16(src_f[i]);
                }
            }
            if (!has_qb) {
                std::memset(pair_bf16.data() + 32u * BH_IDX_HD, 0, 32u * BH_IDX_HD * sizeof(uint16_t));
            }
            pack_x_bf16_km_fast(pair_bf16.data(), dst_q + size_t(qp) * 16384u, 64u, BH_IDX_HD);
        }
    };

    const uint32_t dma_in_off[2] = {BH_IDX_DMA_IN0, BH_IDX_DMA_IN1};
    const uint32_t dma_out_off[2] = {BH_IDX_DMA_OUT0, BH_IDX_DMA_OUT1};

    pack_wave(0u, impl_->dma_buf + dma_in_off[0]);
    if (num_waves >= 2u) {
        pack_wave(1u, impl_->dma_buf + dma_in_off[1]);
    }
    *reinterpret_cast<volatile uint32_t *>(impl_->dma_buf + BH_DMA_DONE_OFFSET + 16u) = 0u;
    *reinterpret_cast<volatile uint32_t *>(impl_->dma_buf + BH_DMA_DONE_OFFSET + 32u) = 0u;

    BhIndexTopkDesc desc{};
    desc.dram_scratch_base = uint32_t(dram_scratch_base);
    desc.tile_dram_stride = tile_dram_stride;
    desc.num_q = num_q;
    desc.k_len_total = k_len_total;
    desc.n_strips_chip = n_strips_chip;
    desc.chip_id = chip_id;
    desc.n_chips = n_chips;
    desc.topk_k = topk_k;
    desc.flags = (hifi2 ? BH_IDX_FLAG_HIFI2 : 0u) |
                 ((tile_dram_stride == BH_IDX_STRIDE_PACKED_BF16 || tile_dram_stride == BH_IDX_STRIDE_PACKED_BFP8)
                      ? BH_IDX_FLAG_PACKED_CH : 0u) |
                 ((tile_dram_stride == BH_IDX_STRIDE_PACKED_BFP8) ? BH_IDX_FLAG_BFP8_K : 0u);
    desc.sync_base = 0u;
    std::memcpy(impl_->dma_buf + BH_DMA_CMD_OFFSET, &desc, sizeof(desc));
    std::atomic_thread_fence(std::memory_order_release);

    const uint32_t seq = ++impl_->fast_seq;
    impl_->write_l1_u32(0, BH_PF_HOST_ACK_ADDR, 0u);
    impl_->write_l1_u32(0, BH_STREAM_IN_RDY_ADDR, std::min(2u, num_waves));
    impl_->write_l1_u32(0, BH_ERROR_ADDR, 0u);
    impl_->write_l1_u32(0, BH_CMD_ADDR, BH_CMD_INDEX_TOPK);
    impl_->write_l1_u32(0, BH_ARG0_ADDR, 0u);
    impl_->write_l1_u32(0, BH_ARG1_ADDR, 0u);
    impl_->write_l1_u32(0, BH_GO_ADDR, seq);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    for (uint32_t w = 0u; w < num_waves; ++w) {
        const uint32_t slot = w & 1u;
        volatile uint32_t *slot_done = reinterpret_cast<volatile uint32_t *>(
            impl_->dma_buf + BH_DMA_DONE_OFFSET + 16u + slot * 16u);
        uint32_t spins = 0u;
        while (*slot_done != w + 1u) {
            if ((++spins & 0xFFFFu) == 0u) {
                uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
                if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                    uint32_t wp = impl_->read_l1_u32(0, BH_WAYPOINT_ADDR);
                    throw std::runtime_error("exec_index_topk(wave) fail/timeout chip=" + std::to_string(id_) +
                                             " w=" + std::to_string(w) + " err=0x" + hex32(err) +
                                             " wp=0x" + hex32(wp));
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t q0 = w * BH_IDX_WAVE_Q;
        const uint32_t cur_q = std::min(BH_IDX_WAVE_Q, num_q - q0);
        const size_t out_bytes = size_t(cur_q) * topk_k * sizeof(BhIndexPair);
        std::memcpy(out_pairs + size_t(q0) * topk_k, impl_->dma_buf + dma_out_off[slot], out_bytes);
        impl_->write_l1_u32(0, BH_PF_HOST_ACK_ADDR, w + 1u);
        if (w + 2u < num_waves) {
            pack_wave(w + 2u, impl_->dma_buf + dma_in_off[slot]);
            std::atomic_thread_fence(std::memory_order_release);
            impl_->write_l1_u32(0, BH_STREAM_IN_RDY_ADDR, w + 3u);
        }
    }

    volatile uint32_t *done_ptr = reinterpret_cast<volatile uint32_t *>(impl_->dma_buf + BH_DMA_DONE_OFFSET);
    uint32_t spins = 0u;
    while (*done_ptr != seq) {
        if ((++spins & 0xFFFFu) == 0u) {
            uint32_t err = impl_->read_l1_u32(0, BH_ERROR_ADDR);
            if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                uint32_t wp = impl_->read_l1_u32(0, BH_WAYPOINT_ADDR);
                throw std::runtime_error("exec_index_topk(done) fail/timeout chip=" + std::to_string(id_) +
                                         " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
            }
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}

namespace {
void run_exec_ring_dispatch(BlackholeDevice &dev, uint8_t *dma_buf, uint64_t dma_noc_addr, uint32_t &fast_seq,
                            uint32_t mcast_rect_count, size_t n_tiles, uint32_t chip_id,
                            const std::array<uint32_t, BH_MAX_EXT_RUNS> &run_k,
                            const std::array<uint64_t, BH_MAX_EXT_RUNS> &run_ksplit_sig,
                            auto read_u32, auto write_u32,
                            const void *in_buf, uint32_t total_in_bytes,
                            const BhExecRingEntry *entries, uint32_t num_entries,
                            void *out_buf, uint32_t total_out_bytes, bool out_bf16) {
    if (num_entries == 0u) {
        return;
    }
    if (num_entries > BH_RING_MAX_ENTRIES) {
        throw std::runtime_error("exec_run_ring num_entries exceeds BH_RING_MAX_ENTRIES");
    }
    if (total_in_bytes > BH_INPUT_BYTES || total_out_bytes > BH_GATHER_BYTES) {
        throw std::runtime_error("exec_run_ring buffer size exceeds L1/DMA capacity");
    }
    for (uint32_t i = 0u; i < num_entries; ++i) {
        if (entries[i].run_idx >= BH_MAX_EXT_RUNS) {
            throw std::runtime_error("exec_run_ring run_idx exceeds BH_MAX_EXT_RUNS");
        }
        if ((entries[i].in_byte_offset & 15u) != 0u || (entries[i].out_byte_offset & 15u) != 0u) {
            throw std::runtime_error("exec_run_ring offsets must be 16-byte aligned");
        }
    }

    // Stamp BH_RING_ENTRY_FLAG_SYNC_PRE ONLY when consecutive K-split entries have different topologies.
    std::vector<BhExecRingEntry> mod_entries(entries, entries + num_entries);
    uint64_t prev_ks_sig = 0ull;
    for (uint32_t i = 0u; i < num_entries; ++i) {
        mod_entries[i].reserved0 = 0u;
        mod_entries[i].reserved1 = 0u;
        const uint64_t sig = run_ksplit_sig[entries[i].run_idx];
        if (sig != 0ull) {
            if (prev_ks_sig != 0ull && sig != prev_ks_sig) {
                mod_entries[i].reserved0 |= BH_RING_ENTRY_FLAG_SYNC_PRE;
            }
            prev_ks_sig = sig;
        }
    }

    // Host-side 8-row SrcB prepacking for B=6..8 when multicast is active; B=2..5 uses zero-DMA-bloat on-chip 5-core pack8!
    uint32_t ring_p8_min_b = (mcast_rect_count > 0u) ? 6u : 9u;
    if (const char *env_rp8 = std::getenv("BH_RING_PACKED8_MIN_B")) {
        int v = std::atoi(env_rp8);
        if (v >= 2 && v <= 64) ring_p8_min_b = uint32_t(v);
    }
    struct PackedSlice {
        uint32_t src_off = 0u;
        uint32_t dst_off = 0u;
        uint32_t k = 0u;
        uint32_t b = 0u;
    };
    std::vector<PackedSlice> slices;
    std::vector<uint32_t> p8_offsets(num_entries, 0u);
    bool host_packed8 = false;
    uint32_t send_in_bytes = total_in_bytes;
    if (in_buf != nullptr && total_in_bytes > 0u) {
        bool ok = true;
        uint32_t cur_dst = 0u;
        for (uint32_t i = 0u; ok && i < num_entries; ++i) {
            const uint32_t bi = entries[i].batch_n;
            const uint32_t ki = run_k[entries[i].run_idx];
            const uint32_t max_ts = ((entries[i].out_rows / 16u) + uint32_t(n_tiles) - 1u) / uint32_t(n_tiles);
            if (bi < ring_p8_min_b || bi > 8u || ki == 0u || (ki % 64u) != 0u ||
                entries[i].in_byte_offset + bi * ki * 2u > total_in_bytes ||
                max_ts * bi * 64u > BH_OUTPUT_BYTES - 512u) {
                ok = false;
                break;
            }
            int found = -1;
            for (size_t s = 0; s < slices.size(); ++s) {
                if (slices[s].src_off == entries[i].in_byte_offset) {
                    if (slices[s].k != ki || slices[s].b != bi) {
                        ok = false;
                    }
                    found = int(s);
                    break;
                }
            }
            if (!ok) break;
            if (found >= 0) {
                p8_offsets[i] = slices[size_t(found)].dst_off;
            } else {
                const uint32_t pbytes = ki * 16u;
                if (cur_dst + pbytes > BH_INPUT_BYTES) {
                    ok = false;
                    break;
                }
                slices.push_back(PackedSlice{entries[i].in_byte_offset, cur_dst, ki, bi});
                p8_offsets[i] = cur_dst;
                cur_dst += pbytes;
            }
        }
        if (ok && !slices.empty()) {
            host_packed8 = true;
            send_in_bytes = cur_dst;
            for (uint32_t i = 0u; i < num_entries; ++i) {
                mod_entries[i].in_byte_offset = p8_offsets[i];
            }
        }
    }

    BhExecRingHeader hdr{};
    hdr.num_entries = num_entries;
    hdr.total_in_bytes = send_in_bytes;
    hdr.total_out_bytes = total_out_bytes;
    hdr.flags = (host_packed8 ? BH_RING_FLAG_PACKED8 : 0u) | (out_bf16 ? BH_RING_FLAG_OUT_BF16 : 0u);
    const uint32_t cmd_bytes = uint32_t(sizeof(BhExecRingHeader)) + num_entries * uint32_t(sizeof(BhExecRingEntry));
    const uint32_t seq = ++fast_seq;
    const bool use_dma = (dma_buf != nullptr && dma_noc_addr != 0ull);
    std::vector<uint8_t> mmio_pack_buf;
    const uint8_t *in_u8 = static_cast<const uint8_t *>(in_buf);
    if (use_dma) {
        std::memcpy(dma_buf + BH_DMA_CMD_OFFSET, &hdr, sizeof(hdr));
        std::memcpy(dma_buf + BH_DMA_CMD_OFFSET + sizeof(hdr), mod_entries.data(),
                    size_t(num_entries) * sizeof(BhExecRingEntry));
        if (host_packed8) {
            for (const auto &sl : slices) {
                pack_x_bf16_8row(reinterpret_cast<const uint16_t *>(in_u8 + sl.src_off),
                                 dma_buf + BH_DMA_IN_OFFSET + sl.dst_off, sl.b, sl.k);
            }
        } else if (total_in_bytes > 0u) {
            std::memcpy(dma_buf + BH_DMA_IN_OFFSET, in_buf, total_in_bytes);
        }
        std::atomic_thread_fence(std::memory_order_release);
        write_u32(0, BH_HOST_OUT_BYTES_ADDR, total_out_bytes);
    } else {
        dev.write_tile_l1(0, BH_MOE_CMD_ADDR, &hdr, sizeof(hdr));
        dev.write_tile_l1(0, BH_MOE_CMD_ADDR + uint32_t(sizeof(hdr)), mod_entries.data(),
                          size_t(num_entries) * sizeof(BhExecRingEntry));
        if (host_packed8) {
            mmio_pack_buf.resize(send_in_bytes);
            for (const auto &sl : slices) {
                pack_x_bf16_8row(reinterpret_cast<const uint16_t *>(in_u8 + sl.src_off),
                                 mmio_pack_buf.data() + sl.dst_off, sl.b, sl.k);
            }
            dev.write_tile_l1(0, BH_INPUT_ADDR, mmio_pack_buf.data(), send_in_bytes);
        } else if (total_in_bytes > 0u) {
            dev.write_tile_l1(0, BH_INPUT_ADDR, in_buf, total_in_bytes);
        }
    }
    write_u32(0, BH_ERROR_ADDR, 0u);
    write_u32(0, BH_CMD_ADDR, BH_CMD_EXEC_RING);
    write_u32(0, BH_ARG0_ADDR, cmd_bytes);
    write_u32(0, BH_ARG1_ADDR, 0u);
    write_u32(0, BH_GO_ADDR, seq);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    if (use_dma) {
        volatile uint32_t *done_ptr = reinterpret_cast<volatile uint32_t *>(dma_buf + BH_DMA_DONE_OFFSET);
        uint32_t spins = 0u;
        while (*done_ptr != seq) {
            if ((++spins & 0xFFFFu) == 0u) {
                uint32_t err = read_u32(0, BH_ERROR_ADDR);
                if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                    uint32_t wp = read_u32(0, BH_WAYPOINT_ADDR);
                    throw std::runtime_error("exec_run_ring(DMA) fail/timeout chip=" + std::to_string(chip_id) +
                                             " N=" + std::to_string(num_entries) +
                                             " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (total_out_bytes > 0u) {
            std::memcpy(out_buf, dma_buf + BH_DMA_OUT_OFFSET, total_out_bytes);
        }
    } else {
        while (read_u32(0, BH_SENTINEL_ADDR) != seq) {
            uint32_t err = read_u32(0, BH_ERROR_ADDR);
            if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                uint32_t wp = read_u32(0, BH_WAYPOINT_ADDR);
                throw std::runtime_error("exec_run_ring(MMIO) fail/timeout chip=" + std::to_string(chip_id) +
                                         " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
            }
        }
        if (total_out_bytes > 0u) {
            dev.read_tile_l1(0, BH_GATHER_ADDR, out_buf, total_out_bytes);
        }
    }
}
} // namespace

void BlackholeDevice::exec_run_ring(const void *in_buf, uint32_t total_in_bytes,
                                    const BhExecRingEntry *entries, uint32_t num_entries,
                                    void *out_buf, uint32_t total_out_bytes) {
    run_exec_ring_dispatch(
        *this, impl_->dma_buf, impl_->dma_noc_addr, impl_->fast_seq, impl_->mcast_rect_count, coords_.size(), id_,
        impl_->run_k, impl_->run_ksplit_sig,
        [this](size_t t, uint32_t a) { return impl_->read_l1_u32(t, a); },
        [this](size_t t, uint32_t a, uint32_t v) { impl_->write_l1_u32(t, a, v); },
        in_buf, total_in_bytes, entries, num_entries, out_buf, total_out_bytes, false);
}

void BlackholeDevice::exec_run_ring_bf16(const void *in_buf, uint32_t total_in_bytes,
                                         const BhExecRingEntry *entries, uint32_t num_entries,
                                         void *out_buf, uint32_t total_out_bytes) {
    run_exec_ring_dispatch(
        *this, impl_->dma_buf, impl_->dma_noc_addr, impl_->fast_seq, impl_->mcast_rect_count, coords_.size(), id_,
        impl_->run_k, impl_->run_ksplit_sig,
        [this](size_t t, uint32_t a) { return impl_->read_l1_u32(t, a); },
        [this](size_t t, uint32_t a, uint32_t v) { impl_->write_l1_u32(t, a, v); },
        in_buf, total_in_bytes, entries, num_entries, out_buf, total_out_bytes, true);
}

// -----------------------------------------------------------------------------
// M10b: BH_CMD_SPARSE_ATTN — Host Slab Deduplication, BAR4 WC Upload & Multi-Chip Dispatch
namespace {
static inline void stream_copy_wc(uint8_t *dst, const uint8_t *src, size_t bytes) {
    if (bytes == 0u) return;
#if defined(__AVX512F__)
    if ((reinterpret_cast<uintptr_t>(dst) & 63u) == 0u && (bytes & 63u) == 0u) {
        for (size_t o = 0u; o < bytes; o += 64u) {
            _mm512_stream_si512(reinterpret_cast<__m512i *>(dst + o), _mm512_loadu_si512(src + o));
        }
        return;
    }
#elif defined(__AVX2__)
    if ((reinterpret_cast<uintptr_t>(dst) & 31u) == 0u && (bytes & 31u) == 0u) {
        for (size_t o = 0u; o < bytes; o += 32u) {
            _mm256_stream_si256(reinterpret_cast<__m256i *>(dst + o),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + o)));
        }
        return;
    }
#endif
    std::memcpy(dst, src, bytes);
}

static inline uint64_t sa_slab_bytes_per_ch(uint32_t cur_t, uint32_t sel_stride_bytes,
                                            uint32_t n_win_slab, uint32_t n_ckv_slab, bool ckv_is_bf16) {
    const uint64_t slots_t = (uint64_t(cur_t) + 7ull) >> 3;
    const uint64_t q_b = slots_t * BH_SA_Q_ROW_BYTES;
    const uint64_t meta_b = slots_t * 64ull;
    const uint64_t sel_b = slots_t * uint64_t(sel_stride_bytes);
    const uint64_t win_b = ((uint64_t(n_win_slab) + 7ull) >> 3) * BH_SA_BF16_ROW_BYTES;
    const uint64_t ckv_stride = ckv_is_bf16 ? BH_SA_BF16_ROW_BYTES : BH_SA_FP4_DRAM_STRIDE;
    const uint64_t ckv_b = ((uint64_t(n_ckv_slab) + 7ull) >> 3) * ckv_stride;
    return q_b + meta_b + sel_b + win_b + ckv_b;
}

static inline void sa_grow_buf(std::vector<uint8_t> &buf, size_t need) {
    if (buf.size() < need) {
        buf.resize(need);
    }
}

static void sa_init_slab_layout(SaPreparedSlab &sl, uint32_t t0, uint32_t cur_t, uint32_t sel_stride_bytes,
                                uint32_t win_base_row, uint32_t n_win_slab, uint32_t n_ckv_slab,
                                uint32_t ckv_dram_stride) {
    sl.t0 = t0;
    sl.cur_t = cur_t;
    sl.sel_stride_bytes = sel_stride_bytes;
    sl.win_base_row = win_base_row;
    sl.n_win_slab = n_win_slab;
    sl.n_ckv_slab = n_ckv_slab;

    const uint32_t slots_t = (cur_t + 7u) >> 3;
    sl.q_dram_off = 0u;
    sl.meta_dram_off = sl.q_dram_off + slots_t * BH_SA_Q_ROW_BYTES;
    sl.sel_dram_off = sl.meta_dram_off + slots_t * 64u;
    sl.win_dram_off = sl.sel_dram_off + slots_t * sel_stride_bytes;
    sl.ckv_dram_off = sl.win_dram_off + ((n_win_slab + 7u) >> 3) * BH_SA_BF16_ROW_BYTES;

    for (uint32_t ch = 0u; ch < BH_DRAM_CHANNELS; ++ch) {
        const uint32_t n_ch_t = (cur_t > ch) ? ((cur_t - 1u - ch) / BH_DRAM_CHANNELS + 1u) : 0u;
        sl.meta_bytes[ch] = size_t(n_ch_t) * 64u;
        sa_grow_buf(sl.meta_ch[ch], sl.meta_bytes[ch]);

        sl.sel_bytes[ch] = (sel_stride_bytes > 0u) ? (size_t(n_ch_t) * sel_stride_bytes) : 0u;
        if (sl.sel_bytes[ch] > 0u) sa_grow_buf(sl.sel_ch[ch], sl.sel_bytes[ch]);

        const uint32_t n_ch_w = (n_win_slab > ch) ? ((n_win_slab - 1u - ch) / BH_DRAM_CHANNELS + 1u) : 0u;
        sl.win_bytes[ch] = size_t(n_ch_w) * BH_SA_BF16_ROW_BYTES;
        if (sl.win_bytes[ch] > 0u) sa_grow_buf(sl.win_ch[ch], sl.win_bytes[ch]);

        const uint32_t n_ch_c = (n_ckv_slab > ch) ? ((n_ckv_slab - 1u - ch) / BH_DRAM_CHANNELS + 1u) : 0u;
        sl.ckv_bytes[ch] = size_t(n_ch_c) * ckv_dram_stride;
        if (sl.ckv_bytes[ch] > 0u) sa_grow_buf(sl.ckv_ch[ch], sl.ckv_bytes[ch]);
    }
}

static void run_sa_slabs_on_device(BlackholeDevice &dev, uint8_t *map4, uint8_t *dma_buf, uint64_t dma_noc_addr,
                                   uint32_t &fast_seq, size_t n_tiles, uint32_t chip_id,
                                   auto read_u32, auto write_u32,
                                   const SaPreparedSlab *slabs, size_t num_slabs,
                                   const uint16_t *q_bf16, uint32_t q_tok_stride_elems,
                                   const float *sink_16, float scale,
                                   bool ckv_is_bf16, bool out_fp32, bool lofi,
                                   void *o_out, uint32_t o_tok_stride_elems,
                                   uint64_t dram_scratch_base) {
    const uint32_t q_stride = q_tok_stride_elems ? q_tok_stride_elems : (BH_SA_HEADS_CHIP * BH_SA_HD);
    const uint32_t o_stride = o_tok_stride_elems ? o_tok_stride_elems : (BH_SA_HEADS_CHIP * BH_SA_HD);
    const uint32_t o_elem_b = out_fp32 ? 4u : 2u;
    const uint32_t o_row_b = out_fp32 ? BH_SA_O_FP32_BYTES : BH_SA_O_BF16_BYTES;
    const uint32_t burst_t = BH_WIDE_OUT_MAX_BYTES / o_row_b;
    const bool use_dma = (dma_buf != nullptr && dma_noc_addr != 0ull);
    const char *env_ddma = std::getenv("BH_SA_DIRECT_DMA");
    const bool want_direct_dma = use_dma && !(env_ddma && env_ddma[0] == '0');
    uint32_t scale_bits = 0u;
    std::memcpy(&scale_bits, &scale, 4u);

    uint32_t sink_bits[16];
    for (uint32_t h = 0u; h < 16u; ++h) {
        const float sv = sink_16 ? sink_16[h] : -1e30f;
        std::memcpy(&sink_bits[h], &sv, 4u);
    }

    uint8_t *o_out_u8 = reinterpret_cast<uint8_t *>(o_out);
    std::vector<uint8_t> mmio_buf;

    for (size_t si = 0u; si < num_slabs; ++si) {
        const SaPreparedSlab &sl = slabs[si];
        // 1. Stream Q, meta, sel_idx, win, ckv into this chip's 8 GDDR6 channels via WC BAR4!
        for (uint32_t ch = 0u; ch < BH_DRAM_CHANNELS; ++ch) {
            uint8_t *ch_base = map4 + uint64_t(ch) * kBar4WindowBytes + dram_scratch_base;
            // Q[lt] for lt = ch, ch+8, ...
            uint8_t *q_dst = ch_base + sl.q_dram_off;
            for (uint32_t lt = ch; lt < sl.cur_t; lt += BH_DRAM_CHANNELS) {
                const uint8_t *q_src = reinterpret_cast<const uint8_t *>(q_bf16 + size_t(sl.t0 + lt) * q_stride);
                stream_copy_wc(q_dst, q_src, BH_SA_Q_ROW_BYTES);
                q_dst += BH_SA_Q_ROW_BYTES;
            }
            if (sl.meta_bytes[ch] > 0u) {
                stream_copy_wc(ch_base + sl.meta_dram_off, sl.meta_ch[ch].data(), sl.meta_bytes[ch]);
            }
            if (sl.sel_bytes[ch] > 0u) {
                stream_copy_wc(ch_base + sl.sel_dram_off, sl.sel_ch[ch].data(), sl.sel_bytes[ch]);
            }
            if (sl.win_bytes[ch] > 0u) {
                stream_copy_wc(ch_base + sl.win_dram_off, sl.win_ch[ch].data(), sl.win_bytes[ch]);
            }
            if (sl.ckv_bytes[ch] > 0u) {
                stream_copy_wc(ch_base + sl.ckv_dram_off, sl.ckv_ch[ch].data(), sl.ckv_bytes[ch]);
            }
        }
#if defined(__AVX512F__) || defined(__AVX2__)
        _mm_sfence();
#endif

        // 2. Launch BH_CMD_SPARSE_ATTN
        BhSparseAttnDesc desc{};
        desc.dram_scratch_base = uint32_t(dram_scratch_base);
        desc.q_dram_off = sl.q_dram_off;
        desc.meta_dram_off = sl.meta_dram_off;
        desc.sel_dram_off = sl.sel_dram_off;
        desc.sel_stride_bytes = sl.sel_stride_bytes;
        desc.win_dram_off = sl.win_dram_off;
        desc.ckv_dram_off = sl.ckv_dram_off;
        desc.o_dram_off = 0u;
        desc.num_tokens = sl.cur_t;
        desc.flags = (ckv_is_bf16 ? BH_SA_FLAG_CKV_BF16 : 0u) |
                     (out_fp32 ? BH_SA_FLAG_OUT_FP32 : 0u) |
                     (lofi ? BH_SA_FLAG_LOFI : 0u) |
                     (want_direct_dma ? BH_SA_FLAG_DIRECT_DMA : 0u);
        desc.scale_bits = scale_bits;
        desc.sync_base = 0u;
        std::memcpy(desc.sink_bits, sink_bits, sizeof(sink_bits));

        const uint32_t seq = ++fast_seq;
        write_u32(0, BH_PF_HOST_ACK_ADDR, 0u);
        if (use_dma) {
            *reinterpret_cast<volatile uint32_t *>(dma_buf + BH_DMA_DONE_OFFSET + 16u) = 0u;
            *reinterpret_cast<volatile uint32_t *>(dma_buf + BH_DMA_DONE_OFFSET + 32u) = 0u;
            std::memcpy(dma_buf + BH_DMA_CMD_OFFSET, &desc, sizeof(desc));
            std::atomic_thread_fence(std::memory_order_release);
        } else {
            dev.write_tile_l1(0, BH_MOE_CMD_ADDR, &desc, sizeof(desc));
        }
        write_u32(0, BH_ERROR_ADDR, 0u);
        write_u32(0, BH_CMD_ADDR, BH_CMD_SPARSE_ATTN);
        write_u32(0, BH_ARG0_ADDR, 0u);
        write_u32(0, BH_ARG1_ADDR, 0u);
        write_u32(0, BH_GO_ADDR, seq);

        // 3. Receive wave bursts via ping-pong PCIe DMA (zero detiling: already token-major [nb, 16, 512]!)
        const uint32_t n_waves = (sl.cur_t + uint32_t(n_tiles) - 1u) / uint32_t(n_tiles);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        uint32_t global_burst = 0u;
        const bool packed_o_stride = (o_stride == BH_SA_HEADS_CHIP * BH_SA_HD);

        for (uint32_t w = 0u; w < n_waves; ++w) {
            const uint32_t t_base = w * uint32_t(n_tiles);
            const uint32_t wave_n = std::min<uint32_t>(uint32_t(n_tiles), sl.cur_t - t_base);
            const uint32_t wave_bursts = (wave_n + burst_t - 1u) / burst_t;
            for (uint32_t b = 0u; b < wave_bursts; ++b, ++global_burst) {
                const uint32_t b0 = b * burst_t;
                const uint32_t nb = std::min(burst_t, wave_n - b0);
                const uint32_t burst_bytes = nb * o_row_b;
                const uint8_t *src_ptr = nullptr;
                if (use_dma) {
                    const uint32_t slot = global_burst & 1u;
                    volatile uint32_t *slot_done = reinterpret_cast<volatile uint32_t *>(
                        dma_buf + BH_DMA_DONE_OFFSET + 16u + slot * 16u);
                    uint32_t spins = 0u;
                    while (*slot_done != global_burst + 1u) {
                        if ((++spins & 0xFFFFu) == 0u) {
                            uint32_t err = read_u32(0, BH_ERROR_ADDR);
                            if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                                uint32_t wp = read_u32(0, BH_WAYPOINT_ADDR);
                                throw std::runtime_error("exec_sparse_attn(DMA burst) fail/timeout chip=" +
                                                         std::to_string(chip_id) + " burst=" + std::to_string(global_burst) +
                                                         " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
                            }
                        }
                    }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    src_ptr = dma_buf + (slot ? 0x60000u : 0x00000u);
                } else {
                    while (read_u32(0, BH_ARG1_ADDR) != global_burst + 1u) {
                        uint32_t err = read_u32(0, BH_ERROR_ADDR);
                        if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                            throw std::runtime_error("exec_sparse_attn(MMIO burst) fail/timeout chip=" +
                                                     std::to_string(chip_id) + " err=0x" + hex32(err));
                        }
                    }
                    mmio_buf.resize(burst_bytes);
                    dev.read_tile_l1(0, BH_GATHER_ADDR, mmio_buf.data(), burst_bytes);
                    src_ptr = mmio_buf.data();
                }

                if (packed_o_stride) {
                    std::memcpy(o_out_u8 + size_t(sl.t0 + t_base + b0) * o_row_b, src_ptr, burst_bytes);
                } else {
                    const size_t o_tok_b = size_t(o_stride) * o_elem_b;
                    for (uint32_t i = 0u; i < nb; ++i) {
                        std::memcpy(o_out_u8 + size_t(sl.t0 + t_base + b0 + i) * o_tok_b,
                                    src_ptr + size_t(i) * o_row_b, o_row_b);
                    }
                }
                write_u32(0, BH_PF_HOST_ACK_ADDR, global_burst + 1u);
            }
        }

        if (use_dma) {
            volatile uint32_t *done_ptr = reinterpret_cast<volatile uint32_t *>(dma_buf + BH_DMA_DONE_OFFSET);
            uint32_t spins = 0u;
            while (*done_ptr != seq) {
                if ((++spins & 0xFFFFu) == 0u) {
                    uint32_t err = read_u32(0, BH_ERROR_ADDR);
                    if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                        uint32_t wp = read_u32(0, BH_WAYPOINT_ADDR);
                        throw std::runtime_error("exec_sparse_attn(DMA done) fail/timeout chip=" +
                                                 std::to_string(chip_id) + " err=0x" + hex32(err) + " wp=0x" + hex32(wp));
                    }
                }
            }
            std::atomic_thread_fence(std::memory_order_acquire);
        } else {
            while (read_u32(0, BH_SENTINEL_ADDR) != seq) {
                uint32_t err = read_u32(0, BH_ERROR_ADDR);
                if (err != 0u || std::chrono::steady_clock::now() > deadline) {
                    throw std::runtime_error("exec_sparse_attn(MMIO done) fail/timeout chip=" + std::to_string(chip_id));
                }
            }
        }
    }
}
} // namespace

void prepare_sa_slabs_into(const uint16_t *win_bf16, uint32_t num_win_rows,
                           const uint32_t *win_row0, const uint32_t *win_counts,
                           const uint8_t *ckv_rows, uint32_t num_ckv_rows, uint32_t ckv_row_stride_bytes,
                           bool ckv_is_bf16,
                           const uint32_t *sel_indices, const uint32_t *sel_offsets, const uint32_t *sel_counts,
                           uint32_t num_tokens, uint64_t dram_scratch_bytes,
                           const Tp4ParallelFn &parallel_chips, bool sel_pre_deduped,
                           SaSlabWorkspace &ws) {
    ws.num_slabs = 0u;
    if (num_tokens == 0u) return;

    const uint32_t ckv_src_row_b = ckv_row_stride_bytes
                                       ? ckv_row_stride_bytes
                                       : (ckv_is_bf16 ? BH_SA_BF16_ROW_BYTES : BH_SA_FP4_ROW_BYTES);
    const uint32_t ckv_dram_stride = ckv_is_bf16 ? BH_SA_BF16_ROW_BYTES : BH_SA_FP4_DRAM_STRIDE;
    const uint32_t ckv_copy_b = ckv_is_bf16 ? BH_SA_BF16_ROW_BYTES : BH_SA_FP4_ROW_BYTES;
    const uint32_t ckv_pad_b = ckv_dram_stride - ckv_copy_b;

    auto dispatch_8ch = [&](auto &&fn_ch) {
        if (parallel_chips) {
            parallel_chips(4, [&](int worker) {
                const uint32_t c0 = uint32_t(worker) * 2u;
                fn_ch(c0);
                fn_ch(c0 + 1u);
            });
        } else {
            for (uint32_t ch = 0u; ch < BH_DRAM_CHANNELS; ++ch) {
                fn_ch(ch);
            }
        }
    };

    // Fast path: caller already deduplicated ckv_rows to [0..num_ckv_rows) with sel_indices in [0..num_ckv_rows).
    // Check in O(num_tokens) (~1 us) whether everything fits in 1 single slab (99%+ of calls!).
    if (sel_pre_deduped) {
        uint32_t min_win = 0xFFFFFFFFu;
        uint32_t max_win_end = 0u;
        uint32_t max_sel = 0u;
        for (uint32_t t = 0u; t < num_tokens; ++t) {
            const uint32_t nw = win_counts ? win_counts[t] : 0u;
            const uint32_t w0 = (nw > 0u && win_row0) ? win_row0[t] : 0u;
            if (nw > 0u) {
                if (w0 + nw > num_win_rows) {
                    throw std::runtime_error("exec_sparse_attn: win_row0 + n_win exceeds num_win_rows");
                }
                if (w0 < min_win) min_win = w0;
                if (w0 + nw > max_win_end) max_win_end = w0 + nw;
            }
            const uint32_t ns = sel_counts ? sel_counts[t] : 0u;
            if (ns > BH_SA_MAX_SEL) {
                throw std::runtime_error("exec_sparse_attn: n_sel exceeds BH_SA_MAX_SEL (512)");
            }
            if (ns > max_sel) max_sel = ns;
        }
        const uint32_t win_base = (max_win_end > min_win) ? min_win : 0u;
        const uint32_t n_win_slab = (max_win_end > min_win) ? (max_win_end - min_win) : 0u;
        const uint32_t sel_stride_bytes = ((max_sel * 4u) + 63u) & ~63u;
        const uint32_t n_ckv_slab = (max_sel > 0u) ? num_ckv_rows : 0u;
        const uint64_t need = sa_slab_bytes_per_ch(num_tokens, sel_stride_bytes, n_win_slab, n_ckv_slab, ckv_is_bf16);

        if (need <= dram_scratch_bytes) {
            if (ws.slabs.empty()) ws.slabs.resize(1u);
            SaPreparedSlab &sl = ws.slabs[0u];
            sa_init_slab_layout(sl, 0u, num_tokens, sel_stride_bytes, win_base, n_win_slab, n_ckv_slab, ckv_dram_stride);
            ws.num_slabs = 1u;

            dispatch_8ch([&](uint32_t ch) {
                uint8_t *m_dst = sl.meta_ch[ch].data();
                uint8_t *s_dst = (sl.sel_stride_bytes > 0u) ? sl.sel_ch[ch].data() : nullptr;
                for (uint32_t lt = ch; lt < sl.cur_t; lt += BH_DRAM_CHANNELS) {
                    const uint32_t nw = win_counts ? win_counts[lt] : 0u;
                    const uint32_t ns = sel_counts ? sel_counts[lt] : 0u;
                    alignas(64) uint8_t m_raw[64] = {};
                    BhSparseAttnTokMeta m{};
                    m.win_row0 = (nw > 0u && win_row0) ? (win_row0[lt] - sl.win_base_row) : 0u;
                    m.n_win = nw;
                    m.n_sel = ns;
                    std::memcpy(m_raw, &m, sizeof(m));
                    std::memcpy(m_dst, m_raw, 64u);
                    m_dst += 64u;
                    if (s_dst != nullptr) {
                        const uint32_t copy_b = ns * 4u;
                        if (copy_b > 0u) {
                            const uint32_t so = sel_offsets ? sel_offsets[lt] : 0u;
                            std::memcpy(s_dst, sel_indices + so, copy_b);
                        }
                        if (copy_b < sl.sel_stride_bytes) {
                            std::memset(s_dst + copy_b, 0, sl.sel_stride_bytes - copy_b);
                        }
                        s_dst += sl.sel_stride_bytes;
                    }
                }
                if (sl.n_win_slab > 0u && win_bf16 != nullptr) {
                    uint8_t *w_dst = sl.win_ch[ch].data();
                    for (uint32_t r = ch; r < sl.n_win_slab; r += BH_DRAM_CHANNELS) {
                        std::memcpy(w_dst, win_bf16 + size_t(sl.win_base_row + r) * BH_SA_HD, BH_SA_BF16_ROW_BYTES);
                        w_dst += BH_SA_BF16_ROW_BYTES;
                    }
                }
                if (sl.n_ckv_slab > 0u && ckv_rows != nullptr) {
                    uint8_t *c_dst = sl.ckv_ch[ch].data();
                    for (uint32_t u = ch; u < sl.n_ckv_slab; u += BH_DRAM_CHANNELS) {
                        std::memcpy(c_dst, ckv_rows + size_t(u) * ckv_src_row_b, ckv_copy_b);
                        if (ckv_pad_b > 0u) std::memset(c_dst + ckv_copy_b, 0, ckv_pad_b);
                        c_dst += ckv_dram_stride;
                    }
                }
            });
            return;
        }
    }

    // General / multi-slab path: persistent generation table (zero per-call malloc/memset!) + parallel 8-ch striping.
    if (ws.seen_gen.size() < num_ckv_rows) {
        ws.seen_gen.resize(num_ckv_rows, 0u);
        ws.seen_id.resize(num_ckv_rows, 0u);
    }
    if (ws.uniq_rows.capacity() < std::min<uint32_t>(num_ckv_rows, 131072u)) {
        ws.uniq_rows.reserve(std::min<uint32_t>(num_ckv_rows, 131072u));
    }

    uint32_t t0 = 0u;
    while (t0 < num_tokens) {
        if (++ws.cur_gen == 0u) {
            std::fill(ws.seen_gen.begin(), ws.seen_gen.end(), 0u);
            ws.cur_gen = 1u;
        }
        const uint32_t cur_gen = ws.cur_gen;
        ws.uniq_rows.clear();
        uint32_t min_win = 0xFFFFFFFFu;
        uint32_t max_win_end = 0u;
        uint32_t max_sel_in_slab = 0u;
        uint32_t t_end = t0;

        while (t_end < num_tokens) {
            const uint32_t nw = win_counts ? win_counts[t_end] : 0u;
            const uint32_t w0 = (nw > 0u && win_row0) ? win_row0[t_end] : 0u;
            if (nw > 0u && w0 + nw > num_win_rows) {
                throw std::runtime_error("exec_sparse_attn: win_row0 + n_win exceeds num_win_rows");
            }
            const uint32_t ns = sel_counts ? sel_counts[t_end] : 0u;
            if (ns > BH_SA_MAX_SEL) {
                throw std::runtime_error("exec_sparse_attn: n_sel exceeds BH_SA_MAX_SEL (512)");
            }
            uint32_t cand_min_w = min_win;
            uint32_t cand_max_w = max_win_end;
            if (nw > 0u) {
                if (w0 < cand_min_w) cand_min_w = w0;
                if (w0 + nw > cand_max_w) cand_max_w = w0 + nw;
            }
            const uint32_t cand_n_win = (cand_max_w > cand_min_w) ? (cand_max_w - cand_min_w) : 0u;
            const uint32_t cand_max_sel = std::max(max_sel_in_slab, ns);
            const uint32_t cand_sel_stride = ((cand_max_sel * 4u) + 63u) & ~63u;

            uint32_t added_uniq = 0u;
            const uint32_t so = (ns > 0u && sel_offsets) ? sel_offsets[t_end] : 0u;
            if (ns > 0u) {
                for (uint32_t k = 0u; k < ns; ++k) {
                    const uint32_t r = sel_indices[so + k];
                    if (r >= num_ckv_rows) {
                        throw std::runtime_error("exec_sparse_attn: sel_idx out of bounds");
                    }
                    if (ws.seen_gen[r] != cur_gen) {
                        ws.seen_gen[r] = cur_gen;
                        ws.seen_id[r] = uint32_t(ws.uniq_rows.size());
                        ws.uniq_rows.push_back(r);
                        ++added_uniq;
                    }
                }
            }

            const uint64_t need = sa_slab_bytes_per_ch(t_end - t0 + 1u, cand_sel_stride, cand_n_win,
                                                       uint32_t(ws.uniq_rows.size()), ckv_is_bf16);
            if (need > dram_scratch_bytes) {
                for (uint32_t a = 0u; a < added_uniq; ++a) {
                    const uint32_t r = ws.uniq_rows.back();
                    ws.seen_gen[r] = 0u;
                    ws.uniq_rows.pop_back();
                }
                if (t_end == t0) {
                    throw std::runtime_error("exec_sparse_attn: single token exceeds dram_scratch_bytes");
                }
                break;
            }
            min_win = cand_min_w;
            max_win_end = cand_max_w;
            max_sel_in_slab = cand_max_sel;
            ++t_end;
        }

        const size_t si = ws.num_slabs++;
        if (ws.slabs.size() < ws.num_slabs) ws.slabs.resize(ws.num_slabs);
        SaPreparedSlab &sl = ws.slabs[si];
        const uint32_t cur_t = t_end - t0;
        const uint32_t sel_stride_bytes = ((max_sel_in_slab * 4u) + 63u) & ~63u;
        const uint32_t win_base = (max_win_end > min_win) ? min_win : 0u;
        const uint32_t n_win_slab = (max_win_end > min_win) ? (max_win_end - min_win) : 0u;
        const uint32_t n_ckv_slab = uint32_t(ws.uniq_rows.size());
        sa_init_slab_layout(sl, t0, cur_t, sel_stride_bytes, win_base, n_win_slab, n_ckv_slab, ckv_dram_stride);

        const uint32_t *seen_id_p = ws.seen_id.data();
        const uint32_t *uniq_p = ws.uniq_rows.data();
        dispatch_8ch([&](uint32_t ch) {
            uint8_t *m_dst = sl.meta_ch[ch].data();
            uint8_t *s_dst = (sl.sel_stride_bytes > 0u) ? sl.sel_ch[ch].data() : nullptr;
            for (uint32_t lt = ch; lt < sl.cur_t; lt += BH_DRAM_CHANNELS) {
                const uint32_t gt = t0 + lt;
                const uint32_t nw = win_counts ? win_counts[gt] : 0u;
                const uint32_t ns = sel_counts ? sel_counts[gt] : 0u;
                alignas(64) uint8_t m_raw[64] = {};
                BhSparseAttnTokMeta m{};
                m.win_row0 = (nw > 0u && win_row0) ? (win_row0[gt] - sl.win_base_row) : 0u;
                m.n_win = nw;
                m.n_sel = ns;
                std::memcpy(m_raw, &m, sizeof(m));
                std::memcpy(m_dst, m_raw, 64u);
                m_dst += 64u;
                if (s_dst != nullptr) {
                    uint32_t *dst_sel = reinterpret_cast<uint32_t *>(s_dst);
                    if (ns > 0u) {
                        const uint32_t so = sel_offsets ? sel_offsets[gt] : 0u;
                        for (uint32_t k = 0u; k < ns; ++k) {
                            dst_sel[k] = seen_id_p[sel_indices[so + k]];
                        }
                    }
                    const uint32_t copy_b = ns * 4u;
                    if (copy_b < sl.sel_stride_bytes) {
                        std::memset(s_dst + copy_b, 0, sl.sel_stride_bytes - copy_b);
                    }
                    s_dst += sl.sel_stride_bytes;
                }
            }
            if (sl.n_win_slab > 0u && win_bf16 != nullptr) {
                uint8_t *w_dst = sl.win_ch[ch].data();
                for (uint32_t r = ch; r < sl.n_win_slab; r += BH_DRAM_CHANNELS) {
                    std::memcpy(w_dst, win_bf16 + size_t(sl.win_base_row + r) * BH_SA_HD, BH_SA_BF16_ROW_BYTES);
                    w_dst += BH_SA_BF16_ROW_BYTES;
                }
            }
            if (sl.n_ckv_slab > 0u && ckv_rows != nullptr) {
                uint8_t *c_dst = sl.ckv_ch[ch].data();
                for (uint32_t u = ch; u < sl.n_ckv_slab; u += BH_DRAM_CHANNELS) {
                    std::memcpy(c_dst, ckv_rows + size_t(uniq_p[u]) * ckv_src_row_b, ckv_copy_b);
                    if (ckv_pad_b > 0u) std::memset(c_dst + ckv_copy_b, 0, ckv_pad_b);
                    c_dst += ckv_dram_stride;
                }
            }
        });
        t0 = t_end;
    }
}

void BlackholeDevice::exec_sparse_attn(const uint16_t *q_bf16, uint32_t q_tok_stride_elems,
                                       const uint16_t *win_bf16, uint32_t num_win_rows,
                                       const uint32_t *win_row0, const uint32_t *win_counts,
                                       const uint8_t *ckv_rows, uint32_t num_ckv_rows, uint32_t ckv_row_stride_bytes,
                                       bool ckv_is_bf16,
                                       const uint32_t *sel_indices, const uint32_t *sel_offsets,
                                       const uint32_t *sel_counts,
                                       const float *sink_16, float scale,
                                       uint32_t num_tokens,
                                       void *o_out, uint32_t o_tok_stride_elems, bool out_fp32,
                                       uint64_t dram_scratch_base, uint64_t dram_scratch_bytes,
                                       bool lofi) {
    if (num_tokens == 0u) return;
    if (!q_bf16 || !o_out) {
        throw std::invalid_argument("exec_sparse_attn requires non-null q_bf16 and o_out");
    }
    if (dram_scratch_base + dram_scratch_bytes > kBar4WindowBytes) {
        throw std::runtime_error("exec_sparse_attn scratch exceeds BAR4 4 GiB DRAM window");
    }
    thread_local SaSlabWorkspace tl_ws;
    prepare_sa_slabs_into(win_bf16, num_win_rows, win_row0, win_counts,
                          ckv_rows, num_ckv_rows, ckv_row_stride_bytes, ckv_is_bf16,
                          sel_indices, sel_offsets, sel_counts, num_tokens, dram_scratch_bytes,
                          nullptr, false, tl_ws);
    run_sa_slabs_on_device(
        *this, impl_->map4, impl_->dma_buf, impl_->dma_noc_addr, impl_->fast_seq, coords_.size(), id_,
        [this](size_t t, uint32_t a) { return impl_->read_l1_u32(t, a); },
        [this](size_t t, uint32_t a, uint32_t v) { impl_->write_l1_u32(t, a, v); },
        tl_ws.slabs.data(), tl_ws.num_slabs, q_bf16, q_tok_stride_elems, sink_16, scale, ckv_is_bf16, out_fp32, lofi,
        o_out, o_tok_stride_elems, dram_scratch_base);
}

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
                               bool lofi,
                               const Tp4ParallelFn &parallel_chips,
                               bool sel_pre_deduped,
                               SaSlabWorkspace *workspace) {
    if (num_tokens == 0u) return;
    const uint32_t q_stride = q_tok_stride_elems ? q_tok_stride_elems : (64u * BH_SA_HD);
    const uint32_t o_stride = o_tok_stride_elems ? o_tok_stride_elems : (64u * BH_SA_HD);
    const uint32_t o_elem_b = out_fp32 ? 4u : 2u;

    thread_local SaSlabWorkspace tl_ws;
    SaSlabWorkspace &ws = workspace ? *workspace : tl_ws;

    // Deduplicate (skipped when sel_pre_deduped=true & 1-slab fits) & parallel 8-ch stripe ONCE for all 4 chips!
    prepare_sa_slabs_into(win_bf16, num_win_rows, win_row0, win_counts,
                          ckv_rows, num_ckv_rows, ckv_row_stride_bytes, ckv_is_bf16,
                          sel_indices, sel_offsets, sel_counts, num_tokens, dram_scratch_bytes,
                          parallel_chips, sel_pre_deduped, ws);

    uint8_t *o_u8 = reinterpret_cast<uint8_t *>(o_out_64h);
    auto run_chip = [&](int ci) {
        const uint32_t c = uint32_t(ci);
        BlackholeDevice &dev = *devs[c];
        if (dram_scratch_base + dram_scratch_bytes > kBar4WindowBytes) {
            throw std::runtime_error("exec_sparse_attn_tp4 scratch exceeds BAR4 4 GiB DRAM window");
        }
        const uint16_t *qc = q_bf16_64h + size_t(c) * BH_SA_HEADS_CHIP * BH_SA_HD;
        void *oc = o_u8 + size_t(c) * BH_SA_HEADS_CHIP * BH_SA_HD * o_elem_b;
        const float *sc = sink_64 ? (sink_64 + size_t(c) * BH_SA_HEADS_CHIP) : nullptr;
        run_sa_slabs_on_device(
            dev, dev.impl_->map4, dev.impl_->dma_buf, dev.impl_->dma_noc_addr,
            dev.impl_->fast_seq, dev.coords_.size(), dev.id_,
            [&dev](size_t t, uint32_t a) { return dev.impl_->read_l1_u32(t, a); },
            [&dev](size_t t, uint32_t a, uint32_t v) { dev.impl_->write_l1_u32(t, a, v); },
            ws.slabs.data(), ws.num_slabs, qc, q_stride, sc, scale, ckv_is_bf16, out_fp32, lofi,
            oc, o_stride, dram_scratch_base);
    };

    if (parallel_chips) {
        parallel_chips(4, run_chip);
    } else {
        std::array<std::thread, 4> th;
        std::array<std::exception_ptr, 4> ex{};
        for (int c = 0; c < 4; ++c) {
            th[size_t(c)] = std::thread([&, c]() {
                try {
                    run_chip(c);
                } catch (...) {
                    ex[size_t(c)] = std::current_exception();
                }
            });
        }
        for (auto &t : th) t.join();
        for (size_t c = 0u; c < 4u; ++c) {
            if (ex[c]) std::rethrow_exception(ex[c]);
        }
    }
}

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
                          bool lofi) {
    exec_sparse_attn_tp4_pool(devs, q_bf16_64h, q_tok_stride_elems,
                              win_bf16, num_win_rows, win_row0, win_counts,
                              ckv_rows, num_ckv_rows, ckv_row_stride_bytes, ckv_is_bf16,
                              sel_indices, sel_offsets, sel_counts,
                              sink_64, scale, num_tokens,
                              o_out_64h, o_tok_stride_elems, out_fp32,
                              dram_scratch_base, dram_scratch_bytes, lofi,
                              nullptr, false, nullptr);
}

} // namespace bh_gsq
