// SPDX-License-Identifier: Apache-2.0
// Blackhole BRISC persistent firmware for BH-GSQ-Engine:
// Supports hardware-native zero-overhead Bfp2_b (15), Bfp4_b (7), Bfp8_b (6), BF16 (5)
// AND in-tile non-uniform 3-bit GSQ codebook BH-IQ3 (32) in a single mixed-precision run loop.

#include <bit>
#include <stdint.h>

#include "bh_gsq_abi.h"
#include "ckernel_ops.h"
#include "fw.h"
#include "tensix.h"

#include "bh_gsq_sfpu.inc"

// Generalized Dst-row SFPU fold for Direct-in-Dst 8-row groups g = 0..3 (dst_base = 0, 16, 32, 48).
static inline void sfpu_mvmul_fold_at(uint32_t dst_base, bool need_hi4) {
    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dst_base + 0u));
    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, dst_base + 2u));
    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, dst_base + 8u));
    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, dst_base + 10u));
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dst_base + 0u));
    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, dst_base + 2u));
    if (need_hi4) {
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dst_base + 4u));
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, dst_base + 6u));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, dst_base + 12u));
        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, dst_base + 14u));
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dst_base + 4u));
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, dst_base + 6u));
    }
}

static_assert(BH_FW_END == 0x024000u && BH_CTRL_BASE == 0x026000u,
              "src/bh_gsq.ld must match BH_FW_END and BH_CTRL_BASE");

#ifndef WAIT_UNPACK1
#define WAIT_UNPACK1 (1u << 2)
#endif

#define NOC_READ_CMD_BUF     0u
#define NOC_WRITE_CMD_BUF    1u
#define NOC_CAST_CMD_BUF     3u
#define NOC_ID_CAST          8u
#define NOC_WR_SENT_BASE     0x280u
#define NOC_CTRL_MCAST_VC4   (0x2u | 0x20u | 0x80u | (4u << 13)) // posted 2D multicast on static VC4, src excluded
#define NOC_MAX_BULK         16384u
#define NOC_RD_RESP_RECEIVED (NOC_COUNTER_BASE + 2u * 4u)
#define MVMUL_B_STRIDE_BYTES 32u

static inline void cfg(uint32_t reg, uint32_t value) {
    PHYS_WR32(TENSIX_CFG_BASE + reg * sizeof(uint32_t), value);
}

static inline void pack_config(bool read_32b, bool fp32_out, bool l1_accumulate) {
    cfg(18u, read_32b ? 1u : 0u);
    cfg(70u, fp32_out ? 0x00000001u : 0x00000551u);
    cfg(71u, l1_accumulate ? 0x00080000u : 0u);
}

static inline void math_pack_config(uint32_t src_a, uint32_t src_b, uint32_t pack_intermediate, bool fpu_fp32) {
    cfg(1u, (src_a << 17) | (src_b << 21) | (pack_intermediate << 25) | (uint32_t(fpu_fp32) << 29));
}

static inline void unpack0_config(uint32_t format, uint32_t x_dim, uint32_t y_dim, uint32_t z_dim, bool transpose,
                                  bool unpack_to_dst) {
    cfg(64u, (x_dim << 16) | 0x10u | format);
    cfg(65u, (z_dim << 16) | y_dim);
    cfg(72u, format | (uint32_t(transpose) << 8) | (uint32_t(unpack_to_dst) << 11));
    cfg(73u, unpack_to_dst ? 0x11u : 0x03u);
    TTI_SETC16(5u, unpack_to_dst ? 0u : 4u);
}

static inline void unpack1_descriptor(uint32_t format, uint32_t x_dim) {
    cfg(112u, (x_dim << 16) | 0x10u | format);
}

static inline void unpack0_destination(uint32_t tile_x_dim) {
    cfg(86u, (tile_x_dim << 16) | tile_x_dim);
}

static inline void set_base_cfg(L1Base base, uint32_t l1_addr) {
    cfg(uint32_t(base), l1_addr / 16u - 1u);
}

static inline void pack_source_y_stride(uint32_t bytes) {
    cfg(12u, bytes << 16);
}

static inline void noc_wr(uint32_t offset, uint32_t value) {
    PHYS_WR32(NOC0_BASE + offset, value);
}

static inline uint32_t noc_rd(uint32_t offset) {
    return PHYS_RD32(NOC0_BASE + offset);
}

static inline uint32_t noc_cmd_offset(uint32_t cmd_buf, uint32_t reg) {
    return cmd_buf * NOC_CMD_BUF_OFFSET + reg;
}

static inline uint32_t noc_own_coord() {
    return noc_rd(NOC_ID_LOGICAL) & 0xFFFu;
}

static inline uint64_t wall_clock64() {
    const uint32_t lo = PHYS_RD32(0xFFB121F0u);
    const uint32_t hi = PHYS_RD32(0xFFB121F8u);
    return (uint64_t(hi) << 32) | uint64_t(lo);
}

// Bounded poll guard & sticky error fail-stop
static uint32_t bh_reads_issued = 0u;

[[noreturn, gnu::noinline]] static void fail_stop(uint32_t code) {
    PHYS_WR32(BH_ERROR_ADDR, code);
    PHYS_WR32(BH_WAYPOINT_ADDR, noc_rd(NOC_CMD_BUF_AVAIL));
    PHYS_WR32(BH_ARG1_ADDR, noc_rd(NOC_CMD_CTRL));
    FENCE_L1();
    for (;;) {
        __asm__ volatile("nop");
    }
}

#define BH_WAIT(cond, limit, code)                                                                                     \
    do {                                                                                                               \
        uint32_t _lim = (limit);                                                                                       \
        while (!(cond)) {                                                                                              \
            if (--_lim == 0u) {                                                                                        \
                fail_stop((code));                                                                                     \
            }                                                                                                          \
        }                                                                                                              \
    } while (0)

static inline void wait_tensix(uint32_t wait_mask) {
    volatile uint32_t *done = reinterpret_cast<volatile uint32_t *>(TENSIX_REGFILE_BASE + 63u * sizeof(uint32_t));
    *done = 0u;
    BH_WAIT(!*done, 0x01000000u, 0xBAD10001u);
    TTI_STALLWAIT(STALL_THCON, wait_mask);
    TTI_SETDMAREG(0u, 1u, 0u, 126u);
    BH_WAIT(*done, 0x04000000u, 0xBAD10002u);
}

[[gnu::noinline]] static void noc_wait_cmd_accepted(uint32_t cmd_buf) {
    BH_WAIT(!noc_rd(noc_cmd_offset(cmd_buf, NOC_CMD_CTRL)), 0x04000000u, 0xBAD20004u);
}

[[gnu::noinline]] static void noc_wait_cmd_fifos_empty() {
    BH_WAIT(noc_rd(NOC_CMD_BUF_AVAIL) == 0x10101010u, 0x04000000u, 0xBAD20005u);
}

static void noc_wait_cmd_ready(uint32_t cmd_buf) {
    BH_WAIT(!noc_rd(noc_cmd_offset(cmd_buf, NOC_CMD_CTRL)) &&
                (((noc_rd(NOC_CMD_BUF_AVAIL) >> (8u * cmd_buf)) & 0xFFu) != 0u),
            0x04000000u, 0xBAD20001u);
}

static void noc_fire_cmd(uint32_t cmd_buf) {
    noc_wr(noc_cmd_offset(cmd_buf, NOC_CMD_CTRL), 1u);
    noc_wait_cmd_accepted(cmd_buf);
}

static inline void noc_read_async_id(uint32_t id, uint32_t src_coord, uint32_t src_addr, uint32_t dst_addr,
                                     uint32_t size) {
    noc_wait_cmd_ready(NOC_READ_CMD_BUF);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_LO), src_addr);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_HI), src_coord);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_LO), dst_addr);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_PACKET_TAG), (id & 0xFu) << 10);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_AT_LEN_BE), size);
    noc_fire_cmd(NOC_READ_CMD_BUF);
    ++bh_reads_issued;
}

[[gnu::noinline]] static void noc_wait_outstanding_id(uint32_t id) {
    noc_wait_cmd_fifos_empty();
    const uint32_t off = NOC_COUNTER_BASE + (NOC_MST_REQS_OUTSTANDING_ID0 + (id & 0xFu)) * 4u;
    BH_WAIT(!(noc_rd(off) & 0xFFu), 0x04000000u, 0xBAD20002u | (id & 0xFu));
}

[[gnu::noinline]] static void noc_reads_landed(uint32_t site) {
    BH_WAIT(int32_t(noc_rd(NOC_RD_RESP_RECEIVED) - bh_reads_issued) >= 0, 0x04000000u,
            0xBAD5F500u | (site & 0xFFu));
}

static void read_strip(uint32_t coord, uint32_t addr, uint32_t bytes, uint32_t dst, uint32_t id) {
    for (uint32_t done = 0u; done < bytes; done += NOC_MAX_BULK) {
        const uint32_t rest = bytes - done;
        noc_read_async_id(id, coord, addr + done, dst + done, rest < NOC_MAX_BULK ? rest : NOC_MAX_BULK);
    }
}

[[gnu::noinline]] static void noc_write_async(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_addr, uint32_t size) {
    noc_wait_cmd_ready(NOC_WRITE_CMD_BUF);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_LO), src_addr);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_LO), dst_addr);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_HI), dst_coord);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_AT_LEN_BE), size);
    noc_fire_cmd(NOC_WRITE_CMD_BUF);
}

static void noc_write_bulk(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_addr, uint32_t bytes) {
    for (uint32_t done = 0u; done < bytes; done += NOC_MAX_BULK) {
        const uint32_t rest = bytes - done;
        noc_write_async(dst_coord, dst_addr + done, src_addr + done, rest < NOC_MAX_BULK ? rest : NOC_MAX_BULK);
    }
}

static void noc_wait_writes() {
    noc_wait_outstanding_id(0u);
}

// Parameterized Dual-NoC (NoC0 / NoC1) gather write helpers:
// Even slaves gather over NoC0, odd slaves gather over NoC1 -> 2x Tile 0 ingress bandwidth!
[[gnu::noinline]] static void noc_wait_writes_on(uint32_t noc_base) {
    BH_WAIT(PHYS_RD32(noc_base + NOC_CMD_BUF_AVAIL) == 0x10101010u, 0x04000000u, 0xBAD20015u);
    const uint32_t off = NOC_COUNTER_BASE + NOC_MST_REQS_OUTSTANDING_ID0 * 4u;
    BH_WAIT(!(PHYS_RD32(noc_base + off) & 0xFFu), 0x04000000u, 0xBAD20012u);
}

[[gnu::noinline]] static void noc_write_async_on(uint32_t noc_base, uint32_t dst_coord, uint32_t dst_addr,
                                                 uint32_t src_addr, uint32_t size) {
    const uint32_t cmd = noc_base + NOC_WRITE_CMD_BUF * NOC_CMD_BUF_OFFSET;
    BH_WAIT(!PHYS_RD32(cmd + NOC_CMD_CTRL) &&
                (((PHYS_RD32(noc_base + NOC_CMD_BUF_AVAIL) >> (8u * NOC_WRITE_CMD_BUF)) & 0xFFu) != 0u),
            0x04000000u, 0xBAD20011u);
    PHYS_WR32(cmd + NOC_TARG_ADDR_LO, src_addr);
    PHYS_WR32(cmd + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(cmd + NOC_RET_ADDR_HI, dst_coord);
    PHYS_WR32(cmd + NOC_AT_LEN_BE, size);
    PHYS_WR32(cmd + NOC_CMD_CTRL, 1u);
    BH_WAIT(!PHYS_RD32(cmd + NOC_CMD_CTRL), 0x04000000u, 0xBAD20014u);
}

static void noc_write_bulk_on(uint32_t noc_base, uint32_t dst_coord, uint32_t dst_addr,
                              uint32_t src_addr, uint32_t bytes) {
    for (uint32_t done = 0u; done < bytes; done += NOC_MAX_BULK) {
        const uint32_t rest = bytes - done;
        noc_write_async_on(noc_base, dst_coord, dst_addr + done, src_addr + done,
                           rest < NOC_MAX_BULK ? rest : NOC_MAX_BULK);
    }
}

// Zero-FP IEEE-754 round-to-nearest-even FP32 -> BF16 in-place conversion (count must be even; 4x unrolled).
[[gnu::noinline]] static void convert_f32_to_bf16_inplace(uint32_t l1_addr, uint32_t count) {
    FENCE();
    const uint32_t *src = reinterpret_cast<const uint32_t *>(l1_addr);
    uint32_t *dst = reinterpret_cast<uint32_t *>(l1_addr);
    uint32_t i = 0u;
    for (; i + 8u <= count; i += 8u) {
        const uint32_t u0 = src[i + 0u], u1 = src[i + 1u], u2 = src[i + 2u], u3 = src[i + 3u];
        const uint32_t u4 = src[i + 4u], u5 = src[i + 5u], u6 = src[i + 6u], u7 = src[i + 7u];
        const uint32_t p0 = pack_u16((u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16,
                                     (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) >> 16);
        const uint32_t p1 = pack_u16((u2 + 0x7FFFu + ((u2 >> 16) & 1u)) >> 16,
                                     (u3 + 0x7FFFu + ((u3 >> 16) & 1u)) >> 16);
        const uint32_t p2 = pack_u16((u4 + 0x7FFFu + ((u4 >> 16) & 1u)) >> 16,
                                     (u5 + 0x7FFFu + ((u5 >> 16) & 1u)) >> 16);
        const uint32_t p3 = pack_u16((u6 + 0x7FFFu + ((u6 >> 16) & 1u)) >> 16,
                                     (u7 + 0x7FFFu + ((u7 >> 16) & 1u)) >> 16);
        const uint32_t d = i >> 1;
        dst[d + 0u] = p0; dst[d + 1u] = p1; dst[d + 2u] = p2; dst[d + 3u] = p3;
    }
    for (; i < count; i += 2u) {
        const uint32_t u0 = src[i];
        const uint32_t u1 = src[i + 1u];
        const uint32_t b0 = (u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16;
        const uint32_t b1 = (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) >> 16;
        dst[i >> 1] = pack_u16(b0, b1);
    }
    FENCE_L1();
}

[[gnu::noinline]] static void noc_mcast_wait_sent() {
    noc_wait_cmd_fifos_empty();
    BH_WAIT(!(noc_rd(NOC_WR_SENT_BASE + NOC_ID_CAST * 4u) & 0xFFu), 0x04000000u, 0xBAD20008u);
}

static void noc_mcast_send_rect(uint32_t rect, uint32_t src_addr, uint32_t dst_addr, uint32_t bytes) {
    for (uint32_t done = 0u; done < bytes; done += NOC_MAX_BULK) {
        const uint32_t rest = bytes - done;
        const uint32_t sz = rest < NOC_MAX_BULK ? rest : NOC_MAX_BULK;
        noc_wait_cmd_ready(NOC_CAST_CMD_BUF);
        noc_wr(noc_cmd_offset(NOC_CAST_CMD_BUF, NOC_TARG_ADDR_LO), src_addr + done);
        noc_wr(noc_cmd_offset(NOC_CAST_CMD_BUF, NOC_RET_ADDR_LO), dst_addr + done);
        noc_wr(noc_cmd_offset(NOC_CAST_CMD_BUF, NOC_RET_ADDR_HI), rect);
        noc_wr(noc_cmd_offset(NOC_CAST_CMD_BUF, NOC_AT_LEN_BE), sz);
        noc_fire_cmd(NOC_CAST_CMD_BUF);
    }
}

[[gnu::noinline]] static void noc_mcast_all(uint32_t src_addr, uint32_t dst_addr, uint32_t bytes) {
    const uint32_t n_rects = PHYS_RD32(BH_MCAST_COUNT_ADDR);
    for (uint32_t r = 0u; r < n_rects; ++r) {
        const uint32_t rect = PHYS_RD32(BH_MCAST_RECTS_ADDR + r * 4u);
        if (rect != 0u) {
            noc_mcast_send_rect(rect, src_addr, dst_addr, bytes);
        }
    }
}

[[gnu::noinline]] static void noc_read_wide_bulk_async_id(uint32_t id, uint32_t src_coord, uint64_t src_addr, uint32_t dst_addr,
                                                          uint32_t bytes) {
    for (uint32_t done = 0u; done < bytes; done += NOC_MAX_BULK) {
        const uint32_t rest = bytes - done;
        const uint32_t sz = rest < NOC_MAX_BULK ? rest : NOC_MAX_BULK;
        const uint64_t sa = src_addr + done;
        noc_wait_cmd_ready(NOC_READ_CMD_BUF);
        noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_LO), uint32_t(sa));
        noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), uint32_t(sa >> 32));
        noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_HI), src_coord);
        noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_LO), dst_addr + done);
        noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_PACKET_TAG), (id & 0xFu) << 10);
        noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_AT_LEN_BE), sz);
        noc_fire_cmd(NOC_READ_CMD_BUF);
        ++bh_reads_issued;
    }
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
}

[[gnu::noinline]] static void noc_read_wide_bulk(uint32_t src_coord, uint64_t src_addr, uint32_t dst_addr, uint32_t bytes) {
    noc_read_wide_bulk_async_id(0u, src_coord, src_addr, dst_addr, bytes);
    noc_wait_outstanding_id(0u);
    noc_reads_landed(0x50u);
}

[[gnu::noinline]] static void noc_write_wide_bulk(uint32_t dst_coord, uint64_t dst_addr, uint32_t src_addr, uint32_t bytes) {
    for (uint32_t done = 0u; done < bytes; done += NOC_MAX_BULK) {
        const uint32_t rest = bytes - done;
        const uint32_t sz = rest < NOC_MAX_BULK ? rest : NOC_MAX_BULK;
        const uint64_t da = dst_addr + done;
        noc_wait_cmd_ready(NOC_WRITE_CMD_BUF);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_LO), src_addr + done);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_LO), uint32_t(da));
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), uint32_t(da >> 32));
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_HI), dst_coord);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_AT_LEN_BE), sz);
        noc_fire_cmd(NOC_WRITE_CMD_BUF);
    }
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), 0u);
}

// -----------------------------------------------------------------------------
// Tensix MatVec primitives (matches verified Blackhole MVMUL pipeline)

static void mvmul_unpack64() {
    TTI(unpacr({.flip_src = true}));
    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
    TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
}

[[gnu::always_inline]] static inline void mvmul_math64(uint32_t phases) {
    TTI_MVMUL(0u, 1u, 2u, 0u);
    TTI_MVMUL(0u, 1u, 2u, 8u);
    TTI_MVMUL(0u, 1u, 2u, 0u);
    if (phases == 1u) {
        TTI_MVMUL(3u, 1u, 7u, 8u);
    } else {
        TTI_MVMUL(0u, 1u, 4u, 8u);
        TTI_MVMUL(0u, 1u, 2u, 0u);
        TTI_MVMUL(0u, 1u, 2u, 8u);
        TTI_MVMUL(0u, 1u, 2u, 0u);
        TTI_MVMUL(3u, 1u, 7u, 8u);
    }
}

static inline void set_dma_reg(uint32_t value) {
    tensix_instruction(TT_OP_SETDMAREG(0u, value & 0xFFFFu, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, value >> 16, 0u, 1u));
}

static inline void set_pack_output_base_pipelined(uint32_t output_addr) {
    TTI_STALLWAIT(STALL_THCON, WAIT_PACK);
    set_dma_reg(output_addr / 16u - 1u);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, uint32_t(L1Base::Pack)));
}

// Pack `n_rows` contiguous FP32 Dst rows starting at `dst_row0` into `dst_addr` (0 per-row WRCFG stalls!).
// Uses verified Blackhole ReadIntfSel bitmasks: 0/15 (4 rows), 7 (3 rows), 3 (2 rows), 1 (1 row).
static inline void pack_dst_contiguous(uint32_t dst_addr, uint32_t dst_row0, uint32_t n_rows) {
    if (n_rows == 0u) return;
    set_pack_output_base_pipelined(dst_addr);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row0));
    uint32_t rem = n_rows;
    while (rem > 4u) {
        TTI(pacr({.addr_mod = 1u}));
        rem -= 4u;
    }
    if (rem == 4u)      TTI(pacr({.addr_mod = 2u, .rows = 15u, .last = true}));
    else if (rem == 3u) TTI(pacr({.addr_mod = 2u, .rows = 7u,  .last = true}));
    else if (rem == 2u) TTI(pacr({.addr_mod = 2u, .rows = 3u,  .last = true}));
    else                TTI(pacr({.addr_mod = 2u, .rows = 1u,  .last = true}));
}

[[gnu::always_inline]] static inline void mvmul_math64_8row(uint32_t phases) {
    TTI_MVMUL(0u, 0u, 3u, 0u);
    TTI_MVMUL(0u, 0u, 3u, 8u);
    TTI_MVMUL(0u, 0u, 3u, 0u);
    if (phases == 1u) {
        TTI_MVMUL(3u, 0u, 7u, 8u);
    } else {
        TTI_MVMUL(0u, 0u, 4u, 8u);
        TTI_MVMUL(0u, 0u, 3u, 0u);
        TTI_MVMUL(0u, 0u, 3u, 8u);
        TTI_MVMUL(0u, 0u, 3u, 0u);
        TTI_MVMUL(3u, 0u, 7u, 8u);
    }
}

static void mvmul_setup_counters(uint32_t b_base) {
    set_base_cfg(L1Base::Unpack1, b_base);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

static void mvmul_reset_state() {
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

// Hardware 32-slot Tensix REPLAY buffer for K-step MatMul bodies (cuts BRISC MMIO writes 7x-11x):
// [0..6] unpack64+math64(1), [7..17] unpack64+math64(2), [18..21] math64(1), [22..29] math64(2).
static uint32_t g_replay_mode = 0u; // 1 = 1-row MVMUL, 2 = 8-row MVMUL

[[gnu::noinline]] static void mvmul_record_replay(bool eight_row) {
    const uint32_t want = eight_row ? 2u : 1u;
    if (g_replay_mode == want) {
        return;
    }
    if (!eight_row) {
        TTI_REPLAY(0u, 7u, 0u, 1u);
        mvmul_unpack64();
        mvmul_math64(1u);
        TTI_REPLAY(7u, 11u, 0u, 1u);
        mvmul_unpack64();
        mvmul_math64(2u);
        TTI_REPLAY(18u, 4u, 0u, 1u);
        mvmul_math64(1u);
        TTI_REPLAY(22u, 8u, 0u, 1u);
        mvmul_math64(2u);
    } else {
        TTI_REPLAY(0u, 7u, 0u, 1u);
        mvmul_unpack64();
        mvmul_math64_8row(1u);
        TTI_REPLAY(7u, 11u, 0u, 1u);
        mvmul_unpack64();
        mvmul_math64_8row(2u);
        TTI_REPLAY(18u, 4u, 0u, 1u);
        mvmul_math64_8row(1u);
        TTI_REPLAY(22u, 8u, 0u, 1u);
        mvmul_math64_8row(2u);
    }
    g_replay_mode = want;
}

extern "C" void trisc0_entry();
extern "C" void trisc1_entry();
extern "C" void trisc2_entry();
extern "C" void ncrisc_entry();

static uint32_t g_tcm_lut_owner = 0u; // 1 = BH-IQ3, 2 = BH-TQ1_75 (BRISC only)
static uint32_t g_trisc_seq = 0u;
static uint32_t g_ncrisc_active = 0u; // 1 = 5-core (BRISC+TRISC0/1/2+NCRISC), 0 = 4-core fallback

// Build 3 pre-shifted BFP2_b base-3 LUTs (243 x 4 B x 3 = 2,916 B) + 16 B rem LUT in 1-cycle local TCM
// [0xFFB00080, 0xFFB00BF4). Fits inside BOTH BRISC (8 KiB TCM) and TRISC0/1/2 (4 KiB TCM) with >1 KiB free stack!
// Never emits forbidden BFP2_b code 0b10 (0->0b00, +1->0b01, -1->0b11).
[[gnu::noinline]] static void init_tq1_tcm_lut() {
    uint32_t *L0 = reinterpret_cast<uint32_t *>(0xFFB00080u);
    uint32_t *L1 = reinterpret_cast<uint32_t *>(0xFFB0044Cu);
    uint32_t *L2 = reinterpret_cast<uint32_t *>(0xFFB00818u);
    uint32_t *R  = reinterpret_cast<uint32_t *>(0xFFB00BE4u);
    R[0] = 0u;
    R[1] = 1u << 30;
    R[2] = 3u << 30;
    R[3] = 0u;
    uint32_t idx = 0u;
    for (uint32_t t4 = 0u; t4 < 3u; ++t4) {
        const uint32_t c4 = (t4 == 1u ? 1u : (t4 == 2u ? 3u : 0u)) << 8;
        for (uint32_t t3 = 0u; t3 < 3u; ++t3) {
            const uint32_t c3 = c4 | ((t3 == 1u ? 1u : (t3 == 2u ? 3u : 0u)) << 6);
            for (uint32_t t2 = 0u; t2 < 3u; ++t2) {
                const uint32_t c2 = c3 | ((t2 == 1u ? 1u : (t2 == 2u ? 3u : 0u)) << 4);
                for (uint32_t t1 = 0u; t1 < 3u; ++t1) {
                    const uint32_t c1 = c2 | ((t1 == 1u ? 1u : (t1 == 2u ? 3u : 0u)) << 2);
                    const uint32_t v0 = c1;
                    const uint32_t v1 = c1 | 1u;
                    const uint32_t v2 = c1 | 3u;
                    L0[idx] = v0; L1[idx] = v0 << 10; L2[idx] = v0 << 20; ++idx;
                    L0[idx] = v1; L1[idx] = v1 << 10; L2[idx] = v1 << 20; ++idx;
                    L0[idx] = v2; L1[idx] = v2 << 10; L2[idx] = v2 << 20; ++idx;
                }
            }
        }
    }
}

// Zero-FP, zero-branch, software-pipelined unrolled in-tile BH-TQ1_75 (56 B/tile) -> BFP2_b (80 B/tile).
// Preloads uncached L1 payload words ahead of LUT evaluation across BRISC + TRISC0/1/2 + NCRISC (5 cores).
[[gnu::noinline, gnu::aligned(64)]] static void dequant_tq1_75_range_to_bfp2(const uint8_t *src_chunk, uint8_t *dst_bfp2,
                                                           uint32_t ck_tiles, uint32_t t0, uint32_t t1) {
    if (t0 >= t1) {
        return;
    }
    const uint32_t *__restrict__ meta32 = reinterpret_cast<const uint32_t *>(src_chunk);
    const uint32_t *__restrict__ payload = reinterpret_cast<const uint32_t *>(src_chunk + ck_tiles * 4u);
    uint32_t *__restrict__ dst_exp32 = reinterpret_cast<uint32_t *>(dst_bfp2);
    uint32_t *__restrict__ dst_data32 = reinterpret_cast<uint32_t *>(dst_bfp2 + ck_tiles * 16u);
    const uint32_t *__restrict__ L0 = reinterpret_cast<const uint32_t *>(0xFFB00080u);
    const uint32_t *__restrict__ L1 = reinterpret_cast<const uint32_t *>(0xFFB0044Cu);
    const uint32_t *__restrict__ L2 = reinterpret_cast<const uint32_t *>(0xFFB00818u);
    const uint32_t *__restrict__ R  = reinterpret_cast<const uint32_t *>(0xFFB00BE4u);
    constexpr uint32_t kSplat = 0x01010101u;

    uint32_t next_mword = meta32[t0];
    const uint32_t *tp = payload + t0 * 13u;
    uint32_t next_rem = tp[0];
    uint32_t next_w0 = tp[1];
    uint32_t next_w1 = tp[2];
    uint32_t next_w2 = tp[3];

    for (uint32_t lt = t0; lt < t1; ++lt) {
        const uint32_t mword = next_mword;
        uint32_t rem = next_rem;
        uint32_t w0 = next_w0;
        uint32_t w1 = next_w1;
        uint32_t w2 = next_w2;

        // Preload group 1 words while computing exponent splats (hides uncached L1 load latency!)
        const uint32_t g1_w0 = tp[4];
        const uint32_t g1_w1 = tp[5];
        const uint32_t g1_w2 = tp[6];

        uint32_t *de = dst_exp32 + lt * 4u;
        de[0] = (mword & 0xFFu) * kSplat;
        de[1] = ((mword >> 8) & 0xFFu) * kSplat;
        de[2] = ((mword >> 16) & 0xFFu) * kSplat;
        de[3] = (mword >> 24) * kSplat;

        uint32_t *dd = dst_data32 + lt * 16u;

        // Group 0
        dd[0] = L0[w0 & 0xFFu]         | L1[(w0 >> 8) & 0xFFu]  | L2[(w0 >> 16) & 0xFFu] | R[rem & 3u];
        dd[1] = L0[w0 >> 24]           | L1[w1 & 0xFFu]         | L2[(w1 >> 8) & 0xFFu]  | R[(rem >> 2) & 3u];
        dd[2] = L0[(w1 >> 16) & 0xFFu] | L1[w1 >> 24]           | L2[w2 & 0xFFu]         | R[(rem >> 4) & 3u];
        dd[3] = L0[(w2 >> 8) & 0xFFu]  | L1[(w2 >> 16) & 0xFFu] | L2[w2 >> 24]           | R[(rem >> 6) & 3u];
        rem >>= 8;

        // Preload group 2 words ahead of group 1 evaluation
        const uint32_t g2_w0 = tp[7];
        const uint32_t g2_w1 = tp[8];
        const uint32_t g2_w2 = tp[9];

        // Group 1
        dd[4] = L0[g1_w0 & 0xFFu]         | L1[(g1_w0 >> 8) & 0xFFu]  | L2[(g1_w0 >> 16) & 0xFFu] | R[rem & 3u];
        dd[5] = L0[g1_w0 >> 24]           | L1[g1_w1 & 0xFFu]         | L2[(g1_w1 >> 8) & 0xFFu]  | R[(rem >> 2) & 3u];
        dd[6] = L0[(g1_w1 >> 16) & 0xFFu] | L1[g1_w1 >> 24]           | L2[g1_w2 & 0xFFu]         | R[(rem >> 4) & 3u];
        dd[7] = L0[(g1_w2 >> 8) & 0xFFu]  | L1[(g1_w2 >> 16) & 0xFFu] | L2[g1_w2 >> 24]           | R[(rem >> 6) & 3u];
        rem >>= 8;

        // Preload group 3 words ahead of group 2 evaluation
        const uint32_t g3_w0 = tp[10];
        const uint32_t g3_w1 = tp[11];
        const uint32_t g3_w2 = tp[12];

        // Group 2
        dd[8]  = L0[g2_w0 & 0xFFu]         | L1[(g2_w0 >> 8) & 0xFFu]  | L2[(g2_w0 >> 16) & 0xFFu] | R[rem & 3u];
        dd[9]  = L0[g2_w0 >> 24]           | L1[g2_w1 & 0xFFu]         | L2[(g2_w1 >> 8) & 0xFFu]  | R[(rem >> 2) & 3u];
        dd[10] = L0[(g2_w1 >> 16) & 0xFFu] | L1[g2_w1 >> 24]           | L2[g2_w2 & 0xFFu]         | R[(rem >> 4) & 3u];
        dd[11] = L0[(g2_w2 >> 8) & 0xFFu]  | L1[(g2_w2 >> 16) & 0xFFu] | L2[g2_w2 >> 24]           | R[(rem >> 6) & 3u];
        rem >>= 8;

        // Preload next tile header + group 0 words ahead of group 3 evaluation!
        tp += 13;
        if (lt + 1u < t1) {
            next_mword = meta32[lt + 1u];
            next_rem = tp[0];
            next_w0 = tp[1];
            next_w1 = tp[2];
            next_w2 = tp[3];
        }

        // Group 3
        dd[12] = L0[g3_w0 & 0xFFu]         | L1[(g3_w0 >> 8) & 0xFFu]  | L2[(g3_w0 >> 16) & 0xFFu] | R[rem & 3u];
        dd[13] = L0[g3_w0 >> 24]           | L1[g3_w1 & 0xFFu]         | L2[(g3_w1 >> 8) & 0xFFu]  | R[(rem >> 2) & 3u];
        dd[14] = L0[(g3_w1 >> 16) & 0xFFu] | L1[g3_w1 >> 24]           | L2[g3_w2 & 0xFFu]         | R[(rem >> 4) & 3u];
        dd[15] = L0[(g3_w2 >> 8) & 0xFFu]  | L1[(g3_w2 >> 16) & 0xFFu] | L2[g3_w2 >> 24]           | R[(rem >> 6) & 3u];
    }
    FENCE_L1();
}

// Parallel row-major BF16 [T, K] -> 8-row packed SrcB [kt][8][16] BF16 for K-tile range [kt0, kt1).
// Executed concurrently across BRISC + TRISC0/1/2 + NCRISC (5 cores, pure L1 SRAM, zero Tensix/NoC).
[[gnu::noinline]] static void pack8_bf16_range(const uint8_t *src_base, uint8_t *dst_base, uint32_t rows,
                                               uint32_t in_stride, uint32_t tok_lo, uint32_t tok_hi,
                                               uint32_t kt0, uint32_t kt1) {
    if (kt0 >= kt1) {
        return;
    }
    uint32_t row_off[8];
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t tok = (r < 4u) ? ((tok_lo >> (r * 8u)) & 0xFFu) : ((tok_hi >> ((r - 4u) * 8u)) & 0xFFu);
        row_off[r] = tok * in_stride;
    }
    for (uint32_t kt = kt0; kt < kt1; ++kt) {
        const uint32_t k_byte = kt * 32u;
        uint32_t *d = reinterpret_cast<uint32_t *>(dst_base + kt * 256u);
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint32_t *__restrict__ s = reinterpret_cast<const uint32_t *>(src_base + row_off[r] + k_byte);
            const uint32_t v0 = s[0], v1 = s[1], v2 = s[2], v3 = s[3];
            const uint32_t v4 = s[4], v5 = s[5], v6 = s[6], v7 = s[7];
            d[0] = v0; d[1] = v1; d[2] = v2; d[3] = v3;
            d[4] = v4; d[5] = v5; d[6] = v6; d[7] = v7;
            d += 8;
        }
        for (uint32_t r = rows; r < 8u; ++r) {
            d[0] = 0u; d[1] = 0u; d[2] = 0u; d[3] = 0u;
            d[4] = 0u; d[5] = 0u; d[6] = 0u; d[7] = 0u;
            d += 8;
        }
    }
    FENCE_L1();
}

// Parallel row-major BF16 [T, K] -> K-major SrcB [kt][pad_rows][16] BF16 for K-tile range [kt0, kt1).
// Used by M7b BH_CMD_PREFILL_MOE to repack x_raw / SwiGLU h_raw -> K-major SrcB on all 5 cores!
[[gnu::noinline]] static void pack_km_bf16_range(const uint8_t *src_base, uint8_t *dst_base, uint32_t rows,
                                                 uint32_t in_stride, uint32_t kt0, uint32_t kt1) {
    if (kt0 >= kt1) {
        return;
    }
    const uint32_t pad_rows = (rows + 7u) & ~7u;
    const uint32_t kt_bytes = pad_rows * 32u;
    for (uint32_t kt = kt0; kt < kt1; ++kt) {
        const uint32_t k_byte = kt * 32u;
        uint32_t *d = reinterpret_cast<uint32_t *>(dst_base + kt * kt_bytes);
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint32_t *__restrict__ s = reinterpret_cast<const uint32_t *>(src_base + r * in_stride + k_byte);
            const uint32_t v0 = s[0], v1 = s[1], v2 = s[2], v3 = s[3];
            const uint32_t v4 = s[4], v5 = s[5], v6 = s[6], v7 = s[7];
            d[0] = v0; d[1] = v1; d[2] = v2; d[3] = v3;
            d[4] = v4; d[5] = v5; d[6] = v6; d[7] = v7;
            d += 8;
        }
        for (uint32_t r = rows; r < pad_rows; ++r) {
            d[0] = 0u; d[1] = 0u; d[2] = 0u; d[3] = 0u;
            d[4] = 0u; d[5] = 0u; d[6] = 0u; d[7] = 0u;
            d += 8;
        }
    }
    FENCE_L1();
}

// 5-core RV32IMF weighted FP32/BF16 scatter-accumulate for M8b/M9b BH_CMD_PREFILL_MOE:
// Token-major y_stage[b][s][16] += weights[b] * dn_out[s][b][16] (or dn_out[b][s][16] when dn_is_bs).
// When y_bf16=true, y_stage holds 64B-aligned packed BF16 rows (stride = ((strips*32+63)&~63) bytes) with RNE rounding!
[[gnu::noinline]] static void scatter_acc_sm_range(const float *__restrict__ dn_out, float *__restrict__ y_stage,
                                                   uint32_t strips, uint32_t cur_b, bool dn_is_bs, bool y_bf16,
                                                   uint32_t wt_addr, uint32_t tok_addr, uint32_t b0, uint32_t b1) {
    if (b0 >= b1) return;
    const float *weights = reinterpret_cast<const float *>(wt_addr);
    const uint16_t *tok_ids = tok_addr ? reinterpret_cast<const uint16_t *>(tok_addr) : nullptr;
    if (y_bf16) {
        const uint32_t tile_y_u32 = tok_ids ? (strips * 8u) : ((((strips * 32u) + 63u) & ~63u) >> 2);
        uint32_t *__restrict__ y_u32 = reinterpret_cast<uint32_t *>(y_stage);
        for (uint32_t b = b0; b < b1; ++b) {
            const float w = weights[b];
            const uint32_t dst_row = tok_ids ? uint32_t(tok_ids[b]) : b;
            uint32_t *__restrict__ dst_b = y_u32 + dst_row * tile_y_u32;
            for (uint32_t s = 0u; s < strips; ++s) {
                uint32_t *__restrict__ d = dst_b + s * 8u;
                const float *__restrict__ src = dn_out + (dn_is_bs ? (b * strips + s) : (s * cur_b + b)) * 16u;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t p = d[j];
                    const uint32_t b0_u = p << 16;
                    const uint32_t b1_u = p & 0xFFFF0000u;
                    float a0 = 0.0f, a1 = 0.0f;
                    __builtin_memcpy(&a0, &b0_u, 4u);
                    __builtin_memcpy(&a1, &b1_u, 4u);
                    a0 = a0 + w * src[j * 2u + 0u];
                    a1 = a1 + w * src[j * 2u + 1u];
                    uint32_t u0 = 0u, u1 = 0u;
                    __builtin_memcpy(&u0, &a0, 4u);
                    __builtin_memcpy(&u1, &a1, 4u);
                    d[j] = pack_u16((u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16,
                                    (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) >> 16);
                }
            }
        }
        FENCE_L1();
        return;
    }
    for (uint32_t b = b0; b < b1; ++b) {
        const float w = weights[b];
        const uint32_t dst_row = tok_ids ? uint32_t(tok_ids[b]) : b;
        float *__restrict__ dst_b = y_stage + dst_row * strips * 16u;
        for (uint32_t s = 0u; s < strips; ++s) {
            float *__restrict__ dst = dst_b + s * 16u;
            const float *__restrict__ src = dn_out + (dn_is_bs ? (b * strips + s) : (s * cur_b + b)) * 16u;
            for (uint32_t j = 0u; j < 16u; j += 4u) {
                const float d0 = dst[j + 0u], d1 = dst[j + 1u], d2 = dst[j + 2u], d3 = dst[j + 3u];
                const float s0 = src[j + 0u], s1 = src[j + 1u], s2 = src[j + 2u], s3 = src[j + 3u];
                dst[j + 0u] = d0 + w * s0;
                dst[j + 1u] = d1 + w * s1;
                dst[j + 2u] = d2 + w * s2;
                dst[j + 3u] = d3 + w * s3;
            }
        }
    }
    FENCE_L1();
}

// 5-core out-of-place zero-FP RNE FP32 -> BF16 conversion for u32 pair range [p0, p1) (dst != src).
[[gnu::noinline]] static void convert_f32_to_bf16_range(const uint32_t *__restrict__ src, uint32_t *__restrict__ dst,
                                                        uint32_t p0, uint32_t p1) {
    if (p0 >= p1) return;
    FENCE();
    uint32_t p = p0;
    for (; p + 4u <= p1; p += 4u) {
        const uint32_t i = p << 1;
        const uint32_t u0 = src[i + 0u], u1 = src[i + 1u], u2 = src[i + 2u], u3 = src[i + 3u];
        const uint32_t u4 = src[i + 4u], u5 = src[i + 5u], u6 = src[i + 6u], u7 = src[i + 7u];
        dst[p + 0u] = pack_u16((u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16,
                               (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) >> 16);
        dst[p + 1u] = pack_u16((u2 + 0x7FFFu + ((u2 >> 16) & 1u)) >> 16,
                               (u3 + 0x7FFFu + ((u3 >> 16) & 1u)) >> 16);
        dst[p + 2u] = pack_u16((u4 + 0x7FFFu + ((u4 >> 16) & 1u)) >> 16,
                               (u5 + 0x7FFFu + ((u5 >> 16) & 1u)) >> 16);
        dst[p + 3u] = pack_u16((u6 + 0x7FFFu + ((u6 >> 16) & 1u)) >> 16,
                               (u7 + 0x7FFFu + ((u7 >> 16) & 1u)) >> 16);
    }
    for (; p < p1; ++p) {
        const uint32_t u0 = src[(p << 1) + 0u];
        const uint32_t u1 = src[(p << 1) + 1u];
        dst[p] = pack_u16((u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16,
                          (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) >> 16);
    }
    FENCE_L1();
}

// 5-core strip-major FP32 [s][b][16] -> token-major [b][s][16] (FP32 or bit-exact RNE BF16) for tokens [b0, b1).
[[gnu::noinline]] static void transpose_sb_to_bs_range(const uint32_t *__restrict__ src, uint32_t *__restrict__ dst,
                                                       uint32_t strips, uint32_t batch_n, bool out_bf16,
                                                       uint32_t b0, uint32_t b1) {
    if (b0 >= b1) return;
    FENCE();
    if (out_bf16) {
        for (uint32_t b = b0; b < b1; ++b) {
            uint32_t *__restrict__ d = dst + b * strips * 8u;
            for (uint32_t s = 0u; s < strips; ++s) {
                const uint32_t *__restrict__ sp = src + (s * batch_n + b) * 16u;
                const uint32_t u0 = sp[0], u1 = sp[1], u2 = sp[2], u3 = sp[3];
                const uint32_t u4 = sp[4], u5 = sp[5], u6 = sp[6], u7 = sp[7];
                d[0] = pack_u16((u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16, (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) >> 16);
                d[1] = pack_u16((u2 + 0x7FFFu + ((u2 >> 16) & 1u)) >> 16, (u3 + 0x7FFFu + ((u3 >> 16) & 1u)) >> 16);
                d[2] = pack_u16((u4 + 0x7FFFu + ((u4 >> 16) & 1u)) >> 16, (u5 + 0x7FFFu + ((u5 >> 16) & 1u)) >> 16);
                d[3] = pack_u16((u6 + 0x7FFFu + ((u6 >> 16) & 1u)) >> 16, (u7 + 0x7FFFu + ((u7 >> 16) & 1u)) >> 16);
                const uint32_t u8 = sp[8], u9 = sp[9], u10 = sp[10], u11 = sp[11];
                const uint32_t u12 = sp[12], u13 = sp[13], u14 = sp[14], u15 = sp[15];
                d[4] = pack_u16((u8 + 0x7FFFu + ((u8 >> 16) & 1u)) >> 16, (u9 + 0x7FFFu + ((u9 >> 16) & 1u)) >> 16);
                d[5] = pack_u16((u10 + 0x7FFFu + ((u10 >> 16) & 1u)) >> 16, (u11 + 0x7FFFu + ((u11 >> 16) & 1u)) >> 16);
                d[6] = pack_u16((u12 + 0x7FFFu + ((u12 >> 16) & 1u)) >> 16, (u13 + 0x7FFFu + ((u13 >> 16) & 1u)) >> 16);
                d[7] = pack_u16((u14 + 0x7FFFu + ((u14 >> 16) & 1u)) >> 16, (u15 + 0x7FFFu + ((u15 >> 16) & 1u)) >> 16);
                d += 8;
            }
        }
    } else {
        for (uint32_t b = b0; b < b1; ++b) {
            uint32_t *__restrict__ d = dst + b * strips * 16u;
            for (uint32_t s = 0u; s < strips; ++s) {
                const uint32_t *__restrict__ sp = src + (s * batch_n + b) * 16u;
                const uint32_t v0 = sp[0], v1 = sp[1], v2 = sp[2], v3 = sp[3];
                const uint32_t v4 = sp[4], v5 = sp[5], v6 = sp[6], v7 = sp[7];
                d[0] = v0; d[1] = v1; d[2] = v2; d[3] = v3;
                d[4] = v4; d[5] = v5; d[6] = v6; d[7] = v7;
                const uint32_t v8 = sp[8], v9 = sp[9], v10 = sp[10], v11 = sp[11];
                const uint32_t v12 = sp[12], v13 = sp[13], v14 = sp[14], v15 = sp[15];
                d[8] = v8; d[9] = v9; d[10] = v10; d[11] = v11;
                d[12] = v12; d[13] = v13; d[14] = v14; d[15] = v15;
                d += 16;
            }
        }
    }
    FENCE_L1();
}

// 5-core M8a dist_swi unpacker: [ks = 0..35][te = 0..wave_te-1][16 BF16] -> per-expert down inputs in BH_MOE_GU_ADDR.
// Experts with n_tok == 1 get contiguous 1-row [ks][16] (1152 B); n_tok >= 2 get 8-row SrcB [ks][8][16] (9216 B)!
[[gnu::noinline]] static void pack8_ks_moe_range(const uint8_t *src_h, uint8_t *dst_base,
                                                 uint32_t num_experts, uint32_t wave_te,
                                                 uint32_t ks0, uint32_t ks1) {
    if (ks0 >= ks1) return;
    FENCE();
    const BhMoeExpertEntry *entries =
        reinterpret_cast<const BhMoeExpertEntry *>(BH_MOE_CMD_ADDR + sizeof(BhMoeLayerHeader));
    const uint32_t ks_src_stride = wave_te * 32u;
    for (uint32_t ks = ks0; ks < ks1; ++ks) {
        const uint8_t *s_ks = src_h + ks * ks_src_stride;
        uint32_t te_off = 0u;
        uint8_t *dst_e = dst_base;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            const uint32_t n_tok = entries[e].n_tok;
            if (n_tok <= 1u) {
                const uint32_t *__restrict__ s = reinterpret_cast<const uint32_t *>(s_ks + te_off * 32u);
                uint32_t *__restrict__ d = reinterpret_cast<uint32_t *>(dst_e + ks * 32u);
                const uint32_t v0 = s[0], v1 = s[1], v2 = s[2], v3 = s[3];
                const uint32_t v4 = s[4], v5 = s[5], v6 = s[6], v7 = s[7];
                d[0] = v0; d[1] = v1; d[2] = v2; d[3] = v3;
                d[4] = v4; d[5] = v5; d[6] = v6; d[7] = v7;
                dst_e += 36u * 32u;
            } else {
                const uint32_t *__restrict__ s = reinterpret_cast<const uint32_t *>(s_ks + te_off * 32u);
                uint32_t *__restrict__ d = reinterpret_cast<uint32_t *>(dst_e + ks * 256u);
                for (uint32_t r = 0u; r < n_tok; ++r) {
                    const uint32_t v0 = s[0], v1 = s[1], v2 = s[2], v3 = s[3];
                    const uint32_t v4 = s[4], v5 = s[5], v6 = s[6], v7 = s[7];
                    d[0] = v0; d[1] = v1; d[2] = v2; d[3] = v3;
                    d[4] = v4; d[5] = v5; d[6] = v6; d[7] = v7;
                    s += 8;
                    d += 8;
                }
                for (uint32_t r = n_tok; r < 8u; ++r) {
                    d[0] = 0u; d[1] = 0u; d[2] = 0u; d[3] = 0u;
                    d[4] = 0u; d[5] = 0u; d[6] = 0u; d[7] = 0u;
                    d += 8;
                }
                dst_e += 36u * 256u;
            }
            te_off += n_tok;
        }
    }
    FENCE_L1();
}

// M9a: Pure RV32I IEEE-754 order-preserving key (canonicalizes -0.0f -> +0.0f, zero FP insns!).
static inline uint32_t idx_ord_key_u32(uint32_t u) {
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// M9a: Broadcast threshold & mode state shared between Tile 0 and all 119 slaves (720 B <= 1 KiB).
struct BhIdxThr {
    uint32_t b1[BH_IDX_WAVE_Q];
    uint32_t thr_key[BH_IDX_WAVE_Q];
    uint32_t gt_cnt[BH_IDX_WAVE_Q];
    uint32_t need[BH_IDX_WAVE_Q];
    uint32_t eq_cnt[BH_IDX_WAVE_Q];
    uint8_t  mode[BH_IDX_WAVE_Q];  // 0=EXACT_TIES_TO_T0, 1=NEED_PASS3, 2=ALL_VALID, 3=CAP_TIES
    uint8_t  shift[BH_IDX_WAVE_Q]; // 20 (12-bit) or 14 (18-bit)
    uint32_t any_deep;
    uint32_t pad[15];              // Pad to 768 B (64B-aligned for NoC mcast)
};
static_assert((sizeof(BhIdxThr) & 63u) == 0u, "BhIdxThr must be 64-byte aligned");

// M9a: Per-query staging metadata for 5-core parallel emit + single-wait batched NoC drain (768 B <= 1 KiB).
struct BhIdxEmitMeta {
    uint32_t gt_src;
    uint32_t gt_dst;
    uint32_t eq_src;
    uint32_t eq_dst;
    uint16_t ng_exp;
    uint16_t eq_cap;
    uint16_t ng;
    uint16_t ne;
};
static_assert(sizeof(BhIdxEmitMeta) == 24u, "BhIdxEmitMeta must be 24 bytes");

static constexpr uint32_t IDX_L1_OUT0         = BH_INPUT_ADDR;  // 0x02E000 (128 KiB -> 0x04E000: Tile 0 wave out slot 0)
static constexpr uint32_t IDX_L1_K_STAGE      = 0x04E000u;      // 144 KiB: 3 x 48 KiB triple-buffered K (disjoint from OUT0!)
static constexpr uint32_t IDX_L1_K_STAGE_BYTES = 0x00C000u;     //  48 KiB per stage buffer (12 BF16 or 20 BFP8 strips)
static constexpr uint32_t IDX_L1_HIST_SUM     = 0x04E000u;      //   8 KiB: leader/T0 reduced h[32][64] (post-compute)
static constexpr uint32_t IDX_L1_MY_GT        = 0x052000u;      //   128 B: uint32_t running my_gt[32] (post-compute)
static constexpr uint32_t IDX_L1_MY_CNT_B     = 0x052080u;      //   128 B: BhIdxCntEntry[32] (disjoint from HIST_RECV_L1!)
static constexpr uint32_t IDX_L1_EMIT_META    = 0x052100u;      //   768 B: BhIdxEmitMeta[32] (post-compute)
static constexpr uint32_t IDX_L1_EMIT_STAGE   = 0x053000u;      // 140 KiB: 5-core staged emit payload -> 0x076000
static constexpr uint32_t IDX_L1_EMIT_END     = 0x076000u;
static constexpr uint32_t IDX_L1_WTILE        = 0x076000u;      //   4 KiB: pair W_tile (0x076000..0x077000, DISJOINT from HIST_RECV_L1!)
static constexpr uint32_t IDX_L1_PACR0        = 0x077000u;      //   512 B: 8-row SFPU partial pack slot 0 (DISJOINT from HIST_RECV_L1!)
static constexpr uint32_t IDX_L1_PACR1        = 0x077200u;      //   512 B: 8-row SFPU partial pack slot 1 (DISJOINT from HIST_RECV_L1!)
static constexpr uint32_t IDX_L1_HIST_RECV_L1 = 0x07A000u;      //  72 KiB: 9 x 8 KiB group-leader recv (0x07A000..0x08C000)
static_assert(IDX_L1_PACR1 + 512u <= IDX_L1_HIST_RECV_L1, "M10c WTILE/PACR must stay strictly below HIST_RECV_L1");
static constexpr uint32_t IDX_L1_CNT_TBL      = 0x07A000u;      //  15 KiB: Tile 0 cnt_tbl[120][32] (after P2/P3)
static constexpr uint32_t IDX_L1_EMIT_PLAN_B  = 0x082000u;      //  15 KiB: packed uint32_t[cur_q][120] plan (after P2/P3)
static constexpr uint32_t IDX_L1_THR          = 0x08C000u;      //   768 B: BhIdxThr broadcast struct
static constexpr uint32_t IDX_L1_VALID        = 0x08C400u;      //   128 B: uint32_t my_valid[32] (L1 for 5-core!)
static constexpr uint32_t IDX_L1_HIST_OWN     = 0x08C800u;      //   8 KiB: tile's h[32][64] (fused during compute!)
static constexpr uint32_t IDX_L1_STRIP_MAX    = 0x08E800u;      //  23 KiB: uint32_t[32][<=184] per-strip max -> 0x094400
static constexpr uint32_t IDX_L1_HIST_RECV_L2 = BH_OUTPUT_ADDR; // 0x096000 (88 KiB: Tile 0 L2 recv during hist)
static constexpr uint32_t IDX_L1_TIE_BUF      = BH_OUTPUT_ADDR; // 0x096000 (96 KiB: Tile 0 exact tie buf[32][384])
static_assert(IDX_L1_STRIP_MAX + 32u * 184u * 4u <= BH_OUTPUT_ADDR, "M10c STRIP_MAX must stay below BH_OUTPUT_ADDR");

// M10b BH_CMD_SPARSE_ATTN disjoint L1 map inside [BH_INPUT_ADDR, BH_EXT_RUN_TABLE_ADDR) = [0x02E000, 0x0B0000).
// Never touches TQ1 TCM LUT (0xFFB00080) or BH_EXT_RUN_TABLE_ADDR (0x0B0000..0x0C0000)!
static constexpr uint32_t SA_L1_E4M3_LUT = BH_INPUT_ADDR + 0x00000u; // 0x02E000 (512 B: uint16_t b1[128], b15[128])
static constexpr uint32_t SA_L1_META     = BH_INPUT_ADDR + 0x00200u; // 0x02E200 (64 B: BhSparseAttnTokMeta)
static constexpr uint32_t SA_L1_SEL_IDX  = BH_INPUT_ADDR + 0x00400u; // 0x02E400 (2048 B: uint32_t sel_idx[512])
static constexpr uint32_t SA_L1_M        = BH_INPUT_ADDR + 0x00C00u; // 0x02EC00 (64 B: float m[16])
static constexpr uint32_t SA_L1_DEN      = BH_INPUT_ADDR + 0x00C40u; // 0x02EC40 (256 B: float den[16] + 48 ones)
static constexpr uint32_t SA_L1_ALPHA    = BH_INPUT_ADDR + 0x00D40u; // 0x02ED40 (256 B: float alpha[16] + 48 zeros)
static constexpr uint32_t SA_L1_INV_DEN  = BH_INPUT_ADDR + 0x00E40u; // 0x02EE40 (64 B: float inv_den[16])
static constexpr uint32_t SA_L1_P_KM     = BH_INPUT_ADDR + 0x01000u; // 0x02F000 (2048 B: P_km[n_jt<=4][16][16] BF16)
static constexpr uint32_t SA_L1_S_BUF    = BH_INPUT_ADDR + 0x02000u; // 0x030000 (4096 B: S/diff/P [pad_jb<=64][16] FP32)
static constexpr uint32_t SA_L1_Q_RAW    = BH_INPUT_ADDR + 0x04000u; // 0x032000 (16384 B: raw Q[16][512] BF16)
static constexpr uint32_t SA_L1_Q_A      = BH_INPUT_ADDR + 0x08000u; // 0x036000 (16384 B: col-major Q_A[32][16][16] BF16)
static constexpr uint32_t SA_L1_O_ACC    = BH_INPUT_ADDR + 0x0C000u; // 0x03A000 (32768 B: O_acc[16][512] FP32)
static constexpr uint32_t SA_L1_PV_OUT   = BH_INPUT_ADDR + 0x14000u; // 0x042000 (32768 B: PV[32][16][16] FP32)
static constexpr uint32_t SA_L1_OUT_BUF  = BH_INPUT_ADDR + 0x1C000u; // 0x04A000 (32768 B: O_out[16][512] BF16/FP32)
static constexpr uint32_t SA_L1_KV_KM    = BH_INPUT_ADDR + 0x24000u; // 0x052000 (65536 B: KV_KM[32][pad_jb<=64][16] BF16)
static constexpr uint32_t SA_L1_KV_RAW0  = BH_INPUT_ADDR + 0x34000u; // 0x062000 (65536 B: ping KV raw buf 0)
static constexpr uint32_t SA_L1_KV_RAW1  = BH_INPUT_ADDR + 0x44000u; // 0x072000 (65536 B: pong KV raw buf 1 -> 0x082000)
static_assert(SA_L1_KV_RAW1 + 0x10000u <= BH_EXT_RUN_TABLE_ADDR, "M10b SA L1 map must stay below BH_EXT_RUN_TABLE_ADDR");

// Zero-FP pure-integer E4M3 -> BF16 (1.0x and 1.5x) lookup table (exact for all 128 positive E4M3 codes).
[[gnu::noinline]] static void sa_init_e4m3_lut() {
    uint16_t *b1 = reinterpret_cast<uint16_t *>(SA_L1_E4M3_LUT);
    uint16_t *b15 = b1 + 128u;
    static constexpr uint16_t kSub1[8]  = {0u, 0x3B00u, 0x3B80u, 0x3BC0u, 0x3C00u, 0x3C20u, 0x3C40u, 0x3C60u};
    static constexpr uint16_t kSub15[8] = {0u, 0x3B40u, 0x3BC0u, 0x3C10u, 0x3C40u, 0x3C70u, 0x3C90u, 0x3CA8u};
    for (uint32_t idx = 0u; idx < 128u; ++idx) {
        const uint32_t e = (idx >> 3) & 15u;
        const uint32_t m = idx & 7u;
        if (e == 0u) {
            b1[idx] = kSub1[m];
            b15[idx] = kSub15[m];
        } else if (idx == 127u) {
            b1[idx] = 0x7FC0u;
            b15[idx] = 0x7FC0u;
        } else {
            b1[idx] = uint16_t(((e + 120u) << 7) | (m << 4));
            const uint32_t sig = 24u + 3u * m;
            if (sig < 32u) {
                b15[idx] = uint16_t(((e + 120u) << 7) | ((sig - 16u) << 3));
            } else {
                b15[idx] = uint16_t(((e + 121u) << 7) | ((sig - 32u) << 2));
            }
        }
    }
    FENCE_L1();
}

// 5-core RV32IMF worker for BH_CMD_SPARSE_ATTN:
//   sub=0: pack Q[16][512] BF16 -> col-major Q_A[32][16][16] (split kt in [0,32))
//   sub=1: unpack kKvFp4 (288B payload / 320B stride) -> dual-use KV_KM[32][pad_jb][16] (split j in [0,pad_jb))
//   sub=2: unpack BF16 (1024B/row) -> dual-use KV_KM[32][pad_jb][16] (split j in [0,pad_jb))
//   sub=3: softmax prep: S*scale, m_new, alpha=m_old-m_new, diff=S*scale-m_new (split h in [0,16))
//   sub=4: P sum -> den = den*alpha + sum(P), pack RNE BF16 P_km[n_jt][16][16] (split h in [0,16))
//   sub=5: O_acc[h][0..511] = (first ? 0 : O_acc*alpha[h]) + PV[kt][h][c] (split h in [0,16))
//   sub=6: O_out[h][0..511] = O_acc[h][0..511] * inv_den[h] as BF16 or FP32 (split h in [0,16))
[[gnu::noinline]] static void sa_worker_range(uint32_t sub, uint32_t src, uint32_t dst,
                                              uint32_t e0, uint32_t e1, uint32_t t0, uint32_t t1) {
    if (t0 >= t1) return;
    if (sub == 0u) {
        const uint16_t *__restrict__ q = reinterpret_cast<const uint16_t *>(src);
        uint16_t *__restrict__ qa = reinterpret_cast<uint16_t *>(dst);
        for (uint32_t kt = t0; kt < t1; ++kt) {
            uint16_t *tile = qa + kt * 256u;
            const uint32_t c0 = kt * 16u;
            for (uint32_t c = 0u; c < 16u; ++c) {
                uint16_t *col = tile + c * 16u;
                for (uint32_t h = 0u; h < 16u; ++h) {
                    col[h] = q[h * 512u + c0 + c];
                }
            }
        }
    } else if (sub == 1u) {
        const uint8_t *__restrict__ raw = reinterpret_cast<const uint8_t *>(src);
        const uint32_t jb = e0;
        const uint32_t pad_jb = e1;
        const uint32_t kt_stride_u32 = pad_jb * 8u;
        uint32_t *__restrict__ km32 = reinterpret_cast<uint32_t *>(dst);
        const uint16_t *__restrict__ lut_b1 = reinterpret_cast<const uint16_t *>(SA_L1_E4M3_LUT);
        const uint16_t *__restrict__ lut_b15 = lut_b1 + 128u;
        uint16_t tbl[16];
        tbl[0] = 0u;
        tbl[8] = 0u;
        for (uint32_t j = t0; j < t1; ++j) {
            if (j >= jb) {
                for (uint32_t kt = 0u; kt < 32u; ++kt) {
                    uint32_t *d = km32 + kt * kt_stride_u32 + j * 8u;
                    d[0] = 0u; d[1] = 0u; d[2] = 0u; d[3] = 0u;
                    d[4] = 0u; d[5] = 0u; d[6] = 0u; d[7] = 0u;
                }
                continue;
            }
            const uint8_t *row = raw + j * BH_SA_FP4_DRAM_STRIDE;
            const uint32_t *nib_w = reinterpret_cast<const uint32_t *>(row);
            const uint8_t *scales = row + 256u;
            for (uint32_t kt = 0u; kt < 32u; ++kt) {
                uint32_t *d = km32 + kt * kt_stride_u32 + j * 8u;
                const uint8_t sc = scales[kt];
                const uint32_t s_idx = sc & 0x7Fu;
                if (s_idx == 0u) {
                    d[0] = 0u; d[1] = 0u; d[2] = 0u; d[3] = 0u;
                    d[4] = 0u; d[5] = 0u; d[6] = 0u; d[7] = 0u;
                    continue;
                }
                if (s_idx == 127u) {
                    for (uint32_t k = 1u; k < 8u; ++k) { tbl[k] = 0x7FC0u; tbl[k + 8u] = 0x7FC0u; }
                } else {
                    const uint32_t p_sgn = (sc & 0x80u) ? 0x8000u : 0u;
                    const uint32_t n_sgn = p_sgn ^ 0x8000u;
                    const uint32_t b1 = lut_b1[s_idx];
                    const uint32_t b15 = lut_b15[s_idx];
                    const uint32_t m1 = b1 - 0x80u;
                    const uint32_t m4 = b1 + 0x80u;
                    const uint32_t m5 = b15 + 0x80u;
                    const uint32_t m6 = b1 + 0x100u;
                    const uint32_t m7 = b15 + 0x100u;
                    tbl[1] = uint16_t(m1 | p_sgn);  tbl[9]  = uint16_t(m1 | n_sgn);
                    tbl[2] = uint16_t(b1 | p_sgn);  tbl[10] = uint16_t(b1 | n_sgn);
                    tbl[3] = uint16_t(b15 | p_sgn); tbl[11] = uint16_t(b15 | n_sgn);
                    tbl[4] = uint16_t(m4 | p_sgn);  tbl[12] = uint16_t(m4 | n_sgn);
                    tbl[5] = uint16_t(m5 | p_sgn);  tbl[13] = uint16_t(m5 | n_sgn);
                    tbl[6] = uint16_t(m6 | p_sgn);  tbl[14] = uint16_t(m6 | n_sgn);
                    tbl[7] = uint16_t(m7 | p_sgn);  tbl[15] = uint16_t(m7 | n_sgn);
                }
                const uint32_t w0 = nib_w[kt * 2u + 0u];
                const uint32_t w1 = nib_w[kt * 2u + 1u];
                d[0] = pack_u16(tbl[w0 & 15u],         tbl[(w0 >> 4) & 15u]);
                d[1] = pack_u16(tbl[(w0 >> 8) & 15u],  tbl[(w0 >> 12) & 15u]);
                d[2] = pack_u16(tbl[(w0 >> 16) & 15u], tbl[(w0 >> 20) & 15u]);
                d[3] = pack_u16(tbl[(w0 >> 24) & 15u], tbl[w0 >> 28]);
                d[4] = pack_u16(tbl[w1 & 15u],         tbl[(w1 >> 4) & 15u]);
                d[5] = pack_u16(tbl[(w1 >> 8) & 15u],  tbl[(w1 >> 12) & 15u]);
                d[6] = pack_u16(tbl[(w1 >> 16) & 15u], tbl[(w1 >> 20) & 15u]);
                d[7] = pack_u16(tbl[(w1 >> 24) & 15u], tbl[w1 >> 28]);
            }
        }
    } else if (sub == 2u) {
        const uint32_t *__restrict__ raw32 = reinterpret_cast<const uint32_t *>(src);
        const uint32_t jb = e0;
        const uint32_t pad_jb = e1;
        const uint32_t kt_stride_u32 = pad_jb * 8u;
        uint32_t *__restrict__ km32 = reinterpret_cast<uint32_t *>(dst);
        for (uint32_t j = t0; j < t1; ++j) {
            if (j >= jb) {
                for (uint32_t kt = 0u; kt < 32u; ++kt) {
                    uint32_t *d = km32 + kt * kt_stride_u32 + j * 8u;
                    d[0] = 0u; d[1] = 0u; d[2] = 0u; d[3] = 0u;
                    d[4] = 0u; d[5] = 0u; d[6] = 0u; d[7] = 0u;
                }
            } else {
                const uint32_t *s_row = raw32 + j * 256u;
                for (uint32_t kt = 0u; kt < 32u; ++kt) {
                    const uint32_t *s = s_row + kt * 8u;
                    uint32_t *d = km32 + kt * kt_stride_u32 + j * 8u;
                    const uint32_t v0 = s[0], v1 = s[1], v2 = s[2], v3 = s[3];
                    const uint32_t v4 = s[4], v5 = s[5], v6 = s[6], v7 = s[7];
                    d[0] = v0; d[1] = v1; d[2] = v2; d[3] = v3;
                    d[4] = v4; d[5] = v5; d[6] = v6; d[7] = v7;
                }
            }
        }
    } else if (sub == 3u) {
        float *__restrict__ sbuf = reinterpret_cast<float *>(src);
        float *__restrict__ m_arr = reinterpret_cast<float *>(SA_L1_M);
        float *__restrict__ a_arr = reinterpret_cast<float *>(SA_L1_ALPHA);
        const uint32_t jb = e0 & 0xFFFFu;
        const uint32_t pad_jb = e0 >> 16;
        float scale = 0.0f;
        __builtin_memcpy(&scale, &e1, 4u);
        for (uint32_t h = t0; h < t1; ++h) {
            float m_new = m_arr[h];
            for (uint32_t j = 0u; j < jb; ++j) {
                const float v = sbuf[j * 16u + h] * scale;
                sbuf[j * 16u + h] = v;
                if (v > m_new) m_new = v;
            }
            a_arr[h] = m_arr[h] - m_new;
            m_arr[h] = m_new;
            for (uint32_t j = 0u; j < jb; ++j) {
                sbuf[j * 16u + h] = sbuf[j * 16u + h] - m_new;
            }
            for (uint32_t j = jb; j < pad_jb; ++j) {
                sbuf[j * 16u + h] = -100.0f;
            }
        }
    } else if (sub == 4u) {
        const float *__restrict__ pbuf = reinterpret_cast<const float *>(src);
        uint32_t *__restrict__ pkm32 = reinterpret_cast<uint32_t *>(dst);
        float *__restrict__ den = reinterpret_cast<float *>(SA_L1_DEN);
        const float *__restrict__ alpha = reinterpret_cast<const float *>(SA_L1_ALPHA);
        const uint32_t jb = e0;
        const uint32_t n_jt = e1;
        for (uint32_t h = t0; h < t1; ++h) {
            float rsum = 0.0f;
            for (uint32_t j = 0u; j < jb; ++j) {
                rsum += pbuf[j * 16u + h];
            }
            den[h] = den[h] * alpha[h] + rsum;
            for (uint32_t jt = 0u; jt < n_jt; ++jt) {
                uint32_t *d = pkm32 + jt * 128u + h * 8u;
                const uint32_t jbase = jt * 16u;
                for (uint32_t p = 0u; p < 8u; ++p) {
                    const uint32_t j0 = jbase + p * 2u;
                    const float f0 = (j0 < jb) ? pbuf[j0 * 16u + h] : 0.0f;
                    const float f1 = (j0 + 1u < jb) ? pbuf[(j0 + 1u) * 16u + h] : 0.0f;
                    uint32_t u0 = 0u, u1 = 0u;
                    __builtin_memcpy(&u0, &f0, 4u);
                    __builtin_memcpy(&u1, &f1, 4u);
                    d[p] = pack_u16((u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16,
                                    (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) >> 16);
                }
            }
        }
    } else if (sub == 5u) {
        const float *__restrict__ pv = reinterpret_cast<const float *>(src);
        float *__restrict__ oacc = reinterpret_cast<float *>(dst);
        const float *__restrict__ alpha = reinterpret_cast<const float *>(SA_L1_ALPHA);
        const bool first_blk = (e0 != 0u);
        for (uint32_t h = t0; h < t1; ++h) {
            float *od = oacc + h * 512u;
            if (first_blk) {
                for (uint32_t kt = 0u; kt < 32u; ++kt) {
                    const float *ps = pv + kt * 256u + h * 16u;
                    float *op = od + kt * 16u;
                    for (uint32_t c = 0u; c < 16u; c += 4u) {
                        op[c + 0u] = ps[c + 0u]; op[c + 1u] = ps[c + 1u];
                        op[c + 2u] = ps[c + 2u]; op[c + 3u] = ps[c + 3u];
                    }
                }
            } else {
                const float a = alpha[h];
                for (uint32_t kt = 0u; kt < 32u; ++kt) {
                    const float *ps = pv + kt * 256u + h * 16u;
                    float *op = od + kt * 16u;
                    for (uint32_t c = 0u; c < 16u; c += 4u) {
                        op[c + 0u] = op[c + 0u] * a + ps[c + 0u];
                        op[c + 1u] = op[c + 1u] * a + ps[c + 1u];
                        op[c + 2u] = op[c + 2u] * a + ps[c + 2u];
                        op[c + 3u] = op[c + 3u] * a + ps[c + 3u];
                    }
                }
            }
        }
    } else if (sub == 6u) {
        const float *__restrict__ oacc = reinterpret_cast<const float *>(src);
        const float *__restrict__ inv = reinterpret_cast<const float *>(SA_L1_INV_DEN);
        const bool out_fp32 = (e0 != 0u);
        if (out_fp32) {
            float *__restrict__ out = reinterpret_cast<float *>(dst);
            for (uint32_t h = t0; h < t1; ++h) {
                const float iv = inv[h];
                const float *os = oacc + h * 512u;
                float *od = out + h * 512u;
                for (uint32_t d = 0u; d < 512u; d += 4u) {
                    od[d + 0u] = os[d + 0u] * iv; od[d + 1u] = os[d + 1u] * iv;
                    od[d + 2u] = os[d + 2u] * iv; od[d + 3u] = os[d + 3u] * iv;
                }
            }
        } else {
            uint32_t *__restrict__ out32 = reinterpret_cast<uint32_t *>(dst);
            for (uint32_t h = t0; h < t1; ++h) {
                const float iv = inv[h];
                const float *os = oacc + h * 512u;
                uint32_t *od = out32 + h * 256u;
                for (uint32_t p = 0u; p < 256u; ++p) {
                    const float f0 = os[p * 2u + 0u] * iv;
                    const float f1 = os[p * 2u + 1u] * iv;
                    uint32_t u0 = 0u, u1 = 0u;
                    __builtin_memcpy(&u0, &f0, 4u);
                    __builtin_memcpy(&u1, &f1, 4u);
                    od[p] = pack_u16((u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16,
                                     (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) >> 16);
                }
            }
        }
    }
    FENCE_L1();
}
static constexpr uint32_t IDX_L1_W_BASE       = 0x0C0000u;      //   4 KiB: float W[32][32]
static constexpr uint32_t IDX_L1_LIM_BASE     = 0x0C1000u;      //   256 B: uint32_t q_lims[32]
static constexpr uint32_t IDX_L1_Q_BASE       = 0x0C1100u;      // 256 KiB: Q_km[16 pairs][16 KiB]
static constexpr uint32_t IDX_L1_SCORES       = 0x102000u;      // 368 KiB: float scores[32][my_strips*16]
static constexpr uint32_t IDX_L1_OUT1         = 0x160000u;      // 128 KiB: Tile 0 wave out slot 1

// M9a: 5-core L1 worker for 64-bucket radix histogram (sub=0,1,3), tree-sum (sub=2), & fast-reject emit pack (sub=4).
struct BhIdxCntEntry {
    uint16_t gt;
    uint16_t eq;
};

static inline bool idx_pair_better(const BhIndexPair &a, const BhIndexPair &b) {
    uint32_t ua = 0u, ub = 0u;
    __builtin_memcpy(&ua, &a.score, 4u);
    __builtin_memcpy(&ub, &b.score, 4u);
    const uint32_t ka = idx_ord_key_u32(ua);
    const uint32_t kb = idx_ord_key_u32(ub);
    if (ka != kb) return ka > kb;
    return a.idx < b.idx;
}

[[gnu::noinline]] static void idx_select_ties_exact(BhIndexPair *arr, uint32_t n, uint32_t need) {
    if (need == 0u || need >= n) return;
    uint32_t lo = 0u, hi = n - 1u;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (idx_pair_better(arr[mid], arr[lo])) { BhIndexPair t = arr[lo]; arr[lo] = arr[mid]; arr[mid] = t; }
        if (idx_pair_better(arr[hi], arr[lo]))  { BhIndexPair t = arr[lo]; arr[lo] = arr[hi];  arr[hi] = t; }
        if (idx_pair_better(arr[mid], arr[hi])) { BhIndexPair t = arr[mid]; arr[mid] = arr[hi]; arr[hi] = t; }
        const BhIndexPair pivot = arr[hi];
        uint32_t store = lo;
        for (uint32_t j = lo; j < hi; ++j) {
            if (idx_pair_better(arr[j], pivot)) {
                BhIndexPair t = arr[store]; arr[store] = arr[j]; arr[j] = t;
                ++store;
            }
        }
        BhIndexPair t = arr[store]; arr[store] = arr[hi]; arr[hi] = t;
        if (store == need || store + 1u == need) break;
        if (store < need) lo = store + 1u;
        else              hi = store - 1u;
    }
}

// M10c 5-core worker for BH_CMD_INDEX_TOPK:
//   sub=1: Pass-2 6-bit hist with strip_max pruning (skips 90-95% of strips!)
//   sub=2: Tree histogram sum
//   sub=3: Pass-3 6-bit hist with strip_max pruning (skips ~99% of strips!)
//   sub=4: Parallel emit with strip_max pruning (skips ~97% of strips!)
//   sub=5: Tile 0 5-core parallel exact tie-select + -INF pad
//   sub=6: Tile 0 5-core parallel cnt_tbl -> packed 4B emit_plan prefix sum
[[gnu::noinline]] static void idx_hist_worker_range(uint32_t src, uint32_t dst, uint32_t sub,
                                                    uint32_t extra0, uint32_t extra1, uint32_t extra2,
                                                    uint32_t q0, uint32_t q1) {
    if (q0 >= q1) return;
    if (sub == 2u) {
        const uint32_t n_peers = extra0;
        const uint32_t peer_stride_u32 = extra1;
        const uint32_t init_addr = extra2;
        for (uint32_t q = q0; q < q1; ++q) {
            uint32_t *__restrict__ d = reinterpret_cast<uint32_t *>(dst) + q * 64u;
            if (init_addr != dst) {
                const uint32_t *__restrict__ o = reinterpret_cast<const uint32_t *>(init_addr) + q * 64u;
                for (uint32_t b = 0u; b < 64u; b += 4u) {
                    d[b + 0u] = o[b + 0u]; d[b + 1u] = o[b + 1u];
                    d[b + 2u] = o[b + 2u]; d[b + 3u] = o[b + 3u];
                }
            }
            for (uint32_t p = 0u; p < n_peers; ++p) {
                const uint32_t *__restrict__ s = reinterpret_cast<const uint32_t *>(src) + p * peer_stride_u32 + q * 64u;
                for (uint32_t b = 0u; b < 64u; b += 4u) {
                    d[b + 0u] += s[b + 0u];
                    d[b + 1u] += s[b + 1u];
                    d[b + 2u] += s[b + 2u];
                    d[b + 3u] += s[b + 3u];
                }
            }
        }
        FENCE_L1();
        return;
    }

    if (sub == 5u) {
        // Tile 0 5-core parallel exact tie select + -INF/-1 pad
        const uint32_t topk_k = extra0;
        const BhIdxThr *thr = reinterpret_cast<const BhIdxThr *>(IDX_L1_THR);
        BhIndexPair *out_p = reinterpret_cast<BhIndexPair *>(src);
        BhIndexPair *tie_p = reinterpret_cast<BhIndexPair *>(dst);
        const uint32_t neg_inf_u = 0xFF800000u;
        float neg_inf_f = 0.0f;
        __builtin_memcpy(&neg_inf_f, &neg_inf_u, 4u);
        for (uint32_t q = q0; q < q1; ++q) {
            BhIndexPair *oq = out_p + q * topk_k;
            if (thr->mode[q] == 0u && thr->need[q] > 0u) {
                BhIndexPair *tq = tie_p + q * BH_IDX_MAX_TIES;
                idx_select_ties_exact(tq, thr->eq_cnt[q], thr->need[q]);
                const uint32_t base = thr->gt_cnt[q];
                for (uint32_t i = 0u; i < thr->need[q]; ++i) {
                    oq[base + i] = tq[i];
                }
            } else if (thr->mode[q] == 2u) {
                for (uint32_t i = thr->need[q]; i < topk_k; ++i) {
                    oq[i] = BhIndexPair{neg_inf_f, -1};
                }
            }
        }
        FENCE_L1();
        return;
    }

    if (sub == 6u) {
        // Tile 0 5-core parallel cnt_tbl -> packed 4B emit_plan (gt_off | (eq_off<<10) | (eq_cap<<20))
        const uint32_t n_tiles = extra0;
        const BhIdxThr *thr = reinterpret_cast<const BhIdxThr *>(IDX_L1_THR);
        const BhIdxCntEntry *cnt_tbl = reinterpret_cast<const BhIdxCntEntry *>(src);
        uint32_t *plan_tbl = reinterpret_cast<uint32_t *>(dst);
        for (uint32_t q = q0; q < q1; ++q) {
            uint32_t gt_off = 0u, eq_off = 0u;
            uint32_t eq_rem = (thr->mode[q] == 3u) ? thr->need[q] : thr->eq_cnt[q];
            uint32_t *pq = plan_tbl + q * n_tiles;
            const uint8_t m = thr->mode[q];
            for (uint32_t t = 0u; t < n_tiles; ++t) {
                const BhIdxCntEntry ce = cnt_tbl[t * BH_IDX_WAVE_Q + q];
                uint32_t cap = 0u;
                if (m == 0u) {
                    cap = ce.eq;
                } else if (m == 3u) {
                    cap = (ce.eq < eq_rem) ? ce.eq : eq_rem;
                    eq_rem -= cap;
                }
                pq[t] = (gt_off & 0x3FFu) | ((eq_off & 0x3FFu) << 10) | ((cap & 0x3FFu) << 20);
                gt_off += ce.gt;
                eq_off += cap;
            }
        }
        FENCE_L1();
        return;
    }

    if (sub == 4u) {
        const uint32_t score_stride = extra0;
        const uint32_t my_strips = score_stride >> 4;
        const uint32_t p0_tile = extra1;
        const uint32_t step_p = extra2;
        const uint32_t *valid_arr = reinterpret_cast<const uint32_t *>(IDX_L1_VALID);
        const BhIdxThr *thr = reinterpret_cast<const BhIdxThr *>(IDX_L1_THR);
        BhIdxEmitMeta *meta = reinterpret_cast<BhIdxEmitMeta *>(dst);
        for (uint32_t q = q0; q < q1; ++q) {
            BhIdxEmitMeta &mq = meta[q];
            const uint32_t n = valid_arr[q];
            const uint32_t eq_cap = mq.eq_cap;
            if (n == 0u || (mq.ng_exp == 0u && eq_cap == 0u)) {
                mq.ng = 0u;
                mq.ne = 0u;
                continue;
            }
            const uint8_t m = thr->mode[q];
            const uint32_t *__restrict__ sc_u = reinterpret_cast<const uint32_t *>(src) + q * score_stride;
            const float *__restrict__ sc_f = reinterpret_cast<const float *>(src) + q * score_stride;
            BhIndexPair *__restrict__ gt_buf = reinterpret_cast<BhIndexPair *>(mq.gt_src);
            BhIndexPair *__restrict__ eq_buf = reinterpret_cast<BhIndexPair *>(mq.eq_src);
            uint32_t ng = 0u, ne = 0u;
            if (m == 2u) {
                for (uint32_t k = 0u; k < n; ++k) {
                    const int32_t gidx = int32_t(p0_tile + (k >> 4) * step_p + (k & 15u));
                    gt_buf[ng++] = BhIndexPair{sc_f[k], gidx};
                }
            } else {
                const uint32_t tk = thr->thr_key[q];
                const uint32_t sh = thr->shift[q];
                const uint32_t *__restrict__ smax = reinterpret_cast<const uint32_t *>(IDX_L1_STRIP_MAX) + q * my_strips;
                const uint32_t n_sq = (n + 15u) >> 4;
                for (uint32_t s = 0u; s < n_sq; ++s) {
                    if ((smax[s] >> sh) < tk) continue; // M10c strip-max prune (~97% strips skipped!)
                    const uint32_t k0 = s << 4;
                    const uint32_t k1 = (k0 + 16u < n) ? (k0 + 16u) : n;
                    const uint32_t gbase = p0_tile + s * step_p;
                    for (uint32_t k = k0; k < k1; ++k) {
                        const uint32_t p = idx_ord_key_u32(sc_u[k]) >> sh;
                        if (p > tk) {
                            gt_buf[ng++] = BhIndexPair{sc_f[k], int32_t(gbase + (k - k0))};
                        } else if (p == tk && ne < eq_cap) {
                            eq_buf[ne++] = BhIndexPair{sc_f[k], int32_t(gbase + (k - k0))};
                        }
                    }
                }
            }
            mq.ng = uint16_t(ng);
            mq.ne = uint16_t(ne);
        }
        FENCE_L1();
        return;
    }

    const uint32_t score_stride = extra0;
    const uint32_t my_strips = score_stride >> 4;
    const uint32_t *valid_arr = reinterpret_cast<const uint32_t *>(extra1);
    const BhIdxThr *thr = reinterpret_cast<const BhIdxThr *>(extra2);
    for (uint32_t q = q0; q < q1; ++q) {
        uint32_t *__restrict__ h = reinterpret_cast<uint32_t *>(dst) + q * 64u;
        for (uint32_t b = 0u; b < 64u; b += 4u) {
            h[b + 0u] = 0u; h[b + 1u] = 0u; h[b + 2u] = 0u; h[b + 3u] = 0u;
        }
        const uint32_t n = valid_arr[q];
        if (n == 0u) continue;
        const uint32_t *__restrict__ sc = reinterpret_cast<const uint32_t *>(src) + q * score_stride;
        const uint32_t n_sq = (n + 15u) >> 4;
        if (sub == 0u) {
            uint32_t *__restrict__ smax_w = reinterpret_cast<uint32_t *>(IDX_L1_STRIP_MAX) + q * my_strips;
            for (uint32_t s = 0u; s < n_sq; ++s) {
                const uint32_t k0 = s << 4;
                const uint32_t k1 = (k0 + 16u < n) ? (k0 + 16u) : n;
                uint32_t sm = 0u;
                for (uint32_t k = k0; k < k1; ++k) {
                    const uint32_t ok = idx_ord_key_u32(sc[k]);
                    ++h[ok >> 26];
                    if (ok > sm) sm = ok;
                }
                smax_w[s] = sm;
            }
            continue;
        }
        const uint32_t *__restrict__ smax = reinterpret_cast<const uint32_t *>(IDX_L1_STRIP_MAX) + q * my_strips;
        if (sub == 1u) {
            if (thr->mode[q] != 0u) continue;
            const uint32_t b1 = thr->b1[q];
            for (uint32_t s = 0u; s < n_sq; ++s) {
                if ((smax[s] >> 26) < b1) continue; // M10c strip-max prune (90-95% strips skipped!)
                const uint32_t k0 = s << 4;
                const uint32_t k1 = (k0 + 16u < n) ? (k0 + 16u) : n;
                for (uint32_t k = k0; k < k1; ++k) {
                    const uint32_t ok = idx_ord_key_u32(sc[k]);
                    if ((ok >> 26) == b1) ++h[(ok >> 20) & 63u];
                }
            }
        } else {
            if (thr->mode[q] != 1u) continue;
            const uint32_t t12 = thr->thr_key[q];
            for (uint32_t s = 0u; s < n_sq; ++s) {
                if ((smax[s] >> 20) < t12) continue; // M10c strip-max prune (~99% strips skipped!)
                const uint32_t k0 = s << 4;
                const uint32_t k1 = (k0 + 16u < n) ? (k0 + 16u) : n;
                for (uint32_t k = k0; k < k1; ++k) {
                    const uint32_t ok = idx_ord_key_u32(sc[k]);
                    if ((ok >> 20) == t12) ++h[(ok >> 14) & 63u];
                }
            }
        }
    }
    FENCE_L1();
}

// Persistent TRISC0/1/2 + NCRISC worker loop: pure L1 SRAM parallel unpackers & packers (zero Tensix/NoC).
extern "C" void trisc_worker_main(uint32_t tid) {
    // Disable L1 data cache on this core (CSR 0x7c0 bit 3) so L1 mailbox & unpack writes are coherent.
    __asm__ volatile("li t1, 0x8\n\t"
                     "csrrs zero, 0x7c0, t1\n\t"
                     "fence"
                     :
                     :
                     : "t1", "memory");
    init_tq1_tcm_lut();
    const uint32_t done_addr = BH_TRISC_DONE_BASE + tid * 16u;
    const uint32_t r0_addr = BH_TRISC_RANGE_ADDR + tid * 8u;
    PHYS_WR32(done_addr, BH_SENTINEL_READY);
    FENCE_L1();

    uint32_t last_seq = 0u;
    for (;;) {
        const uint32_t seq = PHYS_RD32(BH_TRISC_SEQ_ADDR);
        if (seq != last_seq) {
            last_seq = seq;
            const uint32_t src = PHYS_RD32(BH_TRISC_SRC_ADDR);
            const uint32_t dst = PHYS_RD32(BH_TRISC_DST_ADDR);
            const uint32_t ck = PHYS_RD32(BH_TRISC_CK_ADDR);
            const uint32_t t0 = PHYS_RD32(r0_addr + 0u);
            const uint32_t t1 = PHYS_RD32(r0_addr + 4u);
            if (ck & BH_TRISC_MODE_PACK8) {
                const uint32_t rows = (ck >> 16) & 0xFu;
                const uint32_t in_stride = PHYS_RD32(BH_TRISC_EXTRA0_ADDR);
                const uint32_t tok_lo = PHYS_RD32(BH_TRISC_EXTRA1_ADDR);
                const uint32_t tok_hi = PHYS_RD32(BH_TRISC_EXTRA2_ADDR);
                pack8_bf16_range(reinterpret_cast<const uint8_t *>(src), reinterpret_cast<uint8_t *>(dst),
                                 rows, in_stride, tok_lo, tok_hi, t0, t1);
            } else if (ck & BH_TRISC_MODE_PACK_KM) {
                const uint32_t rows = (ck >> 16) & 0x7Fu;
                const uint32_t in_stride = PHYS_RD32(BH_TRISC_EXTRA0_ADDR);
                pack_km_bf16_range(reinterpret_cast<const uint8_t *>(src), reinterpret_cast<uint8_t *>(dst),
                                   rows, in_stride, t0, t1);
            } else if (ck & BH_TRISC_MODE_SCATTER_ACC_SM) {
                const uint32_t strips = ck & 0xFFu;
                const uint32_t cur_b = (ck >> 8) & 0xFFu;
                const bool dn_is_bs = ((ck >> 16) & 1u) != 0u;
                const bool y_bf16 = ((ck >> 17) & 1u) != 0u;
                const bool y_l1 = ((ck >> 18) & 1u) != 0u;
                const uint32_t wt_addr = PHYS_RD32(BH_TRISC_EXTRA0_ADDR);
                const uint32_t tok_addr = y_l1 ? PHYS_RD32(BH_TRISC_EXTRA1_ADDR) : 0u;
                scatter_acc_sm_range(reinterpret_cast<const float *>(src), reinterpret_cast<float *>(dst),
                                     strips, cur_b, dn_is_bs, y_bf16, wt_addr, tok_addr, t0, t1);
            } else if (ck & BH_TRISC_MODE_F32_TO_BF16) {
                convert_f32_to_bf16_range(reinterpret_cast<const uint32_t *>(src), reinterpret_cast<uint32_t *>(dst),
                                          t0, t1);
            } else if (ck & BH_TRISC_MODE_PACK8_KS) {
                const uint32_t num_experts = ck & 0xFFFFu;
                const uint32_t wave_te = PHYS_RD32(BH_TRISC_EXTRA0_ADDR);
                pack8_ks_moe_range(reinterpret_cast<const uint8_t *>(src), reinterpret_cast<uint8_t *>(dst),
                                   num_experts, wave_te, t0, t1);
            } else if (ck & BH_TRISC_MODE_TRANSPOSE_SB) {
                const uint32_t strips = ck & 0xFFu;
                const uint32_t batch_n = (ck >> 8) & 0xFFu;
                const bool out_bf16 = ((ck >> 16) & 1u) != 0u;
                transpose_sb_to_bs_range(reinterpret_cast<const uint32_t *>(src), reinterpret_cast<uint32_t *>(dst),
                                         strips, batch_n, out_bf16, t0, t1);
            } else if (ck & BH_TRISC_MODE_IDX_HIST) {
                const uint32_t sub = (ck >> 16) & 7u;
                const uint32_t e0 = PHYS_RD32(BH_TRISC_EXTRA0_ADDR);
                const uint32_t e1 = PHYS_RD32(BH_TRISC_EXTRA1_ADDR);
                const uint32_t e2 = PHYS_RD32(BH_TRISC_EXTRA2_ADDR);
                idx_hist_worker_range(src, dst, sub, e0, e1, e2, t0, t1);
            } else if (ck & BH_TRISC_MODE_SA_WORK) {
                const uint32_t sub = (ck >> 16) & 7u;
                const uint32_t e0 = PHYS_RD32(BH_TRISC_EXTRA0_ADDR);
                const uint32_t e1 = PHYS_RD32(BH_TRISC_EXTRA1_ADDR);
                sa_worker_range(sub, src, dst, e0, e1, t0, t1);
            } else {
                dequant_tq1_75_range_to_bfp2(reinterpret_cast<const uint8_t *>(src),
                                             reinterpret_cast<uint8_t *>(dst), ck, t0, t1);
            }
            PHYS_WR32(done_addr, seq);
            FENCE_L1();
        }
    }
}

static inline uint32_t launch_helpers_4(uint32_t src_addr, uint32_t dst_addr, uint32_t ck_word,
                                        uint32_t t0_0, uint32_t t1_0,
                                        uint32_t t0_1, uint32_t t1_1,
                                        uint32_t t0_2, uint32_t t1_2,
                                        uint32_t t0_3, uint32_t t1_3) {
    const uint32_t seq = ++g_trisc_seq;
    PHYS_WR32(BH_TRISC_SRC_ADDR, src_addr);
    PHYS_WR32(BH_TRISC_DST_ADDR, dst_addr);
    PHYS_WR32(BH_TRISC_CK_ADDR, ck_word);
    PHYS_WR32(BH_TRISC_RANGE_ADDR + 0u, t0_0);
    PHYS_WR32(BH_TRISC_RANGE_ADDR + 4u, t1_0);
    PHYS_WR32(BH_TRISC_RANGE_ADDR + 8u, t0_1);
    PHYS_WR32(BH_TRISC_RANGE_ADDR + 12u, t1_1);
    PHYS_WR32(BH_TRISC_RANGE_ADDR + 16u, t0_2);
    PHYS_WR32(BH_TRISC_RANGE_ADDR + 20u, t1_2);
    PHYS_WR32(BH_TRISC_RANGE_ADDR + 24u, t0_3);
    PHYS_WR32(BH_TRISC_RANGE_ADDR + 28u, t1_3);
    FENCE_L1();
    PHYS_WR32(BH_TRISC_SEQ_ADDR, seq);
    FENCE_L1();
    return seq;
}

static inline void wait_trisc_unpack(uint32_t seq) {
    BH_WAIT(PHYS_RD32(BH_TRISC_DONE_BASE + 0u) == seq, 0x04000000u, 0xBAD70010u);
    BH_WAIT(PHYS_RD32(BH_TRISC_DONE_BASE + 16u) == seq, 0x04000000u, 0xBAD70011u);
    BH_WAIT(PHYS_RD32(BH_TRISC_DONE_BASE + 32u) == seq, 0x04000000u, 0xBAD70012u);
    if (g_ncrisc_active) {
        BH_WAIT(PHYS_RD32(BH_TRISC_DONE_BASE + 48u) == seq, 0x04000000u, 0xBAD70013u);
    }
    FENCE_L1();
}

// 5-core synchronous TQ1_75 unpack (BRISC + TRISC0/1/2 + NCRISC; falls back to 4-core if NCRISC inactive).
static inline void unpack_tq1_4way(uint32_t src_addr, uint32_t dst_addr, uint32_t ck_tiles) {
    if (g_ncrisc_active) {
        const uint32_t base = ck_tiles / 5u;
        const uint32_t rem = ck_tiles - base * 5u;
        const uint32_t b1 = base + (0u < rem ? 1u : 0u);
        const uint32_t b2 = b1 + base + (1u < rem ? 1u : 0u);
        const uint32_t b3 = b2 + base + (2u < rem ? 1u : 0u);
        const uint32_t b4 = b3 + base + (3u < rem ? 1u : 0u);
        const uint32_t seq = launch_helpers_4(src_addr, dst_addr, ck_tiles, b1, b2, b2, b3, b3, b4, b4, ck_tiles);
        dequant_tq1_75_range_to_bfp2(reinterpret_cast<const uint8_t *>(src_addr),
                                     reinterpret_cast<uint8_t *>(dst_addr), ck_tiles, 0u, b1);
        wait_trisc_unpack(seq);
    } else {
        const uint32_t q = (ck_tiles + 3u) >> 2;
        const uint32_t b1 = q < ck_tiles ? q : ck_tiles;
        const uint32_t b2 = (2u * q) < ck_tiles ? (2u * q) : ck_tiles;
        const uint32_t b3 = (3u * q) < ck_tiles ? (3u * q) : ck_tiles;
        const uint32_t seq = launch_helpers_4(src_addr, dst_addr, ck_tiles, b1, b2, b2, b3, b3, ck_tiles, ck_tiles, ck_tiles);
        dequant_tq1_75_range_to_bfp2(reinterpret_cast<const uint8_t *>(src_addr),
                                     reinterpret_cast<uint8_t *>(dst_addr), ck_tiles, 0u, b1);
        wait_trisc_unpack(seq);
    }
}

// 4-core asynchronous TQ1_75 unpack on TRISC0/1/2 + NCRISC (or 3-core fallback) for tile range [0, helper_end).
static inline uint32_t unpack_tq1_3way_async(uint32_t src_addr, uint32_t dst_addr, uint32_t ck_tiles,
                                             uint32_t helper_end) {
    if (g_ncrisc_active) {
        const uint32_t base = helper_end >> 2;
        const uint32_t rem = helper_end & 3u;
        const uint32_t b1 = base + (0u < rem ? 1u : 0u);
        const uint32_t b2 = b1 + base + (1u < rem ? 1u : 0u);
        const uint32_t b3 = b2 + base + (2u < rem ? 1u : 0u);
        return launch_helpers_4(src_addr, dst_addr, ck_tiles, 0u, b1, b1, b2, b2, b3, b3, helper_end);
    } else {
        const uint32_t t1 = (helper_end + 2u) / 3u;
        const uint32_t b1 = t1 < helper_end ? t1 : helper_end;
        const uint32_t b2 = (2u * t1) < helper_end ? (2u * t1) : helper_end;
        return launch_helpers_4(src_addr, dst_addr, ck_tiles, 0u, b1, b1, b2, b2, helper_end, helper_end, helper_end);
    }
}

// Shared 5-core/4-core work-split launcher (reclaims ~2.5 KiB .text across all prefill helpers).
[[gnu::noinline]] static uint32_t launch_5core_split(uint32_t src_addr, uint32_t dst_addr, uint32_t ck_word,
                                                     uint32_t n0, uint32_t n1, uint32_t &b1_out) {
    const uint32_t total = (n1 > n0) ? (n1 - n0) : 0u;
    if (g_ncrisc_active) {
        const uint32_t base = total / 5u;
        const uint32_t rem = total - base * 5u;
        const uint32_t b1 = n0 + base + (0u < rem ? 1u : 0u);
        const uint32_t b2 = b1 + base + (1u < rem ? 1u : 0u);
        const uint32_t b3 = b2 + base + (2u < rem ? 1u : 0u);
        const uint32_t b4 = b3 + base + (3u < rem ? 1u : 0u);
        b1_out = b1;
        return launch_helpers_4(src_addr, dst_addr, ck_word, b1, b2, b2, b3, b3, b4, b4, n1);
    }
    const uint32_t q = (total + 3u) >> 2;
    const uint32_t b1 = (n0 + q < n1) ? (n0 + q) : n1;
    const uint32_t b2 = (n0 + 2u * q < n1) ? (n0 + 2u * q) : n1;
    const uint32_t b3 = (n0 + 3u * q < n1) ? (n0 + 3u * q) : n1;
    b1_out = b1;
    return launch_helpers_4(src_addr, dst_addr, ck_word, b1, b2, b2, b3, b3, n1, n1, n1);
}

// Shared 16-byte completion slot writer for slaves (reclaims ~2.5 KiB .text across all slave executors).
[[gnu::noinline]] static void send_done_slot_on(uint32_t g_noc, uint32_t g_coord, uint32_t tile_idx,
                                                uint32_t w0, uint32_t w1) {
    PHYS_WR32(BH_DONE_BUF_ADDR + 0u, w0);
    PHYS_WR32(BH_DONE_BUF_ADDR + 4u, w1);
    PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
    FENCE_L1();
    noc_write_async_on(g_noc, g_coord, BH_DONE_SLOTS_ADDR + tile_idx * 16u, BH_DONE_BUF_ADDR, 16u);
    noc_wait_writes_on(g_noc);
}

// 5-core synchronous row-major BF16 -> 8-row SrcB repack (call only when helpers are idle!).
[[gnu::noinline]] static void pack8_bf16_sync(uint32_t src_addr, uint32_t dst_addr, uint32_t k_tiles,
                                              uint32_t rows, uint32_t in_stride, const uint8_t *tok_idx) {
    uint32_t tok_lo = 0u, tok_hi = 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t tok = tok_idx ? uint32_t(tok_idx[r]) : r;
        if (r < 4u) tok_lo |= (tok & 0xFFu) << (r * 8u);
        else        tok_hi |= (tok & 0xFFu) << ((r - 4u) * 8u);
    }
    PHYS_WR32(BH_TRISC_EXTRA0_ADDR, in_stride);
    PHYS_WR32(BH_TRISC_EXTRA1_ADDR, tok_lo);
    PHYS_WR32(BH_TRISC_EXTRA2_ADDR, tok_hi);
    const uint32_t ck_word = BH_TRISC_MODE_PACK8 | ((rows & 0xFu) << 16) | (k_tiles & 0xFFFFu);
    uint32_t b1 = 0u;
    const uint32_t seq = launch_5core_split(src_addr, dst_addr, ck_word, 0u, k_tiles, b1);
    pack8_bf16_range(reinterpret_cast<const uint8_t *>(src_addr), reinterpret_cast<uint8_t *>(dst_addr),
                     rows, in_stride, tok_lo, tok_hi, 0u, b1);
    wait_trisc_unpack(seq);
}

// 5-core synchronous row-major BF16 -> K-major SrcB repack [kt][pad_rows][16] BF16 (rows = 2..64).
[[gnu::noinline]] static void pack_km_bf16_sync(uint32_t src_addr, uint32_t dst_addr, uint32_t k_tiles,
                                                uint32_t rows, uint32_t in_stride) {
    PHYS_WR32(BH_TRISC_EXTRA0_ADDR, in_stride);
    const uint32_t ck_word = BH_TRISC_MODE_PACK_KM | ((rows & 0x7Fu) << 16) | (k_tiles & 0xFFFFu);
    uint32_t b1 = 0u;
    const uint32_t seq = launch_5core_split(src_addr, dst_addr, ck_word, 0u, k_tiles, b1);
    pack_km_bf16_range(reinterpret_cast<const uint8_t *>(src_addr), reinterpret_cast<uint8_t *>(dst_addr),
                       rows, in_stride, 0u, b1);
    wait_trisc_unpack(seq);
}

// 5-core synchronous strip-major weighted FP32/BF16 scatter-accumulate across tokens [0, cur_b).
[[gnu::noinline]] static void scatter_acc_sm_sync(uint32_t dn_addr, uint32_t y_stage_addr, uint32_t strips,
                                                  uint32_t cur_b, uint32_t wt_addr, bool dn_is_bs, bool y_bf16,
                                                  uint32_t tok_addr = 0u) {
    if (cur_b <= 1u) {
        scatter_acc_sm_range(reinterpret_cast<const float *>(dn_addr), reinterpret_cast<float *>(y_stage_addr),
                             strips, cur_b, dn_is_bs, y_bf16, wt_addr, tok_addr, 0u, cur_b);
        return;
    }
    PHYS_WR32(BH_TRISC_EXTRA0_ADDR, wt_addr);
    if (tok_addr != 0u) PHYS_WR32(BH_TRISC_EXTRA1_ADDR, tok_addr);
    const uint32_t ck_word = BH_TRISC_MODE_SCATTER_ACC_SM | (strips & 0xFFu) | ((cur_b & 0xFFu) << 8) |
                             (dn_is_bs ? (1u << 16) : 0u) | (y_bf16 ? (1u << 17) : 0u) |
                             (tok_addr ? (1u << 18) : 0u);
    uint32_t b1 = 0u;
    const uint32_t seq = launch_5core_split(dn_addr, y_stage_addr, ck_word, 0u, cur_b, b1);
    scatter_acc_sm_range(reinterpret_cast<const float *>(dn_addr), reinterpret_cast<float *>(y_stage_addr),
                         strips, cur_b, dn_is_bs, y_bf16, wt_addr, tok_addr, 0u, b1);
    wait_trisc_unpack(seq);
}

// 5-core synchronous out-of-place RNE FP32 -> BF16 (dst_addr != src_addr; falls back to scalar for tiny counts).
[[gnu::noinline]] static void convert_f32_to_bf16_sync(uint32_t src_addr, uint32_t dst_addr, uint32_t count) {
    const uint32_t pairs = count >> 1;
    if (pairs <= 64u) {
        convert_f32_to_bf16_range(reinterpret_cast<const uint32_t *>(src_addr),
                                  reinterpret_cast<uint32_t *>(dst_addr), 0u, pairs);
        return;
    }
    uint32_t b1 = 0u;
    const uint32_t seq = launch_5core_split(src_addr, dst_addr, BH_TRISC_MODE_F32_TO_BF16, 0u, pairs, b1);
    convert_f32_to_bf16_range(reinterpret_cast<const uint32_t *>(src_addr),
                              reinterpret_cast<uint32_t *>(dst_addr), 0u, b1);
    wait_trisc_unpack(seq);
}

// 5-core synchronous strip-major FP32 [s][b][16] -> token-major [b][s][16] (FP32 or RNE BF16).
[[gnu::noinline]] static void transpose_sb_to_bs_sync(uint32_t src_addr, uint32_t dst_addr, uint32_t strips,
                                                      uint32_t batch_n, bool out_bf16) {
    if (batch_n <= 1u) {
        transpose_sb_to_bs_range(reinterpret_cast<const uint32_t *>(src_addr),
                                 reinterpret_cast<uint32_t *>(dst_addr), strips, batch_n, out_bf16, 0u, batch_n);
        return;
    }
    const uint32_t ck_word = BH_TRISC_MODE_TRANSPOSE_SB | (strips & 0xFFu) | ((batch_n & 0xFFu) << 8) |
                             (out_bf16 ? (1u << 16) : 0u);
    uint32_t b1 = 0u;
    const uint32_t seq = launch_5core_split(src_addr, dst_addr, ck_word, 0u, batch_n, b1);
    transpose_sb_to_bs_range(reinterpret_cast<const uint32_t *>(src_addr),
                             reinterpret_cast<uint32_t *>(dst_addr), strips, batch_n, out_bf16, 0u, b1);
    wait_trisc_unpack(seq);
}

// 5-core synchronous M8a dist_swi [ks=0..35][te][16] -> per-expert BH_MOE_GU_ADDR down inputs.
[[gnu::noinline]] static void pack8_ks_moe_sync(uint32_t src_h_addr, uint32_t dst_gu_addr,
                                                uint32_t num_experts, uint32_t wave_te) {
    PHYS_WR32(BH_TRISC_EXTRA0_ADDR, wave_te);
    const uint32_t ck_word = BH_TRISC_MODE_PACK8_KS | (num_experts & 0xFFFFu);
    if (g_ncrisc_active) {
        const uint32_t seq = launch_helpers_4(src_h_addr, dst_gu_addr, ck_word, 8u, 15u, 15u, 22u, 22u, 29u, 29u, 36u);
        pack8_ks_moe_range(reinterpret_cast<const uint8_t *>(src_h_addr), reinterpret_cast<uint8_t *>(dst_gu_addr),
                           num_experts, wave_te, 0u, 8u);
        wait_trisc_unpack(seq);
    } else {
        const uint32_t seq = launch_helpers_4(src_h_addr, dst_gu_addr, ck_word, 9u, 18u, 18u, 27u, 27u, 36u, 36u, 36u);
        pack8_ks_moe_range(reinterpret_cast<const uint8_t *>(src_h_addr), reinterpret_cast<uint8_t *>(dst_gu_addr),
                           num_experts, wave_te, 0u, 9u);
        wait_trisc_unpack(seq);
    }
}

// -----------------------------------------------------------------------------
// Zero-FP in-tile BH-IQ3 (3.75 bpw, 120 B/tile) -> Blackhole hardware-native BFP8_b (272 B/tile)
// Uses 2 KiB precomputed paired LUT at BH_IQ3_LUT_ADDR: 32 weights decoded per 3x lw + 8x sw, ZERO FP ops!
[[gnu::noinline]] static void dequant_iq3_chunk_to_bfp8(const uint8_t *src_chunk, uint8_t *dst_bfp8,
                                                        uint32_t ck_tiles) {
    const uint32_t *src_exp32 = reinterpret_cast<const uint32_t *>(src_chunk);
    uint32_t *dst_exp32 = reinterpret_cast<uint32_t *>(dst_bfp8);
    const uint32_t exp_words = ck_tiles * 4u;
    for (uint32_t i = 0u; i < exp_words; ++i) {
        dst_exp32[i] = src_exp32[i];
    }

    const uint8_t *fscales = src_chunk + ck_tiles * 16u;
    const uint32_t *qwords = reinterpret_cast<const uint32_t *>(fscales + ck_tiles * 8u);
    uint32_t *dst_mant32 = reinterpret_cast<uint32_t *>(dst_bfp8 + ck_tiles * 16u);
    const uint16_t *lut = reinterpret_cast<const uint16_t *>(0xFFB00080u);

    const uint32_t total_pairs = ck_tiles * 8u;
    for (uint32_t pair = 0u; pair < total_pairs; ++pair) {
        const uint32_t fs_byte = fscales[pair];
        const uint16_t *L0 = lut + ((fs_byte & 0xFu) << 6);
        const uint16_t *L1 = lut + ((fs_byte >> 4) << 6);

        const uint32_t w0 = qwords[0];
        const uint32_t w1 = qwords[1];
        const uint32_t w2 = qwords[2];
        qwords += 3;

        dst_mant32[0] = uint32_t(L0[ w0        & 63u]) | (uint32_t(L0[(w0 >>  6) & 63u]) << 16);
        dst_mant32[1] = uint32_t(L0[(w0 >> 12) & 63u]) | (uint32_t(L0[(w0 >> 18) & 63u]) << 16);
        dst_mant32[2] = uint32_t(L0[(w0 >> 24) & 63u]) | (uint32_t(L0[((w0 >> 30) | (w1 << 2)) & 63u]) << 16);
        dst_mant32[3] = uint32_t(L0[(w1 >>  4) & 63u]) | (uint32_t(L0[(w1 >> 10) & 63u]) << 16);

        dst_mant32[4] = uint32_t(L1[(w1 >> 16) & 63u]) | (uint32_t(L1[(w1 >> 22) & 63u]) << 16);
        dst_mant32[5] = uint32_t(L1[((w1 >> 28) | (w2 << 4)) & 63u]) | (uint32_t(L1[(w2 >>  2) & 63u]) << 16);
        dst_mant32[6] = uint32_t(L1[(w2 >>  8) & 63u]) | (uint32_t(L1[(w2 >> 14) & 63u]) << 16);
        dst_mant32[7] = uint32_t(L1[(w2 >> 20) & 63u]) | (uint32_t(L1[(w2 >> 26) & 63u]) << 16);
        dst_mant32 += 8;
    }
    FENCE_L1();
}

// Triple-buffered chunk-pipelined mixed-precision MatVec
// Handles hardware-native Bfp2_b(15), Bfp4_b(7), Bfp8_b(6), BF16(5) AND BH-IQ3(32).

static void matvec_mixed_run(const BhGsqRun *r, uint32_t dram_delta = 0u, bool local_out0 = false,
                             uint32_t in_l1_override = 0u) {
    const uint32_t strips = r->strips;
    const uint32_t k = r->k;
    if (!strips || !k) {
        return;
    }

    const uint32_t fmt = r->format_flags & 0xFFu;
    const uint32_t phases_raw = (r->format_flags >> 8) & 3u;
    const uint32_t phases = phases_raw ? phases_raw : 1u;
    const uint32_t cb_id = (r->format_flags >> 12) & 0xFu;
    const bool is_iq3 = (fmt == BH_FMT_IQ3);
    const bool is_tq1 = (fmt == BH_FMT_TQ1_75);
    const uint32_t hw_fmt = is_iq3 ? BH_FMT_BFP8 : (is_tq1 ? BH_FMT_BFP2 : fmt);

    const uint32_t chunk_k = BH_CHUNK_K;
    const uint32_t chunks = (k + chunk_k - 1u) / chunk_k;
    const uint32_t full_ck = k < chunk_k ? k : chunk_k;
    const uint32_t tail_ck = k - (chunks - 1u) * chunk_k;
    const uint32_t full_tiles = full_ck / 16u;
    const uint32_t tail_tiles = tail_ck / 16u;
    const uint32_t full_bytes = full_tiles * bh_tile_bytes(fmt);
    const uint32_t tail_bytes = tail_tiles * bh_tile_bytes(fmt);
    const uint32_t sbytes = bh_strip_dram_stride(fmt, k);

    (void)cb_id;
    if (is_iq3 && g_tcm_lut_owner != 1u) {
        const uint32_t *src_lut = reinterpret_cast<const uint32_t *>(BH_IQ3_LUT_ADDR);
        uint32_t *tcm_lut = reinterpret_cast<uint32_t *>(0xFFB00080u);
        for (uint32_t i = 0u; i < 512u; ++i) {
            tcm_lut[i] = src_lut[i];
        }
        g_tcm_lut_owner = 1u;
    } else if (is_tq1 && g_tcm_lut_owner != 2u) {
        init_tq1_tcm_lut();
        g_tcm_lut_owner = 2u;
    }

    // Configure Blackhole hardware Unpacker/FPU/Packer for this strip's exact format!
    math_pack_config(hw_fmt, uint32_t(DataFormat::BF16), uint32_t(DataFormat::FP32), true);
    pack_config(true, true, false);
    uint32_t cur_z = full_tiles;
    const bool hw_is_bfp = bh_fmt_is_hw_bfp(hw_fmt);
    unpack0_config(hw_fmt, 16u, 16u, hw_is_bfp ? cur_z : 180u, false, false);
    unpack0_destination(16u);

    const uint32_t b_base = in_l1_override ? in_l1_override : (BH_INPUT_ADDR + r->input_offset * 2u);
    const uint32_t out_base = local_out0 ? BH_OUTPUT_ADDR : (BH_OUTPUT_ADDR + r->output_offset * 4u);
    const uint32_t base_dram_addr = r->dram_addr + dram_delta;
    mvmul_setup_counters(b_base);
    mvmul_record_replay(false);
    const uint32_t rep_step = (phases == 1u) ? TT_OP_REPLAY(0u, 7u, 0u, 0u) : TT_OP_REPLAY(7u, 11u, 0u, 0u);
    const uint32_t rep_tail = (phases == 1u) ? TT_OP_REPLAY(18u, 4u, 0u, 0u) : TT_OP_REPLAY(22u, 8u, 0u, 0u);

    // Prime up to 2 chunks into triple-buffered L1 staging slots 0 and 1
    uint32_t is_s = 0u, is_c = 0u;
    for (uint32_t i = 0u; i < 2u && is_s < strips; ++i) {
        const uint32_t cbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
        read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, cbytes,
                   BH_STAGE_ADDR + i * BH_STAGE_BYTES, i & 1u);
        if (++is_c == chunks) {
            is_c = 0u;
            ++is_s;
        }
    }

    uint32_t buf = 0u;
    uint32_t iq3_ping = 0u;
    uint32_t idx = 0u;

    if (is_tq1) {
        // Ping-pong overlapped TQ1_75 path: unpack chunk (idx+1) while Tensix FPU computes chunk (idx)!
        const uint32_t total_chunks = strips * chunks;
        noc_wait_outstanding_id(0u);
        noc_reads_landed(0x44u);
        if (is_s < strips) {
            const uint32_t nbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
            read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, nbytes,
                       BH_STAGE_ADDR + 2u * BH_STAGE_BYTES, 0u);
            if (++is_c == chunks) {
                is_c = 0u;
                ++is_s;
            }
        }
        const uint32_t ck0 = (chunks == 1u) ? tail_tiles : full_tiles;
        unpack_tq1_4way(BH_STAGE_ADDR, BH_IQ3_UNPACK_ADDR, ck0);

        for (uint32_t s = 0u; s < strips; ++s) {
            set_base_cfg(L1Base::Pack, out_base + s * 64u);
            TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
            TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);

            for (uint32_t c = 0u; c < chunks; ++c, ++idx) {
                if (c > 0u) {
                    wait_tensix(WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
                    set_base_cfg(L1Base::Unpack1, b_base + c * chunk_k * 2u);
                }
                const uint32_t ck_tiles = (c + 1u == chunks) ? tail_tiles : full_tiles;
                if (ck_tiles != cur_z) {
                    cfg(65u, (ck_tiles << 16) | 16u);
                    cur_z = ck_tiles;
                }

                const uint32_t a_l1_addr = BH_IQ3_UNPACK_ADDR + iq3_ping * BH_IQ3_UNPACK_BYTES;
                set_base_cfg(L1Base::Unpack0, a_l1_addr);
                TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
                TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
                mvmul_unpack64();
                for (uint32_t t = 4u; t < ck_tiles; t += 4u) {
                    tensix_instruction(rep_step);
                }
                tensix_instruction(rep_tail);
                if (c + 1u == chunks) {
                    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                    sfpu_mvmul_fold();
                    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
                    TTI(pacr({.rows = 1u, .last = true}));
                }

                // Overlap: 4-core (BRISC + TRISC0/1/2) unpack of next chunk while Tensix FPU/SFPU/PACK runs!
                const uint32_t next_buf = (buf + 1u == 3u) ? 0u : (buf + 1u);
                if (idx + 1u < total_chunks) {
                    const uint32_t next_id = (idx + 1u) & 1u;
                    noc_wait_outstanding_id(next_id);
                    noc_reads_landed(0x45u);
                    if (is_s < strips) {
                        const uint32_t nbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
                        read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, nbytes,
                                   BH_STAGE_ADDR + buf * BH_STAGE_BYTES, next_id);
                        if (++is_c == chunks) {
                            is_c = 0u;
                            ++is_s;
                        }
                    }
                    const uint32_t next_c = (c + 1u == chunks) ? 0u : (c + 1u);
                    const uint32_t next_ck = (next_c + 1u == chunks) ? tail_tiles : full_tiles;
                    const uint32_t next_dst = BH_IQ3_UNPACK_ADDR + (iq3_ping ^ 1u) * BH_IQ3_UNPACK_BYTES;
                    unpack_tq1_4way(BH_STAGE_ADDR + next_buf * BH_STAGE_BYTES, next_dst, next_ck);
                }

                if (c + 1u == chunks) {
                    wait_tensix(WAIT_PACK);
                    if (chunks > 1u) {
                        set_base_cfg(L1Base::Unpack1, b_base);
                    }
                }
                iq3_ping ^= 1u;
                buf = next_buf;
            }
        }
        mvmul_reset_state();
        return;
    }

    for (uint32_t s = 0u; s < strips; ++s) {
        set_base_cfg(L1Base::Pack, out_base + s * 64u);
        TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
        TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);

        for (uint32_t c = 0u; c < chunks; ++c, ++idx) {
            if (c > 0u) {
                wait_tensix(WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
            }
            const uint32_t id = idx & 1u;
            noc_wait_outstanding_id(id);
            noc_reads_landed(0x44u);

            if (is_s < strips) {
                uint32_t spare = buf + 2u;
                if (spare >= 3u) {
                    spare -= 3u;
                }
                const uint32_t nbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
                read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, nbytes,
                           BH_STAGE_ADDR + spare * BH_STAGE_BYTES, id);
                if (++is_c == chunks) {
                    is_c = 0u;
                    ++is_s;
                }
            }

            const uint32_t ck_tiles = (c + 1u == chunks) ? tail_tiles : full_tiles;
            if (c > 0u) {
                set_base_cfg(L1Base::Unpack1, b_base + c * chunk_k * 2u);
            }
            if (hw_is_bfp && ck_tiles != cur_z) {
                cfg(65u, (ck_tiles << 16) | 16u);
                cur_z = ck_tiles;
            }

            uint32_t a_l1_addr = BH_STAGE_ADDR + buf * BH_STAGE_BYTES;
            if (is_iq3) {
                const uint32_t dst_addr = BH_IQ3_UNPACK_ADDR + iq3_ping * BH_IQ3_UNPACK_BYTES;
                dequant_iq3_chunk_to_bfp8(reinterpret_cast<const uint8_t *>(a_l1_addr),
                                          reinterpret_cast<uint8_t *>(dst_addr), ck_tiles);
                a_l1_addr = dst_addr;
                iq3_ping ^= 1u;
            }

            set_base_cfg(L1Base::Unpack0, a_l1_addr);
            TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
            mvmul_unpack64();
            for (uint32_t t = 4u; t < ck_tiles; t += 4u) {
                tensix_instruction(rep_step);
            }
            tensix_instruction(rep_tail);
            if (++buf == 3u) {
                buf = 0u;
            }
        }

        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        sfpu_mvmul_fold();
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        TTI(pacr({.rows = 1u, .last = true}));
        wait_tensix(WAIT_PACK);
        if (chunks > 1u) {
            set_base_cfg(L1Base::Unpack1, b_base);
        }
    }
    mvmul_reset_state();
}

// Triple-buffered chunk-pipelined multi-token MatMul (T = 2..64 tokens):
// Reads each GDDR6 weight chunk ONCE into L1 SRAM and multiplies against all `batch_n` input tokens!
// Optional `in_l1_override` selects an alternate L1 input base (e.g. BH_MOE_H_ADDR or ring entry offset);
// optional `tok_idx` gathers sparse token rows [tok_idx[b]] from `b_base` with zero L1 copy.
[[gnu::noinline]] static void matvec_mixed_run_batch(const BhGsqRun *r, uint32_t dram_delta, uint32_t batch_n,
                                                     uint32_t in_l1_override = 0u,
                                                     const uint8_t *tok_idx = nullptr,
                                                     uint32_t in_k_stride = 0u) {
    const uint32_t strips = r->strips;
    const uint32_t k = r->k;
    if (!strips || !k || batch_n < 2u) {
        return;
    }

    const uint32_t fmt = r->format_flags & 0xFFu;
    const uint32_t phases_raw = (r->format_flags >> 8) & 3u;
    const uint32_t phases = phases_raw ? phases_raw : 1u;
    const bool is_iq3 = (fmt == BH_FMT_IQ3);
    const bool is_tq1 = (fmt == BH_FMT_TQ1_75);
    const uint32_t hw_fmt = is_iq3 ? BH_FMT_BFP8 : (is_tq1 ? BH_FMT_BFP2 : fmt);

    const uint32_t chunk_k = BH_CHUNK_K;
    const uint32_t chunks = (k + chunk_k - 1u) / chunk_k;
    const uint32_t full_ck = k < chunk_k ? k : chunk_k;
    const uint32_t tail_ck = k - (chunks - 1u) * chunk_k;
    const uint32_t full_tiles = full_ck / 16u;
    const uint32_t tail_tiles = tail_ck / 16u;
    const uint32_t full_bytes = full_tiles * bh_tile_bytes(fmt);
    const uint32_t tail_bytes = tail_tiles * bh_tile_bytes(fmt);
    const uint32_t sbytes = bh_strip_dram_stride(fmt, k);
    const uint32_t in_stride = (in_k_stride ? in_k_stride : k) * 2u;

    if (is_iq3 && g_tcm_lut_owner != 1u) {
        const uint32_t *src_lut = reinterpret_cast<const uint32_t *>(BH_IQ3_LUT_ADDR);
        uint32_t *tcm_lut = reinterpret_cast<uint32_t *>(0xFFB00080u);
        for (uint32_t i = 0u; i < 512u; ++i) {
            tcm_lut[i] = src_lut[i];
        }
        g_tcm_lut_owner = 1u;
    } else if (is_tq1 && g_tcm_lut_owner != 2u) {
        init_tq1_tcm_lut();
        g_tcm_lut_owner = 2u;
    }

    math_pack_config(hw_fmt, uint32_t(DataFormat::BF16), uint32_t(DataFormat::FP32), true);
    pack_config(true, true, false);
    uint32_t cur_z = full_tiles;
    const bool hw_is_bfp = bh_fmt_is_hw_bfp(hw_fmt);
    unpack0_config(hw_fmt, 16u, 16u, hw_is_bfp ? cur_z : 180u, false, false);
    unpack0_destination(16u);

    const uint32_t b_base = in_l1_override ? in_l1_override : (BH_INPUT_ADDR + r->input_offset * 2u);
    const uint32_t base_dram_addr = r->dram_addr + dram_delta;
    const uint32_t tmp_out_addr = BH_OUTPUT_ADDR + BH_OUTPUT_BYTES - 64u;
    mvmul_setup_counters(b_base);
    mvmul_record_replay(false);
    const uint32_t rep_step = (phases == 1u) ? TT_OP_REPLAY(0u, 7u, 0u, 0u) : TT_OP_REPLAY(7u, 11u, 0u, 0u);
    const uint32_t rep_tail = (phases == 1u) ? TT_OP_REPLAY(18u, 4u, 0u, 0u) : TT_OP_REPLAY(22u, 8u, 0u, 0u);

    // Prime up to 2 chunks into triple-buffered L1 staging slots 0 and 1
    uint32_t is_s = 0u, is_c = 0u;
    for (uint32_t i = 0u; i < 2u && is_s < strips; ++i) {
        const uint32_t cbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
        read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, cbytes,
                   BH_STAGE_ADDR + i * BH_STAGE_BYTES, i & 1u);
        if (++is_c == chunks) {
            is_c = 0u;
            ++is_s;
        }
    }

    uint32_t buf = 0u;
    uint32_t iq3_ping = 0u;
    uint32_t idx = 0u;

    if (is_tq1) {
        // 4-core Chunk 0 + 3-TRISC fully async overlap for multi-token batch_n >= 2!
        // TRISC0/1/2 unpack the entire next chunk concurrently while BRISC + Tensix FPU process all batch_n tokens!
        const uint32_t total_chunks = strips * chunks;
        noc_wait_outstanding_id(0u);
        noc_reads_landed(0x44u);
        if (is_s < strips) {
            const uint32_t nbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
            read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, nbytes,
                       BH_STAGE_ADDR + 2u * BH_STAGE_BYTES, 0u);
            if (++is_c == chunks) {
                is_c = 0u;
                ++is_s;
            }
        }
        const uint32_t ck0 = (chunks == 1u) ? tail_tiles : full_tiles;
        unpack_tq1_4way(BH_STAGE_ADDR, BH_IQ3_UNPACK_ADDR, ck0);

        for (uint32_t s = 0u; s < strips; ++s) {
            for (uint32_t c = 0u; c < chunks; ++c, ++idx) {
                const uint32_t ck_tiles = (c + 1u == chunks) ? tail_tiles : full_tiles;
                if (ck_tiles != cur_z) {
                    cfg(65u, (ck_tiles << 16) | 16u);
                    cur_z = ck_tiles;
                }
                const uint32_t a_l1_addr = BH_IQ3_UNPACK_ADDR + iq3_ping * BH_IQ3_UNPACK_BYTES;
                const bool has_next = (idx + 1u < total_chunks);
                const uint32_t next_buf = (buf + 1u == 3u) ? 0u : (buf + 1u);
                const uint32_t next_c = (c + 1u == chunks) ? 0u : (c + 1u);
                const uint32_t next_ck = (next_c + 1u == chunks) ? tail_tiles : full_tiles;
                const uint32_t next_dst = BH_IQ3_UNPACK_ADDR + (iq3_ping ^ 1u) * BH_IQ3_UNPACK_BYTES;
                const uint32_t next_src = BH_STAGE_ADDR + next_buf * BH_STAGE_BYTES;
                // For small batches (B=2..3), BRISC finishes queuing Tensix well before 3 TRISCs finish unpacking;
                // give BRISC a tail slice to unpack in parallel with the last token's Tensix FPU!
                const uint32_t brisc_tail = (batch_n == 2u) ? (next_ck / 5u)
                                          : (batch_n == 3u) ? (next_ck >> 3)
                                                            : 0u;
                const uint32_t trisc_end = next_ck - brisc_tail;
                uint32_t async_seq = 0u;

                for (uint32_t b = 0u; b < batch_n; ++b) {
                    const uint32_t tok = tok_idx ? uint32_t(tok_idx[b]) : b;
                    const uint32_t acc_addr = BH_OUTPUT_ADDR + (b * strips + s) * 64u;
                    const uint32_t pack_addr = (c == 0u) ? acc_addr : tmp_out_addr;
                    set_base_cfg(L1Base::Pack, pack_addr);
                    TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
                    TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
                    set_base_cfg(L1Base::Unpack0, a_l1_addr);
                    set_base_cfg(L1Base::Unpack1, b_base + tok * in_stride + c * chunk_k * 2u);
                    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
                    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
                    mvmul_unpack64();
                    for (uint32_t t = 4u; t < ck_tiles; t += 4u) {
                        tensix_instruction(rep_step);
                    }
                    tensix_instruction(rep_tail);
                    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                    sfpu_mvmul_fold();
                    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
                    TTI(pacr({.rows = 1u, .last = true}));

                    // Launch 3-TRISC fully async unpack at b == 0 right after queuing token 0!
                    if (has_next && b == 0u) {
                        const uint32_t next_id = (idx + 1u) & 1u;
                        noc_wait_outstanding_id(next_id);
                        noc_reads_landed(0x45u);
                        if (is_s < strips) {
                            const uint32_t nbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
                            read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, nbytes,
                                       BH_STAGE_ADDR + buf * BH_STAGE_BYTES, next_id);
                            if (++is_c == chunks) {
                                is_c = 0u;
                                ++is_s;
                            }
                        }
                        async_seq = unpack_tq1_3way_async(next_src, next_dst, next_ck, trisc_end);
                    }

                    // On the last token, BRISC helps unpack [trisc_end, next_ck) while Tensix FPU/PACK runs!
                    if (has_next && b + 1u == batch_n && trisc_end < next_ck) {
                        dequant_tq1_75_range_to_bfp2(reinterpret_cast<const uint8_t *>(next_src),
                                                     reinterpret_cast<uint8_t *>(next_dst), next_ck, trisc_end, next_ck);
                    }

                    wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
                    if (c > 0u) {
                        volatile float *dst_f = reinterpret_cast<volatile float *>(acc_addr);
                        const volatile float *src_f = reinterpret_cast<const volatile float *>(tmp_out_addr);
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            dst_f[j] = dst_f[j] + src_f[j];
                        }
                        FENCE_L1();
                    }
                }
                if (async_seq != 0u) {
                    wait_trisc_unpack(async_seq);
                }
                iq3_ping ^= 1u;
                buf = next_buf;
            }
        }
        mvmul_reset_state();
        return;
    }

    for (uint32_t s = 0u; s < strips; ++s) {
        for (uint32_t c = 0u; c < chunks; ++c, ++idx) {
            const uint32_t id = idx & 1u;
            noc_wait_outstanding_id(id);
            noc_reads_landed(0x44u);

            if (is_s < strips) {
                uint32_t spare = buf + 2u;
                if (spare >= 3u) {
                    spare -= 3u;
                }
                const uint32_t nbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
                read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, nbytes,
                           BH_STAGE_ADDR + spare * BH_STAGE_BYTES, id);
                if (++is_c == chunks) {
                    is_c = 0u;
                    ++is_s;
                }
            }

            const uint32_t ck_tiles = (c + 1u == chunks) ? tail_tiles : full_tiles;
            if (hw_is_bfp && ck_tiles != cur_z) {
                cfg(65u, (ck_tiles << 16) | 16u);
                cur_z = ck_tiles;
            }

            uint32_t a_l1_addr = BH_STAGE_ADDR + buf * BH_STAGE_BYTES;
            if (is_iq3) {
                const uint32_t dst_addr = BH_IQ3_UNPACK_ADDR + iq3_ping * BH_IQ3_UNPACK_BYTES;
                dequant_iq3_chunk_to_bfp8(reinterpret_cast<const uint8_t *>(a_l1_addr),
                                          reinterpret_cast<uint8_t *>(dst_addr), ck_tiles);
                a_l1_addr = dst_addr;
                iq3_ping ^= 1u;
            }

            // Reuse this L1 weight chunk across ALL batch_n tokens!
            for (uint32_t b = 0u; b < batch_n; ++b) {
                const uint32_t tok = tok_idx ? uint32_t(tok_idx[b]) : b;
                const uint32_t acc_addr = BH_OUTPUT_ADDR + (b * strips + s) * 64u;
                const uint32_t pack_addr = (c == 0u) ? acc_addr : tmp_out_addr;
                set_base_cfg(L1Base::Pack, pack_addr);
                TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
                TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
                set_base_cfg(L1Base::Unpack0, a_l1_addr);
                set_base_cfg(L1Base::Unpack1, b_base + tok * in_stride + c * chunk_k * 2u);
                TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
                TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
                mvmul_unpack64();
                for (uint32_t t = 4u; t < ck_tiles; t += 4u) {
                    tensix_instruction(rep_step);
                }
                tensix_instruction(rep_tail);
                TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                sfpu_mvmul_fold();
                TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
                TTI(pacr({.rows = 1u, .last = true}));
                wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
                if (c > 0u) {
                    volatile float *dst_f = reinterpret_cast<volatile float *>(acc_addr);
                    const volatile float *src_f = reinterpret_cast<const volatile float *>(tmp_out_addr);
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        dst_f[j] = dst_f[j] + src_f[j];
                    }
                    FENCE_L1();
                }
            }
            if (++buf == 3u) {
                buf = 0u;
            }
        }
    }
    mvmul_reset_state();
}

// Triple-buffered chunk-pipelined 8-Row Packed MVMUL (T = 2..64 tokens, 8x FPU throughput!).
// Expects `packed_b_base` in 8-row SrcB layout [group][k_tile][row 0..7][col 0..15] BF16 (256 B/K-tile, k*16 B/group).
// When `out_row_map != nullptr`, runs a single 8-row group and packs only `batch_n` selected Dst rows `out_row_map[b]`
// into contiguous BH_OUTPUT_ADDR slots b = 0..batch_n-1 (used by BH_CMD_MOE_LAYER gate_up!).
[[gnu::noinline]] static void matvec_mixed_run_packed8(const BhGsqRun *r, uint32_t dram_delta, uint32_t batch_n,
                                                       uint32_t packed_b_base, const uint8_t *out_row_map = nullptr,
                                                       uint32_t tmp_8row_addr = (BH_OUTPUT_ADDR + BH_OUTPUT_BYTES - 512u),
                                                       uint32_t in_k_stride = 0u, bool strip_major = false) {
    const uint32_t strips = r->strips;
    const uint32_t k = r->k;
    if (!strips || !k || batch_n < 2u) {
        return;
    }

    const uint32_t fmt = r->format_flags & 0xFFu;
    const uint32_t phases_raw = (r->format_flags >> 8) & 3u;
    const uint32_t phases = phases_raw ? phases_raw : 1u;
    const bool is_iq3 = (fmt == BH_FMT_IQ3);
    const bool is_tq1 = (fmt == BH_FMT_TQ1_75);
    const uint32_t hw_fmt = is_iq3 ? BH_FMT_BFP8 : (is_tq1 ? BH_FMT_BFP2 : fmt);

    const uint32_t chunk_k = BH_CHUNK_K;
    const uint32_t chunks = (k + chunk_k - 1u) / chunk_k;
    const uint32_t full_ck = k < chunk_k ? k : chunk_k;
    const uint32_t tail_ck = k - (chunks - 1u) * chunk_k;
    const uint32_t full_tiles = full_ck / 16u;
    const uint32_t tail_tiles = tail_ck / 16u;
    const uint32_t full_bytes = full_tiles * bh_tile_bytes(fmt);
    const uint32_t tail_bytes = tail_tiles * bh_tile_bytes(fmt);
    const uint32_t sbytes = bh_strip_dram_stride(fmt, k);
    const uint32_t group_stride = (in_k_stride ? in_k_stride : k) * 16u; // (k_full / 16) * 256 B
    const uint32_t chunk_b_stride = chunk_k * 16u;                        // 128 * 256 B = 32 KiB
    const uint32_t n_groups = out_row_map ? 1u : ((batch_n + 7u) >> 3);
    const bool dst_acc = (n_groups <= 4u); // B<=32: accumulate all K chunks directly in Dst[0..63] (0 intermediate folds/packs/L1 adds!)
    const bool contig_pack = dst_acc && (out_row_map == nullptr) && (strip_major || strips == 1u);
    const bool dst_pingpong = contig_pack && (n_groups == 1u) && (strips > 1u) && !is_tq1;

    uint32_t sparse_max_row = 0u;
    if (out_row_map) {
        for (uint32_t b = 0u; b < batch_n; ++b) {
            if (out_row_map[b] > sparse_max_row) {
                sparse_max_row = out_row_map[b];
            }
        }
    }

    if (is_iq3 && g_tcm_lut_owner != 1u) {
        const uint32_t *src_lut = reinterpret_cast<const uint32_t *>(BH_IQ3_LUT_ADDR);
        uint32_t *tcm_lut = reinterpret_cast<uint32_t *>(0xFFB00080u);
        for (uint32_t i = 0u; i < 512u; ++i) {
            tcm_lut[i] = src_lut[i];
        }
        g_tcm_lut_owner = 1u;
    } else if (is_tq1 && g_tcm_lut_owner != 2u) {
        init_tq1_tcm_lut();
        g_tcm_lut_owner = 2u;
    }

    math_pack_config(hw_fmt, uint32_t(DataFormat::BF16), uint32_t(DataFormat::FP32), true);
    pack_config(true, true, false);
    pack_source_y_stride(64u);
    uint32_t cur_z = full_tiles;
    const bool hw_is_bfp = bh_fmt_is_hw_bfp(hw_fmt);
    unpack0_config(hw_fmt, 16u, 16u, hw_is_bfp ? cur_z : 180u, false, false);
    unpack0_destination(16u);
    TTI_SETADCXX(1u, 1023u, 0u);
    unpack1_descriptor(uint32_t(DataFormat::BF16), 512u); // 4 K-tiles * 8 rows * 16 BF16
    uint32_t cur_u1_y = full_tiles >> 2;
    cfg(113u, cur_u1_y);
    TTI_SETADCXX(2u, 511u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    mvmul_record_replay(true);
    const uint32_t rep_step = (phases == 1u) ? TT_OP_REPLAY(0u, 7u, 0u, 0u) : TT_OP_REPLAY(7u, 11u, 0u, 0u);
    const uint32_t rep_tail = (phases == 1u) ? TT_OP_REPLAY(18u, 4u, 0u, 0u) : TT_OP_REPLAY(22u, 8u, 0u, 0u);

    const uint32_t base_dram_addr = r->dram_addr + dram_delta;

    uint32_t is_s = 0u, is_c = 0u;
    for (uint32_t i = 0u; i < 2u && is_s < strips; ++i) {
        const uint32_t cbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
        read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, cbytes,
                   BH_STAGE_ADDR + i * BH_STAGE_BYTES, i & 1u);
        if (++is_c == chunks) {
            is_c = 0u;
            ++is_s;
        }
    }

    uint32_t buf = 0u;
    uint32_t iq3_ping = 0u;
    uint32_t idx = 0u;

    if (is_tq1) {
        const uint32_t total_chunks = strips * chunks;
        noc_wait_outstanding_id(0u);
        noc_reads_landed(0x44u);
        if (is_s < strips) {
            const uint32_t nbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
            read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, nbytes,
                       BH_STAGE_ADDR + 2u * BH_STAGE_BYTES, 0u);
            if (++is_c == chunks) {
                is_c = 0u;
                ++is_s;
            }
        }
        const uint32_t ck0 = (chunks == 1u) ? tail_tiles : full_tiles;
        unpack_tq1_4way(BH_STAGE_ADDR, BH_IQ3_UNPACK_ADDR, ck0);

        for (uint32_t s = 0u; s < strips; ++s) {
            for (uint32_t c = 0u; c < chunks; ++c, ++idx) {
                const uint32_t ck_tiles = (c + 1u == chunks) ? tail_tiles : full_tiles;
                if (ck_tiles != cur_z) {
                    cfg(65u, (ck_tiles << 16) | 16u);
                    cur_z = ck_tiles;
                }
                const uint32_t u1_y = ck_tiles >> 2;
                if (u1_y != cur_u1_y) {
                    cfg(113u, u1_y);
                    cur_u1_y = u1_y;
                }
                const uint32_t a_l1_addr = BH_IQ3_UNPACK_ADDR + iq3_ping * BH_IQ3_UNPACK_BYTES;
                const bool has_next = (idx + 1u < total_chunks);
                const uint32_t next_buf = (buf + 1u == 3u) ? 0u : (buf + 1u);
                const uint32_t next_c = (c + 1u == chunks) ? 0u : (c + 1u);
                const uint32_t next_ck = (next_c + 1u == chunks) ? tail_tiles : full_tiles;
                const uint32_t next_dst = BH_IQ3_UNPACK_ADDR + (iq3_ping ^ 1u) * BH_IQ3_UNPACK_BYTES;
                const uint32_t next_src = BH_STAGE_ADDR + next_buf * BH_STAGE_BYTES;
                // With 8-row MVMUL at n_groups == 1, BRISC queues all 8 tokens in ~1 us, so give BRISC a 1/5 slice!
                const uint32_t brisc_tail = (n_groups == 1u) ? (next_ck / 5u) : 0u;
                const uint32_t helper_end = next_ck - brisc_tail;
                uint32_t async_seq = 0u;

                if (dst_acc && c == 0u) {
                    for (uint32_t z = 0u; z < 2u * n_groups; ++z) {
                        tensix_instruction(TT_OP_ZEROACC(1u, 0u, 0u, 0u, z));
                    }
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                for (uint32_t g = 0u; g < n_groups; ++g) {
                    const uint32_t g_b0 = g * 8u;
                    const uint32_t cur_out_count = out_row_map ? batch_n
                                                               : ((batch_n - g_b0 < 8u) ? (batch_n - g_b0) : 8u);
                    const bool need_hi4 = out_row_map ? (sparse_max_row >= 4u) : (cur_out_count > 4u);

                    if (!dst_acc) {
                        TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
                        TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
                    } else if (g > 0u) {
                        TTI_INCRWC(0u, 8u, 0u, 0u);
                        TTI_INCRWC(0u, 8u, 0u, 0u);
                    }
                    set_base_cfg(L1Base::Unpack0, a_l1_addr);
                    set_base_cfg(L1Base::Unpack1, packed_b_base + g * group_stride + c * chunk_b_stride);
                    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
                    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 5u);
                    mvmul_unpack64();
                    for (uint32_t t = 4u; t < ck_tiles; t += 4u) {
                        tensix_instruction(rep_step);
                    }
                    tensix_instruction(rep_tail);

                    if (!dst_acc) {
                        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                        sfpu_mvmul_fold();
                        if (need_hi4) {
                            sfpu_mvmul_fold_hi4();
                        }
                        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
                        for (uint32_t b = 0u; b < cur_out_count; ++b) {
                            const uint32_t dst_row = out_row_map ? uint32_t(out_row_map[b]) : b;
                            const uint32_t out_slot = out_row_map ? b : (g_b0 + b);
                            const uint32_t pack_addr = (c == 0u)
                                                           ? (BH_OUTPUT_ADDR + (out_slot * strips + s) * 64u)
                                                           : (tmp_8row_addr + b * 64u);
                            set_pack_output_base_pipelined(pack_addr);
                            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
                            TTI(pacr({.rows = 1u, .last = true}));
                        }
                    }

                    if (has_next && g == 0u) {
                        const uint32_t next_id = (idx + 1u) & 1u;
                        noc_wait_outstanding_id(next_id);
                        noc_reads_landed(0x45u);
                        if (is_s < strips) {
                            const uint32_t nbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
                            read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, nbytes,
                                       BH_STAGE_ADDR + buf * BH_STAGE_BYTES, next_id);
                            if (++is_c == chunks) {
                                is_c = 0u;
                                ++is_s;
                            }
                        }
                        async_seq = unpack_tq1_3way_async(next_src, next_dst, next_ck, helper_end);
                    }
                    if (has_next && g + 1u == n_groups && helper_end < next_ck) {
                        dequant_tq1_75_range_to_bfp2(reinterpret_cast<const uint8_t *>(next_src),
                                                     reinterpret_cast<uint8_t *>(next_dst), next_ck, helper_end, next_ck);
                    }

                    if (!dst_acc) {
                        wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
                        TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
                        if (c > 0u) {
                            FENCE();
                            for (uint32_t b = 0u; b < cur_out_count; ++b) {
                                const uint32_t out_slot = out_row_map ? b : (g_b0 + b);
                                float *dst_f = reinterpret_cast<float *>(BH_OUTPUT_ADDR + (out_slot * strips + s) * 64u);
                                const float *src_f = reinterpret_cast<const float *>(tmp_8row_addr + b * 64u);
                                for (uint32_t j = 0u; j < 16u; ++j) {
                                    dst_f[j] = dst_f[j] + src_f[j];
                                }
                            }
                            FENCE_L1();
                        }
                    } else {
                        wait_tensix(WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
                    }
                }
                if (dst_acc && c + 1u == chunks) {
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                    for (uint32_t g = 0u; g < n_groups; ++g) {
                        const uint32_t g_b0 = g * 8u;
                        const uint32_t cur_out_count = out_row_map ? batch_n
                                                                   : ((batch_n - g_b0 < 8u) ? (batch_n - g_b0) : 8u);
                        const bool need_hi4 = out_row_map ? (sparse_max_row >= 4u) : (cur_out_count > 4u);
                        sfpu_mvmul_fold_at(g * 16u, need_hi4);
                    }
                    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
                    if (contig_pack) {
                        for (uint32_t g = 0u; g < n_groups; ++g) {
                            const uint32_t g_b0 = g * 8u;
                            const uint32_t cur_out_count = (batch_n - g_b0 < 8u) ? (batch_n - g_b0) : 8u;
                            pack_dst_contiguous(BH_OUTPUT_ADDR + (s * batch_n + g_b0) * 64u, g * 16u, cur_out_count);
                        }
                    } else {
                        for (uint32_t g = 0u; g < n_groups; ++g) {
                            const uint32_t g_b0 = g * 8u;
                            const uint32_t cur_out_count = out_row_map ? batch_n
                                                                       : ((batch_n - g_b0 < 8u) ? (batch_n - g_b0) : 8u);
                            for (uint32_t b = 0u; b < cur_out_count; ++b) {
                                const uint32_t dst_row = out_row_map ? uint32_t(out_row_map[b]) : b;
                                const uint32_t out_slot = out_row_map ? b : (g_b0 + b);
                                set_pack_output_base_pipelined(BH_OUTPUT_ADDR + (out_slot * strips + s) * 64u);
                                tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, g * 16u + dst_row));
                                TTI(pacr({.rows = 1u, .last = true}));
                            }
                        }
                    }
                    wait_tensix(WAIT_PACK);
                    TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
                }
                if (async_seq != 0u) {
                    wait_trisc_unpack(async_seq);
                }
                iq3_ping ^= 1u;
                buf = next_buf;
            }
        }
    } else {
        for (uint32_t s = 0u; s < strips; ++s) {
            const uint32_t dst_bank = dst_pingpong ? ((s & 1u) * 16u) : 0u;
            const uint32_t z_base = dst_pingpong ? ((s & 1u) * 2u) : 0u;
            for (uint32_t c = 0u; c < chunks; ++c, ++idx) {
                const uint32_t id = idx & 1u;
                noc_wait_outstanding_id(id);
                noc_reads_landed(0x44u);

                if (is_s < strips) {
                    uint32_t spare = buf + 2u;
                    if (spare >= 3u) {
                        spare -= 3u;
                    }
                    const uint32_t nbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
                    read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, nbytes,
                               BH_STAGE_ADDR + spare * BH_STAGE_BYTES, id);
                    if (++is_c == chunks) {
                        is_c = 0u;
                        ++is_s;
                    }
                }

                const uint32_t ck_tiles = (c + 1u == chunks) ? tail_tiles : full_tiles;
                if (hw_is_bfp && ck_tiles != cur_z) {
                    cfg(65u, (ck_tiles << 16) | 16u);
                    cur_z = ck_tiles;
                }
                const uint32_t u1_y = ck_tiles >> 2;
                if (u1_y != cur_u1_y) {
                    cfg(113u, u1_y);
                    cur_u1_y = u1_y;
                }

                uint32_t a_l1_addr = BH_STAGE_ADDR + buf * BH_STAGE_BYTES;
                if (is_iq3) {
                    const uint32_t dst_addr = BH_IQ3_UNPACK_ADDR + iq3_ping * BH_IQ3_UNPACK_BYTES;
                    dequant_iq3_chunk_to_bfp8(reinterpret_cast<const uint8_t *>(a_l1_addr),
                                              reinterpret_cast<uint8_t *>(dst_addr), ck_tiles);
                    a_l1_addr = dst_addr;
                    iq3_ping ^= 1u;
                }

                if (dst_acc && c == 0u) {
                    if (dst_pingpong && s >= 2u) {
                        TTI_STALLWAIT(STALL_MATH, WAIT_PACK);
                    }
                    for (uint32_t z = 0u; z < 2u * n_groups; ++z) {
                        tensix_instruction(TT_OP_ZEROACC(1u, 0u, 0u, 0u, z_base + z));
                    }
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                if (dst_bank != 0u) {
                    TTI_INCRWC(0u, 8u, 0u, 0u);
                    TTI_INCRWC(0u, 8u, 0u, 0u);
                }
                for (uint32_t g = 0u; g < n_groups; ++g) {
                    const uint32_t g_b0 = g * 8u;
                    const uint32_t cur_out_count = out_row_map ? batch_n
                                                               : ((batch_n - g_b0 < 8u) ? (batch_n - g_b0) : 8u);
                    const bool need_hi4 = out_row_map ? (sparse_max_row >= 4u) : (cur_out_count > 4u);

                    if (!dst_acc) {
                        TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
                        TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
                    } else if (g > 0u) {
                        TTI_INCRWC(0u, 8u, 0u, 0u);
                        TTI_INCRWC(0u, 8u, 0u, 0u);
                    }
                    set_base_cfg(L1Base::Unpack0, a_l1_addr);
                    set_base_cfg(L1Base::Unpack1, packed_b_base + g * group_stride + c * chunk_b_stride);
                    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
                    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 5u);
                    mvmul_unpack64();
                    for (uint32_t t = 4u; t < ck_tiles; t += 4u) {
                        tensix_instruction(rep_step);
                    }
                    tensix_instruction(rep_tail);

                    if (!dst_acc) {
                        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                        sfpu_mvmul_fold();
                        if (need_hi4) {
                            sfpu_mvmul_fold_hi4();
                        }
                        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
                        for (uint32_t b = 0u; b < cur_out_count; ++b) {
                            const uint32_t dst_row = out_row_map ? uint32_t(out_row_map[b]) : b;
                            const uint32_t out_slot = out_row_map ? b : (g_b0 + b);
                            const uint32_t pack_addr = (c == 0u)
                                                           ? (BH_OUTPUT_ADDR + (out_slot * strips + s) * 64u)
                                                           : (tmp_8row_addr + b * 64u);
                            set_pack_output_base_pipelined(pack_addr);
                            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
                            TTI(pacr({.rows = 1u, .last = true}));
                        }
                        wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
                        TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
                        if (c > 0u) {
                            FENCE();
                            for (uint32_t b = 0u; b < cur_out_count; ++b) {
                                const uint32_t out_slot = out_row_map ? b : (g_b0 + b);
                                float *dst_f = reinterpret_cast<float *>(BH_OUTPUT_ADDR + (out_slot * strips + s) * 64u);
                                const float *src_f = reinterpret_cast<const float *>(tmp_8row_addr + b * 64u);
                                for (uint32_t j = 0u; j < 16u; ++j) {
                                    dst_f[j] = dst_f[j] + src_f[j];
                                }
                            }
                            FENCE_L1();
                        }
                    } else if (!dst_pingpong || c + 1u < chunks) {
                        wait_tensix(WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
                    }
                }
                if (dst_acc && c + 1u == chunks) {
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                    for (uint32_t g = 0u; g < n_groups; ++g) {
                        const uint32_t g_b0 = g * 8u;
                        const uint32_t cur_out_count = out_row_map ? batch_n
                                                                   : ((batch_n - g_b0 < 8u) ? (batch_n - g_b0) : 8u);
                        const bool need_hi4 = out_row_map ? (sparse_max_row >= 4u) : (cur_out_count > 4u);
                        sfpu_mvmul_fold_at(dst_bank + g * 16u, need_hi4);
                    }
                    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
                    if (contig_pack) {
                        for (uint32_t g = 0u; g < n_groups; ++g) {
                            const uint32_t g_b0 = g * 8u;
                            const uint32_t cur_out_count = (batch_n - g_b0 < 8u) ? (batch_n - g_b0) : 8u;
                            pack_dst_contiguous(BH_OUTPUT_ADDR + (s * batch_n + g_b0) * 64u,
                                                dst_bank + g * 16u, cur_out_count);
                        }
                    } else {
                        for (uint32_t g = 0u; g < n_groups; ++g) {
                            const uint32_t g_b0 = g * 8u;
                            const uint32_t cur_out_count = out_row_map ? batch_n
                                                                       : ((batch_n - g_b0 < 8u) ? (batch_n - g_b0) : 8u);
                            for (uint32_t b = 0u; b < cur_out_count; ++b) {
                                const uint32_t dst_row = out_row_map ? uint32_t(out_row_map[b]) : b;
                                const uint32_t out_slot = out_row_map ? b : (g_b0 + b);
                                set_pack_output_base_pipelined(BH_OUTPUT_ADDR + (out_slot * strips + s) * 64u);
                                tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, g * 16u + dst_row));
                                TTI(pacr({.rows = 1u, .last = true}));
                            }
                        }
                    }
                    if (dst_pingpong) {
                        // Overlap strip s PACR with strip s+1 MVMUL into the other Dst bank!
                        wait_tensix(WAIT_SFPU | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
                    } else {
                        wait_tensix(WAIT_PACK);
                        TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
                    }
                }
                if (++buf == 3u) {
                    buf = 0u;
                }
            }
        }
    }

    // Restore standard 1-row Unpack1 state cleanly for subsequent 1-row MVMUL calls!
    wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_SFPU);
    unpack1_descriptor(uint32_t(DataFormat::BF16), 4u * MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
    cfg(113u, 0x00000008u);
    TTI_SETADCXX(2u, 63u, 0u);
    mvmul_reset_state();
}

// Silicon-verified SrcA-Reuse K-Major Direct-in-Dst MatMul (B = 9..64, g8 = 2..8, LoFi + HiFi2).
[[gnu::noinline]] static void matvec_mixed_run_km_packed(const BhGsqRun *r, uint32_t dram_delta, uint32_t batch_n,
                                                         uint32_t km_b_base, bool strip_major = false) {
    const uint32_t strips = r->strips;
    const uint32_t k = r->k;
    if (!strips || !k || batch_n < 9u || batch_n > 64u) {
        return;
    }

    const uint32_t g8 = (batch_n + 7u) >> 3;
    const uint32_t fmt = r->format_flags & 0xFFu;
    const uint32_t phases_raw = (r->format_flags >> 8) & 3u;
    const uint32_t phases = phases_raw ? phases_raw : 1u;
    const bool is_iq3 = (fmt == BH_FMT_IQ3);
    const bool is_tq1 = (fmt == BH_FMT_TQ1_75);
    const uint32_t hw_fmt = is_iq3 ? BH_FMT_BFP8 : (is_tq1 ? BH_FMT_BFP2 : fmt);

    const uint32_t chunk_k = BH_CHUNK_K;
    const uint32_t chunks = (k + chunk_k - 1u) / chunk_k;
    const uint32_t full_ck = k < chunk_k ? k : chunk_k;
    const uint32_t tail_ck = k - (chunks - 1u) * chunk_k;
    const uint32_t full_tiles = full_ck / 16u;
    const uint32_t tail_tiles = tail_ck / 16u;
    const uint32_t full_bytes = full_tiles * bh_tile_bytes(fmt);
    const uint32_t tail_bytes = tail_tiles * bh_tile_bytes(fmt);
    const uint32_t sbytes = bh_strip_dram_stride(fmt, k);
    const uint32_t chunk_b_stride = (chunk_k >> 4) * g8 * 256u;
    const uint32_t x_datums = g8 * 128u;

    if (is_iq3 && g_tcm_lut_owner != 1u) {
        const uint32_t *src_lut = reinterpret_cast<const uint32_t *>(BH_IQ3_LUT_ADDR);
        uint32_t *tcm_lut = reinterpret_cast<uint32_t *>(0xFFB00080u);
        for (uint32_t i = 0u; i < 512u; ++i) tcm_lut[i] = src_lut[i];
        g_tcm_lut_owner = 1u;
    } else if (is_tq1 && g_tcm_lut_owner != 2u) {
        init_tq1_tcm_lut();
        g_tcm_lut_owner = 2u;
    }

    wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_SFPU);
    math_pack_config(hw_fmt, uint32_t(DataFormat::BF16), uint32_t(DataFormat::FP32), true);
    pack_config(true, true, false);
    pack_source_y_stride(64u);
    uint32_t cur_z = full_tiles;
    const bool hw_is_bfp = bh_fmt_is_hw_bfp(hw_fmt);
    unpack0_config(hw_fmt, 16u, 16u, hw_is_bfp ? cur_z : 180u, false, false);
    unpack0_destination(16u);
    TTI_SETADCXX(1u, 1023u, 0u);
    unpack1_descriptor(uint32_t(DataFormat::BF16), x_datums);
    cfg(113u, 0x00000008u);
    tensix_instruction(TT_OP_SETADCXX(2u, x_datums - 1u, 0u));
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    TTI_SETC16(15u, 0x0800u);
    TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(16u, 0x4000u);
    TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(18u, 0x4010u);
    TTI_SETC16(34u, 0x8000u);
    TTI_SETC16(19u, 0x8080u);
    TTI_SETC16(35u, 0x8000u);

    const uint32_t want_rep = 0x100u | (g8 << 2) | phases;
    uint32_t rep_a = 0u, rep_b = 0u, rep_c = 0u;
    if (phases == 1u) {
        if (g_replay_mode != want_rep) {
            tensix_instruction(TT_OP_REPLAY(0u, g8 + 1u, 0u, 1u));
            TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
            for (uint32_t i = 0u; i + 1u < g8; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
            tensix_instruction(TT_OP_MVMUL(2u, 0u, 6u, (g8 - 1u) * 8u));

            tensix_instruction(TT_OP_REPLAY(16u, g8 + 1u, 0u, 1u));
            TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
            for (uint32_t i = 0u; i + 1u < g8; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
            tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, (g8 - 1u) * 8u));
            g_replay_mode = want_rep;
        }
        rep_a = TT_OP_REPLAY(0u, g8 + 1u, 0u, 0u);
        rep_b = TT_OP_REPLAY(16u, g8 + 1u, 0u, 0u);
    } else {
        if (g_replay_mode != want_rep) {
            tensix_instruction(TT_OP_REPLAY(0u, g8 + 1u, 0u, 1u));
            TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
            for (uint32_t i = 0u; i + 1u < g8; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
            tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, (g8 - 1u) * 8u));

            tensix_instruction(TT_OP_REPLAY(10u, g8, 0u, 1u));
            for (uint32_t i = 0u; i + 1u < g8; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
            tensix_instruction(TT_OP_MVMUL(2u, 0u, 6u, (g8 - 1u) * 8u));

            tensix_instruction(TT_OP_REPLAY(18u, g8, 0u, 1u));
            for (uint32_t i = 0u; i + 1u < g8; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
            tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, (g8 - 1u) * 8u));
            g_replay_mode = want_rep;
        }
        rep_a = TT_OP_REPLAY(0u, g8 + 1u, 0u, 0u);
        rep_b = TT_OP_REPLAY(10u, g8, 0u, 0u);
        rep_c = TT_OP_REPLAY(18u, g8, 0u, 0u);
    }

    auto run_chunk = [&](uint32_t a_l1_addr, uint32_t s, uint32_t c, uint32_t ck_tiles) {
        if (c == 0u) TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        set_base_cfg(L1Base::Unpack0, a_l1_addr);
        set_base_cfg(L1Base::Unpack1, km_b_base + c * chunk_b_stride);
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 5u);
        if (phases == 1u) {
            for (uint32_t t = 0u; t < ck_tiles; t += 4u) {
                TTI(unpacr({.flip_src = true}));
                TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                tensix_instruction(rep_a);
                tensix_instruction(rep_a);
                tensix_instruction(rep_a);
                tensix_instruction(rep_b);
            }
        } else {
            for (uint32_t t = 0u; t < ck_tiles; t += 4u) {
                TTI(unpacr({.flip_src = true}));
                TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                tensix_instruction(rep_a); tensix_instruction(rep_b);
                tensix_instruction(rep_a); tensix_instruction(rep_b);
                tensix_instruction(rep_a); tensix_instruction(rep_b);
                tensix_instruction(rep_a); tensix_instruction(rep_c);
            }
        }
        if (c + 1u == chunks) {
            TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
            if (strip_major || strips == 1u) {
                pack_dst_contiguous(BH_OUTPUT_ADDR + s * batch_n * 64u, 0u, batch_n);
            } else {
                for (uint32_t b = 0u; b < batch_n; ++b) {
                    set_pack_output_base_pipelined(BH_OUTPUT_ADDR + (b * strips + s) * 64u);
                    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, b));
                    TTI(pacr({.rows = 1u, .last = true}));
                }
            }
            wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
            TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
        } else {
            wait_tensix(WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
        }
    };

    const uint32_t base_dram_addr = r->dram_addr + dram_delta;
    uint32_t is_s = 0u, is_c = 0u;
    for (uint32_t i = 0u; i < 2u && is_s < strips; ++i) {
        const uint32_t cbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
        read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, cbytes,
                   BH_STAGE_ADDR + i * BH_STAGE_BYTES, i & 1u);
        if (++is_c == chunks) { is_c = 0u; ++is_s; }
    }

    uint32_t buf = 0u, iq3_ping = 0u, idx = 0u;
    if (is_tq1) {
        const uint32_t total_chunks = strips * chunks;
        noc_wait_outstanding_id(0u);
        FENCE();
        if (is_s < strips) {
            const uint32_t nbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
            read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, nbytes,
                       BH_STAGE_ADDR + 2u * BH_STAGE_BYTES, 0u);
            if (++is_c == chunks) { is_c = 0u; ++is_s; }
        }
        unpack_tq1_4way(BH_STAGE_ADDR, BH_IQ3_UNPACK_ADDR, (chunks == 1u) ? tail_tiles : full_tiles);

        for (uint32_t s = 0u; s < strips; ++s) {
            for (uint32_t c = 0u; c < chunks; ++c, ++idx) {
                const uint32_t ck_tiles = (c + 1u == chunks) ? tail_tiles : full_tiles;
                if (ck_tiles != cur_z) { cfg(65u, (ck_tiles << 16) | 16u); cur_z = ck_tiles; }
                const uint32_t a_l1_addr = BH_IQ3_UNPACK_ADDR + iq3_ping * BH_IQ3_UNPACK_BYTES;
                const bool has_next = (idx + 1u < total_chunks);
                const uint32_t next_buf = (buf + 1u == 3u) ? 0u : (buf + 1u);
                uint32_t async_seq = 0u;
                uint32_t n_src = 0u, n_dst = 0u, n_ck = 0u, n_hend = 0u;
                if (has_next) {
                    const uint32_t next_id = (idx + 1u) & 1u;
                    const uint32_t next_c = (c + 1u == chunks) ? 0u : (c + 1u);
                    n_ck = (next_c + 1u == chunks) ? tail_tiles : full_tiles;
                    n_dst = BH_IQ3_UNPACK_ADDR + (iq3_ping ^ 1u) * BH_IQ3_UNPACK_BYTES;
                    n_src = BH_STAGE_ADDR + next_buf * BH_STAGE_BYTES;
                    noc_wait_outstanding_id(next_id);
                    FENCE();
                    if (is_s < strips) {
                        const uint32_t nbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
                        read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, nbytes,
                                   BH_STAGE_ADDR + buf * BH_STAGE_BYTES, next_id);
                        if (++is_c == chunks) { is_c = 0u; ++is_s; }
                    }
                    const uint32_t b_tail = (g_ncrisc_active && g8 <= 4u && n_ck >= 24u) ? (n_ck / 6u) : 0u;
                    n_hend = n_ck - b_tail;
                    async_seq = unpack_tq1_3way_async(n_src, n_dst, n_ck, n_hend);
                }
                run_chunk(a_l1_addr, s, c, ck_tiles);
                if (n_hend < n_ck) {
                    dequant_tq1_75_range_to_bfp2(reinterpret_cast<const uint8_t *>(n_src),
                                                 reinterpret_cast<uint8_t *>(n_dst), n_ck, n_hend, n_ck);
                }
                if (async_seq != 0u) wait_trisc_unpack(async_seq);
                iq3_ping ^= 1u;
                buf = next_buf;
            }
        }
    } else {
        for (uint32_t s = 0u; s < strips; ++s) {
            for (uint32_t c = 0u; c < chunks; ++c, ++idx) {
                const uint32_t id = idx & 1u;
                noc_wait_outstanding_id(id);
                FENCE();
                if (is_s < strips) {
                    uint32_t spare = buf + 2u;
                    if (spare >= 3u) spare -= 3u;
                    const uint32_t nbytes = (is_c + 1u == chunks) ? tail_bytes : full_bytes;
                    read_strip(r->dram_coord, base_dram_addr + is_s * sbytes + is_c * full_bytes, nbytes,
                               BH_STAGE_ADDR + spare * BH_STAGE_BYTES, id);
                    if (++is_c == chunks) { is_c = 0u; ++is_s; }
                }
                const uint32_t ck_tiles = (c + 1u == chunks) ? tail_tiles : full_tiles;
                if (hw_is_bfp && ck_tiles != cur_z) { cfg(65u, (ck_tiles << 16) | 16u); cur_z = ck_tiles; }
                uint32_t a_l1_addr = BH_STAGE_ADDR + buf * BH_STAGE_BYTES;
                if (is_iq3) {
                    const uint32_t dst_addr = BH_IQ3_UNPACK_ADDR + iq3_ping * BH_IQ3_UNPACK_BYTES;
                    dequant_iq3_chunk_to_bfp8(reinterpret_cast<const uint8_t *>(a_l1_addr),
                                              reinterpret_cast<uint8_t *>(dst_addr), ck_tiles);
                    a_l1_addr = dst_addr;
                    iq3_ping ^= 1u;
                }
                run_chunk(a_l1_addr, s, c, ck_tiles);
                if (++buf == 3u) buf = 0u;
            }
        }
    }

    noc_wait_outstanding_id(0u);
    noc_wait_outstanding_id(1u);
    noc_reads_landed(0x48u);
    wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_SFPU);
    set_addr_mod<3u, AddrMod{.srca_incr = 16u, .srcb_incr = 8u}>();
    set_addr_mod<4u, AddrMod{.srca_clear = true, .srcb_clear = true, .fidelity_incr = 1u}>();
    set_addr_mod<6u, AddrMod{.srca_clear = true, .srcb_clear = true, .dst_incr = 8u, .fidelity_clear = true}>();
    set_addr_mod<7u, AddrMod{.srca_clear = true, .srcb_clear = true, .fidelity_clear = true}>();
    unpack1_descriptor(uint32_t(DataFormat::BF16), 4u * MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
    cfg(113u, 0x00000008u);
    TTI_SETADCXX(2u, 63u, 0u);
    mvmul_reset_state();
}

// M10a: L1-resident weight cache helpers for BH_CMD_PREFILL_MOE (reuses BH_IQ3_UNPACK_ADDR = 128 KiB!).
static constexpr uint32_t PF_W_GU_CACHE = BH_IQ3_UNPACK_ADDR;            // 0x076000 (64 KiB)
static constexpr uint32_t PF_W_DN_CACHE = BH_IQ3_UNPACK_ADDR + 0x10000u; // 0x086000 (64 KiB)
static constexpr uint32_t PF_W_CACHE_CAP = 0x10000u;                     // 64 KiB per matrix

static inline uint32_t pf_run_l1_bytes(const BhGsqRun *r) {
    const uint32_t fmt = r->format_flags & 0xFFu;
    if (fmt == BH_FMT_IQ3) return 0u;
    const uint32_t hw_fmt = (fmt == BH_FMT_TQ1_75) ? BH_FMT_BFP2 : fmt;
    const uint32_t strips = r->strips;
    const uint32_t k_tiles = r->k >> 4;
    return strips * k_tiles * bh_tile_bytes(hw_fmt);
}

// Prefetch & optionally 5-core dequant (TQ1_75->BFP2) all strips/chunks of `r` into contiguous L1 `l1_dst`.
// Uses Read ID 0u and BH_STAGE_ADDR[0] (for TQ1_75); leaves BH_STAGE_ADDR[2] untouched!
[[gnu::noinline]] static void prefetch_run_to_l1(const BhGsqRun *r, uint32_t dram_delta, uint32_t l1_dst) {
    const uint32_t strips = r->strips;
    const uint32_t k = r->k;
    if (!strips || !k) return;
    const uint32_t fmt = r->format_flags & 0xFFu;
    const bool is_tq1 = (fmt == BH_FMT_TQ1_75);
    const uint32_t hw_fmt = is_tq1 ? BH_FMT_BFP2 : fmt;
    const uint32_t chunk_k = BH_CHUNK_K;
    const uint32_t chunks = (k + chunk_k - 1u) / chunk_k;
    const uint32_t full_tiles = (k < chunk_k ? k : chunk_k) >> 4;
    const uint32_t tail_tiles = (k - (chunks - 1u) * chunk_k) >> 4;
    const uint32_t full_src_b = full_tiles * bh_tile_bytes(fmt);
    const uint32_t tail_src_b = tail_tiles * bh_tile_bytes(fmt);
    const uint32_t full_dst_b = full_tiles * bh_tile_bytes(hw_fmt);
    const uint32_t strip_dst_b = (k >> 4) * bh_tile_bytes(hw_fmt);
    const uint32_t sbytes = bh_strip_dram_stride(fmt, k);
    const uint32_t base_dram = r->dram_addr + dram_delta;

    if (!is_tq1) {
        for (uint32_t s = 0u; s < strips; ++s) {
            for (uint32_t c = 0u; c < chunks; ++c) {
                const uint32_t cbytes = (c + 1u == chunks) ? tail_src_b : full_src_b;
                read_strip(r->dram_coord, base_dram + s * sbytes + c * full_src_b, cbytes,
                           l1_dst + s * strip_dst_b + c * full_dst_b, 0u);
            }
        }
        noc_wait_outstanding_id(0u);
        noc_reads_landed(0x4Au);
        FENCE();
        return;
    }

    if (g_tcm_lut_owner != 2u) {
        init_tq1_tcm_lut();
        g_tcm_lut_owner = 2u;
    }
    for (uint32_t s = 0u; s < strips; ++s) {
        for (uint32_t c = 0u; c < chunks; ++c) {
            const uint32_t ck_tiles = (c + 1u == chunks) ? tail_tiles : full_tiles;
            const uint32_t cbytes = (c + 1u == chunks) ? tail_src_b : full_src_b;
            read_strip(r->dram_coord, base_dram + s * sbytes + c * full_src_b, cbytes, BH_STAGE_ADDR, 0u);
            noc_wait_outstanding_id(0u);
            noc_reads_landed(0x4Bu);
            FENCE();
            unpack_tq1_4way(BH_STAGE_ADDR, l1_dst + s * strip_dst_b + c * full_dst_b, ck_tiles);
        }
    }
}

// M10a: Zero-DRAM, zero-dequant SrcA-Reuse K-Major Direct-in-Dst MatMul from L1-resident weights (B = 9..64).
[[gnu::noinline]] static void matvec_mixed_run_km_packed_l1(const BhGsqRun *r, uint32_t l1_w_base, uint32_t batch_n,
                                                            uint32_t km_b_base, bool strip_major = false) {
    const uint32_t strips = r->strips;
    const uint32_t k = r->k;
    if (!strips || !k || batch_n < 9u || batch_n > 64u) return;

    const uint32_t g8 = (batch_n + 7u) >> 3;
    const uint32_t fmt = r->format_flags & 0xFFu;
    const uint32_t phases_raw = (r->format_flags >> 8) & 3u;
    const uint32_t phases = phases_raw ? phases_raw : 1u;
    const uint32_t hw_fmt = (fmt == BH_FMT_TQ1_75) ? BH_FMT_BFP2 : fmt;
    const uint32_t chunk_k = BH_CHUNK_K;
    const uint32_t chunks = (k + chunk_k - 1u) / chunk_k;
    const uint32_t full_tiles = (k < chunk_k ? k : chunk_k) >> 4;
    const uint32_t tail_tiles = (k - (chunks - 1u) * chunk_k) >> 4;
    const uint32_t full_dst_b = full_tiles * bh_tile_bytes(hw_fmt);
    const uint32_t strip_dst_b = (k >> 4) * bh_tile_bytes(hw_fmt);
    const uint32_t chunk_b_stride = (chunk_k >> 4) * g8 * 256u;
    const uint32_t x_datums = g8 * 128u;

    wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_SFPU);
    math_pack_config(hw_fmt, uint32_t(DataFormat::BF16), uint32_t(DataFormat::FP32), true);
    pack_config(true, true, false);
    pack_source_y_stride(64u);
    uint32_t cur_z = full_tiles;
    const bool hw_is_bfp = bh_fmt_is_hw_bfp(hw_fmt);
    unpack0_config(hw_fmt, 16u, 16u, hw_is_bfp ? cur_z : 180u, false, false);
    unpack0_destination(16u);
    TTI_SETADCXX(1u, 1023u, 0u);
    unpack1_descriptor(uint32_t(DataFormat::BF16), x_datums);
    cfg(113u, 0x00000008u);
    tensix_instruction(TT_OP_SETADCXX(2u, x_datums - 1u, 0u));
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    TTI_SETC16(15u, 0x0800u);
    TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(16u, 0x4000u);
    TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(18u, 0x4010u);
    TTI_SETC16(34u, 0x8000u);
    TTI_SETC16(19u, 0x8080u);
    TTI_SETC16(35u, 0x8000u);

    const uint32_t want_rep = 0x100u | (g8 << 2) | phases;
    uint32_t rep_a = 0u, rep_b = 0u, rep_c = 0u;
    if (phases == 1u) {
        if (g_replay_mode != want_rep) {
            tensix_instruction(TT_OP_REPLAY(0u, g8 + 1u, 0u, 1u));
            TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
            for (uint32_t i = 0u; i + 1u < g8; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
            tensix_instruction(TT_OP_MVMUL(2u, 0u, 6u, (g8 - 1u) * 8u));

            tensix_instruction(TT_OP_REPLAY(16u, g8 + 1u, 0u, 1u));
            TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
            for (uint32_t i = 0u; i + 1u < g8; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
            tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, (g8 - 1u) * 8u));
            g_replay_mode = want_rep;
        }
        rep_a = TT_OP_REPLAY(0u, g8 + 1u, 0u, 0u);
        rep_b = TT_OP_REPLAY(16u, g8 + 1u, 0u, 0u);
    } else {
        if (g_replay_mode != want_rep) {
            tensix_instruction(TT_OP_REPLAY(0u, g8 + 1u, 0u, 1u));
            TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
            for (uint32_t i = 0u; i + 1u < g8; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
            tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, (g8 - 1u) * 8u));

            tensix_instruction(TT_OP_REPLAY(10u, g8, 0u, 1u));
            for (uint32_t i = 0u; i + 1u < g8; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
            tensix_instruction(TT_OP_MVMUL(2u, 0u, 6u, (g8 - 1u) * 8u));

            tensix_instruction(TT_OP_REPLAY(18u, g8, 0u, 1u));
            for (uint32_t i = 0u; i + 1u < g8; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
            tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, (g8 - 1u) * 8u));
            g_replay_mode = want_rep;
        }
        rep_a = TT_OP_REPLAY(0u, g8 + 1u, 0u, 0u);
        rep_b = TT_OP_REPLAY(10u, g8, 0u, 0u);
        rep_c = TT_OP_REPLAY(18u, g8, 0u, 0u);
    }

    for (uint32_t s = 0u; s < strips; ++s) {
        for (uint32_t c = 0u; c < chunks; ++c) {
            const uint32_t ck_tiles = (c + 1u == chunks) ? tail_tiles : full_tiles;
            if (hw_is_bfp && ck_tiles != cur_z) { cfg(65u, (ck_tiles << 16) | 16u); cur_z = ck_tiles; }
            const uint32_t a_l1_addr = l1_w_base + s * strip_dst_b + c * full_dst_b;
            if (c == 0u) TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            set_base_cfg(L1Base::Unpack0, a_l1_addr);
            set_base_cfg(L1Base::Unpack1, km_b_base + c * chunk_b_stride);
            TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 5u);
            if (phases == 1u) {
                for (uint32_t t = 0u; t < ck_tiles; t += 4u) {
                    TTI(unpacr({.flip_src = true}));
                    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                    tensix_instruction(rep_a);
                    tensix_instruction(rep_a);
                    tensix_instruction(rep_a);
                    tensix_instruction(rep_b);
                }
            } else {
                for (uint32_t t = 0u; t < ck_tiles; t += 4u) {
                    TTI(unpacr({.flip_src = true}));
                    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                    tensix_instruction(rep_a); tensix_instruction(rep_b);
                    tensix_instruction(rep_a); tensix_instruction(rep_b);
                    tensix_instruction(rep_a); tensix_instruction(rep_b);
                    tensix_instruction(rep_a); tensix_instruction(rep_c);
                }
            }
            if (c + 1u == chunks) {
                TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
                if (strip_major || strips == 1u) {
                    pack_dst_contiguous(BH_OUTPUT_ADDR + s * batch_n * 64u, 0u, batch_n);
                } else {
                    for (uint32_t b = 0u; b < batch_n; ++b) {
                        set_pack_output_base_pipelined(BH_OUTPUT_ADDR + (b * strips + s) * 64u);
                        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, b));
                        TTI(pacr({.rows = 1u, .last = true}));
                    }
                }
                wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
                TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
            } else {
                wait_tensix(WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
            }
        }
    }

    wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_SFPU);
    set_addr_mod<3u, AddrMod{.srca_incr = 16u, .srcb_incr = 8u}>();
    set_addr_mod<4u, AddrMod{.srca_clear = true, .srcb_clear = true, .fidelity_incr = 1u}>();
    set_addr_mod<6u, AddrMod{.srca_clear = true, .srcb_clear = true, .dst_incr = 8u, .fidelity_clear = true}>();
    set_addr_mod<7u, AddrMod{.srca_clear = true, .srcb_clear = true, .fidelity_clear = true}>();
    unpack1_descriptor(uint32_t(DataFormat::BF16), 4u * MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
    cfg(113u, 0x00000008u);
    TTI_SETADCXX(2u, 63u, 0u);
    mvmul_reset_state();
}

static uint32_t check_stack_canary() {
    for (uint32_t addr = 0xFFB00000u; addr < 0xFFB00040u; addr += 4u) {
        if (PHYS_RD32(addr) != BH_STACK_CANARY_MAGIC) {
            return addr;
        }
    }
    return 0u;
}

[[gnu::noinline, gnu::section(".once")]] static void hw_init() {
    // Disable Blackhole Tensix instruction store gathering (CSR 0x7c0 bit 18) and BRISC L1 data cache (bit 3).
    __asm__ volatile("li t1, 0x2\n\t"
                     "csrrs zero, 0x7c0, t1\n\t"
                     "li t1, 0x1\n\t"
                     "slli t1, t1, 18\n\t"
                     "fence\n\t"
                     "csrrs zero, 0x7c0, t1\n\t"
                     "li t1, 0x2\n\t"
                     "csrrc zero, 0x7c0, t1\n\t"
                     "fence\n\t"
                     "li t1, 0x8\n\t"
                     "csrrs zero, 0x7c0, t1\n\t"
                     "fence"
                     :
                     :
                     : "t1", "memory");
    cfg(185u, 0x1u); // RISCV_IC_INVALIDATE
    FENCE();

    cfg(2u, 0x00000000u);
    cfg(20u, 0x00000000u);
    cfg(24u, 0x0000FFFFu);
    cfg(28u, 0x00000100u);
    cfg(50u, 0x00000100u);
    cfg(56u, 0x00100000u);
    cfg(59u, 0x00000100u);
    cfg(84u, 0x00400040u);
    unpack1_descriptor(uint32_t(DataFormat::BF16), 4u * MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
    cfg(113u, 0x00000008u);
    cfg(120u, 0x00000005u);
    cfg(121u, 0x00000003u);
    pack_source_y_stride(64u);

    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);
    set_addr_mod<0u, AddrMod{}>();
    set_addr_mod<1u, AddrMod{.dst_incr = 4u}>();
    set_addr_mod<2u, AddrMod{.srca_incr = 16u, .srcb_incr = 1u}>();
    set_addr_mod<3u, AddrMod{.srca_incr = 16u, .srcb_incr = 8u}>();
    set_addr_mod<4u, AddrMod{.srca_clear = true, .srcb_clear = true, .fidelity_incr = 1u}>();
    set_addr_mod<5u, AddrMod{.srca_incr = 16u}>();
    set_addr_mod<6u, AddrMod{.srca_clear = true, .srcb_clear = true, .dst_incr = 8u, .fidelity_clear = true}>();
    set_addr_mod<7u, AddrMod{.srca_clear = true, .srcb_clear = true, .fidelity_clear = true}>();
    set_pack_addr_mod<0u, PackAddrMod{}>();
    set_pack_addr_mod<1u, PackAddrMod{.ysrc_incr = 4u}>();
    set_pack_addr_mod<2u, PackAddrMod{.ysrc_clear = true}>();
    set_pack_addr_mod<3u, PackAddrMod{.ysrc_incr = 1u, .ydst_incr = 1u}>();
    TTI_SETADCXX(2u, 63u, 0u);
    TTI_SETADCXX(4u, 15u, 0u);

    // Firmware-wide SFPU constants: LReg11/12 = +/-10.0f (DSV4.1 SwiGLU clamp), LReg13/14 = log2(e)/ln(2).
    TTI_SFPLOADI(0u, 0u, 0x4120u);
    TTI_SFPCONFIG(0u, 11u, 0u);
    TTI_SFPLOADI(0u, 0u, 0xC120u);
    TTI_SFPCONFIG(0u, 12u, 0u);
    TTI_SFPLOADI(0u, 8u, 0x3FB8u);
    TTI_SFPLOADI(0u, 10u, 0xAA3Bu);
    TTI_SFPCONFIG(0u, 13u, 0u);
    TTI_SFPLOADI(0u, 8u, 0x3F31u);
    TTI_SFPLOADI(0u, 10u, 0x7218u);
    TTI_SFPCONFIG(0u, 14u, 0u);

    const uint32_t my_coord = noc_own_coord();
    noc_wr(0x100u, noc_rd(0x100u) | (1u << 16)); // NIU_CFG_0: enable NoC 0 command FIFOs
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_HI), my_coord);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_PACKET_TAG), 0u);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_CTRL), NOC_CTRL_RD_NONPOSTED);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_HI), my_coord);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_PACKET_TAG), 0u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_CTRL), NOC_CTRL_WR_NONPOSTED);
    noc_wr(noc_cmd_offset(NOC_CAST_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_CAST_CMD_BUF, NOC_TARG_ADDR_HI), my_coord);
    noc_wr(noc_cmd_offset(NOC_CAST_CMD_BUF, NOC_RET_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_CAST_CMD_BUF, NOC_PACKET_TAG), NOC_ID_CAST << 10);
    noc_wr(noc_cmd_offset(NOC_CAST_CMD_BUF, NOC_CTRL), NOC_CTRL_MCAST_VC4);
    noc_wr(NOC_COUNTER_CLEAR, 0xFFFFu);

    // Initialize NoC1 write command buffer for Dual-NoC (NoC0 + NoC1) parallel slave gather into Tile 0!
    const uint32_t my_noc1 = PHYS_RD32(NOC1_BASE + NOC_ID_LOGICAL) & 0xFFFu;
    PHYS_WR32(NOC1_BASE + 0x100u, PHYS_RD32(NOC1_BASE + 0x100u) | (1u << 16));
    const uint32_t n1_wr = NOC1_BASE + NOC_WRITE_CMD_BUF * NOC_CMD_BUF_OFFSET;
    PHYS_WR32(n1_wr + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(n1_wr + NOC_TARG_ADDR_HI, my_noc1);
    PHYS_WR32(n1_wr + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(n1_wr + NOC_PACKET_TAG, 0u);
    PHYS_WR32(n1_wr + NOC_CTRL, NOC_CTRL_WR_NONPOSTED);
    PHYS_WR32(NOC1_BASE + NOC_COUNTER_CLEAR, 0xFFFFu);
    PHYS_WR32(BH_NOC1_COORD_ADDR, my_noc1);

    bh_reads_issued = noc_rd(NOC_RD_RESP_RECEIVED);
    init_tq1_tcm_lut();
    g_tcm_lut_owner = 2u;

    // Boot TRISC0, TRISC1, TRISC2 inside this Tensix tile as parallel L1 workers!
    for (uint32_t off = 0u; off < 0x80u; off += 4u) {
        PHYS_WR32(BH_TRISC_JOB_ADDR + off, 0u);
    }
    FENCE_L1();
    PHYS_WR32(0xFFB12228u, uint32_t(reinterpret_cast<uintptr_t>(&trisc0_entry)));
    PHYS_WR32(0xFFB1222Cu, uint32_t(reinterpret_cast<uintptr_t>(&trisc1_entry)));
    PHYS_WR32(0xFFB12230u, uint32_t(reinterpret_cast<uintptr_t>(&trisc2_entry)));
    PHYS_WR32(0xFFB12234u, 7u);
    cfg(185u, 0xEu); // Invalidate TRISC0/1/2 icache
    FENCE();
    PHYS_WR32(0xFFB121B0u, PHYS_RD32(0xFFB121B0u) & ~(7u << 12));
    BH_WAIT(PHYS_RD32(BH_TRISC_DONE_BASE + 0u) == BH_SENTINEL_READY, 0x04000000u, 0xBAD70000u);
    BH_WAIT(PHYS_RD32(BH_TRISC_DONE_BASE + 16u) == BH_SENTINEL_READY, 0x04000000u, 0xBAD70001u);
    BH_WAIT(PHYS_RD32(BH_TRISC_DONE_BASE + 32u) == BH_SENTINEL_READY, 0x04000000u, 0xBAD70002u);

    // Boot 5th core (NCRISC) as pure-L1 parallel worker with bounded safe fallback to 4-core if unresponsive.
    PHYS_WR32(0xFFB12238u, uint32_t(reinterpret_cast<uintptr_t>(&ncrisc_entry)));
    PHYS_WR32(0xFFB1223Cu, 1u);
    cfg(185u, 0x10u); // Invalidate NCRISC icache
    FENCE();
    PHYS_WR32(0xFFB121B0u, PHYS_RD32(0xFFB121B0u) & ~(1u << 18));
    uint32_t ncrisc_ok = 0u;
    for (uint32_t w = 0u; w < 0x00200000u; ++w) {
        if (PHYS_RD32(BH_TRISC_DONE_BASE + 48u) == BH_SENTINEL_READY) {
            ncrisc_ok = 1u;
            break;
        }
    }
    if (!ncrisc_ok) {
        PHYS_WR32(0xFFB121B0u, PHYS_RD32(0xFFB121B0u) | (1u << 18));
    }
    g_ncrisc_active = ncrisc_ok;
    PHYS_WR32(BH_NCRISC_STATUS_ADDR, ncrisc_ok);
    PHYS_WR32(BH_KSPLIT_SYNC0_ADDR, 0u);
    PHYS_WR32(BH_KSPLIT_SYNC1_ADDR, 0u);
    PHYS_WR32(BH_KSPLIT_SYNC2_ADDR, 0u);
    PHYS_WR32(BH_KSPLIT_ACK0_ADDR, 0u);
    PHYS_WR32(BH_KSPLIT_ACK1_ADDR, 0u);
    PHYS_WR32(BH_KSPLIT_ACK2_ADDR, 0u);
    PHYS_WR32(BH_STEAL_SYNC_ADDR, 0u);
    PHYS_WR32(BH_PF_HOST_ACK_ADDR, 0u);
    PHYS_WR32(BH_PF_SUB_SYNC_ADDR, 0u);
    PHYS_WR32(BH_STREAM_IN_RDY_ADDR, 0u);
    FENCE_L1();
}

static constexpr uint32_t BH_BCAST_GROUP = 10u;
static uint32_t g_moe_sync_seq = 0u;
static uint32_t g_ksplit_seq = 0u;
static uint32_t g_ks_sent_seq[2] = {0u, 0u};
static uint32_t g_steal_seq = 0u;
static uint32_t g_sfpu_swiglu_lim_bits = 0x41200000u; // matches hw_init() LReg 11/12 = +/-10.0f

// 120-tile 5-tile/3-strip K-split executor for TP=4 gate_up (1152x5120 -> 192 K-tiles/tile on ALL 120 tiles!).
// Roles (tile_idx % 5): 0=T0(S0[0..3072)), 1=T1(S0[3072..5120)+S1[0..1024)), 2=T2(S1[1024..4096)),
// 3=T3(S1[4096..5120)+S2[0..2048)), 4=T4(S2[2048..5120)). Returns true on owner tiles (0,2,4) with summed output in BH_OUTPUT_ADDR.
static inline bool pf_ksplit_5t3s_can_cache(const BhGsqRun *r) {
    const uint32_t fmt = r->format_flags & 0xFFu;
    if (fmt == BH_FMT_IQ3) return false;
    const uint32_t hw_fmt = (fmt == BH_FMT_TQ1_75) ? BH_FMT_BFP2 : fmt;
    return (192u * bh_tile_bytes(hw_fmt) + 64u) <= PF_W_CACHE_CAP;
}

[[gnu::noinline]] static void prefetch_ksplit_5t3s_to_l1(const BhGsqRun *r, uint32_t dram_delta,
                                                         uint32_t tile_idx, uint32_t l1_dst) {
    const uint32_t role = tile_idx % 5u;
    if (role == 1u || role == 3u) {
        BhGsqRun sA = *r;
        sA.strips = 1u;
        prefetch_run_to_l1(&sA, dram_delta, l1_dst);
        const uint32_t fmt = r->format_flags & 0xFFu;
        const uint32_t hw_fmt = (fmt == BH_FMT_TQ1_75) ? BH_FMT_BFP2 : fmt;
        const uint32_t sA_bytes = ((sA.k >> 4) * bh_tile_bytes(hw_fmt) + 63u) & ~63u;
        BhGsqRun sB = *r;
        sB.strips = 1u;
        sB.k = 3072u - r->k;
        sB.dram_addr = r->dram_addr + bh_strip_dram_stride(fmt, r->k);
        prefetch_run_to_l1(&sB, dram_delta, l1_dst + sA_bytes);
    } else {
        BhGsqRun s0 = *r;
        s0.strips = 1u;
        prefetch_run_to_l1(&s0, dram_delta, l1_dst);
    }
}

[[gnu::noinline]] static bool exec_ksplit_5t3s(const BhGsqRun *r, uint32_t dram_delta, uint32_t tile_idx,
                                               uint32_t batch_n, uint32_t in_l1, bool packed8,
                                               const uint8_t *tok_idx, uint32_t tmp_8row_addr,
                                               bool km_packed = false, uint32_t l1_w_base = 0u) {
    const uint32_t role = tile_idx % 5u;
    const uint32_t *coords = reinterpret_cast<const uint32_t *>(BH_TILE_COORDS_ADDR);
    constexpr uint32_t k_full = 5120u;
    const uint32_t ks_seq = ++g_ksplit_seq;
    const uint32_t partial_bytes = batch_n * 64u;
    const uint32_t p_stride = (batch_n <= 32u) ? 0x0800u : 0x1000u;
    const uint32_t p0_addr = BH_OUTPUT_ADDR + p_stride;
    const uint32_t p1_addr = BH_OUTPUT_ADDR + 2u * p_stride;
    const uint32_t eff_tmp8 = (batch_n <= 32u) ? tmp_8row_addr : (BH_OUTPUT_ADDR + 3u * p_stride);
    const uint32_t g8 = (batch_n + 7u) >> 3;

    auto run_slice = [&](const BhGsqRun &sub, uint32_t in_k_off, uint32_t sub_l1_w) {
        if (batch_n <= 1u) {
            const uint32_t tok0 = tok_idx ? uint32_t(tok_idx[0]) : 0u;
            matvec_mixed_run(&sub, dram_delta, true, in_l1 + tok0 * (k_full * 2u) + in_k_off * 2u);
        } else if (km_packed) {
            if (sub_l1_w != 0u && batch_n >= 9u) {
                matvec_mixed_run_km_packed_l1(&sub, sub_l1_w, batch_n, in_l1 + in_k_off * g8 * 16u);
            } else {
                matvec_mixed_run_km_packed(&sub, dram_delta, batch_n, in_l1 + in_k_off * g8 * 16u);
            }
        } else if (packed8) {
            matvec_mixed_run_packed8(&sub, dram_delta, batch_n, in_l1 + in_k_off * 16u, tok_idx, eff_tmp8, k_full);
        } else {
            matvec_mixed_run_batch(&sub, dram_delta, batch_n, in_l1 + in_k_off * 2u, tok_idx, k_full);
        }
    };

    if (role == 1u || role == 3u) {
        const uint32_t peer_prev = coords[tile_idx - 1u];
        const uint32_t peer_next = coords[tile_idx + 1u];
        const uint32_t prev_p_addr = (role == 1u) ? p0_addr : p1_addr;
        const uint32_t prev_s_addr = (role == 1u) ? BH_KSPLIT_SYNC0_ADDR : BH_KSPLIT_SYNC1_ADDR;

        // Slice A -> peer_prev (T0 for role 1, T2 slot 1 for role 3)
        BhGsqRun sA = *r;
        sA.strips = 1u;
        run_slice(sA, r->input_offset, l1_w_base);
        if (g_ks_sent_seq[0] != 0u) {
            BH_WAIT(PHYS_RD32(BH_KSPLIT_ACK0_ADDR) == g_ks_sent_seq[0], 0x10000000u, 0xBADB0001u);
        }
        noc_write_bulk(peer_prev, prev_p_addr, BH_OUTPUT_ADDR, partial_bytes);
        noc_wait_writes();
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 0u, ks_seq);
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 4u, 0u);
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 8u, 0u);
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 12u, 0u);
        FENCE_L1();
        noc_write_async(peer_prev, prev_s_addr, BH_KSPLIT_TX_ADDR, 16u);
        noc_wait_writes();
        g_ks_sent_seq[0] = ks_seq;

        // Slice B -> peer_next (T2 slot 0 for role 1, T4 slot 0 for role 3; always starts at k_off = 0!)
        const uint32_t fmt = r->format_flags & 0xFFu;
        const uint32_t hw_fmt = (fmt == BH_FMT_TQ1_75) ? BH_FMT_BFP2 : fmt;
        const uint32_t sA_bytes = ((r->k >> 4) * bh_tile_bytes(hw_fmt) + 63u) & ~63u;
        BhGsqRun sB = *r;
        sB.strips = 1u;
        sB.k = 3072u - r->k;
        sB.dram_addr = r->dram_addr + bh_strip_dram_stride(fmt, r->k);
        run_slice(sB, 0u, l1_w_base ? (l1_w_base + sA_bytes) : 0u);
        if (g_ks_sent_seq[1] != 0u) {
            BH_WAIT(PHYS_RD32(BH_KSPLIT_ACK1_ADDR) == g_ks_sent_seq[1], 0x10000000u, 0xBADB0002u);
        }
        noc_write_bulk(peer_next, p0_addr, BH_OUTPUT_ADDR, partial_bytes);
        noc_wait_writes();
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 0u, ks_seq);
        FENCE_L1();
        noc_write_async(peer_next, BH_KSPLIT_SYNC0_ADDR, BH_KSPLIT_TX_ADDR, 16u);
        noc_wait_writes();
        g_ks_sent_seq[1] = ks_seq;
        return false;
    }

    // Owner tiles (role 0=T0, 2=T2, 4=T4): compute 3072-col slice, sum 1 or 2 peer partials, ack helpers!
    BhGsqRun s0 = *r;
    s0.strips = 1u;
    run_slice(s0, r->input_offset, l1_w_base);

    float *__restrict__ out_f = reinterpret_cast<float *>(BH_OUTPUT_ADDR);
    const uint32_t n_floats = batch_n * 16u;
    PHYS_WR32(BH_KSPLIT_TX_ADDR + 0u, ks_seq);
    PHYS_WR32(BH_KSPLIT_TX_ADDR + 4u, 0u);
    PHYS_WR32(BH_KSPLIT_TX_ADDR + 8u, 0u);
    PHYS_WR32(BH_KSPLIT_TX_ADDR + 12u, 0u);
    if (role == 0u) {
        BH_WAIT(PHYS_RD32(BH_KSPLIT_SYNC0_ADDR) == ks_seq, 0x10000000u, 0xBADB0010u);
        FENCE();
        const float *__restrict__ p0 = reinterpret_cast<const float *>(p0_addr);
        for (uint32_t i = 0u; i < n_floats; i += 4u) {
            const float a0 = out_f[i + 0u], a1 = out_f[i + 1u], a2 = out_f[i + 2u], a3 = out_f[i + 3u];
            const float b0 = p0[i + 0u],    b1 = p0[i + 1u],    b2 = p0[i + 2u],    b3 = p0[i + 3u];
            out_f[i + 0u] = a0 + b0; out_f[i + 1u] = a1 + b1;
            out_f[i + 2u] = a2 + b2; out_f[i + 3u] = a3 + b3;
        }
        FENCE_L1();
        noc_write_async(coords[tile_idx + 1u], BH_KSPLIT_ACK0_ADDR, BH_KSPLIT_TX_ADDR, 16u);
        noc_wait_writes();
    } else if (role == 2u) {
        BH_WAIT(PHYS_RD32(BH_KSPLIT_SYNC0_ADDR) == ks_seq, 0x10000000u, 0xBADB0011u);
        BH_WAIT(PHYS_RD32(BH_KSPLIT_SYNC1_ADDR) == ks_seq, 0x10000000u, 0xBADB0012u);
        FENCE();
        const float *__restrict__ p0 = reinterpret_cast<const float *>(p0_addr);
        const float *__restrict__ p1 = reinterpret_cast<const float *>(p1_addr);
        for (uint32_t i = 0u; i < n_floats; i += 4u) {
            const float a0 = out_f[i + 0u], a1 = out_f[i + 1u], a2 = out_f[i + 2u], a3 = out_f[i + 3u];
            const float b0 = p0[i + 0u],    b1 = p0[i + 1u],    b2 = p0[i + 2u],    b3 = p0[i + 3u];
            const float c0 = p1[i + 0u],    c1 = p1[i + 1u],    c2 = p1[i + 2u],    c3 = p1[i + 3u];
            out_f[i + 0u] = (a0 + b0) + c0; out_f[i + 1u] = (a1 + b1) + c1;
            out_f[i + 2u] = (a2 + b2) + c2; out_f[i + 3u] = (a3 + b3) + c3;
        }
        FENCE_L1();
        noc_write_async(coords[tile_idx - 1u], BH_KSPLIT_ACK1_ADDR, BH_KSPLIT_TX_ADDR, 16u);
        noc_write_async(coords[tile_idx + 1u], BH_KSPLIT_ACK0_ADDR, BH_KSPLIT_TX_ADDR, 16u);
        noc_wait_writes();
    } else {
        BH_WAIT(PHYS_RD32(BH_KSPLIT_SYNC0_ADDR) == ks_seq, 0x10000000u, 0xBADB0013u);
        FENCE();
        const float *__restrict__ p0 = reinterpret_cast<const float *>(p0_addr);
        for (uint32_t i = 0u; i < n_floats; i += 4u) {
            const float a0 = out_f[i + 0u], a1 = out_f[i + 1u], a2 = out_f[i + 2u], a3 = out_f[i + 3u];
            const float b0 = p0[i + 0u],    b1 = p0[i + 1u],    b2 = p0[i + 2u],    b3 = p0[i + 3u];
            out_f[i + 0u] = a0 + b0; out_f[i + 1u] = a1 + b1;
            out_f[i + 2u] = a2 + b2; out_f[i + 3u] = a3 + b3;
        }
        FENCE_L1();
        noc_write_async(coords[tile_idx - 1u], BH_KSPLIT_ACK1_ADDR, BH_KSPLIT_TX_ADDR, 16u);
        noc_wait_writes();
    }
    return true;
}

// Helper to gather a tile's local output buffer [b][strips*16] (FP32 or BF16) into Tile 0's gather_base.
static void gather_tile_output(uint32_t tile_idx, uint32_t src_addr, uint32_t strips, uint32_t out_row_off,
                               uint32_t batch_n, bool out_bf16, uint32_t gather_base, uint32_t out_stride_bytes,
                               uint32_t g_noc, uint32_t g_coord) {
    if (strips == 0u) return;
    if (out_bf16) {
        const uint32_t tile_bytes = strips * 32u;
        const uint32_t words = strips * 8u;
        if (tile_idx == 0u) {
            for (uint32_t b = 0u; b < batch_n; ++b) {
                const uint32_t *__restrict__ src = reinterpret_cast<const uint32_t *>(src_addr + b * tile_bytes);
                uint32_t *__restrict__ dst =
                    reinterpret_cast<uint32_t *>(gather_base + b * out_stride_bytes + out_row_off * 2u);
                for (uint32_t i = 0u; i < words; ++i) dst[i] = src[i];
            }
        } else {
            for (uint32_t b = 0u; b < batch_n; ++b) {
                noc_write_bulk_on(g_noc, g_coord, gather_base + b * out_stride_bytes + out_row_off * 2u,
                                  src_addr + b * tile_bytes, tile_bytes);
            }
            noc_wait_writes_on(g_noc);
        }
    } else {
        const uint32_t tile_bytes = strips * 64u;
        const uint32_t words = strips * 16u;
        if (tile_idx == 0u) {
            for (uint32_t b = 0u; b < batch_n; ++b) {
                const uint32_t *__restrict__ src = reinterpret_cast<const uint32_t *>(src_addr + b * tile_bytes);
                uint32_t *__restrict__ dst =
                    reinterpret_cast<uint32_t *>(gather_base + b * out_stride_bytes + out_row_off * 4u);
                for (uint32_t i = 0u; i < words; ++i) dst[i] = src[i];
            }
        } else {
            for (uint32_t b = 0u; b < batch_n; ++b) {
                noc_write_bulk_on(g_noc, g_coord, gather_base + b * out_stride_bytes + out_row_off * 4u,
                                  src_addr + b * tile_bytes, tile_bytes);
            }
            noc_wait_writes_on(g_noc);
        }
    }
}

// M8 Generalized Dense K-Split Executor (BH_RUN_FLAG_KSPLIT_GEN):
// Handles: (1) P-way small-N K-split (wq_a+wkv 4T1S, gate_w 4T1S, 3T1S, 2T1S),
//          (2) Fractional 2-slice K-split across all 120 tiles (wo_a 15T8S, wo_b 3T2S, ffn_down 3T2S),
//          (3) Multi-wave base_strips > 0 + tail K-split (wq_b 4+3T1S, K-sharded wo_b/mtp 2+3T2S)!
// Strictly acyclic 2-phase protocol (all helper sends BEFORE owner waits -> 100% deadlock-free!).
[[gnu::noinline]] static void exec_ksplit_gen(const BhGsqRun *r, uint32_t dram_delta, uint32_t tile_idx,
                                              uint32_t batch_n, uint32_t in_l1, bool packed8, bool km_packed,
                                              bool out_bf16, uint32_t gather_base, uint32_t out_stride_bytes,
                                              uint32_t g_noc, uint32_t g_coord) {
    const uint32_t *coords = reinterpret_cast<const uint32_t *>(BH_TILE_COORDS_ADDR);
    const uint32_t fmt = r->format_flags & 0xFFu;
    const uint32_t phases_raw = (r->format_flags >> 8) & 3u;
    const uint32_t phases = phases_raw ? phases_raw : 1u;
    const uint32_t base_strips = (r->format_flags & BH_RUN_BASE_STRIPS_MASK) >> BH_RUN_BASE_STRIPS_SHIFT;
    const uint32_t k_full = r->input_offset >> 16;
    const uint32_t in_offA = r->input_offset & 0xFFFFu;
    const uint32_t kA = r->k & 0xFFFFu;
    const uint32_t kB = r->k >> 16;
    const uint32_t peerA = r->strips & 0xFFu;
    const uint32_t peerB = (r->strips >> 8) & 0xFFu;
    const uint32_t peerA_slot = (r->strips >> 16) & 3u;
    const uint32_t peerB_slot = (r->strips >> 18) & 3u;
    const uint32_t num_recv = (r->strips >> 20) & 3u;
    const uint32_t g8 = (batch_n + 7u) >> 3;

    // Zero-DMA-bloat on-chip 5-core pack8 for B = 2..8 into free BH_IQ3_UNPACK_ADDR (128 KiB = 2 x 64 KiB)
    constexpr uint32_t kOnChipP8MaxBytes = 2u * BH_IQ3_UNPACK_BYTES;
    static_assert(BH_IQ3_UNPACK_ADDR + kOnChipP8MaxBytes <= BH_OUTPUT_ADDR,
                  "On-chip pack8 scratch must fit before BH_OUTPUT_ADDR");
    uint32_t eff_in = in_l1;
    bool eff_p8 = packed8;
    bool slice_local_p8 = false;
    if (batch_n >= 2u && batch_n <= 8u && !packed8 && !km_packed &&
        fmt != BH_FMT_IQ3 && fmt != BH_FMT_TQ1_75) {
        if (base_strips > 0u && k_full * 16u <= kOnChipP8MaxBytes) {
            pack8_bf16_sync(in_l1, BH_IQ3_UNPACK_ADDR, k_full >> 4, batch_n, k_full * 2u, nullptr);
            eff_in = BH_IQ3_UNPACK_ADDR;
            eff_p8 = true;
        } else if (base_strips == 0u && (kA + kB) > 0u && (kA + kB) * 16u <= kOnChipP8MaxBytes) {
            if (kA > 0u) {
                pack8_bf16_sync(in_l1 + in_offA * 2u, BH_IQ3_UNPACK_ADDR, kA >> 4, batch_n, k_full * 2u, nullptr);
            }
            if (kB > 0u) {
                pack8_bf16_sync(in_l1, BH_IQ3_UNPACK_ADDR + kA * 16u, kB >> 4, batch_n, k_full * 2u, nullptr);
            }
            eff_p8 = true;
            slice_local_p8 = true;
        }
    }

    // Part 1: Full balanced base_strips across all 120 tiles (gathered immediately before tail K-split!)
    if (base_strips > 0u) {
        BhGsqRun br{};
        br.dram_addr = r->dram_addr;
        br.dram_coord = r->dram_coord;
        br.k = k_full;
        br.strips = base_strips;
        br.format_flags = fmt | (phases << 8);
        br.input_offset = 0u;
        br.output_offset = tile_idx * base_strips * 16u;
        uint32_t gather_src = BH_OUTPUT_ADDR;
        if (batch_n <= 1u) {
            matvec_mixed_run(&br, dram_delta, true, eff_in);
            if (out_bf16) {
                convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, base_strips * 16u);
                gather_src = BH_STAGE_ADDR;
            }
        } else if (km_packed) {
            matvec_mixed_run_km_packed(&br, dram_delta, batch_n, eff_in, true);
            if (base_strips > 1u || out_bf16) {
                transpose_sb_to_bs_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, base_strips, batch_n, out_bf16);
                gather_src = BH_STAGE_ADDR;
            }
        } else if (eff_p8) {
            const bool use_sm = (batch_n <= 32u);
            matvec_mixed_run_packed8(&br, dram_delta, batch_n, eff_in, nullptr,
                                     BH_OUTPUT_ADDR + BH_OUTPUT_BYTES - 512u, 0u, use_sm);
            if (use_sm && (base_strips > 1u || out_bf16)) {
                transpose_sb_to_bs_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, base_strips, batch_n, out_bf16);
                gather_src = BH_STAGE_ADDR;
            } else if (out_bf16) {
                convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, base_strips * 16u * batch_n);
                gather_src = BH_STAGE_ADDR;
            }
        } else {
            matvec_mixed_run_batch(&br, dram_delta, batch_n, eff_in);
            if (out_bf16) {
                convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, base_strips * 16u * batch_n);
                gather_src = BH_STAGE_ADDR;
            }
        }
        gather_tile_output(tile_idx, gather_src, base_strips, br.output_offset, batch_n, out_bf16,
                           gather_base, out_stride_bytes, g_noc, g_coord);
    }

    // Part 2: Tail K-split (rem strips across 120 tiles)
    const uint32_t ks_seq = ++g_ksplit_seq;
    if (kA == 0u && kB == 0u) {
        return;
    }
    const uint32_t tail_dram_base = r->dram_addr + base_strips * bh_strip_dram_stride(fmt, k_full);
    const uint32_t partial_bytes = batch_n * 64u;
    const uint32_t p_stride = (batch_n <= 32u) ? 0x0800u : 0x1000u;
    // Place peer partial slots at the TOP of BH_OUTPUT_ADDR (disjoint from Part 1 base_strips*batch_n*64 <= 24 KiB!)
    const uint32_t p_top = BH_OUTPUT_ADDR + BH_OUTPUT_BYTES - 4u * p_stride;
    const uint32_t p_addrs[3] = {
        p_top,
        p_top + p_stride,
        p_top + 2u * p_stride,
    };
    const uint32_t sync_addrs[3] = {BH_KSPLIT_SYNC0_ADDR, BH_KSPLIT_SYNC1_ADDR, BH_KSPLIT_SYNC2_ADDR};
    const uint32_t eff_tmp8 = p_top + 3u * p_stride;

    auto run_slice = [&](uint32_t d_addr, uint32_t k_s, uint32_t in_k_off, uint32_t local_p8_base) {
        BhGsqRun sub{};
        sub.dram_addr = d_addr;
        sub.dram_coord = r->dram_coord;
        sub.k = k_s;
        sub.strips = 1u;
        sub.format_flags = fmt | (phases << 8);
        if (batch_n <= 1u) {
            matvec_mixed_run(&sub, dram_delta, true, eff_in + in_k_off * 2u);
        } else if (km_packed) {
            matvec_mixed_run_km_packed(&sub, dram_delta, batch_n, eff_in + in_k_off * g8 * 16u, true);
        } else if (eff_p8) {
            if (local_p8_base != 0u) {
                matvec_mixed_run_packed8(&sub, dram_delta, batch_n, local_p8_base, nullptr, eff_tmp8, k_s, true);
            } else {
                matvec_mixed_run_packed8(&sub, dram_delta, batch_n, eff_in + in_k_off * 16u, nullptr, eff_tmp8, k_full, true);
            }
        } else {
            matvec_mixed_run_batch(&sub, dram_delta, batch_n, eff_in + in_k_off * 2u, nullptr, k_full);
        }
    };

    const uint32_t dram_B = tail_dram_base + bh_strip_dram_stride(fmt, kA);
    const uint32_t lp8_A = slice_local_p8 ? BH_IQ3_UNPACK_ADDR : 0u;
    const uint32_t lp8_B = slice_local_p8 ? (BH_IQ3_UNPACK_ADDR + kA * 16u) : 0u;

    // Phase 2a: Execute & send ALL helper slices FIRST (guarantees acyclic peer sync!)
    if (kA > 0u && peerA != 0xFFu) {
        run_slice(tail_dram_base, kA, in_offA, lp8_A);
        if (g_ks_sent_seq[0] != 0u) {
            BH_WAIT(PHYS_RD32(BH_KSPLIT_ACK0_ADDR) == g_ks_sent_seq[0], 0x10000000u, 0xBADB0101u);
        }
        const uint32_t dst_c = coords[peerA];
        noc_write_bulk(dst_c, p_addrs[peerA_slot], BH_OUTPUT_ADDR, partial_bytes);
        noc_wait_writes();
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 0u, ks_seq);
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 4u, 0u);
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 8u, 0u);
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 12u, 0u);
        FENCE_L1();
        noc_write_async(dst_c, sync_addrs[peerA_slot], BH_KSPLIT_TX_ADDR, 16u);
        noc_wait_writes();
        g_ks_sent_seq[0] = ks_seq;
    }
    if (kB > 0u && peerB != 0xFFu) {
        run_slice(dram_B, kB, 0u, lp8_B);
        if (g_ks_sent_seq[1] != 0u) {
            BH_WAIT(PHYS_RD32(BH_KSPLIT_ACK1_ADDR) == g_ks_sent_seq[1], 0x10000000u, 0xBADB0102u);
        }
        const uint32_t dst_c = coords[peerB];
        noc_write_bulk(dst_c, p_addrs[peerB_slot], BH_OUTPUT_ADDR, partial_bytes);
        noc_wait_writes();
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 0u, ks_seq);
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 4u, 0u);
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 8u, 0u);
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 12u, 0u);
        FENCE_L1();
        noc_write_async(dst_c, sync_addrs[peerB_slot], BH_KSPLIT_TX_ADDR, 16u);
        noc_wait_writes();
        g_ks_sent_seq[1] = ks_seq;
    }

    // Phase 2b: Execute owned tail slice, sum peer partials, ACK senders, gather tail strip!
    const bool own_A = (kA > 0u && peerA == 0xFFu);
    const bool own_B = (kB > 0u && peerB == 0xFFu);
    if (own_A || own_B) {
        if (own_A) run_slice(tail_dram_base, kA, in_offA, lp8_A);
        else       run_slice(dram_B, kB, 0u, lp8_B);

        if (num_recv > 0u) {
            for (uint32_t j = 0u; j < num_recv; ++j) {
                BH_WAIT(PHYS_RD32(sync_addrs[j]) == ks_seq, 0x10000000u, 0xBADB0110u | j);
            }
            FENCE();
            float *__restrict__ out_f = reinterpret_cast<float *>(BH_OUTPUT_ADDR);
            const uint32_t n_floats = batch_n * 16u;
            for (uint32_t j = 0u; j < num_recv; ++j) {
                const float *__restrict__ pj = reinterpret_cast<const float *>(p_addrs[j]);
                for (uint32_t i = 0u; i < n_floats; i += 4u) {
                    const float a0 = out_f[i + 0u], a1 = out_f[i + 1u], a2 = out_f[i + 2u], a3 = out_f[i + 3u];
                    const float b0 = pj[i + 0u],    b1 = pj[i + 1u],    b2 = pj[i + 2u],    b3 = pj[i + 3u];
                    out_f[i + 0u] = a0 + b0; out_f[i + 1u] = a1 + b1;
                    out_f[i + 2u] = a2 + b2; out_f[i + 3u] = a3 + b3;
                }
            }
            FENCE_L1();
            PHYS_WR32(BH_KSPLIT_TX_ADDR + 0u, ks_seq);
            PHYS_WR32(BH_KSPLIT_TX_ADDR + 4u, 0u);
            PHYS_WR32(BH_KSPLIT_TX_ADDR + 8u, 0u);
            PHYS_WR32(BH_KSPLIT_TX_ADDR + 12u, 0u);
            FENCE_L1();
            const uint32_t ack_mask = (r->reserved >> 24) & 7u;
            for (uint32_t j = 0u; j < num_recv; ++j) {
                const uint32_t src_t = (r->reserved >> (j * 8u)) & 0xFFu;
                const uint32_t ack_addr = (ack_mask & (1u << j)) ? BH_KSPLIT_ACK1_ADDR : BH_KSPLIT_ACK0_ADDR;
                noc_write_async(coords[src_t], ack_addr, BH_KSPLIT_TX_ADDR, 16u);
            }
            noc_wait_writes();
        }

        uint32_t gather_src = BH_OUTPUT_ADDR;
        if (out_bf16) {
            convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, 16u * batch_n);
            gather_src = BH_STAGE_ADDR;
        }
        gather_tile_output(tile_idx, gather_src, 1u, r->output_offset, batch_n, out_bf16,
                           gather_base, out_stride_bytes, g_noc, g_coord);
    }
}

// Silicon-verified Blackhole hardware SFPU MoE activation core (call sfpu_swiglu_restore_mvmul_state() once after batch!).
// act_mode: 0 = SwiGLU (optional clamp), 1 = SITU (Inkling-2-Mini), 2 = Squared-ReLU clamp16 (NemoChonk, single-matrix up!).
[[gnu::noinline]] static void sfpu_swiglu_vec_bf16_core(uint32_t gate_l1, uint32_t up_l1, uint32_t out_bf16_l1,
                                                        uint32_t count, uint32_t swiglu_lim_bits,
                                                        uint32_t act_mode = 0u) {
    if (act_mode == 0u && swiglu_lim_bits != 0u && swiglu_lim_bits != g_sfpu_swiglu_lim_bits) {
        const uint32_t pos_b = swiglu_lim_bits & 0x7FFFFFFFu;
        const uint32_t neg_b = pos_b | 0x80000000u;
        wait_tensix(WAIT_SFPU);
        tensix_instruction(TT_OP_SFPLOADI(0u, 8u, pos_b >> 16));
        tensix_instruction(TT_OP_SFPLOADI(0u, 10u, pos_b & 0xFFFFu));
        TTI_SFPCONFIG(0u, 11u, 0u);
        tensix_instruction(TT_OP_SFPLOADI(0u, 8u, neg_b >> 16));
        tensix_instruction(TT_OP_SFPLOADI(0u, 10u, neg_b & 0xFFFFu));
        TTI_SFPCONFIG(0u, 12u, 0u);
        g_sfpu_swiglu_lim_bits = pos_b;
    }
    for (uint32_t off = 0u; off < count; off += 1024u) {
        const uint32_t rem_elems = count - off;
        const uint32_t chunk_elems = rem_elems < 1024u ? rem_elems : 1024u;
        const uint32_t chunk_rows = chunk_elems >> 4; // multiple of 4 (<= 64)

        math_pack_config(uint32_t(DataFormat::BF16), uint32_t(DataFormat::BF16), uint32_t(DataFormat::FP32), true);
        pack_config(true, true, false);
        unpack0_config(uint32_t(DataFormat::FP32), 64u, 1u, 0u, false, true);
        unpack0_destination(64u);

        // Unpack gate (or single up for RELU2) FP32 -> Dst rows [0, chunk_rows)
        TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
        set_base_cfg(L1Base::Unpack0, gate_l1 + off * 4u);
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, chunk_elems - 1u));
        TTI_SETADC(1u, 0u, 2u, 0u);
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 0u));
        TTI(unpacr({}));
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);

        // Unpack up FP32 -> Dst rows [64, 64 + chunk_rows) (not needed for single-matrix RELU2)
        if (act_mode != 2u) {
            wait_tensix(WAIT_UNPACK0);
            TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
            set_base_cfg(L1Base::Unpack0, up_l1 + off * 4u);
            tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, chunk_elems - 1u));
            TTI_SETADC(1u, 0u, 2u, 0u);
            tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 64u * 4u));
            TTI(unpacr({}));
            TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        }

        // Execute hardware SFPU activation into Dst rows [0, chunk_rows), 4 rows (64 floats) per body
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        if (act_mode == 1u) {
            for (uint32_t row = 0u; row < chunk_rows; row += 4u) {
                sfpu_situ_body();
            }
        } else if (act_mode == 2u) {
            for (uint32_t row = 0u; row < chunk_rows; row += 4u) {
                sfpu_relu2_clamp16_body();
            }
        } else if (swiglu_lim_bits != 0u) {
            for (uint32_t row = 0u; row < chunk_rows; row += 4u) {
                sfpu_swiglu_clamped_body();
            }
        } else {
            for (uint32_t row = 0u; row < chunk_rows; row += 4u) {
                sfpu_swiglu_body();
            }
        }
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);

        // Pack Dst rows [0, chunk_rows) to L1 as contiguous BF16 (hardware FP32->BF16 rounding)
        wait_tensix(WAIT_UNPACK0 | WAIT_SFPU);
        math_pack_config(uint32_t(DataFormat::BF16), uint32_t(DataFormat::BF16), uint32_t(DataFormat::BF16), true);
        pack_config(true, false, false);
        pack_source_y_stride(32u);
        set_base_cfg(L1Base::Pack, out_bf16_l1 + off * 2u);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, 0u));
        for (uint32_t rem = chunk_rows; rem > 4u; rem -= 4u) {
            TTI(pacr({.addr_mod = 1u}));
        }
        TTI(pacr({.addr_mod = 2u, .rows = 15u, .last = true}));
        wait_tensix(WAIT_PACK);
        TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
    }
}

[[gnu::noinline]] static void sfpu_swiglu_restore_mvmul_state() {
    // Restore clean Tensix state for subsequent MVMUL/PACK runs (mask 10u = Y-only keeps ch1_x bounds intact!)
    pack_source_y_stride(64u);
    pack_config(true, true, false);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETADCXX(2u, 63u, 0u);
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    FENCE_L1();
}

[[gnu::noinline]] static void tree_bcast_master(uint32_t n_tiles, uint32_t addr0, uint32_t bytes0, uint32_t addr1, uint32_t bytes1,
                                                uint32_t trig_dst_addr, uint32_t trig_src_addr) {
    // Hardware 2D NoC0 multicast fast path (10x-15x faster than 20-copy unicast tree; strictly FIFO on static VC4!)
    if (PHYS_RD32(BH_MCAST_COUNT_ADDR) > 0u) {
        if (bytes0 > 0u) {
            noc_mcast_all(addr0, addr0, bytes0);
        }
        if (bytes1 > 0u) {
            noc_mcast_all(addr1, addr1, bytes1);
        }
        noc_mcast_all(trig_src_addr, trig_dst_addr, 16u);
        noc_mcast_wait_sent();
        return;
    }

    const uint32_t *coords = reinterpret_cast<const uint32_t *>(BH_TILE_COORDS_ADDR);
    // Level 1: Tile 0 -> group leaders (10, 20, ..., 110)
    for (uint32_t L = BH_BCAST_GROUP; L < n_tiles; L += BH_BCAST_GROUP) {
        if (bytes0 > 0u) {
            noc_write_bulk(coords[L], addr0, addr0, bytes0);
        }
        if (bytes1 > 0u) {
            noc_write_bulk(coords[L], addr1, addr1, bytes1);
        }
    }
    noc_wait_writes();
    for (uint32_t L = BH_BCAST_GROUP; L < n_tiles; L += BH_BCAST_GROUP) {
        noc_write_async(coords[L], trig_dst_addr, trig_src_addr, 16u);
    }
    // Level 2: Tile 0 -> own group peers (1..9)
    const uint32_t g0_end = (BH_BCAST_GROUP < n_tiles) ? BH_BCAST_GROUP : n_tiles;
    for (uint32_t p = 1u; p < g0_end; ++p) {
        if (bytes0 > 0u) {
            noc_write_bulk(coords[p], addr0, addr0, bytes0);
        }
        if (bytes1 > 0u) {
            noc_write_bulk(coords[p], addr1, addr1, bytes1);
        }
    }
    noc_wait_writes();
    for (uint32_t p = 1u; p < g0_end; ++p) {
        noc_write_async(coords[p], trig_dst_addr, trig_src_addr, 16u);
    }
    noc_wait_writes();
}

[[gnu::noinline]] static void tree_bcast_leader(uint32_t tile_idx, uint32_t n_tiles, uint32_t addr0, uint32_t bytes0,
                                                uint32_t addr1, uint32_t bytes1, uint32_t trig_dst_addr, uint32_t trig_src_addr) {
    if (PHYS_RD32(BH_MCAST_COUNT_ADDR) > 0u) {
        return; // Tile 0 already delivered directly via hardware 2D multicast
    }
    const uint32_t *coords = reinterpret_cast<const uint32_t *>(BH_TILE_COORDS_ADDR);
    const uint32_t g_end = (tile_idx + BH_BCAST_GROUP < n_tiles) ? (tile_idx + BH_BCAST_GROUP) : n_tiles;
    for (uint32_t p = tile_idx + 1u; p < g_end; ++p) {
        if (bytes0 > 0u) {
            noc_write_bulk(coords[p], addr0, addr0, bytes0);
        }
        if (bytes1 > 0u) {
            noc_write_bulk(coords[p], addr1, addr1, bytes1);
        }
    }
    noc_wait_writes();
    for (uint32_t p = tile_idx + 1u; p < g_end; ++p) {
        noc_write_async(coords[p], trig_dst_addr, trig_src_addr, 16u);
    }
    noc_wait_writes();
}

[[gnu::noinline]] static void moe_accum_down_local(uint32_t tile_rows, uint32_t n_tok, const uint8_t *tok_idx,
                                                   const float *weights) {
    FENCE();
    float *acc_base = reinterpret_cast<float *>(BH_MOE_ACC_ADDR);
    const float *dn_base = reinterpret_cast<const float *>(BH_OUTPUT_ADDR);
    for (uint32_t b = 0u; b < n_tok; ++b) {
        const uint32_t tok = uint32_t(tok_idx[b]);
        const float w = weights[b];
        float *acc = acc_base + tok * tile_rows;
        const float *dn = dn_base + b * tile_rows;
        for (uint32_t j = 0u; j < tile_rows; ++j) {
            acc[j] = acc[j] + w * dn[j];
        }
    }
    FENCE_L1();
}

static inline void moe_accum_down_strip(uint32_t acc_base_addr, uint32_t acc_stride_f, uint32_t strip_slot,
                                        uint32_t n_tok, const uint8_t *tok_idx, const float *weights) {
    FENCE();
    float *__restrict__ acc_base = reinterpret_cast<float *>(acc_base_addr);
    const float *__restrict__ dn_base = reinterpret_cast<const float *>(BH_OUTPUT_ADDR);
    for (uint32_t b = 0u; b < n_tok; ++b) {
        const uint32_t tok = uint32_t(tok_idx[b]);
        const float w = weights[b];
        float *__restrict__ acc = acc_base + tok * acc_stride_f + strip_slot * 16u;
        const float *__restrict__ dn = dn_base + b * 16u;
        for (uint32_t j = 0u; j < 16u; j += 4u) {
            const float a0 = acc[j + 0u], a1 = acc[j + 1u], a2 = acc[j + 2u], a3 = acc[j + 3u];
            const float s0 = dn[j + 0u],  s1 = dn[j + 1u],  s2 = dn[j + 2u],  s3 = dn[j + 3u];
            acc[j + 0u] = a0 + w * s0;
            acc[j + 1u] = a1 + w * s1;
            acc[j + 2u] = a2 + w * s2;
            acc[j + 3u] = a3 + w * s3;
        }
    }
    FENCE_L1();
}

// M7a: Continuous cross-expert triple-buffered K-split gate_up wave executor for contiguous K-split range [k0, k1).
// Eliminates all cold DRAM primes & cold TQ1_75 unpacks across experts AND across sA->sB on T1/T3,
// hoists Tensix config across format groups, and hides peer sync/sum/ack + Tile 0 gather behind next-chunk DRAM+TQ1!
[[gnu::noinline, gnu::aligned(64)]] static void exec_moe_gu_wave(const BhMoeExpertEntry *entries, uint32_t k0, uint32_t k1,
                                               uint32_t tile_idx, bool use_xpack, uint32_t g_noc, uint32_t g_coord,
                                               uint32_t gu_off_init, bool dist_swi = false) {
    if (k0 >= k1) return;
    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const uint32_t *coords = reinterpret_cast<const uint32_t *>(BH_TILE_COORDS_ADDR);
    const uint32_t role = tile_idx % 5u;
    const bool is_owner = (role == 0u || role == 2u || role == 4u);
    const uint32_t total_steps = (k1 - k0) * 2u;
    const uint32_t ks_seq_base = g_ksplit_seq;
    g_ksplit_seq += (k1 - k0);

    struct GuChunk {
        uint32_t e, c, dram_coord, dram_addr, bytes, ck_tiles, fmt, hw_fmt, phases, in_k_off;
        bool is_tq1, is_first, is_last;
    };
    auto get_chunk = [&](uint32_t step) -> GuChunk {
        GuChunk q{};
        q.e = k0 + (step >> 1);
        q.c = step & 1u;
        const BhMoeExpertEntry *ent = &entries[q.e];
        const BhGsqRun *r = &run_tbl[ent->run_gu];
        q.fmt = r->format_flags & 0xFFu;
        const uint32_t pr = (r->format_flags >> 8) & 3u;
        q.phases = pr ? pr : 1u;
        q.is_tq1 = (q.fmt == BH_FMT_TQ1_75);
        q.hw_fmt = q.is_tq1 ? BH_FMT_BFP2 : q.fmt;
        q.dram_coord = r->dram_coord;
        const uint32_t base = r->dram_addr + ent->dram_delta_gu;
        if (is_owner) {
            q.ck_tiles = (q.c == 0u) ? 128u : 64u;
            q.dram_addr = (q.c == 0u) ? base : (base + 128u * bh_tile_bytes(q.fmt));
            q.in_k_off = r->input_offset + ((q.c == 0u) ? 0u : 2048u);
            q.is_first = (q.c == 0u);
            q.is_last = (q.c == 1u);
        } else if (role == 1u) {
            q.ck_tiles = (q.c == 0u) ? 128u : 64u;
            q.dram_addr = (q.c == 0u) ? base : (base + bh_strip_dram_stride(q.fmt, 2048u));
            q.in_k_off = (q.c == 0u) ? r->input_offset : 0u;
            q.is_first = true;
            q.is_last = true;
        } else {
            q.ck_tiles = (q.c == 0u) ? 64u : 128u;
            q.dram_addr = (q.c == 0u) ? base : (base + bh_strip_dram_stride(q.fmt, 1024u));
            q.in_k_off = (q.c == 0u) ? r->input_offset : 0u;
            q.is_first = true;
            q.is_last = true;
        }
        q.bytes = q.ck_tiles * bh_tile_bytes(q.fmt);
        return q;
    };

    if (g_tcm_lut_owner != 2u) {
        init_tq1_tcm_lut();
        g_tcm_lut_owner = 2u;
    }

    // Prime first 2 chunks into triple-buffered BH_STAGE_ADDR[0..2] using NoC read IDs 2/3
    // (disjoint from noc_write ID 0 so K-split peer noc_wait_writes() NEVER stalls on in-flight DRAM prefetches!)
    GuChunk q0 = get_chunk(0u);
    read_strip(q0.dram_coord, q0.dram_addr, q0.bytes, BH_STAGE_ADDR + 0u * BH_STAGE_BYTES, 2u);
    if (total_steps > 1u) {
        GuChunk q1 = get_chunk(1u);
        read_strip(q1.dram_coord, q1.dram_addr, q1.bytes, BH_STAGE_ADDR + 1u * BH_STAGE_BYTES, 3u);
    }
    noc_wait_outstanding_id(2u);
    FENCE();
    if (q0.is_tq1) {
        unpack_tq1_4way(BH_STAGE_ADDR + 0u * BH_STAGE_BYTES, BH_IQ3_UNPACK_ADDR, q0.ck_tiles);
    }
    if (total_steps > 2u) {
        GuChunk q2 = get_chunk(2u);
        read_strip(q2.dram_coord, q2.dram_addr, q2.bytes, BH_STAGE_ADDR + 2u * BH_STAGE_BYTES, 2u);
    }

    uint32_t cur_hw_fmt = 0xFFFFFFFFu, cur_mode = 0u, cur_z = 0u, cur_u1_y = 0u;
    uint32_t buf = 0u, iq3_ping = 0u;
    uint32_t gu_off = gu_off_init;
    uint32_t te_off = 0u;

    for (uint32_t step = 0u; step < total_steps; ++step) {
        const GuChunk q = get_chunk(step);
        const BhMoeExpertEntry *ent = &entries[q.e];
        const BhGsqRun *r_gu = &run_tbl[ent->run_gu];
        const uint32_t n_tok = ent->n_tok;
        const uint32_t want_mode = (n_tok >= 2u && use_xpack) ? 2u : 1u;

        if (q.hw_fmt != cur_hw_fmt || want_mode != cur_mode) {
            wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_SFPU);
            math_pack_config(q.hw_fmt, uint32_t(DataFormat::BF16), uint32_t(DataFormat::FP32), true);
            pack_config(true, true, false);
            pack_source_y_stride(64u);
            const bool hw_bfp = bh_fmt_is_hw_bfp(q.hw_fmt);
            unpack0_config(q.hw_fmt, 16u, 16u, hw_bfp ? q.ck_tiles : 180u, false, false);
            unpack0_destination(16u);
            TTI_SETADCXX(1u, 1023u, 0u);
            if (want_mode == 2u) {
                unpack1_descriptor(uint32_t(DataFormat::BF16), 512u);
                cur_u1_y = q.ck_tiles >> 2;
                cfg(113u, cur_u1_y);
                TTI_SETADCXX(2u, 511u, 0u);
                mvmul_record_replay(true);
            } else {
                unpack1_descriptor(uint32_t(DataFormat::BF16), 4u * MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
                cur_u1_y = 8u;
                cfg(113u, 8u);
                TTI_SETADCXX(2u, 63u, 0u);
                mvmul_record_replay(false);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            cur_hw_fmt = q.hw_fmt;
            cur_mode = want_mode;
            cur_z = q.ck_tiles;
        } else {
            if (bh_fmt_is_hw_bfp(q.hw_fmt) && q.ck_tiles != cur_z) {
                cfg(65u, (q.ck_tiles << 16) | 16u);
                cur_z = q.ck_tiles;
            }
            if (want_mode == 2u && (q.ck_tiles >> 2) != cur_u1_y) {
                cur_u1_y = q.ck_tiles >> 2;
                cfg(113u, cur_u1_y);
            }
        }

        const uint32_t rep_step = (q.phases == 1u) ? TT_OP_REPLAY(0u, 7u, 0u, 0u) : TT_OP_REPLAY(7u, 11u, 0u, 0u);
        const uint32_t rep_tail = (q.phases == 1u) ? TT_OP_REPLAY(18u, 4u, 0u, 0u) : TT_OP_REPLAY(22u, 8u, 0u, 0u);
        const uint32_t a_l1 = q.is_tq1 ? (BH_IQ3_UNPACK_ADDR + iq3_ping * BH_IQ3_UNPACK_BYTES)
                                       : (BH_STAGE_ADDR + buf * BH_STAGE_BYTES);
        const uint32_t b_l1 = (want_mode == 2u)
                                  ? (BH_MOE_XPACK_ADDR + q.in_k_off * 16u)
                                  : (BH_INPUT_ADDR + uint32_t(ent->tok_idx[0]) * (5120u * 2u) + q.in_k_off * 2u);

        if (q.is_first) {
            TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
            TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        }
        set_base_cfg(L1Base::Unpack0, a_l1);
        set_base_cfg(L1Base::Unpack1, b_l1);
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
        if (want_mode == 2u) {
            TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 5u);
        } else {
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
        }
        mvmul_unpack64();
        for (uint32_t t = 4u; t < q.ck_tiles; t += 4u) {
            tensix_instruction(rep_step);
        }
        tensix_instruction(rep_tail);

        if (q.is_last) {
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            if (want_mode == 2u) {
                uint32_t max_row = 0u;
                bool contig_tok = true;
                for (uint32_t b = 0u; b < n_tok; ++b) {
                    if (ent->tok_idx[b] > max_row) max_row = ent->tok_idx[b];
                    if (ent->tok_idx[b] != b) contig_tok = false;
                }
                sfpu_mvmul_fold_at(0u, max_row >= 4u);
                TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
                if (contig_tok) {
                    pack_dst_contiguous(BH_OUTPUT_ADDR, 0u, n_tok);
                } else {
                    for (uint32_t b = 0u; b < n_tok; ++b) {
                        set_pack_output_base_pipelined(BH_OUTPUT_ADDR + b * 64u);
                        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, uint32_t(ent->tok_idx[b])));
                        TTI(pacr({.rows = 1u, .last = true}));
                    }
                }
            } else {
                sfpu_mvmul_fold();
                TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
                set_pack_output_base_pipelined(BH_OUTPUT_ADDR);
                tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, 0u));
                TTI(pacr({.rows = 1u, .last = true}));
            }
        }

        // Overlapped next-chunk DRAM land + 5-core TQ1_75 async unpack (BRISC takes tail slice after Tensix+peer!)
        const bool has_next = (step + 1u < total_steps);
        const uint32_t next_buf = (buf + 1u == 3u) ? 0u : (buf + 1u);
        const uint32_t next_id = 2u + ((step + 1u) & 1u);
        uint32_t async_seq = 0u;
        bool next_is_tq1 = false;
        uint32_t n_src = 0u, n_dst = 0u, n_ck = 0u, n_hend = 0u;
        if (has_next) {
            const GuChunk qn = get_chunk(step + 1u);
            next_is_tq1 = qn.is_tq1;
            noc_wait_outstanding_id(next_id);
            FENCE();
            if (next_is_tq1) {
                n_src = BH_STAGE_ADDR + next_buf * BH_STAGE_BYTES;
                n_dst = BH_IQ3_UNPACK_ADDR + (iq3_ping ^ 1u) * BH_IQ3_UNPACK_BYTES;
                n_ck = qn.ck_tiles;
                const uint32_t b_tail = g_ncrisc_active ? (q.is_last ? (n_ck / 6u) : (n_ck / 5u)) : (n_ck >> 2);
                n_hend = n_ck - b_tail;
                async_seq = unpack_tq1_3way_async(n_src, n_dst, n_ck, n_hend);
            }
        }

        if (q.is_last) {
            wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
            TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
        } else {
            wait_tensix(WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
        }

        // STAGE[buf] is now completely consumed -> issue step + 3 DRAM prefetch into STAGE[buf]!
        if (step + 3u < total_steps) {
            const GuChunk q3 = get_chunk(step + 3u);
            read_strip(q3.dram_coord, q3.dram_addr, q3.bytes, BH_STAGE_ADDR + buf * BH_STAGE_BYTES, next_id);
        }

        // K-split peer exchange + owner sum + Tile 0 gather (runs CONCURRENTLY with next chunk's 4-core TQ1 unpack!)
        if (q.is_last) {
            const uint32_t ks_seq = ks_seq_base + (q.e - k0) + 1u;
            const uint32_t partial_bytes = n_tok * 64u;
            constexpr uint32_t p0_addr = BH_OUTPUT_ADDR + 0x0800u;
            constexpr uint32_t p1_addr = BH_OUTPUT_ADDR + 0x1000u;
            if (role == 1u || role == 3u) {
                if (q.c == 0u) {
                    const uint32_t peer_prev = coords[tile_idx - 1u];
                    const uint32_t prev_p = (role == 1u) ? p0_addr : p1_addr;
                    const uint32_t prev_s = (role == 1u) ? BH_KSPLIT_SYNC0_ADDR : BH_KSPLIT_SYNC1_ADDR;
                    if (g_ks_sent_seq[0] != 0u) {
                        BH_WAIT(PHYS_RD32(BH_KSPLIT_ACK0_ADDR) == g_ks_sent_seq[0], 0x10000000u, 0xBADB0001u);
                    }
                    noc_write_bulk(peer_prev, prev_p, BH_OUTPUT_ADDR, partial_bytes);
                    noc_wait_writes();
                    PHYS_WR32(BH_KSPLIT_TX_ADDR + 0u, ks_seq);
                    PHYS_WR32(BH_KSPLIT_TX_ADDR + 4u, 0u);
                    PHYS_WR32(BH_KSPLIT_TX_ADDR + 8u, 0u);
                    PHYS_WR32(BH_KSPLIT_TX_ADDR + 12u, 0u);
                    FENCE_L1();
                    noc_write_async(peer_prev, prev_s, BH_KSPLIT_TX_ADDR, 16u);
                    noc_wait_writes();
                    g_ks_sent_seq[0] = ks_seq;
                } else {
                    const uint32_t peer_next = coords[tile_idx + 1u];
                    if (g_ks_sent_seq[1] != 0u) {
                        BH_WAIT(PHYS_RD32(BH_KSPLIT_ACK1_ADDR) == g_ks_sent_seq[1], 0x10000000u, 0xBADB0002u);
                    }
                    noc_write_bulk(peer_next, p0_addr, BH_OUTPUT_ADDR, partial_bytes);
                    noc_wait_writes();
                    PHYS_WR32(BH_KSPLIT_TX_ADDR + 0u, ks_seq);
                    FENCE_L1();
                    noc_write_async(peer_next, BH_KSPLIT_SYNC0_ADDR, BH_KSPLIT_TX_ADDR, 16u);
                    noc_wait_writes();
                    g_ks_sent_seq[1] = ks_seq;
                }
            } else {
                float *__restrict__ out_f = reinterpret_cast<float *>(BH_OUTPUT_ADDR);
                const uint32_t n_floats = n_tok * 16u;
                PHYS_WR32(BH_KSPLIT_TX_ADDR + 0u, ks_seq);
                PHYS_WR32(BH_KSPLIT_TX_ADDR + 4u, 0u);
                PHYS_WR32(BH_KSPLIT_TX_ADDR + 8u, 0u);
                PHYS_WR32(BH_KSPLIT_TX_ADDR + 12u, 0u);
                if (role == 0u) {
                    BH_WAIT(PHYS_RD32(BH_KSPLIT_SYNC0_ADDR) == ks_seq, 0x10000000u, 0xBADB0010u);
                    FENCE();
                    const float *__restrict__ p0 = reinterpret_cast<const float *>(p0_addr);
                    for (uint32_t i = 0u; i < n_floats; i += 4u) {
                        const float a0 = out_f[i + 0u], a1 = out_f[i + 1u], a2 = out_f[i + 2u], a3 = out_f[i + 3u];
                        const float b0 = p0[i + 0u],    b1 = p0[i + 1u],    b2 = p0[i + 2u],    b3 = p0[i + 3u];
                        out_f[i + 0u] = a0 + b0; out_f[i + 1u] = a1 + b1;
                        out_f[i + 2u] = a2 + b2; out_f[i + 3u] = a3 + b3;
                    }
                    FENCE_L1();
                    noc_write_async(coords[tile_idx + 1u], BH_KSPLIT_ACK0_ADDR, BH_KSPLIT_TX_ADDR, 16u);
                    noc_wait_writes();
                } else if (role == 2u) {
                    BH_WAIT(PHYS_RD32(BH_KSPLIT_SYNC0_ADDR) == ks_seq, 0x10000000u, 0xBADB0011u);
                    BH_WAIT(PHYS_RD32(BH_KSPLIT_SYNC1_ADDR) == ks_seq, 0x10000000u, 0xBADB0012u);
                    FENCE();
                    const float *__restrict__ p0 = reinterpret_cast<const float *>(p0_addr);
                    const float *__restrict__ p1 = reinterpret_cast<const float *>(p1_addr);
                    for (uint32_t i = 0u; i < n_floats; i += 4u) {
                        const float a0 = out_f[i + 0u], a1 = out_f[i + 1u], a2 = out_f[i + 2u], a3 = out_f[i + 3u];
                        const float b0 = p0[i + 0u],    b1 = p0[i + 1u],    b2 = p0[i + 2u],    b3 = p0[i + 3u];
                        const float c0 = p1[i + 0u],    c1 = p1[i + 1u],    c2 = p1[i + 2u],    c3 = p1[i + 3u];
                        out_f[i + 0u] = (a0 + b0) + c0; out_f[i + 1u] = (a1 + b1) + c1;
                        out_f[i + 2u] = (a2 + b2) + c2; out_f[i + 3u] = (a3 + b3) + c3;
                    }
                    FENCE_L1();
                    noc_write_async(coords[tile_idx - 1u], BH_KSPLIT_ACK1_ADDR, BH_KSPLIT_TX_ADDR, 16u);
                    noc_write_async(coords[tile_idx + 1u], BH_KSPLIT_ACK0_ADDR, BH_KSPLIT_TX_ADDR, 16u);
                    noc_wait_writes();
                } else {
                    BH_WAIT(PHYS_RD32(BH_KSPLIT_SYNC0_ADDR) == ks_seq, 0x10000000u, 0xBADB0013u);
                    FENCE();
                    const float *__restrict__ p0 = reinterpret_cast<const float *>(p0_addr);
                    for (uint32_t i = 0u; i < n_floats; i += 4u) {
                        const float a0 = out_f[i + 0u], a1 = out_f[i + 1u], a2 = out_f[i + 2u], a3 = out_f[i + 3u];
                        const float b0 = p0[i + 0u],    b1 = p0[i + 1u],    b2 = p0[i + 2u],    b3 = p0[i + 3u];
                        out_f[i + 0u] = a0 + b0; out_f[i + 1u] = a1 + b1;
                        out_f[i + 2u] = a2 + b2; out_f[i + 3u] = a3 + b3;
                    }
                    FENCE_L1();
                    noc_write_async(coords[tile_idx - 1u], BH_KSPLIT_ACK1_ADDR, BH_KSPLIT_TX_ADDR, 16u);
                    noc_wait_writes();
                }

                if (dist_swi) {
                    if (tile_idx < 60u) {
                        const uint32_t *__restrict__ src = reinterpret_cast<const uint32_t *>(BH_OUTPUT_ADDR);
                        uint32_t *__restrict__ dst = reinterpret_cast<uint32_t *>(BH_MOE_GU_ADDR + te_off * 64u);
                        const uint32_t words = n_tok * 16u;
                        for (uint32_t i = 0u; i < words; i += 4u) {
                            const uint32_t v0 = src[i], v1 = src[i + 1u], v2 = src[i + 2u], v3 = src[i + 3u];
                            dst[i] = v0; dst[i + 1u] = v1; dst[i + 2u] = v2; dst[i + 3u] = v3;
                        }
                    } else {
                        noc_write_bulk(coords[tile_idx - 60u], BH_MOE_GU_ADDR + 0x10000u + te_off * 64u,
                                       BH_OUTPUT_ADDR, n_tok * 64u);
                        noc_wait_writes();
                    }
                } else {
                    const uint32_t n_ff_local = run_tbl[ent->run_dn].k;
                    const uint32_t gu_stride_bytes = 2u * n_ff_local * 4u;
                    if (tile_idx == 0u) {
                        for (uint32_t b = 0u; b < n_tok; ++b) {
                            const uint32_t *src = reinterpret_cast<const uint32_t *>(BH_OUTPUT_ADDR + b * 64u);
                            uint32_t *dst = reinterpret_cast<uint32_t *>(BH_MOE_GU_ADDR + gu_off + b * gu_stride_bytes + r_gu->output_offset * 4u);
                            for (uint32_t i = 0u; i < 16u; ++i) dst[i] = src[i];
                        }
                    } else {
                        for (uint32_t b = 0u; b < n_tok; ++b) {
                            noc_write_bulk_on(g_noc, g_coord,
                                              BH_MOE_GU_ADDR + gu_off + b * gu_stride_bytes + r_gu->output_offset * 4u,
                                              BH_OUTPUT_ADDR + b * 64u, 64u);
                        }
                        noc_wait_writes_on(g_noc);
                    }
                }
            }
        }

        if (n_hend < n_ck) {
            dequant_tq1_75_range_to_bfp2(reinterpret_cast<const uint8_t *>(n_src),
                                         reinterpret_cast<uint8_t *>(n_dst), n_ck, n_hend, n_ck);
        }
        if (q.c == 1u) {
            gu_off += n_tok * (2u * run_tbl[ent->run_dn].k * 4u);
            te_off += n_tok;
        }
        if (async_seq != 0u) {
            wait_trisc_unpack(async_seq);
        }
        if (next_is_tq1) {
            iq3_ping ^= 1u;
        }
        buf = next_buf;
    }

    noc_wait_outstanding_id(2u);
    noc_wait_outstanding_id(3u);
    noc_reads_landed(0x49u);
    wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_SFPU);
    unpack1_descriptor(uint32_t(DataFormat::BF16), 4u * MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
    cfg(113u, 0x00000008u);
    TTI_SETADCXX(2u, 63u, 0u);
    mvmul_reset_state();
}

// M7a/M8a: Continuous cross-expert triple-buffered down wave executor with Channel-Local Strip-Stealing.
// When `prepack_base != 0`, reads upfront 5-core prepacked h from `prepack_base` (disjoint from final gather!)
// so ALL n_tok >= 2 experts run 1-pass 8-row MVMUL + pipelined multi-row PACR with zero mid-wave pack8 stalls!
[[gnu::noinline, gnu::aligned(64)]] static void exec_moe_down_wave(const BhMoeExpertEntry *entries, uint32_t e0, uint32_t e1,
                                                 uint32_t tile_idx, uint32_t &steal_idx_io,
                                                 uint32_t prepack_base = 0u) {
    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const uint32_t g_ch = tile_idx >> 3u; // [0..14] within DRAM channel t & 7
    const bool prepacked = (prepack_base != 0u);

    // Check if all experts in [e0, e1) fit the single-chunk fast wave (k <= 2048, fmt != IQ3, n_tok <= 8)
    bool fast_ok = true;
    for (uint32_t e = e0; e < e1; ++e) {
        const BhGsqRun *r = &run_tbl[entries[e].run_dn];
        const uint32_t fmt = r->format_flags & 0xFFu;
        if (r->k > BH_CHUNK_K || fmt == BH_FMT_IQ3 || entries[e].n_tok > 8u) {
            fast_ok = false;
            break;
        }
    }
    if (!fast_ok && !prepacked) {
        uint32_t h_off = 0u;
        for (uint32_t e = e0; e < e1; ++e) {
            const BhMoeExpertEntry *ent = &entries[e];
            const BhGsqRun *r_dn = &run_tbl[ent->run_dn];
            const uint32_t n_tok = ent->n_tok;
            const uint32_t n_ff_local = r_dn->k;
            const uint32_t h_stride_bytes = n_ff_local * 2u;
            const uint32_t h_l1 = BH_MOE_H_ADDR + h_off;
            if (r_dn->strips > 0u) {
                if (n_tok <= 1u) {
                    matvec_mixed_run(r_dn, ent->dram_delta_dn, true, h_l1);
                } else if (n_tok >= 4u && n_tok <= 8u && n_ff_local * 16u <= BH_MOE_HPACK_BYTES &&
                           r_dn->strips * n_tok * 64u <= BH_MOE_OUT_LIMIT_BYTES) {
                    pack8_bf16_sync(h_l1, BH_MOE_HPACK_ADDR, n_ff_local >> 4, n_tok, h_stride_bytes, nullptr);
                    matvec_mixed_run_packed8(r_dn, ent->dram_delta_dn, n_tok, BH_MOE_HPACK_ADDR, nullptr, BH_MOE_TMP8_ADDR);
                } else {
                    matvec_mixed_run_batch(r_dn, ent->dram_delta_dn, n_tok, h_l1, nullptr);
                }
                moe_accum_down_local(r_dn->strips * 16u, n_tok, ent->tok_idx, ent->weight);
            }
            h_off += n_tok * h_stride_bytes;
        }
        return;
    }

    struct DownCursor {
        uint32_t e, s, h_off, st_idx;
    };
    struct DownStrip {
        uint32_t e, s, h_l1, dram_coord, dram_addr, bytes, ck_tiles, fmt, hw_fmt, phases;
        uint32_t acc_base, acc_stride_f, strip_slot;
        bool is_tq1;
    };

    auto exp_strips = [&](uint32_t e, uint32_t st_idx) -> uint32_t {
        const BhGsqRun *r = &run_tbl[entries[e].run_dn];
        if ((r->format_flags & BH_RUN_FLAG_DN_STEAL) == 0u) return r->strips;
        const uint32_t sm = st_idx % 3u;
        if (g_ch < 5u)  return (sm == 1u) ? 2u : 3u;
        if (g_ch < 10u) return (sm == 2u) ? 2u : 3u;
        return (sm == 0u) ? 2u : 3u;
    };
    auto seek_valid = [&](DownCursor &cur) -> bool {
        while (cur.e < e1) {
            const uint32_t ms = exp_strips(cur.e, cur.st_idx);
            if (cur.s < ms) return true;
            const BhGsqRun *r = &run_tbl[entries[cur.e].run_dn];
            if (prepacked) {
                cur.h_off += (entries[cur.e].n_tok <= 1u) ? (36u * 32u) : (36u * 256u);
            } else {
                cur.h_off += entries[cur.e].n_tok * (r->k * 2u);
            }
            if (r->format_flags & BH_RUN_FLAG_DN_STEAL) ++cur.st_idx;
            ++cur.e;
            cur.s = 0u;
        }
        return false;
    };
    auto step_next = [&](DownCursor &cur) -> bool {
        ++cur.s;
        return seek_valid(cur);
    };
    auto get_strip = [&](const DownCursor &cur) -> DownStrip {
        DownStrip d{};
        d.e = cur.e;
        d.s = cur.s;
        d.h_l1 = (prepacked ? prepack_base : BH_MOE_H_ADDR) + cur.h_off;
        const BhMoeExpertEntry *ent = &entries[cur.e];
        const BhGsqRun *r = &run_tbl[ent->run_dn];
        d.fmt = r->format_flags & 0xFFu;
        const uint32_t pr = (r->format_flags >> 8) & 3u;
        d.phases = pr ? pr : 1u;
        d.is_tq1 = (d.fmt == BH_FMT_TQ1_75);
        d.hw_fmt = d.is_tq1 ? BH_FMT_BFP2 : d.fmt;
        d.ck_tiles = r->k >> 4;
        d.bytes = d.ck_tiles * bh_tile_bytes(d.fmt);
        const uint32_t sbytes = bh_strip_dram_stride(d.fmt, r->k);
        d.dram_coord = r->dram_coord;
        const bool is_steal = (r->format_flags & BH_RUN_FLAG_DN_STEAL) != 0u;
        if (is_steal && g_ch >= 10u && cur.s == 2u) {
            const uint32_t m = g_ch - 10u;
            const uint32_t sm = cur.st_idx % 3u;
            if (sm == 1u) {
                d.dram_addr = r->dram_addr - (28u - m) * sbytes + ent->dram_delta_dn;
                d.acc_base = BH_MOE_ACC_PEER1_ADDR;
            } else {
                d.dram_addr = r->dram_addr - (13u - m) * sbytes + ent->dram_delta_dn;
                d.acc_base = BH_MOE_ACC_PEER2_ADDR;
            }
            d.acc_stride_f = 16u;
            d.strip_slot = 0u;
        } else {
            d.dram_addr = r->dram_addr + ent->dram_delta_dn + cur.s * sbytes;
            d.acc_base = BH_MOE_ACC_ADDR;
            d.acc_stride_f = r->strips * 16u;
            d.strip_slot = cur.s;
        }
        return d;
    };

    DownCursor c_cur{e0, 0u, 0u, steal_idx_io};
    if (!seek_valid(c_cur)) {
        steal_idx_io = c_cur.st_idx;
        return;
    }

    if (g_tcm_lut_owner != 2u) {
        init_tq1_tcm_lut();
        g_tcm_lut_owner = 2u;
    }

    // Prime first 2 strips into triple-buffered BH_STAGE_ADDR[0..2] using read IDs 2/3
    const DownStrip d0 = get_strip(c_cur);
    read_strip(d0.dram_coord, d0.dram_addr, d0.bytes, BH_STAGE_ADDR + 0u * BH_STAGE_BYTES, 2u);
    DownCursor c_nxt = c_cur;
    bool has_nxt = step_next(c_nxt);
    if (has_nxt) {
        const DownStrip d1 = get_strip(c_nxt);
        read_strip(d1.dram_coord, d1.dram_addr, d1.bytes, BH_STAGE_ADDR + 1u * BH_STAGE_BYTES, 3u);
    }
    noc_wait_outstanding_id(2u);
    FENCE();
    if (d0.is_tq1) {
        unpack_tq1_4way(BH_STAGE_ADDR + 0u * BH_STAGE_BYTES, BH_IQ3_UNPACK_ADDR, d0.ck_tiles);
    }
    DownCursor c_iss = c_nxt;
    bool has_iss = has_nxt ? step_next(c_iss) : false;
    if (has_iss) {
        const DownStrip d2 = get_strip(c_iss);
        read_strip(d2.dram_coord, d2.dram_addr, d2.bytes, BH_STAGE_ADDR + 2u * BH_STAGE_BYTES, 2u);
        has_iss = step_next(c_iss);
    }

    uint32_t cur_hw_fmt = 0xFFFFFFFFu, cur_mode = 0u, cur_z = 0u, cur_u1_y = 0u;
    uint32_t buf = 0u, iq3_ping = 0u, step_cnt = 0u;
    uint32_t packed_e = 0xFFFFFFFFu;

    for (;;) {
        const DownStrip d = get_strip(c_cur);
        const BhMoeExpertEntry *ent = &entries[d.e];
        const BhGsqRun *r_dn = &run_tbl[ent->run_dn];
        const uint32_t n_tok = ent->n_tok;
        const uint32_t h_stride = r_dn->k * 2u;
        const bool use_p8 = prepacked ? (n_tok >= 2u) : (n_tok >= 4u && n_tok <= 8u && r_dn->k * 16u <= BH_MOE_HPACK_BYTES);
        const uint32_t want_mode = use_p8 ? 2u : 1u;

        // Pack h_l1 once per expert when not prepacked (helpers are idle at top of iteration!)
        if (!prepacked && use_p8 && packed_e != d.e) {
            pack8_bf16_sync(d.h_l1, BH_MOE_HPACK_ADDR, d.ck_tiles, n_tok, h_stride, nullptr);
            packed_e = d.e;
        }

        if (d.hw_fmt != cur_hw_fmt || want_mode != cur_mode) {
            wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_SFPU);
            math_pack_config(d.hw_fmt, uint32_t(DataFormat::BF16), uint32_t(DataFormat::FP32), true);
            pack_config(true, true, false);
            pack_source_y_stride(64u);
            const bool hw_bfp = bh_fmt_is_hw_bfp(d.hw_fmt);
            unpack0_config(d.hw_fmt, 16u, 16u, hw_bfp ? d.ck_tiles : 180u, false, false);
            unpack0_destination(16u);
            TTI_SETADCXX(1u, 1023u, 0u);
            if (want_mode == 2u) {
                unpack1_descriptor(uint32_t(DataFormat::BF16), 512u);
                cur_u1_y = d.ck_tiles >> 2;
                cfg(113u, cur_u1_y);
                TTI_SETADCXX(2u, 511u, 0u);
                mvmul_record_replay(true);
            } else {
                unpack1_descriptor(uint32_t(DataFormat::BF16), 4u * MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
                cur_u1_y = 8u;
                cfg(113u, 8u);
                TTI_SETADCXX(2u, 63u, 0u);
                mvmul_record_replay(false);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            cur_hw_fmt = d.hw_fmt;
            cur_mode = want_mode;
            cur_z = d.ck_tiles;
        } else {
            if (bh_fmt_is_hw_bfp(d.hw_fmt) && d.ck_tiles != cur_z) {
                cfg(65u, (d.ck_tiles << 16) | 16u);
                cur_z = d.ck_tiles;
            }
            if (want_mode == 2u && (d.ck_tiles >> 2) != cur_u1_y) {
                cur_u1_y = d.ck_tiles >> 2;
                cfg(113u, cur_u1_y);
            }
        }

        const uint32_t rep_step = (d.phases == 1u) ? TT_OP_REPLAY(0u, 7u, 0u, 0u) : TT_OP_REPLAY(7u, 11u, 0u, 0u);
        const uint32_t rep_tail = (d.phases == 1u) ? TT_OP_REPLAY(18u, 4u, 0u, 0u) : TT_OP_REPLAY(22u, 8u, 0u, 0u);
        const uint32_t a_l1 = d.is_tq1 ? (BH_IQ3_UNPACK_ADDR + iq3_ping * BH_IQ3_UNPACK_BYTES)
                                       : (BH_STAGE_ADDR + buf * BH_STAGE_BYTES);

        if (want_mode == 2u) {
            TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
            TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            set_base_cfg(L1Base::Unpack0, a_l1);
            set_base_cfg(L1Base::Unpack1, prepacked ? d.h_l1 : BH_MOE_HPACK_ADDR);
            TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 5u);
            mvmul_unpack64();
            for (uint32_t t = 4u; t < d.ck_tiles; t += 4u) tensix_instruction(rep_step);
            tensix_instruction(rep_tail);
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            sfpu_mvmul_fold_at(0u, n_tok > 4u);
            TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
            pack_dst_contiguous(BH_OUTPUT_ADDR, 0u, n_tok);
        } else if (n_tok == 1u) {
            TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
            TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            set_base_cfg(L1Base::Unpack0, a_l1);
            set_base_cfg(L1Base::Unpack1, d.h_l1);
            TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
            mvmul_unpack64();
            for (uint32_t t = 4u; t < d.ck_tiles; t += 4u) tensix_instruction(rep_step);
            tensix_instruction(rep_tail);
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            sfpu_mvmul_fold();
            TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
            set_pack_output_base_pipelined(BH_OUTPUT_ADDR);
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, 0u));
            TTI(pacr({.rows = 1u, .last = true}));
        } else {
            // Direct-in-Dst fallback for non-prepacked n_tok = 2..3
            TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            for (uint32_t b = 0u; b < n_tok; ++b) {
                if (b > 0u) {
                    TTI_INCRWC(0u, 8u, 0u, 0u);
                    TTI_INCRWC(0u, 8u, 0u, 0u);
                }
                set_base_cfg(L1Base::Unpack0, a_l1);
                set_base_cfg(L1Base::Unpack1, d.h_l1 + b * h_stride);
                TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
                TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
                mvmul_unpack64();
                for (uint32_t t = 4u; t < d.ck_tiles; t += 4u) tensix_instruction(rep_step);
                tensix_instruction(rep_tail);
                wait_tensix(WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            for (uint32_t b = 0u; b < n_tok; ++b) sfpu_mvmul_fold_at(b * 16u, false);
            TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
            for (uint32_t b = 0u; b < n_tok; ++b) {
                set_pack_output_base_pipelined(BH_OUTPUT_ADDR + b * 64u);
                tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, b * 16u));
                TTI(pacr({.rows = 1u, .last = true}));
            }
        }

        // Launch 5-core async TQ1_75 unpack of NEXT strip (BRISC takes tail slice after Tensix+accum!)
        const uint32_t next_buf = (buf + 1u == 3u) ? 0u : (buf + 1u);
        const uint32_t next_id = 2u + ((step_cnt + 1u) & 1u);
        uint32_t async_seq = 0u;
        bool next_is_tq1 = false;
        uint32_t n_src = 0u, n_dst = 0u, n_ck = 0u, n_hend = 0u;
        if (has_nxt) {
            const DownStrip dn = get_strip(c_nxt);
            next_is_tq1 = dn.is_tq1;
            noc_wait_outstanding_id(next_id);
            FENCE();
            if (next_is_tq1) {
                n_src = BH_STAGE_ADDR + next_buf * BH_STAGE_BYTES;
                n_dst = BH_IQ3_UNPACK_ADDR + (iq3_ping ^ 1u) * BH_IQ3_UNPACK_BYTES;
                n_ck = dn.ck_tiles;
                const uint32_t b_tail = g_ncrisc_active ? (n_ck / 5u) : (n_ck >> 2);
                n_hend = n_ck - b_tail;
                async_seq = unpack_tq1_3way_async(n_src, n_dst, n_ck, n_hend);
            }
        }

        wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
        TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);

        // STAGE[buf] is free -> issue next DRAM prefetch into STAGE[buf]!
        if (has_iss) {
            const DownStrip di = get_strip(c_iss);
            read_strip(di.dram_coord, di.dram_addr, di.bytes, BH_STAGE_ADDR + buf * BH_STAGE_BYTES, next_id);
            has_iss = step_next(c_iss);
        }

        // Accumulate this strip into BH_MOE_ACC_ADDR (or PEER1/PEER2 if stolen!) overlapped with next strip's TQ1 unpack!
        moe_accum_down_strip(d.acc_base, d.acc_stride_f, d.strip_slot, n_tok, ent->tok_idx, ent->weight);

        if (n_hend < n_ck) {
            dequant_tq1_75_range_to_bfp2(reinterpret_cast<const uint8_t *>(n_src),
                                         reinterpret_cast<uint8_t *>(n_dst), n_ck, n_hend, n_ck);
        }
        if (async_seq != 0u) {
            wait_trisc_unpack(async_seq);
        }
        if (next_is_tq1) {
            iq3_ping ^= 1u;
        }
        buf = next_buf;
        ++step_cnt;
        if (!has_nxt) {
            c_cur = c_nxt;
            seek_valid(c_cur);
            break;
        }
        c_cur = c_nxt;
        has_nxt = step_next(c_nxt);
    }

    steal_idx_io = c_cur.st_idx;
    noc_wait_outstanding_id(2u);
    noc_wait_outstanding_id(3u);
    noc_reads_landed(0x4Au);
    wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_SFPU);
    unpack1_descriptor(uint32_t(DataFormat::BF16), 4u * MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
    cfg(113u, 0x00000008u);
    TTI_SETADCXX(2u, 63u, 0u);
    mvmul_reset_state();
}

// M7a: End-of-layer channel-local down strip-steal merge (g_ch 10..14 -> g_ch 0..9, ONCE per layer, <0.5 us!).
[[gnu::noinline]] static void moe_steal_merge_end_of_layer(uint32_t tile_idx, uint32_t num_tokens, uint32_t total_steal) {
    if (total_steal < 2u) return;
    const uint32_t st_seq = ++g_steal_seq;
    const uint32_t g_ch = tile_idx >> 3u;
    const uint32_t *coords = reinterpret_cast<const uint32_t *>(BH_TILE_COORDS_ADDR);
    if (g_ch >= 10u) {
        const uint32_t peer_bytes = num_tokens * 64u;
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 0u, st_seq);
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 4u, 0u);
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 8u, 0u);
        PHYS_WR32(BH_KSPLIT_TX_ADDR + 12u, 0u);
        FENCE_L1();
        const uint32_t peer1 = coords[tile_idx - 80u];
        noc_write_bulk(peer1, BH_MOE_ACC_PEER1_ADDR, BH_MOE_ACC_PEER1_ADDR, peer_bytes);
        noc_wait_writes();
        noc_write_async(peer1, BH_STEAL_SYNC_ADDR, BH_KSPLIT_TX_ADDR, 16u);
        if (total_steal >= 3u) {
            const uint32_t peer2 = coords[tile_idx - 40u];
            noc_write_bulk(peer2, BH_MOE_ACC_PEER1_ADDR, BH_MOE_ACC_PEER2_ADDR, peer_bytes);
            noc_wait_writes();
            noc_write_async(peer2, BH_STEAL_SYNC_ADDR, BH_KSPLIT_TX_ADDR, 16u);
        }
        noc_wait_writes();
    } else if (g_ch < 5u || total_steal >= 3u) {
        BH_WAIT(PHYS_RD32(BH_STEAL_SYNC_ADDR) == st_seq, 0x10000000u,
                (g_ch < 5u) ? 0xBADC0001u : 0xBADC0002u);
        FENCE();
        float *acc = reinterpret_cast<float *>(BH_MOE_ACC_ADDR);
        const float *peer = reinterpret_cast<const float *>(BH_MOE_ACC_PEER1_ADDR);
        for (uint32_t tok = 0u; tok < num_tokens; ++tok) {
            float *dst = acc + tok * 48u + 32u;
            const float *src = peer + tok * 16u;
            for (uint32_t j = 0u; j < 16u; ++j) dst[j] = dst[j] + src[j];
        }
        FENCE_L1();
    }
}

[[gnu::noinline]] static void exec_moe_layer_master(uint32_t cmd_bytes, uint32_t seq, uint32_t n_tiles) {
    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const uint32_t pcie_coord = PHYS_RD32(BH_HOST_PCIE_COORD_ADDR);
    const uint64_t dma_base = (uint64_t(PHYS_RD32(BH_HOST_DMA_HI_ADDR)) << 32) | PHYS_RD32(BH_HOST_DMA_LO_ADDR);

    if (dma_base != 0ull) {
        noc_read_wide_bulk(pcie_coord, dma_base + BH_DMA_CMD_OFFSET, BH_MOE_CMD_ADDR, cmd_bytes);
    }
    const BhMoeLayerHeader *hdr = reinterpret_cast<const BhMoeLayerHeader *>(BH_MOE_CMD_ADDR);
    const uint32_t num_tokens = hdr->num_tokens;
    const uint32_t num_experts = hdr->num_experts;
    const uint32_t k_in = hdr->k_in;
    const uint32_t out_rows = hdr->out_rows;
    const uint32_t flags = hdr->flags;
    const uint32_t swiglu_lim_bits = hdr->swiglu_lim_bits;
    const bool out_bf16 = (flags & BH_MOE_FLAG_OUT_BF16) != 0u;
    const uint32_t act_mode = (flags & BH_MOE_FLAG_ACT_SITU) ? 1u : ((flags & BH_MOE_FLAG_ACT_RELU2) ? 2u : 0u);
    const uint32_t gu_mult = (act_mode == 2u) ? 1u : 2u;
    if (!num_tokens || !num_experts) {
        return;
    }

    const uint32_t in_stride = k_in * 2u;
    const uint32_t in_bytes = num_tokens * in_stride;
    if (dma_base != 0ull) {
        noc_read_wide_bulk(pcie_coord, dma_base + BH_DMA_IN_OFFSET, BH_INPUT_ADDR, in_bytes);
    }

    // Stamp monotonic base sync sequence in header::reserved1 (offset 24) before broadcasting.
    const uint32_t base_sync = g_moe_sync_seq;
    g_moe_sync_seq += num_experts * 3u;
    PHYS_WR32(BH_MOE_CMD_ADDR + 24u, base_sync); // BhMoeLayerHeader::reserved1
    FENCE_L1();

    PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_MOE_LAYER);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, cmd_bytes);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, in_bytes);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
    FENCE_L1();
    tree_bcast_master(n_tiles, BH_MOE_CMD_ADDR, cmd_bytes, BH_INPUT_ADDR, in_bytes,
                      BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);

    const BhMoeExpertEntry *entries =
        reinterpret_cast<const BhMoeExpertEntry *>(BH_MOE_CMD_ADDR + sizeof(BhMoeLayerHeader));
    const BhGsqRun *r_dn0 = &run_tbl[entries[0].run_dn];
    const uint32_t dn_strips0 = r_dn0->strips;
    if ((flags & BH_MOE_FLAG_ACCUM_ADD) == 0u && dn_strips0 > 0u) {
        uint32_t *acc32 = reinterpret_cast<uint32_t *>(BH_MOE_ACC_ADDR);
        const uint32_t n_words = num_tokens * dn_strips0 * 16u;
        for (uint32_t i = 0u; i < n_words; ++i) acc32[i] = 0u;
        FENCE_L1();
    }

    bool use_xpack = false;
    if (num_tokens >= 2u && num_tokens <= 8u && k_in * 16u <= BH_MOE_XPACK_BYTES) {
        uint32_t max_gu_s = 0u;
        uint32_t multi_gu_cnt = 0u;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            const BhGsqRun *rg = &run_tbl[entries[e].run_gu];
            const uint32_t gs = (rg->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) ? 1u : rg->strips;
            if (gs > max_gu_s) max_gu_s = gs;
            if (gs > 0u && entries[e].n_tok >= 2u) ++multi_gu_cnt;
        }
        if (multi_gu_cnt >= 2u && max_gu_s * num_tokens * 64u <= BH_MOE_OUT_LIMIT_BYTES) {
            pack8_bf16_sync(BH_INPUT_ADDR, BH_MOE_XPACK_ADDR, k_in >> 4, num_tokens, in_stride, nullptr);
            use_xpack = true;
        }
    }

    auto wave_tile_is_gu_owner = [&](uint32_t t_idx, uint32_t w0, uint32_t w1) -> bool {
        const uint32_t role = t_idx % 5u;
        const bool ks_owner = (role != 1u && role != 3u);
        for (uint32_t e = w0; e < w1; ++e) {
            const BhGsqRun *rg = &run_tbl[entries[e].run_gu];
            if (rg->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) {
                if (ks_owner) return true;
            } else {
                const uint32_t gt = (gu_mult * run_tbl[entries[e].run_dn].k) >> 4;
                if (t_idx < gt) return true;
            }
        }
        return false;
    };

    uint32_t sync_cur = base_sync;
    uint32_t prev_tok_dn = 0u;
    uint32_t steal_idx = 0u;
    for (uint32_t e0 = 0u; e0 < num_experts;) {
        uint32_t e1 = e0;
        uint32_t wave_gu_bytes = 0u;
        uint32_t wave_h_bytes = 0u;
        while (e1 < num_experts) {
            const uint32_t n_ff_e = run_tbl[entries[e1].run_dn].k;
            const uint32_t eg = entries[e1].n_tok * (gu_mult * n_ff_e * 4u);
            const uint32_t eh = entries[e1].n_tok * (n_ff_e * 2u);
            if (e1 > e0 && (wave_gu_bytes + eg > BH_MOE_GU_BYTES || wave_h_bytes + eh > BH_MOE_H_BYTES)) {
                break;
            }
            wave_gu_bytes += eg;
            wave_h_bytes += eh;
            ++e1;
        }

        const uint32_t tok_gu = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_h  = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_dn = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

        // M8a: 36-tile distributed hardware SFPU SwiGLU + 1-bulk-packet [ks][te] gather + upfront 5-core prepack!
        constexpr uint32_t kMoePrepackAddr = 0x0EC000u; // [0x0EC000..0x158000) = 432 KiB, disjoint from final gather!
        constexpr uint32_t kMoePrepackBytes = BH_MOE_H_ADDR - kMoePrepackAddr;
        const uint32_t final_gather_bytes = num_tokens * out_rows * (out_bf16 ? 2u : 4u);
        bool dist_swi_moe = (act_mode == 0u && e0 == 0u && e1 == num_experts && n_tiles == 120u &&
                             final_gather_bytes <= (kMoePrepackAddr - BH_GATHER_ADDR));
        uint32_t wave_te = 0u;
        uint32_t wave_lim_bits = 0u;
        uint32_t prepack_bytes = 0u;
        if (dist_swi_moe) {
            for (uint32_t e = e0; e < e1; ++e) {
                const BhGsqRun *rg = &run_tbl[entries[e].run_gu];
                const BhGsqRun *rd = &run_tbl[entries[e].run_dn];
                const uint32_t n_ff_e = rd->k;
                const uint32_t lim_e = (entries[e].flags & BH_MOE_ENTRY_FLAG_NO_CLAMP) ? 0u : swiglu_lim_bits;
                if (e == e0) wave_lim_bits = lim_e;
                if (((rg->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) == 0u) ||
                    ((rg->format_flags & 0xFFu) == BH_FMT_IQ3) ||
                    ((rd->format_flags & 0xFFu) == BH_FMT_IQ3) ||
                    (entries[e].n_tok > 8u) ||
                    (entries[e].n_tok >= 2u && !use_xpack) ||
                    (n_ff_e != 576u) || (lim_e != wave_lim_bits)) {
                    dist_swi_moe = false;
                    break;
                }
                wave_te += entries[e].n_tok;
                prepack_bytes += (entries[e].n_tok <= 1u) ? (36u * 32u) : (36u * 256u);
            }
            if (wave_te == 0u || wave_te * 64u > 0x10000u || prepack_bytes > kMoePrepackBytes) dist_swi_moe = false;
        }

        if (dist_swi_moe) {
            exec_moe_gu_wave(entries, e0, e1, 0u, use_xpack, 0u, 0u, 0u, true);
            BH_WAIT(PHYS_RD32(BH_STEAL_SYNC_ADDR) == tok_gu, 0x10000000u, 0xBAD80500u);
            FENCE();
            const uint32_t pad4 = (wave_te + 3u) & ~3u;
            if (pad4 > wave_te) {
                uint32_t *g32 = reinterpret_cast<uint32_t *>(BH_MOE_GU_ADDR + wave_te * 64u);
                uint32_t *u32 = reinterpret_cast<uint32_t *>(BH_MOE_GU_ADDR + 0x10000u + wave_te * 64u);
                const uint32_t zw = (pad4 - wave_te) * 16u;
                for (uint32_t i = 0u; i < zw; ++i) { g32[i] = 0u; u32[i] = 0u; }
                FENCE_L1();
            }
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
            sfpu_swiglu_vec_bf16_core(BH_MOE_GU_ADDR, BH_MOE_GU_ADDR + 0x10000u,
                                      BH_MOE_GU_ADDR + 0x20000u, pad4 * 16u, wave_lim_bits);
            sfpu_swiglu_restore_mvmul_state();
            // M8a: contiguous k_strip=0 slice [ks=0][te=0..wave_te-1][16 BF16] directly into BH_MOE_H_ADDR!
            {
                const uint32_t *__restrict__ s = reinterpret_cast<const uint32_t *>(BH_MOE_GU_ADDR + 0x20000u);
                uint32_t *__restrict__ d = reinterpret_cast<uint32_t *>(BH_MOE_H_ADDR);
                const uint32_t words = wave_te * 8u;
                for (uint32_t i = 0u; i < words; i += 4u) {
                    const uint32_t v0 = s[i], v1 = s[i + 1u], v2 = s[i + 2u], v3 = s[i + 3u];
                    d[i] = v0; d[i + 1u] = v1; d[i + 2u] = v2; d[i + 3u] = v3;
                }
            }
            for (uint32_t t = 1u; t < 60u; ++t) {
                const uint32_t role = t % 5u;
                if (role == 1u || role == 3u) continue;
                const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u;
                BH_WAIT(PHYS_RD32(slot) == tok_gu, 0x10000000u, 0xBAD80000u | (t & 0xFFu));
            }
            FENCE_L1();
        } else {
            // Wave Phase 1: continuous pipelined K-split gate_up runs + non-K-split fallback
            uint32_t gu_off = 0u;
            for (uint32_t e = e0; e < e1;) {
                const BhGsqRun *rg0 = &run_tbl[entries[e].run_gu];
                const bool ks_fast = ((rg0->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) != 0u) &&
                                     ((rg0->format_flags & 0xFFu) != BH_FMT_IQ3) &&
                                     (entries[e].n_tok == 1u || use_xpack);
                if (ks_fast) {
                    uint32_t k1 = e + 1u;
                    while (k1 < e1) {
                        const BhGsqRun *rgk = &run_tbl[entries[k1].run_gu];
                        if (((rgk->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) == 0u) ||
                            ((rgk->format_flags & 0xFFu) == BH_FMT_IQ3) ||
                            (entries[k1].n_tok >= 2u && !use_xpack)) {
                            break;
                        }
                        ++k1;
                    }
                    exec_moe_gu_wave(entries, e, k1, 0u, use_xpack, 0u, 0u, gu_off);
                    for (uint32_t k = e; k < k1; ++k) {
                        gu_off += entries[k].n_tok * (2u * run_tbl[entries[k].run_dn].k * 4u);
                    }
                    e = k1;
                    continue;
                }
                const BhMoeExpertEntry *ent = &entries[e];
                const BhGsqRun *r_gu = &run_tbl[ent->run_gu];
                const uint32_t n_tok = ent->n_tok;
                const uint32_t n_ff_local = run_tbl[ent->run_dn].k;
                const uint32_t gu_stride_bytes = gu_mult * n_ff_local * 4u;
                if (r_gu->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) {
                    const bool ks_p8 = (n_tok >= 2u) && use_xpack;
                    const bool owner = exec_ksplit_5t3s(r_gu, ent->dram_delta_gu, 0u, n_tok,
                                                        ks_p8 ? BH_MOE_XPACK_ADDR : BH_INPUT_ADDR,
                                                        ks_p8, ent->tok_idx, BH_MOE_TMP8_ADDR);
                    if (owner) {
                        for (uint32_t b = 0u; b < n_tok; ++b) {
                            const uint32_t *src = reinterpret_cast<const uint32_t *>(BH_OUTPUT_ADDR + b * 64u);
                            uint32_t *dst = reinterpret_cast<uint32_t *>(BH_MOE_GU_ADDR + gu_off + b * gu_stride_bytes + r_gu->output_offset * 4u);
                            for (uint32_t i = 0u; i < 16u; ++i) dst[i] = src[i];
                        }
                    }
                } else if (r_gu->strips > 0u) {
                    const uint32_t words = r_gu->strips * 16u;
                    if (n_tok <= 1u) {
                        matvec_mixed_run(r_gu, ent->dram_delta_gu, true, BH_INPUT_ADDR + uint32_t(ent->tok_idx[0]) * in_stride);
                        const uint32_t *src = reinterpret_cast<const uint32_t *>(BH_OUTPUT_ADDR);
                        uint32_t *dst = reinterpret_cast<uint32_t *>(BH_MOE_GU_ADDR + gu_off + r_gu->output_offset * 4u);
                        for (uint32_t i = 0u; i < words; ++i) dst[i] = src[i];
                    } else {
                        if (use_xpack) {
                            matvec_mixed_run_packed8(r_gu, ent->dram_delta_gu, n_tok, BH_MOE_XPACK_ADDR, ent->tok_idx,
                                                     BH_MOE_TMP8_ADDR);
                        } else {
                            matvec_mixed_run_batch(r_gu, ent->dram_delta_gu, n_tok, BH_INPUT_ADDR, ent->tok_idx);
                        }
                        for (uint32_t b = 0u; b < n_tok; ++b) {
                            const uint32_t *src = reinterpret_cast<const uint32_t *>(BH_OUTPUT_ADDR + b * r_gu->strips * 64u);
                            uint32_t *dst = reinterpret_cast<uint32_t *>(BH_MOE_GU_ADDR + gu_off + b * gu_stride_bytes + r_gu->output_offset * 4u);
                            for (uint32_t i = 0u; i < words; ++i) dst[i] = src[i];
                        }
                    }
                }
                gu_off += n_tok * gu_stride_bytes;
                ++e;
            }

            // ONE single tok_gu barrier for the entire wave!
            for (uint32_t t = 1u; t < n_tiles; ++t) {
                if (!wave_tile_is_gu_owner(t, e0, e1)) continue;
                const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u;
                BH_WAIT(PHYS_RD32(slot) == tok_gu, 0x10000000u, 0xBAD80000u | (t & 0xFFu));
            }
            FENCE_L1();

            // Wave Phase 2: Hoisted batched Hardware SFPU activation across ALL token-experts in [e0, e1)!
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
            gu_off = 0u;
            uint32_t h_off = 0u;
            for (uint32_t e = e0; e < e1; ++e) {
                const BhMoeExpertEntry *ent = &entries[e];
                const uint32_t n_tok = ent->n_tok;
                const uint32_t n_ff_local = run_tbl[ent->run_dn].k;
                const uint32_t gu_stride_bytes = gu_mult * n_ff_local * 4u;
                const uint32_t h_stride_bytes = n_ff_local * 2u;
                const uint32_t ent_lim_bits = (ent->flags & BH_MOE_ENTRY_FLAG_NO_CLAMP) ? 0u : swiglu_lim_bits;
                for (uint32_t b = 0u; b < n_tok; ++b) {
                    const uint32_t g_addr = BH_MOE_GU_ADDR + gu_off + b * gu_stride_bytes;
                    const uint32_t u_addr = g_addr + n_ff_local * 4u;
                    const uint32_t h_addr = BH_MOE_H_ADDR + h_off + b * h_stride_bytes;
                    sfpu_swiglu_vec_bf16_core(g_addr, u_addr, h_addr, n_ff_local, ent_lim_bits, act_mode);
                }
                gu_off += n_tok * gu_stride_bytes;
                h_off += n_tok * h_stride_bytes;
            }
            sfpu_swiglu_restore_mvmul_state();
        }

        if (e0 > 0u) {
            for (uint32_t t = 1u; t < n_tiles; ++t) {
                const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u + 4u;
                BH_WAIT(PHYS_RD32(slot) == prev_tok_dn, 0x10000000u, 0xBAD81000u | (t & 0xFFu));
            }
        }

        // ONE single 2D NoC0 multicast of all compact h_c vectors in this wave!
        PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 0u, tok_h);
        PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 4u, wave_h_bytes);
        PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 12u, 0u);
        FENCE_L1();
        tree_bcast_master(n_tiles, BH_MOE_H_ADDR, wave_h_bytes, 0u, 0u, BH_MOE_SYNC_ADDR, BH_MOE_SYNC_BUF_ADDR);

        // Wave Phase 3: M8a upfront 5-core h unpack (for dist_swi) + continuous pipelined down + strip-stealing!
        if (dist_swi_moe) {
            pack8_ks_moe_sync(BH_MOE_H_ADDR, kMoePrepackAddr, num_experts, wave_te);
        }
        exec_moe_down_wave(entries, e0, e1, 0u, steal_idx, dist_swi_moe ? kMoePrepackAddr : 0u);
        prev_tok_dn = tok_dn;
        e0 = e1;
    }

    moe_steal_merge_end_of_layer(0u, num_tokens, steal_idx);

    // Final gather: copy Tile 0's accumulated slice to BH_GATHER_ADDR (FP32 or BF16) and wait for all slaves
    const uint32_t out_elem_bytes = out_bf16 ? 2u : 4u;
    const uint32_t out_stride_bytes = out_rows * out_elem_bytes;
    if (dn_strips0 > 0u) {
        uint32_t gather_src = BH_MOE_ACC_ADDR;
        if (out_bf16) {
            convert_f32_to_bf16_sync(BH_MOE_ACC_ADDR, BH_STAGE_ADDR, num_tokens * dn_strips0 * 16u);
            gather_src = BH_STAGE_ADDR;
        }
        gather_tile_output(0u, gather_src, dn_strips0, r_dn0->output_offset, num_tokens, out_bf16,
                           BH_GATHER_ADDR, out_stride_bytes, NOC0_BASE, 0u);
    }
    for (uint32_t t = 1u; t < n_tiles; ++t) {
        const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u;
        BH_WAIT(PHYS_RD32(slot) == seq, 0x10000000u, 0xBAD82000u | (t & 0xFFu));
    }
    FENCE_L1();

    if (dma_base != 0ull) {
        const uint32_t out_bytes = num_tokens * out_stride_bytes;
        if (out_bytes > 0u) {
            noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_OUT_OFFSET, BH_GATHER_ADDR, out_bytes);
            noc_wait_writes();
        }
        PHYS_WR32(BH_DONE_BUF_ADDR + 0u, seq);
        PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
        FENCE_L1();
        noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET, BH_DONE_BUF_ADDR, 16u);
        noc_wait_writes();
    }
}

[[gnu::noinline]] static void exec_moe_layer_slave(uint32_t tile_idx, uint32_t n_tiles, uint32_t cmd_bytes,
                                                   uint32_t in_bytes, uint32_t seq) {
    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const uint32_t t0_noc1 = PHYS_RD32(BH_TILE0_NOC1_COORD_ADDR);
    const bool use_noc1 = ((tile_idx & 1u) != 0u) && (t0_noc1 != 0u);
    const uint32_t g_noc = use_noc1 ? NOC1_BASE : NOC0_BASE;
    const uint32_t g_coord = use_noc1 ? t0_noc1 : PHYS_RD32(BH_TILE0_COORD_ADDR);
    const bool is_leader = ((tile_idx % BH_BCAST_GROUP) == 0u) && (PHYS_RD32(BH_MCAST_COUNT_ADDR) == 0u);

    if (is_leader) {
        PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_MOE_LAYER);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, cmd_bytes);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, in_bytes);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
        FENCE_L1();
        tree_bcast_leader(tile_idx, n_tiles, BH_MOE_CMD_ADDR, cmd_bytes, BH_INPUT_ADDR, in_bytes,
                          BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);
    }

    const BhMoeLayerHeader *hdr = reinterpret_cast<const BhMoeLayerHeader *>(BH_MOE_CMD_ADDR);
    const uint32_t num_tokens = hdr->num_tokens;
    const uint32_t num_experts = hdr->num_experts;
    const uint32_t k_in = hdr->k_in;
    const uint32_t out_rows = hdr->out_rows;
    const uint32_t flags = hdr->flags;
    const bool out_bf16 = (flags & BH_MOE_FLAG_OUT_BF16) != 0u;
    const uint32_t act_mode = (flags & BH_MOE_FLAG_ACT_SITU) ? 1u : ((flags & BH_MOE_FLAG_ACT_RELU2) ? 2u : 0u);
    const uint32_t gu_mult = (act_mode == 2u) ? 1u : 2u;
    const uint32_t in_stride = k_in * 2u;
    uint32_t sync_cur = hdr->reserved1;

    const BhMoeExpertEntry *entries =
        reinterpret_cast<const BhMoeExpertEntry *>(BH_MOE_CMD_ADDR + sizeof(BhMoeLayerHeader));
    const BhGsqRun *r_dn0 = &run_tbl[entries[0].run_dn];
    const uint32_t dn_strips0 = r_dn0->strips;
    if ((flags & BH_MOE_FLAG_ACCUM_ADD) == 0u && dn_strips0 > 0u) {
        uint32_t *acc32 = reinterpret_cast<uint32_t *>(BH_MOE_ACC_ADDR);
        const uint32_t n_words = num_tokens * dn_strips0 * 16u;
        for (uint32_t i = 0u; i < n_words; ++i) acc32[i] = 0u;
    }
    if ((tile_idx >> 3u) >= 10u) {
        uint32_t *p1 = reinterpret_cast<uint32_t *>(BH_MOE_ACC_PEER1_ADDR);
        uint32_t *p2 = reinterpret_cast<uint32_t *>(BH_MOE_ACC_PEER2_ADDR);
        const uint32_t pw = num_tokens * 16u;
        for (uint32_t i = 0u; i < pw; ++i) { p1[i] = 0u; p2[i] = 0u; }
    }
    FENCE_L1();

    uint32_t last_gu = 0u;
    uint32_t last_dn = 0u;
    bool use_xpack = false;
    if (num_tokens >= 2u && num_tokens <= 8u && k_in * 16u <= BH_MOE_XPACK_BYTES) {
        uint32_t max_gu_s = 0u;
        uint32_t multi_gu_cnt = 0u;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            const BhGsqRun *rg = &run_tbl[entries[e].run_gu];
            const uint32_t gs = (rg->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) ? 1u : rg->strips;
            if (gs > max_gu_s) max_gu_s = gs;
            if (gs > 0u && entries[e].n_tok >= 2u) ++multi_gu_cnt;
        }
        if (multi_gu_cnt >= 2u && max_gu_s * num_tokens * 64u <= BH_MOE_OUT_LIMIT_BYTES) {
            pack8_bf16_sync(BH_INPUT_ADDR, BH_MOE_XPACK_ADDR, k_in >> 4, num_tokens, in_stride, nullptr);
            use_xpack = true;
        }
    }

    auto wave_tile_is_gu_owner = [&](uint32_t w0, uint32_t w1) -> bool {
        const uint32_t role = tile_idx % 5u;
        const bool ks_owner = (role != 1u && role != 3u);
        for (uint32_t e = w0; e < w1; ++e) {
            const BhGsqRun *rg = &run_tbl[entries[e].run_gu];
            if (rg->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) {
                if (ks_owner) return true;
            } else {
                const uint32_t gt = (gu_mult * run_tbl[entries[e].run_dn].k) >> 4;
                if (tile_idx < gt) return true;
            }
        }
        return false;
    };

    uint32_t steal_idx = 0u;
    for (uint32_t e0 = 0u; e0 < num_experts;) {
        uint32_t e1 = e0;
        uint32_t wave_gu_bytes = 0u;
        uint32_t wave_h_bytes = 0u;
        while (e1 < num_experts) {
            const uint32_t n_ff_e = run_tbl[entries[e1].run_dn].k;
            const uint32_t eg = entries[e1].n_tok * (gu_mult * n_ff_e * 4u);
            const uint32_t eh = entries[e1].n_tok * (n_ff_e * 2u);
            if (e1 > e0 && (wave_gu_bytes + eg > BH_MOE_GU_BYTES || wave_h_bytes + eh > BH_MOE_H_BYTES)) {
                break;
            }
            wave_gu_bytes += eg;
            wave_h_bytes += eh;
            ++e1;
        }

        const uint32_t tok_gu = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_h  = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_dn = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

        // M8a: 36-tile distributed hardware SFPU SwiGLU + 1-bulk-packet [ks][te] gather + upfront 5-core prepack!
        const uint32_t swiglu_lim_bits = hdr->swiglu_lim_bits;
        constexpr uint32_t kMoePrepackAddr = 0x0EC000u;
        constexpr uint32_t kMoePrepackBytes = BH_MOE_H_ADDR - kMoePrepackAddr;
        const uint32_t final_gather_bytes = num_tokens * out_rows * (out_bf16 ? 2u : 4u);
        bool dist_swi_moe = (act_mode == 0u && e0 == 0u && e1 == num_experts && n_tiles == 120u &&
                             final_gather_bytes <= (kMoePrepackAddr - BH_GATHER_ADDR));
        uint32_t wave_te = 0u;
        uint32_t wave_lim_bits = 0u;
        uint32_t prepack_bytes = 0u;
        if (dist_swi_moe) {
            for (uint32_t e = e0; e < e1; ++e) {
                const BhGsqRun *rg = &run_tbl[entries[e].run_gu];
                const BhGsqRun *rd = &run_tbl[entries[e].run_dn];
                const uint32_t n_ff_e = rd->k;
                const uint32_t lim_e = (entries[e].flags & BH_MOE_ENTRY_FLAG_NO_CLAMP) ? 0u : swiglu_lim_bits;
                if (e == e0) wave_lim_bits = lim_e;
                if (((rg->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) == 0u) ||
                    ((rg->format_flags & 0xFFu) == BH_FMT_IQ3) ||
                    ((rd->format_flags & 0xFFu) == BH_FMT_IQ3) ||
                    (entries[e].n_tok > 8u) ||
                    (entries[e].n_tok >= 2u && !use_xpack) ||
                    (n_ff_e != 576u) || (lim_e != wave_lim_bits)) {
                    dist_swi_moe = false;
                    break;
                }
                wave_te += entries[e].n_tok;
                prepack_bytes += (entries[e].n_tok <= 1u) ? (36u * 32u) : (36u * 256u);
            }
            if (wave_te == 0u || wave_te * 64u > 0x10000u || prepack_bytes > kMoePrepackBytes) dist_swi_moe = false;
        }

        if (dist_swi_moe) {
            exec_moe_gu_wave(entries, e0, e1, tile_idx, use_xpack, g_noc, g_coord, 0u, true);
            const uint32_t role = tile_idx % 5u;
            const bool is_owner = (role == 0u || role == 2u || role == 4u);
            if (is_owner) {
                if (tile_idx >= 60u) {
                    const uint32_t *coords = reinterpret_cast<const uint32_t *>(BH_TILE_COORDS_ADDR);
                    PHYS_WR32(BH_KSPLIT_TX_ADDR + 0u, tok_gu);
                    PHYS_WR32(BH_KSPLIT_TX_ADDR + 4u, 0u);
                    PHYS_WR32(BH_KSPLIT_TX_ADDR + 8u, 0u);
                    PHYS_WR32(BH_KSPLIT_TX_ADDR + 12u, 0u);
                    FENCE_L1();
                    noc_write_async(coords[tile_idx - 60u], BH_STEAL_SYNC_ADDR, BH_KSPLIT_TX_ADDR, 16u);
                    noc_wait_writes();
                } else {
                    BH_WAIT(PHYS_RD32(BH_STEAL_SYNC_ADDR) == tok_gu, 0x10000000u, 0xBAD80500u | (tile_idx & 0xFFu));
                    FENCE();
                    const uint32_t pad4 = (wave_te + 3u) & ~3u;
                    if (pad4 > wave_te) {
                        uint32_t *g32 = reinterpret_cast<uint32_t *>(BH_MOE_GU_ADDR + wave_te * 64u);
                        uint32_t *u32 = reinterpret_cast<uint32_t *>(BH_MOE_GU_ADDR + 0x10000u + wave_te * 64u);
                        const uint32_t zw = (pad4 - wave_te) * 16u;
                        for (uint32_t i = 0u; i < zw; ++i) { g32[i] = 0u; u32[i] = 0u; }
                        FENCE_L1();
                    }
                    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
                    sfpu_swiglu_vec_bf16_core(BH_MOE_GU_ADDR, BH_MOE_GU_ADDR + 0x10000u,
                                              BH_MOE_GU_ADDR + 0x20000u, pad4 * 16u, wave_lim_bits);
                    sfpu_swiglu_restore_mvmul_state();
                    // M8a: ONE contiguous bulk packet (wave_te * 32 B) instead of wave_te tiny 32B unicasts!
                    const uint32_t k_strip = run_tbl[entries[e0].run_gu].output_offset >> 4;
                    const uint32_t ks_bytes = wave_te * 32u;
                    noc_write_bulk_on(g_noc, g_coord, BH_MOE_H_ADDR + k_strip * ks_bytes,
                                      BH_MOE_GU_ADDR + 0x20000u, ks_bytes);
                    noc_wait_writes_on(g_noc);
                    last_gu = tok_gu;
                    PHYS_WR32(BH_DONE_BUF_ADDR + 0u, last_gu);
                    PHYS_WR32(BH_DONE_BUF_ADDR + 4u, last_dn);
                    PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
                    PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
                    FENCE_L1();
                    noc_write_async_on(g_noc, g_coord, BH_DONE_SLOTS_ADDR + tile_idx * 16u, BH_DONE_BUF_ADDR, 16u);
                    noc_wait_writes_on(g_noc);
                }
            }
        } else {
            // Wave Phase 1: continuous pipelined K-split gate_up runs + non-K-split fallback
            uint32_t gu_off = 0u;
            for (uint32_t e = e0; e < e1;) {
                const BhGsqRun *rg0 = &run_tbl[entries[e].run_gu];
                const bool ks_fast = ((rg0->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) != 0u) &&
                                     ((rg0->format_flags & 0xFFu) != BH_FMT_IQ3) &&
                                     (entries[e].n_tok == 1u || use_xpack);
                if (ks_fast) {
                    uint32_t k1 = e + 1u;
                    while (k1 < e1) {
                        const BhGsqRun *rgk = &run_tbl[entries[k1].run_gu];
                        if (((rgk->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) == 0u) ||
                            ((rgk->format_flags & 0xFFu) == BH_FMT_IQ3) ||
                            (entries[k1].n_tok >= 2u && !use_xpack)) {
                            break;
                        }
                        ++k1;
                    }
                    exec_moe_gu_wave(entries, e, k1, tile_idx, use_xpack, g_noc, g_coord, gu_off);
                    for (uint32_t k = e; k < k1; ++k) {
                        gu_off += entries[k].n_tok * (2u * run_tbl[entries[k].run_dn].k * 4u);
                    }
                    e = k1;
                    continue;
                }
                const BhMoeExpertEntry *ent = &entries[e];
                const BhGsqRun *r_gu = &run_tbl[ent->run_gu];
                const uint32_t n_tok = ent->n_tok;
                const uint32_t n_ff_local = run_tbl[ent->run_dn].k;
                const uint32_t gu_stride_bytes = gu_mult * n_ff_local * 4u;
                if (r_gu->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) {
                    const bool ks_p8 = (n_tok >= 2u) && use_xpack;
                    const bool owner = exec_ksplit_5t3s(r_gu, ent->dram_delta_gu, tile_idx, n_tok,
                                                        ks_p8 ? BH_MOE_XPACK_ADDR : BH_INPUT_ADDR,
                                                        ks_p8, ent->tok_idx, BH_MOE_TMP8_ADDR);
                    if (owner) {
                        for (uint32_t b = 0u; b < n_tok; ++b) {
                            noc_write_bulk_on(g_noc, g_coord,
                                              BH_MOE_GU_ADDR + gu_off + b * gu_stride_bytes + r_gu->output_offset * 4u,
                                              BH_OUTPUT_ADDR + b * 64u, 64u);
                        }
                        noc_wait_writes_on(g_noc);
                    }
                } else if (r_gu->strips > 0u) {
                    if (n_tok <= 1u) {
                        matvec_mixed_run(r_gu, ent->dram_delta_gu, true, BH_INPUT_ADDR + uint32_t(ent->tok_idx[0]) * in_stride);
                        noc_write_bulk_on(g_noc, g_coord, BH_MOE_GU_ADDR + gu_off + r_gu->output_offset * 4u, BH_OUTPUT_ADDR,
                                          r_gu->strips * 64u);
                    } else {
                        if (use_xpack) {
                            matvec_mixed_run_packed8(r_gu, ent->dram_delta_gu, n_tok, BH_MOE_XPACK_ADDR, ent->tok_idx,
                                                     BH_MOE_TMP8_ADDR);
                        } else {
                            matvec_mixed_run_batch(r_gu, ent->dram_delta_gu, n_tok, BH_INPUT_ADDR, ent->tok_idx);
                        }
                        for (uint32_t b = 0u; b < n_tok; ++b) {
                            noc_write_bulk_on(g_noc, g_coord,
                                              BH_MOE_GU_ADDR + gu_off + b * gu_stride_bytes + r_gu->output_offset * 4u,
                                              BH_OUTPUT_ADDR + b * r_gu->strips * 64u, r_gu->strips * 64u);
                        }
                    }
                    noc_wait_writes_on(g_noc);
                }
                gu_off += n_tok * gu_stride_bytes;
                ++e;
            }

            if (wave_tile_is_gu_owner(e0, e1)) {
                last_gu = tok_gu;
                PHYS_WR32(BH_DONE_BUF_ADDR + 0u, last_gu);
                PHYS_WR32(BH_DONE_BUF_ADDR + 4u, last_dn);
                PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
                PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
                FENCE_L1();
                noc_write_async_on(g_noc, g_coord, BH_DONE_SLOTS_ADDR + tile_idx * 16u, BH_DONE_BUF_ADDR, 16u);
                noc_wait_writes_on(g_noc);
            }
        }

        // Wave Phase 2: wait for Tile 0 to deliver all h_c vectors for this wave + tok_h
        BH_WAIT(PHYS_RD32(BH_MOE_SYNC_ADDR) == tok_h, 0x10000000u, 0xBAD83000u | (tile_idx & 0xFFu));
        const uint32_t h_bytes = PHYS_RD32(BH_MOE_SYNC_ADDR + 4u);
        if (is_leader) {
            PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 0u, tok_h);
            PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 4u, h_bytes);
            PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 8u, 0u);
            PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 12u, 0u);
            FENCE_L1();
            tree_bcast_leader(tile_idx, n_tiles, BH_MOE_H_ADDR, h_bytes, 0u, 0u,
                              BH_MOE_SYNC_ADDR, BH_MOE_SYNC_BUF_ADDR);
        }

        // Wave Phase 3: M8a upfront 5-core h unpack (for dist_swi) + continuous pipelined down + strip-stealing!
        if (dist_swi_moe) {
            pack8_ks_moe_sync(BH_MOE_H_ADDR, kMoePrepackAddr, num_experts, wave_te);
        }
        exec_moe_down_wave(entries, e0, e1, tile_idx, steal_idx, dist_swi_moe ? kMoePrepackAddr : 0u);

        if (e1 < num_experts) {
            last_dn = tok_dn;
            PHYS_WR32(BH_DONE_BUF_ADDR + 0u, last_gu);
            PHYS_WR32(BH_DONE_BUF_ADDR + 4u, last_dn);
            PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
            PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
            FENCE_L1();
            noc_write_async_on(g_noc, g_coord, BH_DONE_SLOTS_ADDR + tile_idx * 16u, BH_DONE_BUF_ADDR, 16u);
            noc_wait_writes_on(g_noc);
        }
        e0 = e1;
    }

    moe_steal_merge_end_of_layer(tile_idx, num_tokens, steal_idx);

    // Final gather: push accumulated slice (FP32 or BF16) once to Tile 0's BH_GATHER_ADDR
    const uint32_t out_elem_bytes = out_bf16 ? 2u : 4u;
    const uint32_t out_stride_bytes = out_rows * out_elem_bytes;
    if (dn_strips0 > 0u) {
        uint32_t gather_src = BH_MOE_ACC_ADDR;
        if (out_bf16) {
            convert_f32_to_bf16_sync(BH_MOE_ACC_ADDR, BH_STAGE_ADDR, num_tokens * dn_strips0 * 16u);
            gather_src = BH_STAGE_ADDR;
        }
        gather_tile_output(tile_idx, gather_src, dn_strips0, r_dn0->output_offset, num_tokens, out_bf16,
                           BH_GATHER_ADDR, out_stride_bytes, g_noc, g_coord);
    }
    PHYS_WR32(BH_DONE_BUF_ADDR + 0u, seq);
    PHYS_WR32(BH_DONE_BUF_ADDR + 4u, last_dn);
    PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
    FENCE_L1();
    noc_write_async_on(g_noc, g_coord, BH_DONE_SLOTS_ADDR + tile_idx * 16u, BH_DONE_BUF_ADDR, 16u);
    noc_wait_writes_on(g_noc);
}

[[gnu::noinline]] static void exec_ring_master(uint32_t cmd_bytes, uint32_t seq, uint32_t n_tiles) {
    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const uint32_t pcie_coord = PHYS_RD32(BH_HOST_PCIE_COORD_ADDR);
    const uint64_t dma_base = (uint64_t(PHYS_RD32(BH_HOST_DMA_HI_ADDR)) << 32) | PHYS_RD32(BH_HOST_DMA_LO_ADDR);

    if (dma_base != 0ull) {
        noc_read_wide_bulk(pcie_coord, dma_base + BH_DMA_CMD_OFFSET, BH_MOE_CMD_ADDR, cmd_bytes);
    }
    const BhExecRingHeader *hdr = reinterpret_cast<const BhExecRingHeader *>(BH_MOE_CMD_ADDR);
    const uint32_t num_entries = hdr->num_entries;
    const uint32_t total_in_bytes = hdr->total_in_bytes;
    const uint32_t total_out_bytes = hdr->total_out_bytes;
    const bool host_packed8 = (hdr->flags & BH_RING_FLAG_PACKED8) != 0u;
    const bool out_bf16 = (hdr->flags & BH_RING_FLAG_OUT_BF16) != 0u;
    const uint32_t out_elem_bytes = out_bf16 ? 2u : 4u;
    if (!num_entries) {
        return;
    }

    BhExecRingEntry *entries_mut =
        reinterpret_cast<BhExecRingEntry *>(BH_MOE_CMD_ADDR + sizeof(BhExecRingHeader));
    for (uint32_t i = 0u; i < num_entries; ++i) {
        if (entries_mut[i].reserved0 & BH_RING_ENTRY_FLAG_SYNC_PRE) {
            entries_mut[i].reserved1 = 0x80000000u | (++g_moe_sync_seq & 0x7FFFFFFFu);
        }
    }
    FENCE_L1();

    if (dma_base != 0ull && total_in_bytes > 0u) {
        noc_read_wide_bulk(pcie_coord, dma_base + BH_DMA_IN_OFFSET, BH_INPUT_ADDR, total_in_bytes);
    }

    PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_EXEC_RING);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, cmd_bytes);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, total_in_bytes);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
    FENCE_L1();
    tree_bcast_master(n_tiles, BH_MOE_CMD_ADDR, cmd_bytes, BH_INPUT_ADDR, total_in_bytes,
                      BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);

    const BhExecRingEntry *entries = entries_mut;
    constexpr uint32_t kOnChipP8MaxBytes = 2u * BH_IQ3_UNPACK_BYTES;
    uint32_t cached_in_off = 0xFFFFFFFFu, cached_k = 0u, cached_b = 0u;
    for (uint32_t i = 0u; i < num_entries; ++i) {
        const BhExecRingEntry *e = &entries[i];
        if (e->reserved0 & BH_RING_ENTRY_FLAG_SYNC_PRE) {
            const uint32_t sync_tok = e->reserved1;
            for (uint32_t t = 1u; t < n_tiles; ++t) {
                const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u + 4u;
                BH_WAIT(PHYS_RD32(slot) == sync_tok, 0x10000000u, 0xBAD91000u | (t & 0xFFu));
            }
            PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 0u, sync_tok);
            PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 4u, 0u);
            PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 8u, 0u);
            PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 12u, 0u);
            FENCE_L1();
            tree_bcast_master(n_tiles, 0u, 0u, 0u, 0u, BH_MOE_SYNC_ADDR, BH_MOE_SYNC_BUF_ADDR);
        }
        const BhGsqRun *r = &run_tbl[e->run_idx];
        const bool is_ksplit_gen = (r->format_flags & BH_RUN_FLAG_KSPLIT_GEN) != 0u;
        const bool is_ksplit = (r->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) != 0u;
        if (!is_ksplit_gen && !is_ksplit && r->strips == 0u) {
            continue;
        }
        const uint32_t in_l1 = BH_INPUT_ADDR + e->in_byte_offset;
        const uint32_t gather_base = BH_GATHER_ADDR + e->out_byte_offset;
        const uint32_t out_stride_bytes = e->out_rows * out_elem_bytes;

        if (is_ksplit_gen) {
            // exec_ksplit_gen may reuse BH_IQ3_UNPACK_ADDR for slice-local on-chip pack8
            cached_in_off = 0xFFFFFFFFu;
            exec_ksplit_gen(r, e->dram_delta, 0u, e->batch_n, in_l1, host_packed8 && (e->batch_n >= 2u), false,
                            out_bf16, gather_base, out_stride_bytes, NOC0_BASE, 0u);
            continue;
        }
        if (is_ksplit) {
            bool use_p8 = (e->batch_n >= 2u) && host_packed8;
            uint32_t eff_in = in_l1;
            const uint32_t fmt = r->format_flags & 0xFFu;
            if (!use_p8 && e->batch_n >= 2u && e->batch_n <= 8u && fmt != BH_FMT_IQ3 && fmt != BH_FMT_TQ1_75 &&
                5120u * 16u <= kOnChipP8MaxBytes) {
                if (cached_in_off != e->in_byte_offset || cached_k != 5120u || cached_b != e->batch_n) {
                    pack8_bf16_sync(in_l1, BH_IQ3_UNPACK_ADDR, 5120u >> 4, e->batch_n, 5120u * 2u, nullptr);
                    cached_in_off = e->in_byte_offset;
                    cached_k = 5120u;
                    cached_b = e->batch_n;
                }
                eff_in = BH_IQ3_UNPACK_ADDR;
                use_p8 = true;
            }
            const bool owner = exec_ksplit_5t3s(r, e->dram_delta, 0u, e->batch_n, eff_in, use_p8, nullptr, BH_MOE_TMP8_ADDR);
            if (owner) {
                uint32_t gather_src = BH_OUTPUT_ADDR;
                if (out_bf16) {
                    convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, 16u * e->batch_n);
                    gather_src = BH_STAGE_ADDR;
                }
                gather_tile_output(0u, gather_src, 1u, r->output_offset, e->batch_n, out_bf16,
                                   gather_base, out_stride_bytes, NOC0_BASE, 0u);
            }
            continue;
        }
        uint32_t gather_src = BH_OUTPUT_ADDR;
        if (e->batch_n <= 1u) {
            matvec_mixed_run(r, e->dram_delta, true, in_l1);
            if (out_bf16) {
                convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips * 16u);
                gather_src = BH_STAGE_ADDR;
            }
        } else {
            const uint32_t fmt = r->format_flags & 0xFFu;
            bool use_p8 = host_packed8;
            uint32_t eff_in = in_l1;
            if (!use_p8 && e->batch_n >= 2u && e->batch_n <= 8u && fmt != BH_FMT_IQ3 && fmt != BH_FMT_TQ1_75 &&
                r->k * 16u <= kOnChipP8MaxBytes) {
                if (cached_in_off != e->in_byte_offset || cached_k != r->k || cached_b != e->batch_n) {
                    pack8_bf16_sync(in_l1, BH_IQ3_UNPACK_ADDR, r->k >> 4, e->batch_n, r->k * 2u, nullptr);
                    cached_in_off = e->in_byte_offset;
                    cached_k = r->k;
                    cached_b = e->batch_n;
                }
                eff_in = BH_IQ3_UNPACK_ADDR;
                use_p8 = true;
            }
            if (use_p8) {
                const bool use_sm = (e->batch_n <= 32u);
                matvec_mixed_run_packed8(r, e->dram_delta, e->batch_n, eff_in, nullptr,
                                         BH_OUTPUT_ADDR + BH_OUTPUT_BYTES - 512u, 0u, use_sm);
                if (use_sm && (r->strips > 1u || out_bf16)) {
                    transpose_sb_to_bs_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips, e->batch_n, out_bf16);
                    gather_src = BH_STAGE_ADDR;
                } else if (out_bf16) {
                    convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips * 16u * e->batch_n);
                    gather_src = BH_STAGE_ADDR;
                }
            } else {
                matvec_mixed_run_batch(r, e->dram_delta, e->batch_n, in_l1, nullptr);
                if (out_bf16) {
                    convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips * 16u * e->batch_n);
                    gather_src = BH_STAGE_ADDR;
                }
            }
        }
        gather_tile_output(0u, gather_src, r->strips, r->output_offset, e->batch_n, out_bf16,
                           gather_base, out_stride_bytes, NOC0_BASE, 0u);
    }

    for (uint32_t t = 1u; t < n_tiles; ++t) {
        const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u;
        BH_WAIT(PHYS_RD32(slot) == seq, 0x10000000u, 0xBAD90000u | (t & 0xFFu));
    }
    FENCE_L1();

    if (dma_base != 0ull) {
        if (total_out_bytes > 0u) {
            noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_OUT_OFFSET, BH_GATHER_ADDR, total_out_bytes);
            noc_wait_writes();
        }
        PHYS_WR32(BH_DONE_BUF_ADDR + 0u, seq);
        PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
        FENCE_L1();
        noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET, BH_DONE_BUF_ADDR, 16u);
        noc_wait_writes();
    }
}

[[gnu::noinline]] static void exec_ring_slave(uint32_t tile_idx, uint32_t n_tiles, uint32_t cmd_bytes,
                                              uint32_t in_bytes, uint32_t seq) {
    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const uint32_t t0_noc1 = PHYS_RD32(BH_TILE0_NOC1_COORD_ADDR);
    const bool use_noc1 = ((tile_idx & 1u) != 0u) && (t0_noc1 != 0u);
    const uint32_t g_noc = use_noc1 ? NOC1_BASE : NOC0_BASE;
    const uint32_t g_coord = use_noc1 ? t0_noc1 : PHYS_RD32(BH_TILE0_COORD_ADDR);
    const bool is_leader = ((tile_idx % BH_BCAST_GROUP) == 0u) && (PHYS_RD32(BH_MCAST_COUNT_ADDR) == 0u);
    if (is_leader) {
        PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_EXEC_RING);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, cmd_bytes);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, in_bytes);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
        FENCE_L1();
        tree_bcast_leader(tile_idx, n_tiles, BH_MOE_CMD_ADDR, cmd_bytes, BH_INPUT_ADDR, in_bytes,
                          BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);
    }

    const BhExecRingHeader *hdr = reinterpret_cast<const BhExecRingHeader *>(BH_MOE_CMD_ADDR);
    const uint32_t num_entries = hdr->num_entries;
    const bool host_packed8 = (hdr->flags & BH_RING_FLAG_PACKED8) != 0u;
    const bool out_bf16 = (hdr->flags & BH_RING_FLAG_OUT_BF16) != 0u;
    const uint32_t out_elem_bytes = out_bf16 ? 2u : 4u;
    const BhExecRingEntry *entries =
        reinterpret_cast<const BhExecRingEntry *>(BH_MOE_CMD_ADDR + sizeof(BhExecRingHeader));
    constexpr uint32_t kOnChipP8MaxBytes = 2u * BH_IQ3_UNPACK_BYTES;
    uint32_t cached_in_off = 0xFFFFFFFFu, cached_k = 0u, cached_b = 0u;
    uint32_t last_sync_tok = 0u;
    for (uint32_t i = 0u; i < num_entries; ++i) {
        const BhExecRingEntry *e = &entries[i];
        if (e->reserved0 & BH_RING_ENTRY_FLAG_SYNC_PRE) {
            const uint32_t sync_tok = e->reserved1;
            last_sync_tok = sync_tok;
            PHYS_WR32(BH_DONE_BUF_ADDR + 0u, 0u);
            PHYS_WR32(BH_DONE_BUF_ADDR + 4u, sync_tok);
            PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
            PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
            FENCE_L1();
            noc_write_async_on(g_noc, g_coord, BH_DONE_SLOTS_ADDR + tile_idx * 16u, BH_DONE_BUF_ADDR, 16u);
            noc_wait_writes_on(g_noc);
            BH_WAIT(PHYS_RD32(BH_MOE_SYNC_ADDR) == sync_tok, 0x10000000u, 0xBAD92000u | (tile_idx & 0xFFu));
            if (is_leader) {
                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 0u, sync_tok);
                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 4u, 0u);
                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 8u, 0u);
                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 12u, 0u);
                FENCE_L1();
                tree_bcast_leader(tile_idx, n_tiles, 0u, 0u, 0u, 0u, BH_MOE_SYNC_ADDR, BH_MOE_SYNC_BUF_ADDR);
            }
        }
        const BhGsqRun *r = &run_tbl[e->run_idx];
        const bool is_ksplit_gen = (r->format_flags & BH_RUN_FLAG_KSPLIT_GEN) != 0u;
        const bool is_ksplit = (r->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) != 0u;
        if (!is_ksplit_gen && !is_ksplit && r->strips == 0u) {
            continue;
        }
        const uint32_t in_l1 = BH_INPUT_ADDR + e->in_byte_offset;
        const uint32_t gather_base = BH_GATHER_ADDR + e->out_byte_offset;
        const uint32_t out_stride_bytes = e->out_rows * out_elem_bytes;

        if (is_ksplit_gen) {
            cached_in_off = 0xFFFFFFFFu;
            exec_ksplit_gen(r, e->dram_delta, tile_idx, e->batch_n, in_l1, host_packed8 && (e->batch_n >= 2u), false,
                            out_bf16, gather_base, out_stride_bytes, g_noc, g_coord);
            continue;
        }
        if (is_ksplit) {
            bool use_p8 = (e->batch_n >= 2u) && host_packed8;
            uint32_t eff_in = in_l1;
            const uint32_t fmt = r->format_flags & 0xFFu;
            if (!use_p8 && e->batch_n >= 2u && e->batch_n <= 8u && fmt != BH_FMT_IQ3 && fmt != BH_FMT_TQ1_75 &&
                5120u * 16u <= kOnChipP8MaxBytes) {
                if (cached_in_off != e->in_byte_offset || cached_k != 5120u || cached_b != e->batch_n) {
                    pack8_bf16_sync(in_l1, BH_IQ3_UNPACK_ADDR, 5120u >> 4, e->batch_n, 5120u * 2u, nullptr);
                    cached_in_off = e->in_byte_offset;
                    cached_k = 5120u;
                    cached_b = e->batch_n;
                }
                eff_in = BH_IQ3_UNPACK_ADDR;
                use_p8 = true;
            }
            const bool owner = exec_ksplit_5t3s(r, e->dram_delta, tile_idx, e->batch_n, eff_in, use_p8, nullptr, BH_MOE_TMP8_ADDR);
            if (owner) {
                uint32_t gather_src = BH_OUTPUT_ADDR;
                if (out_bf16) {
                    convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, 16u * e->batch_n);
                    gather_src = BH_STAGE_ADDR;
                }
                gather_tile_output(tile_idx, gather_src, 1u, r->output_offset, e->batch_n, out_bf16,
                                   gather_base, out_stride_bytes, g_noc, g_coord);
            }
            continue;
        }
        uint32_t gather_src = BH_OUTPUT_ADDR;
        if (e->batch_n <= 1u) {
            matvec_mixed_run(r, e->dram_delta, true, in_l1);
            if (out_bf16) {
                convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips * 16u);
                gather_src = BH_STAGE_ADDR;
            }
        } else {
            const uint32_t fmt = r->format_flags & 0xFFu;
            bool use_p8 = host_packed8;
            uint32_t eff_in = in_l1;
            if (!use_p8 && e->batch_n >= 2u && e->batch_n <= 8u && fmt != BH_FMT_IQ3 && fmt != BH_FMT_TQ1_75 &&
                r->k * 16u <= kOnChipP8MaxBytes) {
                if (cached_in_off != e->in_byte_offset || cached_k != r->k || cached_b != e->batch_n) {
                    pack8_bf16_sync(in_l1, BH_IQ3_UNPACK_ADDR, r->k >> 4, e->batch_n, r->k * 2u, nullptr);
                    cached_in_off = e->in_byte_offset;
                    cached_k = r->k;
                    cached_b = e->batch_n;
                }
                eff_in = BH_IQ3_UNPACK_ADDR;
                use_p8 = true;
            }
            if (use_p8) {
                const bool use_sm = (e->batch_n <= 32u);
                matvec_mixed_run_packed8(r, e->dram_delta, e->batch_n, eff_in, nullptr,
                                         BH_OUTPUT_ADDR + BH_OUTPUT_BYTES - 512u, 0u, use_sm);
                if (use_sm && (r->strips > 1u || out_bf16)) {
                    transpose_sb_to_bs_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips, e->batch_n, out_bf16);
                    gather_src = BH_STAGE_ADDR;
                } else if (out_bf16) {
                    convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips * 16u * e->batch_n);
                    gather_src = BH_STAGE_ADDR;
                }
            } else {
                matvec_mixed_run_batch(r, e->dram_delta, e->batch_n, in_l1, nullptr);
                if (out_bf16) {
                    convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips * 16u * e->batch_n);
                    gather_src = BH_STAGE_ADDR;
                }
            }
        }
        gather_tile_output(tile_idx, gather_src, r->strips, r->output_offset, e->batch_n, out_bf16,
                           gather_base, out_stride_bytes, g_noc, g_coord);
    }

    PHYS_WR32(BH_DONE_BUF_ADDR + 0u, seq);
    PHYS_WR32(BH_DONE_BUF_ADDR + 4u, last_sync_tok);
    PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
    FENCE_L1();
    noc_write_async_on(g_noc, g_coord, BH_DONE_SLOTS_ADDR + tile_idx * 16u, BH_DONE_BUF_ADDR, 16u);
    noc_wait_writes_on(g_noc);
}

static void exec_run_fast_master(uint32_t run_idx, uint32_t dram_delta, uint32_t seq, uint32_t n_tiles) {
    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const BhGsqRun *r = &run_tbl[run_idx];
    const uint32_t batch_pack = PHYS_RD32(BH_HOST_BATCH_ADDR);
    const uint32_t batch_n = ((batch_pack & 0xFFu) >= 2u) ? (batch_pack & 0xFFu) : 1u;
    const bool out_bf16 = (batch_pack & BH_BATCH_FLAG_OUT_BF16) != 0u;
    const bool km_packed = (batch_n >= 9u) && ((batch_pack & BH_BATCH_FLAG_KM_PACKED) != 0u);
    const bool packed8 = (batch_n >= 2u) && !km_packed && ((batch_pack & BH_BATCH_FLAG_PACKED8) != 0u);
    const bool wide_in = (batch_n >= 2u) && ((batch_pack & BH_BATCH_FLAG_WIDE_IN) != 0u);
    const bool is_ksplit_gen = (r->format_flags & BH_RUN_FLAG_KSPLIT_GEN) != 0u;
    const bool is_ksplit = (r->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) != 0u;
    const uint32_t k_full = is_ksplit_gen ? (r->input_offset >> 16) : (is_ksplit ? 5120u : r->k);
    const uint32_t out_elem_bytes = out_bf16 ? 2u : 4u;
    const uint32_t out_stride_bytes = ((batch_pack & BH_BATCH_ROWS_MASK) >> 8) * out_elem_bytes;
    const uint32_t in_l1_addr = wide_in ? BH_WIDE_IN_ADDR : BH_INPUT_ADDR;
    const uint32_t in_bytes = (km_packed || packed8) ? (((batch_n + 7u) >> 3) * k_full * 16u) : (k_full * 2u * batch_n);
    const uint32_t pcie_coord = PHYS_RD32(BH_HOST_PCIE_COORD_ADDR);
    const uint64_t dma_base = (uint64_t(PHYS_RD32(BH_HOST_DMA_HI_ADDR)) << 32) | PHYS_RD32(BH_HOST_DMA_LO_ADDR);

    // Pull x_bf16 (1..batch_n tokens, standard or wide-prefill packed8/km_packed) from host DMA into Tile 0 L1!
    if (dma_base != 0ull) {
        noc_read_wide_bulk(pcie_coord, dma_base + BH_DMA_IN_OFFSET, in_l1_addr, in_bytes);
    }

    PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, run_idx);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, dram_delta);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, (batch_n >= 2u || out_bf16) ? batch_pack : 0u);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
    FENCE_L1();

    tree_bcast_master(n_tiles, in_l1_addr, in_bytes, 0u, 0u, BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);

    // Execute Tile 0's own slice and copy into BH_GATHER_ADDR
    if (is_ksplit_gen) {
        exec_ksplit_gen(r, dram_delta, 0u, batch_n, in_l1_addr, packed8, km_packed,
                        out_bf16, BH_GATHER_ADDR, out_stride_bytes, NOC0_BASE, 0u);
    } else if (is_ksplit) {
        const bool owner = exec_ksplit_5t3s(r, dram_delta, 0u, batch_n, in_l1_addr, packed8, nullptr,
                                            BH_MOE_TMP8_ADDR, km_packed);
        if (owner) {
            uint32_t gather_src = BH_OUTPUT_ADDR;
            if (out_bf16) {
                convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, 16u * batch_n);
                gather_src = BH_STAGE_ADDR;
            }
            gather_tile_output(0u, gather_src, 1u, r->output_offset, batch_n, out_bf16,
                               BH_GATHER_ADDR, out_stride_bytes, NOC0_BASE, 0u);
        }
    } else if (r->strips > 0u) {
        uint32_t gather_src = BH_OUTPUT_ADDR;
        if (batch_n <= 1u) {
            matvec_mixed_run(r, dram_delta, true);
            if (out_bf16) {
                convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips * 16u);
                gather_src = BH_STAGE_ADDR;
            }
        } else {
            const uint32_t fmt = r->format_flags & 0xFFu;
            uint32_t eff_in = in_l1_addr;
            bool eff_p8 = packed8;
            if (!eff_p8 && !km_packed && batch_n <= 8u && fmt != BH_FMT_IQ3 && fmt != BH_FMT_TQ1_75 &&
                k_full * 16u <= 2u * BH_IQ3_UNPACK_BYTES) {
                pack8_bf16_sync(in_l1_addr, BH_IQ3_UNPACK_ADDR, k_full >> 4, batch_n, k_full * 2u, nullptr);
                eff_in = BH_IQ3_UNPACK_ADDR;
                eff_p8 = true;
            }
            if (km_packed) {
                matvec_mixed_run_km_packed(r, dram_delta, batch_n, eff_in, true);
                if (r->strips > 1u || out_bf16) {
                    transpose_sb_to_bs_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips, batch_n, out_bf16);
                    gather_src = BH_STAGE_ADDR;
                }
            } else if (eff_p8) {
                const bool use_sm = (batch_n <= 32u);
                matvec_mixed_run_packed8(r, dram_delta, batch_n, eff_in, nullptr,
                                         BH_OUTPUT_ADDR + BH_OUTPUT_BYTES - 512u, 0u, use_sm);
                if (use_sm && (r->strips > 1u || out_bf16)) {
                    transpose_sb_to_bs_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips, batch_n, out_bf16);
                    gather_src = BH_STAGE_ADDR;
                } else if (out_bf16) {
                    convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips * 16u * batch_n);
                    gather_src = BH_STAGE_ADDR;
                }
            } else {
                matvec_mixed_run_batch(r, dram_delta, batch_n, eff_in);
                if (out_bf16) {
                    convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips * 16u * batch_n);
                    gather_src = BH_STAGE_ADDR;
                }
            }
        }
        gather_tile_output(0u, gather_src, r->strips, r->output_offset, batch_n, out_bf16,
                           BH_GATHER_ADDR, out_stride_bytes, NOC0_BASE, 0u);
    }

    // Wait for all slave tiles 1..n_tiles-1 to gather their outputs & signal completion
    for (uint32_t t = 1u; t < n_tiles; ++t) {
        const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u;
        BH_WAIT(PHYS_RD32(slot) == seq, 0x10000000u, 0xBAD60000u | (t & 0xFFu));
    }
    FENCE_L1();

    // Push gathered FP32/BF16 outputs + completion seq directly into host pinned RAM via PCIe DMA!
    if (dma_base != 0ull) {
        const uint32_t out_bytes = PHYS_RD32(BH_HOST_OUT_BYTES_ADDR);
        const uint32_t dma_out_off = wide_in ? BH_DMA_WIDE_OUT_OFFSET : BH_DMA_OUT_OFFSET;
        if (out_bytes > 0u) {
            noc_write_wide_bulk(pcie_coord, dma_base + dma_out_off, BH_GATHER_ADDR, out_bytes);
            noc_wait_writes();
        }
        PHYS_WR32(BH_DONE_BUF_ADDR + 0u, seq);
        PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
        FENCE_L1();
        noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET, BH_DONE_BUF_ADDR, 16u);
        noc_wait_writes();
    }
}

static void exec_run_fast_slave(uint32_t tile_idx, uint32_t n_tiles, uint32_t run_idx, uint32_t dram_delta, uint32_t batch_pack, uint32_t seq) {
    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const BhGsqRun *r = &run_tbl[run_idx];
    const uint32_t t0_noc1 = PHYS_RD32(BH_TILE0_NOC1_COORD_ADDR);
    const bool use_noc1 = ((tile_idx & 1u) != 0u) && (t0_noc1 != 0u);
    const uint32_t g_noc = use_noc1 ? NOC1_BASE : NOC0_BASE;
    const uint32_t g_coord = use_noc1 ? t0_noc1 : PHYS_RD32(BH_TILE0_COORD_ADDR);
    const uint32_t batch_n = ((batch_pack & 0xFFu) >= 2u) ? (batch_pack & 0xFFu) : 1u;
    const bool out_bf16 = (batch_pack & BH_BATCH_FLAG_OUT_BF16) != 0u;
    const bool km_packed = (batch_n >= 9u) && ((batch_pack & BH_BATCH_FLAG_KM_PACKED) != 0u);
    const bool packed8 = (batch_n >= 2u) && !km_packed && ((batch_pack & BH_BATCH_FLAG_PACKED8) != 0u);
    const bool wide_in = (batch_n >= 2u) && ((batch_pack & BH_BATCH_FLAG_WIDE_IN) != 0u);
    const bool is_ksplit_gen = (r->format_flags & BH_RUN_FLAG_KSPLIT_GEN) != 0u;
    const bool is_ksplit = (r->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) != 0u;
    const uint32_t k_full = is_ksplit_gen ? (r->input_offset >> 16) : (is_ksplit ? 5120u : r->k);
    const uint32_t out_elem_bytes = out_bf16 ? 2u : 4u;
    const uint32_t out_stride_bytes = ((batch_pack & BH_BATCH_ROWS_MASK) >> 8) * out_elem_bytes;
    const uint32_t in_l1_addr = wide_in ? BH_WIDE_IN_ADDR : BH_INPUT_ADDR;

    // If group leader (10, 20, ..., 110) and multicast disabled, fan out to local group peers
    if ((tile_idx % BH_BCAST_GROUP) == 0u && PHYS_RD32(BH_MCAST_COUNT_ADDR) == 0u) {
        const uint32_t in_bytes = (km_packed || packed8) ? (((batch_n + 7u) >> 3) * k_full * 16u) : (k_full * 2u * batch_n);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, run_idx);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, dram_delta);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, (batch_n >= 2u || out_bf16) ? batch_pack : 0u);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
        FENCE_L1();
        tree_bcast_leader(tile_idx, n_tiles, in_l1_addr, in_bytes, 0u, 0u, BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);
    }

    if (is_ksplit_gen) {
        exec_ksplit_gen(r, dram_delta, tile_idx, batch_n, in_l1_addr, packed8, km_packed,
                        out_bf16, BH_GATHER_ADDR, out_stride_bytes, g_noc, g_coord);
    } else if (is_ksplit) {
        const bool owner = exec_ksplit_5t3s(r, dram_delta, tile_idx, batch_n, in_l1_addr, packed8, nullptr,
                                            BH_MOE_TMP8_ADDR, km_packed);
        if (owner) {
            uint32_t gather_src = BH_OUTPUT_ADDR;
            if (out_bf16) {
                convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, 16u * batch_n);
                gather_src = BH_STAGE_ADDR;
            }
            gather_tile_output(tile_idx, gather_src, 1u, r->output_offset, batch_n, out_bf16,
                               BH_GATHER_ADDR, out_stride_bytes, g_noc, g_coord);
        }
    } else if (r->strips > 0u) {
        uint32_t gather_src = BH_OUTPUT_ADDR;
        if (batch_n <= 1u) {
            matvec_mixed_run(r, dram_delta, true);
            if (out_bf16) {
                convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips * 16u);
                gather_src = BH_STAGE_ADDR;
            }
        } else {
            const uint32_t fmt = r->format_flags & 0xFFu;
            uint32_t eff_in = in_l1_addr;
            bool eff_p8 = packed8;
            if (!eff_p8 && !km_packed && batch_n <= 8u && fmt != BH_FMT_IQ3 && fmt != BH_FMT_TQ1_75 &&
                k_full * 16u <= 2u * BH_IQ3_UNPACK_BYTES) {
                pack8_bf16_sync(in_l1_addr, BH_IQ3_UNPACK_ADDR, k_full >> 4, batch_n, k_full * 2u, nullptr);
                eff_in = BH_IQ3_UNPACK_ADDR;
                eff_p8 = true;
            }
            if (km_packed) {
                matvec_mixed_run_km_packed(r, dram_delta, batch_n, eff_in, true);
                if (r->strips > 1u || out_bf16) {
                    transpose_sb_to_bs_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips, batch_n, out_bf16);
                    gather_src = BH_STAGE_ADDR;
                }
            } else if (eff_p8) {
                const bool use_sm = (batch_n <= 32u);
                matvec_mixed_run_packed8(r, dram_delta, batch_n, eff_in, nullptr,
                                         BH_OUTPUT_ADDR + BH_OUTPUT_BYTES - 512u, 0u, use_sm);
                if (use_sm && (r->strips > 1u || out_bf16)) {
                    transpose_sb_to_bs_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips, batch_n, out_bf16);
                    gather_src = BH_STAGE_ADDR;
                } else if (out_bf16) {
                    convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips * 16u * batch_n);
                    gather_src = BH_STAGE_ADDR;
                }
            } else {
                matvec_mixed_run_batch(r, dram_delta, batch_n, eff_in);
                if (out_bf16) {
                    convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips * 16u * batch_n);
                    gather_src = BH_STAGE_ADDR;
                }
            }
        }
        gather_tile_output(tile_idx, gather_src, r->strips, r->output_offset, batch_n, out_bf16,
                           BH_GATHER_ADDR, out_stride_bytes, g_noc, g_coord);
    }

    // Signal completion to Tile 0 (16-byte aligned beat to 16B-aligned slot on same NoC!)
    PHYS_WR32(BH_DONE_BUF_ADDR + 0u, seq);
    PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
    FENCE_L1();
    noc_write_async_on(g_noc, g_coord, BH_DONE_SLOTS_ADDR + tile_idx * 16u, BH_DONE_BUF_ADDR, 16u);
    noc_wait_writes_on(g_noc);
}

// Fused prefill expert kernel (BH_CMD_EXPERT_BATCH): executes gate_up -> SFPU SwiGLU -> down for B=1..32 in 1 doorbell!
[[gnu::noinline]] static void exec_expert_batch_master(uint32_t seq, uint32_t n_tiles) {
    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const uint32_t pcie_coord = PHYS_RD32(BH_HOST_PCIE_COORD_ADDR);
    const uint64_t dma_base = (uint64_t(PHYS_RD32(BH_HOST_DMA_HI_ADDR)) << 32) | PHYS_RD32(BH_HOST_DMA_LO_ADDR);

    if (dma_base != 0ull) {
        noc_read_wide_bulk(pcie_coord, dma_base + BH_DMA_CMD_OFFSET, BH_MOE_CMD_ADDR, sizeof(BhExpertBatchDesc));
    }
    const BhExpertBatchDesc *desc = reinterpret_cast<const BhExpertBatchDesc *>(BH_MOE_CMD_ADDR);
    const uint32_t batch_n = desc->batch_n;
    if (!batch_n) return;
    const BhGsqRun *r_gu = &run_tbl[desc->run_gu];
    const BhGsqRun *r_dn = &run_tbl[desc->run_dn];
    const uint32_t flags = desc->flags;
    const bool gu_ksplit = (r_gu->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) != 0u;
    const uint32_t k_full = gu_ksplit ? 5120u : r_gu->k;
    const bool packed8_in = (batch_n >= 2u) && ((flags & BH_EXPB_FLAG_PACKED8_IN) != 0u);
    const bool wide_in = (batch_n >= 2u) && ((flags & BH_EXPB_FLAG_WIDE_IN) != 0u);
    const bool out_bf16 = (flags & BH_EXPB_FLAG_OUT_BF16) != 0u;
    const uint32_t in_l1 = wide_in ? BH_WIDE_IN_ADDR : BH_INPUT_ADDR;
    const uint32_t in_bytes = packed8_in ? (((batch_n + 7u) >> 3) * k_full * 16u) : (batch_n * k_full * 2u);

    if (dma_base != 0ull && in_bytes > 0u) {
        noc_read_wide_bulk(pcie_coord, dma_base + BH_DMA_IN_OFFSET, in_l1, in_bytes);
    }

    const uint32_t sync_base = g_moe_sync_seq;
    g_moe_sync_seq += 2u;
    PHYS_WR32(BH_MOE_CMD_ADDR + 28u, sync_base);
    FENCE_L1();

    PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_EXPERT_BATCH);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, in_l1);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, in_bytes);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
    FENCE_L1();
    tree_bcast_master(n_tiles, BH_MOE_CMD_ADDR, sizeof(BhExpertBatchDesc), in_l1, in_bytes,
                      BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);

    const uint32_t n_ff_local = r_dn->k;
    const uint32_t gu_stride_bytes = 2u * n_ff_local * 4u;
    const uint32_t gu_total_strips = (2u * n_ff_local) >> 4;
    const uint32_t gu_active_tiles = (gu_total_strips < n_tiles) ? gu_total_strips : n_tiles;
    const uint32_t tok_gu = 0x80000000u | ((sync_base + 1u) & 0x7FFFFFFFu);
    const uint32_t tok_h  = 0x80000000u | ((sync_base + 2u) & 0x7FFFFFFFu);

    // Phase 1: gate_up on Tile 0 -> BH_GATHER_ADDR
    if (gu_ksplit) {
        const bool owner = exec_ksplit_5t3s(r_gu, desc->dram_delta_gu, 0u, batch_n, in_l1, packed8_in, nullptr, BH_MOE_TMP8_ADDR);
        if (owner) {
            for (uint32_t b = 0u; b < batch_n; ++b) {
                const uint32_t *src = reinterpret_cast<const uint32_t *>(BH_OUTPUT_ADDR + b * 64u);
                uint32_t *dst = reinterpret_cast<uint32_t *>(BH_GATHER_ADDR + b * gu_stride_bytes + r_gu->output_offset * 4u);
                for (uint32_t i = 0u; i < 16u; ++i) dst[i] = src[i];
            }
        }
    } else if (r_gu->strips > 0u) {
        const uint32_t words = r_gu->strips * 16u;
        if (batch_n <= 1u) {
            matvec_mixed_run(r_gu, desc->dram_delta_gu, true, in_l1);
            const uint32_t *src = reinterpret_cast<const uint32_t *>(BH_OUTPUT_ADDR);
            uint32_t *dst = reinterpret_cast<uint32_t *>(BH_GATHER_ADDR + r_gu->output_offset * 4u);
            for (uint32_t i = 0u; i < words; ++i) dst[i] = src[i];
        } else {
            if (packed8_in) matvec_mixed_run_packed8(r_gu, desc->dram_delta_gu, batch_n, in_l1);
            else            matvec_mixed_run_batch(r_gu, desc->dram_delta_gu, batch_n, in_l1);
            for (uint32_t b = 0u; b < batch_n; ++b) {
                const uint32_t *src = reinterpret_cast<const uint32_t *>(BH_OUTPUT_ADDR + b * r_gu->strips * 64u);
                uint32_t *dst = reinterpret_cast<uint32_t *>(BH_GATHER_ADDR + b * gu_stride_bytes + r_gu->output_offset * 4u);
                for (uint32_t i = 0u; i < words; ++i) dst[i] = src[i];
            }
        }
    }
    if (gu_ksplit) {
        for (uint32_t t = 1u; t < n_tiles; ++t) {
            const uint32_t role = t % 5u;
            if (role == 1u || role == 3u) continue;
            const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u;
            BH_WAIT(PHYS_RD32(slot) == tok_gu, 0x10000000u, 0xBADA0000u | (t & 0xFFu));
        }
    } else {
        for (uint32_t t = 1u; t < gu_active_tiles; ++t) {
            const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u;
            BH_WAIT(PHYS_RD32(slot) == tok_gu, 0x10000000u, 0xBADA0000u | (t & 0xFFu));
        }
    }
    FENCE_L1();

    // Phase 2: Hoisted batched SFPU SwiGLU -> h_raw, optional 5-core 8-row SrcB repack on Tile 0, then 2D mcast!
    const uint32_t h_raw_addr = wide_in ? BH_INPUT_ADDR : BH_WIDE_IN_ADDR;
    const uint32_t h_raw_cap = wide_in ? BH_INPUT_BYTES : BH_WIDE_IN_BYTES;
    const uint32_t h_stride = n_ff_local * 2u;
    const uint32_t h_pack_addr = (h_raw_addr + batch_n * h_stride + 63u) & ~63u;
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
    for (uint32_t b = 0u; b < batch_n; ++b) {
        const uint32_t g_addr = BH_GATHER_ADDR + b * gu_stride_bytes;
        sfpu_swiglu_vec_bf16_core(g_addr, g_addr + n_ff_local * 4u, h_raw_addr + b * h_stride,
                                  n_ff_local, desc->swiglu_lim_bits);
    }
    sfpu_swiglu_restore_mvmul_state();
    const uint32_t n_groups = (batch_n + 7u) >> 3;
    const bool h_packed8 = (batch_n >= 4u) &&
                           (h_pack_addr + n_groups * n_ff_local * 16u <= h_raw_addr + h_raw_cap);
    if (h_packed8) {
        for (uint32_t g = 0u; g < n_groups; ++g) {
            const uint32_t b0 = g * 8u;
            const uint32_t rows = (batch_n - b0 < 8u) ? (batch_n - b0) : 8u;
            pack8_bf16_sync(h_raw_addr + b0 * h_stride, h_pack_addr + g * n_ff_local * 16u,
                            n_ff_local >> 4, rows, h_stride, nullptr);
        }
    }
    const uint32_t h_send_addr = h_packed8 ? h_pack_addr : h_raw_addr;
    const uint32_t h_send_bytes = h_packed8 ? (n_groups * n_ff_local * 16u) : (batch_n * h_stride);
    PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 0u, tok_h);
    PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 4u, h_send_bytes);
    PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 8u, h_send_addr);
    PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 12u, h_packed8 ? 1u : 0u);
    FENCE_L1();
    tree_bcast_master(n_tiles, h_send_addr, h_send_bytes, 0u, 0u, BH_MOE_SYNC_ADDR, BH_MOE_SYNC_BUF_ADDR);

    // Phase 3: down on Tile 0 -> BH_GATHER_ADDR (FP32 or BF16)
    const uint32_t out_elem_bytes = out_bf16 ? 2u : 4u;
    const uint32_t out_stride_bytes = desc->out_rows * out_elem_bytes;
    if (r_dn->strips > 0u) {
        if (batch_n <= 1u) {
            matvec_mixed_run(r_dn, desc->dram_delta_dn, true, h_send_addr);
        } else if (h_packed8) {
            matvec_mixed_run_packed8(r_dn, desc->dram_delta_dn, batch_n, h_send_addr);
        } else {
            matvec_mixed_run_batch(r_dn, desc->dram_delta_dn, batch_n, h_send_addr);
        }
        if (out_bf16) {
            convert_f32_to_bf16_inplace(BH_OUTPUT_ADDR, r_dn->strips * 16u * batch_n);
            const uint32_t words = r_dn->strips * 8u;
            for (uint32_t b = 0u; b < batch_n; ++b) {
                const uint32_t *src = reinterpret_cast<const uint32_t *>(BH_OUTPUT_ADDR + b * r_dn->strips * 32u);
                uint32_t *dst = reinterpret_cast<uint32_t *>(BH_GATHER_ADDR + b * out_stride_bytes + r_dn->output_offset * 2u);
                for (uint32_t i = 0u; i < words; ++i) dst[i] = src[i];
            }
        } else {
            const uint32_t words = r_dn->strips * 16u;
            for (uint32_t b = 0u; b < batch_n; ++b) {
                const uint32_t *src = reinterpret_cast<const uint32_t *>(BH_OUTPUT_ADDR + b * r_dn->strips * 64u);
                uint32_t *dst = reinterpret_cast<uint32_t *>(BH_GATHER_ADDR + b * out_stride_bytes + r_dn->output_offset * 4u);
                for (uint32_t i = 0u; i < words; ++i) dst[i] = src[i];
            }
        }
    }

    for (uint32_t t = 1u; t < n_tiles; ++t) {
        const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u;
        BH_WAIT(PHYS_RD32(slot) == seq, 0x10000000u, 0xBADA2000u | (t & 0xFFu));
    }
    FENCE_L1();

    if (dma_base != 0ull) {
        const uint32_t out_bytes = batch_n * out_stride_bytes;
        const uint32_t dma_out_off = wide_in ? BH_DMA_WIDE_OUT_OFFSET : BH_DMA_OUT_OFFSET;
        if (out_bytes > 0u) {
            noc_write_wide_bulk(pcie_coord, dma_base + dma_out_off, BH_GATHER_ADDR, out_bytes);
            noc_wait_writes();
        }
        PHYS_WR32(BH_DONE_BUF_ADDR + 0u, seq);
        PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
        FENCE_L1();
        noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET, BH_DONE_BUF_ADDR, 16u);
        noc_wait_writes();
    }
}

[[gnu::noinline]] static void exec_expert_batch_slave(uint32_t tile_idx, uint32_t n_tiles, uint32_t in_l1,
                                                      uint32_t in_bytes, uint32_t seq) {
    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const uint32_t t0_noc1 = PHYS_RD32(BH_TILE0_NOC1_COORD_ADDR);
    const bool use_noc1 = ((tile_idx & 1u) != 0u) && (t0_noc1 != 0u);
    const uint32_t g_noc = use_noc1 ? NOC1_BASE : NOC0_BASE;
    const uint32_t g_coord = use_noc1 ? t0_noc1 : PHYS_RD32(BH_TILE0_COORD_ADDR);
    const bool is_leader = ((tile_idx % BH_BCAST_GROUP) == 0u) && (PHYS_RD32(BH_MCAST_COUNT_ADDR) == 0u);

    if (is_leader) {
        PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_EXPERT_BATCH);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, in_l1);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, in_bytes);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
        FENCE_L1();
        tree_bcast_leader(tile_idx, n_tiles, BH_MOE_CMD_ADDR, sizeof(BhExpertBatchDesc), in_l1, in_bytes,
                          BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);
    }

    const BhExpertBatchDesc *desc = reinterpret_cast<const BhExpertBatchDesc *>(BH_MOE_CMD_ADDR);
    const uint32_t batch_n = desc->batch_n;
    const BhGsqRun *r_gu = &run_tbl[desc->run_gu];
    const BhGsqRun *r_dn = &run_tbl[desc->run_dn];
    const uint32_t flags = desc->flags;
    const bool packed8_in = (batch_n >= 2u) && ((flags & BH_EXPB_FLAG_PACKED8_IN) != 0u);
    const bool out_bf16 = (flags & BH_EXPB_FLAG_OUT_BF16) != 0u;
    const uint32_t n_ff_local = r_dn->k;
    const uint32_t gu_stride_bytes = 2u * n_ff_local * 4u;
    const uint32_t tok_gu = 0x80000000u | ((desc->sync_base + 1u) & 0x7FFFFFFFu);
    const uint32_t tok_h  = 0x80000000u | ((desc->sync_base + 2u) & 0x7FFFFFFFu);
    const bool gu_ksplit = (r_gu->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) != 0u;

    if (gu_ksplit) {
        const bool owner = exec_ksplit_5t3s(r_gu, desc->dram_delta_gu, tile_idx, batch_n, in_l1, packed8_in, nullptr, BH_MOE_TMP8_ADDR);
        if (owner) {
            for (uint32_t b = 0u; b < batch_n; ++b) {
                noc_write_bulk_on(g_noc, g_coord, BH_GATHER_ADDR + b * gu_stride_bytes + r_gu->output_offset * 4u,
                                  BH_OUTPUT_ADDR + b * 64u, 64u);
            }
            noc_wait_writes_on(g_noc);
            PHYS_WR32(BH_DONE_BUF_ADDR + 0u, tok_gu);
            PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
            PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
            PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
            FENCE_L1();
            noc_write_async_on(g_noc, g_coord, BH_DONE_SLOTS_ADDR + tile_idx * 16u, BH_DONE_BUF_ADDR, 16u);
            noc_wait_writes_on(g_noc);
        }
    } else if (r_gu->strips > 0u) {
        if (batch_n <= 1u) {
            matvec_mixed_run(r_gu, desc->dram_delta_gu, true, in_l1);
            noc_write_bulk_on(g_noc, g_coord, BH_GATHER_ADDR + r_gu->output_offset * 4u, BH_OUTPUT_ADDR, r_gu->strips * 64u);
        } else {
            if (packed8_in) matvec_mixed_run_packed8(r_gu, desc->dram_delta_gu, batch_n, in_l1);
            else            matvec_mixed_run_batch(r_gu, desc->dram_delta_gu, batch_n, in_l1);
            for (uint32_t b = 0u; b < batch_n; ++b) {
                noc_write_bulk_on(g_noc, g_coord, BH_GATHER_ADDR + b * gu_stride_bytes + r_gu->output_offset * 4u,
                                  BH_OUTPUT_ADDR + b * r_gu->strips * 64u, r_gu->strips * 64u);
            }
        }
        noc_wait_writes_on(g_noc);
        PHYS_WR32(BH_DONE_BUF_ADDR + 0u, tok_gu);
        PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
        FENCE_L1();
        noc_write_async_on(g_noc, g_coord, BH_DONE_SLOTS_ADDR + tile_idx * 16u, BH_DONE_BUF_ADDR, 16u);
        noc_wait_writes_on(g_noc);
    }

    BH_WAIT(PHYS_RD32(BH_MOE_SYNC_ADDR) == tok_h, 0x10000000u, 0xBADA3000u | (tile_idx & 0xFFu));
    const uint32_t h_send_bytes = PHYS_RD32(BH_MOE_SYNC_ADDR + 4u);
    const uint32_t h_send_addr  = PHYS_RD32(BH_MOE_SYNC_ADDR + 8u);
    const bool h_packed8        = PHYS_RD32(BH_MOE_SYNC_ADDR + 12u) != 0u;
    if (is_leader) {
        PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 0u, tok_h);
        PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 4u, h_send_bytes);
        PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 8u, h_send_addr);
        PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 12u, h_packed8 ? 1u : 0u);
        FENCE_L1();
        tree_bcast_leader(tile_idx, n_tiles, h_send_addr, h_send_bytes, 0u, 0u,
                          BH_MOE_SYNC_ADDR, BH_MOE_SYNC_BUF_ADDR);
    }

    if (r_dn->strips > 0u) {
        const uint32_t out_elem_bytes = out_bf16 ? 2u : 4u;
        const uint32_t out_stride_bytes = desc->out_rows * out_elem_bytes;
        if (batch_n <= 1u) {
            matvec_mixed_run(r_dn, desc->dram_delta_dn, true, h_send_addr);
        } else if (h_packed8) {
            matvec_mixed_run_packed8(r_dn, desc->dram_delta_dn, batch_n, h_send_addr);
        } else {
            matvec_mixed_run_batch(r_dn, desc->dram_delta_dn, batch_n, h_send_addr);
        }
        if (out_bf16) {
            convert_f32_to_bf16_inplace(BH_OUTPUT_ADDR, r_dn->strips * 16u * batch_n);
            for (uint32_t b = 0u; b < batch_n; ++b) {
                noc_write_bulk_on(g_noc, g_coord, BH_GATHER_ADDR + b * out_stride_bytes + r_dn->output_offset * 2u,
                                  BH_OUTPUT_ADDR + b * r_dn->strips * 32u, r_dn->strips * 32u);
            }
        } else {
            for (uint32_t b = 0u; b < batch_n; ++b) {
                noc_write_bulk_on(g_noc, g_coord, BH_GATHER_ADDR + b * out_stride_bytes + r_dn->output_offset * 4u,
                                  BH_OUTPUT_ADDR + b * r_dn->strips * 64u, r_dn->strips * 64u);
            }
        }
        noc_wait_writes_on(g_noc);
    }

    PHYS_WR32(BH_DONE_BUF_ADDR + 0u, seq);
    PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
    FENCE_L1();
    noc_write_async_on(g_noc, g_coord, BH_DONE_SLOTS_ADDR + tile_idx * 16u, BH_DONE_BUF_ADDR, 16u);
    noc_wait_writes_on(g_noc);
}

// M9b helper: Shared sub-batch configuration for Master & Slave (SUB_B=64 for routed dist_swi, SUB_B=32 otherwise).
struct PfSubCfg {
    uint32_t sub_lim;
    uint32_t cur_b;
    uint32_t x_dst_base;
    uint32_t x_dst_cap;
    uint32_t x_mode;
    uint32_t x_bytes;
    bool gu_ksplit;
    bool dist_swi;
};

static inline uint32_t pf_moe_entry_sub_lim(const BhGsqRun *run_tbl, const BhPrefillMoeEntry *ent,
                                            uint32_t num_tokens, uint32_t k_in, uint32_t out_rows,
                                            uint32_t flags, uint32_t n_tiles) {
    const BhGsqRun *r_gu = &run_tbl[ent->run_gu];
    const BhGsqRun *r_dn = &run_tbl[ent->run_dn];
    const bool allow_sub64 = ((flags & BH_PF_MOE_FLAG_NO_SUB64) == 0u) &&
                             ((r_gu->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) != 0u) &&
                             (r_dn->k == 576u) && (n_tiles == 120u);
    uint32_t lim = allow_sub64 ? BH_PF_MOE_SUB_B_MAX : BH_PF_MOE_SUB_B;
    if (flags & BH_PF_MOE_FLAG_Y_L1) {
        const uint32_t max_s = ((out_rows >> 4) + n_tiles - 1u) / n_tiles;
        const bool y_bf16 = (flags & BH_PF_MOE_FLAG_Y_BF16) != 0u;
        const uint32_t y_sub = bh_pf_y_l1_sub_lim(num_tokens, max_s, k_in, y_bf16);
        if (y_sub < lim) lim = y_sub;
        if (!allow_sub64) {
            const uint32_t avail = BH_GATHER_BYTES - bh_pf_y_l1_bytes(num_tokens, max_s, y_bf16);
            const uint32_t gu_row_b = 2u * r_dn->k * 4u;
            while (lim > 8u) {
                const uint32_t need = ((lim * gu_row_b + 63u) & ~63u) + (((lim + 7u) >> 3) * k_in * 16u);
                if (need <= avail) break;
                lim -= 8u;
            }
        }
    }
    return lim ? lim : 1u;
}

[[gnu::noinline]] static PfSubCfg pf_moe_sub_cfg(const BhGsqRun *run_tbl, const BhPrefillMoeEntry *ent,
                                                 uint32_t off_cur, uint32_t num_tokens, uint32_t k_in,
                                                 uint32_t out_rows, uint32_t flags, uint32_t n_tiles) {
    PfSubCfg c{};
    const BhGsqRun *r_gu = &run_tbl[ent->run_gu];
    const BhGsqRun *r_dn = &run_tbl[ent->run_dn];
    c.gu_ksplit = (r_gu->format_flags & BH_RUN_FLAG_KSPLIT_5T3S) != 0u;
    const uint32_t n_ff_local = r_dn->k;
    const bool y_l1 = (flags & BH_PF_MOE_FLAG_Y_L1) != 0u;
    const uint32_t max_s = ((out_rows >> 4) + n_tiles - 1u) / n_tiles;
    const uint32_t y_l1_addr = y_l1 ? bh_pf_y_l1_addr(num_tokens, max_s, (flags & BH_PF_MOE_FLAG_Y_BF16) != 0u) : BH_L1_END;
    const uint32_t gather_avail = y_l1_addr - BH_GATHER_ADDR;
    c.sub_lim = pf_moe_entry_sub_lim(run_tbl, ent, num_tokens, k_in, out_rows, flags, n_tiles);
    const uint32_t rem = ent->n_tok - off_cur;
    c.cur_b = (rem < c.sub_lim) ? rem : c.sub_lim;
    const uint32_t g8 = (c.cur_b + 7u) >> 3;
    c.dist_swi = c.gu_ksplit && (c.cur_b >= 4u) && (n_ff_local == 576u) && (n_tiles == 120u) &&
                 (g8 * n_ff_local * 16u <= BH_INPUT_BYTES) && (g8 * k_in * 16u <= gather_avail);
    if (c.dist_swi) {
        c.x_dst_base = BH_GATHER_ADDR;
        c.x_dst_cap = gather_avail;
    } else if (y_l1) {
        const uint32_t gu_pad = (c.cur_b * 2u * n_ff_local * 4u + 63u) & ~63u;
        c.x_dst_base = BH_GATHER_ADDR + gu_pad;
        c.x_dst_cap = (y_l1_addr > c.x_dst_base) ? (y_l1_addr - c.x_dst_base) : 0u;
    } else {
        c.x_dst_base = BH_WIDE_IN_ADDR;
        c.x_dst_cap = BH_WIDE_IN_BYTES;
    }
    const bool par_x = (c.cur_b >= 4u) && (g8 * k_in * 16u <= c.x_dst_cap);
    c.x_mode = par_x ? ((c.cur_b >= 9u) ? 2u : 1u) : 0u;
    c.x_bytes = par_x ? (g8 * k_in * 16u) : (c.cur_b * k_in * 2u);
    return c;
}

static inline uint32_t pf_moe_tile_y_bytes(uint32_t strips, bool y_bf16) {
    return y_bf16 ? (((strips * 32u) + 63u) & ~63u) : (strips * 64u);
}

// M10a helper: Issue coalesced tile-local GDDR6 x reads into `stage_addr` using Read ID `rid` (can overlap with down FPU!).
static inline void prefill_issue_local_x_reads(
    uint32_t cur_b, uint32_t my_dram_coord, uint32_t my_x_base, uint32_t my_kc,
    uint32_t my_x_row_bytes, uint32_t tok_addr, uint32_t stage_addr, uint32_t rid) {
    if (my_kc == 0u || cur_b == 0u) return;
    const uint16_t *tok_ids = reinterpret_cast<const uint16_t *>(tok_addr);
    for (uint32_t b0 = 0u; b0 < cur_b;) {
        uint32_t b1 = b0 + 1u;
        while (b1 < cur_b && tok_ids[b1] == uint16_t(tok_ids[b1 - 1u] + 1u)) ++b1;
        const uint32_t run_len = b1 - b0;
        read_strip(my_dram_coord, my_x_base + uint32_t(tok_ids[b0]) * my_x_row_bytes,
                   run_len * my_x_row_bytes, stage_addr + b0 * my_x_row_bytes, rid);
        b0 = b1;
    }
}

// M8b/M9b/M10a helper: 120-tile parallel tile-local GDDR6 x gather + pack_km (or raw copy for cur_b<=3).
// When `prefetched == true`, GDDR6 reads were already issued on Read ID `rid` into `stage_addr` during down FPU!
[[gnu::noinline]] static void prefill_gather_local_x(
    uint32_t tile_idx, uint32_t cur_b, uint32_t k_in, uint32_t my_dram_coord, uint32_t my_x_base,
    uint32_t my_kc, uint32_t my_kt, uint32_t my_kt0, uint32_t my_x_row_bytes, uint32_t my_x_byte_off,
    uint32_t tok_addr, uint32_t x_dst_base, uint32_t x_dst_cap, uint32_t g_noc, uint32_t g_coord,
    bool prefetched = false, uint32_t stage_addr = BH_STAGE_ADDR, uint32_t rid = 0u) {
    if (my_kc == 0u || cur_b == 0u) return;
    if (!prefetched) {
        prefill_issue_local_x_reads(cur_b, my_dram_coord, my_x_base, my_kc, my_x_row_bytes, tok_addr, stage_addr, rid);
    }
    noc_wait_outstanding_id(rid);
    noc_reads_landed(0x52u);
    FENCE();

    const uint32_t g8 = (cur_b + 7u) >> 3;
    const bool par_x = (cur_b >= 4u) && (g8 * k_in * 16u <= x_dst_cap);
    if (par_x) {
        pack_km_bf16_sync(stage_addr, BH_OUTPUT_ADDR, my_kt, cur_b, my_x_row_bytes);
        const uint32_t slice_bytes = my_kt * g8 * 256u;
        const uint32_t dst_off = my_kt0 * g8 * 256u;
        if (tile_idx == 0u) {
            const uint32_t *__restrict__ s32 = reinterpret_cast<const uint32_t *>(BH_OUTPUT_ADDR);
            uint32_t *__restrict__ d32 = reinterpret_cast<uint32_t *>(x_dst_base + dst_off);
            const uint32_t words = slice_bytes >> 2;
            for (uint32_t i = 0u; i < words; i += 4u) {
                const uint32_t v0 = s32[i], v1 = s32[i + 1u], v2 = s32[i + 2u], v3 = s32[i + 3u];
                d32[i] = v0; d32[i + 1u] = v1; d32[i + 2u] = v2; d32[i + 3u] = v3;
            }
            FENCE_L1();
        } else {
            noc_write_bulk_on(g_noc, g_coord, x_dst_base + dst_off, BH_OUTPUT_ADDR, slice_bytes);
            noc_wait_writes_on(g_noc);
        }
    } else {
        const uint32_t in_stride = k_in * 2u;
        if (tile_idx == 0u) {
            const uint32_t words = my_x_row_bytes >> 2;
            for (uint32_t b = 0u; b < cur_b; ++b) {
                const uint32_t *__restrict__ s32 = reinterpret_cast<const uint32_t *>(stage_addr + b * my_x_row_bytes);
                uint32_t *__restrict__ d32 = reinterpret_cast<uint32_t *>(x_dst_base + b * in_stride + my_x_byte_off);
                for (uint32_t i = 0u; i < words; i += 4u) {
                    const uint32_t v0 = s32[i], v1 = s32[i + 1u], v2 = s32[i + 2u], v3 = s32[i + 3u];
                    d32[i] = v0; d32[i + 1u] = v1; d32[i + 2u] = v2; d32[i + 3u] = v3;
                }
            }
            FENCE_L1();
        } else {
            for (uint32_t b = 0u; b < cur_b; ++b) {
                noc_write_bulk_on(g_noc, g_coord, x_dst_base + b * in_stride + my_x_byte_off,
                                  stage_addr + b * my_x_row_bytes, my_x_row_bytes);
            }
            noc_wait_writes_on(g_noc);
        }
    }
}

// M8b/M9b/M10a helper: Down MVMUL (DRAM or L1-cached) + L1-resident Y or GDDR6 token-major Y scatter_acc_sm!
// When `y_l1_addr != 0u`, skips ALL GDDR6 Y reads & writes (5-core direct in-L1 scatter-accum)!
// When `w_dn_l1 != 0u && y_l1_addr != 0u`, overlaps next sub-batch GDDR6 x reads into BH_STAGE_ADDR+0x20000 behind down FPU!
[[gnu::noinline]] static bool prefill_exec_down_and_accum(
    const BhGsqRun *r_dn, uint32_t dram_delta_dn, uint32_t my_dram_coord, uint32_t my_y_base, bool y_bf16,
    uint32_t cur_b, uint32_t h_send_addr, uint32_t h_mode, uint32_t cur_tok_addr, uint32_t cur_wt_addr,
    uint32_t y_l1_addr, uint32_t w_dn_l1, bool prefetch_nxt_x, uint32_t nxt_b, uint32_t my_x_base,
    uint32_t my_kc, uint32_t my_x_row_bytes, uint32_t nxt_tok_addr) {
    const uint32_t my_strips = r_dn->strips;
    bool did_prefetch_x = false;
    if (my_strips == 0u || cur_b == 0u) {
        if (prefetch_nxt_x && my_kc > 0u && nxt_b > 0u && (nxt_b * my_x_row_bytes <= BH_STAGE_BYTES)) {
            prefill_issue_local_x_reads(nxt_b, my_dram_coord, my_x_base, my_kc, my_x_row_bytes,
                                        nxt_tok_addr, BH_STAGE_ADDR + 2u * BH_STAGE_BYTES, 1u);
            did_prefetch_x = true;
        }
        return did_prefetch_x;
    }

    const bool use_l1_km = (w_dn_l1 != 0u) && (cur_b >= 9u) && (h_mode == 2u);
    if (use_l1_km && y_l1_addr != 0u && prefetch_nxt_x && my_kc > 0u && nxt_b > 0u &&
        (nxt_b * my_x_row_bytes <= BH_STAGE_BYTES)) {
        // Hide 100% of next sub-batch's random GDDR6 x reads behind down FPU + L1 Y scatter-accum!
        prefill_issue_local_x_reads(nxt_b, my_dram_coord, my_x_base, my_kc, my_x_row_bytes,
                                    nxt_tok_addr, BH_STAGE_ADDR + 2u * BH_STAGE_BYTES, 1u);
        did_prefetch_x = true;
    }

    if (cur_b <= 1u)       matvec_mixed_run(r_dn, dram_delta_dn, true, h_send_addr);
    else if (use_l1_km)    matvec_mixed_run_km_packed_l1(r_dn, w_dn_l1, cur_b, h_send_addr, true);
    else if (h_mode == 2u) matvec_mixed_run_km_packed(r_dn, dram_delta_dn, cur_b, h_send_addr, true);
    else if (h_mode == 1u) matvec_mixed_run_packed8(r_dn, dram_delta_dn, cur_b, h_send_addr, nullptr,
                                                    BH_OUTPUT_ADDR + BH_OUTPUT_BYTES - 512u, 0u, true);
    else                   matvec_mixed_run_batch(r_dn, dram_delta_dn, cur_b, h_send_addr);

    const bool dn_is_bs = (cur_b >= 2u && h_mode == 0u);
    if (y_l1_addr != 0u) {
        // M10a: Direct 5-core in-place L1 scatter-accumulate — ZERO GDDR6 RMW traffic!
        scatter_acc_sm_sync(BH_OUTPUT_ADDR, y_l1_addr, my_strips, cur_b, cur_wt_addr, dn_is_bs, y_bf16, cur_tok_addr);
        return did_prefetch_x;
    }

    const uint32_t tile_y_bytes = pf_moe_tile_y_bytes(my_strips, y_bf16);
    const uint16_t *tok_ids = reinterpret_cast<const uint16_t *>(cur_tok_addr);

    // Legacy GDDR6 Y path: coalesced token-major y read into BH_STAGE_ADDR -> 5-core scatter_acc_sm -> writeback
    for (uint32_t b0 = 0u; b0 < cur_b;) {
        uint32_t b1 = b0 + 1u;
        while (b1 < cur_b && tok_ids[b1] == uint16_t(tok_ids[b1 - 1u] + 1u)) ++b1;
        const uint32_t run_len = b1 - b0;
        read_strip(my_dram_coord, my_y_base + uint32_t(tok_ids[b0]) * tile_y_bytes,
                   run_len * tile_y_bytes, BH_STAGE_ADDR + b0 * tile_y_bytes, 0u);
        b0 = b1;
    }
    noc_wait_outstanding_id(0u);
    noc_reads_landed(0x53u);
    FENCE();

    scatter_acc_sm_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, my_strips, cur_b, cur_wt_addr, dn_is_bs, y_bf16);

    for (uint32_t b0 = 0u; b0 < cur_b;) {
        uint32_t b1 = b0 + 1u;
        while (b1 < cur_b && tok_ids[b1] == uint16_t(tok_ids[b1 - 1u] + 1u)) ++b1;
        const uint32_t run_len = b1 - b0;
        noc_write_bulk(my_dram_coord, my_y_base + uint32_t(tok_ids[b0]) * tile_y_bytes,
                       BH_STAGE_ADDR + b0 * tile_y_bytes, run_len * tile_y_bytes);
        b0 = b1;
    }
    noc_wait_writes();
    return false;
}

// M9b helper: Read nb tokens of tile-major y (FP32 or 64B-aligned BF16) and prepare contiguous BF16 [nb][my_strips*32B].
[[gnu::noinline]] static uint32_t prefill_load_dl_bf16(uint32_t my_dram_coord, uint32_t my_y_base,
                                                       uint32_t my_strips, bool y_bf16, uint32_t tb0, uint32_t nb) {
    const uint32_t tile_y_bytes = pf_moe_tile_y_bytes(my_strips, y_bf16);
    read_strip(my_dram_coord, my_y_base + tb0 * tile_y_bytes, nb * tile_y_bytes, BH_OUTPUT_ADDR, 0u);
    noc_wait_outstanding_id(0u);
    noc_reads_landed(0x54u);
    if (!y_bf16) {
        convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, nb * my_strips * 16u);
        return BH_STAGE_ADDR;
    }
    FENCE();
    const uint32_t raw_row_bytes = my_strips * 32u;
    if (tile_y_bytes == raw_row_bytes) {
        return BH_OUTPUT_ADDR;
    }
    const uint32_t stride_u32 = tile_y_bytes >> 2;
    const uint32_t raw_u32 = raw_row_bytes >> 2;
    const uint32_t *__restrict__ s32 = reinterpret_cast<const uint32_t *>(BH_OUTPUT_ADDR);
    uint32_t *__restrict__ d32 = reinterpret_cast<uint32_t *>(BH_STAGE_ADDR);
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint32_t *__restrict__ sr = s32 + b * stride_u32;
        uint32_t *__restrict__ dr = d32 + b * raw_u32;
        for (uint32_t i = 0u; i < raw_u32; i += 4u) {
            const uint32_t v0 = sr[i], v1 = sr[i + 1u], v2 = sr[i + 2u], v3 = sr[i + 3u];
            dr[i] = v0; dr[i + 1u] = v1; dr[i + 2u] = v2; dr[i + 3u] = v3;
        }
    }
    FENCE_L1();
    return BH_STAGE_ADDR;
}

// M8b/M9b: GDDR6-resident prefill MoE layer — Tile 0 master.
// M9b upgrades: (1) SUB_B=64 on routed dist_swi experts (x_km in BH_GATHER, h_pack in BH_INPUT, BH_PF64_* slots),
// (2) BH_PF_MOE_FLAG_Y_BF16 64B-aligned BF16 GDDR6 y accumulator (1600 B/t/ch -> T<=2816 single slab in 8 MiB/ch!).
[[gnu::noinline]] static void exec_prefill_moe_master(uint32_t seq, uint32_t n_tiles) {
    const uint64_t t_all0 = wall_clock64();
    uint64_t cy_x = 0ull, cy_gu = 0ull, cy_swi = 0ull, cy_dn = 0ull, cy_dl = 0ull;

    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const uint32_t pcie_coord = PHYS_RD32(BH_HOST_PCIE_COORD_ADDR);
    const uint64_t dma_base = (uint64_t(PHYS_RD32(BH_HOST_DMA_HI_ADDR)) << 32) | PHYS_RD32(BH_HOST_DMA_LO_ADDR);

    if (dma_base != 0ull) {
        noc_read_wide_bulk(pcie_coord, dma_base + BH_DMA_CMD_OFFSET, BH_MOE_CMD_ADDR, sizeof(BhPrefillMoeHeader));
    }
    const BhPrefillMoeHeader *hdr = reinterpret_cast<const BhPrefillMoeHeader *>(BH_MOE_CMD_ADDR);
    const uint32_t num_tokens = hdr->num_tokens;
    const uint32_t num_experts = hdr->num_experts;
    const uint32_t k_in = hdr->k_in;
    const uint32_t out_rows = hdr->out_rows;
    const uint32_t swiglu_lim_bits = hdr->swiglu_lim_bits;
    const uint32_t flags = hdr->flags;
    const bool y_bf16 = (flags & BH_PF_MOE_FLAG_Y_BF16) != 0u;
    const bool y_l1 = (flags & BH_PF_MOE_FLAG_Y_L1) != 0u;
    const bool no_wcache = (flags & BH_PF_MOE_FLAG_NO_WCACHE) != 0u;
    const uint32_t dram_base = hdr->dram_scratch_base;
    const uint32_t y_dram_off = hdr->y_dram_off;
    const uint32_t entries_dram_off = hdr->entries_dram_off;
    const uint32_t tok_ids_dram_off = hdr->tok_ids_dram_off;
    const uint32_t weights_dram_off = hdr->weights_dram_off;
    if (!num_tokens || !out_rows || num_experts > BH_PF_MOE_MAX_EXPERTS) {
        return;
    }

    const uint32_t *dram_coords = reinterpret_cast<const uint32_t *>(BH_DRAM_COORDS_ADDR);
    const uint32_t ch0_coord = dram_coords[0];
    const uint32_t entries_l1 = BH_MOE_CMD_ADDR + 64u;
    const uint32_t entries_bytes = num_experts * uint32_t(sizeof(BhPrefillMoeEntry));
    if (entries_bytes > 0u) {
        const uint32_t rd_bytes = (entries_bytes + 63u) & ~63u;
        read_strip(ch0_coord, dram_base + entries_dram_off, rd_bytes, entries_l1, 0u);
        noc_wait_outstanding_id(0u);
        noc_reads_landed(0x51u);
        FENCE();
    }
    const BhPrefillMoeEntry *entries = reinterpret_cast<const BhPrefillMoeEntry *>(entries_l1);

    uint32_t total_subs = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        if (entries[e].n_tok > 0u) {
            const uint32_t slim = pf_moe_entry_sub_lim(run_tbl, &entries[e], num_tokens, k_in, out_rows, flags, n_tiles);
            total_subs += (entries[e].n_tok + slim - 1u) / slim;
        }
    }
    const uint32_t dl_half = bh_pf_dl_half_bytes(num_tokens, out_rows, n_tiles, flags);
    const uint32_t burst_t = bh_pf_dl_burst_t(num_tokens, out_rows, n_tiles, flags);
    const bool skip_read = (flags & BH_PF_MOE_FLAG_SKIP_READ) != 0u;
    const uint32_t num_bursts = skip_read ? 0u : ((num_tokens + burst_t - 1u) / burst_t);

    const uint32_t sync_base = g_moe_sync_seq;
    g_moe_sync_seq += 1u + 3u + total_subs * 4u + num_bursts * 2u + 8u;
    PHYS_WR32(BH_MOE_CMD_ADDR + 44u, sync_base); // BhPrefillMoeHeader::sync_base
    FENCE_L1();

    const uint32_t cmd_bytes = 64u + entries_bytes;
    PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_PREFILL_MOE);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, cmd_bytes);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
    FENCE_L1();
    tree_bcast_master(n_tiles, BH_MOE_CMD_ADDR, cmd_bytes, 0u, 0u, BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);

    const uint32_t total_strips = out_rows >> 4;
    const uint32_t base_s = total_strips / n_tiles;
    const uint32_t rem_s = total_strips - base_s * n_tiles;
    const uint32_t max_s = (total_strips + n_tiles - 1u) / n_tiles;
    const uint32_t my_strips = base_s + (0u < rem_s ? 1u : 0u);
    const uint32_t my_dram_coord = PHYS_RD32(BH_OWN_DRAM_COORD_ADDR);
    const uint32_t my_tile_y_bytes = pf_moe_tile_y_bytes(my_strips, y_bf16);
    const uint32_t my_y_base = dram_base + y_dram_off; // Tile 0 has ch_y_row_prefix == 0
    const uint32_t my_y_l1_addr = y_l1 ? bh_pf_y_l1_addr(num_tokens, max_s, y_bf16) : 0u;

    const uint32_t k_chunks = k_in >> 5;
    const uint32_t kc_base = k_chunks / n_tiles;
    const uint32_t kc_rem = k_chunks - kc_base * n_tiles;
    const uint32_t my_kc = kc_base + (0u < kc_rem ? 1u : 0u);
    const uint32_t my_kt = my_kc << 1;
    const uint32_t my_x_row_bytes = my_kc << 6;
    const uint32_t my_x_base = dram_base; // Tile 0 has ch_kc_prefix == 0

    uint32_t sync_cur = sync_base;
    const uint32_t tok_zero = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

    if ((flags & BH_PF_MOE_FLAG_ACCUM_ADD) == 0u && my_strips > 0u) {
        if (y_l1) {
            const uint32_t words = (num_tokens * my_strips * (y_bf16 ? 8u : 16u));
            uint32_t *z32 = reinterpret_cast<uint32_t *>(my_y_l1_addr);
            uint32_t i = 0u;
            for (; i + 4u <= words; i += 4u) {
                z32[i + 0u] = 0u; z32[i + 1u] = 0u; z32[i + 2u] = 0u; z32[i + 3u] = 0u;
            }
            for (; i < words; ++i) z32[i] = 0u;
            FENCE_L1();
        } else {
            const uint32_t my_y_bytes = num_tokens * my_tile_y_bytes;
            constexpr uint32_t kZeroChunk = 16384u;
            const uint32_t zbytes = (my_y_bytes < kZeroChunk) ? my_y_bytes : kZeroChunk;
            uint32_t *z32 = reinterpret_cast<uint32_t *>(BH_STAGE_ADDR);
            for (uint32_t i = 0u; i < (zbytes >> 2); ++i) z32[i] = 0u;
            FENCE_L1();
            for (uint32_t off = 0u; off < my_y_bytes; off += kZeroChunk) {
                const uint32_t rem = my_y_bytes - off;
                const uint32_t sz = (rem < kZeroChunk) ? rem : kZeroChunk;
                noc_write_bulk(my_dram_coord, my_y_base + off, BH_STAGE_ADDR, sz);
            }
            noc_wait_writes();
        }
    }
    for (uint32_t t = 1u; t < n_tiles; ++t) {
        const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u + 4u;
        BH_WAIT(PHYS_RD32(slot) == tok_zero, 0x10000000u, 0xBADD0000u | (t & 0xFFu));
    }
    FENCE_L1();

    auto load_tok_wt = [&](uint32_t pair_idx, uint32_t cur_b, uint32_t tok_dst, uint32_t wt_dst) {
        const uint32_t raw_tok = dram_base + tok_ids_dram_off + pair_idx * 2u;
        const uint32_t al_tok = raw_tok & ~63u;
        const uint32_t tok_skip = raw_tok - al_tok;
        const uint32_t al_tok_bytes = ((tok_skip + cur_b * 2u) + 63u) & ~63u;

        const uint32_t raw_wt = dram_base + weights_dram_off + pair_idx * 4u;
        const uint32_t al_wt = raw_wt & ~63u;
        const uint32_t wt_skip = raw_wt - al_wt;
        const uint32_t al_wt_bytes = ((wt_skip + cur_b * 4u) + 63u) & ~63u;

        read_strip(ch0_coord, al_tok, al_tok_bytes, BH_STAGE_ADDR, 0u);
        read_strip(ch0_coord, al_wt, al_wt_bytes, BH_STAGE_ADDR + 256u, 0u);
        noc_wait_outstanding_id(0u);
        noc_reads_landed(0x52u);
        FENCE();

        const uint16_t *src_tok = reinterpret_cast<const uint16_t *>(BH_STAGE_ADDR + tok_skip);
        uint16_t *dst_tok = reinterpret_cast<uint16_t *>(tok_dst);
        for (uint32_t b = 0u; b < cur_b; ++b) dst_tok[b] = src_tok[b];

        const float *src_wt = reinterpret_cast<const float *>(BH_STAGE_ADDR + 256u + wt_skip);
        float *dst_wt = reinterpret_cast<float *>(wt_dst);
        for (uint32_t b = 0u; b < cur_b; ++b) dst_wt[b] = src_wt[b];
        FENCE_L1();
    };

    auto next_sub_pos = [&](uint32_t &e_idx, uint32_t &tok_off) -> bool {
        tok_off += pf_moe_entry_sub_lim(run_tbl, &entries[e_idx], num_tokens, k_in, out_rows, flags, n_tiles);
        if (tok_off < entries[e_idx].n_tok) return true;
        tok_off = 0u;
        for (++e_idx; e_idx < num_experts; ++e_idx) {
            if (entries[e_idx].n_tok > 0u) return true;
        }
        return false;
    };

    uint32_t e_cur = 0u, off_cur = 0u;
    while (e_cur < num_experts && entries[e_cur].n_tok == 0u) ++e_cur;

    if (e_cur < num_experts) {
        // Prime sub 0 into 64-tok slot 0 (BH_PF64_TOK0_ADDR / BH_PF64_WT0_ADDR = 384 B contiguous)
        const uint64_t tx0_p = wall_clock64();
        const PfSubCfg sc0 = pf_moe_sub_cfg(run_tbl, &entries[e_cur], off_cur, num_tokens, k_in, out_rows, flags, n_tiles);
        const uint32_t tok_meta0  = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_xpack0 = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_in0    = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

        load_tok_wt(entries[e_cur].pair_offset + off_cur, sc0.cur_b, BH_PF64_TOK0_ADDR, BH_PF64_WT0_ADDR);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_meta0);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, sc0.x_mode);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, sc0.x_bytes);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, sc0.cur_b);
        FENCE_L1();
        tree_bcast_master(n_tiles, BH_PF64_TOK0_ADDR, 384u, 0u, 0u, BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);

        prefill_gather_local_x(0u, sc0.cur_b, k_in, my_dram_coord, my_x_base, my_kc, my_kt, 0u,
                               my_x_row_bytes, 0u, BH_PF64_TOK0_ADDR, sc0.x_dst_base, sc0.x_dst_cap, NOC0_BASE, 0u);
        for (uint32_t t = 1u; t < n_tiles; ++t) {
            const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u + 4u;
            BH_WAIT(PHYS_RD32(slot) == tok_xpack0, 0x10000000u, 0xBADD1800u | (t & 0xFFu));
        }
        FENCE_L1();
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_in0);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, sc0.x_mode);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, sc0.x_bytes);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, sc0.cur_b);
        FENCE_L1();
        tree_bcast_master(n_tiles, sc0.x_dst_base, sc0.x_bytes, 0u, 0u, BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
        cy_x += (wall_clock64() - tx0_p);

        uint32_t cached_gu_e = 0xFFFFFFFFu;
        uint32_t cached_dn_e = 0xFFFFFFFFu;
        uint32_t sub = 0u;
        for (;; ++sub) {
            const BhPrefillMoeEntry *ent = &entries[e_cur];
            const BhGsqRun *r_gu = &run_tbl[ent->run_gu];
            const BhGsqRun *r_dn = &run_tbl[ent->run_dn];
            const PfSubCfg sc = pf_moe_sub_cfg(run_tbl, ent, off_cur, num_tokens, k_in, out_rows, flags, n_tiles);
            const bool multi_sub = (ent->n_tok > sc.sub_lim);
            uint32_t w_gu_l1 = 0u;
            if (!no_wcache && multi_sub && sc.cur_b >= 9u && sc.x_mode == 2u) {
                if (sc.gu_ksplit ? pf_ksplit_5t3s_can_cache(r_gu)
                                 : (pf_run_l1_bytes(r_gu) > 0u && pf_run_l1_bytes(r_gu) <= PF_W_CACHE_CAP)) {
                    if (cached_gu_e != e_cur) {
                        if (sc.gu_ksplit) prefetch_ksplit_5t3s_to_l1(r_gu, ent->dram_delta_gu, 0u, PF_W_GU_CACHE);
                        else              prefetch_run_to_l1(r_gu, ent->dram_delta_gu, PF_W_GU_CACHE);
                        cached_gu_e = e_cur;
                    }
                    w_gu_l1 = PF_W_GU_CACHE;
                }
            }
            const uint32_t cur_b = sc.cur_b;
            const uint32_t g8 = (cur_b + 7u) >> 3;
            const uint32_t x_mode = sc.x_mode;
            const uint32_t n_ff_local = r_dn->k;
            const uint32_t gu_stride_bytes = 2u * n_ff_local * 4u;
            const uint32_t gu_total_strips = (2u * n_ff_local) >> 4;
            const uint32_t gu_active_tiles = (gu_total_strips < n_tiles) ? gu_total_strips : n_tiles;
            const uint32_t ent_lim_bits = (ent->flags & BH_MOE_ENTRY_FLAG_NO_CLAMP) ? 0u : swiglu_lim_bits;

            uint32_t e_nxt = e_cur, off_nxt = off_cur;
            const bool has_nxt = next_sub_pos(e_nxt, off_nxt);
            const uint32_t cur_slot = sub & 1u;
            const uint32_t cur_tok_addr = cur_slot ? BH_PF64_TOK1_ADDR : BH_PF64_TOK0_ADDR;
            const uint32_t cur_wt_addr  = cur_slot ? BH_PF64_WT1_ADDR  : BH_PF64_WT0_ADDR;
            const uint32_t nxt_tok_addr = cur_slot ? BH_PF64_TOK0_ADDR : BH_PF64_TOK1_ADDR;
            const uint32_t nxt_wt_addr  = cur_slot ? BH_PF64_WT0_ADDR  : BH_PF64_WT1_ADDR;

            const uint32_t tok_gu = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
            const uint32_t tok_h  = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

            const uint64_t tgu0 = wall_clock64();
            constexpr uint32_t h_raw_addr = BH_INPUT_ADDR;
            constexpr uint32_t h_pack_dist_addr = BH_INPUT_ADDR; // Full 96 KiB (holds 72 KiB at SUB_B=64!)
            constexpr uint32_t pf_up_addr = BH_OUTPUT_ADDR + 0x4000u;   // Disjoint from exec_ksplit_5t3s p0/p1/tmp8 at B=64!
            constexpr uint32_t pf_hout_addr = BH_OUTPUT_ADDR + 0x5000u; // 2 KiB BF16 SwiGLU output for B<=64
            const uint32_t h_stride = n_ff_local * 2u;
            uint32_t h_mode = 0u;
            uint32_t h_send_addr = h_raw_addr;
            uint32_t h_send_bytes = cur_b * h_stride;

            if (sc.dist_swi) {
                (void)exec_ksplit_5t3s(r_gu, ent->dram_delta_gu, 0u, cur_b, sc.x_dst_base,
                                       x_mode == 1u, nullptr, BH_MOE_TMP8_ADDR, x_mode == 2u, w_gu_l1);
                const uint64_t tsw0 = wall_clock64();
                cy_gu += (tsw0 - tgu0);

                BH_WAIT(PHYS_RD32(BH_STEAL_SYNC_ADDR) == tok_gu, 0x10000000u, 0xBADD2500u);
                FENCE();
                const uint32_t pad4 = (cur_b + 3u) & ~3u;
                const uint32_t pad_rows = g8 << 3;
                if (pad4 > cur_b) {
                    uint32_t *g32 = reinterpret_cast<uint32_t *>(BH_OUTPUT_ADDR + cur_b * 64u);
                    uint32_t *u32 = reinterpret_cast<uint32_t *>(pf_up_addr + cur_b * 64u);
                    const uint32_t zw = (pad4 - cur_b) * 16u;
                    for (uint32_t i = 0u; i < zw; ++i) { g32[i] = 0u; u32[i] = 0u; }
                    FENCE_L1();
                }
                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
                sfpu_swiglu_vec_bf16_core(BH_OUTPUT_ADDR, pf_up_addr, pf_hout_addr, pad4 * 16u, ent_lim_bits);
                sfpu_swiglu_restore_mvmul_state();
                if (pad_rows > cur_b) {
                    uint32_t *hz = reinterpret_cast<uint32_t *>(pf_hout_addr + cur_b * 32u);
                    const uint32_t zw = (pad_rows - cur_b) * 8u;
                    for (uint32_t i = 0u; i < zw; ++i) hz[i] = 0u;
                }
                const uint32_t h_slice_bytes = g8 * 256u;
                const uint32_t *__restrict__ s32 = reinterpret_cast<const uint32_t *>(pf_hout_addr);
                uint32_t *__restrict__ d32 = reinterpret_cast<uint32_t *>(h_pack_dist_addr);
                const uint32_t words = h_slice_bytes >> 2;
                for (uint32_t i = 0u; i < words; i += 4u) {
                    const uint32_t v0 = s32[i], v1 = s32[i + 1u], v2 = s32[i + 2u], v3 = s32[i + 3u];
                    d32[i] = v0; d32[i + 1u] = v1; d32[i + 2u] = v2; d32[i + 3u] = v3;
                }
                if (has_nxt) {
                    const uint32_t nlim = pf_moe_entry_sub_lim(run_tbl, &entries[e_nxt], num_tokens, k_in, out_rows, flags, n_tiles);
                    const uint32_t nxt_b = ((entries[e_nxt].n_tok - off_nxt) < nlim)
                                               ? (entries[e_nxt].n_tok - off_nxt) : nlim;
                    load_tok_wt(entries[e_nxt].pair_offset + off_nxt, nxt_b, nxt_tok_addr, nxt_wt_addr);
                }
                for (uint32_t t = 1u; t < 60u; ++t) {
                    const uint32_t role = t % 5u;
                    if (role == 1u || role == 3u) continue;
                    const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u;
                    BH_WAIT(PHYS_RD32(slot) == tok_gu, 0x10000000u, 0xBADD2000u | (t & 0xFFu));
                }
                FENCE_L1();
                h_mode = (cur_b >= 9u) ? 2u : 1u;
                h_send_addr = h_pack_dist_addr;
                h_send_bytes = 36u * h_slice_bytes;

                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 0u, tok_h);
                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 4u, h_send_bytes);
                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 8u, h_send_addr);
                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 12u, h_mode);
                FENCE_L1();
                tree_bcast_master(n_tiles, h_send_addr, h_send_bytes,
                                  has_nxt ? nxt_tok_addr : 0u, has_nxt ? 384u : 0u,
                                  BH_MOE_SYNC_ADDR, BH_MOE_SYNC_BUF_ADDR);
                cy_swi += (wall_clock64() - tsw0);
            } else {
                if (sc.gu_ksplit) {
                    const bool owner = exec_ksplit_5t3s(r_gu, ent->dram_delta_gu, 0u, cur_b, sc.x_dst_base,
                                                        x_mode == 1u, nullptr, BH_MOE_TMP8_ADDR, x_mode == 2u, w_gu_l1);
                    if (owner) {
                        for (uint32_t b = 0u; b < cur_b; ++b) {
                            const uint32_t *src = reinterpret_cast<const uint32_t *>(BH_OUTPUT_ADDR + b * 64u);
                            uint32_t *dst = reinterpret_cast<uint32_t *>(BH_GATHER_ADDR + b * gu_stride_bytes + r_gu->output_offset * 4u);
                            for (uint32_t i = 0u; i < 16u; ++i) dst[i] = src[i];
                        }
                    }
                } else if (r_gu->strips > 0u) {
                    const uint32_t words = r_gu->strips * 16u;
                    if (cur_b <= 1u) {
                        matvec_mixed_run(r_gu, ent->dram_delta_gu, true, sc.x_dst_base);
                        const uint32_t *src = reinterpret_cast<const uint32_t *>(BH_OUTPUT_ADDR);
                        uint32_t *dst = reinterpret_cast<uint32_t *>(BH_GATHER_ADDR + r_gu->output_offset * 4u);
                        for (uint32_t i = 0u; i < words; ++i) dst[i] = src[i];
                    } else {
                        if (x_mode == 2u && w_gu_l1 != 0u) matvec_mixed_run_km_packed_l1(r_gu, w_gu_l1, cur_b, sc.x_dst_base);
                        else if (x_mode == 2u) matvec_mixed_run_km_packed(r_gu, ent->dram_delta_gu, cur_b, sc.x_dst_base);
                        else if (x_mode == 1u) matvec_mixed_run_packed8(r_gu, ent->dram_delta_gu, cur_b, sc.x_dst_base);
                        else                   matvec_mixed_run_batch(r_gu, ent->dram_delta_gu, cur_b, sc.x_dst_base);
                        for (uint32_t b = 0u; b < cur_b; ++b) {
                            const uint32_t *src = reinterpret_cast<const uint32_t *>(BH_OUTPUT_ADDR + b * r_gu->strips * 64u);
                            uint32_t *dst = reinterpret_cast<uint32_t *>(BH_GATHER_ADDR + b * gu_stride_bytes + r_gu->output_offset * 4u);
                            for (uint32_t i = 0u; i < words; ++i) dst[i] = src[i];
                        }
                    }
                }
                if (sc.gu_ksplit) {
                    for (uint32_t t = 1u; t < n_tiles; ++t) {
                        const uint32_t role = t % 5u;
                        if (role == 1u || role == 3u) continue;
                        const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u;
                        BH_WAIT(PHYS_RD32(slot) == tok_gu, 0x10000000u, 0xBADD2000u | (t & 0xFFu));
                    }
                } else {
                    for (uint32_t t = 1u; t < gu_active_tiles; ++t) {
                        const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u;
                        BH_WAIT(PHYS_RD32(slot) == tok_gu, 0x10000000u, 0xBADD2000u | (t & 0xFFu));
                    }
                }
                FENCE_L1();
                const uint64_t tsw0 = wall_clock64();
                cy_gu += (tsw0 - tgu0);

                wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
                for (uint32_t b = 0u; b < cur_b; ++b) {
                    const uint32_t g_addr = BH_GATHER_ADDR + b * gu_stride_bytes;
                    sfpu_swiglu_vec_bf16_core(g_addr, g_addr + n_ff_local * 4u, h_raw_addr + b * h_stride,
                                              n_ff_local, ent_lim_bits);
                }
                sfpu_swiglu_restore_mvmul_state();
                const uint32_t h_pack_std_addr = (h_raw_addr + cur_b * h_stride + 63u) & ~63u;
                const uint32_t h_pack_std_bytes = g8 * n_ff_local * 16u;
                if (cur_b >= 4u && h_pack_std_addr + h_pack_std_bytes <= BH_INPUT_ADDR + BH_INPUT_BYTES) {
                    h_mode = (cur_b >= 9u) ? 2u : 1u;
                    h_send_addr = h_pack_std_addr;
                    h_send_bytes = h_pack_std_bytes;
                    pack_km_bf16_sync(h_raw_addr, h_pack_std_addr, n_ff_local >> 4, cur_b, h_stride);
                }
                if (has_nxt) {
                    const uint32_t nlim = pf_moe_entry_sub_lim(run_tbl, &entries[e_nxt], num_tokens, k_in, out_rows, flags, n_tiles);
                    const uint32_t nxt_b = ((entries[e_nxt].n_tok - off_nxt) < nlim)
                                               ? (entries[e_nxt].n_tok - off_nxt) : nlim;
                    load_tok_wt(entries[e_nxt].pair_offset + off_nxt, nxt_b, nxt_tok_addr, nxt_wt_addr);
                }

                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 0u, tok_h);
                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 4u, h_send_bytes);
                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 8u, h_send_addr);
                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 12u, h_mode);
                FENCE_L1();
                tree_bcast_master(n_tiles, h_send_addr, h_send_bytes,
                                  has_nxt ? nxt_tok_addr : 0u, has_nxt ? 384u : 0u,
                                  BH_MOE_SYNC_ADDR, BH_MOE_SYNC_BUF_ADDR);
                cy_swi += (wall_clock64() - tsw0);
            }

            // Step D: down on Tile 0 (L1 weight cache + L1 Y scatter-accum + overlapped x[sub+1] prefetch!)
            const uint64_t tdn0 = wall_clock64();
            const PfSubCfg sc_n = has_nxt
                                      ? pf_moe_sub_cfg(run_tbl, &entries[e_nxt], off_nxt, num_tokens, k_in, out_rows, flags, n_tiles)
                                      : PfSubCfg{};
            uint32_t w_dn_l1 = 0u;
            if (!no_wcache && cur_b >= 9u && h_mode == 2u && (multi_sub || (y_l1 && has_nxt))) {
                const uint32_t dn_l1_b = pf_run_l1_bytes(r_dn);
                if (dn_l1_b > 0u && dn_l1_b <= PF_W_CACHE_CAP) {
                    if (cached_dn_e != e_cur) {
                        prefetch_run_to_l1(r_dn, ent->dram_delta_dn, PF_W_DN_CACHE);
                        cached_dn_e = e_cur;
                    }
                    w_dn_l1 = PF_W_DN_CACHE;
                }
            }
            const bool did_pf_x = prefill_exec_down_and_accum(
                r_dn, ent->dram_delta_dn, my_dram_coord, my_y_base, y_bf16,
                cur_b, h_send_addr, h_mode, cur_tok_addr, cur_wt_addr,
                my_y_l1_addr, w_dn_l1, has_nxt, sc_n.cur_b, my_x_base, my_kc, my_x_row_bytes, nxt_tok_addr);
            const uint64_t tx_n0 = wall_clock64();
            cy_dn += (tx_n0 - tdn0);

            // Step E: Immediately gather local x[sub+1] + collapse tok_sub_dn & tok_x_pack into 1 barrier!
            if (has_nxt) {
                const uint32_t tok_xpack = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
                const uint32_t tok_sub_in = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

                prefill_gather_local_x(0u, sc_n.cur_b, k_in, my_dram_coord, my_x_base, my_kc, my_kt, 0u,
                                       my_x_row_bytes, 0u, nxt_tok_addr, sc_n.x_dst_base, sc_n.x_dst_cap, NOC0_BASE, 0u,
                                       did_pf_x, did_pf_x ? (BH_STAGE_ADDR + 2u * BH_STAGE_BYTES) : BH_STAGE_ADDR,
                                       did_pf_x ? 1u : 0u);
                for (uint32_t t = 1u; t < n_tiles; ++t) {
                    const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u + 4u;
                    BH_WAIT(PHYS_RD32(slot) == tok_xpack, 0x10000000u, 0xBADD1800u | (t & 0xFFu));
                }
                FENCE_L1();
                PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_sub_in);
                PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, sc_n.x_mode);
                PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, sc_n.x_bytes);
                PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, sc_n.cur_b);
                FENCE_L1();
                tree_bcast_master(n_tiles, sc_n.x_dst_base, sc_n.x_bytes, 0u, 0u,
                                  BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
                cy_x += (wall_clock64() - tx_n0);
                e_cur = e_nxt;
                off_cur = off_nxt;
            } else {
                const uint32_t tok_sub_dn = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
                for (uint32_t t = 1u; t < n_tiles; ++t) {
                    const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u + 4u;
                    BH_WAIT(PHYS_RD32(slot) == tok_sub_dn, 0x10000000u, 0xBADD3000u | (t & 0xFFu));
                }
                FENCE_L1();
                break;
            }
        }
    }

    // Step F: Final double-buffered 1-bulk-packet/tile strip-major BF16 DMA download (zero FP32->BF16 when y_bf16!)
    const uint64_t tdl0 = wall_clock64();
    if (!skip_read && num_bursts > 0u) {
        const uint32_t out_stride_bytes = out_rows * 2u;
        const uint32_t dl_sync_base = sync_cur;
        sync_cur += num_bursts * 2u;
        auto dl_go_tok = [&](uint32_t b_idx) { return 0x80000000u | ((dl_sync_base + b_idx * 2u + 1u) & 0x7FFFFFFFu); };
        auto dl_dn_tok = [&](uint32_t b_idx) { return 0x80000000u | ((dl_sync_base + b_idx * 2u + 2u) & 0x7FFFFFFFu); };
        const bool direct_dma = (dma_base != 0ull) && ((flags & BH_PF_MOE_FLAG_DIRECT_DMA) != 0u);
        const uint32_t g_dst_odd = y_l1 ? (BH_GATHER_ADDR + dl_half) : BH_WIDE_IN_ADDR;
        auto fire_dl_go = [&](uint32_t b_idx) {
            const uint32_t tb = b_idx * burst_t;
            const uint32_t n = ((num_tokens - tb) < burst_t) ? (num_tokens - tb) : burst_t;
            const uint32_t g_dst = direct_dma
                                       ? ((b_idx & 1u) ? 0x60000u : 0x00000u)
                                       : ((dma_base != 0ull && (b_idx & 1u) != 0u) ? g_dst_odd : BH_GATHER_ADDR);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, dl_go_tok(b_idx));
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, tb);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, n);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, g_dst);
            FENCE_L1();
            tree_bcast_master(n_tiles, 0u, 0u, 0u, 0u, BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
        };

        if (dma_base != 0ull && !direct_dma) {
            fire_dl_go(0u);
        }
        for (uint32_t burst = 0u; burst < num_bursts; ++burst) {
            const uint32_t tb0 = burst * burst_t;
            const uint32_t nb = ((num_tokens - tb0) < burst_t) ? (num_tokens - tb0) : burst_t;
            const uint32_t slot = burst & 1u;
            const uint32_t g_dst = (dma_base != 0ull && slot != 0u) ? g_dst_odd : BH_GATHER_ADDR;
            const uint32_t tok_dl_done = dl_dn_tok(burst);
            if (direct_dma) {
                if (burst >= 2u) {
                    BH_WAIT(PHYS_RD32(BH_PF_HOST_ACK_ADDR) >= (burst - 1u), 0x40000000u, 0xBADD5000u | (burst & 0xFFu));
                }
                fire_dl_go(burst);
            } else if (dma_base == 0ull) {
                fire_dl_go(burst);
            }

            if (my_strips > 0u) {
                uint32_t dl_src = 0u;
                if (y_l1) {
                    if (y_bf16) {
                        dl_src = my_y_l1_addr + tb0 * (my_strips * 32u);
                    } else {
                        convert_f32_to_bf16_sync(my_y_l1_addr + tb0 * (my_strips * 64u), BH_STAGE_ADDR, nb * my_strips * 16u);
                        dl_src = BH_STAGE_ADDR;
                    }
                } else {
                    dl_src = prefill_load_dl_bf16(my_dram_coord, my_y_base, my_strips, y_bf16, tb0, nb);
                }
                if (direct_dma) {
                    noc_write_wide_bulk(pcie_coord, dma_base + (slot ? 0x60000ull : 0x00000ull),
                                        dl_src, nb * my_strips * 32u);
                    noc_wait_writes();
                } else {
                    const uint32_t *__restrict__ s32 = reinterpret_cast<const uint32_t *>(dl_src);
                    uint32_t *__restrict__ d32 = reinterpret_cast<uint32_t *>(g_dst);
                    const uint32_t words = nb * my_strips * 8u;
                    for (uint32_t i = 0u; i < words; i += 4u) {
                        const uint32_t v0 = s32[i], v1 = s32[i + 1u], v2 = s32[i + 2u], v3 = s32[i + 3u];
                        d32[i] = v0; d32[i + 1u] = v1; d32[i + 2u] = v2; d32[i + 3u] = v3;
                    }
                }
            }

            for (uint32_t t = 1u; t < n_tiles; ++t) {
                const uint32_t dslot = BH_DONE_SLOTS_ADDR + t * 16u + 4u;
                BH_WAIT(PHYS_RD32(dslot) == tok_dl_done, 0x10000000u, 0xBADD4000u | (t & 0xFFu));
            }
            FENCE_L1();

            const uint32_t burst_bytes = nb * out_stride_bytes;
            if (direct_dma) {
                PHYS_WR32(BH_DONE_BUF_ADDR + 0u, burst + 1u);
                PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
                PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
                PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
                FENCE_L1();
                noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET + 16u + uint64_t(slot) * 16u,
                                    BH_DONE_BUF_ADDR, 16u);
                noc_wait_writes();
            } else if (dma_base != 0ull) {
                if (burst >= 2u) {
                    BH_WAIT(PHYS_RD32(BH_PF_HOST_ACK_ADDR) >= (burst - 1u), 0x40000000u, 0xBADD5000u | (burst & 0xFFu));
                }
                noc_write_wide_bulk(pcie_coord, dma_base + (slot ? 0x60000ull : 0x00000ull), g_dst, burst_bytes);
                if (burst + 1u < num_bursts) {
                    fire_dl_go(burst + 1u);
                }
                noc_wait_writes();
                PHYS_WR32(BH_DONE_BUF_ADDR + 0u, burst + 1u);
                PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
                PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
                PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
                FENCE_L1();
                noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET + 16u + uint64_t(slot) * 16u,
                                    BH_DONE_BUF_ADDR, 16u);
                noc_wait_writes();
            } else {
                PHYS_WR32(BH_ARG1_ADDR, burst + 1u);
                FENCE_L1();
                BH_WAIT(PHYS_RD32(BH_PF_HOST_ACK_ADDR) >= (burst + 1u), 0x40000000u, 0xBADD5100u | (burst & 0xFFu));
            }
        }
    }

    for (uint32_t t = 1u; t < n_tiles; ++t) {
        const uint32_t slot = BH_DONE_SLOTS_ADDR + t * 16u;
        BH_WAIT(PHYS_RD32(slot) == seq, 0x10000000u, 0xBADD6000u | (t & 0xFFu));
    }
    cy_dl = wall_clock64() - tdl0;
    const uint64_t cy_tot = wall_clock64() - t_all0;
    PHYS_WR32(BH_PF_PROF_ADDR + 0u, uint32_t(cy_x >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 4u, uint32_t(cy_gu >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 8u, uint32_t(cy_swi >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 12u, uint32_t(cy_dn >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 16u, uint32_t(cy_dl >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 20u, uint32_t(cy_tot >> 10));
    FENCE_L1();

    if (dma_base != 0ull) {
        PHYS_WR32(BH_DONE_BUF_ADDR + 0u, seq);
        PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
        FENCE_L1();
        noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET, BH_DONE_BUF_ADDR, 16u);
        noc_wait_writes();
    }
}

// M8b/M9b: GDDR6-resident prefill MoE layer — slave tile worker.
[[gnu::noinline]] static void exec_prefill_moe_slave(uint32_t tile_idx, uint32_t n_tiles, uint32_t cmd_bytes,
                                                     uint32_t seq) {
    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const uint32_t t0_noc1 = PHYS_RD32(BH_TILE0_NOC1_COORD_ADDR);
    const bool use_noc1 = ((tile_idx & 1u) != 0u) && (t0_noc1 != 0u);
    const uint32_t g_noc = use_noc1 ? NOC1_BASE : NOC0_BASE;
    const uint32_t g_coord = use_noc1 ? t0_noc1 : PHYS_RD32(BH_TILE0_COORD_ADDR);
    const bool is_leader = ((tile_idx % BH_BCAST_GROUP) == 0u) && (PHYS_RD32(BH_MCAST_COUNT_ADDR) == 0u);

    if (is_leader) {
        PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_PREFILL_MOE);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, cmd_bytes);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
        FENCE_L1();
        tree_bcast_leader(tile_idx, n_tiles, BH_MOE_CMD_ADDR, cmd_bytes, 0u, 0u,
                          BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);
    }

    const BhPrefillMoeHeader *hdr = reinterpret_cast<const BhPrefillMoeHeader *>(BH_MOE_CMD_ADDR);
    const uint32_t num_tokens = hdr->num_tokens;
    const uint32_t num_experts = hdr->num_experts;
    const uint32_t k_in = hdr->k_in;
    const uint32_t out_rows = hdr->out_rows;
    const uint32_t flags = hdr->flags;
    const bool y_bf16 = (flags & BH_PF_MOE_FLAG_Y_BF16) != 0u;
    const bool y_l1 = (flags & BH_PF_MOE_FLAG_Y_L1) != 0u;
    const bool no_wcache = (flags & BH_PF_MOE_FLAG_NO_WCACHE) != 0u;
    const uint32_t dram_base = hdr->dram_scratch_base;
    const uint32_t y_dram_off = hdr->y_dram_off;
    uint32_t sync_cur = hdr->sync_base;

    const BhPrefillMoeEntry *entries = reinterpret_cast<const BhPrefillMoeEntry *>(BH_MOE_CMD_ADDR + 64u);
    const uint32_t total_strips = out_rows >> 4;
    const uint32_t base_s = total_strips / n_tiles;
    const uint32_t rem_s = total_strips - base_s * n_tiles;
    const uint32_t max_s = (total_strips + n_tiles - 1u) / n_tiles;
    const uint32_t my_strips = base_s + (tile_idx < rem_s ? 1u : 0u);
    const uint32_t my_out_off = (tile_idx * base_s + (tile_idx < rem_s ? tile_idx : rem_s)) * 16u;
    uint32_t ch_y_row_prefix = 0u;
    for (uint32_t u = tile_idx & 7u; u < tile_idx; u += 8u) {
        const uint32_t us = base_s + (u < rem_s ? 1u : 0u);
        ch_y_row_prefix += pf_moe_tile_y_bytes(us, y_bf16);
    }
    const uint32_t my_dram_coord = PHYS_RD32(BH_OWN_DRAM_COORD_ADDR);
    const uint32_t my_tile_y_bytes = pf_moe_tile_y_bytes(my_strips, y_bf16);
    const uint32_t my_y_base = dram_base + y_dram_off + ch_y_row_prefix * num_tokens;
    const uint32_t my_y_l1_addr = y_l1 ? bh_pf_y_l1_addr(num_tokens, max_s, y_bf16) : 0u;

    const uint32_t k_chunks = k_in >> 5;
    const uint32_t kc_base = k_chunks / n_tiles;
    const uint32_t kc_rem = k_chunks - kc_base * n_tiles;
    const uint32_t my_kc = kc_base + (tile_idx < kc_rem ? 1u : 0u);
    const uint32_t my_kc0 = tile_idx * kc_base + (tile_idx < kc_rem ? tile_idx : kc_rem);
    const uint32_t my_kt = my_kc << 1;
    const uint32_t my_kt0 = my_kc0 << 1;
    const uint32_t my_x_row_bytes = my_kc << 6;
    const uint32_t my_x_byte_off = my_kc0 << 6;
    uint32_t ch_kc_prefix = 0u;
    for (uint32_t u = tile_idx & 7u; u < tile_idx; u += 8u) {
        ch_kc_prefix += kc_base + (u < kc_rem ? 1u : 0u);
    }
    const uint32_t my_x_base = dram_base + ch_kc_prefix * (num_tokens * 64u);

    uint32_t last_gu = 0u;
    uint32_t last_dn = 0u;
    const uint32_t tok_zero = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

    if ((flags & BH_PF_MOE_FLAG_ACCUM_ADD) == 0u && my_strips > 0u) {
        if (y_l1) {
            const uint32_t words = (num_tokens * my_strips * (y_bf16 ? 8u : 16u));
            uint32_t *z32 = reinterpret_cast<uint32_t *>(my_y_l1_addr);
            uint32_t i = 0u;
            for (; i + 4u <= words; i += 4u) {
                z32[i + 0u] = 0u; z32[i + 1u] = 0u; z32[i + 2u] = 0u; z32[i + 3u] = 0u;
            }
            for (; i < words; ++i) z32[i] = 0u;
            FENCE_L1();
        } else {
            const uint32_t my_y_bytes = num_tokens * my_tile_y_bytes;
            constexpr uint32_t kZeroChunk = 16384u;
            const uint32_t zbytes = (my_y_bytes < kZeroChunk) ? my_y_bytes : kZeroChunk;
            uint32_t *z32 = reinterpret_cast<uint32_t *>(BH_STAGE_ADDR);
            for (uint32_t i = 0u; i < (zbytes >> 2); ++i) z32[i] = 0u;
            FENCE_L1();
            for (uint32_t off = 0u; off < my_y_bytes; off += kZeroChunk) {
                const uint32_t rem = my_y_bytes - off;
                const uint32_t sz = (rem < kZeroChunk) ? rem : kZeroChunk;
                noc_write_bulk(my_dram_coord, my_y_base + off, BH_STAGE_ADDR, sz);
            }
            noc_wait_writes();
        }
    }
    last_dn = tok_zero;
    send_done_slot_on(g_noc, g_coord, tile_idx, last_gu, last_dn);

    auto next_sub_pos = [&](uint32_t &e_idx, uint32_t &tok_off) -> bool {
        tok_off += pf_moe_entry_sub_lim(run_tbl, &entries[e_idx], num_tokens, k_in, out_rows, flags, n_tiles);
        if (tok_off < entries[e_idx].n_tok) return true;
        tok_off = 0u;
        for (++e_idx; e_idx < num_experts; ++e_idx) {
            if (entries[e_idx].n_tok > 0u) return true;
        }
        return false;
    };

    uint32_t e_cur = 0u, off_cur = 0u;
    while (e_cur < num_experts && entries[e_cur].n_tok == 0u) ++e_cur;

    if (e_cur < num_experts) {
        const PfSubCfg sc0 = pf_moe_sub_cfg(run_tbl, &entries[e_cur], off_cur, num_tokens, k_in, out_rows, flags, n_tiles);
        const uint32_t tok_meta0  = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_xpack0 = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_in0    = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

        BH_WAIT(PHYS_RD32(BH_PF_SUB_SYNC_ADDR) == tok_meta0, 0x10000000u, 0xBADD6800u | (tile_idx & 0xFFu));
        const uint32_t x_mode0 = PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 4u);
        const uint32_t x_bytes0 = PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 8u);
        if (is_leader) {
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_meta0);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, x_mode0);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, x_bytes0);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, sc0.cur_b);
            FENCE_L1();
            tree_bcast_leader(tile_idx, n_tiles, BH_PF64_TOK0_ADDR, 384u, 0u, 0u,
                              BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
        }
        prefill_gather_local_x(tile_idx, sc0.cur_b, k_in, my_dram_coord, my_x_base, my_kc, my_kt, my_kt0,
                               my_x_row_bytes, my_x_byte_off, BH_PF64_TOK0_ADDR, sc0.x_dst_base, sc0.x_dst_cap,
                               g_noc, g_coord);
        last_dn = tok_xpack0;
        send_done_slot_on(g_noc, g_coord, tile_idx, last_gu, last_dn);

        BH_WAIT(PHYS_RD32(BH_PF_SUB_SYNC_ADDR) == tok_in0, 0x10000000u, 0xBADD7000u | (tile_idx & 0xFFu));
        if (is_leader) {
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_in0);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, x_mode0);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, x_bytes0);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, sc0.cur_b);
            FENCE_L1();
            tree_bcast_leader(tile_idx, n_tiles, sc0.x_dst_base, x_bytes0, 0u, 0u,
                              BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
        }

        uint32_t cached_gu_e = 0xFFFFFFFFu;
        uint32_t cached_dn_e = 0xFFFFFFFFu;
        uint32_t sub = 0u;
        for (;; ++sub) {
            const BhPrefillMoeEntry *ent = &entries[e_cur];
            const BhGsqRun *r_gu = &run_tbl[ent->run_gu];
            const BhGsqRun *r_dn = &run_tbl[ent->run_dn];
            const PfSubCfg sc = pf_moe_sub_cfg(run_tbl, ent, off_cur, num_tokens, k_in, out_rows, flags, n_tiles);
            const bool multi_sub = (ent->n_tok > sc.sub_lim);
            uint32_t w_gu_l1 = 0u;
            if (!no_wcache && multi_sub && sc.cur_b >= 9u && sc.x_mode == 2u) {
                if (sc.gu_ksplit ? pf_ksplit_5t3s_can_cache(r_gu)
                                 : (pf_run_l1_bytes(r_gu) > 0u && pf_run_l1_bytes(r_gu) <= PF_W_CACHE_CAP)) {
                    if (cached_gu_e != e_cur) {
                        if (sc.gu_ksplit) prefetch_ksplit_5t3s_to_l1(r_gu, ent->dram_delta_gu, tile_idx, PF_W_GU_CACHE);
                        else              prefetch_run_to_l1(r_gu, ent->dram_delta_gu, PF_W_GU_CACHE);
                        cached_gu_e = e_cur;
                    }
                    w_gu_l1 = PF_W_GU_CACHE;
                }
            }
            const uint32_t cur_b = sc.cur_b;
            const uint32_t g8 = (cur_b + 7u) >> 3;
            const uint32_t x_mode = sc.x_mode;
            const uint32_t n_ff_local = r_dn->k;
            const uint32_t gu_stride_bytes = 2u * n_ff_local * 4u;

            uint32_t e_nxt = e_cur, off_nxt = off_cur;
            const bool has_nxt = next_sub_pos(e_nxt, off_nxt);
            const uint32_t cur_slot = sub & 1u;
            const uint32_t cur_tok_addr = cur_slot ? BH_PF64_TOK1_ADDR : BH_PF64_TOK0_ADDR;
            const uint32_t cur_wt_addr  = cur_slot ? BH_PF64_WT1_ADDR  : BH_PF64_WT0_ADDR;
            const uint32_t nxt_tok_addr = cur_slot ? BH_PF64_TOK0_ADDR : BH_PF64_TOK1_ADDR;

            const uint32_t tok_gu = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
            const uint32_t tok_h  = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

            if (sc.dist_swi) {
                constexpr uint32_t h_pack_dist_addr = BH_INPUT_ADDR;
                constexpr uint32_t pf_up_addr = BH_OUTPUT_ADDR + 0x4000u;
                constexpr uint32_t pf_hout_addr = BH_OUTPUT_ADDR + 0x5000u;
                const bool owner = exec_ksplit_5t3s(r_gu, ent->dram_delta_gu, tile_idx, cur_b, sc.x_dst_base,
                                                    x_mode == 1u, nullptr, BH_MOE_TMP8_ADDR, x_mode == 2u, w_gu_l1);
                if (owner) {
                    if (tile_idx >= 60u) {
                        const uint32_t *coords = reinterpret_cast<const uint32_t *>(BH_TILE_COORDS_ADDR);
                        const uint32_t peer = coords[tile_idx - 60u];
                        noc_write_bulk(peer, pf_up_addr, BH_OUTPUT_ADDR, cur_b * 64u);
                        noc_wait_writes();
                        PHYS_WR32(BH_KSPLIT_TX_ADDR + 0u, tok_gu);
                        PHYS_WR32(BH_KSPLIT_TX_ADDR + 4u, 0u);
                        PHYS_WR32(BH_KSPLIT_TX_ADDR + 8u, 0u);
                        PHYS_WR32(BH_KSPLIT_TX_ADDR + 12u, 0u);
                        FENCE_L1();
                        noc_write_async(peer, BH_STEAL_SYNC_ADDR, BH_KSPLIT_TX_ADDR, 16u);
                        noc_wait_writes();
                    } else {
                        BH_WAIT(PHYS_RD32(BH_STEAL_SYNC_ADDR) == tok_gu, 0x10000000u, 0xBADD2500u | (tile_idx & 0xFFu));
                        FENCE();
                        const uint32_t pad4 = (cur_b + 3u) & ~3u;
                        const uint32_t pad_rows = g8 << 3;
                        const uint32_t ent_lim_bits = (ent->flags & BH_MOE_ENTRY_FLAG_NO_CLAMP) ? 0u : hdr->swiglu_lim_bits;
                        if (pad4 > cur_b) {
                            uint32_t *g32 = reinterpret_cast<uint32_t *>(BH_OUTPUT_ADDR + cur_b * 64u);
                            uint32_t *u32 = reinterpret_cast<uint32_t *>(pf_up_addr + cur_b * 64u);
                            const uint32_t zw = (pad4 - cur_b) * 16u;
                            for (uint32_t i = 0u; i < zw; ++i) { g32[i] = 0u; u32[i] = 0u; }
                            FENCE_L1();
                        }
                        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
                        sfpu_swiglu_vec_bf16_core(BH_OUTPUT_ADDR, pf_up_addr, pf_hout_addr, pad4 * 16u, ent_lim_bits);
                        sfpu_swiglu_restore_mvmul_state();
                        if (pad_rows > cur_b) {
                            uint32_t *hz = reinterpret_cast<uint32_t *>(pf_hout_addr + cur_b * 32u);
                            const uint32_t zw = (pad_rows - cur_b) * 8u;
                            for (uint32_t i = 0u; i < zw; ++i) hz[i] = 0u;
                            FENCE_L1();
                        }
                        const uint32_t k_strip = r_gu->output_offset >> 4;
                        const uint32_t h_slice_bytes = g8 * 256u;
                        noc_write_bulk_on(g_noc, g_coord, h_pack_dist_addr + k_strip * h_slice_bytes,
                                          pf_hout_addr, h_slice_bytes);
                        noc_wait_writes_on(g_noc);
                        last_gu = tok_gu;
                        send_done_slot_on(g_noc, g_coord, tile_idx, last_gu, last_dn);
                    }
                }
            } else if (sc.gu_ksplit) {
                const bool owner = exec_ksplit_5t3s(r_gu, ent->dram_delta_gu, tile_idx, cur_b, sc.x_dst_base,
                                                    x_mode == 1u, nullptr, BH_MOE_TMP8_ADDR, x_mode == 2u, w_gu_l1);
                if (owner) {
                    for (uint32_t b = 0u; b < cur_b; ++b) {
                        noc_write_bulk_on(g_noc, g_coord, BH_GATHER_ADDR + b * gu_stride_bytes + r_gu->output_offset * 4u,
                                          BH_OUTPUT_ADDR + b * 64u, 64u);
                    }
                    noc_wait_writes_on(g_noc);
                    last_gu = tok_gu;
                    send_done_slot_on(g_noc, g_coord, tile_idx, last_gu, last_dn);
                }
            } else if (r_gu->strips > 0u) {
                if (cur_b <= 1u) {
                    matvec_mixed_run(r_gu, ent->dram_delta_gu, true, sc.x_dst_base);
                    noc_write_bulk_on(g_noc, g_coord, BH_GATHER_ADDR + r_gu->output_offset * 4u, BH_OUTPUT_ADDR,
                                      r_gu->strips * 64u);
                } else {
                    if (x_mode == 2u && w_gu_l1 != 0u) matvec_mixed_run_km_packed_l1(r_gu, w_gu_l1, cur_b, sc.x_dst_base);
                    else if (x_mode == 2u) matvec_mixed_run_km_packed(r_gu, ent->dram_delta_gu, cur_b, sc.x_dst_base);
                    else if (x_mode == 1u) matvec_mixed_run_packed8(r_gu, ent->dram_delta_gu, cur_b, sc.x_dst_base);
                    else                   matvec_mixed_run_batch(r_gu, ent->dram_delta_gu, cur_b, sc.x_dst_base);
                    for (uint32_t b = 0u; b < cur_b; ++b) {
                        noc_write_bulk_on(g_noc, g_coord, BH_GATHER_ADDR + b * gu_stride_bytes + r_gu->output_offset * 4u,
                                          BH_OUTPUT_ADDR + b * r_gu->strips * 64u, r_gu->strips * 64u);
                    }
                }
                noc_wait_writes_on(g_noc);
                last_gu = tok_gu;
                send_done_slot_on(g_noc, g_coord, tile_idx, last_gu, last_dn);
            }

            BH_WAIT(PHYS_RD32(BH_MOE_SYNC_ADDR) == tok_h, 0x10000000u, 0xBADD8000u | (tile_idx & 0xFFu));
            const uint32_t h_send_bytes = PHYS_RD32(BH_MOE_SYNC_ADDR + 4u);
            const uint32_t h_send_addr  = PHYS_RD32(BH_MOE_SYNC_ADDR + 8u);
            const uint32_t h_mode       = PHYS_RD32(BH_MOE_SYNC_ADDR + 12u);
            if (is_leader) {
                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 0u, tok_h);
                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 4u, h_send_bytes);
                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 8u, h_send_addr);
                PHYS_WR32(BH_MOE_SYNC_BUF_ADDR + 12u, h_mode);
                FENCE_L1();
                tree_bcast_leader(tile_idx, n_tiles, h_send_addr, h_send_bytes,
                                  has_nxt ? nxt_tok_addr : 0u, has_nxt ? 384u : 0u,
                                  BH_MOE_SYNC_ADDR, BH_MOE_SYNC_BUF_ADDR);
            }

            const PfSubCfg sc_n = has_nxt
                                      ? pf_moe_sub_cfg(run_tbl, &entries[e_nxt], off_nxt, num_tokens, k_in, out_rows, flags, n_tiles)
                                      : PfSubCfg{};
            uint32_t w_dn_l1 = 0u;
            if (!no_wcache && cur_b >= 9u && h_mode == 2u && (multi_sub || (y_l1 && has_nxt))) {
                const uint32_t dn_l1_b = pf_run_l1_bytes(r_dn);
                if (dn_l1_b > 0u && dn_l1_b <= PF_W_CACHE_CAP) {
                    if (cached_dn_e != e_cur) {
                        prefetch_run_to_l1(r_dn, ent->dram_delta_dn, PF_W_DN_CACHE);
                        cached_dn_e = e_cur;
                    }
                    w_dn_l1 = PF_W_DN_CACHE;
                }
            }
            const bool did_pf_x = prefill_exec_down_and_accum(
                r_dn, ent->dram_delta_dn, my_dram_coord, my_y_base, y_bf16,
                cur_b, h_send_addr, h_mode, cur_tok_addr, cur_wt_addr,
                my_y_l1_addr, w_dn_l1, has_nxt, sc_n.cur_b, my_x_base, my_kc, my_x_row_bytes, nxt_tok_addr);

            if (has_nxt) {
                const uint32_t tok_xpack  = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
                const uint32_t tok_sub_in = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

                prefill_gather_local_x(tile_idx, sc_n.cur_b, k_in, my_dram_coord, my_x_base, my_kc, my_kt, my_kt0,
                                       my_x_row_bytes, my_x_byte_off, nxt_tok_addr, sc_n.x_dst_base, sc_n.x_dst_cap,
                                       g_noc, g_coord, did_pf_x,
                                       did_pf_x ? (BH_STAGE_ADDR + 2u * BH_STAGE_BYTES) : BH_STAGE_ADDR,
                                       did_pf_x ? 1u : 0u);
                last_dn = tok_xpack;
                send_done_slot_on(g_noc, g_coord, tile_idx, last_gu, last_dn);

                BH_WAIT(PHYS_RD32(BH_PF_SUB_SYNC_ADDR) == tok_sub_in, 0x10000000u, 0xBADD7000u | (tile_idx & 0xFFu));
                if (is_leader) {
                    const uint32_t nxm = PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 4u);
                    const uint32_t nxb = PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 8u);
                    PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_sub_in);
                    PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, nxm);
                    PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, nxb);
                    PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, sc_n.cur_b);
                    FENCE_L1();
                    tree_bcast_leader(tile_idx, n_tiles, sc_n.x_dst_base, nxb, 0u, 0u,
                                      BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
                }
                e_cur = e_nxt;
                off_cur = off_nxt;
            } else {
                const uint32_t tok_sub_dn = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
                last_dn = tok_sub_dn;
                send_done_slot_on(g_noc, g_coord, tile_idx, last_gu, last_dn);
                break;
            }
        }
    }

    if ((flags & BH_PF_MOE_FLAG_SKIP_READ) == 0u) {
        const uint32_t pcie_coord = PHYS_RD32(BH_HOST_PCIE_COORD_ADDR);
        const uint64_t dma_base = (uint64_t(PHYS_RD32(BH_HOST_DMA_HI_ADDR)) << 32) | PHYS_RD32(BH_HOST_DMA_LO_ADDR);
        const bool direct_dma = (dma_base != 0ull) && ((flags & BH_PF_MOE_FLAG_DIRECT_DMA) != 0u);
        const uint32_t burst_t = bh_pf_dl_burst_t(num_tokens, out_rows, n_tiles, flags);
        for (uint32_t tb0 = 0u; tb0 < num_tokens; tb0 += burst_t) {
            const uint32_t nb = ((num_tokens - tb0) < burst_t) ? (num_tokens - tb0) : burst_t;
            const uint32_t tok_dl_go   = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
            const uint32_t tok_dl_done = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

            BH_WAIT(PHYS_RD32(BH_PF_SUB_SYNC_ADDR) == tok_dl_go, 0x10000000u, 0xBADD9000u | (tile_idx & 0xFFu));
            const uint32_t g_dst = PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 12u);
            if (is_leader) {
                PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_dl_go);
                PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, tb0);
                PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, nb);
                PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, g_dst);
                FENCE_L1();
                tree_bcast_leader(tile_idx, n_tiles, 0u, 0u, 0u, 0u, BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
            }

            if (my_strips > 0u) {
                uint32_t dl_src = 0u;
                if (y_l1) {
                    if (y_bf16) {
                        dl_src = my_y_l1_addr + tb0 * (my_strips * 32u);
                    } else {
                        convert_f32_to_bf16_sync(my_y_l1_addr + tb0 * (my_strips * 64u), BH_STAGE_ADDR, nb * my_strips * 16u);
                        dl_src = BH_STAGE_ADDR;
                    }
                } else {
                    dl_src = prefill_load_dl_bf16(my_dram_coord, my_y_base, my_strips, y_bf16, tb0, nb);
                }
                if (direct_dma) {
                    noc_write_wide_bulk(pcie_coord, dma_base + uint64_t(g_dst) + uint64_t(my_out_off * 2u) * nb,
                                        dl_src, nb * my_strips * 32u);
                    noc_wait_writes();
                } else {
                    // ONE single contiguous bulk packet per tile (tile-major [t][b][my_strips*32 B])!
                    noc_write_bulk_on(g_noc, g_coord, g_dst + (my_out_off * 2u) * nb,
                                      dl_src, nb * my_strips * 32u);
                    noc_wait_writes_on(g_noc);
                }
            }

            last_dn = tok_dl_done;
            send_done_slot_on(g_noc, g_coord, tile_idx, last_gu, last_dn);
        }
    }

    send_done_slot_on(g_noc, g_coord, tile_idx, seq, last_dn);
}

// M8d helper: Execute one streaming dense chunk on Tile 0 or Slave (normal or KSPLIT_GEN, FP32 or BF16 out).
[[gnu::noinline]] static void stream_dense_exec_chunk(
    const BhGsqRun *r, uint32_t dram_delta, uint32_t tile_idx, uint32_t cur_b,
    uint32_t in_addr, uint32_t out_addr, uint32_t out_stride_bytes,
    bool km_flag, bool p8_flag, bool out_bf16, uint32_t g_noc, uint32_t g_coord) {
    const bool is_ksplit_gen = (r->format_flags & BH_RUN_FLAG_KSPLIT_GEN) != 0u;
    const bool cur_km = km_flag && (cur_b >= 9u);
    const bool cur_p8 = (p8_flag || km_flag) && !cur_km && (cur_b >= 2u);
    if (is_ksplit_gen) {
        exec_ksplit_gen(r, dram_delta, tile_idx, cur_b, in_addr, cur_p8, cur_km,
                        out_bf16, out_addr, out_stride_bytes, g_noc, g_coord);
        return;
    }
    if (r->strips == 0u) return;
    uint32_t gather_src = BH_OUTPUT_ADDR;
    if (cur_b <= 1u) {
        matvec_mixed_run(r, dram_delta, true, in_addr);
        if (out_bf16) {
            convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips * 16u);
            gather_src = BH_STAGE_ADDR;
        }
    } else if (cur_km) {
        matvec_mixed_run_km_packed(r, dram_delta, cur_b, in_addr, true);
        if (r->strips > 1u || out_bf16) {
            transpose_sb_to_bs_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips, cur_b, out_bf16);
            gather_src = BH_STAGE_ADDR;
        }
    } else if (cur_p8) {
        const bool use_sm = (cur_b <= 32u);
        matvec_mixed_run_packed8(r, dram_delta, cur_b, in_addr, nullptr,
                                 BH_OUTPUT_ADDR + BH_OUTPUT_BYTES - 512u, 0u, use_sm);
        if (use_sm && (r->strips > 1u || out_bf16)) {
            transpose_sb_to_bs_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips, cur_b, out_bf16);
            gather_src = BH_STAGE_ADDR;
        } else if (out_bf16) {
            convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips * 16u * cur_b);
            gather_src = BH_STAGE_ADDR;
        }
    } else {
        matvec_mixed_run_batch(r, dram_delta, cur_b, in_addr);
        if (out_bf16) {
            convert_f32_to_bf16_sync(BH_OUTPUT_ADDR, BH_STAGE_ADDR, r->strips * 16u * cur_b);
            gather_src = BH_STAGE_ADDR;
        }
    }
    gather_tile_output(tile_idx, gather_src, r->strips, r->output_offset, cur_b, out_bf16,
                       out_addr, out_stride_bytes, g_noc, g_coord);
}

// M8d: Double-buffered ping-pong streaming dense MatMul (BH_CMD_STREAM_DENSE = 9u) — Tile 0 master.
// Overlaps out[c-1] PCIe DMA write + Host memcpy + Host pack in[c+1] + in[c+1] PCIe read behind 120-tile MatVec[c]!
[[gnu::noinline]] static void exec_stream_dense_master(uint32_t seq, uint32_t n_tiles) {
    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const uint32_t pcie_coord = PHYS_RD32(BH_HOST_PCIE_COORD_ADDR);
    const uint64_t dma_base = (uint64_t(PHYS_RD32(BH_HOST_DMA_HI_ADDR)) << 32) | PHYS_RD32(BH_HOST_DMA_LO_ADDR);
    if (dma_base == 0ull) return;

    noc_read_wide_bulk(pcie_coord, dma_base + BH_DMA_CMD_OFFSET, BH_MOE_CMD_ADDR, sizeof(BhStreamDenseDesc));
    const BhStreamDenseDesc *desc = reinterpret_cast<const BhStreamDenseDesc *>(BH_MOE_CMD_ADDR);
    const uint32_t total_b = desc->total_b;
    const uint32_t chunk_b = desc->chunk_b;
    if (!total_b || !chunk_b) return;
    const uint32_t num_chunks = (total_b + chunk_b - 1u) / chunk_b;
    const uint32_t k_full = desc->k_full;
    const uint32_t out_rows = desc->out_rows;
    const uint32_t flags = desc->flags;
    const bool km_flag = (flags & BH_BATCH_FLAG_KM_PACKED) != 0u;
    const bool p8_flag = (flags & BH_BATCH_FLAG_PACKED8) != 0u;
    const bool out_bf16 = (flags & BH_BATCH_FLAG_OUT_BF16) != 0u;
    const uint32_t out_elem_bytes = out_bf16 ? 2u : 4u;
    const uint32_t out_stride_bytes = out_rows * out_elem_bytes;
    const BhGsqRun *r = &run_tbl[desc->run_idx];

    const uint32_t sync_base = g_moe_sync_seq;
    g_moe_sync_seq += num_chunks * 2u + 4u;
    PHYS_WR32(BH_MOE_CMD_ADDR + 28u, sync_base); // BhStreamDenseDesc::sync_base
    FENCE_L1();

    PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_STREAM_DENSE);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, uint32_t(sizeof(BhStreamDenseDesc)));
    PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
    FENCE_L1();
    tree_bcast_master(n_tiles, BH_MOE_CMD_ADDR, uint32_t(sizeof(BhStreamDenseDesc)), 0u, 0u,
                      BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);

    auto calc_in_bytes = [&](uint32_t cb) -> uint32_t {
        if (cb >= 2u && (km_flag || p8_flag)) return ((cb + 7u) >> 3) * k_full * 16u;
        return cb * k_full * 2u;
    };

    // Pull chunk 0 input synchronously (host pre-packed chunks 0 & 1 before doorbell!)
    const uint32_t b0_init = (total_b < chunk_b) ? total_b : chunk_b;
    noc_read_wide_bulk(pcie_coord, dma_base + desc->dma_in[0], desc->l1_in[0], calc_in_bytes(b0_init));

    uint32_t sync_cur = sync_base;
    bool in_prefetched = false;
    uint32_t prev_b = 0u;

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t slot = c & 1u;
        const uint32_t prev_slot = slot ^ 1u;
        const uint32_t rem_b = total_b - c * chunk_b;
        const uint32_t cur_b = (rem_b < chunk_b) ? rem_b : chunk_b;
        const uint32_t cur_in_bytes = calc_in_bytes(cur_b);
        const uint32_t tok_go = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_dn = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

        if (c >= 1u) {
            if (in_prefetched) {
                noc_wait_outstanding_id(2u);
                noc_reads_landed(0x55u);
                FENCE();
                in_prefetched = false;
            } else {
                BH_WAIT(PHYS_RD32(BH_STREAM_IN_RDY_ADDR) >= (c + 1u), 0x40000000u, 0xBADE1000u | (c & 0xFFu));
                noc_read_wide_bulk(pcie_coord, dma_base + desc->dma_in[slot], desc->l1_in[slot], cur_in_bytes);
            }
        }

        // Broadcast chunk c input + trigger to all 119 slaves
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_go);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, cur_b);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, desc->l1_in[slot]);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, desc->l1_out[slot]);
        FENCE_L1();
        tree_bcast_master(n_tiles, desc->l1_in[slot], cur_in_bytes, 0u, 0u,
                          BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);

        // OVERLAP 1: Enqueue out[c-1] PCIe write + FIFO-ordered slot_done[prev_slot] BEFORE Tile 0 MatVec[c]!
        if (c >= 1u) {
            if (c >= 2u) {
                BH_WAIT(PHYS_RD32(BH_PF_HOST_ACK_ADDR) >= (c - 1u), 0x40000000u, 0xBADE2000u | (c & 0xFFu));
            }
            const uint32_t prev_out_bytes = prev_b * out_stride_bytes;
            noc_write_wide_bulk(pcie_coord, dma_base + desc->dma_out[prev_slot],
                                desc->l1_out[prev_slot], prev_out_bytes);
            PHYS_WR32(BH_DONE_BUF_ADDR + 0u, c);
            PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
            PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
            PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
            FENCE_L1();
            noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET + 16u + uint64_t(prev_slot) * 16u,
                                BH_DONE_BUF_ADDR, 16u);
        }

        // OVERLAP 2: If in[c+1] is already packed by host (e.g. c==0!), fire async Read-ID-2 prefetch into l1_in[prev_slot]!
        if (c + 1u < num_chunks && PHYS_RD32(BH_STREAM_IN_RDY_ADDR) >= (c + 2u)) {
            const uint32_t rem_n = total_b - (c + 1u) * chunk_b;
            const uint32_t nxt_b = (rem_n < chunk_b) ? rem_n : chunk_b;
            noc_read_wide_bulk_async_id(2u, pcie_coord, dma_base + desc->dma_in[prev_slot],
                                        desc->l1_in[prev_slot], calc_in_bytes(nxt_b));
            in_prefetched = true;
        }

        // Execute Tile 0's MatVec[c] IN PARALLEL with out[c-1] PCIe write & in[c+1] PCIe read!
        stream_dense_exec_chunk(r, desc->dram_delta, 0u, cur_b, desc->l1_in[slot], desc->l1_out[slot],
                                out_stride_bytes, km_flag, p8_flag, out_bf16, NOC0_BASE, 0u);

        // Drain out[c-1] + slot_done[prev_slot] writes before next iteration touches BH_DONE_BUF_ADDR
        if (c >= 1u) {
            noc_wait_writes();
        }
        // If host finished packing in[c+1] during MatVec[c], fire async Read-ID-2 now behind straggler slaves!
        if (!in_prefetched && (c + 1u < num_chunks) && PHYS_RD32(BH_STREAM_IN_RDY_ADDR) >= (c + 2u)) {
            const uint32_t rem_n = total_b - (c + 1u) * chunk_b;
            const uint32_t nxt_b = (rem_n < chunk_b) ? rem_n : chunk_b;
            noc_read_wide_bulk_async_id(2u, pcie_coord, dma_base + desc->dma_in[prev_slot],
                                        desc->l1_in[prev_slot], calc_in_bytes(nxt_b));
            in_prefetched = true;
        }

        for (uint32_t t = 1u; t < n_tiles; ++t) {
            const uint32_t dslot = BH_DONE_SLOTS_ADDR + t * 16u + 4u;
            BH_WAIT(PHYS_RD32(dslot) == tok_dn, 0x10000000u, 0xBADE3000u | (t & 0xFFu));
        }
        FENCE_L1();
        prev_b = cur_b;
    }

    // Push final chunk output + slot_done
    const uint32_t last_slot = (num_chunks - 1u) & 1u;
    if (num_chunks >= 2u) {
        BH_WAIT(PHYS_RD32(BH_PF_HOST_ACK_ADDR) >= (num_chunks - 1u), 0x40000000u, 0xBADE2FFFu);
    }
    noc_write_wide_bulk(pcie_coord, dma_base + desc->dma_out[last_slot],
                        desc->l1_out[last_slot], prev_b * out_stride_bytes);
    noc_wait_writes();
    PHYS_WR32(BH_DONE_BUF_ADDR + 0u, num_chunks);
    PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
    FENCE_L1();
    noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET + 16u + uint64_t(last_slot) * 16u,
                        BH_DONE_BUF_ADDR, 16u);
    noc_wait_writes();

    for (uint32_t t = 1u; t < n_tiles; ++t) {
        const uint32_t dslot = BH_DONE_SLOTS_ADDR + t * 16u;
        BH_WAIT(PHYS_RD32(dslot) == seq, 0x10000000u, 0xBADE4000u | (t & 0xFFu));
    }
    PHYS_WR32(BH_DONE_BUF_ADDR + 0u, seq);
    PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
    FENCE_L1();
    noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET, BH_DONE_BUF_ADDR, 16u);
    noc_wait_writes();
}

// M8d: Double-buffered ping-pong streaming dense MatMul — slave tile worker.
[[gnu::noinline]] static void exec_stream_dense_slave(uint32_t tile_idx, uint32_t n_tiles, uint32_t cmd_bytes,
                                                      uint32_t seq) {
    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const uint32_t t0_noc1 = PHYS_RD32(BH_TILE0_NOC1_COORD_ADDR);
    const bool use_noc1 = ((tile_idx & 1u) != 0u) && (t0_noc1 != 0u);
    const uint32_t g_noc = use_noc1 ? NOC1_BASE : NOC0_BASE;
    const uint32_t g_coord = use_noc1 ? t0_noc1 : PHYS_RD32(BH_TILE0_COORD_ADDR);
    const bool is_leader = ((tile_idx % BH_BCAST_GROUP) == 0u) && (PHYS_RD32(BH_MCAST_COUNT_ADDR) == 0u);

    if (is_leader) {
        PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_STREAM_DENSE);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, cmd_bytes);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
        FENCE_L1();
        tree_bcast_leader(tile_idx, n_tiles, BH_MOE_CMD_ADDR, cmd_bytes, 0u, 0u,
                          BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);
    }

    const BhStreamDenseDesc *desc = reinterpret_cast<const BhStreamDenseDesc *>(BH_MOE_CMD_ADDR);
    const uint32_t total_b = desc->total_b;
    const uint32_t chunk_b = desc->chunk_b;
    const uint32_t num_chunks = (total_b + chunk_b - 1u) / chunk_b;
    const uint32_t k_full = desc->k_full;
    const uint32_t flags = desc->flags;
    const bool km_flag = (flags & BH_BATCH_FLAG_KM_PACKED) != 0u;
    const bool p8_flag = (flags & BH_BATCH_FLAG_PACKED8) != 0u;
    const bool out_bf16 = (flags & BH_BATCH_FLAG_OUT_BF16) != 0u;
    const uint32_t out_stride_bytes = desc->out_rows * (out_bf16 ? 2u : 4u);
    const BhGsqRun *r = &run_tbl[desc->run_idx];
    uint32_t sync_cur = desc->sync_base;
    uint32_t last_dn = 0u;

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t tok_go = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_dn = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

        BH_WAIT(PHYS_RD32(BH_PF_SUB_SYNC_ADDR) == tok_go, 0x10000000u, 0xBADE5000u | (tile_idx & 0xFFu));
        const uint32_t cur_b = PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 4u);
        const uint32_t in_addr = PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 8u);
        const uint32_t out_addr = PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 12u);
        if (is_leader) {
            const uint32_t cur_in_bytes = (cur_b >= 2u && (km_flag || p8_flag))
                                              ? (((cur_b + 7u) >> 3) * k_full * 16u) : (cur_b * k_full * 2u);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_go);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, cur_b);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, in_addr);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, out_addr);
            FENCE_L1();
            tree_bcast_leader(tile_idx, n_tiles, in_addr, cur_in_bytes, 0u, 0u,
                              BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
        }

        stream_dense_exec_chunk(r, desc->dram_delta, tile_idx, cur_b, in_addr, out_addr,
                                out_stride_bytes, km_flag, p8_flag, out_bf16, g_noc, g_coord);

        last_dn = tok_dn;
        send_done_slot_on(g_noc, g_coord, tile_idx, 0u, last_dn);
    }

    send_done_slot_on(g_noc, g_coord, tile_idx, seq, last_dn);
}

// -----------------------------------------------------------------------------
// M9a: Fused 120-tile ReLU(Q*K^T)*W + Exact 2-pass (+ Pass 3 fallback) Radix Top-K (BH_CMD_INDEX_TOPK = 10u)

// M10c: BhIdxCntEntry moved above idx_hist_worker_range; emit plan packed as uint32_t (gt_off|eq_off<<10|eq_cap<<20).

[[gnu::noinline]] static void idx_hist_sync_5core(uint32_t src, uint32_t dst, uint32_t sub,
                                                  uint32_t q_beg, uint32_t q_end,
                                                  uint32_t e0, uint32_t e1, uint32_t e2) {
    const uint32_t cur_q = (q_end > q_beg) ? (q_end - q_beg) : 0u;
    if (cur_q <= 1u) {
        idx_hist_worker_range(src, dst, sub, e0, e1, e2, q_beg, q_end);
        return;
    }
    PHYS_WR32(BH_TRISC_EXTRA0_ADDR, e0);
    PHYS_WR32(BH_TRISC_EXTRA1_ADDR, e1);
    PHYS_WR32(BH_TRISC_EXTRA2_ADDR, e2);
    const uint32_t ck_word = BH_TRISC_MODE_IDX_HIST | ((sub & 7u) << 16);
    uint32_t b1 = 0u;
    const uint32_t seq = launch_5core_split(src, dst, ck_word, q_beg, q_end, b1);
    idx_hist_worker_range(src, dst, sub, e0, e1, e2, q_beg, b1);
    wait_trisc_unpack(seq);
}

static inline uint32_t idx_calc_valid_keys(uint32_t lim_eff, uint32_t my_strips, uint32_t p0_tile, uint32_t step_p) {
    if (my_strips == 0u || lim_eff <= p0_tile) return 0u;
    const uint32_t diff = lim_eff - p0_tile;
    const uint32_t full_s = diff / step_p;
    if (full_s >= my_strips) return my_strips << 4;
    const uint32_t rem_p = diff - full_s * step_p;
    return (rem_p >= 16u) ? ((full_s + 1u) << 4) : ((full_s << 4) + rem_p);
}

[[gnu::noinline]] static void idx_reduce_pacr_rows(uint32_t pacr_addr, uint32_t q0, bool has_q1,
                                                   uint32_t s_abs, uint32_t score_stride) {
    FENCE();
    const float *__restrict__ pr = reinterpret_cast<const float *>(pacr_addr);
    float *__restrict__ d0 = reinterpret_cast<float *>(IDX_L1_SCORES) + q0 * score_stride + (s_abs << 4);
    for (uint32_t j = 0u; j < 16u; j += 4u) {
        d0[j + 0u] = (pr[0u + j] + pr[16u + j]) + (pr[32u + j] + pr[48u + j]);
        d0[j + 1u] = (pr[1u + j] + pr[17u + j]) + (pr[33u + j] + pr[49u + j]);
        d0[j + 2u] = (pr[2u + j] + pr[18u + j]) + (pr[34u + j] + pr[50u + j]);
        d0[j + 3u] = (pr[3u + j] + pr[19u + j]) + (pr[35u + j] + pr[51u + j]);
    }
    if (has_q1) {
        const float *__restrict__ pr1 = pr + 64u;
        float *__restrict__ d1 = reinterpret_cast<float *>(IDX_L1_SCORES) + (q0 + 1u) * score_stride + (s_abs << 4);
        for (uint32_t j = 0u; j < 16u; j += 4u) {
            d1[j + 0u] = (pr1[0u + j] + pr1[16u + j]) + (pr1[32u + j] + pr1[48u + j]);
            d1[j + 1u] = (pr1[1u + j] + pr1[17u + j]) + (pr1[33u + j] + pr1[49u + j]);
            d1[j + 2u] = (pr1[2u + j] + pr1[18u + j]) + (pr1[34u + j] + pr1[50u + j]);
            d1[j + 3u] = (pr1[3u + j] + pr1[19u + j]) + (pr1[35u + j] + pr1[51u + j]);
        }
    }
}

[[gnu::noinline]] static void idx_sfpu_relu_wsum_pair(bool has_q1) {
    sfpu_index_relu_wsum_q0();
    if (has_q1) sfpu_index_relu_wsum_q1();
}

[[gnu::noinline]] static void idx_compute_wave_scores(uint32_t my_strips, uint32_t my_dram_coord, uint32_t my_k_base,
                                                      uint32_t cur_q, uint32_t phases, bool is_bfp8) {
    const uint32_t *valid_arr = reinterpret_cast<const uint32_t *>(IDX_L1_VALID);
    const uint32_t n_pairs = (cur_q + 1u) >> 1;
    uint32_t max_active_strips = 0u;
    for (uint32_t q = 0u; q < cur_q; ++q) {
        const uint32_t s = (valid_arr[q] + 15u) >> 4;
        if (s > max_active_strips) max_active_strips = s;
    }
    if (max_active_strips == 0u || my_strips == 0u) return;
    const float *w_src = reinterpret_cast<const float *>(IDX_L1_W_BASE);

    const uint32_t k_fmt = is_bfp8 ? BH_FMT_BFP8 : BH_FMT_BF16;
    const uint32_t k_strip_bytes = is_bfp8 ? BH_IDX_STRIP_BYTES_BFP8 : BH_IDX_STRIP_BYTES;
    const uint32_t k_z_dim = is_bfp8 ? 8u : 180u;
    const uint32_t kChunkStrips = is_bfp8 ? 20u : 12u;

    // Configure Tensix FPU MVMUL + REPLAY for g8=8 (64 rows), BF16/BFP8 SrcA x BF16 SrcB, FP32 Dst.
    wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_SFPU);
    math_pack_config(k_fmt, uint32_t(DataFormat::BF16), uint32_t(DataFormat::FP32), true);
    pack_config(true, true, false);
    pack_source_y_stride(64u);
    unpack1_descriptor(uint32_t(DataFormat::BF16), 8u * 128u);
    cfg(113u, 0x00000008u);
    tensix_instruction(TT_OP_SETADCXX(2u, 8u * 128u - 1u, 0u));
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    TTI_SETC16(15u, 0x0800u);
    TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(16u, 0x4000u);
    TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(18u, 0x4010u);
    TTI_SETC16(34u, 0x8000u);
    TTI_SETC16(19u, 0x8080u);
    TTI_SETC16(35u, 0x8000u);

    g_replay_mode = 0u;
    uint32_t rep_a = 0u, rep_b = 0u, rep_c = 0u;
    if (phases == 1u) {
        tensix_instruction(TT_OP_REPLAY(0u, 9u, 0u, 1u));
        TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
        for (uint32_t i = 0u; i < 7u; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
        tensix_instruction(TT_OP_MVMUL(2u, 0u, 6u, 56u));

        tensix_instruction(TT_OP_REPLAY(16u, 9u, 0u, 1u));
        TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
        for (uint32_t i = 0u; i < 7u; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
        tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, 56u));

        rep_a = TT_OP_REPLAY(0u, 9u, 0u, 0u);
        rep_b = TT_OP_REPLAY(16u, 9u, 0u, 0u);
    } else {
        tensix_instruction(TT_OP_REPLAY(0u, 9u, 0u, 1u));
        TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
        for (uint32_t i = 0u; i < 7u; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
        tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, 56u));

        tensix_instruction(TT_OP_REPLAY(10u, 8u, 0u, 1u));
        for (uint32_t i = 0u; i < 7u; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
        tensix_instruction(TT_OP_MVMUL(2u, 0u, 6u, 56u));

        tensix_instruction(TT_OP_REPLAY(18u, 8u, 0u, 1u));
        for (uint32_t i = 0u; i < 7u; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
        tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, 56u));

        rep_a = TT_OP_REPLAY(0u, 9u, 0u, 0u);
        rep_b = TT_OP_REPLAY(10u, 8u, 0u, 0u);
        rep_c = TT_OP_REPLAY(18u, 8u, 0u, 0u);
    }

    // K-chunk outer loop: read each K block ONCE from local GDDR6, triple-buffered in IDX_L1_K_STAGE (disjoint from OUT0!).
    const uint32_t n_kchunks = (max_active_strips + kChunkStrips - 1u) / kChunkStrips;
    const uint32_t score_stride = my_strips << 4;

    uint32_t issued_kc = 0u;
    for (uint32_t i = 0u; i < 2u && issued_kc < n_kchunks; ++i, ++issued_kc) {
        const uint32_t s0 = issued_kc * kChunkStrips;
        const uint32_t cnt = ((max_active_strips - s0) < kChunkStrips) ? (max_active_strips - s0) : kChunkStrips;
        read_strip(my_dram_coord, my_k_base + s0 * k_strip_bytes, cnt * k_strip_bytes,
                   IDX_L1_K_STAGE + i * IDX_L1_K_STAGE_BYTES, i & 1u);
    }

    uint32_t buf = 0u;
    for (uint32_t kc = 0u; kc < n_kchunks; ++kc) {
        const uint32_t rid = kc & 1u;
        noc_wait_outstanding_id(rid);
        noc_reads_landed(0x61u);
        FENCE();

        const uint32_t k_buf_l1 = IDX_L1_K_STAGE + buf * IDX_L1_K_STAGE_BYTES;
        if (issued_kc < n_kchunks) {
            const uint32_t nxt_buf = (buf + 2u >= 3u) ? (buf + 2u - 3u) : (buf + 2u);
            const uint32_t ns0 = issued_kc * kChunkStrips;
            const uint32_t ncnt = ((max_active_strips - ns0) < kChunkStrips) ? (max_active_strips - ns0) : kChunkStrips;
            read_strip(my_dram_coord, my_k_base + ns0 * k_strip_bytes, ncnt * k_strip_bytes,
                       IDX_L1_K_STAGE + nxt_buf * IDX_L1_K_STAGE_BYTES, rid);
            ++issued_kc;
        }

        const uint32_t s0 = kc * kChunkStrips;
        const uint32_t kc_strips = ((max_active_strips - s0) < kChunkStrips) ? (max_active_strips - s0) : kChunkStrips;

        for (uint32_t qp = 0u; qp < n_pairs; ++qp) {
            const uint32_t q0 = qp * 2u;
            const bool has_q1 = (q0 + 1u) < cur_q;
            const uint32_t v0 = (valid_arr[q0] + 15u) >> 4;
            const uint32_t v1 = has_q1 ? ((valid_arr[q0 + 1u] + 15u) >> 4) : 0u;
            const uint32_t qp_strips = (v0 > v1) ? v0 : v1;
            if (s0 >= qp_strips) continue;
            const uint32_t s_cnt = ((qp_strips - s0) < kc_strips) ? (qp_strips - s0) : kc_strips;

            // Build pair W_tile in disjoint 4 KiB IDX_L1_WTILE and unpack into Dst rows [64..127] ONCE for s_cnt strips!
            {
                uint32_t *wt = reinterpret_cast<uint32_t *>(IDX_L1_WTILE);
                const uint32_t *w0 = reinterpret_cast<const uint32_t *>(w_src + q0 * BH_IDX_HEADS);
                for (uint32_t h = 0u; h < BH_IDX_HEADS; ++h) {
                    const uint32_t v = w0[h];
                    uint32_t *row = wt + h * 16u;
                    for (uint32_t c = 0u; c < 16u; c += 4u) {
                        row[c + 0u] = v; row[c + 1u] = v; row[c + 2u] = v; row[c + 3u] = v;
                    }
                }
                if (has_q1) {
                    const uint32_t *w1 = reinterpret_cast<const uint32_t *>(w_src + (q0 + 1u) * BH_IDX_HEADS);
                    for (uint32_t h = 0u; h < BH_IDX_HEADS; ++h) {
                        const uint32_t v = w1[h];
                        uint32_t *row = wt + (32u + h) * 16u;
                        for (uint32_t c = 0u; c < 16u; c += 4u) {
                            row[c + 0u] = v; row[c + 1u] = v; row[c + 2u] = v; row[c + 3u] = v;
                        }
                    }
                }
                FENCE_L1();
            }
            wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_SFPU);
            unpack0_config(uint32_t(DataFormat::FP32), 64u, 1u, 0u, false, true);
            unpack0_destination(64u);
            TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
            set_base_cfg(L1Base::Unpack0, IDX_L1_WTILE);
            tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, 1023u));
            TTI_SETADC(1u, 0u, 2u, 0u);
            tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 64u * 4u));
            TTI(unpacr({}));
            wait_tensix(WAIT_UNPACK0);

            // Restore Unpack0 for BF16/BFP8 16x16 K tiles
            unpack0_config(k_fmt, 16u, 16u, k_z_dim, false, false);
            unpack0_destination(16u);
            TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
            TTI_SETADCXX(1u, 1023u, 0u);

            const uint32_t q_l1 = IDX_L1_Q_BASE + qp * 16384u;
            auto fire_strip = [&](uint32_t si, uint32_t pacr_dst) {
                // Clear Dst rows [0..63] ONLY (8 x 8-row slices z=0..7), preserving W_tile in Dst [64..127]!
                for (uint32_t z = 0u; z < 8u; ++z) {
                    tensix_instruction(TT_OP_ZEROACC(1u, 0u, 0u, 0u, z));
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
                set_base_cfg(L1Base::Unpack0, k_buf_l1 + si * k_strip_bytes);
                set_base_cfg(L1Base::Unpack1, q_l1);
                TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
                TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 5u);
                if (phases == 1u) {
                    for (uint32_t g = 0u; g < 2u; ++g) {
                        TTI(unpacr({.flip_src = true}));
                        TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                        tensix_instruction(rep_a);
                        tensix_instruction(rep_a);
                        tensix_instruction(rep_a);
                        tensix_instruction(rep_b);
                    }
                } else {
                    for (uint32_t g = 0u; g < 2u; ++g) {
                        TTI(unpacr({.flip_src = true}));
                        TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                        tensix_instruction(rep_a); tensix_instruction(rep_b);
                        tensix_instruction(rep_a); tensix_instruction(rep_b);
                        tensix_instruction(rep_a); tensix_instruction(rep_b);
                        tensix_instruction(rep_a); tensix_instruction(rep_c);
                    }
                }
                TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                idx_sfpu_relu_wsum_pair(has_q1);
                TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
                pack_dst_contiguous(pacr_dst, 0u, has_q1 ? 8u : 4u);
            };

            fire_strip(0u, IDX_L1_PACR0);
            wait_tensix(WAIT_PACK);
            TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
            for (uint32_t si = 1u; si < s_cnt; ++si) {
                const uint32_t cur_pacr = (si & 1u) ? IDX_L1_PACR1 : IDX_L1_PACR0;
                const uint32_t prv_pacr = (si & 1u) ? IDX_L1_PACR0 : IDX_L1_PACR1;
                fire_strip(si, cur_pacr);
                idx_reduce_pacr_rows(prv_pacr, q0, has_q1, s0 + si - 1u, score_stride);
                wait_tensix(WAIT_PACK);
                TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
            }
            const uint32_t last_pacr = ((s_cnt - 1u) & 1u) ? IDX_L1_PACR1 : IDX_L1_PACR0;
            idx_reduce_pacr_rows(last_pacr, q0, has_q1, s0 + s_cnt - 1u, score_stride);
        }

        buf = (buf + 1u == 3u) ? 0u : (buf + 1u);
    }

    // Restore clean Tensix state for all subsequent dense/MoE commands!
    wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_SFPU);
    set_addr_mod<3u, AddrMod{.srca_incr = 16u, .srcb_incr = 8u}>();
    set_addr_mod<4u, AddrMod{.srca_clear = true, .srcb_clear = true, .fidelity_incr = 1u}>();
    set_addr_mod<6u, AddrMod{.srca_clear = true, .srcb_clear = true, .dst_incr = 8u, .fidelity_clear = true}>();
    set_addr_mod<7u, AddrMod{.srca_clear = true, .srcb_clear = true, .fidelity_clear = true}>();
    pack_source_y_stride(64u);
    pack_config(true, true, false);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETADCXX(2u, 63u, 0u);
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    g_replay_mode = 0u;
    FENCE_L1();
}

// 2-level 120-tile tree reduction of uint32_t IDX_L1_HIST_OWN[cur_q][64] into Tile 0's IDX_L1_HIST_SUM
// (preserves every tile's own IDX_L1_HIST_OWN untouched for zero-scan per-tile (gt, eq) counting!).
[[gnu::noinline]] static void idx_tree_sum_hist(uint32_t tile_idx, uint32_t n_tiles, uint32_t cur_q,
                                                uint32_t tok_l1, uint32_t tok_l2) {
    const uint32_t *coords = reinterpret_cast<const uint32_t *>(BH_TILE_COORDS_ADDR);
    const uint32_t hist_bytes = cur_q * 64u * 4u;
    const uint32_t grp_mod = tile_idx % BH_BCAST_GROUP;
    if (grp_mod != 0u) {
        const uint32_t leader = tile_idx - grp_mod;
        noc_write_bulk(coords[leader], IDX_L1_HIST_RECV_L1 + (grp_mod - 1u) * 8192u, IDX_L1_HIST_OWN, hist_bytes);
        noc_wait_writes();
        PHYS_WR32(BH_DONE_BUF_ADDR + 0u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 4u, tok_l1);
        PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
        FENCE_L1();
        noc_write_async(coords[leader], BH_DONE_SLOTS_ADDR + grp_mod * 16u, BH_DONE_BUF_ADDR, 16u);
        noc_wait_writes();
        return;
    }

    // Group leader (tile_idx = 0, 10, 20, ..., 110): gather group peers -> IDX_L1_HIST_SUM
    const uint32_t g_end = (tile_idx + BH_BCAST_GROUP < n_tiles) ? (tile_idx + BH_BCAST_GROUP) : n_tiles;
    const uint32_t n_peers = g_end - tile_idx - 1u;
    for (uint32_t s = 1u; s <= n_peers; ++s) {
        BH_WAIT(PHYS_RD32(BH_DONE_SLOTS_ADDR + s * 16u + 4u) == tok_l1, 0x10000000u, 0xBADF1000u | s);
    }
    FENCE();
    idx_hist_sync_5core(IDX_L1_HIST_RECV_L1, IDX_L1_HIST_SUM, 2u, 0u, cur_q, n_peers, 2048u, IDX_L1_HIST_OWN);

    if (tile_idx != 0u) {
        const uint32_t grp = tile_idx / BH_BCAST_GROUP;
        noc_write_bulk(coords[0], IDX_L1_HIST_RECV_L2 + (grp - 1u) * 8192u, IDX_L1_HIST_SUM, hist_bytes);
        noc_wait_writes();
        PHYS_WR32(BH_DONE_BUF_ADDR + 0u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 4u, tok_l2);
        PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
        FENCE_L1();
        noc_write_async(coords[0], BH_DONE_SLOTS_ADDR + tile_idx * 16u, BH_DONE_BUF_ADDR, 16u);
        noc_wait_writes();
        return;
    }

    // Tile 0: gather all other group leaders into disjoint IDX_L1_HIST_RECV_L2 and accumulate into IDX_L1_HIST_SUM
    uint32_t n_leaders = 0u;
    for (uint32_t L = BH_BCAST_GROUP; L < n_tiles; L += BH_BCAST_GROUP) {
        BH_WAIT(PHYS_RD32(BH_DONE_SLOTS_ADDR + L * 16u + 4u) == tok_l2, 0x10000000u, 0xBADF1100u | (L & 0xFFu));
        ++n_leaders;
    }
    FENCE();
    if (n_leaders > 0u) {
        idx_hist_sync_5core(IDX_L1_HIST_RECV_L2, IDX_L1_HIST_SUM, 2u, 0u, cur_q, n_leaders, 2048u, IDX_L1_HIST_SUM);
    }
}

// M10c: idx_pair_better & idx_select_ties_exact moved above idx_hist_worker_range for 5-core sub=5.

// Zero-scan per-tile (gt, eq) accumulator directly from each pass's untouched IDX_L1_HIST_OWN!
[[gnu::noinline]] static void idx_accum_own_hist(uint32_t cur_q, uint32_t pass) {
    const uint32_t *valid_arr = reinterpret_cast<const uint32_t *>(IDX_L1_VALID);
    const BhIdxThr *thr = reinterpret_cast<const BhIdxThr *>(IDX_L1_THR);
    const uint32_t *h_own = reinterpret_cast<const uint32_t *>(IDX_L1_HIST_OWN);
    uint32_t *my_gt = reinterpret_cast<uint32_t *>(IDX_L1_MY_GT);
    BhIdxCntEntry *my_cnt = reinterpret_cast<BhIdxCntEntry *>(IDX_L1_MY_CNT_B);
    for (uint32_t q = 0u; q < cur_q; ++q) {
        const uint8_t m = thr->mode[q];
        const uint32_t *hq = h_own + q * 64u;
        if (pass == 1u) {
            if (m == 2u) {
                my_gt[q] = valid_arr[q];
                my_cnt[q].gt = uint16_t(valid_arr[q]);
                my_cnt[q].eq = 0u;
            } else {
                uint32_t g = 0u;
                for (uint32_t b = thr->b1[q] + 1u; b < 64u; ++b) g += hq[b];
                my_gt[q] = g;
            }
        } else if (pass == 2u) {
            if (m == 2u) continue;
            const uint32_t b2 = thr->thr_key[q] & 63u;
            uint32_t g = my_gt[q];
            for (uint32_t b = b2 + 1u; b < 64u; ++b) g += hq[b];
            if (m == 1u) {
                my_gt[q] = g;
            } else {
                my_cnt[q].gt = uint16_t(g);
                my_cnt[q].eq = uint16_t(hq[b2]);
            }
        } else {
            if (m == 2u || thr->shift[q] != 14u) continue;
            const uint32_t b3 = thr->thr_key[q] & 63u;
            uint32_t g = my_gt[q];
            for (uint32_t b = b3 + 1u; b < 64u; ++b) g += hq[b];
            my_cnt[q].gt = uint16_t(g);
            my_cnt[q].eq = uint16_t(hq[b3]);
        }
    }
    FENCE_L1();
}

// 5-core fast-reject parallel emit into IDX_L1_EMIT_STAGE + single-wait batched NoC drain!
[[gnu::noinline]] static void idx_emit_local(uint32_t tile_idx, uint32_t n_tiles, uint32_t cur_q, uint32_t score_stride,
                                             uint32_t p0_tile, uint32_t step_p, uint32_t topk_k,
                                             uint32_t cur_out_l1, uint32_t g_noc, uint32_t g_coord) {
    const BhIdxThr *thr = reinterpret_cast<const BhIdxThr *>(IDX_L1_THR);
    const BhIdxCntEntry *my_cnt = reinterpret_cast<const BhIdxCntEntry *>(IDX_L1_MY_CNT_B);
    const uint32_t *plan_all = reinterpret_cast<const uint32_t *>(IDX_L1_EMIT_PLAN_B);
    BhIdxEmitMeta *meta = reinterpret_cast<BhIdxEmitMeta *>(IDX_L1_EMIT_META);

    for (uint32_t q_beg = 0u; q_beg < cur_q;) {
        uint32_t cur = IDX_L1_EMIT_STAGE;
        uint32_t q_end = q_beg;
        while (q_end < cur_q) {
            const uint32_t pe = plan_all[q_end * n_tiles + tile_idx];
            const uint32_t pe_gt_off = pe & 0x3FFu;
            const uint32_t pe_eq_off = (pe >> 10) & 0x3FFu;
            const uint32_t eq_cap    = (pe >> 20) & 0x3FFu;
            const uint32_t ng_exp = my_cnt[q_end].gt;
            const uint8_t m = thr->mode[q_end];
            const uint32_t gt_dst = cur_out_l1 + (q_end * topk_k + pe_gt_off) * 8u;
            const uint32_t eq_dst = (m == 0u)
                                        ? (IDX_L1_TIE_BUF + (q_end * BH_IDX_MAX_TIES + pe_eq_off) * 8u)
                                        : (cur_out_l1 + (q_end * topk_k + thr->gt_cnt[q_end] + pe_eq_off) * 8u);
            const uint32_t gt_src = cur + (gt_dst & 63u);
            const uint32_t after_gt = (ng_exp > 0u) ? ((gt_src + ng_exp * 8u + 63u) & ~63u) : cur;
            const uint32_t eq_src = after_gt + (eq_dst & 63u);
            const uint32_t after_eq = (eq_cap > 0u) ? ((eq_src + eq_cap * 8u + 63u) & ~63u) : after_gt;
            if (after_eq > IDX_L1_EMIT_END && q_end > q_beg) break;
            meta[q_end].gt_src = gt_src;
            meta[q_end].gt_dst = gt_dst;
            meta[q_end].eq_src = eq_src;
            meta[q_end].eq_dst = eq_dst;
            meta[q_end].ng_exp = uint16_t(ng_exp);
            meta[q_end].eq_cap = uint16_t(eq_cap);
            meta[q_end].ng = 0u;
            meta[q_end].ne = 0u;
            cur = after_eq;
            ++q_end;
        }
        FENCE_L1();

        idx_hist_sync_5core(IDX_L1_SCORES, IDX_L1_EMIT_META, 4u, q_beg, q_end, score_stride, p0_tile, step_p);

        bool any_tx = false;
        for (uint32_t q = q_beg; q < q_end; ++q) {
            const uint32_t ng = meta[q].ng;
            const uint32_t ne = meta[q].ne;
            if (ng > 0u) {
                if (tile_idx == 0u) {
                    const uint32_t *s32 = reinterpret_cast<const uint32_t *>(meta[q].gt_src);
                    uint32_t *d32 = reinterpret_cast<uint32_t *>(meta[q].gt_dst);
                    for (uint32_t i = 0u; i < ng * 2u; ++i) d32[i] = s32[i];
                } else {
                    noc_write_bulk_on(g_noc, g_coord, meta[q].gt_dst, meta[q].gt_src, ng * 8u);
                    any_tx = true;
                }
            }
            if (ne > 0u) {
                if (tile_idx == 0u) {
                    const uint32_t *s32 = reinterpret_cast<const uint32_t *>(meta[q].eq_src);
                    uint32_t *d32 = reinterpret_cast<uint32_t *>(meta[q].eq_dst);
                    for (uint32_t i = 0u; i < ne * 2u; ++i) d32[i] = s32[i];
                } else {
                    noc_write_bulk_on(g_noc, g_coord, meta[q].eq_dst, meta[q].eq_src, ne * 8u);
                    any_tx = true;
                }
            }
        }
        if (any_tx) {
            noc_wait_writes_on(g_noc);
        }
        q_beg = q_end;
    }
    FENCE_L1();
}

// M9a: BH_CMD_INDEX_TOPK — Tile 0 master.
[[gnu::noinline]] static void exec_index_topk_master(uint32_t seq, uint32_t n_tiles) {
    const uint64_t t_all0 = wall_clock64();
    uint64_t cy_in = 0ull, cy_comp = 0ull, cy_hist = 0ull, cy_cnt = 0ull, cy_emit = 0ull;
    const uint32_t pcie_coord = PHYS_RD32(BH_HOST_PCIE_COORD_ADDR);
    const uint64_t dma_base = (uint64_t(PHYS_RD32(BH_HOST_DMA_HI_ADDR)) << 32) | PHYS_RD32(BH_HOST_DMA_LO_ADDR);
    if (dma_base != 0ull) {
        noc_read_wide_bulk(pcie_coord, dma_base + BH_DMA_CMD_OFFSET, BH_MOE_CMD_ADDR, sizeof(BhIndexTopkDesc));
    }
    BhIndexTopkDesc *desc = reinterpret_cast<BhIndexTopkDesc *>(BH_MOE_CMD_ADDR);
    const uint32_t dram_base = desc->dram_scratch_base;
    const uint32_t num_q = desc->num_q;
    const uint32_t k_len_total = desc->k_len_total;
    const uint32_t n_strips_chip = desc->n_strips_chip;
    const uint32_t chip_id = desc->chip_id;
    const uint32_t n_chips = desc->n_chips;
    const uint32_t topk_k = desc->topk_k;
    const uint32_t phases = (desc->flags & BH_IDX_FLAG_HIFI2) ? 2u : 1u;
    const bool is_bfp8 = (desc->flags & BH_IDX_FLAG_BFP8_K) != 0u;
    if (!num_q || !topk_k || !n_chips) return;

    const uint32_t num_waves = (num_q + BH_IDX_WAVE_Q - 1u) / BH_IDX_WAVE_Q;
    const uint32_t sync_base = g_moe_sync_seq;
    g_moe_sync_seq += num_waves * 16u + 16u;
    desc->sync_base = sync_base;
    FENCE_L1();

    PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_INDEX_TOPK);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, uint32_t(sizeof(BhIndexTopkDesc)));
    PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
    FENCE_L1();
    tree_bcast_master(n_tiles, BH_MOE_CMD_ADDR, uint32_t(sizeof(BhIndexTopkDesc)), 0u, 0u,
                      BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);

    const uint32_t my_strips = (n_strips_chip > 0u) ? ((n_strips_chip - 1u) / n_tiles + 1u) : 0u;
    const uint32_t score_stride = my_strips << 4;
    const uint32_t my_dram_coord = PHYS_RD32(BH_OWN_DRAM_COORD_ADDR);
    const uint32_t my_k_base = dram_base; // Tile 0 has ch_slot == 0
    const uint32_t step_p = n_tiles * n_chips * 16u;
    const uint32_t p0_tile = chip_id * 16u;
    const uint32_t dma_in_off[2] = {BH_IDX_DMA_IN0, BH_IDX_DMA_IN1};
    const uint32_t dma_out_off[2] = {BH_IDX_DMA_OUT0, BH_IDX_DMA_OUT1};
    const uint32_t l1_out_addr[2] = {IDX_L1_OUT0, IDX_L1_OUT1};

    uint32_t sync_cur = sync_base;
    uint32_t prev_q = 0u;

    for (uint32_t w = 0u; w < num_waves; ++w) {
        const uint32_t slot = w & 1u;
        const uint32_t prev_slot = slot ^ 1u;
        const uint32_t q_rem = num_q - w * BH_IDX_WAVE_Q;
        const uint32_t cur_q = (q_rem < BH_IDX_WAVE_Q) ? q_rem : BH_IDX_WAVE_Q;
        const uint32_t n_pairs = (cur_q + 1u) >> 1;
        const uint32_t cur_in_bytes = 0x01100u + n_pairs * 16384u;
        const uint32_t cur_out_l1 = l1_out_addr[slot];
        // M10c: packed_plan_bytes = cur_q * n_tiles * 4u

        const uint32_t tok_go    = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p1_l1 = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p1_l2 = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p1_bc = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p2_l1 = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p2_l2 = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p2_bc = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p3_l1 = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p3_l2 = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p3_bc = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_cnt   = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_plan  = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_emit  = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

        const uint64_t tin0 = wall_clock64();
        BH_WAIT(PHYS_RD32(BH_STREAM_IN_RDY_ADDR) >= (w + 1u), 0x40000000u, 0xBADF0100u | (w & 0xFFu));
        noc_read_wide_bulk(pcie_coord, dma_base + dma_in_off[slot], IDX_L1_W_BASE, cur_in_bytes);

        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_go);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, cur_q);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, cur_in_bytes);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, cur_out_l1);
        FENCE_L1();
        tree_bcast_master(n_tiles, IDX_L1_W_BASE, cur_in_bytes, 0u, 0u, BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
        cy_in += (wall_clock64() - tin0);

        // Overlap previous wave DMA output write behind Tile 0's current wave Tensix compute!
        if (w >= 1u) {
            if (w >= 2u) {
                BH_WAIT(PHYS_RD32(BH_PF_HOST_ACK_ADDR) >= (w - 1u), 0x40000000u, 0xBADF0200u | (w & 0xFFu));
            }
            noc_write_wide_bulk(pcie_coord, dma_base + dma_out_off[prev_slot],
                                l1_out_addr[prev_slot], prev_q * topk_k * 8u);
            PHYS_WR32(BH_DONE_BUF_ADDR + 0u, w);
            PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
            PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
            PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
            FENCE_L1();
            noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET + 16u + uint64_t(prev_slot) * 16u,
                                BH_DONE_BUF_ADDR, 16u);
        }

        const uint32_t *lims = reinterpret_cast<const uint32_t *>(IDX_L1_LIM_BASE);
        uint32_t *valid_arr = reinterpret_cast<uint32_t *>(IDX_L1_VALID);
        for (uint32_t q = 0u; q < cur_q; ++q) {
            const uint32_t le = (lims[q] < k_len_total) ? lims[q] : k_len_total;
            valid_arr[q] = idx_calc_valid_keys(le, my_strips, p0_tile, step_p);
        }
        FENCE_L1();

        const uint64_t tc0 = wall_clock64();
        idx_compute_wave_scores(my_strips, my_dram_coord, my_k_base, cur_q, phases, is_bfp8);
        if (w >= 1u) {
            noc_wait_writes();
        }
        const uint64_t th0 = wall_clock64();
        cy_comp += (th0 - tc0);

        // Pass 1: 5-core parallel 6-bit top radix histogram + per-strip max (for Pass 2/3/Emit strip pruning)!
        idx_hist_sync_5core(IDX_L1_SCORES, IDX_L1_HIST_OWN, 0u, 0u, cur_q, score_stride, IDX_L1_VALID, 0u);
        idx_tree_sum_hist(0u, n_tiles, cur_q, tok_p1_l1, tok_p1_l2);

        BhIdxThr *thr = reinterpret_cast<BhIdxThr *>(IDX_L1_THR);
        const uint32_t *h_all = reinterpret_cast<const uint32_t *>(IDX_L1_HIST_SUM);
        for (uint32_t q = 0u; q < cur_q; ++q) {
            const uint32_t *hq = h_all + q * 64u;
            uint32_t tot = 0u;
            for (uint32_t b = 0u; b < 64u; ++b) tot += hq[b];
            if (tot <= topk_k) {
                thr->mode[q] = 2u; // ALL_VALID
                thr->need[q] = tot;
                thr->b1[q] = 0u;
                thr->gt_cnt[q] = tot;
                thr->eq_cnt[q] = 0u;
            } else {
                uint32_t acc = 0u, win_b = 0u;
                for (int b = 63; b >= 0; --b) {
                    if (acc + hq[b] >= topk_k) { win_b = uint32_t(b); break; }
                    acc += hq[b];
                }
                thr->mode[q] = 0u;
                thr->b1[q] = win_b;
                thr->gt_cnt[q] = acc;
            }
        }
        thr->any_deep = 0u;
        FENCE_L1();
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_p1_bc);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, 0u);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, 0u);
        FENCE_L1();
        tree_bcast_master(n_tiles, IDX_L1_THR, uint32_t(sizeof(BhIdxThr)), 0u, 0u,
                          BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
        idx_accum_own_hist(cur_q, 1u);

        // Pass 2: next 6-bit radix histogram inside b1[q]
        idx_hist_sync_5core(IDX_L1_SCORES, IDX_L1_HIST_OWN, 1u, 0u, cur_q, score_stride, IDX_L1_VALID, IDX_L1_THR);
        idx_tree_sum_hist(0u, n_tiles, cur_q, tok_p2_l1, tok_p2_l2);

        uint32_t any_deep = 0u;
        for (uint32_t q = 0u; q < cur_q; ++q) {
            if (thr->mode[q] == 2u) continue;
            const uint32_t *hq = h_all + q * 64u;
            uint32_t acc = thr->gt_cnt[q], win_b = 0u;
            for (int b = 63; b >= 0; --b) {
                if (acc + hq[b] >= topk_k) { win_b = uint32_t(b); break; }
                acc += hq[b];
            }
            thr->thr_key[q] = (thr->b1[q] << 6) | win_b;
            thr->shift[q] = 20u;
            thr->gt_cnt[q] = acc;
            thr->eq_cnt[q] = hq[win_b];
            thr->need[q] = topk_k - acc;
            if (hq[win_b] > BH_IDX_MAX_TIES) {
                thr->mode[q] = 1u; // NEED_PASS3
                any_deep = 1u;
            } else {
                thr->mode[q] = 0u; // EXACT_TIES_TO_T0
            }
        }
        thr->any_deep = any_deep;
        FENCE_L1();
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_p2_bc);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, any_deep);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, 0u);
        FENCE_L1();
        tree_bcast_master(n_tiles, IDX_L1_THR, uint32_t(sizeof(BhIdxThr)), 0u, 0u,
                          BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
        idx_accum_own_hist(cur_q, 2u);

        // Optional Pass 3 (only if any query has > 384 ties in the same 12-bit bucket)
        if (any_deep != 0u) {
            idx_hist_sync_5core(IDX_L1_SCORES, IDX_L1_HIST_OWN, 3u, 0u, cur_q, score_stride, IDX_L1_VALID, IDX_L1_THR);
            idx_tree_sum_hist(0u, n_tiles, cur_q, tok_p3_l1, tok_p3_l2);
            for (uint32_t q = 0u; q < cur_q; ++q) {
                if (thr->mode[q] != 1u) continue;
                const uint32_t *hq = h_all + q * 64u;
                uint32_t acc = thr->gt_cnt[q], win_b = 0u;
                for (int b = 63; b >= 0; --b) {
                    if (acc + hq[b] >= topk_k) { win_b = uint32_t(b); break; }
                    acc += hq[b];
                }
                thr->thr_key[q] = (thr->thr_key[q] << 6) | win_b;
                thr->shift[q] = 14u;
                thr->gt_cnt[q] = acc;
                thr->eq_cnt[q] = hq[win_b];
                thr->need[q] = topk_k - acc;
                thr->mode[q] = (hq[win_b] > BH_IDX_MAX_TIES) ? 3u : 0u;
            }
            thr->any_deep = 0u;
            FENCE_L1();
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_p3_bc);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, 0u);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, 0u);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, 0u);
            FENCE_L1();
            tree_bcast_master(n_tiles, IDX_L1_THR, uint32_t(sizeof(BhIdxThr)), 0u, 0u,
                              BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
            idx_accum_own_hist(cur_q, 3u);
        }

        // Gather zero-scan per-tile (gt, eq) counts -> compute exact destination offsets -> mcast compact emit_plan
        const uint64_t tcnt0 = wall_clock64();
        cy_hist += (tcnt0 - th0);
        {
            const uint32_t *s32 = reinterpret_cast<const uint32_t *>(IDX_L1_MY_CNT_B);
            uint32_t *d32 = reinterpret_cast<uint32_t *>(IDX_L1_CNT_TBL);
            for (uint32_t i = 0u; i < cur_q; ++i) d32[i] = s32[i];
        }
        for (uint32_t t = 1u; t < n_tiles; ++t) {
            BH_WAIT(PHYS_RD32(BH_DONE_SLOTS_ADDR + t * 16u + 4u) == tok_cnt, 0x10000000u, 0xBADF2000u | (t & 0xFFu));
        }
        FENCE();

        // M10c: 5-core parallel cnt_tbl -> packed 4B emit_plan (15 KiB instead of 30 KiB mcast!)
        idx_hist_sync_5core(IDX_L1_CNT_TBL, IDX_L1_EMIT_PLAN_B, 6u, 0u, cur_q, n_tiles, 0u, 0u);
        const uint32_t packed_plan_bytes = cur_q * n_tiles * 4u;
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_plan);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, packed_plan_bytes);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, 0u);
        FENCE_L1();
        tree_bcast_master(n_tiles, IDX_L1_EMIT_PLAN_B, packed_plan_bytes, 0u, 0u,
                          BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
        const uint64_t tem0 = wall_clock64();
        cy_cnt += (tem0 - tcnt0);

        idx_emit_local(0u, n_tiles, cur_q, score_stride, p0_tile, step_p, topk_k, cur_out_l1, NOC0_BASE, 0u);
        for (uint32_t t = 1u; t < n_tiles; ++t) {
            BH_WAIT(PHYS_RD32(BH_DONE_SLOTS_ADDR + t * 16u + 4u) == tok_emit, 0x10000000u, 0xBADF3000u | (t & 0xFFu));
        }
        FENCE();

        // M10c: Tile 0 5-core parallel exact tie select (mode 0) & -INFINITY/-1 padding (mode 2)!
        idx_hist_sync_5core(cur_out_l1, IDX_L1_TIE_BUF, 5u, 0u, cur_q, topk_k, 0u, 0u);
        cy_emit += (wall_clock64() - tem0);
        prev_q = cur_q;
    }

    // Push final wave output + slot_done + wait all slaves seq + DMA done
    const uint32_t last_slot = (num_waves - 1u) & 1u;
    if (num_waves >= 2u) {
        BH_WAIT(PHYS_RD32(BH_PF_HOST_ACK_ADDR) >= (num_waves - 1u), 0x40000000u, 0xBADF02FFu);
    }
    noc_write_wide_bulk(pcie_coord, dma_base + dma_out_off[last_slot],
                        l1_out_addr[last_slot], prev_q * topk_k * 8u);
    noc_wait_writes();
    PHYS_WR32(BH_DONE_BUF_ADDR + 0u, num_waves);
    PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
    FENCE_L1();
    noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET + 16u + uint64_t(last_slot) * 16u,
                        BH_DONE_BUF_ADDR, 16u);
    noc_wait_writes();

    for (uint32_t t = 1u; t < n_tiles; ++t) {
        BH_WAIT(PHYS_RD32(BH_DONE_SLOTS_ADDR + t * 16u) == seq, 0x10000000u, 0xBADF4000u | (t & 0xFFu));
    }
    const uint64_t cy_tot = wall_clock64() - t_all0;
    PHYS_WR32(BH_PF_PROF_ADDR + 0u, uint32_t(cy_in >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 4u, uint32_t(cy_comp >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 8u, uint32_t(cy_hist >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 12u, uint32_t(cy_cnt >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 16u, uint32_t(cy_emit >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 20u, uint32_t(cy_tot >> 10));
    FENCE_L1();
    PHYS_WR32(BH_DONE_BUF_ADDR + 0u, seq);
    PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
    FENCE_L1();
    noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET, BH_DONE_BUF_ADDR, 16u);
    noc_wait_writes();
}

// M9a: BH_CMD_INDEX_TOPK — slave tile worker.
[[gnu::noinline]] static void exec_index_topk_slave(uint32_t tile_idx, uint32_t n_tiles, uint32_t cmd_bytes,
                                                    uint32_t seq) {
    const uint32_t t0_noc1 = PHYS_RD32(BH_TILE0_NOC1_COORD_ADDR);
    const bool use_noc1 = ((tile_idx & 1u) != 0u) && (t0_noc1 != 0u);
    const uint32_t g_noc = use_noc1 ? NOC1_BASE : NOC0_BASE;
    const uint32_t g_coord = use_noc1 ? t0_noc1 : PHYS_RD32(BH_TILE0_COORD_ADDR);
    const bool is_leader = ((tile_idx % BH_BCAST_GROUP) == 0u) && (PHYS_RD32(BH_MCAST_COUNT_ADDR) == 0u);

    if (is_leader) {
        PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_INDEX_TOPK);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, cmd_bytes);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
        FENCE_L1();
        tree_bcast_leader(tile_idx, n_tiles, BH_MOE_CMD_ADDR, cmd_bytes, 0u, 0u,
                          BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);
    }

    const BhIndexTopkDesc *desc = reinterpret_cast<const BhIndexTopkDesc *>(BH_MOE_CMD_ADDR);
    const uint32_t dram_base = desc->dram_scratch_base;
    const uint32_t tile_dram_stride = desc->tile_dram_stride;
    const uint32_t num_q = desc->num_q;
    const uint32_t k_len_total = desc->k_len_total;
    const uint32_t n_strips_chip = desc->n_strips_chip;
    const uint32_t chip_id = desc->chip_id;
    const uint32_t n_chips = desc->n_chips;
    const uint32_t topk_k = desc->topk_k;
    const uint32_t phases = (desc->flags & BH_IDX_FLAG_HIFI2) ? 2u : 1u;
    const bool packed_ch = (desc->flags & BH_IDX_FLAG_PACKED_CH) != 0u;
    const bool is_bfp8 = (desc->flags & BH_IDX_FLAG_BFP8_K) != 0u;

    const uint32_t num_waves = (num_q + BH_IDX_WAVE_Q - 1u) / BH_IDX_WAVE_Q;
    const uint32_t my_strips = (n_strips_chip > tile_idx) ? ((n_strips_chip - 1u - tile_idx) / n_tiles + 1u) : 0u;
    const uint32_t score_stride = my_strips << 4;
    const uint32_t my_dram_coord = PHYS_RD32(BH_OWN_DRAM_COORD_ADDR);
    const uint32_t k_strip_b = is_bfp8 ? BH_IDX_STRIP_BYTES_BFP8 : BH_IDX_STRIP_BYTES;
    const uint32_t my_k_base = packed_ch
                                   ? (dram_base + bh_index_tile_strip_prefix(tile_idx, n_strips_chip, n_tiles) * k_strip_b)
                                   : (dram_base + (tile_idx >> 3) * tile_dram_stride);
    const uint32_t step_p = n_tiles * n_chips * 16u;
    const uint32_t p0_tile = (tile_idx * n_chips + chip_id) * 16u;

    uint32_t sync_cur = desc->sync_base;
    uint32_t last_dn = 0u;

    auto wait_bcast = [&](uint32_t tok, uint32_t bcast_addr, uint32_t bcast_bytes, uint32_t err_code) {
        BH_WAIT(PHYS_RD32(BH_PF_SUB_SYNC_ADDR) == tok, 0x10000000u, err_code | (tile_idx & 0xFFu));
        if (is_leader) {
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 4u));
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 8u));
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 12u));
            FENCE_L1();
            tree_bcast_leader(tile_idx, n_tiles, bcast_addr, bcast_bytes, 0u, 0u,
                              BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
        }
        FENCE();
    };

    for (uint32_t w = 0u; w < num_waves; ++w) {
        const uint32_t tok_go    = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p1_l1 = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p1_l2 = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p1_bc = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p2_l1 = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p2_l2 = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p2_bc = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p3_l1 = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p3_l2 = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_p3_bc = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_cnt   = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_plan  = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_emit  = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

        BH_WAIT(PHYS_RD32(BH_PF_SUB_SYNC_ADDR) == tok_go, 0x10000000u, 0xBADF5000u | (tile_idx & 0xFFu));
        const uint32_t cur_q = PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 4u);
        const uint32_t cur_in_bytes = PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 8u);
        const uint32_t cur_out_l1 = PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 12u);
        if (is_leader) {
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_go);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, cur_q);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, cur_in_bytes);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, cur_out_l1);
            FENCE_L1();
            tree_bcast_leader(tile_idx, n_tiles, IDX_L1_W_BASE, cur_in_bytes, 0u, 0u,
                              BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
        }
        FENCE();

        const uint32_t *lims = reinterpret_cast<const uint32_t *>(IDX_L1_LIM_BASE);
        uint32_t *valid_arr = reinterpret_cast<uint32_t *>(IDX_L1_VALID);
        for (uint32_t q = 0u; q < cur_q; ++q) {
            const uint32_t le = (lims[q] < k_len_total) ? lims[q] : k_len_total;
            valid_arr[q] = idx_calc_valid_keys(le, my_strips, p0_tile, step_p);
        }
        FENCE_L1();

        idx_compute_wave_scores(my_strips, my_dram_coord, my_k_base, cur_q, phases, is_bfp8);

        // Pass 1: 5-core parallel 6-bit top radix histogram + per-strip max!
        idx_hist_sync_5core(IDX_L1_SCORES, IDX_L1_HIST_OWN, 0u, 0u, cur_q, score_stride, IDX_L1_VALID, 0u);
        idx_tree_sum_hist(tile_idx, n_tiles, cur_q, tok_p1_l1, tok_p1_l2);
        wait_bcast(tok_p1_bc, IDX_L1_THR, uint32_t(sizeof(BhIdxThr)), 0xBADF5100u);
        idx_accum_own_hist(cur_q, 1u);

        // Pass 2
        idx_hist_sync_5core(IDX_L1_SCORES, IDX_L1_HIST_OWN, 1u, 0u, cur_q, score_stride, IDX_L1_VALID, IDX_L1_THR);
        idx_tree_sum_hist(tile_idx, n_tiles, cur_q, tok_p2_l1, tok_p2_l2);
        wait_bcast(tok_p2_bc, IDX_L1_THR, uint32_t(sizeof(BhIdxThr)), 0xBADF5200u);
        idx_accum_own_hist(cur_q, 2u);

        const BhIdxThr *thr = reinterpret_cast<const BhIdxThr *>(IDX_L1_THR);
        if (thr->any_deep != 0u) {
            idx_hist_sync_5core(IDX_L1_SCORES, IDX_L1_HIST_OWN, 3u, 0u, cur_q, score_stride, IDX_L1_VALID, IDX_L1_THR);
            idx_tree_sum_hist(tile_idx, n_tiles, cur_q, tok_p3_l1, tok_p3_l2);
            wait_bcast(tok_p3_bc, IDX_L1_THR, uint32_t(sizeof(BhIdxThr)), 0xBADF5300u);
            idx_accum_own_hist(cur_q, 3u);
        }

        // Send zero-scan per-tile counts to Tile 0 (full 128 B = 64B-aligned multiple)
        noc_write_bulk_on(g_noc, g_coord, IDX_L1_CNT_TBL + tile_idx * BH_IDX_WAVE_Q * 4u,
                          IDX_L1_MY_CNT_B, BH_IDX_WAVE_Q * 4u);
        noc_wait_writes_on(g_noc);
        send_done_slot_on(g_noc, g_coord, tile_idx, 0u, tok_cnt);

        const uint32_t plan_bytes = cur_q * n_tiles * 4u;
        wait_bcast(tok_plan, IDX_L1_EMIT_PLAN_B, plan_bytes, 0xBADF5400u);

        idx_emit_local(tile_idx, n_tiles, cur_q, score_stride, p0_tile, step_p, topk_k, cur_out_l1, g_noc, g_coord);
        last_dn = tok_emit;
        send_done_slot_on(g_noc, g_coord, tile_idx, 0u, last_dn);
    }

    send_done_slot_on(g_noc, g_coord, tile_idx, seq, last_dn);
}

// -----------------------------------------------------------------------------
// M9c: Fused on-chip 2x wo_a -> 5-core pack_km -> K-sharded wo_b streaming chain (BH_CMD_STREAM_WO_CHAIN = 11u)
[[gnu::noinline]] static void exec_stream_wo_chain_master(uint32_t seq, uint32_t n_tiles) {
    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const uint32_t pcie_coord = PHYS_RD32(BH_HOST_PCIE_COORD_ADDR);
    const uint64_t dma_base = (uint64_t(PHYS_RD32(BH_HOST_DMA_HI_ADDR)) << 32) | PHYS_RD32(BH_HOST_DMA_LO_ADDR);
    if (dma_base == 0ull) return;

    noc_read_wide_bulk(pcie_coord, dma_base + BH_DMA_CMD_OFFSET, BH_MOE_CMD_ADDR, sizeof(BhStreamWoChainDesc));
    BhStreamWoChainDesc *desc = reinterpret_cast<BhStreamWoChainDesc *>(BH_MOE_CMD_ADDR);
    const uint32_t total_b = desc->total_b;
    const uint32_t chunk_b = desc->chunk_b;
    if (!total_b || !chunk_b) return;
    const uint32_t num_chunks = (total_b + chunk_b - 1u) / chunk_b;
    const uint32_t k_a = desc->k_a;
    const uint32_t out_rows_a = desc->out_rows_a;
    const uint32_t k_b = 2u * out_rows_a;
    const uint32_t out_rows_b = desc->out_rows_b;
    const uint32_t oa_stride_bytes = k_b * 2u;
    const uint32_t out_b_stride = out_rows_b * 2u;
    const uint32_t flags = desc->flags;
    const bool km_flag = (flags & BH_BATCH_FLAG_KM_PACKED) != 0u;
    const bool p8_flag = (flags & BH_BATCH_FLAG_PACKED8) != 0u;
    const BhGsqRun *r_a0 = &run_tbl[desc->run_a0];
    const BhGsqRun *r_a1 = &run_tbl[desc->run_a1];
    const BhGsqRun *r_b  = &run_tbl[desc->run_b];

    const uint32_t in_al = ((((chunk_b + 7u) >> 3) * k_a * 16u) + 63u) & ~63u;
    const uint32_t out_al = ((chunk_b * out_b_stride) + 63u) & ~63u;
    const uint32_t dma_in_a0[2] = {0u, 2u * in_al};
    const uint32_t dma_in_a1[2] = {in_al, 3u * in_al};
    const uint32_t dma_out[2]   = {4u * in_al, 4u * in_al + out_al};

    const uint32_t sync_base = g_moe_sync_seq;
    g_moe_sync_seq += num_chunks * 6u + 8u;
    desc->sync_base = sync_base;
    FENCE_L1();

    PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_WO_CHAIN);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, uint32_t(sizeof(BhStreamWoChainDesc)));
    PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
    FENCE_L1();
    tree_bcast_master(n_tiles, BH_MOE_CMD_ADDR, uint32_t(sizeof(BhStreamWoChainDesc)), 0u, 0u,
                      BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);

    auto calc_a_in_bytes = [&](uint32_t cb) -> uint32_t {
        if (cb >= 2u && (km_flag || p8_flag)) return ((cb + 7u) >> 3) * k_a * 16u;
        return cb * k_a * 2u;
    };

    // Pull chunk 0 A0 input synchronously (host pre-packed chunks 0..min(1, num_chunks-1) before doorbell!)
    const uint32_t b0_init = (total_b < chunk_b) ? total_b : chunk_b;
    noc_read_wide_bulk(pcie_coord, dma_base + dma_in_a0[0], desc->l1_in[0], calc_a_in_bytes(b0_init));

    uint32_t sync_cur = sync_base;
    bool a0_prefetched = false;
    uint32_t prev_b = 0u;

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t slot = c & 1u;
        const uint32_t prev_slot = slot ^ 1u;
        const uint32_t rem_b = total_b - c * chunk_b;
        const uint32_t cur_b = (rem_b < chunk_b) ? rem_b : chunk_b;
        const uint32_t cur_a_in_bytes = calc_a_in_bytes(cur_b);

        const uint32_t tok_a0_go = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_a0_dn = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_a1_go = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_a1_dn = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_b_go  = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_b_dn  = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

        if (c >= 1u) {
            if (a0_prefetched) {
                noc_wait_outstanding_id(2u);
                noc_reads_landed(0x56u);
                FENCE();
                a0_prefetched = false;
            } else {
                BH_WAIT(PHYS_RD32(BH_STREAM_IN_RDY_ADDR) >= (c + 1u), 0x40000000u, 0xBADE6000u | (c & 0xFFu));
                noc_read_wide_bulk(pcie_coord, dma_base + dma_in_a0[slot], desc->l1_in[0], cur_a_in_bytes);
            }
        }

        // Stage 1: A0[c] (l1_in[0] -> l1_oa_raw [+0], stride k_b*2), overlapped with y[c-1] write + a1[c] Read-ID-2!
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_a0_go);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, cur_b);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, desc->l1_in[0]);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, desc->l1_oa_raw);
        FENCE_L1();
        tree_bcast_master(n_tiles, desc->l1_in[0], cur_a_in_bytes, 0u, 0u,
                          BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);

        if (c >= 1u) {
            if (c >= 2u) {
                BH_WAIT(PHYS_RD32(BH_PF_HOST_ACK_ADDR) >= (c - 1u), 0x40000000u, 0xBADE6100u | (c & 0xFFu));
            }
            noc_write_wide_bulk(pcie_coord, dma_base + dma_out[prev_slot],
                                desc->l1_out[prev_slot], prev_b * out_b_stride);
            PHYS_WR32(BH_DONE_BUF_ADDR + 0u, c);
            PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
            PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
            PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
            FENCE_L1();
            noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET + 16u + uint64_t(prev_slot) * 16u,
                                BH_DONE_BUF_ADDR, 16u);
        }
        noc_read_wide_bulk_async_id(2u, pcie_coord, dma_base + dma_in_a1[slot], desc->l1_in[1], cur_a_in_bytes);

        stream_dense_exec_chunk(r_a0, 0u, 0u, cur_b, desc->l1_in[0], desc->l1_oa_raw,
                                oa_stride_bytes, km_flag, p8_flag, true, NOC0_BASE, 0u);
        if (c >= 1u) {
            noc_wait_writes();
        }
        for (uint32_t t = 1u; t < n_tiles; ++t) {
            BH_WAIT(PHYS_RD32(BH_DONE_SLOTS_ADDR + t * 16u + 4u) == tok_a0_dn, 0x10000000u, 0xBADE6200u | (t & 0xFFu));
        }
        FENCE_L1();

        // Stage 2: Wait a1[c] Read-ID-2 -> A1[c] (l1_in[1] -> l1_oa_raw + out_rows_a*2, stride k_b*2)!
        noc_wait_outstanding_id(2u);
        noc_reads_landed(0x57u);
        FENCE();

        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_a1_go);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, cur_b);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, desc->l1_in[1]);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, desc->l1_oa_raw + out_rows_a * 2u);
        FENCE_L1();
        tree_bcast_master(n_tiles, desc->l1_in[1], cur_a_in_bytes, 0u, 0u,
                          BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);

        auto try_prefetch_next_a0 = [&]() {
            if (!a0_prefetched && (c + 1u < num_chunks) && PHYS_RD32(BH_STREAM_IN_RDY_ADDR) >= (c + 2u)) {
                const uint32_t rem_n = total_b - (c + 1u) * chunk_b;
                const uint32_t nxt_b = (rem_n < chunk_b) ? rem_n : chunk_b;
                noc_read_wide_bulk_async_id(2u, pcie_coord, dma_base + dma_in_a0[prev_slot],
                                            desc->l1_in[0], calc_a_in_bytes(nxt_b));
                a0_prefetched = true;
            }
        };
        try_prefetch_next_a0();

        stream_dense_exec_chunk(r_a1, 0u, 0u, cur_b, desc->l1_in[1], desc->l1_oa_raw + out_rows_a * 2u,
                                oa_stride_bytes, km_flag, p8_flag, true, NOC0_BASE, 0u);
        try_prefetch_next_a0();
        for (uint32_t t = 1u; t < n_tiles; ++t) {
            BH_WAIT(PHYS_RD32(BH_DONE_SLOTS_ADDR + t * 16u + 4u) == tok_a1_dn, 0x10000000u, 0xBADE6300u | (t & 0xFFu));
        }
        FENCE_L1();

        // Stage 3: 5-core pack_km(l1_oa_raw -> l1_oa_km) on Tile 0 -> mcast -> K-sharded wo_b[c] -> l1_out[slot]!
        uint32_t b_in_addr = desc->l1_oa_raw;
        uint32_t b_in_bytes = oa_stride_bytes;
        if (cur_b >= 2u) {
            pack_km_bf16_sync(desc->l1_oa_raw, desc->l1_oa_km, k_b >> 4, cur_b, oa_stride_bytes);
            b_in_addr = desc->l1_oa_km;
            b_in_bytes = ((cur_b + 7u) >> 3) * k_b * 16u;
        }
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_b_go);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, cur_b);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, b_in_addr);
        PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, desc->l1_out[slot]);
        FENCE_L1();
        tree_bcast_master(n_tiles, b_in_addr, b_in_bytes, 0u, 0u,
                          BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);

        try_prefetch_next_a0();
        stream_dense_exec_chunk(r_b, 0u, 0u, cur_b, b_in_addr, desc->l1_out[slot],
                                out_b_stride, true, false, true, NOC0_BASE, 0u);
        try_prefetch_next_a0();
        for (uint32_t t = 1u; t < n_tiles; ++t) {
            BH_WAIT(PHYS_RD32(BH_DONE_SLOTS_ADDR + t * 16u + 4u) == tok_b_dn, 0x10000000u, 0xBADE6400u | (t & 0xFFu));
        }
        FENCE_L1();
        prev_b = cur_b;
    }

    // Push final chunk output + slot_done + wait all slaves seq + DMA done
    const uint32_t last_slot = (num_chunks - 1u) & 1u;
    if (num_chunks >= 2u) {
        BH_WAIT(PHYS_RD32(BH_PF_HOST_ACK_ADDR) >= (num_chunks - 1u), 0x40000000u, 0xBADE61FFu);
    }
    noc_write_wide_bulk(pcie_coord, dma_base + dma_out[last_slot],
                        desc->l1_out[last_slot], prev_b * out_b_stride);
    noc_wait_writes();
    PHYS_WR32(BH_DONE_BUF_ADDR + 0u, num_chunks);
    PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
    FENCE_L1();
    noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET + 16u + uint64_t(last_slot) * 16u,
                        BH_DONE_BUF_ADDR, 16u);
    noc_wait_writes();

    for (uint32_t t = 1u; t < n_tiles; ++t) {
        BH_WAIT(PHYS_RD32(BH_DONE_SLOTS_ADDR + t * 16u) == seq, 0x10000000u, 0xBADE6500u | (t & 0xFFu));
    }
    PHYS_WR32(BH_DONE_BUF_ADDR + 0u, seq);
    PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
    FENCE_L1();
    noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET, BH_DONE_BUF_ADDR, 16u);
    noc_wait_writes();
}

// M9c: Fused on-chip 2x wo_a -> pack_km -> K-sharded wo_b streaming chain — slave tile worker.
[[gnu::noinline]] static void exec_stream_wo_chain_slave(uint32_t tile_idx, uint32_t n_tiles, uint32_t cmd_bytes,
                                                         uint32_t seq) {
    const BhGsqRun *run_tbl = reinterpret_cast<const BhGsqRun *>(BH_EXT_RUN_TABLE_ADDR);
    const uint32_t t0_noc1 = PHYS_RD32(BH_TILE0_NOC1_COORD_ADDR);
    const bool use_noc1 = ((tile_idx & 1u) != 0u) && (t0_noc1 != 0u);
    const uint32_t g_noc = use_noc1 ? NOC1_BASE : NOC0_BASE;
    const uint32_t g_coord = use_noc1 ? t0_noc1 : PHYS_RD32(BH_TILE0_COORD_ADDR);
    const bool is_leader = ((tile_idx % BH_BCAST_GROUP) == 0u) && (PHYS_RD32(BH_MCAST_COUNT_ADDR) == 0u);

    if (is_leader) {
        PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_WO_CHAIN);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, cmd_bytes);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
        FENCE_L1();
        tree_bcast_leader(tile_idx, n_tiles, BH_MOE_CMD_ADDR, cmd_bytes, 0u, 0u,
                          BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);
    }

    const BhStreamWoChainDesc *desc = reinterpret_cast<const BhStreamWoChainDesc *>(BH_MOE_CMD_ADDR);
    const uint32_t num_chunks = (desc->total_b + desc->chunk_b - 1u) / desc->chunk_b;
    const uint32_t k_a = desc->k_a;
    const uint32_t k_b = 2u * desc->out_rows_a;
    const uint32_t oa_stride_bytes = k_b * 2u;
    const uint32_t out_b_stride = desc->out_rows_b * 2u;
    const uint32_t flags = desc->flags;
    const bool km_flag = (flags & BH_BATCH_FLAG_KM_PACKED) != 0u;
    const bool p8_flag = (flags & BH_BATCH_FLAG_PACKED8) != 0u;
    const BhGsqRun *r_a0 = &run_tbl[desc->run_a0];
    const BhGsqRun *r_a1 = &run_tbl[desc->run_a1];
    const BhGsqRun *r_b  = &run_tbl[desc->run_b];
    uint32_t sync_cur = desc->sync_base;
    uint32_t last_dn = 0u;

    auto wait_stage = [&](uint32_t tok_go, uint32_t k_in_dim, bool st_km, bool st_p8,
                          uint32_t &cur_b_o, uint32_t &in_a_o, uint32_t &out_a_o, uint32_t err) {
        BH_WAIT(PHYS_RD32(BH_PF_SUB_SYNC_ADDR) == tok_go, 0x10000000u, err | (tile_idx & 0xFFu));
        cur_b_o = PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 4u);
        in_a_o  = PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 8u);
        out_a_o = PHYS_RD32(BH_PF_SUB_SYNC_ADDR + 12u);
        if (is_leader) {
            const uint32_t in_bytes = (cur_b_o >= 2u && (st_km || st_p8))
                                          ? (((cur_b_o + 7u) >> 3) * k_in_dim * 16u) : (cur_b_o * k_in_dim * 2u);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_go);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, cur_b_o);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, in_a_o);
            PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, out_a_o);
            FENCE_L1();
            tree_bcast_leader(tile_idx, n_tiles, in_a_o, in_bytes, 0u, 0u,
                              BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR);
        }
    };

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t tok_a0_go = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_a0_dn = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_a1_go = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_a1_dn = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_b_go  = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
        const uint32_t tok_b_dn  = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

        uint32_t cur_b = 0u, in_addr = 0u, out_addr = 0u;
        wait_stage(tok_a0_go, k_a, km_flag, p8_flag, cur_b, in_addr, out_addr, 0xBADE7000u);
        stream_dense_exec_chunk(r_a0, 0u, tile_idx, cur_b, in_addr, out_addr,
                                oa_stride_bytes, km_flag, p8_flag, true, g_noc, g_coord);
        last_dn = tok_a0_dn;
        send_done_slot_on(g_noc, g_coord, tile_idx, 0u, last_dn);

        wait_stage(tok_a1_go, k_a, km_flag, p8_flag, cur_b, in_addr, out_addr, 0xBADE7100u);
        stream_dense_exec_chunk(r_a1, 0u, tile_idx, cur_b, in_addr, out_addr,
                                oa_stride_bytes, km_flag, p8_flag, true, g_noc, g_coord);
        last_dn = tok_a1_dn;
        send_done_slot_on(g_noc, g_coord, tile_idx, 0u, last_dn);

        wait_stage(tok_b_go, k_b, true, false, cur_b, in_addr, out_addr, 0xBADE7200u);
        stream_dense_exec_chunk(r_b, 0u, tile_idx, cur_b, in_addr, out_addr,
                                out_b_stride, true, false, true, g_noc, g_coord);
        last_dn = tok_b_dn;
        send_done_slot_on(g_noc, g_coord, tile_idx, 0u, last_dn);
    }

    send_done_slot_on(g_noc, g_coord, tile_idx, seq, last_dn);
}

// -----------------------------------------------------------------------------
// M10b: 120-Tile Token-Parallel 16-Head Flash Sparse Attention (BH_CMD_SPARSE_ATTN = 12u)

[[gnu::noinline]] static void sa_5core_sync(uint32_t sub, uint32_t src, uint32_t dst,
                                            uint32_t e0, uint32_t e1, uint32_t total) {
    if (total <= 1u) {
        sa_worker_range(sub, src, dst, e0, e1, 0u, total);
        return;
    }
    PHYS_WR32(BH_TRISC_EXTRA0_ADDR, e0);
    PHYS_WR32(BH_TRISC_EXTRA1_ADDR, e1);
    const uint32_t ck_word = BH_TRISC_MODE_SA_WORK | ((sub & 7u) << 16);
    uint32_t b1 = 0u;
    const uint32_t seq = launch_5core_split(src, dst, ck_word, 0u, total, b1);
    sa_worker_range(sub, src, dst, e0, e1, 0u, b1);
    wait_trisc_unpack(seq);
}

// Configure/restore Tensix FPU AddrMods shared by Q*K^T and P*V in BH_CMD_SPARSE_ATTN.
[[gnu::noinline]] static void sa_tensix_begin() {
    wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_SFPU);
    math_pack_config(BH_FMT_BF16, uint32_t(DataFormat::BF16), uint32_t(DataFormat::FP32), true);
    pack_config(true, true, false);
    pack_source_y_stride(64u);
    TTI_SETC16(15u, 0x0800u);
    TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(16u, 0x4000u);
    TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(18u, 0x4010u);
    TTI_SETC16(34u, 0x8000u);
    TTI_SETC16(19u, 0x8080u);
    TTI_SETC16(35u, 0x8000u);
    g_replay_mode = 0u;
}

[[gnu::noinline]] static void sa_tensix_end() {
    wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_SFPU);
    set_addr_mod<3u, AddrMod{.srca_incr = 16u, .srcb_incr = 8u}>();
    set_addr_mod<4u, AddrMod{.srca_clear = true, .srcb_clear = true, .fidelity_incr = 1u}>();
    set_addr_mod<6u, AddrMod{.srca_clear = true, .srcb_clear = true, .dst_incr = 8u, .fidelity_clear = true}>();
    set_addr_mod<7u, AddrMod{.srca_clear = true, .srcb_clear = true, .fidelity_clear = true}>();
    pack_source_y_stride(64u);
    pack_config(true, true, false);
    unpack1_descriptor(uint32_t(DataFormat::BF16), 4u * MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
    cfg(113u, 0x00000008u);
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u);
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETADCXX(2u, 63u, 0u);
    TTI_SETADCXX(4u, 15u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    g_replay_mode = 0u;
    FENCE_L1();
}

// Execute 1 complete token `tok` on the owning tile (tile_idx == tok % n_tiles, so tok % 8 == tile_idx % 8!).
// Output lands in SA_L1_OUT_BUF (16 KiB BF16 or 32 KiB FP32).
[[gnu::noinline]] static void sa_exec_tile_token(const BhSparseAttnDesc *desc, uint32_t tok,
                                                 uint32_t my_dram_coord, const uint32_t *dram_coords,
                                                 uint64_t *prof_cy) {
    const uint64_t tin0 = prof_cy ? wall_clock64() : 0ull;
    const uint32_t dram_base = desc->dram_scratch_base;
    const uint32_t flags = desc->flags;
    const bool ckv_bf16 = (flags & BH_SA_FLAG_CKV_BF16) != 0u;
    const bool out_fp32 = (flags & BH_SA_FLAG_OUT_FP32) != 0u;
    const uint32_t phases = (flags & BH_SA_FLAG_LOFI) ? 1u : 2u;
    const uint32_t scale_bits = desc->scale_bits ? desc->scale_bits : 0x3D3504F3u; // 1/sqrt(512)
    const uint32_t slot = tok >> 3;

    // 1. Read local Q[tok] (16 KiB), tok_meta (64 B), and sel_idx (<= 2 KiB) from tok's striped DRAM channel!
    const uint32_t tok_dram_coord = dram_coords[tok & 7u];
    (void)my_dram_coord;
    read_strip(tok_dram_coord, dram_base + desc->meta_dram_off + slot * 64u, 64u, SA_L1_META, 0u);
    read_strip(tok_dram_coord, dram_base + desc->q_dram_off + slot * BH_SA_Q_ROW_BYTES,
               BH_SA_Q_ROW_BYTES, SA_L1_Q_RAW, 0u);
    if (desc->sel_stride_bytes > 0u) {
        read_strip(tok_dram_coord, dram_base + desc->sel_dram_off + slot * desc->sel_stride_bytes,
                   desc->sel_stride_bytes, SA_L1_SEL_IDX, 0u);
    }
    noc_wait_outstanding_id(0u);
    noc_reads_landed(0x70u);
    FENCE();

    const BhSparseAttnTokMeta *meta = reinterpret_cast<const BhSparseAttnTokMeta *>(SA_L1_META);
    const uint32_t win_row0 = meta->win_row0;
    const uint32_t n_win = meta->n_win;
    const uint32_t n_sel = (meta->n_sel <= BH_SA_MAX_SEL) ? meta->n_sel : BH_SA_MAX_SEL;
    const uint32_t n_win_blks = (n_win + BH_SA_BLK_ROWS - 1u) >> 6;
    const uint32_t n_sel_blks = (n_sel + BH_SA_BLK_ROWS - 1u) >> 6;
    const uint32_t total_blks = n_win_blks + n_sel_blks;

    if (total_blks == 0u) {
        const uint32_t words = (out_fp32 ? BH_SA_O_FP32_BYTES : BH_SA_O_BF16_BYTES) >> 2;
        uint32_t *z32 = reinterpret_cast<uint32_t *>(SA_L1_OUT_BUF);
        for (uint32_t i = 0u; i < words; i += 4u) {
            z32[i + 0u] = 0u; z32[i + 1u] = 0u; z32[i + 2u] = 0u; z32[i + 3u] = 0u;
        }
        FENCE_L1();
        if (prof_cy) prof_cy[0] += wall_clock64() - tin0;
        return;
    }

    // Initialize online softmax state: m[h] = sink[h], den[h] = 1.0f (rows 1..3 of DEN = 1.0f for sfpu_recip_16)
    uint32_t *m32 = reinterpret_cast<uint32_t *>(SA_L1_M);
    uint32_t *d32 = reinterpret_cast<uint32_t *>(SA_L1_DEN);
    uint32_t *a32 = reinterpret_cast<uint32_t *>(SA_L1_ALPHA);
    for (uint32_t h = 0u; h < 16u; ++h) {
        m32[h] = desc->sink_bits[h];
        d32[h] = 0x3F800000u; // 1.0f
        a32[h] = 0u;
    }
    for (uint32_t i = 16u; i < 64u; ++i) {
        d32[i] = 0x3F800000u; // safe positive 1.0f for unused sfprecip lanes
        a32[i] = 0xC2C80000u; // -100.0f for unused exp_negative lanes
    }
    FENCE_L1();

    // 5-core pack Q[16][512] -> col-major Q_A[32][16][16] (16 KiB)
    sa_5core_sync(0u, SA_L1_Q_RAW, SA_L1_Q_A, 0u, 0u, 32u);

    const uint32_t *sel_idx = reinterpret_cast<const uint32_t *>(SA_L1_SEL_IDX);
    const uint32_t ckv_stride = ckv_bf16 ? BH_SA_BF16_ROW_BYTES : BH_SA_FP4_DRAM_STRIDE;

    auto issue_kv_block = [&](uint32_t bi, uint32_t dst_raw, uint32_t rid) {
        if (bi < n_win_blks) {
            const uint32_t j0 = bi << 6;
            const uint32_t jb = ((n_win - j0) < BH_SA_BLK_ROWS) ? (n_win - j0) : BH_SA_BLK_ROWS;
            const uint32_t wbase = dram_base + desc->win_dram_off;
            for (uint32_t j = 0u; j < jb; ++j) {
                const uint32_t r = win_row0 + j0 + j;
                read_strip(dram_coords[r & 7u], wbase + (r >> 3) * BH_SA_BF16_ROW_BYTES,
                           BH_SA_BF16_ROW_BYTES, dst_raw + j * BH_SA_BF16_ROW_BYTES, rid);
            }
        } else {
            const uint32_t j0 = (bi - n_win_blks) << 6;
            const uint32_t jb = ((n_sel - j0) < BH_SA_BLK_ROWS) ? (n_sel - j0) : BH_SA_BLK_ROWS;
            const uint32_t cbase = dram_base + desc->ckv_dram_off;
            for (uint32_t j = 0u; j < jb; ++j) {
                const uint32_t r = sel_idx[j0 + j];
                read_strip(dram_coords[r & 7u], cbase + (r >> 3) * ckv_stride,
                           ckv_stride, dst_raw + j * ckv_stride, rid);
            }
        }
    };

    // Prime Block 0 KV reads into SA_L1_KV_RAW0 (ID 0)
    issue_kv_block(0u, SA_L1_KV_RAW0, 0u);
    if (prof_cy) prof_cy[0] += wall_clock64() - tin0;

    uint32_t cached_qk_g8 = 0u;
    uint32_t rep_a = 0u, rep_b = 0u, rep_c = 0u;

    for (uint32_t bi = 0u; bi < total_blks; ++bi) {
        const uint64_t tkv0 = prof_cy ? wall_clock64() : 0ull;
        const bool is_win = (bi < n_win_blks);
        const uint32_t jb = is_win
                                ? (((n_win - (bi << 6)) < BH_SA_BLK_ROWS) ? (n_win - (bi << 6)) : BH_SA_BLK_ROWS)
                                : (((n_sel - ((bi - n_win_blks) << 6)) < BH_SA_BLK_ROWS)
                                       ? (n_sel - ((bi - n_win_blks) << 6))
                                       : BH_SA_BLK_ROWS);
        const uint32_t pad_jb = (jb + 15u) & ~15u;
        const uint32_t n_jt = pad_jb >> 4;
        const uint32_t g8 = pad_jb >> 3;
        const uint32_t cur_raw = (bi & 1u) ? SA_L1_KV_RAW1 : SA_L1_KV_RAW0;
        const uint32_t cur_rid = bi & 1u;

        // Wait for Block bi KV reads, then IMMEDIATELY launch Block bi+1 reads into the other raw buffer!
        noc_wait_outstanding_id(cur_rid);
        noc_reads_landed(0x71u);
        FENCE();
        if (bi + 1u < total_blks) {
            const uint32_t nxt_raw = ((bi + 1u) & 1u) ? SA_L1_KV_RAW1 : SA_L1_KV_RAW0;
            issue_kv_block(bi + 1u, nxt_raw, (bi + 1u) & 1u);
        }

        // 5-core unpack raw KV -> dual-use SA_L1_KV_KM (BF16 [32][pad_jb][16])
        const uint32_t unpack_sub = (!is_win && !ckv_bf16) ? 1u : 2u;
        sa_5core_sync(unpack_sub, cur_raw, SA_L1_KV_KM, jb, pad_jb, pad_jb);
        const uint64_t tqk0 = prof_cy ? wall_clock64() : 0ull;
        if (prof_cy) prof_cy[1] += tqk0 - tkv0;

        // FPU Pass 1: S[pad_jb, 16] = KV_KM * Q_A^T (K = 512 = 32 tiles, g8 in {2,4,6,8})
        unpack0_config(BH_FMT_BF16, 16u, 16u, 180u, false, false);
        unpack0_destination(16u);
        TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCXX(1u, 1023u, 0u);
        const uint32_t x_datums = g8 * 128u;
        unpack1_descriptor(uint32_t(DataFormat::BF16), x_datums);
        cfg(113u, 0x00000008u);
        tensix_instruction(TT_OP_SETADCXX(2u, x_datums - 1u, 0u));
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

        if (cached_qk_g8 != g8) {
            if (phases == 1u) {
                tensix_instruction(TT_OP_REPLAY(0u, g8 + 1u, 0u, 1u));
                TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
                for (uint32_t i = 0u; i + 1u < g8; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
                tensix_instruction(TT_OP_MVMUL(2u, 0u, 6u, (g8 - 1u) * 8u));

                tensix_instruction(TT_OP_REPLAY(16u, g8 + 1u, 0u, 1u));
                TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
                for (uint32_t i = 0u; i + 1u < g8; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
                tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, (g8 - 1u) * 8u));

                rep_a = TT_OP_REPLAY(0u, g8 + 1u, 0u, 0u);
                rep_b = TT_OP_REPLAY(16u, g8 + 1u, 0u, 0u);
            } else {
                tensix_instruction(TT_OP_REPLAY(0u, g8 + 1u, 0u, 1u));
                TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
                for (uint32_t i = 0u; i + 1u < g8; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, (g8 - 1u) * 8u));

                tensix_instruction(TT_OP_REPLAY(10u, g8, 0u, 1u));
                for (uint32_t i = 0u; i + 1u < g8; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
                tensix_instruction(TT_OP_MVMUL(2u, 0u, 6u, (g8 - 1u) * 8u));

                tensix_instruction(TT_OP_REPLAY(18u, g8, 0u, 1u));
                for (uint32_t i = 0u; i + 1u < g8; ++i) tensix_instruction(TT_OP_MVMUL(0u, 0u, 3u, i * 8u));
                tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, (g8 - 1u) * 8u));

                rep_a = TT_OP_REPLAY(0u, g8 + 1u, 0u, 0u);
                rep_b = TT_OP_REPLAY(10u, g8, 0u, 0u);
                rep_c = TT_OP_REPLAY(18u, g8, 0u, 0u);
            }
            cached_qk_g8 = g8;
        }

        for (uint32_t z = 0u; z < g8; ++z) {
            tensix_instruction(TT_OP_ZEROACC(1u, 0u, 0u, 0u, z));
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        set_base_cfg(L1Base::Unpack0, SA_L1_Q_A);
        set_base_cfg(L1Base::Unpack1, SA_L1_KV_KM);
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 5u);
        if (phases == 1u) {
            for (uint32_t g = 0u; g < 8u; ++g) {
                TTI(unpacr({.flip_src = true}));
                TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                tensix_instruction(rep_a);
                tensix_instruction(rep_a);
                tensix_instruction(rep_a);
                tensix_instruction(rep_b);
            }
        } else {
            for (uint32_t g = 0u; g < 8u; ++g) {
                TTI(unpacr({.flip_src = true}));
                TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                tensix_instruction(rep_a); tensix_instruction(rep_b);
                tensix_instruction(rep_a); tensix_instruction(rep_b);
                tensix_instruction(rep_a); tensix_instruction(rep_b);
                tensix_instruction(rep_a); tensix_instruction(rep_c);
            }
        }
        TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
        pack_dst_contiguous(SA_L1_S_BUF, 0u, pad_jb);
        wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
        TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);

        const uint64_t tsf0 = prof_cy ? wall_clock64() : 0ull;
        if (prof_cy) prof_cy[2] += tsf0 - tqk0;

        // 5-core softmax prep: S*scale, m_new, alpha=m_old-m_new, diff=S*scale-m_new
        sa_5core_sync(3u, SA_L1_S_BUF, 0u, jb | (pad_jb << 16), scale_bits, 16u);

        // Hardware SFPU exp_negative on diff[0..pad_jb) (strictly rows [0..63], zero Dst RWC wrap!)
        unpack0_config(uint32_t(DataFormat::FP32), 64u, 1u, 0u, false, true);
        unpack0_destination(64u);
        TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
        set_base_cfg(L1Base::Unpack0, SA_L1_S_BUF);
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, pad_jb * 16u - 1u));
        TTI_SETADC(1u, 0u, 2u, 0u);
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 0u));
        TTI(unpacr({}));
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);

        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        const uint32_t s_exp_iters = pad_jb >> 2;
        for (uint32_t r = 0u; r < s_exp_iters; ++r) {
            sfpu_exp_neg_64();
        }
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        pack_dst_contiguous(SA_L1_S_BUF, 0u, pad_jb);
        wait_tensix(WAIT_PACK | WAIT_SFPU | WAIT_UNPACK0);
        TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);

        // Separately run SFPU exp_negative on alpha[0..15] at Dst row 0 (never touches row 64!)
        TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
        set_base_cfg(L1Base::Unpack0, SA_L1_ALPHA);
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, 63u));
        TTI_SETADC(1u, 0u, 2u, 0u);
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 0u));
        TTI(unpacr({}));
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        sfpu_exp_neg_64();
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        pack_dst_contiguous(SA_L1_ALPHA, 0u, 1u);
        wait_tensix(WAIT_PACK | WAIT_SFPU | WAIT_UNPACK0);
        TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
        FENCE_L1();

        // 5-core P row-sum -> den update + RNE BF16 pack P_km[n_jt][16][16]
        sa_5core_sync(4u, SA_L1_S_BUF, SA_L1_P_KM, jb, n_jt, 16u);

        const uint64_t tpv0 = prof_cy ? wall_clock64() : 0ull;
        if (prof_cy) prof_cy[3] += tpv0 - tsf0;

        // FPU Pass 2: PV[32][16][16] = P_km * KV_KM (zero transpose! KV_KM is directly SrcA!)
        unpack0_config(BH_FMT_BF16, 16u, 16u, 180u, false, false);
        unpack0_destination(16u);
        TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCXX(1u, 1023u, 0u);
        unpack1_descriptor(uint32_t(DataFormat::BF16), 256u);
        cfg(113u, 0x00000008u);
        TTI_SETADCXX(2u, 255u, 0u);

        const uint32_t kv_strip_bytes = pad_jb * 32u;
        for (uint32_t kt = 0u; kt < 32u; ++kt) {
            TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
            TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            set_base_cfg(L1Base::Unpack0, SA_L1_KV_KM + kt * kv_strip_bytes);
            set_base_cfg(L1Base::Unpack1, SA_L1_P_KM);
            TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 5u);
            TTI(unpacr({.flip_src = true})); // All n_jt <= 4 tiles fit in 1 SrcA unpack!
            for (uint32_t jt = 0u; jt < n_jt; ++jt) {
                const bool last_jt = (jt + 1u == n_jt);
                TTI(unpacr({.unpacker = 1u, .ch0_y = 1u, .flip_src = true}));
                if (phases == 1u) {
                    TTI_MVMUL(0u, 0u, 3u, 0u);
                    if (last_jt) TTI_MVMUL(3u, 0u, 7u, 8u);
                    else         TTI_MVMUL(2u, 0u, 6u, 8u);
                } else {
                    TTI_MVMUL(0u, 0u, 3u, 0u);
                    TTI_MVMUL(0u, 0u, 4u, 8u);
                    TTI_MVMUL(0u, 0u, 3u, 0u);
                    if (last_jt) TTI_MVMUL(3u, 0u, 7u, 8u);
                    else         TTI_MVMUL(2u, 0u, 6u, 8u);
                }
            }
            TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
            pack_dst_contiguous(SA_L1_PV_OUT + kt * 1024u, 0u, 16u);
            wait_tensix(WAIT_PACK);
            TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
        }
        wait_tensix(WAIT_PACK | WAIT_FPU | WAIT_UNPACK0 | WAIT_UNPACK1);
        FENCE_L1();

        // 5-core O_acc update
        sa_5core_sync(5u, SA_L1_PV_OUT, SA_L1_O_ACC, (bi == 0u) ? 1u : 0u, 0u, 16u);
        if (prof_cy) prof_cy[4] += wall_clock64() - tpv0;
    }

    // Final SFPU 23-bit exact reciprocal inv_den[0..15] = 1.0f / den[0..15] + 5-core output normalize!
    const uint64_t tnorm0 = prof_cy ? wall_clock64() : 0ull;
    unpack0_config(uint32_t(DataFormat::FP32), 64u, 1u, 0u, false, true);
    unpack0_destination(64u);
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    set_base_cfg(L1Base::Unpack0, SA_L1_DEN);
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, 63u));
    TTI_SETADC(1u, 0u, 2u, 0u);
    tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 0u));
    TTI(unpacr({}));
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    sfpu_recip_16();
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    pack_dst_contiguous(SA_L1_INV_DEN, 0u, 1u);
    wait_tensix(WAIT_PACK | WAIT_SFPU | WAIT_UNPACK0);
    TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
    FENCE_L1();

    sa_5core_sync(6u, SA_L1_O_ACC, SA_L1_OUT_BUF, out_fp32 ? 1u : 0u, 0u, 16u);
    if (prof_cy) prof_cy[4] += wall_clock64() - tnorm0;
}

[[gnu::noinline]] static void exec_sparse_attn_master(uint32_t seq, uint32_t n_tiles) {
    const uint64_t t_all0 = wall_clock64();
    uint64_t prof_cy[6] = {}; // [0]=in, [1]=kv, [2]=qk, [3]=sf, [4]=pv+norm, [5]=dl

    const uint32_t pcie_coord = PHYS_RD32(BH_HOST_PCIE_COORD_ADDR);
    const uint64_t dma_base = (uint64_t(PHYS_RD32(BH_HOST_DMA_HI_ADDR)) << 32) | PHYS_RD32(BH_HOST_DMA_LO_ADDR);
    if (dma_base != 0ull) {
        noc_read_wide_bulk(pcie_coord, dma_base + BH_DMA_CMD_OFFSET, BH_MOE_CMD_ADDR, sizeof(BhSparseAttnDesc));
    }
    BhSparseAttnDesc *desc = reinterpret_cast<BhSparseAttnDesc *>(BH_MOE_CMD_ADDR);
    const uint32_t num_tokens = desc->num_tokens;
    const uint32_t flags = desc->flags;
    const bool out_fp32 = (flags & BH_SA_FLAG_OUT_FP32) != 0u;
    const bool skip_read = (flags & BH_SA_FLAG_SKIP_READ) != 0u;
    const bool direct_dma = (dma_base != 0ull) && ((flags & BH_SA_FLAG_DIRECT_DMA) != 0u);
    const uint32_t o_row_bytes = out_fp32 ? BH_SA_O_FP32_BYTES : BH_SA_O_BF16_BYTES;
    const uint32_t burst_t = BH_WIDE_OUT_MAX_BYTES / o_row_bytes; // 24 (BF16) or 12 (FP32)
    const uint32_t n_waves = (num_tokens + n_tiles - 1u) / n_tiles;
    const uint32_t max_bursts_per_wave = (n_tiles + burst_t - 1u) / burst_t;

    const uint32_t sync_base = g_moe_sync_seq;
    g_moe_sync_seq += n_waves * (2u + max_bursts_per_wave * 2u) + 8u;
    desc->sync_base = sync_base;
    FENCE_L1();

    PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_SPARSE_ATTN);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, uint32_t(sizeof(BhSparseAttnDesc)));
    PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, 0u);
    PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
    FENCE_L1();
    tree_bcast_master(n_tiles, BH_MOE_CMD_ADDR, sizeof(BhSparseAttnDesc), 0u, 0u,
                      BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);

    sa_init_e4m3_lut();
    sa_tensix_begin();

    const uint32_t my_dram_coord = PHYS_RD32(BH_OWN_DRAM_COORD_ADDR);
    const uint32_t *dram_coords = reinterpret_cast<const uint32_t *>(BH_DRAM_COORDS_ADDR);
    const uint32_t *coords = reinterpret_cast<const uint32_t *>(BH_TILE_COORDS_ADDR);
    const bool has_mcast = (PHYS_RD32(BH_MCAST_COUNT_ADDR) > 0u);
    uint32_t sync_cur = sync_base;
    uint32_t global_burst = 0u;

    for (uint32_t w = 0u; w < n_waves; ++w) {
        const uint32_t t_base = w * n_tiles;
        const uint32_t wave_n = ((num_tokens - t_base) < n_tiles) ? (num_tokens - t_base) : n_tiles;
        const uint32_t tok_comp = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

        // Tile 0 always owns token t_base (since wave_n >= 1)
        sa_exec_tile_token(desc, t_base, my_dram_coord, dram_coords, prof_cy);
        if (desc->o_dram_off != 0u) {
            noc_write_bulk(dram_coords[t_base & 7u], desc->dram_scratch_base + desc->o_dram_off + (t_base >> 3) * o_row_bytes,
                           SA_L1_OUT_BUF, o_row_bytes);
            noc_wait_writes();
        }

        const uint64_t tdl0 = wall_clock64();
        if (!skip_read) {
            const uint32_t wave_bursts = (wave_n + burst_t - 1u) / burst_t;
            for (uint32_t b = 0u; b < wave_bursts; ++b, ++global_burst) {
                const uint32_t b0 = b * burst_t;
                const uint32_t nb = ((wave_n - b0) < burst_t) ? (wave_n - b0) : burst_t;
                const uint32_t tok_bgo = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
                const uint32_t tok_bdn = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);
                const uint32_t slot = global_burst & 1u;
                const uint32_t g_dst = direct_dma
                                           ? (slot ? 0x60000u : 0x00000u)
                                           : ((dma_base != 0ull && slot != 0u) ? BH_WIDE_IN_ADDR : BH_GATHER_ADDR);

                // Wait ONLY for tiles in burst [b0, b0+nb) to finish computing (+0 slot, disjoint from +4 tok_bdn!)
                for (uint32_t t = (b0 == 0u ? 1u : b0); t < b0 + nb; ++t) {
                    BH_WAIT(PHYS_RD32(BH_DONE_SLOTS_ADDR + t * 16u + 0u) == tok_comp, 0x20000000u, 0xBADF1000u | (t & 0xFFu));
                }
                if (dma_base != 0ull && global_burst >= 2u) {
                    BH_WAIT(PHYS_RD32(BH_PF_HOST_ACK_ADDR) >= (global_burst - 1u), 0x40000000u,
                            0xBADF2000u | (global_burst & 0xFFu));
                }
                PHYS_WR32(BH_PF_SUB_BUF_ADDR + 0u, tok_bgo);
                PHYS_WR32(BH_PF_SUB_BUF_ADDR + 4u, b0);
                PHYS_WR32(BH_PF_SUB_BUF_ADDR + 8u, nb);
                PHYS_WR32(BH_PF_SUB_BUF_ADDR + 12u, g_dst);
                FENCE_L1();
                if (has_mcast) {
                    // Slaves only wait on their OWN burst token -> immune to causal-ramp heterogeneous latency!
                    noc_mcast_all(BH_PF_SUB_BUF_ADDR, BH_PF_SUB_SYNC_ADDR, 16u);
                    noc_mcast_wait_sent();
                } else {
                    for (uint32_t t = (b0 == 0u ? 1u : b0); t < b0 + nb; ++t) {
                        noc_write_async(coords[t], BH_PF_SUB_SYNC_ADDR, BH_PF_SUB_BUF_ADDR, 16u);
                    }
                    noc_wait_writes();
                }

                if (b0 == 0u) {
                    if (direct_dma) {
                        noc_write_wide_bulk(pcie_coord, dma_base + uint64_t(g_dst), SA_L1_OUT_BUF, o_row_bytes);
                        noc_wait_writes();
                    } else {
                        const uint32_t *s32 = reinterpret_cast<const uint32_t *>(SA_L1_OUT_BUF);
                        uint32_t *d32 = reinterpret_cast<uint32_t *>(g_dst);
                        const uint32_t words = o_row_bytes >> 2;
                        for (uint32_t i = 0u; i < words; i += 4u) {
                            const uint32_t v0 = s32[i], v1 = s32[i + 1u], v2 = s32[i + 2u], v3 = s32[i + 3u];
                            d32[i] = v0; d32[i + 1u] = v1; d32[i + 2u] = v2; d32[i + 3u] = v3;
                        }
                    }
                }
                for (uint32_t t = (b0 == 0u ? 1u : b0); t < b0 + nb; ++t) {
                    BH_WAIT(PHYS_RD32(BH_DONE_SLOTS_ADDR + t * 16u + 4u) == tok_bdn, 0x20000000u, 0xBADF3000u | (t & 0xFFu));
                }
                FENCE_L1();

                if (dma_base != 0ull) {
                    if (!direct_dma) {
                        noc_write_wide_bulk(pcie_coord, dma_base + (slot ? 0x60000ull : 0x00000ull),
                                            g_dst, nb * o_row_bytes);
                        noc_wait_writes();
                    }
                    PHYS_WR32(BH_DONE_BUF_ADDR + 0u, global_burst + 1u);
                    PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
                    PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
                    PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
                    FENCE_L1();
                    noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET + 16u + uint64_t(slot) * 16u,
                                        BH_DONE_BUF_ADDR, 16u);
                    noc_wait_writes();
                } else {
                    PHYS_WR32(BH_ARG1_ADDR, global_burst + 1u);
                    FENCE_L1();
                    BH_WAIT(PHYS_RD32(BH_PF_HOST_ACK_ADDR) >= (global_burst + 1u), 0x40000000u,
                            0xBADF4000u | (global_burst & 0xFFu));
                }
            }
        }
        prof_cy[5] += wall_clock64() - tdl0;
    }

    sa_tensix_end();

    for (uint32_t t = 1u; t < n_tiles; ++t) {
        BH_WAIT(PHYS_RD32(BH_DONE_SLOTS_ADDR + t * 16u) == seq, 0x10000000u, 0xBADF5000u | (t & 0xFFu));
    }
    const uint64_t cy_tot = wall_clock64() - t_all0;
    PHYS_WR32(BH_PF_PROF_ADDR + 0u, uint32_t(prof_cy[0] >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 4u, uint32_t(prof_cy[1] >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 8u, uint32_t(prof_cy[2] >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 12u, uint32_t(prof_cy[3] >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 16u, uint32_t(prof_cy[4] >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 20u, uint32_t(prof_cy[5] >> 10));
    PHYS_WR32(BH_PF_PROF_ADDR + 24u, uint32_t(cy_tot >> 10));
    FENCE_L1();

    if (dma_base != 0ull) {
        PHYS_WR32(BH_DONE_BUF_ADDR + 0u, seq);
        PHYS_WR32(BH_DONE_BUF_ADDR + 4u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_DONE_BUF_ADDR + 12u, 0u);
        FENCE_L1();
        noc_write_wide_bulk(pcie_coord, dma_base + BH_DMA_DONE_OFFSET, BH_DONE_BUF_ADDR, 16u);
        noc_wait_writes();
    }
}

[[gnu::noinline]] static void exec_sparse_attn_slave(uint32_t tile_idx, uint32_t n_tiles, uint32_t cmd_bytes,
                                                     uint32_t seq) {
    const uint32_t t0_noc1 = PHYS_RD32(BH_TILE0_NOC1_COORD_ADDR);
    const bool use_noc1 = ((tile_idx & 1u) != 0u) && (t0_noc1 != 0u);
    const uint32_t g_noc = use_noc1 ? NOC1_BASE : NOC0_BASE;
    const uint32_t g_coord = use_noc1 ? t0_noc1 : PHYS_RD32(BH_TILE0_COORD_ADDR);
    const bool is_leader = ((tile_idx % BH_BCAST_GROUP) == 0u) && (PHYS_RD32(BH_MCAST_COUNT_ADDR) == 0u);

    if (is_leader) {
        PHYS_WR32(BH_BCAST_BUF_ADDR + 0u, BH_SLAVE_OP_SPARSE_ATTN);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 4u, cmd_bytes);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 8u, 0u);
        PHYS_WR32(BH_BCAST_BUF_ADDR + 12u, seq);
        FENCE_L1();
        tree_bcast_leader(tile_idx, n_tiles, BH_MOE_CMD_ADDR, cmd_bytes, 0u, 0u,
                          BH_SLAVE_RUN_ADDR, BH_BCAST_BUF_ADDR);
    }

    const BhSparseAttnDesc *desc = reinterpret_cast<const BhSparseAttnDesc *>(BH_MOE_CMD_ADDR);
    const uint32_t num_tokens = desc->num_tokens;
    const uint32_t flags = desc->flags;
    const bool out_fp32 = (flags & BH_SA_FLAG_OUT_FP32) != 0u;
    const bool skip_read = (flags & BH_SA_FLAG_SKIP_READ) != 0u;
    const uint32_t pcie_coord = PHYS_RD32(BH_HOST_PCIE_COORD_ADDR);
    const uint64_t dma_base = (uint64_t(PHYS_RD32(BH_HOST_DMA_HI_ADDR)) << 32) | PHYS_RD32(BH_HOST_DMA_LO_ADDR);
    const bool direct_dma = (dma_base != 0ull) && ((flags & BH_SA_FLAG_DIRECT_DMA) != 0u);
    const uint32_t o_row_bytes = out_fp32 ? BH_SA_O_FP32_BYTES : BH_SA_O_BF16_BYTES;
    const uint32_t burst_t = BH_WIDE_OUT_MAX_BYTES / o_row_bytes;
    const uint32_t n_waves = (num_tokens + n_tiles - 1u) / n_tiles;

    sa_init_e4m3_lut();
    sa_tensix_begin();

    const uint32_t my_dram_coord = PHYS_RD32(BH_OWN_DRAM_COORD_ADDR);
    const uint32_t *dram_coords = reinterpret_cast<const uint32_t *>(BH_DRAM_COORDS_ADDR);
    uint32_t sync_cur = desc->sync_base;
    uint32_t global_burst = 0u;
    uint32_t last_gu = 0u, last_dn = 0u;

    for (uint32_t w = 0u; w < n_waves; ++w) {
        const uint32_t t_base = w * n_tiles;
        const uint32_t wave_n = ((num_tokens - t_base) < n_tiles) ? (num_tokens - t_base) : n_tiles;
        const uint32_t tok_comp = 0x80000000u | (++sync_cur & 0x7FFFFFFFu);

        if (tile_idx < wave_n) {
            const uint32_t tok = t_base + tile_idx;
            sa_exec_tile_token(desc, tok, my_dram_coord, dram_coords, nullptr);
            if (desc->o_dram_off != 0u) {
                noc_write_bulk(dram_coords[tok & 7u], desc->dram_scratch_base + desc->o_dram_off + (tok >> 3) * o_row_bytes,
                               SA_L1_OUT_BUF, o_row_bytes);
                noc_wait_writes();
            }
            if (!skip_read) {
                last_gu = tok_comp;
                send_done_slot_on(g_noc, g_coord, tile_idx, last_gu, last_dn);
            }
        }

        if (!skip_read) {
            const uint32_t wave_bursts = (wave_n + burst_t - 1u) / burst_t;
            if (tile_idx < wave_n) {
                // Wait ONLY for this tile's own burst token (immune to earlier bursts overwriting BH_PF_SUB_SYNC_ADDR!).
                const uint32_t my_b = tile_idx / burst_t;
                const uint32_t b0 = my_b * burst_t;
                const uint32_t tok_bgo = 0x80000000u | ((sync_cur + my_b * 2u + 1u) & 0x7FFFFFFFu);
                const uint32_t tok_bdn = 0x80000000u | ((sync_cur + my_b * 2u + 2u) & 0x7FFFFFFFu);
                const uint32_t slot = (global_burst + my_b) & 1u;
                const uint32_t g_dst = direct_dma
                                           ? (slot ? 0x60000u : 0x00000u)
                                           : ((dma_base != 0ull && slot != 0u) ? BH_WIDE_IN_ADDR : BH_GATHER_ADDR);

                BH_WAIT(PHYS_RD32(BH_PF_SUB_SYNC_ADDR) == tok_bgo, 0x20000000u, 0xBADF6000u | (tile_idx & 0xFFu));
                FENCE();
                const uint32_t off = (tile_idx - b0) * o_row_bytes;
                if (direct_dma) {
                    noc_write_wide_bulk(pcie_coord, dma_base + uint64_t(g_dst) + uint64_t(off),
                                        SA_L1_OUT_BUF, o_row_bytes);
                    noc_wait_writes();
                } else {
                    noc_write_bulk_on(g_noc, g_coord, g_dst + off, SA_L1_OUT_BUF, o_row_bytes);
                    noc_wait_writes_on(g_noc);
                }
                last_dn = tok_bdn;
                send_done_slot_on(g_noc, g_coord, tile_idx, last_gu, last_dn);
            }
            sync_cur += wave_bursts * 2u;
            global_burst += wave_bursts;
        }
    }

    sa_tensix_end();
    send_done_slot_on(g_noc, g_coord, tile_idx, seq, last_dn);
}

// M5 Tensix Peak Kernel Cycle-Counter Proof (BH_CMD_M5_CYCLE_PROBE, opt-in diagnostic):
//   mode 0: 1-word load-store L1 repack (32 KiB x 8 passes)
//   mode 1: 8-word load-before-store L1 repack (32 KiB x 8 passes)
//   mode 2: 5-RISC parallel 8-word L1 repack (32 KiB x 8 passes across BRISC+NCRISC+TRISC0/1/2)
//   mode 3: FPU MVMUL LoFi  (1-phase, 256 tile ops via TTI_REPLAY)
//   mode 4: FPU MVMUL HiFi2 (2-phase, fidelity_incr=2, 256 tile ops via TTI_REPLAY)
//   mode 5: FPU MVMUL HiFi4 (4-phase, fidelity_incr=1, 256 tile ops via TTI_REPLAY)
//   mode 6: SFPU TB1920 ternary scale + RNE BF16 (256 x 64-elem blocks)
[[gnu::noinline]] static void exec_m5_cycle_probe(uint32_t mode) {
    constexpr uint32_t kSrc = BH_STAGE_ADDR;
    constexpr uint32_t kDst = BH_GATHER_ADDR;
    constexpr uint32_t kWords = 8192u; // 32 KiB
    constexpr uint32_t kReps = 8u;

    if (mode == 0u) {
        volatile uint32_t *s = reinterpret_cast<volatile uint32_t *>(kSrc);
        volatile uint32_t *d = reinterpret_cast<volatile uint32_t *>(kDst);
        for (uint32_t rep = 0u; rep < kReps; ++rep) {
            for (uint32_t i = 0u; i < kWords; ++i) {
                d[i] = s[i];
            }
        }
        FENCE_L1();
        return;
    }
    if (mode == 1u) {
        const uint32_t *__restrict__ s = reinterpret_cast<const uint32_t *>(kSrc);
        uint32_t *__restrict__ d = reinterpret_cast<uint32_t *>(kDst);
        for (uint32_t rep = 0u; rep < kReps; ++rep) {
            for (uint32_t i = 0u; i < kWords; i += 8u) {
                const uint32_t v0 = s[i + 0u], v1 = s[i + 1u], v2 = s[i + 2u], v3 = s[i + 3u];
                const uint32_t v4 = s[i + 4u], v5 = s[i + 5u], v6 = s[i + 6u], v7 = s[i + 7u];
                d[i + 0u] = v0; d[i + 1u] = v1; d[i + 2u] = v2; d[i + 3u] = v3;
                d[i + 4u] = v4; d[i + 5u] = v5; d[i + 6u] = v6; d[i + 7u] = v7;
            }
            __asm__ volatile("" ::: "memory");
        }
        FENCE_L1();
        return;
    }
    if (mode == 2u) {
        // 64 K-tiles x 16 rows x 32 B = 32 KiB per pass across all 5 Tensix RISC-V cores!
        for (uint32_t rep = 0u; rep < kReps; ++rep) {
            pack_km_bf16_sync(kSrc, kDst, 64u, 16u, 2048u);
        }
        return;
    }
    if (mode == 3u || mode == 4u || mode == 5u) {
        constexpr uint32_t kOps = 256u;
        TTI_STALLWAIT(STALL_MATH, WAIT_FPU);
        if (mode == 4u) {
            // Fast HiFi2 stepping: fidelity_incr=2 skips redundant phases 1 & 3
            set_addr_mod<4u, AddrMod{.srca_clear = false, .srcb_clear = false, .fidelity_incr = 2u}>();
        } else {
            set_addr_mod<4u, AddrMod{.srca_clear = false, .srcb_clear = false, .fidelity_incr = 1u}>();
        }
        set_addr_mod<7u, AddrMod{.srca_clear = false, .srcb_clear = false, .fidelity_clear = true}>();
        // Prime real hardware SrcA + SrcB DVALID once via Unpacker FSM (100% deadlock-free!)
        set_base_cfg(L1Base::Unpack0, BH_STAGE_ADDR);
        mvmul_setup_counters(BH_GATHER_ADDR);
        mvmul_unpack64();

        // Record zero-stall MVMUL tile op in REPLAY slot 0 (cycling Dst rows 0/16/32/48 -> 0 DST hazards!)
        if (mode == 3u) {
            // LoFi (1 phase): 1 MVMUL per tile op
            TTI_REPLAY(0u, 4u, 0u, 1u);
            TTI_MVMUL(0u, 0u, 7u, 0u);
            TTI_MVMUL(0u, 0u, 7u, 16u);
            TTI_MVMUL(0u, 0u, 7u, 32u);
            TTI_MVMUL(0u, 0u, 7u, 48u);
            for (uint32_t i = 0u; i < kOps / 4u; ++i) TTI_REPLAY(0u, 4u, 0u, 0u);
        } else if (mode == 4u) {
            // HiFi2 (2 phases w/ fidelity_incr=2): 2 MVMULs per tile op
            TTI_REPLAY(0u, 8u, 0u, 1u);
            TTI_MVMUL(0u, 0u, 4u, 0u);  TTI_MVMUL(0u, 0u, 7u, 0u);
            TTI_MVMUL(0u, 0u, 4u, 16u); TTI_MVMUL(0u, 0u, 7u, 16u);
            TTI_MVMUL(0u, 0u, 4u, 32u); TTI_MVMUL(0u, 0u, 7u, 32u);
            TTI_MVMUL(0u, 0u, 4u, 48u); TTI_MVMUL(0u, 0u, 7u, 48u);
            for (uint32_t i = 0u; i < kOps / 4u; ++i) TTI_REPLAY(0u, 8u, 0u, 0u);
        } else {
            // HiFi4 (4 phases w/ fidelity_incr=1): 4 MVMULs per tile op
            TTI_REPLAY(0u, 16u, 0u, 1u);
            TTI_MVMUL(0u, 0u, 4u, 0u);  TTI_MVMUL(0u, 0u, 4u, 0u);  TTI_MVMUL(0u, 0u, 4u, 0u);  TTI_MVMUL(0u, 0u, 7u, 0u);
            TTI_MVMUL(0u, 0u, 4u, 16u); TTI_MVMUL(0u, 0u, 4u, 16u); TTI_MVMUL(0u, 0u, 4u, 16u); TTI_MVMUL(0u, 0u, 7u, 16u);
            TTI_MVMUL(0u, 0u, 4u, 32u); TTI_MVMUL(0u, 0u, 4u, 32u); TTI_MVMUL(0u, 0u, 4u, 32u); TTI_MVMUL(0u, 0u, 7u, 32u);
            TTI_MVMUL(0u, 0u, 4u, 48u); TTI_MVMUL(0u, 0u, 4u, 48u); TTI_MVMUL(0u, 0u, 4u, 48u); TTI_MVMUL(0u, 0u, 7u, 48u);
            for (uint32_t i = 0u; i < kOps / 4u; ++i) TTI_REPLAY(0u, 16u, 0u, 0u);
        }
        TTI_MVMUL(3u, 0u, 7u, 0u); // Cleanly release SrcA + SrcB DVALID back to Unpacker
        TTI_STALLWAIT(STALL_THCON, WAIT_FPU);
        mvmul_reset_state();
        // Restore standard AddrMod 4 & 7 and invalidate replay cache
        set_addr_mod<4u, AddrMod{.srca_clear = true, .srcb_clear = true, .fidelity_incr = 1u}>();
        set_addr_mod<7u, AddrMod{.srca_clear = true, .srcb_clear = true, .fidelity_clear = true}>();
        g_replay_mode = 0u;
        return;
    }
    if (mode == 6u) {
        TTI_STALLWAIT(STALL_SFPU, WAIT_SFPU);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t i = 0u; i < 64u; ++i) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            sfpu_tb1920_ternary_scale();
            sfpu_tb1920_ternary_scale();
            sfpu_tb1920_ternary_scale();
            sfpu_tb1920_ternary_scale();
        }
        TTI_STALLWAIT(STALL_THCON, WAIT_SFPU);
        return;
    }
}

extern "C" void brisc_main() {
    hw_init();
    PHYS_WR32(BH_ERROR_ADDR, 0u);
    PHYS_WR32(BH_WAYPOINT_ADDR, noc_own_coord());
    PHYS_WR32(BH_STACK_CANARY_STATUS, check_stack_canary());
    FENCE_L1();
    PHYS_WR32(BH_SENTINEL_ADDR, BH_SENTINEL_READY);

    const uint32_t tile_idx = PHYS_RD32(BH_TILE_INDEX_ADDR);
    const uint32_t n_tiles = PHYS_RD32(BH_TILE_COUNT_ADDR);
    uint32_t last_go = PHYS_RD32(BH_GO_ADDR);
    uint32_t last_slave_seq = PHYS_RD32(BH_SLAVE_SEQ_ADDR);

    for (;;) {
        uint32_t go = PHYS_RD32(BH_GO_ADDR);
        if (go != last_go) {
            last_go = go;
            const uint32_t cmd = PHYS_RD32(BH_CMD_ADDR);
            const uint32_t arg0 = PHYS_RD32(BH_ARG0_ADDR);
            const uint32_t arg1 = PHYS_RD32(BH_ARG1_ADDR);
            const uint64_t t0 = wall_clock64();

            if (cmd == BH_CMD_EXEC_RUN_FAST && tile_idx == 0u) {
                exec_run_fast_master(arg0, arg1, go, n_tiles);
            } else if (cmd == BH_CMD_MOE_LAYER && tile_idx == 0u) {
                exec_moe_layer_master(arg0, go, n_tiles);
            } else if (cmd == BH_CMD_EXEC_RING && tile_idx == 0u) {
                exec_ring_master(arg0, go, n_tiles);
            } else if (cmd == BH_CMD_EXPERT_BATCH && tile_idx == 0u) {
                exec_expert_batch_master(go, n_tiles);
            } else if (cmd == BH_CMD_PREFILL_MOE && tile_idx == 0u) {
                exec_prefill_moe_master(go, n_tiles);
            } else if (cmd == BH_CMD_STREAM_DENSE && tile_idx == 0u) {
                exec_stream_dense_master(go, n_tiles);
            } else if (cmd == BH_CMD_INDEX_TOPK && tile_idx == 0u) {
                exec_index_topk_master(go, n_tiles);
            } else if (cmd == BH_CMD_STREAM_WO_CHAIN && tile_idx == 0u) {
                exec_stream_wo_chain_master(go, n_tiles);
            } else if (cmd == BH_CMD_SPARSE_ATTN && tile_idx == 0u) {
                exec_sparse_attn_master(go, n_tiles);
            } else if (cmd == BH_CMD_M5_CYCLE_PROBE && tile_idx == 0u) {
                exec_m5_cycle_probe(arg0);
            } else if (cmd == BH_CMD_MATVEC_RUNS) {
                const uint32_t count = PHYS_RD32(BH_RUN_COUNT_ADDR);
                const BhGsqRun *runs = reinterpret_cast<const BhGsqRun *>(BH_RUN_TABLE_ADDR);
                for (uint32_t i = 0u; i < count; ++i) {
                    matvec_mixed_run(&runs[i]);
                }
            } else if (cmd == BH_CMD_BENCH_STREAM) {
                const uint32_t reps = arg0 ? arg0 : 1u;
                const uint32_t count = PHYS_RD32(BH_RUN_COUNT_ADDR);
                const BhGsqRun *runs = reinterpret_cast<const BhGsqRun *>(BH_RUN_TABLE_ADDR);
                for (uint32_t rep = 0u; rep < reps; ++rep) {
                    for (uint32_t i = 0u; i < count; ++i) {
                        matvec_mixed_run(&runs[i]);
                    }
                }
            } else if (cmd == BH_CMD_PARK) {
                PHYS_WR32(BH_SENTINEL_ADDR, go);
                for (;;) {
                }
            }

            const uint64_t dt = wall_clock64() - t0;
            PHYS_WR32(BH_CYCLES_LO_ADDR, uint32_t(dt & 0xFFFFFFFFu));
            PHYS_WR32(BH_CYCLES_HI_ADDR, uint32_t(dt >> 32));
            PHYS_WR32(BH_STACK_CANARY_STATUS, check_stack_canary());
            FENCE_L1();
            PHYS_WR32(BH_SENTINEL_ADDR, go);
        }

        if (tile_idx != 0u) {
            uint32_t sseq = PHYS_RD32(BH_SLAVE_SEQ_ADDR);
            if (sseq != last_slave_seq) {
                last_slave_seq = sseq;
                const uint32_t run_idx = PHYS_RD32(BH_SLAVE_RUN_ADDR);
                const uint32_t dram_delta = PHYS_RD32(BH_SLAVE_DELTA_ADDR);
                const uint32_t batch_pack = PHYS_RD32(BH_SLAVE_BATCH_ADDR);
                if (run_idx == BH_SLAVE_OP_MOE_LAYER) {
                    exec_moe_layer_slave(tile_idx, n_tiles, dram_delta, batch_pack, sseq);
                } else if (run_idx == BH_SLAVE_OP_EXEC_RING) {
                    exec_ring_slave(tile_idx, n_tiles, dram_delta, batch_pack, sseq);
                } else if (run_idx == BH_SLAVE_OP_EXPERT_BATCH) {
                    exec_expert_batch_slave(tile_idx, n_tiles, dram_delta, batch_pack, sseq);
                } else if (run_idx == BH_SLAVE_OP_PREFILL_MOE) {
                    exec_prefill_moe_slave(tile_idx, n_tiles, dram_delta, sseq);
                } else if (run_idx == BH_SLAVE_OP_STREAM_DENSE) {
                    exec_stream_dense_slave(tile_idx, n_tiles, dram_delta, sseq);
                } else if (run_idx == BH_SLAVE_OP_INDEX_TOPK) {
                    exec_index_topk_slave(tile_idx, n_tiles, dram_delta, sseq);
                } else if (run_idx == BH_SLAVE_OP_WO_CHAIN) {
                    exec_stream_wo_chain_slave(tile_idx, n_tiles, dram_delta, sseq);
                } else if (run_idx == BH_SLAVE_OP_SPARSE_ATTN) {
                    exec_sparse_attn_slave(tile_idx, n_tiles, dram_delta, sseq);
                } else {
                    exec_run_fast_slave(tile_idx, n_tiles, run_idx, dram_delta, batch_pack, sseq);
                }
            }
        }
    }
}
