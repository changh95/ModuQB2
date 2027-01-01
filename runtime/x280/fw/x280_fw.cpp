// SPDX-License-Identifier: Apache-2.0
// Bare-metal freestanding RV64GCV (RVV 1.0) co-processor firmware for on-die SiFive X280
// cores on Tenstorrent Blackhole QuietBox 2 (ModuQB2 M3.2).
//
// Critical microarchitectural invariant:
//   ALL vrgather.vv instructions strictly enforce LMUL=1 (X280_VRGATHER_MAX_LMUL == 1)
//   to prevent quadratic micro-op expansion on SiFive X280 (VLEN = 512).

#include "x280_abi.h"
#include "x280_mailbox.h"

#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

static_assert(X280_VRGATHER_MAX_LMUL == 1u, "SiFive X280 requires vrgather.vv LMUL == 1");
static_assert(X280_KV_FLUSH_GROUP_TOKS == 8u, "Async KV flush granularity must be 8 tokens");

// -----------------------------------------------------------------------------
// Freestanding runtime support (zero libc / libm dependencies, zero .bss)
extern "C" void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = static_cast<uint8_t *>(dst);
    const uint8_t *s = static_cast<const uint8_t *>(src);
    for (size_t i = 0u; i < n; ++i) d[i] = s[i];
    return dst;
}

extern "C" void *memset(void *dst, int c, size_t n) {
    uint8_t *d = static_cast<uint8_t *>(dst);
    const uint8_t v = static_cast<uint8_t>(c);
    for (size_t i = 0u; i < n; ++i) d[i] = v;
    return dst;
}

namespace {

static inline uint64_t read_cycle() noexcept {
    uint64_t c = 0u;
    asm volatile("rdcycle %0" : "=r"(c));
    return c;
}

static inline void fence_rw() noexcept {
    asm volatile("fence rw, rw" ::: "memory");
}

static inline uint32_t load_u32_acq(const volatile uint32_t *p) noexcept {
    const uint32_t v = *p;
    asm volatile("fence r, rw" ::: "memory");
    return v;
}

static inline void store_u32_rel(volatile uint32_t *p, uint32_t v) noexcept {
    asm volatile("fence rw, w" ::: "memory");
    *p = v;
}

static inline float u32_to_f32(uint32_t bits) noexcept {
    union {
        uint32_t u;
        float    f;
    } cvt;
    cvt.u = bits;
    return cvt.f;
}

static inline uint32_t f32_to_u32(float val) noexcept {
    union {
        float    f;
        uint32_t u;
    } cvt;
    cvt.f = val;
    return cvt.u;
}

static inline float neg_inf_f32() noexcept {
    return u32_to_f32(0xFF800000u);
}

// -----------------------------------------------------------------------------
// Accurate RVV 1.0 FP32 exp(x) (Cody-Waite range reduction + degree-6 polynomial).
// Relative error < 2e-7 across [-87.336544f, 88.0f], flush to 0 below -87.336544f.
static inline vfloat32m1_t vexp_f32m1(vfloat32m1_t vx, size_t vl) noexcept {
    const vbool32_t underflow = __riscv_vmflt_vf_f32m1_b32(vx, -87.336544f, vl);
    vx = __riscv_vfmax_vf_f32m1(vx, -87.336544f, vl);
    vx = __riscv_vfmin_vf_f32m1(vx,  88.000000f, vl);

    const vfloat32m1_t vm  = __riscv_vfmul_vf_f32m1(vx, 1.4426950408889634f, vl);
    const vint32m1_t   vk  = __riscv_vfcvt_x_f_v_i32m1(vm, vl);
    const vfloat32m1_t vkf = __riscv_vfcvt_f_x_v_f32m1(vk, vl);

    vfloat32m1_t vr = __riscv_vfnmsac_vf_f32m1(vx, 0.693145751953125f, vkf, vl);
    vr = __riscv_vfnmsac_vf_f32m1(vr, 1.428606765330187e-6f, vkf, vl);

    vfloat32m1_t vp = __riscv_vfmv_v_f_f32m1(0.0013888889f, vl);
    vp = __riscv_vfmadd_vv_f32m1(vp, vr, __riscv_vfmv_v_f_f32m1(0.0083333338f, vl), vl);
    vp = __riscv_vfmadd_vv_f32m1(vp, vr, __riscv_vfmv_v_f_f32m1(0.041666668f, vl), vl);
    vp = __riscv_vfmadd_vv_f32m1(vp, vr, __riscv_vfmv_v_f_f32m1(0.16666667f, vl), vl);
    vp = __riscv_vfmadd_vv_f32m1(vp, vr, __riscv_vfmv_v_f_f32m1(0.5f, vl), vl);
    vp = __riscv_vfmadd_vv_f32m1(vp, vr, __riscv_vfmv_v_f_f32m1(1.0f, vl), vl);
    vp = __riscv_vfmadd_vv_f32m1(vp, vr, __riscv_vfmv_v_f_f32m1(1.0f, vl), vl);

    const vint32m1_t   vbits  = __riscv_vsll_vx_i32m1(__riscv_vadd_vx_i32m1(vk, 127, vl), 23, vl);
    const vfloat32m1_t vscale = __riscv_vreinterpret_v_i32m1_f32m1(vbits);
    const vfloat32m1_t vres   = __riscv_vfmul_vv_f32m1(vp, vscale, vl);
    return __riscv_vfmerge_vfm_f32m1(vres, 0.0f, underflow, vl);
}

static inline float fast_exp_f32(float x) noexcept {
    if (x < -87.336544f) return 0.0f;
    if (x >  88.000000f) x = 88.000000f;
    const float m = x * 1.4426950408889634f;
    const int32_t k = (m >= 0.0f) ? static_cast<int32_t>(m + 0.5f)
                                  : static_cast<int32_t>(m - 0.5f);
    const float kf = static_cast<float>(k);
    const float r  = (x - kf * 0.693145751953125f) - kf * 1.428606765330187e-6f;
    float p = 0.0013888889f;
    p = p * r + 0.0083333338f;
    p = p * r + 0.041666668f;
    p = p * r + 0.16666667f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const float scale = u32_to_f32(static_cast<uint32_t>(k + 127) << 23);
    return p * scale;
}

static inline vfloat32m1_t vsigmoid_f32m1(vfloat32m1_t vx, size_t vl) noexcept {
    const vfloat32m1_t vneg = __riscv_vfneg_v_f32m1(vx, vl);
    const vfloat32m1_t ve   = vexp_f32m1(vneg, vl);
    const vfloat32m1_t vden = __riscv_vfadd_vf_f32m1(ve, 1.0f, vl);
    return __riscv_vfrdiv_vf_f32m1(vden, 1.0f, vl);
}

// Deterministic SplitMix64 PRNG matching host sampling_ref bit-for-bit.
static inline float splitmix_u01(uint32_t seed) noexcept {
    uint64_t z = static_cast<uint64_t>(seed) + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

// -----------------------------------------------------------------------------
// Exact OCP E4M3FN conversion matching engine/kv/kv_fp4.h bit-for-bit.
static inline float e4m3_to_f32(uint8_t sc) noexcept {
    const uint32_t e = (static_cast<uint32_t>(sc) >> 3) & 15u;
    const uint32_t m = static_cast<uint32_t>(sc) & 7u;
    float v = 0.0f;
    if (e == 0u) {
        v = static_cast<float>(m) * 0.001953125f;
    } else if (e == 15u && m == 7u) {
        return u32_to_f32(0x7FC00000u);
    } else {
        v = u32_to_f32(((e + 120u) << 23) | (m << 20));
    }
    return (sc & 0x80u) ? -v : v;
}

static inline uint8_t f32_to_e4m3_pos(float v) noexcept {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 126u;
    if (v < 0.0146484375f) {
        const float scaled = v * 512.0f;
        int32_t q = static_cast<int32_t>(scaled);
        const float frac = scaled - static_cast<float>(q);
        if (frac > 0.5f || (frac == 0.5f && ((q & 1) != 0))) ++q;
        if (q < 0) q = 0;
        if (q > 8) q = 8;
        return static_cast<uint8_t>(q);
    }
    const uint32_t bits = f32_to_u32(v);
    const uint32_t lsb = (bits >> 20) & 1u;
    const uint32_t rounded = bits + 0x7FFFFu + lsb;
    const int32_t exp = static_cast<int32_t>((rounded >> 23) & 0xFFu) - 120;
    const uint32_t man = (rounded >> 20) & 7u;
    if (exp <= 0) return 8u;
    if (exp > 15 || (exp == 15 && man >= 7u)) return 126u;
    return static_cast<uint8_t>((static_cast<uint32_t>(exp) << 3) | man);
}

// -----------------------------------------------------------------------------
// X280_OP_Q2_QUEUE kernels: STRICTLY LMUL=1 (m1) vrgather.vv LUT unpack!
// Marked noinline so static objdump LMUL=1 audit inspects each kernel cleanly.
// -----------------------------------------------------------------------------

// 2-bit packed -> U8 LUT unpack via strictly e8,m1 vrgather.vv.
__attribute__((noinline))
static void q2_unpack_2b_u8m1(const uint8_t *src, const uint8_t *lut4,
                              uint8_t *dst, uint32_t n_elems) noexcept {
    const uint32_t full_bytes = n_elems >> 2;
    const size_t vl_lut = __riscv_vsetvl_e8m1(4u);
    const vuint8m1_t vlut = __riscv_vle8_v_u8m1(lut4, vl_lut);

    uint32_t b = 0u;
    while (b < full_bytes) {
        const size_t vl = __riscv_vsetvl_e8m1(full_bytes - b);
        const vuint8m1_t vb = __riscv_vle8_v_u8m1(src + b, vl);
        const vuint8m1_t c0 = __riscv_vand_vx_u8m1(vb, 0x03u, vl);
        const vuint8m1_t c1 = __riscv_vand_vx_u8m1(__riscv_vsrl_vx_u8m1(vb, 2u, vl), 0x03u, vl);
        const vuint8m1_t c2 = __riscv_vand_vx_u8m1(__riscv_vsrl_vx_u8m1(vb, 4u, vl), 0x03u, vl);
        const vuint8m1_t c3 = __riscv_vsrl_vx_u8m1(vb, 6u, vl);

        const vuint8m1_t y0 = __riscv_vrgather_vv_u8m1(vlut, c0, vl);
        const vuint8m1_t y1 = __riscv_vrgather_vv_u8m1(vlut, c1, vl);
        const vuint8m1_t y2 = __riscv_vrgather_vv_u8m1(vlut, c2, vl);
        const vuint8m1_t y3 = __riscv_vrgather_vv_u8m1(vlut, c3, vl);

        uint8_t *out = dst + (b << 2);
        __riscv_vsse8_v_u8m1(out + 0u, 4, y0, vl);
        __riscv_vsse8_v_u8m1(out + 1u, 4, y1, vl);
        __riscv_vsse8_v_u8m1(out + 2u, 4, y2, vl);
        __riscv_vsse8_v_u8m1(out + 3u, 4, y3, vl);
        b += static_cast<uint32_t>(vl);
    }
    const uint32_t base = full_bytes << 2;
    for (uint32_t i = base; i < n_elems; ++i) {
        const uint8_t code = static_cast<uint8_t>((src[i >> 2] >> ((i & 3u) * 2u)) & 0x03u);
        dst[i] = lut4[code];
    }
}

// 4-bit packed -> U8 LUT unpack via strictly e8,m1 vrgather.vv.
__attribute__((noinline))
static void q2_unpack_4b_u8m1(const uint8_t *src, const uint8_t *lut16,
                              uint8_t *dst, uint32_t n_elems) noexcept {
    const uint32_t full_bytes = n_elems >> 1;
    const size_t vl_lut = __riscv_vsetvl_e8m1(16u);
    const vuint8m1_t vlut = __riscv_vle8_v_u8m1(lut16, vl_lut);

    uint32_t b = 0u;
    while (b < full_bytes) {
        const size_t vl = __riscv_vsetvl_e8m1(full_bytes - b);
        const vuint8m1_t vb = __riscv_vle8_v_u8m1(src + b, vl);
        const vuint8m1_t lo = __riscv_vand_vx_u8m1(vb, 0x0Fu, vl);
        const vuint8m1_t hi = __riscv_vsrl_vx_u8m1(vb, 4u, vl);

        const vuint8m1_t y0 = __riscv_vrgather_vv_u8m1(vlut, lo, vl);
        const vuint8m1_t y1 = __riscv_vrgather_vv_u8m1(vlut, hi, vl);

        uint8_t *out = dst + (b << 1);
        __riscv_vsse8_v_u8m1(out + 0u, 2, y0, vl);
        __riscv_vsse8_v_u8m1(out + 1u, 2, y1, vl);
        b += static_cast<uint32_t>(vl);
    }
    if ((n_elems & 1u) != 0u) {
        const uint32_t i = full_bytes << 1;
        dst[i] = lut16[src[full_bytes] & 0x0Fu];
    }
}

// 2-bit packed -> FP32 LUT unpack via strictly e32,m1 vrgather.vv.
__attribute__((noinline))
static void q2_unpack_2b_f32m1(const uint8_t *src, const float *lut4,
                               float *dst, uint32_t n_elems, float scale) noexcept {
    const uint32_t full_bytes = n_elems >> 2;
    const size_t vl_lut = __riscv_vsetvl_e32m1(4u);
    const vfloat32m1_t vlut = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(lut4, vl_lut), scale, vl_lut);

    uint32_t b = 0u;
    while (b < full_bytes) {
        const size_t vl = __riscv_vsetvl_e32m1(full_bytes - b);
        const vuint32m1_t vb = __riscv_vzext_vf4_u32m1(__riscv_vle8_v_u8mf4(src + b, vl), vl);
        const vuint32m1_t c0 = __riscv_vand_vx_u32m1(vb, 0x03u, vl);
        const vuint32m1_t c1 = __riscv_vand_vx_u32m1(__riscv_vsrl_vx_u32m1(vb, 2u, vl), 0x03u, vl);
        const vuint32m1_t c2 = __riscv_vand_vx_u32m1(__riscv_vsrl_vx_u32m1(vb, 4u, vl), 0x03u, vl);
        const vuint32m1_t c3 = __riscv_vsrl_vx_u32m1(vb, 6u, vl);

        const vfloat32m1_t y0 = __riscv_vrgather_vv_f32m1(vlut, c0, vl);
        const vfloat32m1_t y1 = __riscv_vrgather_vv_f32m1(vlut, c1, vl);
        const vfloat32m1_t y2 = __riscv_vrgather_vv_f32m1(vlut, c2, vl);
        const vfloat32m1_t y3 = __riscv_vrgather_vv_f32m1(vlut, c3, vl);

        float *out = dst + (b << 2);
        __riscv_vsse32_v_f32m1(out + 0u, 16, y0, vl);
        __riscv_vsse32_v_f32m1(out + 1u, 16, y1, vl);
        __riscv_vsse32_v_f32m1(out + 2u, 16, y2, vl);
        __riscv_vsse32_v_f32m1(out + 3u, 16, y3, vl);
        b += static_cast<uint32_t>(vl);
    }
    const uint32_t base = full_bytes << 2;
    for (uint32_t i = base; i < n_elems; ++i) {
        const uint8_t code = static_cast<uint8_t>((src[i >> 2] >> ((i & 3u) * 2u)) & 0x03u);
        dst[i] = lut4[code] * scale;
    }
}

// 4-bit packed -> FP32 LUT unpack via strictly e32,m1 vrgather.vv.
// On X280 (VLEN=512), VLMAX(e32m1) == 16 so the entire 16-entry FP32 codebook fits
// in one m1 vector register. For smaller VLEN, tiles over m1 slices with masked gather.
__attribute__((noinline))
static void q2_unpack_4b_f32m1(const uint8_t *src, const float *lut16,
                               float *dst, uint32_t n_elems, float scale) noexcept {
    const uint32_t full_bytes = n_elems >> 1;
    const size_t vlmax_e32 = __riscv_vsetvlmax_e32m1();

    if (vlmax_e32 >= 16u) {
        const size_t vl_lut = __riscv_vsetvl_e32m1(16u);
        const vfloat32m1_t vlut = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(lut16, vl_lut), scale, vl_lut);
        uint32_t b = 0u;
        while (b < full_bytes) {
            const size_t vl = __riscv_vsetvl_e32m1(full_bytes - b);
            const vuint32m1_t vb = __riscv_vzext_vf4_u32m1(__riscv_vle8_v_u8mf4(src + b, vl), vl);
            const vuint32m1_t lo = __riscv_vand_vx_u32m1(vb, 0x0Fu, vl);
            const vuint32m1_t hi = __riscv_vsrl_vx_u32m1(vb, 4u, vl);

            const vfloat32m1_t y0 = __riscv_vrgather_vv_f32m1(vlut, lo, vl);
            const vfloat32m1_t y1 = __riscv_vrgather_vv_f32m1(vlut, hi, vl);

            float *out = dst + (b << 1);
            __riscv_vsse32_v_f32m1(out + 0u, 8, y0, vl);
            __riscv_vsse32_v_f32m1(out + 1u, 8, y1, vl);
            b += static_cast<uint32_t>(vl);
        }
    } else {
        uint32_t b = 0u;
        while (b < full_bytes) {
            const size_t vl = __riscv_vsetvl_e32m1(full_bytes - b);
            const vuint32m1_t vb = __riscv_vzext_vf4_u32m1(__riscv_vle8_v_u8mf4(src + b, vl), vl);
            const vuint32m1_t lo = __riscv_vand_vx_u32m1(vb, 0x0Fu, vl);
            const vuint32m1_t hi = __riscv_vsrl_vx_u32m1(vb, 4u, vl);

            vfloat32m1_t y0 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t y1 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            for (uint32_t base = 0u; base < 16u; base += static_cast<uint32_t>(vlmax_e32)) {
                const uint32_t rem = 16u - base;
                const size_t vlc = __riscv_vsetvl_e32m1(rem);
                const vfloat32m1_t vtbl = __riscv_vfmul_vf_f32m1(
                    __riscv_vle32_v_f32m1(lut16 + base, vlc), scale, vlc);
                const uint32_t hi_lim = base + static_cast<uint32_t>(vlc);

                const vbool32_t m0 = __riscv_vmand_mm_b32(
                    __riscv_vmsgeu_vx_u32m1_b32(lo, base, vl),
                    __riscv_vmsltu_vx_u32m1_b32(lo, hi_lim, vl), vl);
                const vuint32m1_t i0 = __riscv_vsub_vx_u32m1(lo, base, vl);
                y0 = __riscv_vrgather_vv_f32m1_mu(m0, y0, vtbl, i0, vl);

                const vbool32_t m1 = __riscv_vmand_mm_b32(
                    __riscv_vmsgeu_vx_u32m1_b32(hi, base, vl),
                    __riscv_vmsltu_vx_u32m1_b32(hi, hi_lim, vl), vl);
                const vuint32m1_t i1 = __riscv_vsub_vx_u32m1(hi, base, vl);
                y1 = __riscv_vrgather_vv_f32m1_mu(m1, y1, vtbl, i1, vl);
            }
            float *out = dst + (b << 1);
            __riscv_vsse32_v_f32m1(out + 0u, 8, y0, vl);
            __riscv_vsse32_v_f32m1(out + 1u, 8, y1, vl);
            b += static_cast<uint32_t>(vl);
        }
    }
    if ((n_elems & 1u) != 0u) {
        const uint32_t i = full_bytes << 1;
        dst[i] = lut16[src[full_bytes] & 0x0Fu] * scale;
    }
}

static uint32_t op_q2_queue(const X280CmdDesc &desc, uint32_t &res0, uint32_t &res1) noexcept {
    if (desc.src_addr == 0u || desc.dst_addr == 0u || desc.aux_addr == 0u) {
        return X280_STATUS_ERR_INVALID_ARG;
    }
    const uint32_t n_elems = desc.arg0;
    const uint32_t bits    = desc.arg1;
    const uint32_t mode    = desc.arg2;
    const float    scale   = (desc.arg3 == 0u) ? 1.0f : u32_to_f32(desc.arg3);

    const uint8_t *src = reinterpret_cast<const uint8_t *>(desc.src_addr);
    if (mode == X280_Q2_MODE_U8) {
        const uint8_t *lut = reinterpret_cast<const uint8_t *>(desc.aux_addr);
        uint8_t *dst = reinterpret_cast<uint8_t *>(desc.dst_addr);
        if (bits == 2u) {
            q2_unpack_2b_u8m1(src, lut, dst, n_elems);
        } else if (bits == 4u) {
            q2_unpack_4b_u8m1(src, lut, dst, n_elems);
        } else {
            return X280_STATUS_ERR_INVALID_ARG;
        }
        res0 = n_elems;
        res1 = n_elems;
        return X280_STATUS_OK;
    }
    if (mode == X280_Q2_MODE_F32) {
        const float *lut = reinterpret_cast<const float *>(desc.aux_addr);
        float *dst = reinterpret_cast<float *>(desc.dst_addr);
        if (bits == 2u) {
            q2_unpack_2b_f32m1(src, lut, dst, n_elems, scale);
        } else if (bits == 4u) {
            q2_unpack_4b_f32m1(src, lut, dst, n_elems, scale);
        } else {
            return X280_STATUS_ERR_INVALID_ARG;
        }
        res0 = n_elems;
        res1 = n_elems * 4u;
        return X280_STATUS_OK;
    }
    return X280_STATUS_ERR_INVALID_ARG;
}

// -----------------------------------------------------------------------------
// X280_OP_ROUTER_TOPK: RVV 1.0 FP32 logits + bias + sigmoid + top-k selection
// -----------------------------------------------------------------------------
static uint32_t op_router_topk(const X280CmdDesc &desc, uint32_t &res0, uint32_t &res1) noexcept {
    if (desc.src_addr == 0u || desc.dst_addr == 0u) return X280_STATUS_ERR_INVALID_ARG;
    const uint32_t n_experts = desc.arg0;
    const uint32_t top_k     = desc.arg1;
    const uint32_t flags     = desc.arg2;
    const float    rscale    = (desc.arg3 == 0u) ? 1.0f : u32_to_f32(desc.arg3);
    if (n_experts == 0u || top_k == 0u || top_k > n_experts || top_k > X280_MAX_TOPK) {
        return X280_STATUS_ERR_INVALID_ARG;
    }

    const float *logits = reinterpret_cast<const float *>(desc.src_addr);
    const float *bias   = reinterpret_cast<const float *>(desc.aux_addr);
    X280RouterTopKEntry *out = reinterpret_cast<X280RouterTopKEntry *>(desc.dst_addr);

    uint32_t top_id[X280_MAX_TOPK];
    float    top_sel[X280_MAX_TOPK];
    float    top_w[X280_MAX_TOPK];
    for (uint32_t k = 0u; k < top_k; ++k) {
        top_id[k]  = 0xFFFFFFFFu;
        top_sel[k] = neg_inf_f32();
        top_w[k]   = 0.0f;
    }
    uint32_t min_pos = 0u;
    float    min_sel = neg_inf_f32();

    const bool post_sig = (flags & X280_ROUTER_FLAG_ADD_BIAS_POST_SIGMOID) != 0u;
    alignas(64) float buf_sel[16];
    alignas(64) float buf_w[16];

    for (uint32_t i = 0u; i < n_experts; ) {
        const uint32_t chunk = (n_experts - i < 16u) ? (n_experts - i) : 16u;
        const size_t vl = __riscv_vsetvl_e32m1(chunk);
        const vfloat32m1_t vx = __riscv_vle32_v_f32m1(logits + i, vl);

        vfloat32m1_t vsel;
        vfloat32m1_t vw;
        if (bias != nullptr) {
            const vfloat32m1_t vb = __riscv_vle32_v_f32m1(bias + i, vl);
            if (post_sig) {
                vw   = vsigmoid_f32m1(vx, vl);
                vsel = __riscv_vfadd_vv_f32m1(vw, vb, vl);
            } else {
                vw   = vsigmoid_f32m1(__riscv_vfadd_vv_f32m1(vx, vb, vl), vl);
                vsel = vw;
            }
        } else {
            vw   = vsigmoid_f32m1(vx, vl);
            vsel = vw;
        }

        const vbool32_t beats = __riscv_vmfgt_vf_f32m1_b32(vsel, min_sel, vl);
        if (__riscv_vfirst_m_b32(beats, vl) >= 0) {
            __riscv_vse32_v_f32m1(buf_sel, vsel, vl);
            __riscv_vse32_v_f32m1(buf_w, vw, vl);
            for (uint32_t j = 0u; j < static_cast<uint32_t>(vl); ++j) {
                const float s = buf_sel[j];
                if (s > min_sel) {
                    top_id[min_pos]  = i + j;
                    top_sel[min_pos] = s;
                    top_w[min_pos]   = buf_w[j];
                    // Recompute worst slot inside top-k (tie -> evict largest id).
                    uint32_t mp = 0u;
                    float    ms = top_sel[0];
                    uint32_t mi = top_id[0];
                    for (uint32_t k = 1u; k < top_k; ++k) {
                        if (top_sel[k] < ms || (top_sel[k] == ms && top_id[k] > mi)) {
                            mp = k;
                            ms = top_sel[k];
                            mi = top_id[k];
                        }
                    }
                    min_pos = mp;
                    min_sel = ms;
                }
            }
        }
        i += static_cast<uint32_t>(vl);
    }

    // Insertion-sort descending by (sel_score desc, expert_id asc).
    for (uint32_t a = 1u; a < top_k; ++a) {
        const uint32_t kid = top_id[a];
        const float    ks  = top_sel[a];
        const float    kw  = top_w[a];
        uint32_t b = a;
        while (b > 0u && (ks > top_sel[b - 1u] || (ks == top_sel[b - 1u] && kid < top_id[b - 1u]))) {
            top_id[b]  = top_id[b - 1u];
            top_sel[b] = top_sel[b - 1u];
            top_w[b]   = top_w[b - 1u];
            --b;
        }
        top_id[b]  = kid;
        top_sel[b] = ks;
        top_w[b]   = kw;
    }

    float norm_inv = 1.0f;
    if ((flags & X280_ROUTER_FLAG_NORMALIZE) != 0u) {
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) wsum += top_w[k];
        if (wsum > 1e-20f) norm_inv = 1.0f / wsum;
    }
    const float gain = norm_inv * rscale;
    for (uint32_t k = 0u; k < top_k; ++k) {
        out[k].expert_id = top_id[k];
        out[k].weight    = top_w[k] * gain;
    }

    res0 = top_k;
    res1 = out[0].expert_id;
    return X280_STATUS_OK;
}

// -----------------------------------------------------------------------------
// X280_OP_SINKHORN: RVV 1.0 Sinkhorn-Knopp doubly-stochastic normalization
// -----------------------------------------------------------------------------
static uint32_t op_sinkhorn(const X280CmdDesc &desc, uint32_t &res0, uint32_t &res1) noexcept {
    if (desc.src_addr == 0u || desc.dst_addr == 0u) return X280_STATUS_ERR_INVALID_ARG;
    const uint32_t M       = desc.arg0;
    const uint32_t N       = desc.arg1;
    const uint32_t n_iters = (desc.arg2 == 0u) ? 20u : desc.arg2;
    const float    tau     = (desc.arg3 == 0u) ? 1.0f : u32_to_f32(desc.arg3);
    if (M == 0u || N == 0u || !(tau > 0.0f)) return X280_STATUS_ERR_INVALID_ARG;

    const float *src = reinterpret_cast<const float *>(desc.src_addr);
    float       *P   = reinterpret_cast<float *>(desc.dst_addr);
    const float inv_tau = 1.0f / tau;
    constexpr float kEps = 1e-12f;

    // Step 1: Numerically stable row-shifted exp((src[r,c] - row_max[r]) / tau).
    for (uint32_t r = 0u; r < M; ++r) {
        const float *srow = src + static_cast<size_t>(r) * N;
        float       *prow = P   + static_cast<size_t>(r) * N;

        vfloat32m1_t vmax_s = __riscv_vfmv_s_f_f32m1(neg_inf_f32(), 1u);
        for (uint32_t c = 0u; c < N; ) {
            const size_t vl = __riscv_vsetvl_e32m1(N - c);
            const vfloat32m1_t vx = __riscv_vle32_v_f32m1(srow + c, vl);
            vmax_s = __riscv_vfredmax_vs_f32m1_f32m1(vx, vmax_s, vl);
            c += static_cast<uint32_t>(vl);
        }
        const float rmax = __riscv_vfmv_f_s_f32m1_f32(vmax_s);

        for (uint32_t c = 0u; c < N; ) {
            const size_t vl = __riscv_vsetvl_e32m1(N - c);
            const vfloat32m1_t vx = __riscv_vle32_v_f32m1(srow + c, vl);
            const vfloat32m1_t vz = __riscv_vfmul_vf_f32m1(__riscv_vfsub_vf_f32m1(vx, rmax, vl), inv_tau, vl);
            const vfloat32m1_t ve = __riscv_vfmax_vf_f32m1(vexp_f32m1(vz, vl), kEps, vl);
            __riscv_vse32_v_f32m1(prow + c, ve, vl);
            c += static_cast<uint32_t>(vl);
        }
    }

    const float col_target = static_cast<float>(M) / static_cast<float>(N);
    alignas(64) float col_sum[64];

    // Step 2: Alternating row & column normalization (column-tiled in 64-float stack tiles).
    for (uint32_t it = 0u; it < n_iters; ++it) {
        // Row normalization: every row sums to 1.0.
        for (uint32_t r = 0u; r < M; ++r) {
            float *prow = P + static_cast<size_t>(r) * N;
            vfloat32m1_t vsum_s = __riscv_vfmv_s_f_f32m1(0.0f, 1u);
            for (uint32_t c = 0u; c < N; ) {
                const size_t vl = __riscv_vsetvl_e32m1(N - c);
                const vfloat32m1_t vp = __riscv_vle32_v_f32m1(prow + c, vl);
                vsum_s = __riscv_vfredusum_vs_f32m1_f32m1(vp, vsum_s, vl);
                c += static_cast<uint32_t>(vl);
            }
            const float inv_rs = 1.0f / (__riscv_vfmv_f_s_f32m1_f32(vsum_s) + kEps);
            for (uint32_t c = 0u; c < N; ) {
                const size_t vl = __riscv_vsetvl_e32m1(N - c);
                const vfloat32m1_t vp = __riscv_vle32_v_f32m1(prow + c, vl);
                __riscv_vse32_v_f32m1(prow + c, __riscv_vfmul_vf_f32m1(vp, inv_rs, vl), vl);
                c += static_cast<uint32_t>(vl);
            }
        }

        // Column normalization: every column sums to M/N (== 1.0 when M == N).
        for (uint32_t c0 = 0u; c0 < N; c0 += 64u) {
            const uint32_t cn = (N - c0 < 64u) ? (N - c0) : 64u;
            for (uint32_t j = 0u; j < cn; ) {
                const size_t vl = __riscv_vsetvl_e32m1(cn - j);
                __riscv_vse32_v_f32m1(col_sum + j, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
                j += static_cast<uint32_t>(vl);
            }
            for (uint32_t r = 0u; r < M; ++r) {
                const float *prow = P + static_cast<size_t>(r) * N + c0;
                for (uint32_t j = 0u; j < cn; ) {
                    const size_t vl = __riscv_vsetvl_e32m1(cn - j);
                    const vfloat32m1_t va = __riscv_vle32_v_f32m1(col_sum + j, vl);
                    const vfloat32m1_t vp = __riscv_vle32_v_f32m1(prow + j, vl);
                    __riscv_vse32_v_f32m1(col_sum + j, __riscv_vfadd_vv_f32m1(va, vp, vl), vl);
                    j += static_cast<uint32_t>(vl);
                }
            }
            for (uint32_t j = 0u; j < cn; ) {
                const size_t vl = __riscv_vsetvl_e32m1(cn - j);
                const vfloat32m1_t vs  = __riscv_vfadd_vf_f32m1(__riscv_vle32_v_f32m1(col_sum + j, vl), kEps, vl);
                const vfloat32m1_t vin = __riscv_vfrdiv_vf_f32m1(vs, col_target, vl);
                __riscv_vse32_v_f32m1(col_sum + j, vin, vl);
                j += static_cast<uint32_t>(vl);
            }
            for (uint32_t r = 0u; r < M; ++r) {
                float *prow = P + static_cast<size_t>(r) * N + c0;
                for (uint32_t j = 0u; j < cn; ) {
                    const size_t vl = __riscv_vsetvl_e32m1(cn - j);
                    const vfloat32m1_t vp  = __riscv_vle32_v_f32m1(prow + j, vl);
                    const vfloat32m1_t vin = __riscv_vle32_v_f32m1(col_sum + j, vl);
                    __riscv_vse32_v_f32m1(prow + j, __riscv_vfmul_vv_f32m1(vp, vin, vl), vl);
                    j += static_cast<uint32_t>(vl);
                }
            }
        }
    }

    res0 = n_iters;
    res1 = M * N;
    return X280_STATUS_OK;
}

// -----------------------------------------------------------------------------
// X280_OP_SAMPLING: RVV 1.0 temperature softmax + top-k / argmax token selection
// -----------------------------------------------------------------------------
static uint32_t op_sampling(const X280CmdDesc &desc, uint32_t &res0, uint32_t &res1) noexcept {
    if (desc.src_addr == 0u) return X280_STATUS_ERR_INVALID_ARG;
    const uint32_t vocab_size = desc.arg0;
    const uint32_t top_k      = desc.arg1;
    const float    temp       = u32_to_f32(desc.arg2);
    const uint32_t seed       = desc.arg3;
    if (vocab_size == 0u || top_k > X280_MAX_TOPK) return X280_STATUS_ERR_INVALID_ARG;

    const float *logits = reinterpret_cast<const float *>(desc.src_addr);
    X280SampleOut *out  = reinterpret_cast<X280SampleOut *>(desc.dst_addr);

    uint32_t picked_id    = 0u;
    float    picked_prob  = 1.0f;
    float    picked_logit = logits[0];

    if (temp <= 0.0f || top_k == 1u) {
        // Greedy argmax via RVV 1.0 vector max reduction + first-match index scan.
        float best_val = neg_inf_f32();
        uint32_t best_id = 0u;
        for (uint32_t i = 0u; i < vocab_size; ) {
            const size_t vl = __riscv_vsetvl_e32m1(vocab_size - i);
            const vfloat32m1_t vx = __riscv_vle32_v_f32m1(logits + i, vl);
            const vfloat32m1_t vm = __riscv_vfredmax_vs_f32m1_f32m1(
                vx, __riscv_vfmv_s_f_f32m1(best_val, 1u), vl);
            const float cmax = __riscv_vfmv_f_s_f32m1_f32(vm);
            if (cmax > best_val) {
                const vbool32_t eq = __riscv_vmfeq_vf_f32m1_b32(vx, cmax, vl);
                const long idx = __riscv_vfirst_m_b32(eq, vl);
                if (idx >= 0) {
                    best_val = cmax;
                    best_id  = i + static_cast<uint32_t>(idx);
                }
            }
            i += static_cast<uint32_t>(vl);
        }
        picked_id    = best_id;
        picked_prob  = 1.0f;
        picked_logit = best_val;
    } else if (top_k > 1u) {
        const uint32_t k_eff = (top_k < vocab_size) ? top_k : vocab_size;
        uint32_t top_id[X280_MAX_TOPK];
        float    top_val[X280_MAX_TOPK];
        for (uint32_t k = 0u; k < k_eff; ++k) {
            top_id[k]  = 0xFFFFFFFFu;
            top_val[k] = neg_inf_f32();
        }
        uint32_t min_pos = 0u;
        float    min_val = neg_inf_f32();

        alignas(64) float chunk_buf[16];
        for (uint32_t i = 0u; i < vocab_size; ) {
            const uint32_t chunk = (vocab_size - i < 16u) ? (vocab_size - i) : 16u;
            const size_t vl = __riscv_vsetvl_e32m1(chunk);
            const vfloat32m1_t vx = __riscv_vle32_v_f32m1(logits + i, vl);
            const vbool32_t beats = __riscv_vmfgt_vf_f32m1_b32(vx, min_val, vl);
            if (__riscv_vfirst_m_b32(beats, vl) >= 0) {
                __riscv_vse32_v_f32m1(chunk_buf, vx, vl);
                for (uint32_t j = 0u; j < static_cast<uint32_t>(vl); ++j) {
                    const float v = chunk_buf[j];
                    if (v > min_val) {
                        top_id[min_pos]  = i + j;
                        top_val[min_pos] = v;
                        uint32_t mp = 0u;
                        float    mv = top_val[0];
                        uint32_t mi = top_id[0];
                        for (uint32_t k = 1u; k < k_eff; ++k) {
                            if (top_val[k] < mv || (top_val[k] == mv && top_id[k] > mi)) {
                                mp = k;
                                mv = top_val[k];
                                mi = top_id[k];
                            }
                        }
                        min_pos = mp;
                        min_val = mv;
                    }
                }
            }
            i += static_cast<uint32_t>(vl);
        }

        // Sort top-k descending by (logit desc, token_id asc).
        for (uint32_t a = 1u; a < k_eff; ++a) {
            const uint32_t kid = top_id[a];
            const float    kv  = top_val[a];
            uint32_t b = a;
            while (b > 0u && (kv > top_val[b - 1u] || (kv == top_val[b - 1u] && kid < top_id[b - 1u]))) {
                top_id[b]  = top_id[b - 1u];
                top_val[b] = top_val[b - 1u];
                --b;
            }
            top_id[b]  = kid;
            top_val[b] = kv;
        }

        // RVV 1.0 temperature-scaled softmax over top-k.
        const float max_l = top_val[0];
        const float inv_t = 1.0f / temp;
        float probs[X280_MAX_TOPK];
        vfloat32m1_t vsum_s = __riscv_vfmv_s_f_f32m1(0.0f, 1u);
        for (uint32_t k = 0u; k < k_eff; ) {
            const size_t vl = __riscv_vsetvl_e32m1(k_eff - k);
            const vfloat32m1_t vlgt = __riscv_vle32_v_f32m1(top_val + k, vl);
            const vfloat32m1_t vz   = __riscv_vfmul_vf_f32m1(__riscv_vfsub_vf_f32m1(vlgt, max_l, vl), inv_t, vl);
            const vfloat32m1_t ve   = vexp_f32m1(vz, vl);
            __riscv_vse32_v_f32m1(probs + k, ve, vl);
            vsum_s = __riscv_vfredusum_vs_f32m1_f32m1(ve, vsum_s, vl);
            k += static_cast<uint32_t>(vl);
        }
        const float sum_e = __riscv_vfmv_f_s_f32m1_f32(vsum_s);
        const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 1.0f;
        for (uint32_t k = 0u; k < k_eff; ) {
            const size_t vl = __riscv_vsetvl_e32m1(k_eff - k);
            const vfloat32m1_t vp = __riscv_vle32_v_f32m1(probs + k, vl);
            __riscv_vse32_v_f32m1(probs + k, __riscv_vfmul_vf_f32m1(vp, inv_sum, vl), vl);
            k += static_cast<uint32_t>(vl);
        }

        const float u = splitmix_u01(seed);
        float cdf = 0.0f;
        uint32_t sel = k_eff - 1u;
        for (uint32_t k = 0u; k < k_eff; ++k) {
            cdf += probs[k];
            if (u < cdf) {
                sel = k;
                break;
            }
        }
        picked_id    = top_id[sel];
        picked_prob  = probs[sel];
        picked_logit = top_val[sel];
    } else {
        // Full-vocab temperature softmax sampling (zero scratch memory).
        vfloat32m1_t vmax_s = __riscv_vfmv_s_f_f32m1(neg_inf_f32(), 1u);
        for (uint32_t i = 0u; i < vocab_size; ) {
            const size_t vl = __riscv_vsetvl_e32m1(vocab_size - i);
            vmax_s = __riscv_vfredmax_vs_f32m1_f32m1(__riscv_vle32_v_f32m1(logits + i, vl), vmax_s, vl);
            i += static_cast<uint32_t>(vl);
        }
        const float max_l = __riscv_vfmv_f_s_f32m1_f32(vmax_s);
        const float inv_t = 1.0f / temp;

        vfloat32m1_t vsum_s = __riscv_vfmv_s_f_f32m1(0.0f, 1u);
        for (uint32_t i = 0u; i < vocab_size; ) {
            const size_t vl = __riscv_vsetvl_e32m1(vocab_size - i);
            const vfloat32m1_t vx = __riscv_vle32_v_f32m1(logits + i, vl);
            const vfloat32m1_t ve = vexp_f32m1(__riscv_vfmul_vf_f32m1(__riscv_vfsub_vf_f32m1(vx, max_l, vl), inv_t, vl), vl);
            vsum_s = __riscv_vfredusum_vs_f32m1_f32m1(ve, vsum_s, vl);
            i += static_cast<uint32_t>(vl);
        }
        const float sum_e  = __riscv_vfmv_f_s_f32m1_f32(vsum_s);
        const float target = splitmix_u01(seed) * sum_e;

        float acc = 0.0f;
        picked_id = vocab_size - 1u;
        picked_logit = logits[picked_id];
        picked_prob = fast_exp_f32((picked_logit - max_l) * inv_t) / sum_e;

        alignas(64) float ebuf[16];
        bool found = false;
        for (uint32_t i = 0u; i < vocab_size && !found; ) {
            const uint32_t chunk = (vocab_size - i < 16u) ? (vocab_size - i) : 16u;
            const size_t vl = __riscv_vsetvl_e32m1(chunk);
            const vfloat32m1_t vx = __riscv_vle32_v_f32m1(logits + i, vl);
            const vfloat32m1_t ve = vexp_f32m1(__riscv_vfmul_vf_f32m1(__riscv_vfsub_vf_f32m1(vx, max_l, vl), inv_t, vl), vl);
            const float csum = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m1_f32m1(ve, __riscv_vfmv_s_f_f32m1(0.0f, 1u), vl));
            if (acc + csum >= target) {
                __riscv_vse32_v_f32m1(ebuf, ve, vl);
                for (uint32_t j = 0u; j < static_cast<uint32_t>(vl); ++j) {
                    acc += ebuf[j];
                    if (acc >= target) {
                        picked_id    = i + j;
                        picked_logit = logits[picked_id];
                        picked_prob  = ebuf[j] / sum_e;
                        found = true;
                        break;
                    }
                }
            } else {
                acc += csum;
            }
            i += static_cast<uint32_t>(vl);
        }
    }

    if (out != nullptr) {
        out->token_id = picked_id;
        out->prob     = picked_prob;
        out->logit    = picked_logit;
        out->reserved = 0u;
    }
    res0 = picked_id;
    res1 = f32_to_u32(picked_prob);
    return X280_STATUS_OK;
}

// -----------------------------------------------------------------------------
// X280_OP_MAMBA2_STEP: RVV 1.0 Mamba-2 SSD recurrent step
//   h_t = exp(dt*A) * h_{t-1} + dt * B * x_t; y_t = C * h_t + D * x_t
// -----------------------------------------------------------------------------
static uint32_t op_mamba2_step(const X280CmdDesc &desc, uint32_t &res0, uint32_t &res1) noexcept {
    if (desc.aux_addr == 0u) return X280_STATUS_ERR_INVALID_ARG;
    const X280Mamba2Params *p = reinterpret_cast<const X280Mamba2Params *>(desc.aux_addr);
    if (p->state_addr == 0u || p->x_addr == 0u || p->y_addr == 0u ||
        p->dt_addr == 0u || p->a_addr == 0u || p->b_addr == 0u || p->c_addr == 0u) {
        return X280_STATUS_ERR_INVALID_ARG;
    }
    const uint32_t n_heads  = p->n_heads;
    const uint32_t head_dim = p->head_dim;
    const uint32_t d_state  = p->d_state;
    const uint32_t n_groups = (p->n_groups == 0u) ? n_heads : p->n_groups;
    if (n_heads == 0u || head_dim == 0u || d_state == 0u || (n_heads % n_groups) != 0u) {
        return X280_STATUS_ERR_INVALID_ARG;
    }

    float       *state = reinterpret_cast<float *>(p->state_addr);
    const float *x     = reinterpret_cast<const float *>(p->x_addr);
    float       *y     = reinterpret_cast<float *>(p->y_addr);
    const float *dt_v  = reinterpret_cast<const float *>(p->dt_addr);
    const float *a_v   = reinterpret_cast<const float *>(p->a_addr);
    const float *b_v   = reinterpret_cast<const float *>(p->b_addr);
    const float *c_v   = reinterpret_cast<const float *>(p->c_addr);
    const float *d_v   = reinterpret_cast<const float *>(p->d_addr);
    const uint32_t heads_per_group = n_heads / n_groups;

    for (uint32_t h = 0u; h < n_heads; ++h) {
        const float dt    = dt_v[h];
        const float decay = fast_exp_f32(dt * a_v[h]);
        const float dskip = (d_v != nullptr) ? d_v[h] : 0.0f;
        const uint32_t g  = h / heads_per_group;
        const float *Bg   = b_v + static_cast<size_t>(g) * d_state;
        const float *Cg   = c_v + static_cast<size_t>(g) * d_state;
        const float *xh   = x   + static_cast<size_t>(h) * head_dim;
        float       *yh   = y   + static_cast<size_t>(h) * head_dim;
        float       *Hh   = state + static_cast<size_t>(h) * head_dim * d_state;

        for (uint32_t ch = 0u; ch < head_dim; ++ch) {
            const float xval = xh[ch];
            const float dx   = dt * xval;
            float *Hrow      = Hh + static_cast<size_t>(ch) * d_state;

            vfloat32m1_t vsum_s = __riscv_vfmv_s_f_f32m1(0.0f, 1u);
            for (uint32_t n = 0u; n < d_state; ) {
                const size_t vl = __riscv_vsetvl_e32m1(d_state - n);
                const vfloat32m1_t vh = __riscv_vle32_v_f32m1(Hrow + n, vl);
                const vfloat32m1_t vb = __riscv_vle32_v_f32m1(Bg + n, vl);
                const vfloat32m1_t vc = __riscv_vle32_v_f32m1(Cg + n, vl);

                vfloat32m1_t vnew = __riscv_vfmul_vf_f32m1(vh, decay, vl);
                vnew = __riscv_vfmacc_vf_f32m1(vnew, dx, vb, vl);
                __riscv_vse32_v_f32m1(Hrow + n, vnew, vl);

                const vfloat32m1_t vprod = __riscv_vfmul_vv_f32m1(vc, vnew, vl);
                vsum_s = __riscv_vfredusum_vs_f32m1_f32m1(vprod, vsum_s, vl);
                n += static_cast<uint32_t>(vl);
            }
            yh[ch] = __riscv_vfmv_f_s_f32m1_f32(vsum_s) + dskip * xval;
        }
    }

    res0 = n_heads * head_dim;
    res1 = d_state;
    return X280_STATUS_OK;
}

// -----------------------------------------------------------------------------
// X280_OP_GDN_STEP: RVV 1.0 Gated DeltaNet recurrent step
//   S_t = alpha * S_{t-1} + beta * k_t * (v_t - S_{t-1}^T k_t)
//   o_t = S_t^T q_t  (optional when q_addr && o_addr are set)
// -----------------------------------------------------------------------------
static uint32_t op_gdn_step(const X280CmdDesc &desc, uint32_t &res0, uint32_t &res1) noexcept {
    if (desc.aux_addr == 0u) return X280_STATUS_ERR_INVALID_ARG;
    const X280GdnParams *p = reinterpret_cast<const X280GdnParams *>(desc.aux_addr);
    if (p->state_addr == 0u || p->k_addr == 0u || p->v_addr == 0u ||
        p->alpha_addr == 0u || p->beta_addr == 0u ||
        p->n_heads == 0u || p->d_k == 0u || p->d_v == 0u) {
        return X280_STATUS_ERR_INVALID_ARG;
    }

    float       *S_all = reinterpret_cast<float *>(p->state_addr);
    const float *q_all = reinterpret_cast<const float *>(p->q_addr);
    const float *k_all = reinterpret_cast<const float *>(p->k_addr);
    const float *v_all = reinterpret_cast<const float *>(p->v_addr);
    float       *o_all = reinterpret_cast<float *>(p->o_addr);
    const float *alpha_v = reinterpret_cast<const float *>(p->alpha_addr);
    const float *beta_v  = reinterpret_cast<const float *>(p->beta_addr);
    const uint32_t d_k = p->d_k;
    const uint32_t d_v = p->d_v;
    const bool do_out  = (q_all != nullptr && o_all != nullptr);

    for (uint32_t h = 0u; h < p->n_heads; ++h) {
        float       *S = S_all + static_cast<size_t>(h) * d_k * d_v;
        const float *k = k_all + static_cast<size_t>(h) * d_k;
        const float *v = v_all + static_cast<size_t>(h) * d_v;
        const float *q = do_out ? (q_all + static_cast<size_t>(h) * d_k) : nullptr;
        float       *o = do_out ? (o_all + static_cast<size_t>(h) * d_v) : nullptr;
        const float alpha = alpha_v[h];
        const float beta  = beta_v[h];

        // Column-tiled strictly in RVV registers (zero stack scratch for arbitrary d_k, d_v).
        for (uint32_t j = 0u; j < d_v; ) {
            const size_t vl = __riscv_vsetvl_e32m1(d_v - j);
            vfloat32m1_t vpred = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            for (uint32_t i = 0u; i < d_k; ++i) {
                const vfloat32m1_t vs = __riscv_vle32_v_f32m1(S + static_cast<size_t>(i) * d_v + j, vl);
                vpred = __riscv_vfmacc_vf_f32m1(vpred, k[i], vs, vl);
            }

            const vfloat32m1_t vv     = __riscv_vle32_v_f32m1(v + j, vl);
            const vfloat32m1_t vdelta = __riscv_vfmul_vf_f32m1(__riscv_vfsub_vv_f32m1(vv, vpred, vl), beta, vl);

            vfloat32m1_t vo = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            for (uint32_t i = 0u; i < d_k; ++i) {
                float *row = S + static_cast<size_t>(i) * d_v + j;
                vfloat32m1_t vs = __riscv_vle32_v_f32m1(row, vl);
                vs = __riscv_vfmul_vf_f32m1(vs, alpha, vl);
                vs = __riscv_vfmacc_vf_f32m1(vs, k[i], vdelta, vl);
                __riscv_vse32_v_f32m1(row, vs, vl);
                if (do_out) {
                    vo = __riscv_vfmacc_vf_f32m1(vo, q[i], vs, vl);
                }
            }
            if (do_out) {
                __riscv_vse32_v_f32m1(o + j, vo, vl);
            }
            j += static_cast<uint32_t>(vl);
        }
    }

    res0 = p->n_heads * d_v;
    res1 = d_k;
    return X280_STATUS_OK;
}

// -----------------------------------------------------------------------------
// X280_OP_SHORTCONV_STEP: RVV 1.0 depthwise causal ShortConv1d (k=4) update
// -----------------------------------------------------------------------------
static uint32_t op_shortconv_step(const X280CmdDesc &desc, uint32_t &res0, uint32_t &res1) noexcept {
    if (desc.aux_addr == 0u) return X280_STATUS_ERR_INVALID_ARG;
    const X280ShortConvParams *p = reinterpret_cast<const X280ShortConvParams *>(desc.aux_addr);
    if (p->state_addr == 0u || p->weight_addr == 0u || p->x_addr == 0u || p->y_addr == 0u ||
        p->d_model == 0u || p->kernel_size != X280_SHORTCONV_K) {
        return X280_STATUS_ERR_INVALID_ARG;
    }

    const uint32_t D = p->d_model;
    float       *s0 = reinterpret_cast<float *>(p->state_addr);
    float       *s1 = s0 + D;
    float       *s2 = s1 + D;
    const float *w0 = reinterpret_cast<const float *>(p->weight_addr);
    const float *w1 = w0 + D;
    const float *w2 = w1 + D;
    const float *w3 = w2 + D;
    const float *bias = reinterpret_cast<const float *>(p->bias_addr);
    const float *x    = reinterpret_cast<const float *>(p->x_addr);
    float       *y    = reinterpret_cast<float *>(p->y_addr);
    const bool silu   = (p->apply_silu != 0u);

    for (uint32_t c = 0u; c < D; ) {
        const size_t vl = __riscv_vsetvl_e32m1(D - c);
        const vfloat32m1_t vs0 = __riscv_vle32_v_f32m1(s0 + c, vl);
        const vfloat32m1_t vs1 = __riscv_vle32_v_f32m1(s1 + c, vl);
        const vfloat32m1_t vs2 = __riscv_vle32_v_f32m1(s2 + c, vl);
        const vfloat32m1_t vxt = __riscv_vle32_v_f32m1(x  + c, vl);

        vfloat32m1_t vacc = (bias != nullptr) ? __riscv_vle32_v_f32m1(bias + c, vl)
                                              : __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vacc = __riscv_vfmacc_vv_f32m1(vacc, __riscv_vle32_v_f32m1(w0 + c, vl), vs0, vl);
        vacc = __riscv_vfmacc_vv_f32m1(vacc, __riscv_vle32_v_f32m1(w1 + c, vl), vs1, vl);
        vacc = __riscv_vfmacc_vv_f32m1(vacc, __riscv_vle32_v_f32m1(w2 + c, vl), vs2, vl);
        vacc = __riscv_vfmacc_vv_f32m1(vacc, __riscv_vle32_v_f32m1(w3 + c, vl), vxt, vl);

        if (silu) {
            vacc = __riscv_vfmul_vv_f32m1(vacc, vsigmoid_f32m1(vacc, vl), vl);
        }
        __riscv_vse32_v_f32m1(y + c, vacc, vl);

        // Shift causal state window: (s0, s1, s2) <- (s1, s2, x_t).
        __riscv_vse32_v_f32m1(s0 + c, vs1, vl);
        __riscv_vse32_v_f32m1(s1 + c, vs2, vl);
        __riscv_vse32_v_f32m1(s2 + c, vxt, vl);
        c += static_cast<uint32_t>(vl);
    }

    res0 = D;
    res1 = X280_SHORTCONV_K;
    return X280_STATUS_OK;
}

// -----------------------------------------------------------------------------
// X280_OP_KV_FLUSH_ASYNC: 8-token KV E4M3FN + E2M1 quantize/pack into kKvFp4 rows
//   Row format for head_dim (divisible by 16; e.g., 512 -> 32 groups -> 288 B/row):
//     [0 .. n_groups*8 - 1]         : packed E2M1 nibbles (lo = 2i, hi = 2i+1)
//     [n_groups*8 .. n_groups*9 - 1]: OCP E4M3FN group scales
// -----------------------------------------------------------------------------
static uint32_t op_kv_flush_async(const X280CmdDesc &desc, uint32_t &res0, uint32_t &res1) noexcept {
    if (desc.src_addr == 0u || desc.dst_addr == 0u) return X280_STATUS_ERR_INVALID_ARG;
    const uint32_t n_tokens = (desc.arg0 == 0u) ? X280_KV_FLUSH_GROUP_TOKS : desc.arg0;
    const uint32_t head_dim = (desc.arg1 == 0u) ? 512u : desc.arg1;
    if ((head_dim % X280_KV_FP4_GROUP_ELEMS) != 0u || head_dim == 0u) {
        return X280_STATUS_ERR_INVALID_ARG;
    }

    const uint32_t n_groups  = head_dim / X280_KV_FP4_GROUP_ELEMS;
    const uint32_t nib_bytes = n_groups * 8u;
    const uint32_t row_bytes = nib_bytes + n_groups; // 288 B for head_dim == 512

    const float *src = reinterpret_cast<const float *>(desc.src_addr);
    uint8_t     *dst = reinterpret_cast<uint8_t *>(desc.dst_addr);

    alignas(64) uint32_t nib_tmp[16];

    for (uint32_t t = 0u; t < n_tokens; ++t) {
        const float *srow   = src + static_cast<size_t>(t) * head_dim;
        uint8_t     *drow   = dst + static_cast<size_t>(t) * row_bytes;
        uint8_t     *scales = drow + nib_bytes;

        for (uint32_t g = 0u; g < n_groups; ++g) {
            const float *grp = srow + static_cast<size_t>(g) * 16u;
            uint8_t     *out = drow + static_cast<size_t>(g) * 8u;

            // Compute group amax via RVV 1.0 vfabs + vfredmax (1 register at VLEN=512).
            vfloat32m1_t vmax_s = __riscv_vfmv_s_f_f32m1(0.0f, 1u);
            for (uint32_t i = 0u; i < 16u; ) {
                const size_t vl = __riscv_vsetvl_e32m1(16u - i);
                const vfloat32m1_t vx = __riscv_vle32_v_f32m1(grp + i, vl);
                vmax_s = __riscv_vfredmax_vs_f32m1_f32m1(__riscv_vfabs_v_f32m1(vx, vl), vmax_s, vl);
                i += static_cast<uint32_t>(vl);
            }
            const float amax = __riscv_vfmv_f_s_f32m1_f32(vmax_s);
            if (!(amax > 0.0f)) {
                scales[g] = 0u;
                for (uint32_t b = 0u; b < 8u; ++b) out[b] = 0u;
                continue;
            }
            uint8_t sc_code = f32_to_e4m3_pos(amax * (1.0f / 6.0f));
            if (sc_code == 0u && amax >= 0.00048828125f) sc_code = 1u;
            scales[g] = sc_code;
            if (sc_code == 0u) {
                for (uint32_t b = 0u; b < 8u; ++b) out[b] = 0u;
                continue;
            }
            const float inv_sc = 1.0f / e4m3_to_f32(sc_code);

            // Vectorized RVV 1.0 E2M1 quantization with mask-undisturbed (_mu) increments.
            for (uint32_t i = 0u; i < 16u; ) {
                const size_t vl = __riscv_vsetvl_e32m1(16u - i);
                const vfloat32m1_t vx  = __riscv_vle32_v_f32m1(grp + i, vl);
                const vfloat32m1_t vax = __riscv_vfmul_vf_f32m1(__riscv_vfabs_v_f32m1(vx, vl), inv_sc, vl);

                vuint32m1_t vmag = __riscv_vmv_v_x_u32m1(0u, vl);
                vmag = __riscv_vadd_vx_u32m1_mu(__riscv_vmfge_vf_f32m1_b32(vax, 0.25f, vl), vmag, vmag, 1u, vl);
                vmag = __riscv_vadd_vx_u32m1_mu(__riscv_vmfge_vf_f32m1_b32(vax, 0.75f, vl), vmag, vmag, 1u, vl);
                vmag = __riscv_vadd_vx_u32m1_mu(__riscv_vmfge_vf_f32m1_b32(vax, 1.25f, vl), vmag, vmag, 1u, vl);
                vmag = __riscv_vadd_vx_u32m1_mu(__riscv_vmfge_vf_f32m1_b32(vax, 1.75f, vl), vmag, vmag, 1u, vl);
                vmag = __riscv_vadd_vx_u32m1_mu(__riscv_vmfge_vf_f32m1_b32(vax, 2.50f, vl), vmag, vmag, 1u, vl);
                vmag = __riscv_vadd_vx_u32m1_mu(__riscv_vmfge_vf_f32m1_b32(vax, 3.50f, vl), vmag, vmag, 1u, vl);
                vmag = __riscv_vadd_vx_u32m1_mu(__riscv_vmfge_vf_f32m1_b32(vax, 5.00f, vl), vmag, vmag, 1u, vl);

                const vbool32_t vnz  = __riscv_vmsne_vx_u32m1_b32(vmag, 0u, vl);
                const vbool32_t vneg = __riscv_vmand_mm_b32(__riscv_vmflt_vf_f32m1_b32(vx, 0.0f, vl), vnz, vl);
                const vuint32m1_t vnib = __riscv_vor_vx_u32m1_mu(vneg, vmag, vmag, 8u, vl);
                __riscv_vse32_v_u32m1(nib_tmp + i, vnib, vl);
                i += static_cast<uint32_t>(vl);
            }
            for (uint32_t b = 0u; b < 8u; ++b) {
                out[b] = static_cast<uint8_t>((nib_tmp[2u * b] & 0x0Fu) | ((nib_tmp[2u * b + 1u] & 0x0Fu) << 4));
            }
        }
    }

    res0 = n_tokens;
    res1 = n_tokens * row_bytes;
    return X280_STATUS_OK;
}

} // namespace

// -----------------------------------------------------------------------------
// Main bare-metal mailbox dispatch loop (invoked by x280_entry.S::_start).
// -----------------------------------------------------------------------------
extern "C" void x280_main(uintptr_t mailbox_addr) {
    if (mailbox_addr == 0u) {
        mailbox_addr = static_cast<uintptr_t>(X280_DEFAULT_MAILBOX_BASE);
    }
    volatile X280CoreMailbox *mb = reinterpret_cast<volatile X280CoreMailbox *>(mailbox_addr);
    volatile X280MailboxHeader *hdr = &mb->hdr;

    // Query live hardware RVV VLEN in bits via CSR vlenb.
    const uint32_t hw_vlen_bits = static_cast<uint32_t>(__riscv_vlenb() * 8u);

    hdr->abi_version = X280_ABI_VERSION;
    hdr->vlen_bits   = hw_vlen_bits;
    hdr->ack_seq     = 0u;
    hdr->last_status = X280_STATUS_OK;
    hdr->active_op   = X280_OP_NOP;
    hdr->cycles_last = 0u;
    hdr->core_state  = X280_CORE_READY;
    store_u32_rel(&hdr->magic, X280_ABI_MAGIC);

    uint32_t ack = 0u;
    for (;;) {
        const uint32_t prod_seq = load_u32_acq(&hdr->cmd_seq);
        if (prod_seq == ack) {
            continue;
        }

        const uint32_t next_seq = ack + 1u;
        const uint32_t slot = (next_seq - 1u) & (X280_CMD_RING_SLOTS - 1u);

        // Copy command descriptor locally out of the ring slot.
        X280CmdDesc desc;
        const volatile uint32_t *src_w = reinterpret_cast<const volatile uint32_t *>(&mb->cmd_ring[slot]);
        uint32_t *dst_w = reinterpret_cast<uint32_t *>(&desc);
        for (uint32_t w = 0u; w < sizeof(X280CmdDesc) / 4u; ++w) {
            dst_w[w] = src_w[w];
        }

        hdr->core_state = X280_CORE_RUNNING;
        hdr->active_op  = desc.op_kind;

        const uint64_t t0 = read_cycle();
        uint32_t status = X280_STATUS_OK;
        uint32_t res0   = 0u;
        uint32_t res1   = 0u;
        bool should_park = false;

        switch (desc.op_kind) {
            case X280_OP_NOP:
                break;
            case X280_OP_HEARTBEAT: {
                const uint32_t live_vlen = static_cast<uint32_t>(__riscv_vlenb() * 8u);
                hdr->vlen_bits = live_vlen;
                res0 = live_vlen;
                res1 = X280_ABI_VERSION;
                break;
            }
            case X280_OP_SHUTDOWN:
                res0 = hdr->core_id;
                res1 = 0u;
                should_park = true;
                break;
            case X280_OP_Q2_QUEUE:
                status = op_q2_queue(desc, res0, res1);
                break;
            case X280_OP_ROUTER_TOPK:
                status = op_router_topk(desc, res0, res1);
                break;
            case X280_OP_SINKHORN:
                status = op_sinkhorn(desc, res0, res1);
                break;
            case X280_OP_SAMPLING:
                status = op_sampling(desc, res0, res1);
                break;
            case X280_OP_MAMBA2_STEP:
                status = op_mamba2_step(desc, res0, res1);
                break;
            case X280_OP_GDN_STEP:
                status = op_gdn_step(desc, res0, res1);
                break;
            case X280_OP_SHORTCONV_STEP:
                status = op_shortconv_step(desc, res0, res1);
                break;
            case X280_OP_KV_FLUSH_ASYNC:
                status = op_kv_flush_async(desc, res0, res1);
                break;
            default:
                status = X280_STATUS_ERR_UNSUPPORTED_OP;
                break;
        }

        const uint64_t elapsed = read_cycle() - t0;

        // Publish completion record into comp_ring[slot].
        volatile X280CompletionEntry *comp = &mb->comp_ring[slot];
        comp->seq     = next_seq;
        comp->status  = status;
        comp->op_kind = desc.op_kind;
        comp->core_id = hdr->core_id;
        comp->cycles  = elapsed;
        comp->result0 = res0;
        comp->result1 = res1;

        if ((desc.flags & X280_CMD_FLAG_NOTIFY_NOC) != 0u && desc.notify_addr != 0u) {
            volatile X280CompletionEntry *notify =
                reinterpret_cast<volatile X280CompletionEntry *>(static_cast<uintptr_t>(desc.notify_addr));
            notify->seq     = next_seq;
            notify->status  = status;
            notify->op_kind = desc.op_kind;
            notify->core_id = hdr->core_id;
            notify->cycles  = elapsed;
            notify->result0 = res0;
            notify->result1 = res1;
        }

        if ((desc.flags & X280_CMD_FLAG_FENCE_AFTER) != 0u) {
            fence_rw();
        }

        hdr->cycles_last = elapsed;
        hdr->last_status = status;
        hdr->core_state  = should_park ? X280_CORE_PARKED : X280_CORE_READY;

        ack = next_seq;
        store_u32_rel(&hdr->ack_seq, ack);

        if (should_park) {
            fence_rw();
            return;
        }
    }
}
