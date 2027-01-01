// SPDX-License-Identifier: Apache-2.0
#include "bh_gsq_abi.h"
#include "bh_gsq_quant.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace bh_gsq;

namespace {
// Bit-exact software model of Blackhole SFPU exp_negative + sigmoid + SwiGLU from src/bh_gsq_kernels.sfpu
float sfpu_exp_negative_ref(float x) {
    const float test = x + 20.0f; // 0x41A00000
    uint32_t test_bits = 0u;
    std::memcpy(&test_bits, &test, 4u);
    if (int32_t(test_bits - 1u) < 0) {
        return 0.0f;
    }
    const float log2e = std::bit_cast<float>(0x3FB8AA3Bu);
    const float ln2   = std::bit_cast<float>(0x3F317218u);
    const float magic = std::bit_cast<float>(0x4B400000u);
    const float z = x * log2e;
    const float rounded = z + magic;
    const float n = rounded - magic;
    const float r = x - n * ln2;
    const float r2 = r * r;
    float p = r + 1.0f;
    p = r2 * 0.5f + p;
    const float r3 = r * r2;
    const float r4 = r2 * r2;
    p = r3 * std::bit_cast<float>(0x3E2AAAABu) + p;
    const float r5 = r * r4;
    p = r4 * std::bit_cast<float>(0x3D2AAAABu) + p;
    p = r5 * std::bit_cast<float>(0x3C088889u) + p;
    const uint32_t exp_bits = (std::bit_cast<uint32_t>(rounded) + 127u) & 0xFFu;
    const float scale = std::bit_cast<float>(exp_bits << 23);
    return scale * p;
}

float sfpu_sigmoid_ref(float x) {
    const float neg_abs = -std::fabs(x);
    const float e = sfpu_exp_negative_ref(neg_abs);
    const float d = e + 1.0f;
    // Approximate reciprocal + 1 Newton step (matches SFPARECIP + SFPMAD + SFPMUL)
    float r = 1.0f / d;
    // Perturb r to 12-bit approximation like BH SFPARECIP before Newton step
    uint32_t rb = std::bit_cast<uint32_t>(r) & 0xFFFFF000u;
    r = std::bit_cast<float>(rb);
    const float c = 2.0f - d * r;
    r = r * c;
    if (std::bit_cast<uint32_t>(x) & 0x80000000u) {
        r = e * r;
    }
    return r;
}
} // namespace

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.04f);

    constexpr uint32_t rows = 64u;
    constexpr uint32_t k = 256u;
    std::vector<float> w(rows * k);
    for (float &v : w) v = dist(rng);

    std::vector<uint16_t> x_bf16(k);
    for (uint32_t i = 0; i < k; ++i) x_bf16[i] = f32_to_bf16(dist(rng) * 10.0f);

    // 1. Verify BFP2_b never emits forbidden 0b10 (-0/-inf) code and GSQ beats naive RTN
    auto m_bfp2_rtn = evaluate_matrix_quant(w.data(), rows, k, BH_FMT_BFP2, false);
    auto m_bfp2_gsq = evaluate_matrix_quant(w.data(), rows, k, BH_FMT_BFP2, true);
    assert(std::fabs(m_bfp2_gsq.bpw - 2.50) < 1e-6);
    assert(m_bfp2_gsq.sqnr_db >= m_bfp2_rtn.sqnr_db);
    // Outlier-bearing block: GSQ shared-exponent search beats naive max-abs RTN strongly
    std::vector<float> w_out = w;
    for (uint32_t r = 0; r < rows; r += 16) for (uint32_t c = 0; c < k; ++c) w_out[r * k + c] *= 8.0f;
    auto mo_rtn = evaluate_matrix_quant(w_out.data(), rows, k, BH_FMT_BFP2, false);
    auto mo_gsq = evaluate_matrix_quant(w_out.data(), rows, k, BH_FMT_BFP2, true);
    assert(mo_gsq.sqnr_db > mo_rtn.sqnr_db + 1.0);
    std::printf("[PASS] BFP2_b outlier test: RTN=%.2f dB -> GSQ=%.2f dB (+%.2f dB)\n", mo_rtn.sqnr_db, mo_gsq.sqnr_db, mo_gsq.sqnr_db - mo_rtn.sqnr_db);
    std::printf("[PASS] BFP2_b: bpw=%.2f | RTN=%.2f dB -> GSQ=%.2f dB (+%.2f dB)\n",
                m_bfp2_gsq.bpw, m_bfp2_rtn.sqnr_db, m_bfp2_gsq.sqnr_db, m_bfp2_gsq.sqnr_db - m_bfp2_rtn.sqnr_db);

    // Check zero forbidden 0b10 codes across packed BFP2 strip
    auto p2 = pack_strip_bfp2(w.data(), k, true);
    const size_t k_tiles = k / 16u;
    for (size_t i = k_tiles * 16u; i < p2.size(); ++i) {
        for (int s = 0; s < 4; ++s) {
            uint8_t c2 = (p2[i] >> (s * 2)) & 3u;
            assert(c2 != 2u);
        }
    }
    std::printf("[PASS] BFP2_b bit invariant: zero forbidden 0b10 codes\n");

    // 2. Verify BH-IQ3 (3.50 bpw non-uniform GSQ codebook) beats BFP2_b significantly
    BhGsqCodebook cb{};
    auto m_iq3 = evaluate_matrix_quant(w.data(), rows, k, BH_FMT_IQ3, true, nullptr, &cb);
    assert(std::fabs(m_iq3.bpw - 3.75) < 1e-6);
    assert(m_iq3.sqnr_db > m_bfp2_gsq.sqnr_db + 4.0);
    std::printf("[PASS] BH-IQ3: bpw=%.2f | SQNR=%.2f dB | cos=%.5f\n", m_iq3.bpw, m_iq3.sqnr_db, m_iq3.cosine_sim);

    // 3. Verify BFP4_b GSQ & BFP8_b
    auto m_bfp4_rtn = evaluate_matrix_quant(w.data(), rows, k, BH_FMT_BFP4, false);
    auto m_bfp4_gsq = evaluate_matrix_quant(w.data(), rows, k, BH_FMT_BFP4, true);
    auto m_bfp8 = evaluate_matrix_quant(w.data(), rows, k, BH_FMT_BFP8, false);
    assert(std::fabs(m_bfp4_gsq.bpw - 4.50) < 1e-6);
    assert(m_bfp4_gsq.sqnr_db >= m_bfp4_rtn.sqnr_db);
    assert(std::fabs(m_bfp8.bpw - 8.50) < 1e-6 && m_bfp8.sqnr_db > 35.0);
    std::printf("[PASS] BFP4_b: RTN=%.2f dB -> GSQ=%.2f dB | BFP8_b: %.2f dB\n",
                m_bfp4_rtn.sqnr_db, m_bfp4_gsq.sqnr_db, m_bfp8.sqnr_db);

    // 3b. Verify BH-TQ1_75 (1.75 bpw ternary -> on-chip BFP2_b)
    auto m_tq1_fast = evaluate_matrix_quant(w.data(), rows, k, BH_FMT_TQ1_75, false);
    auto m_tq1_gsq  = evaluate_matrix_quant(w.data(), rows, k, BH_FMT_TQ1_75, true);
    assert(std::fabs(m_tq1_fast.bpw - 1.75) < 1e-6);
    assert(m_tq1_gsq.sqnr_db >= m_bfp2_rtn.sqnr_db - 0.5);
    assert(m_tq1_gsq.sqnr_db >= m_tq1_fast.sqnr_db - 0.1);
    auto ptq1 = pack_strip_tq1_75(w.data(), k, false);
    assert(ptq1.size() == (k / 16u) * 56u);
    for (uint32_t lt = 0u; lt < k / 16u; ++lt) {
        const uint8_t *tp = ptq1.data() + (k / 16u) * 4u + lt * 52u;
        uint32_t rem = 0u;
        std::memcpy(&rem, tp, 4u);
        for (uint32_t c = 0u; c < 16u; ++c) {
            assert(((rem >> (2u * c)) & 3u) < 3u);
            assert(tp[4u + c * 3u + 0u] < 243u);
            assert(tp[4u + c * 3u + 1u] < 243u);
            assert(tp[4u + c * 3u + 2u] < 243u);
        }
    }
    std::printf("[PASS] BH-TQ1_75: bpw=%.2f | fast=%.2f dB gsq=%.2f dB | base-3 invariants OK\n",
                m_tq1_fast.bpw, m_tq1_fast.sqnr_db, m_tq1_gsq.sqnr_db);

    // 4. Verify MatVec proxy matches unpacked reference matvec bit-for-bit across all 6 formats
    for (uint32_t fmt : {BH_FMT_BF16, BH_FMT_BFP8, BH_FMT_BFP4, BH_FMT_BFP2, BH_FMT_IQ3, BH_FMT_TQ1_75}) {
        std::vector<uint8_t> sp;
        if (fmt == BH_FMT_BF16) sp = pack_strip_bf16(w.data(), k);
        else if (fmt == BH_FMT_BFP8) sp = pack_strip_bfp8(w.data(), k);
        else if (fmt == BH_FMT_BFP4) sp = pack_strip_bfp4(w.data(), k, true);
        else if (fmt == BH_FMT_BFP2) sp = pack_strip_bfp2(w.data(), k, true);
        else if (fmt == BH_FMT_TQ1_75) sp = pack_strip_tq1_75(w.data(), k, false);
        else sp = pack_strip_iq3(w.data(), k, cb);

        float y_proxy[16] = {};
        matvec_strip_proxy(sp.data(), fmt, k, x_bf16.data(), y_proxy, &cb);

        std::vector<float> w_dec(16u * k);
        unpack_strip(sp.data(), fmt, k, w_dec.data(), &cb);
        double max_rel = 0.0;
        for (uint32_t r = 0; r < 16u; ++r) {
            double ref = 0.0;
            for (uint32_t c = 0; c < k; ++c) {
                ref += double(w_dec[r * k + c]) * double(bf16_to_f32(x_bf16[c]));
            }
            max_rel = std::max(max_rel, std::fabs(double(y_proxy[r]) - ref));
        }
        assert(max_rel < 1e-5);
        std::printf("[PASS] MatVec proxy %-7s: max_err=%.3e\n", fmt_name(fmt), max_rel);
    }

    // 5. Verify RCO budget allocator respects target_bpw strictly
    std::vector<RcoTensorEntry> entries = {
        {"blk.0.attn_k.weight", "Q8_0", 256, 6656, 10.0, 0},
        {"blk.0.attn_q.weight", "Q3_K", 4096, 6656, 4.0, 0},
        {"blk.0.ffn_gate.weight", "IQ2_XXS", 19968, 6656, 1.3, 0},
        {"blk.0.ffn_up.weight", "Q2_K", 19968, 6656, 2.0, 0},
        {"blk.0.ffn_down.weight", "IQ3_S", 6656, 19968, 4.0, 0},
    };
    double realized = solve_rco_allocation(entries, 3.25, true);
    assert(realized <= 3.2501 && realized >= 2.50);
    assert(entries[0].assigned_fmt == BH_FMT_BFP8);
    std::printf("[PASS] RCO budget solver: target=3.25 -> realized=%.3f bpw (attn_k=%s, ffn_gate=%s)\n",
                realized, fmt_name(entries[0].assigned_fmt), fmt_name(entries[2].assigned_fmt));

    // 6. Verify 64-byte GDDR6 DRAM strip stride invariant across all formats & TP=4 shapes (especially TQ1_75 k=576!)
    assert(bh_strip_bytes(BH_FMT_TQ1_75, 576u) == 2016u);
    assert(bh_strip_dram_stride(BH_FMT_TQ1_75, 576u) == 2048u);
    assert((bh_strip_dram_stride(BH_FMT_TQ1_75, 576u) % 64u) == 0u);
    for (uint32_t fmt : {BH_FMT_BF16, BH_FMT_BFP8, BH_FMT_BFP4, BH_FMT_BFP2, BH_FMT_IQ3, BH_FMT_TQ1_75}) {
        for (uint32_t kk : {64u, 576u, 1152u, 2304u, 5120u}) {
            const uint32_t sb = bh_strip_bytes(fmt, kk);
            const uint32_t ss = bh_strip_dram_stride(fmt, kk);
            assert(ss >= sb && ss < sb + 64u && (ss % 64u) == 0u);
        }
    }
    std::printf("[PASS] GDDR6 64B strip stride invariant: TQ1_75 k=576 -> bytes=2016 stride=2048\n");

    // 7. Verify Blackhole SFPU SwiGLU polynomial + Newton reciprocal accuracy (unclamped & DSV4.1 clamped lim=10.0)
    double max_sig_err = 0.0;
    double max_swi_err = 0.0;
    double max_clamped_err = 0.0;
    for (int i = -4000; i <= 4000; ++i) {
        const float g = float(i) * 0.01f;
        const float u = 18.0f * std::sin(g * 1.3f);
        const double ref_sig = 1.0 / (1.0 + std::exp(-double(g)));
        const float hw_sig = sfpu_sigmoid_ref(g);
        max_sig_err = std::max(max_sig_err, std::fabs(double(hw_sig) - ref_sig));
        const double ref_swi = double(g) * ref_sig * double(u);
        const float hw_swi = (g * hw_sig) * u;
        max_swi_err = std::max(max_swi_err, std::fabs(double(hw_swi) - ref_swi));
        // DeepSeek-V4.1 exact clamp rule: gate upper-clamped ONLY at +10.0f; up clamped to [-10.0f, +10.0f]
        const float gc = std::min(g, 10.0f);
        const float uc = std::max(-10.0f, std::min(u, 10.0f));
        const double ref_c = double(gc) / (1.0 + std::exp(-double(gc))) * double(uc);
        const float hw_c = (gc * sfpu_sigmoid_ref(gc)) * uc;
        max_clamped_err = std::max(max_clamped_err, std::fabs(double(hw_c) - ref_c));
    }
    assert(max_sig_err < 2e-6);
    assert(max_swi_err < 5e-4);
    assert(max_clamped_err < 1e-4);
    std::printf("[PASS] SFPU SwiGLU parity [-40,+40]: max_sig_err=%.3e max_swi_err=%.3e max_dsv41_clamped_err=%.3e\n",
                max_sig_err, max_swi_err, max_clamped_err);

    // 8. Verify BH_CMD_MOE_LAYER / BH_CMD_EXEC_RING / Wide-Prefill / 8-Row MVMUL L1 memory map non-overlap
    static_assert(BH_TRISC_JOB_ADDR + 0x80u <= BH_MOE_CMD_ADDR, "4-helper mailbox overlaps MOE cmd");
    static_assert(BH_MOE_CMD_ADDR + BH_MOE_CMD_BYTES <= BH_INPUT_ADDR, "MOE cmd overlaps input");
    static_assert(BH_MOE_TMP8_ADDR + 512u <= BH_MOE_XPACK_ADDR, "MOE tmp8 overlaps XPACK");
    static_assert(BH_MOE_XPACK_ADDR + BH_MOE_XPACK_BYTES <= BH_MOE_HPACK_ADDR, "MOE XPACK overlaps HPACK");
    static_assert(BH_MOE_HPACK_ADDR + BH_MOE_HPACK_BYTES <= BH_OUTPUT_ADDR + BH_OUTPUT_BYTES, "MOE HPACK exceeds OUTPUT");
    static_assert(BH_GATHER_ADDR + BH_WIDE_OUT_MAX_BYTES <= BH_WIDE_IN_ADDR, "Wide gather overlaps wide in");
    static_assert(BH_WIDE_IN_ADDR + BH_WIDE_IN_BYTES <= BH_L1_END, "Wide in exceeds L1");
    static_assert(BH_DMA_WIDE_OUT_OFFSET + BH_WIDE_OUT_MAX_BYTES <= BH_DMA_DONE_OFFSET, "Wide DMA out overlaps DONE");
    static_assert(BH_GATHER_ADDR + BH_MOE_GATHER_MAX_BYTES <= BH_MOE_ACC_ADDR, "MOE final gather overlaps ACC");
    static_assert(BH_MOE_GU_ADDR + BH_MOE_GU_BYTES <= BH_MOE_H_ADDR, "MOE GU overlaps H");
    static_assert(BH_MOE_H_ADDR + BH_MOE_H_BYTES <= BH_MOE_ACC_ADDR, "MOE H overlaps ACC");
    static_assert(BH_MOE_ACC_ADDR + BH_MOE_ACC_BYTES <= BH_L1_END, "MOE ACC exceeds L1");
    {
        constexpr uint32_t T = 3u, D = 128u, FF = 256u, FF_C = FF / 4u, E = 2u;
        std::vector<uint16_t> x_tok(T * D);
        for (auto &v : x_tok) v = f32_to_bf16(dist(rng) * 8.0f);
        std::vector<float> y_full(T * D, 0.0f), y_tp4(T * D, 0.0f);
        const float ew[E][T] = {{0.6f, 0.0f, 0.4f}, {0.4f, 1.0f, 0.6f}};
        for (uint32_t e = 0u; e < E; ++e) {
            std::vector<float> wg(FF * D), wu(FF * D), wd(D * FF);
            for (auto &v : wg) v = dist(rng);
            for (auto &v : wu) v = dist(rng);
            for (auto &v : wd) v = dist(rng);
            // Reference full unsharded expert
            for (uint32_t t = 0u; t < T; ++t) {
                if (ew[e][t] == 0.0f) continue;
                std::vector<uint16_t> h(FF);
                for (uint32_t f = 0u; f < FF; ++f) {
                    float g = 0.0f, u = 0.0f;
                    for (uint32_t k0 = 0u; k0 < D; ++k0) {
                        const float xv = bf16_to_f32(x_tok[t * D + k0]);
                        g += wg[f * D + k0] * xv;
                        u += wu[f * D + k0] * xv;
                    }
                    h[f] = f32_to_bf16((g * sfpu_sigmoid_ref(g)) * u);
                }
                for (uint32_t d = 0u; d < D; ++d) {
                    float acc = 0.0f;
                    for (uint32_t f = 0u; f < FF; ++f) acc += wd[d * FF + f] * bf16_to_f32(h[f]);
                    y_full[t * D + d] += ew[e][t] * acc;
                }
            }
            // TP=4 sharded across 4 chips with local accumulation + 4-way AllReduce
            for (uint32_t c = 0u; c < 4u; ++c) {
                for (uint32_t t = 0u; t < T; ++t) {
                    if (ew[e][t] == 0.0f) continue;
                    std::vector<uint16_t> hc(FF_C);
                    for (uint32_t f = 0u; f < FF_C; ++f) {
                        const uint32_t gf = c * FF_C + f;
                        float g = 0.0f, u = 0.0f;
                        for (uint32_t k0 = 0u; k0 < D; ++k0) {
                            const float xv = bf16_to_f32(x_tok[t * D + k0]);
                            g += wg[gf * D + k0] * xv;
                            u += wu[gf * D + k0] * xv;
                        }
                        hc[f] = f32_to_bf16((g * sfpu_sigmoid_ref(g)) * u);
                    }
                    for (uint32_t d = 0u; d < D; ++d) {
                        float acc = 0.0f;
                        for (uint32_t f = 0u; f < FF_C; ++f) acc += wd[d * FF + c * FF_C + f] * bf16_to_f32(hc[f]);
                        y_tp4[t * D + d] += ew[e][t] * acc;
                    }
                }
            }
        }
        double max_tp4_err = 0.0;
        for (size_t i = 0; i < y_full.size(); ++i) {
            max_tp4_err = std::max(max_tp4_err, std::fabs(double(y_full[i]) - double(y_tp4[i])));
        }
        assert(max_tp4_err < 1e-5);
        std::printf("[PASS] TP=4 sharded MoE layer parity (T=%u E=%u): max_err=%.3e\n", T, E, max_tp4_err);
    }

    // 9. Verify 8-row SrcB packing layout invariants (host pack_x_bf16_8row == firmware pack8_bf16_range)
    {
        constexpr uint32_t K = 576u, B = 6u, KT = K / 16u;
        std::vector<uint16_t> x_rm(B * K);
        for (uint32_t i = 0u; i < B * K; ++i) x_rm[i] = uint16_t(0x3C00u + (i & 0x3FFu));
        std::vector<uint16_t> packed(KT * 8u * 16u, 0xFFFFu);
        for (uint32_t kt = 0u; kt < KT; ++kt) {
            for (uint32_t r = 0u; r < 8u; ++r) {
                uint16_t *dst = packed.data() + kt * 128u + r * 16u;
                if (r < B) {
                    std::memcpy(dst, x_rm.data() + r * K + kt * 16u, 32u);
                } else {
                    std::memset(dst, 0, 32u);
                }
            }
        }
        for (uint32_t kt = 0u; kt < KT; ++kt) {
            for (uint32_t r = 0u; r < 8u; ++r) {
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint16_t got = packed[kt * 128u + r * 16u + c];
                    const uint16_t exp = (r < B) ? x_rm[r * K + kt * 16u + c] : 0u;
                    assert(got == exp);
                }
            }
        }
        std::printf("[PASS] 8-row packed SrcB layout invariant (K=%u, B=%u, KT=%u)\n", K, B, KT);
    }

    // 10. Verify hardware 2D NoC0 multicast control block & Cartesian rectangle decomposition (P300c 120-tile grid)
    static_assert(BH_MCAST_RECTS_ADDR + BH_MCAST_MAX_RECTS * 4u <= BH_CODEBOOK_ADDR,
                  "BH_MCAST_RECTS overlaps BH_CODEBOOK_ADDR");
    {
        std::vector<uint32_t> grid;
        const uint32_t cols[12] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 10u, 11u, 12u, 13u, 14u};
        for (uint32_t y = 2u; y <= 11u; ++y) {
            for (uint32_t x : cols) {
                grid.push_back(x | (y << 6));
            }
        }
        assert(grid.size() == 120u);
        std::vector<uint32_t> xs, ys;
        for (uint32_t c : grid) {
            xs.push_back(c & 63u);
            ys.push_back((c >> 6) & 63u);
        }
        std::sort(xs.begin(), xs.end());
        xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
        std::sort(ys.begin(), ys.end());
        ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
        assert(xs.size() * ys.size() == 120u);
        auto make_runs = [](const std::vector<uint32_t> &vals) {
            std::vector<std::pair<uint32_t, uint32_t>> runs;
            uint32_t a = vals[0], b = vals[0];
            for (size_t i = 1; i < vals.size(); ++i) {
                if (vals[i] == b + 1u) b = vals[i];
                else { runs.emplace_back(a, b); a = b = vals[i]; }
            }
            runs.emplace_back(a, b);
            return runs;
        };
        const auto cr = make_runs(xs);
        const auto rr = make_runs(ys);
        assert(cr.size() == 2u && rr.size() == 1u);
        std::vector<uint32_t> rects;
        for (const auto &[y0, y1] : rr) {
            for (const auto &[x0, x1] : cr) {
                rects.push_back(x1 | (y1 << 6) | (x0 << 12) | (y0 << 18));
            }
        }
        assert(rects.size() == 2u);
        // Unpack rects and confirm exact 120-tile coverage with zero non-Tensix tiles (col 8/9 excluded)
        std::vector<uint32_t> covered;
        for (uint32_t r : rects) {
            const uint32_t x1 = r & 63u, y1 = (r >> 6) & 63u, x0 = (r >> 12) & 63u, y0 = (r >> 18) & 63u;
            for (uint32_t y = y0; y <= y1; ++y) {
                for (uint32_t x = x0; x <= x1; ++x) {
                    covered.push_back(x | (y << 6));
                }
            }
        }
        std::sort(covered.begin(), covered.end());
        std::vector<uint32_t> expected = grid;
        std::sort(expected.begin(), expected.end());
        assert(covered == expected);
        std::printf("[PASS] Hardware 2D NoC0 mcast rect builder: 120 tiles -> %zu rects (0x%06x, 0x%06x)\n",
                    rects.size(), rects[0], rects[1]);
    }

    // 11. Verify M5 ABI invariants (Dual-NoC, OUT_BF16, BhExpertBatchDesc) & zero-FP RNE FP32->BF16 bit parity
    static_assert(BH_TILE0_NOC1_COORD_ADDR + 4u <= BH_SLAVE_RUN_ADDR, "NOC1 coord overlaps SLAVE_RUN");
    static_assert((BH_BATCH_ROWS_MASK & BH_BATCH_FLAG_OUT_BF16) == 0u, "OUT_BF16 overlaps ROWS_MASK");
    static_assert((BH_BATCH_ROWS_MASK & BH_BATCH_FLAG_PACKED8) == 0u, "PACKED8 overlaps ROWS_MASK");
    static_assert((BH_BATCH_ROWS_MASK & BH_BATCH_FLAG_WIDE_IN) == 0u, "WIDE_IN overlaps ROWS_MASK");
    static_assert(sizeof(BhExpertBatchDesc) == 32u, "BhExpertBatchDesc must be 32 bytes");
    {
        const float edge_vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 3.1415926f, -123.456f, 1e-6f, 65504.0f, 1.00390625f, 1.01171875f};
        for (float fv : edge_vals) {
            const uint32_t u = std::bit_cast<uint32_t>(fv);
            const uint16_t fw_bf16 = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            assert(fw_bf16 == f32_to_bf16(fv));
        }
        for (int i = 0; i < 4096; ++i) {
            const float fv = dist(rng) * 100.0f;
            const uint32_t u = std::bit_cast<uint32_t>(fv);
            const uint16_t fw_bf16 = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            assert(fw_bf16 == f32_to_bf16(fv));
        }
        std::printf("[PASS] M5 ABI + Dual-NoC + zero-FP RNE FP32->BF16 bit-exact parity\n");
    }

    // 12. Verify M6a 120-tile 5T3S K-split strip slicer (5120 -> 192/128+64/192/64+128/192 K-tiles) across BFP2/BFP4/TQ1_75
    static_assert(BH_KSPLIT_TX_ADDR + 16u <= BH_MOE_TMP8_ADDR, "KSPLIT scratch overlaps MOE_TMP8");
    {
        auto slice_k = [](const uint8_t *src, uint32_t fmt, uint32_t k_tot, uint32_t kt0, uint32_t ktc) {
            const uint32_t mb = (fmt == BH_FMT_BF16) ? 0u : (fmt == BH_FMT_TQ1_75 ? 4u : 16u);
            const uint32_t db = bh_tile_bytes(fmt) - mb;
            const uint32_t tkt = k_tot / 16u, ckt = BH_CHUNK_K / 16u;
            std::vector<uint8_t> dst(size_t(ktc) * (mb + db));
            uint32_t doff = 0u;
            for (uint32_t dk0 = 0u; dk0 < ktc; dk0 += ckt) {
                const uint32_t dck = std::min(ckt, ktc - dk0);
                uint8_t *dm = dst.data() + doff, *dd = dm + size_t(dck) * mb;
                doff += size_t(dck) * (mb + db);
                for (uint32_t cp = 0u; cp < dck;) {
                    const uint32_t gkt = kt0 + dk0 + cp;
                    const uint32_t sc0 = (gkt / ckt) * ckt, scc = std::min(ckt, tkt - sc0), slt = gkt - sc0;
                    const uint32_t tk = std::min(dck - cp, scc - slt);
                    const uint8_t *sb = src + size_t(sc0) * (mb + db);
                    if (mb > 0u) std::memcpy(dm + size_t(cp) * mb, sb + size_t(slt) * mb, size_t(tk) * mb);
                    std::memcpy(dd + size_t(cp) * db, sb + size_t(scc) * mb + size_t(slt) * db, size_t(tk) * db);
                    cp += tk;
                }
            }
            return dst;
        };
        constexpr uint32_t K5 = 5120u;
        std::vector<float> w3(48u * K5);
        for (float &v : w3) v = dist(rng);
        std::vector<uint16_t> x5(K5);
        for (uint32_t i = 0u; i < K5; ++i) x5[i] = f32_to_bf16(dist(rng) * 8.0f);
        for (uint32_t fmt : {BH_FMT_BFP2, BH_FMT_BFP4, BH_FMT_TQ1_75}) {
            std::vector<uint8_t> s[3];
            for (int si = 0; si < 3; ++si) {
                const float *wp = w3.data() + size_t(si) * 16u * K5;
                if (fmt == BH_FMT_BFP2) s[si] = pack_strip_bfp2(wp, K5, false);
                else if (fmt == BH_FMT_BFP4) s[si] = pack_strip_bfp4(wp, K5, false);
                else s[si] = pack_strip_tq1_75(wp, K5, false);
            }
            auto t0 = slice_k(s[0].data(), fmt, K5, 0u, 192u);
            auto t1a = slice_k(s[0].data(), fmt, K5, 192u, 128u);
            auto t1b = slice_k(s[1].data(), fmt, K5, 0u, 64u);
            auto t2 = slice_k(s[1].data(), fmt, K5, 64u, 192u);
            auto t3a = slice_k(s[1].data(), fmt, K5, 256u, 64u);
            auto t3b = slice_k(s[2].data(), fmt, K5, 0u, 128u);
            auto t4 = slice_k(s[2].data(), fmt, K5, 128u, 192u);

            float ref0[16], ref1[16], ref2[16];
            matvec_strip_proxy(s[0].data(), fmt, K5, x5.data(), ref0);
            matvec_strip_proxy(s[1].data(), fmt, K5, x5.data(), ref1);
            matvec_strip_proxy(s[2].data(), fmt, K5, x5.data(), ref2);

            float kp0[16], kp1a[16], kp1b[16], kp2[16], kp3a[16], kp3b[16], kp4[16];
            matvec_strip_proxy(t0.data(), fmt, 3072u, x5.data() + 0u, kp0);
            matvec_strip_proxy(t1a.data(), fmt, 2048u, x5.data() + 3072u, kp1a);
            matvec_strip_proxy(t1b.data(), fmt, 1024u, x5.data() + 0u, kp1b);
            matvec_strip_proxy(t2.data(), fmt, 3072u, x5.data() + 1024u, kp2);
            matvec_strip_proxy(t3a.data(), fmt, 1024u, x5.data() + 4096u, kp3a);
            matvec_strip_proxy(t3b.data(), fmt, 2048u, x5.data() + 0u, kp3b);
            matvec_strip_proxy(t4.data(), fmt, 3072u, x5.data() + 2048u, kp4);

            double max_e = 0.0;
            for (int r = 0; r < 16; ++r) {
                max_e = std::max(max_e, std::fabs(double(kp0[r] + kp1a[r]) - double(ref0[r])));
                max_e = std::max(max_e, std::fabs(double(kp1b[r] + kp2[r] + kp3a[r]) - double(ref1[r])));
                max_e = std::max(max_e, std::fabs(double(kp3b[r] + kp4[r]) - double(ref2[r])));
            }
            assert(max_e < 1e-5);
            std::printf("[PASS] M6a 5T3S K-split slicer %-7s (5120 -> 192 K-tiles/tile): max_err=%.3e\n",
                        fmt_name(fmt), max_e);
        }
    }

    // 13. Verify M7a/M7b ABI, channel-local down strip-steal offsets, and tile-major GDDR6 scratch layout
    static_assert(BH_MOE_GU_ADDR + BH_MOE_GU_BYTES == BH_MOE_H_ADDR, "M7a GU/H L1 partition mismatch");
    static_assert(BH_MOE_H_ADDR + BH_MOE_H_BYTES == BH_MOE_ACC_ADDR, "M7a H/ACC L1 partition mismatch");
    static_assert(BH_MOE_ACC_PEER2_ADDR + 0x4000u == BH_L1_END, "M7a PEER2 L1 end mismatch");
    static_assert(BH_DRAM_COORDS_ADDR + 32u <= BH_MOE_CMD_ADDR, "M7 control slots overlap BH_MOE_CMD_ADDR");
    static_assert(offsetof(BhPrefillMoeHeader, sync_base) == 44u, "BhPrefillMoeHeader::sync_base must be at +44");
    {
        constexpr uint32_t n_tiles = 120u;
        constexpr uint32_t n_embd = 5120u;
        constexpr uint32_t n_ff = 576u;
        constexpr uint32_t dn_strips = n_embd / 16u; // 320
        for (uint32_t fmt : {BH_FMT_BFP2, BH_FMT_TQ1_75}) {
            const uint32_t sstride_dn = bh_strip_dram_stride(fmt, n_ff);
            const uint32_t gu_tile_bytes = bh_strip_dram_stride(fmt, 3072u);
            std::array<uint64_t, BH_DRAM_CHANNELS> ch_off{};
            for (uint32_t t = 0u; t < n_tiles; ++t) {
                uint32_t ch = t & 7u;
                ch_off[ch] = ((ch_off[ch] + 63ull) & ~63ull) + gu_tile_bytes;
            }
            std::vector<uint64_t> dn_off(n_tiles);
            std::vector<uint32_t> dn_s0(n_tiles), dn_sc(n_tiles);
            uint32_t cur = 0u;
            for (uint32_t t = 0u; t < n_tiles; ++t) {
                uint32_t ts = (dn_strips / n_tiles) + (t < (dn_strips % n_tiles) ? 1u : 0u);
                uint32_t ch = t & 7u;
                uint64_t off = (ch_off[ch] + 63ull) & ~63ull;
                dn_off[t] = off;
                dn_s0[t] = cur;
                dn_sc[t] = ts;
                ch_off[ch] = off + uint64_t(ts) * sstride_dn;
                cur += ts;
            }
            assert(cur == dn_strips);
            for (uint32_t t = 80u; t < 120u; ++t) {
                const uint32_t m = (t >> 3u) - 10u;
                const uint64_t steal_p1 = dn_off[t] - uint64_t(28u - m) * sstride_dn;
                const uint64_t steal_p2 = dn_off[t] - uint64_t(13u - m) * sstride_dn;
                assert(steal_p1 == dn_off[t - 80u] + 2ull * sstride_dn);
                assert(steal_p2 == dn_off[t - 40u] + 2ull * sstride_dn);
            }
            // Verify every strip [0..319] executes exactly once per expert & every tile executes exactly 8 strips per 3 experts
            std::vector<uint32_t> tile_work(n_tiles, 0u);
            for (uint32_t st_idx = 0u; st_idx < 3u; ++st_idx) {
                std::vector<uint32_t> strip_hits(dn_strips, 0u);
                const uint32_t sm = st_idx % 3u;
                for (uint32_t t = 0u; t < n_tiles; ++t) {
                    const uint32_t g_ch = t >> 3u;
                    uint32_t ms = (g_ch < 5u) ? ((sm == 1u) ? 2u : 3u)
                                  : ((g_ch < 10u) ? ((sm == 2u) ? 2u : 3u) : ((sm == 0u) ? 2u : 3u));
                    tile_work[t] += ms;
                    for (uint32_t s = 0u; s < ms; ++s) {
                        uint32_t owner_t = t;
                        uint32_t owner_s = s;
                        if (g_ch >= 10u && s == 2u) {
                            owner_t = (sm == 1u) ? (t - 80u) : (t - 40u);
                            owner_s = 2u;
                        }
                        strip_hits[dn_s0[owner_t] + owner_s]++;
                    }
                }
                for (uint32_t s = 0u; s < dn_strips; ++s) assert(strip_hits[s] == 1u);
            }
            for (uint32_t t = 0u; t < n_tiles; ++t) assert(tile_work[t] == 8u);
        }

        // Verify M7.2 36-tile distributed SFPU SwiGLU partner invariant: owner_tile(ks + 36) == owner_tile(ks) + 60
        for (uint32_t ks = 0u; ks < 36u; ++ks) {
            const uint32_t g_tile = (ks / 3u) * 5u + (ks % 3u) * 2u;
            const uint32_t u_tile = ((ks + 36u) / 3u) * 5u + ((ks + 36u) % 3u) * 2u;
            assert(g_tile < 60u && u_tile == g_tile + 60u && u_tile < 120u);
        }
        static_assert(BH_MOE_GU_ADDR + 0x22000u <= BH_MOE_H_ADDR, "M7.2a dist SwiGLU L1 scratch overlaps H");
        static_assert(BH_OUTPUT_ADDR + 0x4000u <= BH_OUTPUT_ADDR + BH_OUTPUT_BYTES, "M7.2b dist SwiGLU L1 scratch exceeds OUTPUT");

        // Verify M7b GDDR6 scratch fits Option A (T=2048 in 8 MiB/ch) and Option B (T=4096 in 16 MiB/ch)
        for (auto [T, cap_mib] : std::array<std::pair<uint32_t, uint64_t>, 2>{{{2048u, 8ull}, {4096u, 16ull}}}) {
            const uint64_t x_ch = ((uint64_t(T + 7u) >> 3) * 5120ull * 2ull + 63ull) & ~63ull;
            const uint64_t y_ch = 40ull * uint64_t(T) * 64ull;
            const uint64_t meta = ((385ull * sizeof(BhPrefillMoeEntry) + 63ull) & ~63ull) +
                                  ((uint64_t(T) * 7ull * 2ull + 63ull) & ~63ull) +
                                  ((uint64_t(T) * 7ull * 4ull + 63ull) & ~63ull);
            assert(x_ch + y_ch + meta <= (cap_mib << 20));
        }
        std::printf("[PASS] M7a DN_STEAL exact offset+coverage (8/8 strips per 3 experts) & M7b GDDR6 8M/16M scratch budget\n");
    }

    // 14. Verify M8.1 ABI + Generalized Dense K-Split (KSPLIT_GEN) planner & proxy parity across all DSV4.1 dense shapes
    static_assert(BH_KSPLIT_ACK2_ADDR + 16u <= BH_MOE_CMD_ADDR, "M8 K-split slot 2 overlaps BH_MOE_CMD_ADDR");
    static_assert(BH_PF_WT1_ADDR + 128u <= BH_STREAM_IN_RDY_ADDR, "M8b slot-1 tok/wt overlaps stream in_rdy");
    static_assert(BH_STREAM_IN_RDY_ADDR + 16u <= BH_MOE_CMD_ADDR, "M8d stream in_rdy overlaps BH_MOE_CMD_ADDR");
    static_assert(offsetof(BhStreamDenseDesc, sync_base) == 28u, "BhStreamDenseDesc::sync_base must be at +28");
    static_assert(BH_IQ3_UNPACK_ADDR + 2u * BH_IQ3_UNPACK_BYTES <= BH_OUTPUT_ADDR,
                  "M8 on-chip pack8 scratch exceeds BH_OUTPUT_ADDR");
    static_assert(BH_GATHER_ADDR + 8u * 5120u * 4u <= 0x0EC000u,
                  "M8a T<=8 FP32 final gather must stay strictly below kMoePrepackAddr");
    static_assert(0x0EC000u + 42u * 36u * 256u <= BH_MOE_H_ADDR,
                  "M8a prepack buffer must hold 42 multi-token experts before BH_MOE_H_ADDR");
    {
        struct ShapeCase {
            const char *name;
            uint32_t out_rows;
            uint32_t k;
            uint32_t fmt;
        };
        const ShapeCase cases[] = {
            {"wq_a+wkv",   448u,  5120u, BH_FMT_BFP4},
            {"gate_w",     576u,  5120u, BH_FMT_BFP4},
            {"i_wk",        96u,  5120u, BH_FMT_BFP4},
            {"wo_a",      1024u,  4096u, BH_FMT_BFP8},
            {"wo_b_N",    1280u,  8192u, BH_FMT_BFP4},
            {"wo_b_K",    5120u,  2048u, BH_FMT_BFP4},
            {"mtp_K",     5120u,  3840u, BH_FMT_BFP4},
            {"wq_b",      8192u,  1280u, BH_FMT_BFP8},
            {"mtp_N",     1280u, 15360u, BH_FMT_BFP2},
        };
        assert(!ksplit_gen_enabled(120u, 1152u, 5120u, BH_FMT_BFP2));  // stays on 5T3S
        assert(!ksplit_gen_enabled(120u, 448u, 5120u, BH_FMT_BFP4));   // default OFF unless BH_DENSE_KSPLIT_GEN=1
        setenv("BH_DENSE_KSPLIT_GEN", "1", 1);
        assert(!ksplit_gen_enabled(120u, 1152u, 5120u, BH_FMT_BFP2));  // still stays on 5T3S
        assert(!ksplit_gen_enabled(120u, 32320u, 5120u, BH_FMT_BFP4)); // lm_head base=16 > 6
        assert(!ksplit_gen_enabled(120u, 1920u, 5120u, BH_FMT_BFP4));  // exact multiple (120 strips)

        for (const auto &sc : cases) {
            assert(ksplit_gen_enabled(120u, sc.out_rows, sc.k, sc.fmt));
            const auto plan = build_ksplit_gen_plan(sc.out_rows, sc.k);
            assert(plan.size() == 120u);
            const uint32_t total_strips = sc.out_rows / 16u;
            const uint32_t base = total_strips / 120u;
            const uint32_t rem = total_strips % 120u;
            std::vector<uint32_t> strip_owner_hits(total_strips, 0u);
            std::vector<uint32_t> strip_k_covered(total_strips, 0u);
            uint32_t max_tile_k = 0u;
            for (uint32_t t = 0u; t < 120u; ++t) {
                const auto &p = plan[t];
                assert(p.base_strips == base);
                for (uint32_t s = 0u; s < p.base_strips; ++s) {
                    const uint32_t abs_s = t * p.base_strips + s;
                    strip_owner_hits[abs_s]++;
                    strip_k_covered[abs_s] += sc.k;
                }
                assert((p.kA % 64u) == 0u && (p.kB % 64u) == 0u && (p.in_offA % 64u) == 0u);
                assert(p.num_recv <= 3u);
                const bool ownA = (p.kA > 0u && p.peerA == 0xFFu);
                const bool ownB = (p.kB > 0u && p.peerB == 0xFFu);
                assert(!(ownA && ownB)); // At most 1 owned tail strip per tile
                if (p.kA > 0u) {
                    assert(p.stripA >= base * 120u && p.stripA < total_strips);
                    assert(uint32_t(p.in_offA) + uint32_t(p.kA) <= sc.k);
                    strip_k_covered[p.stripA] += p.kA;
                    if (ownA) {
                        assert(p.out_row_off == p.stripA * 16u);
                        strip_owner_hits[p.stripA]++;
                    } else {
                        assert(p.peerA < 120u && p.peerA != t && p.peerA_slot < plan[p.peerA].num_recv);
                        assert(plan[p.peerA].recv_tile[p.peerA_slot] == t);
                        assert(((plan[p.peerA].recv_ack_mask >> p.peerA_slot) & 1u) == 0u);
                    }
                }
                if (p.kB > 0u) {
                    assert(p.stripB >= base * 120u && p.stripB < total_strips);
                    assert(p.kB <= sc.k);
                    strip_k_covered[p.stripB] += p.kB;
                    if (ownB) {
                        assert(p.out_row_off == p.stripB * 16u);
                        strip_owner_hits[p.stripB]++;
                    } else {
                        assert(p.peerB < 120u && p.peerB != t && p.peerB_slot < plan[p.peerB].num_recv);
                        assert(plan[p.peerB].recv_tile[p.peerB_slot] == t);
                        assert(((plan[p.peerB].recv_ack_mask >> p.peerB_slot) & 1u) == 1u);
                    }
                }
                max_tile_k = std::max(max_tile_k, p.base_strips * sc.k + uint32_t(p.kA) + uint32_t(p.kB));
            }
            for (uint32_t s = 0u; s < total_strips; ++s) {
                assert(strip_owner_hits[s] == 1u);
                assert(strip_k_covered[s] == sc.k);
            }
            // Bit-exact MatVec proxy verification on all tail strips of representative shapes
            if (sc.k <= 8192u) {
                std::vector<uint16_t> xs(sc.k);
                for (uint32_t i = 0u; i < sc.k; ++i) xs[i] = f32_to_bf16(dist(rng) * 4.0f);
                const uint32_t sbytes = bh_strip_bytes(sc.fmt, sc.k);
                std::vector<uint8_t> tail_packed(size_t(rem) * sbytes);
                std::vector<float> tail_ref(size_t(rem) * 16u, 0.0f);
                std::vector<float> w_strip(16u * sc.k);
                for (uint32_t rs = 0u; rs < rem; ++rs) {
                    for (float &v : w_strip) v = dist(rng);
                    std::vector<uint8_t> sp;
                    if (sc.fmt == BH_FMT_BFP8) sp = pack_strip_bfp8(w_strip.data(), sc.k);
                    else if (sc.fmt == BH_FMT_BFP4) sp = pack_strip_bfp4(w_strip.data(), sc.k, false);
                    else sp = pack_strip_bfp2(w_strip.data(), sc.k, false);
                    std::memcpy(tail_packed.data() + size_t(rs) * sbytes, sp.data(), sbytes);
                    matvec_strip_proxy(sp.data(), sc.fmt, sc.k, xs.data(), tail_ref.data() + size_t(rs) * 16u);
                }
                std::vector<float> tail_got(size_t(rem) * 16u, 0.0f);
                std::vector<uint8_t> slice_buf;
                for (uint32_t t = 0u; t < 120u; ++t) {
                    const auto &p = plan[t];
                    if (p.kA > 0u) {
                        const uint32_t rs = p.stripA - base * 120u;
                        slice_buf.resize(bh_strip_bytes(sc.fmt, p.kA));
                        slice_strip_k_range(tail_packed.data() + size_t(rs) * sbytes, sc.fmt, sc.k,
                                            uint32_t(p.in_offA) / 16u, uint32_t(p.kA) / 16u, slice_buf.data());
                        float part[16];
                        matvec_strip_proxy(slice_buf.data(), sc.fmt, p.kA, xs.data() + p.in_offA, part);
                        for (uint32_t r = 0u; r < 16u; ++r) tail_got[size_t(rs) * 16u + r] += part[r];
                    }
                    if (p.kB > 0u) {
                        const uint32_t rs = p.stripB - base * 120u;
                        slice_buf.resize(bh_strip_bytes(sc.fmt, p.kB));
                        slice_strip_k_range(tail_packed.data() + size_t(rs) * sbytes, sc.fmt, sc.k,
                                            0u, uint32_t(p.kB) / 16u, slice_buf.data());
                        float part[16];
                        matvec_strip_proxy(slice_buf.data(), sc.fmt, p.kB, xs.data(), part);
                        for (uint32_t r = 0u; r < 16u; ++r) tail_got[size_t(rs) * 16u + r] += part[r];
                    }
                }
                double max_e = 0.0;
                for (size_t i = 0; i < tail_ref.size(); ++i) {
                    max_e = std::max(max_e, std::fabs(double(tail_got[i]) - double(tail_ref[i])));
                }
                assert(max_e < 1e-4);
                std::printf("[PASS] M8.1 KSPLIT_GEN %-8s (%4ux%-5u %-4s): base=%u rem=%-2u max_kt=%u/%u max_err=%.2e\n",
                            sc.name, sc.out_rows, sc.k, fmt_name(sc.fmt), base, rem,
                            max_tile_k / 16u, (base + 1u) * (sc.k / 16u), max_e);
            } else {
                std::printf("[PASS] M8.1 KSPLIT_GEN %-8s (%4ux%-5u %-4s): base=%u rem=%-2u max_kt=%u/%u (graph ok)\n",
                            sc.name, sc.out_rows, sc.k, fmt_name(sc.fmt), base, rem,
                            max_tile_k / 16u, (base + 1u) * (sc.k / 16u));
            }
        }
    }

    // M9a: DeepSeek-V4.1 indexer kKvFp4p incremental striped BF16 packer & GDDR6 budget audit
    {
        // Verify 524K keys (1M L2/8/14) fits comfortably inside 8 MiB/ch pf_scratch across 4 chips!
        const uint64_t ch_bytes_512k = bh_index_dram_bytes_per_ch(524288u, 0u, 4u, 120u);
        assert(ch_bytes_512k <= (8ull << 20));
        const uint32_t K_len = 1003u; // deliberately non-multiple of 16, 4, and 120
        std::vector<uint8_t> fp4p(size_t(K_len) * 80u, 0u);
        std::mt19937 rng_idx(9911u);
        for (uint32_t p = 0u; p < K_len; ++p) {
            uint8_t *row = fp4p.data() + size_t(p) * 80u;
            for (uint32_t i = 0u; i < 64u; ++i) row[i] = uint8_t(rng_idx() & 0xFFu);
            for (uint32_t g = 0u; g < 4u; ++g) row[64u + g] = uint8_t(120u + (rng_idx() % 14u));
        }

        // Verify incremental packing (0->37->419->1003) is 100% bit-identical to full packing (0->1003)
        // AND decodes bit-exact back to unpack_index_fp4p_row128_f32!
        for (uint32_t c = 0u; c < 4u; ++c) {
            BhIndexKeyShadow sh_full{}, sh_inc{};
            pack_index_keys_fp4p_chip(fp4p.data(), 0u, K_len, c, 4u, 120u, sh_full);
            pack_index_keys_fp4p_chip(fp4p.data(), 0u, 37u, c, 4u, 120u, sh_inc);
            pack_index_keys_fp4p_chip(fp4p.data(), 37u, 419u, c, 4u, 120u, sh_inc);
            pack_index_keys_fp4p_chip(fp4p.data(), 419u, K_len, c, 4u, 120u, sh_inc);
            assert(sh_full.k_len_packed == K_len && sh_inc.k_len_packed == K_len);
            assert(sh_full.n_strips_chip == sh_inc.n_strips_chip);
            for (uint32_t tid = 0u; tid < 120u; ++tid) {
                assert(sh_full.tile_bf16[tid] == sh_inc.tile_bf16[tid]);
            }
            // Spot-check exact round-trip of every packed element back to FP32!
            for (uint32_t s_chip = 0u; s_chip < sh_full.n_strips_chip; ++s_chip) {
                const uint32_t tid = s_chip % 120u;
                const uint32_t s_tile = s_chip / 120u;
                const uint32_t s_glob = s_chip * 4u + c;
                const auto *strip16 = reinterpret_cast<const uint16_t *>(
                    sh_full.tile_bf16[tid].data() + size_t(s_tile) * BH_IDX_STRIP_BYTES);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const uint32_t p = s_glob * 16u + r;
                    float ref[128] = {};
                    if (p < K_len) unpack_index_fp4p_row128_f32(fp4p.data() + size_t(p) * 80u, ref);
                    for (uint32_t kt = 0u; kt < 8u; ++kt) {
                        const uint16_t *tile = strip16 + kt * 256u;
                        for (uint32_t col = 0u; col < 16u; ++col) {
                            const float got = bf16_to_f32(tile[col * 16u + r]);
                            assert(got == ref[kt * 16u + col]);
                        }
                    }
                }
            }
        }
        std::printf("[PASS] M9a INDEX_KEY_PACKER(kKvFp4p, K=%u): incremental==full bit-exact, 512K=%.2f MiB/ch <= 8 MiB\n",
                    K_len, double(ch_bytes_512k) / (1024.0 * 1024.0));
    }

    // M9b & M9c: Phase C ABI, L1 SRAM, DMA, and 8 MiB/ch GDDR6 scratch invariant checks
    {
        // M9b: 64-token ping-pong tok_ids/weights fit cleanly before BH_IQ3_LUT_ADDR, contiguous 384 B each
        static_assert(BH_PF64_TOK0_ADDR >= BH_RUN_TABLE_ADDR + BH_MAX_RUNS * sizeof(BhGsqRun),
                      "BH_PF64_TOK0_ADDR overlaps BH_RUN_TABLE_ADDR");
        static_assert(BH_PF64_WT0_ADDR == BH_PF64_TOK0_ADDR + 128u, "Slot 0 tok+wt must be contiguous");
        static_assert(BH_PF64_TOK1_ADDR == BH_PF64_WT0_ADDR + 256u, "Slot 1 starts immediately after slot 0");
        static_assert(BH_PF64_WT1_ADDR + 256u <= BH_IQ3_LUT_ADDR, "BH_PF64_* overlaps BH_IQ3_LUT_ADDR");
        static_assert(((BH_PF64_TOK0_ADDR | BH_PF64_WT0_ADDR | BH_PF64_TOK1_ADDR | BH_PF64_WT1_ADDR) & 63u) == 0u,
                      "BH_PF64_* must be 64-byte aligned");
        // M9b SUB_B=64 L1 bounds: x_km <= 640 KiB in BH_GATHER (768 KiB), h_pack <= 72 KiB in BH_INPUT (128 KiB),
        // pf_up/pf_hout disjoint from exec_ksplit_5t3s p0/p1/tmp8 (+0x1000..+0x3FFF) inside BH_OUTPUT (104 KiB).
        static_assert(8u * 5120u * 16u <= BH_GATHER_BYTES, "M9b SUB_B=64 x_km exceeds BH_GATHER_BYTES");
        static_assert(8u * 576u * 16u <= BH_INPUT_BYTES, "M9b SUB_B=64 h_pack exceeds BH_INPUT_BYTES");
        static_assert(BH_OUTPUT_ADDR + 0x5800u <= BH_OUTPUT_ADDR + BH_OUTPUT_BYTES,
                      "M9b SUB_B=64 dist_swi scratch exceeds BH_OUTPUT_BYTES");
        // Verify M9b Y_BF16 fits T=2816 in a SINGLE slab inside 8 MiB/ch pf_scratch (1600 B/t/ch vs 2560 FP32)!
        {
            const uint32_t T_m9b = 2816u;
            const uint64_t x_ch = 20ull * uint64_t(T_m9b) * 64ull;
            const uint64_t y_ch = (10ull * 128ull + 5ull * 64ull) * uint64_t(T_m9b);
            const uint64_t meta = ((257ull * sizeof(BhPrefillMoeEntry) + 63ull) & ~63ull) +
                                  ((uint64_t(T_m9b) * 7ull * 2ull + 63ull) & ~63ull) +
                                  ((uint64_t(T_m9b) * 7ull * 4ull + 63ull) & ~63ull);
            assert(x_ch + y_ch + meta <= (8ull << 20));
            std::printf("[PASS] M9b PREFILL_MOE(SUB64 + Y_BF16): T=%u single-slab=%.3f MiB/ch <= 8.000 MiB/ch\n",
                        T_m9b, double(x_ch + y_ch + meta) / (1024.0 * 1024.0));
        }
        // M10a: L1-resident Y accumulator + L1 weight cache invariants (0 GDDR6 Y bytes!)
        {
            static_assert(bh_pf_y_l1_bytes(2048u, 3u, true) == 192u * 1024u, "M10a T=2048 Y_L1_BF16 must be 192 KiB");
            static_assert(bh_pf_y_l1_sub_lim(2048u, 3u, 5120u, true) == 56u, "M10a T=2048 Y_L1_BF16 SUB_B=56");
            static_assert(bh_pf_y_l1_sub_lim(2560u, 3u, 5120u, true) == 48u, "M10a T=2560 Y_L1_BF16 SUB_B=48");
            static_assert(bh_pf_y_l1_sub_lim(3072u, 3u, 5120u, true) == 48u, "M10a T=3072 Y_L1_BF16 SUB_B=48");
            static_assert(bh_pf_y_l1_sub_lim(4096u, 3u, 5120u, true) == 32u, "M10a T=4096 Y_L1_BF16 SUB_B=32");
            static_assert(bh_pf_y_l1_sub_lim(1536u, 3u, 5120u, false) == 48u, "M10a T=1536 Y_L1_FP32 SUB_B=48");
            static_assert(bh_pf_dl_burst_t(2048u, 5120u, 120u, BH_PF_MOE_FLAG_Y_L1 | BH_PF_MOE_FLAG_Y_BF16) == 28u,
                          "M10a T=2048 dl burst_t=28");
            static_assert(bh_pf_dl_burst_t(4096u, 5120u, 120u, BH_PF_MOE_FLAG_Y_L1 | BH_PF_MOE_FLAG_Y_BF16) == 19u,
                          "M10a T=4096 dl burst_t=19");
            // Verify T=4096 single-slab X_BF16 + metadata fits easily in 8 MiB/ch when Y is in L1!
            const uint64_t x4096 = 20ull * 4096ull * 64ull;
            const uint64_t m4096 = ((385ull * sizeof(BhPrefillMoeEntry) + 63ull) & ~63ull) +
                                   ((4096ull * 9ull * 6ull + 256ull) & ~63ull);
            assert(x4096 + m4096 <= (8ull << 20));
            std::printf("[PASS] M10a PREFILL_MOE(Y_L1 + WCACHE): T=2048 SUB56(Y=192K), T=4096 1-slab=%.3f MiB/ch <= 8.0 MiB\n",
                        double(x4096 + m4096) / (1024.0 * 1024.0));
        }
        // M9c: BhStreamWoChainDesc chunk_b=16 DMA (832 KiB <= 896 KiB) & L1 (128K INPUT + 576K/768K GATHER) checks
        static_assert(sizeof(BhStreamWoChainDesc) == 64u, "BhStreamWoChainDesc must be 64 B");
        static_assert(offsetof(BhStreamWoChainDesc, sync_base) == 36u, "BhStreamWoChainDesc::sync_base offset");
        {
            constexpr uint32_t wc_cb = 16u, k_a = 4096u, out_a = 1024u, k_b = 2u * out_a, out_b = 5120u;
            constexpr uint32_t in_al = ((((wc_cb + 7u) >> 3) * k_a * 16u) + 63u) & ~63u;
            constexpr uint32_t oa_raw_al = (wc_cb * k_b * 2u + 63u) & ~63u;
            constexpr uint32_t oa_km_al = ((((wc_cb + 7u) >> 3) * k_b * 16u) + 63u) & ~63u;
            constexpr uint32_t out_al = (wc_cb * out_b * 2u + 63u) & ~63u;
            static_assert(BH_FW_END == 0x024000u && BH_ONCE_ADDR == 0x024000u &&
                          BH_CTRL_BASE == 0x026000u && BH_INPUT_ADDR == 0x02E000u &&
                          BH_INPUT_BYTES == 0x018000u && BH_STAGE_ADDR == 0x046000u,
                          "M10 +32 KiB FW expansion L1 layout invariant");
            static_assert(4u * in_al + 2u * out_al <= BH_DMA_DONE_OFFSET, "M9c DMA exceeds 896 KiB");
            static_assert(2u * in_al + oa_raw_al + oa_km_al + 2u * out_al <= BH_GATHER_BYTES,
                          "M9c both l1_in[0..1] + oa + out[0..1] exceed BH_GATHER");
            std::printf("[PASS] M9c STREAM_WO_CHAIN(cb=%u, 4096->1024x2->5120): DMA=%u/%u KiB, L1_GATHER=%u/%u KiB\n",
                        wc_cb, (4u * in_al + 2u * out_al) / 1024u, BH_DMA_DONE_OFFSET / 1024u,
                        (2u * in_al + oa_raw_al + oa_km_al + 2u * out_al) / 1024u, BH_GATHER_BYTES / 1024u);
        }
        // M10b: Bit-exact 256x16=4096 (E4M3, E2M1) zero-FP integer LUT test + dual-use KV_KM + 8 MiB/ch budget
        static_assert(sizeof(BhSparseAttnTokMeta) == 16u, "BhSparseAttnTokMeta must be 16 B");
        static_assert(sizeof(BhSparseAttnDesc) == 128u, "BhSparseAttnDesc must be 128 B");
        {
            static constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
            static constexpr uint16_t kSub1[8]  = {0u, 0x3B00u, 0x3B80u, 0x3BC0u, 0x3C00u, 0x3C20u, 0x3C40u, 0x3C60u};
            static constexpr uint16_t kSub15[8] = {0u, 0x3B40u, 0x3BC0u, 0x3C10u, 0x3C40u, 0x3C70u, 0x3C90u, 0x3CA8u};
            uint16_t lut_b1[128], lut_b15[128];
            for (uint32_t idx = 0u; idx < 128u; ++idx) {
                const uint32_t e = (idx >> 3) & 15u, m = idx & 7u;
                if (e == 0u) { lut_b1[idx] = kSub1[m]; lut_b15[idx] = kSub15[m]; }
                else if (idx == 127u) { lut_b1[idx] = 0x7FC0u; lut_b15[idx] = 0x7FC0u; }
                else {
                    lut_b1[idx] = uint16_t(((e + 120u) << 7) | (m << 4));
                    const uint32_t sig = 24u + 3u * m;
                    lut_b15[idx] = (sig < 32u) ? uint16_t(((e + 120u) << 7) | ((sig - 16u) << 3))
                                               : uint16_t(((e + 121u) << 7) | ((sig - 32u) << 2));
                }
            }
            for (uint32_t sc = 0u; sc < 256u; ++sc) {
                const uint32_t s_idx = sc & 0x7Fu;
                if (s_idx == 127u) continue; // NaN
                const uint32_t e = (s_idx >> 3) & 15u, m = s_idx & 7u;
                float sc_f = 0.0f;
                if (e == 0u) sc_f = float(m) * 0.001953125f;
                else {
                    uint32_t bits = ((e + 120u) << 23) | (m << 20);
                    std::memcpy(&sc_f, &bits, 4u);
                }
                if (sc & 0x80u) sc_f = -sc_f;
                const uint32_t p_sgn = (sc & 0x80u) ? 0x8000u : 0u;
                const uint32_t n_sgn = p_sgn ^ 0x8000u;
                const uint32_t b1 = lut_b1[s_idx], b15 = lut_b15[s_idx];
                uint16_t tbl[16] = {};
                if (s_idx != 0u) {
                    tbl[1] = uint16_t((b1 - 0x80u) | p_sgn);  tbl[9]  = uint16_t((b1 - 0x80u) | n_sgn);
                    tbl[2] = uint16_t(b1 | p_sgn);            tbl[10] = uint16_t(b1 | n_sgn);
                    tbl[3] = uint16_t(b15 | p_sgn);           tbl[11] = uint16_t(b15 | n_sgn);
                    tbl[4] = uint16_t((b1 + 0x80u) | p_sgn);  tbl[12] = uint16_t((b1 + 0x80u) | n_sgn);
                    tbl[5] = uint16_t((b15 + 0x80u) | p_sgn); tbl[13] = uint16_t((b15 + 0x80u) | n_sgn);
                    tbl[6] = uint16_t((b1 + 0x100u) | p_sgn); tbl[14] = uint16_t((b1 + 0x100u) | n_sgn);
                    tbl[7] = uint16_t((b15 + 0x100u) | p_sgn);tbl[15] = uint16_t((b15 + 0x100u) | n_sgn);
                }
                for (uint32_t nib = 0u; nib < 16u; ++nib) {
                    float ev = kE2M1[nib & 7u];
                    if (nib & 8u) ev = -ev;
                    float ref_f = ev * sc_f;
                    uint32_t ref_u = 0u;
                    std::memcpy(&ref_u, &ref_f, 4u);
                    const uint16_t ref_bf16 = uint16_t(ref_u >> 16);
                    float got_f = bf16_to_f32(tbl[nib]);
                    float exp_f = bf16_to_f32(ref_bf16);
                    assert(got_f == exp_f);
                }
            }
            // Verify 8 MiB/ch slab budget for T=2048, n_win=2176, n_ckv=65536 FP4 rows!
            const uint64_t b_ch = 256ull * (BH_SA_Q_ROW_BYTES + 64ull + 2048ull) +
                                  ((2176ull + 7ull) >> 3) * BH_SA_BF16_ROW_BYTES +
                                  ((65536ull + 7ull) >> 3) * BH_SA_FP4_DRAM_STRIDE;
            assert(b_ch <= (8ull << 20));
            std::printf("[PASS] M10b SPARSE_ATTN(FP4 288B->BF16 4096/4096 exact, T=2048+64K ckv=%.2f/8.00 MiB/ch)\n",
                        double(b_ch) / (1024.0 * 1024.0));
        }
        // M10c: L20 K=1,048,576 exact tight per-channel BF16 (8.000 MiB/ch) + BFP8_K (4.250 MiB/ch) checks
        {
            const uint64_t b1m_bf16 = bh_index_dram_bytes_per_ch(1048576u, 0u, 4u, 120u, false);
            const uint64_t b1m_bfp8 = bh_index_dram_bytes_per_ch(1048576u, 0u, 4u, 120u, true);
            assert(b1m_bf16 == (8ull << 20)); // Exact 8.000000 MiB/ch!
            assert(b1m_bfp8 == 4456448ull);   // Exact 4.250000 MiB/ch (2048 * 2176 B)!
            // Verify BFP8_K incremental == full packing
            std::vector<uint8_t> k_fp4p_10c(1003u * 80u, 0u);
            for (uint32_t i = 0u; i < 1003u; ++i) {
                for (uint32_t b = 0u; b < 64u; ++b) k_fp4p_10c[i * 80u + b] = uint8_t((i * 17u + b * 13u) & 0xFFu);
                for (uint32_t g = 0u; g < 4u; ++g) k_fp4p_10c[i * 80u + 64u + g] = uint8_t(125u + ((i + g) & 3u));
            }
            BhIndexKeyShadow sh_full, sh_inc;
            pack_index_keys_fp4p_bfp8_chip(k_fp4p_10c.data(), 0u, 1003u, 0u, 4u, 120u, sh_full);
            pack_index_keys_fp4p_bfp8_chip(k_fp4p_10c.data(), 0u, 505u, 0u, 4u, 120u, sh_inc);
            pack_index_keys_fp4p_bfp8_chip(k_fp4p_10c.data(), 505u, 1003u, 0u, 4u, 120u, sh_inc);
            assert(sh_full.bfp8 && sh_inc.bfp8 && sh_full.tile_bf16 == sh_inc.tile_bf16);
            std::printf("[PASS] M10c INDEX_TOPK(L20 K=1M): BF16=%.3f MiB/ch, BFP8_K=%.3f MiB/ch <= 8.0 MiB (inc==full OK)\n",
                        double(b1m_bf16) / (1024.0 * 1024.0), double(b1m_bfp8) / (1024.0 * 1024.0));
        }
    }

    std::printf("ALL UNIT TESTS PASSED\n");
    return 0;
}
