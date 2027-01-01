// SPDX-License-Identifier: Apache-2.0
// ModuQB2 M5.1 Blackhole-Native GSQ-RCO v2 Unit Tests & Bake-Off Suite:
//   1. H32 Hadamard (Zen 5 AVX-512): involution (<1e-6), Parseval energy, matvec invariance,
//      outlier max/|rms| drop (>2x), and sustained GB/s throughput
//   2. Block-16 LDLQ: FP64 Cholesky LDL^T = H + damp*I (<1e-6), Hessian error drop (>=20-40% vs RTN)
//      across TB1920, BH-TQ1_75, BFP2_b, MXFP4, and scalar callbacks
//   3. TB1920 (1.875 bpw): 60 B/tile byte invariant, all 243 base-3 5-trit codes bit-exact,
//      and apples-to-apples bake-off vs bh_gsq::BH-TQ1_75 (1.75 bpw) & BFP2_b (2.50 bpw) (>+1.5 dB SQNR)
//   4. AsymmetricRcoSolver: 40L x 384E DeepSeek-V4.1 scale (30,720 GU/DN jobs, 120 GiB GDDR6 budget),
//      <50 ms solve, strict byte budget, beats uniform quant, hot down_proj > cold gate_up precision
//   5. Native MXFP4 Along-K (1.375B-0.375A): 17 B / 32 elems (4.25 bpw), >18.5 dB SQNR,
//      matvec_mxfp4_along_k FPU-native proxy parity (cos > 0.993)

#include "bh_gsq_quant.h"
#include "cpu_simd.h"
#include "gsq_rco_v2.h"
#include "quant_api.h"

#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace moduqb2;

#define M5_CHECK(cond)                                                                           \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

static double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static double calc_sqnr_db(const float *ref, const float *approx, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double r = double(ref[i]);
        const double d = r - double(approx[i]);
        sig += r * r;
        err += d * d;
    }
    if (err <= 1e-30) return 120.0;
    return 10.0 * std::log10(sig / err);
}

static double calc_cosine(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

static double calc_crest_factor(const float *x, size_t n) {
    double ss = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double a = std::fabs(double(x[i]));
        ss += a * a;
        if (a > ma) ma = a;
    }
    const double rms = std::sqrt(ss / double(n));
    return (rms > 0.0) ? (ma / rms) : 0.0;
}

static double calc_kurtosis(const float *x, size_t n) {
    double s2 = 0.0, s4 = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double v2 = double(x[i]) * double(x[i]);
        s2 += v2;
        s4 += v2 * v2;
    }
    const double m2 = s2 / double(n);
    const double m4 = s4 / double(n);
    return (m2 > 0.0) ? (m4 / (m2 * m2)) : 0.0;
}

// Generate realistic heavy-tailed MoE weight matrix (Student-t nu=3.5 + persistent outlier channels & spikes).
static std::vector<float> generate_heavy_tailed_moe_weights(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::chi_squared_distribution<float> chi2(3.5f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    // 3% of input channels act as persistent high-magnitude outlier channels (4x..8x RMS, classic LLM MoE pattern)
    std::vector<float> col_gain(cols, 1.0f);
    for (uint32_t c = 0u; c < cols; ++c) {
        if ((c % 32u) == 5u) {
            col_gain[c] = 6.5f;
        } else if ((c % 64u) == 19u) {
            col_gain[c] = 4.5f;
        }
    }

    std::vector<float> w(size_t(rows) * size_t(cols));
    for (uint32_t r = 0u; r < rows; ++r) {
        const float row_scale = 0.03f * (0.7f + 0.6f * uni(rng));
        float *wr = w.data() + size_t(r) * cols;
        for (uint32_t c = 0u; c < cols; ++c) {
            // Student-t(3.5) sample scaled by persistent column gain
            const float t_val = norm(rng) / std::sqrt(chi2(rng) / 3.5f);
            const float clamped = std::clamp(t_val, -12.0f, 12.0f);
            wr[c] = row_scale * col_gain[c] * clamped;
        }
    }
    return w;
}

// =============================================================================
// Test 1: H32 Hadamard Incoherence Rotation (Zen 5 AVX-512)
// =============================================================================
static void test_h32_hadamard() {
    std::mt19937 rng(20270501u);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // 1a. Exact involution + scalar parity + Parseval energy conservation on single 32-vec
    double max_inv_err = 0.0, max_scalar_diff = 0.0, max_energy_rel = 0.0;
    for (int trial = 0; trial < 256; ++trial) {
        alignas(64) float orig[32], avx[32], sca[32];
        double e_orig = 0.0;
        for (int i = 0; i < 32; ++i) {
            orig[i] = norm(rng);
            avx[i]  = orig[i];
            sca[i]  = orig[i];
            e_orig += double(orig[i]) * double(orig[i]);
        }
        hadamard_32_inplace_avx512(avx);
        gsq_v2_detail::hadamard_32_inplace_scalar(sca);

        double e_rot = 0.0;
        for (int i = 0; i < 32; ++i) {
            max_scalar_diff = std::max(max_scalar_diff, std::fabs(double(avx[i]) - double(sca[i])));
            e_rot += double(avx[i]) * double(avx[i]);
        }
        max_energy_rel = std::max(max_energy_rel, std::fabs(e_rot - e_orig) / std::max(e_orig, 1e-12));

        // Second application must invert back to orig
        hadamard_32_inplace_avx512(avx);
        for (int i = 0; i < 32; ++i) {
            max_inv_err = std::max(max_inv_err, std::fabs(double(avx[i]) - double(orig[i])));
        }
    }
    M5_CHECK(max_inv_err < 1e-6);
    M5_CHECK(max_scalar_diff < 1e-6);
    M5_CHECK(max_energy_rel < 1e-6);

    // 1b. Matrix row transform involution & exact MatVec invariance (W H32)(H32 x) == W x
    constexpr uint32_t R = 256u, C = 1024u;
    std::vector<float> W = generate_heavy_tailed_moe_weights(R, C, 20270502u);
    std::vector<float> W_rot = W;
    std::vector<float> x(C), x_rot(C);
    for (uint32_t c = 0u; c < C; ++c) x[c] = norm(rng);
    x_rot = x;

    const double crest_before = calc_crest_factor(W.data(), W.size());
    const double kurt_before  = calc_kurtosis(W.data(), W.size());

    hadamard_rows_32_avx512(W_rot.data(), R, C);
    hadamard_vec_32_avx512(x_rot.data(), C);

    const double crest_after = calc_crest_factor(W_rot.data(), W_rot.size());
    const double kurt_after  = calc_kurtosis(W_rot.data(), W_rot.size());
    const double crest_drop  = crest_before / crest_after;

    // Check exact MatVec invariance
    double max_mv_err = 0.0;
    for (uint32_t r = 0u; r < R; ++r) {
        const float y_orig = dot_f32_avx512(W.data() + size_t(r) * C, x.data(), C);
        const float y_rot  = dot_f32_avx512(W_rot.data() + size_t(r) * C, x_rot.data(), C);
        max_mv_err = std::max(max_mv_err, std::fabs(double(y_rot) - double(y_orig)));
    }
    M5_CHECK(max_mv_err < 1e-4);

    // Check involution on full matrix
    std::vector<float> W_inv = W_rot;
    hadamard_rows_32_avx512(W_inv.data(), R, C);
    double mat_inv_err = 0.0;
    for (size_t i = 0u; i < W.size(); ++i) {
        mat_inv_err = std::max(mat_inv_err, std::fabs(double(W_inv[i]) - double(W[i])));
    }
    M5_CHECK(mat_inv_err < 1e-6);
    M5_CHECK(crest_drop > 2.0);
    M5_CHECK(kurt_after < kurt_before * 0.25);

    // 1c. AVX-512 throughput benchmark (5120 x 2304 MoE matrix = 45 MiB in-place read+write = 90 MiB/pass)
    constexpr uint32_t BM_R = 5120u, BM_C = 2304u;
    std::vector<float> bm_mat(size_t(BM_R) * size_t(BM_C), 0.125f);
    for (size_t i = 0u; i < bm_mat.size(); i += 64u) bm_mat[i] = float((i & 255u) - 128) * 0.01f;
    hadamard_rows_32_avx512(bm_mat.data(), BM_R, BM_C); // warmup

    constexpr int kReps = 40;
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < kReps; ++rep) {
        hadamard_rows_32_avx512(bm_mat.data(), BM_R, BM_C);
    }
    const double ms = elapsed_ms(t0);
    const double rw_bytes = 2.0 * double(bm_mat.size()) * double(sizeof(float)) * double(kReps);
    const double gbps = (rw_bytes / (ms * 1e-3)) / 1e9;

    std::printf("[PASS] H32 Hadamard (Zen 5 AVX-512):\n");
    std::printf("       involution max_err=%.2e (mat=%.2e), scalar_diff=%.2e, Parseval_rel=%.2e, MatVec_err=%.2e\n",
                max_inv_err, mat_inv_err, max_scalar_diff, max_energy_rel, max_mv_err);
    std::printf("       outlier flattening: max/|rms| %.2f -> %.2f (%.2fx drop > 2x) | kurtosis %.1f -> %.2f\n",
                crest_before, crest_after, crest_drop, kurt_before, kurt_after);
    std::printf("       throughput (5120x2304, 8T): %.1f GB/s R+W (%.2f ms/pass)\n", gbps, ms / double(kReps));
}

// =============================================================================
// Test 2: Block-16 LDLQ Hessian-Aware Quantizer
// =============================================================================
static void test_block16_ldlq() {
    std::mt19937 rng(20270503u);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // Build strongly correlated ill-conditioned 16x16 Hessians H = X^T X / N
    // where activation columns share strong common latent factors (rank-4 dominant + small noise, kappa ~ 10^3..10^4).
    constexpr uint32_t kBlocks = 32u;
    constexpr uint32_t K = kBlocks * 16u;
    constexpr float kDamp = 1e-4f;

    std::vector<float> H_blocks(size_t(kBlocks) * 256u, 0.0f);
    double max_chol_err = 0.0;

    for (uint32_t b = 0u; b < kBlocks; ++b) {
        // Generate correlated unit-RMS factor loadings A [16 x 4] + small diagonal floor (kappa ~ 10^3..10^4)
        double A[16][4];
        for (uint32_t i = 0u; i < 16u; ++i) {
            for (uint32_t f = 0u; f < 4u; ++f) {
                A[i][f] = double(norm(rng)) * (f == 0u ? 0.70 : (f == 1u ? 0.42 : 0.21));
            }
        }
        float Hb[16][16] = {};
        for (uint32_t i = 0u; i < 16u; ++i) {
            for (uint32_t j = 0u; j < 16u; ++j) {
                double s = (i == j) ? 0.0025 : 0.0;
                for (uint32_t f = 0u; f < 4u; ++f) s += A[i][f] * A[j][f];
                Hb[i][j] = static_cast<float>(s);
            }
        }
        std::memcpy(H_blocks.data() + size_t(b) * 256u, Hb, 256u * sizeof(float));

        // Verify exact LDL^T = H + damp * I
        float U[16][16] = {};
        float D[16] = {};
        const bool ok = cholesky_ldlt_16(Hb, U, kDamp, D);
        M5_CHECK(ok);

        // Verify U is strictly upper triangular (U[i][j] == 0 for j <= i)
        for (uint32_t i = 0u; i < 16u; ++i) {
            M5_CHECK(D[i] > 0.0f);
            for (uint32_t j = 0u; j <= i; ++j) {
                M5_CHECK(U[i][j] == 0.0f);
            }
        }

        // Reconstruct L * D * L^T where L = I + U^T
        double L[16][16] = {};
        for (uint32_t i = 0u; i < 16u; ++i) {
            L[i][i] = 1.0;
            for (uint32_t j = 0u; j < i; ++j) {
                L[i][j] = double(U[j][i]);
            }
        }
        for (uint32_t i = 0u; i < 16u; ++i) {
            for (uint32_t j = 0u; j < 16u; ++j) {
                double recon = 0.0;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    recon += L[i][k] * double(D[k]) * L[j][k];
                }
                const double target = double(Hb[i][j]) + ((i == j) ? double(kDamp) : 0.0);
                max_chol_err = std::max(max_chol_err, std::fabs(recon - target));
            }
        }
    }
    M5_CHECK(max_chol_err < 1e-6);

    // Compare RTN (H = nullptr => U = 0) vs LDLQ across 64 weight rows on TB1920, BH-TQ1_75/BFP2_b, MXFP4, and scalar ternary
    constexpr uint32_t kRows = 64u;
    std::vector<float> W(size_t(kRows) * K);
    for (float &v : W) v = norm(rng) * 0.05f;

    auto eval_callback = [&](const char *label, auto &&fn) -> double {
        double err_rtn = 0.0, err_ldlq = 0.0;
        std::vector<float> q_rtn(K), q_ldlq(K);
        for (uint32_t r = 0u; r < kRows; ++r) {
            const float *wr = W.data() + size_t(r) * K;
            ldlq_quantize_row_block16(wr, K, nullptr,         q_rtn.data(),  fn, kDamp);
            ldlq_quantize_row_block16(wr, K, H_blocks.data(), q_ldlq.data(), fn, kDamp);
            for (uint32_t b = 0u; b < kBlocks; ++b) {
                const auto *Hb = reinterpret_cast<const float (*)[16]>(H_blocks.data() + size_t(b) * 256u);
                err_rtn  += hessian_quad_error_16(wr + size_t(b) * 16u, q_rtn.data()  + size_t(b) * 16u, Hb);
                err_ldlq += hessian_quad_error_16(wr + size_t(b) * 16u, q_ldlq.data() + size_t(b) * 16u, Hb);
            }
        }
        const double drop_pct = 100.0 * (1.0 - err_ldlq / err_rtn);
        std::printf("       %-16s: RTN H-err=%.4e -> LDLQ H-err=%.4e (%.1f%% error drop)\n",
                    label, err_rtn, err_ldlq, drop_pct);
        return drop_pct;
    };

    std::printf("[PASS] Block-16 LDLQ Cholesky LDL^T = H + damp*I: max_err=%.2e (< 1e-6)\n", max_chol_err);

    const double drop_tb1920 = eval_callback("TB1920 (1.875b)", ldlq_quantizers::block16_tb1920);
    const double drop_pow2   = eval_callback("TQ1_75 / BFP2_b", ldlq_quantizers::block16_pow2_ternary);
    const double drop_mxfp4  = eval_callback("MXFP4  (4.25b)",  ldlq_quantizers::block16_mxfp4);
    const double drop_scalar = eval_callback("Scalar ternary", [](float target) noexcept -> float {
        constexpr float sc = 0.06f;
        if (target >= 0.5f * sc) return sc;
        if (target <= -0.5f * sc) return -sc;
        return 0.0f;
    });

    M5_CHECK(drop_tb1920 >= 25.0);
    M5_CHECK(drop_pow2   >= 25.0);
    M5_CHECK(drop_mxfp4  >= 25.0);
    M5_CHECK(drop_scalar >= 25.0);
}

// =============================================================================
// Test 3: TB1920 (1.875 bpw) Invariants & Apples-to-Apples Bake-Off vs BH-TQ1_75 & BFP2_b
// =============================================================================
static void test_tb1920_and_bakeoff() {
    // 3a. Exact 60 B / 256 elems = 1.875 bpw & GDDR6 64B alignment invariants
    static_assert(sizeof(Tb1920Tile16) == 60u, "TB1920 tile must be 60 B");
    M5_CHECK(std::fabs(double(sizeof(Tb1920Tile16)) * 8.0 / 256.0 - 1.875) < 1e-12);
    for (uint32_t k : {64u, 576u, 1152u, 2304u, 5120u}) {
        const uint32_t sb = tb1920_strip_bytes(k);
        const uint32_t ds = tb1920_strip_dram_stride(k);
        M5_CHECK(sb == (k / 16u) * 60u);
        M5_CHECK(ds >= sb && ds < sb + 64u && (ds & 63u) == 0u);
    }

    // 3b. Exhaustive 243 / 243 5-trit base-3 round-trip bit-exactness (SFPU multiply-shift unpack)
    for (uint32_t code = 0u; code < 243u; ++code) {
        uint8_t t_dec[5] = {};
        tb1920_unpack_5trits(static_cast<uint8_t>(code), t_dec);
        for (int j = 0; j < 5; ++j) M5_CHECK(t_dec[j] < 3u);
        // Verify against reference div/mod 3
        uint32_t tmp = code;
        for (int j = 0; j < 5; ++j) {
            M5_CHECK(t_dec[j] == uint8_t(tmp % 3u));
            tmp /= 3u;
        }
        const uint8_t repacked = tb1920_pack_5trits(t_dec);
        M5_CHECK(repacked == static_cast<uint8_t>(code));
    }

    // 3c. Bit-exact round-trip on pure ternary tiles covering all 256 positions (trit255 in {0,1,2} & zero row!)
    for (uint32_t t255 = 0u; t255 < 3u; ++t255) {
        std::mt19937 rng(7777u + t255);
        alignas(64) float tile_in[256] = {};
        alignas(64) float tile_out[256] = {};
        const uint8_t exp6 = 38u; // base = 2^(-2) = 0.25
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint8_t fs = (r == 7u) ? 0u : static_cast<uint8_t>(1u + (r % 15u));
            const float sc = tb1920_row_scale(exp6, fs);
            for (uint32_t c = 0u; c < 16u; ++c) {
                const uint32_t tc = (r == 15u && c == 15u) ? t255 : (rng() % 3u);
                tile_in[r * 16u + c] = (tc == 1u) ? sc : ((tc == 2u) ? -sc : 0.0f);
            }
        }
        Tb1920Tile16 packed{};
        pack_tb1920_tile16(tile_in, 16u, packed);
        for (uint32_t b = 0u; b < 51u; ++b) M5_CHECK(packed.codes[b] < 243u);
        M5_CHECK(((packed.meta0 >> 6u) & 3u) == t255);
        unpack_tb1920_tile16(packed, tile_out, 16u);
        for (uint32_t i = 0u; i < 256u; ++i) {
            M5_CHECK(std::fabs(tile_in[i] - tile_out[i]) < 1e-6f);
        }
    }
    {
        // Also test exact zero tile
        alignas(64) float z_in[256] = {};
        alignas(64) float z_out[256];
        std::fill(z_out, z_out + 256, 1.0f);
        Tb1920Tile16 z_tile{};
        pack_tb1920_tile16(z_in, 16u, z_tile);
        M5_CHECK(z_tile.meta0 == 0u);
        unpack_tb1920_tile16(z_tile, z_out, 16u);
        for (uint32_t i = 0u; i < 256u; ++i) M5_CHECK(z_out[i] == 0.0f);
    }

    // 3d. Apples-to-apples bake-off on realistic heavy-tailed MoE weights [512, 2048]
    constexpr uint32_t ROWS = 512u, COLS = 2048u;
    const std::vector<float> W = generate_heavy_tailed_moe_weights(ROWS, COLS, 20270505u);

    const auto m_tq1_fast = bh_gsq::evaluate_matrix_quant(W.data(), ROWS, COLS, BH_FMT_TQ1_75, false);
    const auto m_tq1_gsq  = bh_gsq::evaluate_matrix_quant(W.data(), ROWS, COLS, BH_FMT_TQ1_75, true);
    const auto m_bfp2_rtn = bh_gsq::evaluate_matrix_quant(W.data(), ROWS, COLS, BH_FMT_BFP2, false);
    const auto m_bfp2_gsq = bh_gsq::evaluate_matrix_quant(W.data(), ROWS, COLS, BH_FMT_BFP2, true);
    const auto m_iq3      = bh_gsq::evaluate_matrix_quant(W.data(), ROWS, COLS, BH_FMT_IQ3, true);
    const auto m_bfp4_gsq = bh_gsq::evaluate_matrix_quant(W.data(), ROWS, COLS, BH_FMT_BFP4, true);

    // Unrotated TB1920 (Lloyd-optimal only)
    double sqnr_tb_raw = 0.0, cos_tb_raw = 0.0;
    {
        std::vector<float> dec_raw(W.size(), 0.0f);
        for (uint32_t r0 = 0u; r0 < ROWS; r0 += 16u) {
            const auto st = pack_tb1920_strip(W.data() + size_t(r0) * COLS, COLS);
            M5_CHECK(st.size() == tb1920_strip_bytes(COLS));
            unpack_tb1920_strip(st.data(), COLS, dec_raw.data() + size_t(r0) * COLS);
        }
        sqnr_tb_raw = calc_sqnr_db(W.data(), dec_raw.data(), W.size());
        cos_tb_raw  = calc_cosine(W.data(), dec_raw.data(), W.size());
    }

    // End-to-end H32 + LDLQ + TB1920 (1.875 bpw)
    const auto m_tb1920_h32 = evaluate_matrix_h32_ldlq_tb1920(W.data(), ROWS, COLS, nullptr);
    M5_CHECK(std::fabs(m_tb1920_h32.bpw - 1.875) < 1e-12);
    M5_CHECK(m_tb1920_h32.packed_bytes == size_t(ROWS / 16u) * tb1920_strip_bytes(COLS));

    // Also measure MXFP4 Along-K (4.25 bpw) on the same heavy-tailed MoE matrix (raw & H32-rotated)
    double sqnr_mxfp4_ht = 0.0, cos_mxfp4_ht = 0.0;
    {
        std::vector<float> W_rot = W;
        hadamard_rows_32_avx512(W_rot.data(), ROWS, COLS);
        const auto pk = pack_mxfp4_along_k_matrix(W_rot.data(), ROWS, COLS, true);
        std::vector<float> dec(W.size(), 0.0f);
        unpack_mxfp4_along_k_matrix(pk.data(), ROWS, COLS, dec.data());
        hadamard_rows_32_avx512(dec.data(), ROWS, COLS);
        sqnr_mxfp4_ht = calc_sqnr_db(W.data(), dec.data(), W.size());
        cos_mxfp4_ht  = calc_cosine(W.data(), dec.data(), W.size());
    }

    // Pure Gaussian [512 x 2048] sanity bake-off (zero outliers)
    double sqnr_g_tq1 = 0.0, sqnr_g_tb = 0.0;
    {
        std::mt19937 rng_g(123456u);
        std::normal_distribution<float> nd(0.0f, 0.04f);
        std::vector<float> Wg(size_t(ROWS) * COLS);
        for (float &v : Wg) v = nd(rng_g);
        sqnr_g_tq1 = bh_gsq::evaluate_matrix_quant(Wg.data(), ROWS, COLS, BH_FMT_TQ1_75, true).sqnr_db;
        sqnr_g_tb  = evaluate_matrix_h32_ldlq_tb1920(Wg.data(), ROWS, COLS, nullptr).sqnr_db;
        M5_CHECK(sqnr_g_tb > sqnr_g_tq1 + 1.0);
    }

    // Also test end-to-end H32 + LDLQ + TB1920 under correlated activation Hessian (layer output error ||(W-W_hat)X||^2)
    double h32_ldlq_out_drop_pct = 0.0;
    double h32_ldlq_vs_tq1_out_db = 0.0;
    {
        std::mt19937 rng_x(991122u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        constexpr uint32_t kCalN = 256u;
        // Generate correlated calibration activations X [kCalN, COLS] per 32-col superblock
        std::vector<float> X_cal(size_t(kCalN) * COLS, 0.0f);
        const uint32_t n_sb = COLS / 32u;
        std::vector<float> H_rot_blocks(size_t(COLS / 16u) * 256u, 0.0f);
        for (uint32_t sb = 0u; sb < n_sb; ++sb) {
            float load[32][4];
            for (uint32_t i = 0u; i < 32u; ++i)
                for (uint32_t f = 0u; f < 4u; ++f) load[i][f] = nd(rng_x) * (f == 0u ? 1.8f : 0.8f);
            float H32[32][32] = {};
            for (uint32_t t = 0u; t < kCalN; ++t) {
                float z[4] = {nd(rng_x), nd(rng_x), nd(rng_x), nd(rng_x)};
                float *xt = X_cal.data() + size_t(t) * COLS + size_t(sb) * 32u;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    xt[i] = 0.15f * nd(rng_x) + load[i][0] * z[0] + load[i][1] * z[1] + load[i][2] * z[2] + load[i][3] * z[3];
                }
                for (uint32_t i = 0u; i < 32u; ++i)
                    for (uint32_t j = 0u; j < 32u; ++j)
                        H32[i][j] += xt[i] * xt[j] * (1.0f / float(kCalN));
            }
            auto *Hlo = reinterpret_cast<float (*)[16]>(H_rot_blocks.data() + size_t(sb * 2u) * 256u);
            auto *Hhi = reinterpret_cast<float (*)[16]>(H_rot_blocks.data() + size_t(sb * 2u + 1u) * 256u);
            rotate_hessian_32(H32, Hlo, Hhi);
        }

        // Quantize W with (a) BH-TQ1_75, (b) H32 + RTN + TB1920, (c) H32 + LDLQ + TB1920
        const uint32_t sub_r = 64u;
        const auto q_rtn  = quantize_matrix_h32_ldlq_tb1920(W.data(), sub_r, COLS, nullptr);
        const auto q_ldlq = quantize_matrix_h32_ldlq_tb1920(W.data(), sub_r, COLS, H_rot_blocks.data(), 1e-4f);
        std::vector<float> dec_rtn(size_t(sub_r) * COLS), dec_ldlq(size_t(sub_r) * COLS), dec_tq1(size_t(sub_r) * COLS);
        dequantize_matrix_h32_tb1920(q_rtn,  dec_rtn.data());
        dequantize_matrix_h32_tb1920(q_ldlq, dec_ldlq.data());
        for (uint32_t r0 = 0u; r0 < sub_r; r0 += 16u) {
            const auto pt = bh_gsq::pack_strip_tq1_75(W.data() + size_t(r0) * COLS, COLS, true);
            bh_gsq::unpack_strip(pt.data(), BH_FMT_TQ1_75, COLS, dec_tq1.data() + size_t(r0) * COLS);
        }

        // Measure layer output SQNR on Y = W * X_cal^T
        double sig_y = 0.0, err_tq1_y = 0.0, err_rtn_y = 0.0, err_ldlq_y = 0.0;
        for (uint32_t r = 0u; r < sub_r; ++r) {
            const float *wr  = W.data()        + size_t(r) * COLS;
            const float *wtq = dec_tq1.data()  + size_t(r) * COLS;
            const float *wrt = dec_rtn.data()  + size_t(r) * COLS;
            const float *wld = dec_ldlq.data() + size_t(r) * COLS;
            for (uint32_t t = 0u; t < 64u; ++t) {
                const float *xt = X_cal.data() + size_t(t) * COLS;
                const double y0  = double(dot_f32_avx512(wr,  xt, COLS));
                const double ytq = double(dot_f32_avx512(wtq, xt, COLS));
                const double yrt = double(dot_f32_avx512(wrt, xt, COLS));
                const double yld = double(dot_f32_avx512(wld, xt, COLS));
                sig_y      += y0 * y0;
                err_tq1_y  += (y0 - ytq) * (y0 - ytq);
                err_rtn_y  += (y0 - yrt) * (y0 - yrt);
                err_ldlq_y += (y0 - yld) * (y0 - yld);
            }
        }
        h32_ldlq_out_drop_pct = 100.0 * (1.0 - err_ldlq_y / err_rtn_y);
        h32_ldlq_vs_tq1_out_db = 10.0 * std::log10(sig_y / err_ldlq_y) - 10.0 * std::log10(sig_y / err_tq1_y);
        M5_CHECK(err_ldlq_y < err_rtn_y);
        M5_CHECK(h32_ldlq_vs_tq1_out_db > 2.5);
    }

    // Core requirement: H32 + LDLQ + TB1920 (1.875 bpw) strictly beats BH-TQ1_75 (1.75 bpw) by > +1.5 dB SQNR!
    const double gain_vs_tq1_gsq  = m_tb1920_h32.sqnr_db - m_tq1_gsq.sqnr_db;
    const double gain_vs_tq1_fast = m_tb1920_h32.sqnr_db - m_tq1_fast.sqnr_db;
    M5_CHECK(gain_vs_tq1_gsq > 1.5);
    M5_CHECK(gain_vs_tq1_fast > 1.5);
    M5_CHECK(m_tb1920_h32.sqnr_db > m_bfp2_gsq.sqnr_db); // Beats 2.50 bpw BFP2_b at 25% smaller size!

    std::printf("[PASS] TB1920 (1.875 bpw): 60 B/tile invariant & 243/243 base-3 SFPU codes bit-exact\n");
    std::printf("       Heavy-Tailed MoE Weight Bake-Off [%u x %u] (baseline = BH-TQ1_75 GSQ):\n", ROWS, COLS);
    std::printf("       +-------------------------+-------+----------+----------+--------------+\n");
    std::printf("       | Format                  |  bpw  | SQNR(dB) |  Cosine  | vs TQ1 (GSQ) |\n");
    std::printf("       +-------------------------+-------+----------+----------+--------------+\n");
    std::printf("       | BH-TQ1_75 (fast)        | %5.3f | %8.2f | %8.5f | %+8.2f dB  |\n",
                m_tq1_fast.bpw, m_tq1_fast.sqnr_db, m_tq1_fast.cosine_sim, m_tq1_fast.sqnr_db - m_tq1_gsq.sqnr_db);
    std::printf("       | BH-TQ1_75 (GSQ)         | %5.3f | %8.2f | %8.5f |    baseline  |\n",
                m_tq1_gsq.bpw, m_tq1_gsq.sqnr_db, m_tq1_gsq.cosine_sim);
    std::printf("       | TB1920    (Lloyd only)  | %5.3f | %8.2f | %8.5f | %+8.2f dB  |\n",
                kTb1920Bpw, sqnr_tb_raw, cos_tb_raw, sqnr_tb_raw - m_tq1_gsq.sqnr_db);
    std::printf("       | H32+LDLQ+TB1920 (v2)    | %5.3f | %8.2f | %8.5f | %+8.2f dB  |\n",
                m_tb1920_h32.bpw, m_tb1920_h32.sqnr_db, m_tb1920_h32.cosine_sim, gain_vs_tq1_gsq);
    std::printf("       | BFP2_b    (RTN)         | %5.3f | %8.2f | %8.5f | %+8.2f dB  |\n",
                m_bfp2_rtn.bpw, m_bfp2_rtn.sqnr_db, m_bfp2_rtn.cosine_sim, m_bfp2_rtn.sqnr_db - m_tq1_gsq.sqnr_db);
    std::printf("       | BFP2_b    (GSQ)         | %5.3f | %8.2f | %8.5f | %+8.2f dB  |\n",
                m_bfp2_gsq.bpw, m_bfp2_gsq.sqnr_db, m_bfp2_gsq.cosine_sim, m_bfp2_gsq.sqnr_db - m_tq1_gsq.sqnr_db);
    std::printf("       | BH-IQ3    (GSQ)         | %5.3f | %8.2f | %8.5f | %+8.2f dB  |\n",
                m_iq3.bpw, m_iq3.sqnr_db, m_iq3.cosine_sim, m_iq3.sqnr_db - m_tq1_gsq.sqnr_db);
    std::printf("       | H32+MXFP4 Along-K (GSQ) | %5.3f | %8.2f | %8.5f | %+8.2f dB  |\n",
                kMxfp4Bpw, sqnr_mxfp4_ht, cos_mxfp4_ht, sqnr_mxfp4_ht - m_tq1_gsq.sqnr_db);
    std::printf("       | BFP4_b    (GSQ)         | %5.3f | %8.2f | %8.5f | %+8.2f dB  |\n",
                m_bfp4_gsq.bpw, m_bfp4_gsq.sqnr_db, m_bfp4_gsq.cosine_sim, m_bfp4_gsq.sqnr_db - m_tq1_gsq.sqnr_db);
    std::printf("       +-------------------------+-------+----------+----------+--------------+\n");
    std::printf("       Pure Gaussian [%ux%u]: BH-TQ1_75(GSQ)=%.2f dB -> H32+LDLQ+TB1920=%.2f dB (%+.2f dB)\n",
                ROWS, COLS, sqnr_g_tq1, sqnr_g_tb, sqnr_g_tb - sqnr_g_tq1);
    std::printf("       Correlated-X output error: H32+LDLQ+TB1920 drops %.1f%% vs H32+RTN+TB1920 (%+.2f dB vs BH-TQ1_75)\n",
                h32_ldlq_out_drop_pct, h32_ldlq_vs_tq1_out_db);
}

// =============================================================================
// Test 4: Asymmetric (GU, DN) Lagrange RCO Solver (DeepSeek-V4.1 Scale: 40L x 384E = 30,720 Jobs, 120 GiB)
// =============================================================================
static void test_asymmetric_rco_solver() {
    constexpr uint32_t kLayersN  = 40u;
    constexpr uint32_t kExpertsN = 384u;
    constexpr uint64_t kGuParams = 2ull * 2304ull * 5120ull; // 23,592,960 params/expert
    constexpr uint64_t kDnParams = 5120ull * 2304ull;        // 11,796,480 params/expert
    constexpr uint64_t kBudgetBytes = 120ull * 1024ull * 1024ull * 1024ull; // 120 GiB exact GDDR6 budget

    // Empirical distortion profile per unit variance across {BH_TQ1_75, TB1920, BFP2_b, BH_IQ3, BFP4_b}
    // calibrated directly from Blackhole format SQNR curves (monotonically decreasing on the Pareto frontier).
    constexpr std::array<double, 5> kBaseMse = {
        0.2450, // BH-TQ1_75 (1.750 bpw, ~6.1 dB)
        0.1520, // TB1920    (1.875 bpw, ~8.2 dB)
        0.1280, // BFP2_b    (2.500 bpw, ~8.9 dB)
        0.0290, // BH-IQ3    (3.750 bpw, ~15.4 dB)
        0.0110, // BFP4_b    (4.500 bpw, ~19.6 dB)
    };

    std::mt19937 rng(20270506u);
    std::uniform_real_distribution<double> jitter(0.85, 1.15);

    std::vector<RcoTensorJob> jobs;
    jobs.reserve(size_t(kLayersN) * size_t(kExpertsN) * 2u);
    uint32_t jid = 0u;
    for (uint32_t l = 0u; l < kLayersN; ++l) {
        // Early & late layers exhibit moderately higher residual sensitivity
        const double layer_mult = (l < 4u || l >= 36u) ? 1.35 : 1.0;
        for (uint32_t e = 0u; e < kExpertsN; ++e) {
            // Zipfian expert routing frequency: hot experts routed >100x more often than cold tail
            const double heat = layer_mult / std::pow(double(e + 1u), 1.05);
            const double var_gu = jitter(rng);
            const double var_dn = jitter(rng);

            RcoTensorJob j_gu{};
            j_gu.id           = jid++;
            j_gu.is_down_proj = false;
            j_gu.heat_weight  = heat;
            j_gu.n_params     = kGuParams;
            for (size_t f = 0u; f < 5u; ++f) j_gu.mse_by_fmt[f] = kBaseMse[f] * var_gu;
            j_gu.mse_bfp8     = 0.00018 * var_gu;
            jobs.push_back(j_gu);

            RcoTensorJob j_dn{};
            j_dn.id           = jid++;
            j_dn.is_down_proj = true;
            j_dn.heat_weight  = heat;
            j_dn.n_params     = kDnParams;
            for (size_t f = 0u; f < 5u; ++f) j_dn.mse_by_fmt[f] = kBaseMse[f] * var_dn;
            j_dn.mse_bfp8     = 0.00018 * var_dn;
            jobs.push_back(j_dn);
        }
    }
    M5_CHECK(jobs.size() == 30720u);

    AsymmetricRcoConfig cfg{};
    cfg.gate_up_mult    = 1.0;
    cfg.down_proj_mult  = 2.2; // down_proj feeds residual stream directly -> higher KL sensitivity
    cfg.allow_bfp8      = false;
    cfg.bisection_iters = 64u;

    const auto t0 = std::chrono::steady_clock::now();
    const AsymmetricRcoResult res = AsymmetricRcoSolver::solve(jobs, kBudgetBytes, cfg);
    const double solve_ms = elapsed_ms(t0);

    M5_CHECK(res.feasible);
    M5_CHECK(solve_ms < 50.0);
    M5_CHECK(res.used_bytes <= kBudgetBytes);
    M5_CHECK(double(res.used_bytes) / double(kBudgetBytes) > 0.999);

    // Compare against every feasible uniform quantization (BH-TQ1_75 and TB1920 both fit inside 120 GiB)
    const auto [dist_unif_tq1, bytes_unif_tq1] = AsymmetricRcoSolver::evaluate_uniform(jobs, 0u, cfg);
    const auto [dist_unif_tb,  bytes_unif_tb]  = AsymmetricRcoSolver::evaluate_uniform(jobs, 1u, cfg);
    M5_CHECK(bytes_unif_tq1 <= kBudgetBytes);
    M5_CHECK(bytes_unif_tb  <= kBudgetBytes);
    M5_CHECK(res.total_weighted_distortion < dist_unif_tq1 * 0.50);
    M5_CHECK(res.total_weighted_distortion < dist_unif_tb  * 0.70);

    // Asymmetric & Zipfian allocation invariants:
    //   1. Overall down_proj precision > gate_up precision (+0.10 bpw, receiving >2x excess bits above 1.75 bpw)
    //   2. Hot down_proj (top 16 experts/layer) receives strictly higher avg bpw than cold gate_up (bottom 128 experts/layer)
    M5_CHECK(res.avg_bpw_down > res.avg_bpw_gate_up + 0.10);
    M5_CHECK((res.avg_bpw_down - 1.75) > 1.8 * (res.avg_bpw_gate_up - 1.75));

    double hot_dn_bits = 0.0, hot_dn_params = 0.0;
    double cold_gu_bits = 0.0, cold_gu_params = 0.0;
    for (size_t i = 0u; i < jobs.size(); ++i) {
        const uint32_t expert_rank = (jobs[i].id / 2u) % kExpertsN;
        const double bpw = kRcoFormatBpw[res.assigned_fmt[i]];
        if (jobs[i].is_down_proj && expert_rank < 16u) {
            hot_dn_bits   += bpw * double(jobs[i].n_params);
            hot_dn_params += double(jobs[i].n_params);
        } else if (!jobs[i].is_down_proj && expert_rank >= 256u) {
            cold_gu_bits   += bpw * double(jobs[i].n_params);
            cold_gu_params += double(jobs[i].n_params);
        }
    }
    const double hot_dn_bpw  = hot_dn_bits / hot_dn_params;
    const double cold_gu_bpw = cold_gu_bits / cold_gu_params;
    M5_CHECK(hot_dn_bpw > 3.5);
    M5_CHECK(cold_gu_bpw < 1.90);
    M5_CHECK(hot_dn_bpw > cold_gu_bpw + 1.5);

    // Optional 6th format (BFP8_b), strict 5-point convex-hull check, & infeasible budget edge checks
    {
        AsymmetricRcoConfig cfg8 = cfg;
        cfg8.allow_bfp8 = true;
        const AsymmetricRcoResult res8 = AsymmetricRcoSolver::solve(jobs, kBudgetBytes, cfg8);
        M5_CHECK(res8.feasible && res8.used_bytes <= kBudgetBytes);
        M5_CHECK(res8.total_weighted_distortion <= res.total_weighted_distortion * 1.0001);

        // Verify BFP2_b IS selected when strictly on the lower convex hull
        std::vector<RcoTensorJob> hull_jobs;
        for (uint32_t i = 0u; i < 64u; ++i) {
            RcoTensorJob j{};
            j.id = i;
            j.is_down_proj = (i & 1u) != 0u;
            j.heat_weight = 1.0 / double(1u + (i >> 1u));
            j.n_params = 1048576ull;
            // Strictly decreasing marginal slopes across all 5 formats -> all 5 vertices on convex hull
            j.mse_by_fmt = {0.30, 0.24, 0.10, 0.03, 0.01};
            hull_jobs.push_back(j);
        }
        const uint64_t hull_budget = 64ull * rco_tensor_bytes(1048576ull, 2u); // target ~2.50 bpw
        const auto res_hull = AsymmetricRcoSolver::solve(hull_jobs, hull_budget, cfg);
        M5_CHECK(res_hull.feasible && res_hull.used_bytes <= hull_budget);
        M5_CHECK(res_hull.count_by_fmt[2] > 0u); // BFP2_b selected on Pareto hull

        const AsymmetricRcoResult res_inf = AsymmetricRcoSolver::solve(jobs, 64ull << 30, cfg);
        M5_CHECK(!res_inf.feasible);
    }

    const double used_gib = double(res.used_bytes) / double(1024ull * 1024ull * 1024ull);
    std::printf("[PASS] AsymmetricRcoSolver (40L x 384E = %zu GU/DN jobs, 120.00 GiB budget):\n", jobs.size());
    std::printf("       solve_time=%.2f ms (< 50 ms) | used=%.3f / 120.000 GiB (%.3f%%) | avg_bpw=%.4f\n",
                solve_ms, used_gib, 100.0 * double(res.used_bytes) / double(kBudgetBytes), res.avg_bpw);
    std::printf("       weighted distortion: RCO=%.3e vs Unif-TQ1_75=%.3e (%.2fx better) vs Unif-TB1920=%.3e (%.2fx better)\n",
                res.total_weighted_distortion,
                dist_unif_tq1, dist_unif_tq1 / res.total_weighted_distortion,
                dist_unif_tb,  dist_unif_tb  / res.total_weighted_distortion);
    std::printf("       asymmetric allocation: down_proj=%.3f bpw vs gate_up=%.3f bpw | hot-16 DN=%.3f bpw vs cold-128 GU=%.3f bpw\n",
                res.avg_bpw_down, res.avg_bpw_gate_up, hot_dn_bpw, cold_gu_bpw);
    std::printf("       format histogram (GU / DN): TQ1_75=(%u/%u) TB1920=(%u/%u) BFP2=(%u/%u) IQ3=(%u/%u) BFP4=(%u/%u)\n",
                res.gu_count_by_fmt[0], res.down_count_by_fmt[0],
                res.gu_count_by_fmt[1], res.down_count_by_fmt[1],
                res.gu_count_by_fmt[2], res.down_count_by_fmt[2],
                res.gu_count_by_fmt[3], res.down_count_by_fmt[3],
                res.gu_count_by_fmt[4], res.down_count_by_fmt[4]);
}

// =============================================================================
// Test 5: Native MXFP4 (1.375B-0.375A) & Along-K Tile Packer + Bit-Level MatVec Proxy
// =============================================================================
static void test_mxfp4_along_k() {
    // 5a. Exact 17 B / 32 elems (4.25 bpw) layout & 1.375B-0.375A FPU split metadata invariants
    constexpr Mxfp4FpuSplitMeta meta = mxfp4_fpu_split_meta();
    static_assert(sizeof(Mxfp4AlongKTile16x32) == 272u, "16x32 Along-K tile must be 272 B");
    static_assert(meta.block_bytes == 17u && meta.block_k == 32u, "OCP MXFP4 must be 17 B / 32 elems");
    M5_CHECK(std::fabs(meta.srcb_operand_share - 1.375f) < 1e-6f);
    M5_CHECK(std::fabs(meta.srca_operand_share - 0.375f) < 1e-6f);
    M5_CHECK(std::fabs(double(meta.block_bytes) * 8.0 / double(meta.block_k) - 4.25) < 1e-12);
    M5_CHECK(mxfp4_along_k_strip_bytes(2048u) == (2048u / 32u) * 272u);
    M5_CHECK((mxfp4_along_k_strip_dram_stride(576u) & 63u) == 0u);

    // 5b. Bit-exact round-trip on exact E2M1 * 2^e values across all 16 nibble codes
    {
        alignas(64) float tile_in[16 * 32] = {};
        alignas(64) float tile_out[16 * 32] = {};
        for (uint32_t r = 0u; r < 16u; ++r) {
            const float sc = (r == 3u) ? 0.0f : std::ldexp(1.0f, int(r) - 10);
            for (uint32_t c = 0u; c < 32u; ++c) {
                tile_in[r * 32u + c] = mxfp4_detail::kE2m1Table[c & 15u] * sc;
            }
        }
        Mxfp4AlongKTile16x32 packed{};
        pack_mxfp4_along_k_tile16x32(tile_in, 32u, packed, true);
        unpack_mxfp4_along_k_tile16x32(packed, tile_out, 32u);
        for (uint32_t i = 0u; i < 16u * 32u; ++i) {
            M5_CHECK(tile_in[i] == tile_out[i]);
        }
    }

    // 5c. Matrix round-trip SQNR (> 18.5 dB) & MatVec FPU proxy parity (cos > 0.993)
    constexpr uint32_t ROWS = 512u, COLS = 2048u;
    std::mt19937 rng(20270507u);
    std::normal_distribution<float> norm(0.0f, 0.04f);

    std::vector<float> W(size_t(ROWS) * COLS);
    for (float &v : W) v = norm(rng);

    const std::vector<uint8_t> packed_rtn = pack_mxfp4_along_k_matrix(W.data(), ROWS, COLS, false);
    const std::vector<uint8_t> packed_gsq = pack_mxfp4_along_k_matrix(W.data(), ROWS, COLS, true);
    M5_CHECK(packed_gsq.size() == (size_t(ROWS) * COLS * 17u) / 32u);
    const double bpw = (double(packed_gsq.size()) * 8.0) / double(W.size());
    M5_CHECK(std::fabs(bpw - 4.25) < 1e-12);

    std::vector<float> W_dec_rtn(W.size()), W_dec_gsq(W.size());
    unpack_mxfp4_along_k_matrix(packed_rtn.data(), ROWS, COLS, W_dec_rtn.data());
    unpack_mxfp4_along_k_matrix(packed_gsq.data(), ROWS, COLS, W_dec_gsq.data());

    const double sqnr_rtn = calc_sqnr_db(W.data(), W_dec_rtn.data(), W.size());
    const double sqnr_gsq = calc_sqnr_db(W.data(), W_dec_gsq.data(), W.size());
    const double cos_w    = calc_cosine(W.data(), W_dec_gsq.data(), W.size());
    M5_CHECK(sqnr_gsq > 18.5);
    M5_CHECK(sqnr_gsq >= sqnr_rtn);
    M5_CHECK(cos_w > 0.993);

    // MatVec FPU-native proxy verification: FP32 ref vs Along-K proxy (FP32 act & BF16 act) vs unpacked W_dec @ x
    std::vector<float> x_f32(COLS);
    std::vector<uint16_t> x_bf16(COLS);
    for (uint32_t c = 0u; c < COLS; ++c) {
        x_f32[c]  = norm(rng) * 20.0f;
        x_bf16[c] = f32_to_bf16_scalar(x_f32[c]);
    }

    std::vector<float> y_ref(ROWS, 0.0f), y_dec(ROWS, 0.0f), y_proxy_f32(ROWS, 0.0f), y_proxy_bf16(ROWS, 0.0f);
    for (uint32_t r = 0u; r < ROWS; ++r) {
        y_ref[r] = dot_f32_avx512(W.data()         + size_t(r) * COLS, x_f32.data(), COLS);
        y_dec[r] = dot_f32_avx512(W_dec_gsq.data() + size_t(r) * COLS, x_f32.data(), COLS);
    }
    matvec_mxfp4_along_k(packed_gsq.data(), ROWS, COLS, x_f32.data(), y_proxy_f32.data(), false);
    matvec_mxfp4_along_k_bf16(packed_gsq.data(), ROWS, COLS, x_bf16.data(), y_proxy_bf16.data());

    double max_proxy_vs_dec = 0.0;
    for (uint32_t r = 0u; r < ROWS; ++r) {
        max_proxy_vs_dec = std::max(max_proxy_vs_dec, std::fabs(double(y_proxy_f32[r]) - double(y_dec[r])));
    }
    const double cos_mv_f32  = calc_cosine(y_ref.data(), y_proxy_f32.data(),  ROWS);
    const double cos_mv_bf16 = calc_cosine(y_ref.data(), y_proxy_bf16.data(), ROWS);
    const double sqnr_mv     = calc_sqnr_db(y_ref.data(), y_proxy_f32.data(), ROWS);

    M5_CHECK(max_proxy_vs_dec < 1e-4);
    M5_CHECK(cos_mv_f32  > 0.993);
    M5_CHECK(cos_mv_bf16 > 0.993);

    std::printf("[PASS] Native MXFP4 Along-K (1.375B-0.375A, 17 B/32 elems = %.2f bpw, 272 B/16x32 tile):\n", bpw);
    std::printf("       Weight round-trip [%ux%u]: RTN=%.2f dB -> GSQ=%.2f dB (> 18.5 dB), cos=%.5f\n",
                ROWS, COLS, sqnr_rtn, sqnr_gsq, cos_w);
    std::printf("       MatVec FPU proxy: vs W_dec max_err=%.2e | vs FP32 ref: SQNR=%.2f dB, cos(F32)=%.5f, cos(BF16)=%.5f (> 0.993)\n",
                max_proxy_vs_dec, sqnr_mv, cos_mv_f32, cos_mv_bf16);
}

int main() {
    std::printf("=== ModuQB2 M5.1 Blackhole-Native GSQ-RCO v2 Verification Suite ===\n");
    test_h32_hadamard();
    test_block16_ldlq();
    test_tb1920_and_bakeoff();
    test_asymmetric_rco_solver();
    test_mxfp4_along_k();
    std::printf("=== ALL M5.1 GSQ-RCO v2 TESTS PASSED ===\n");
    return 0;
}
