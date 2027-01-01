// SPDX-License-Identifier: Apache-2.0
// ModuQB2 M4 kv-engine Unit Tests & Zen 5 AVX-512 Microbenchmarks:
//   - engine/kv/optr_kv.h : OptR Cayley orthogonality, offline R_V absorption, (s,m) algebraic shortcut,
//                           best_held INT4 needle recall (L=4096), OptR-INT2 vs OptR-BFP2_b bake-off
//   - engine/kv/loop_vq.h : LoopVQ loop-axis coupled PQ (T_c=3 Inkling-2-Mini & T_c=2 GLM-5.4, 32x/64x),
//                           STE-free Output-KL fine-tuning, No-RoPE Q·C LUT + Histogram P·V (L=16384),
//                           SharedCosSinRoPE multi-request batch AVX-512 (B=8, H=64)

#include "cpu_simd.h"
#include "loop_vq.h"
#include "optr_kv.h"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace moduqb2;

#define M4_CHECK(cond)                                                                         \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

static double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static double cos_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

static double sqnr_db(const float *ref, const float *approx, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double r = double(ref[i]);
        const double e = r - double(approx[i]);
        sig += r * r;
        err += e * e;
    }
    if (err <= 1e-30) return 120.0;
    return 10.0 * std::log10(sig / err);
}

// =============================================================================
// 1. OptR: Cayley Orthogonality across d = 64, 128, 512
// =============================================================================
static void test_optr_cayley_orthogonality() {
    std::mt19937 rng(260802691u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    double worst_rtr = 0.0, worst_rrt = 0.0;
    for (uint32_t d : {64u, 128u, 512u}) {
        const size_t n_skew = OptRHeadParams::skew_param_count(d);
        std::vector<float> skew(n_skew);
        const float scale = 0.8f / std::sqrt(float(d));
        for (float &v : skew) v = dist(rng) * scale;

        std::vector<float> R(size_t(d) * d, 0.0f);
        cayley_orthogonal(skew.data(), R.data(), d);

        // Verify non-trivial rotation (far from identity)
        float max_diff_id = 0.0f;
        for (uint32_t i = 0u; i < d; ++i) {
            for (uint32_t j = 0u; j < d; ++j) {
                const float target = (i == j) ? 1.0f : 0.0f;
                max_diff_id = std::max(max_diff_id, std::fabs(R[size_t(i) * d + j] - target));
            }
        }
        M4_CHECK(max_diff_id > 0.25f);

        // Check ||R^T R - I||_inf and ||R R^T - I||_inf
        double max_err_rtr = 0.0;
        double max_err_rrt = 0.0;
        #pragma omp parallel for schedule(static) reduction(max:max_err_rtr, max_err_rrt) if (d >= 128u)
        for (uint32_t i = 0u; i < d; ++i) {
            for (uint32_t j = 0u; j < d; ++j) {
                double s_rtr = 0.0, s_rrt = 0.0;
                for (uint32_t k = 0u; k < d; ++k) {
                    s_rtr += double(R[size_t(k) * d + i]) * double(R[size_t(k) * d + j]);
                    s_rrt += double(R[size_t(i) * d + k]) * double(R[size_t(j) * d + k]);
                }
                const double id = (i == j) ? 1.0 : 0.0;
                max_err_rtr = std::max(max_err_rtr, std::fabs(s_rtr - id));
                max_err_rrt = std::max(max_err_rrt, std::fabs(s_rrt - id));
            }
        }
        M4_CHECK(max_err_rtr < 1e-6);
        M4_CHECK(max_err_rrt < 1e-6);
        worst_rtr = std::max(worst_rtr, max_err_rtr);
        worst_rrt = std::max(worst_rrt, max_err_rrt);
    }

    // Null skew -> exact identity
    {
        std::vector<float> R(64u * 64u, -1.0f);
        cayley_orthogonal(nullptr, R.data(), 64u);
        for (uint32_t i = 0u; i < 64u; ++i) {
            for (uint32_t j = 0u; j < 64u; ++j) {
                M4_CHECK(R[size_t(i) * 64u + j] == ((i == j) ? 1.0f : 0.0f));
            }
        }
    }

    std::printf("[PASS] OptR Cayley orthogonality (d=64,128,512): max ||R^T R - I||_inf = %.2e, ||R R^T - I||_inf = %.2e (< 1e-6)\n",
                worst_rtr, worst_rrt);
}

// =============================================================================
// 2. OptR: Exact Offline R_V Absorption Invariance (W_V' = R_V W_V, W_O' = W_O R_V^T)
// =============================================================================
static void test_optr_rv_absorption() {
    std::mt19937 rng(20270401u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    double max_err_all = 0.0;
    for (uint32_t d_head : {64u, 128u}) {
        const uint32_t d_model = 512u;
        const size_t n_skew = OptRHeadParams::skew_param_count(d_head);
        std::vector<float> skew(n_skew);
        for (float &v : skew) v = dist(rng) * (0.7f / std::sqrt(float(d_head)));

        std::vector<float> R_V(size_t(d_head) * d_head);
        cayley_orthogonal(skew.data(), R_V.data(), d_head);

        std::vector<float> W_V(size_t(d_head) * d_model);
        std::vector<float> W_O(size_t(d_model) * d_head);
        const float w_scale = 1.0f / std::sqrt(float(d_model));
        for (float &v : W_V) v = dist(rng) * w_scale;
        for (float &v : W_O) v = dist(rng) * w_scale;

        std::vector<float> W_V_abs(W_V.size()), W_O_abs(W_O.size());
        absorb_rv_into_wv_wo(R_V.data(), W_V.data(), W_O.data(),
                             W_V_abs.data(), W_O_abs.data(), d_model, d_head);

        // Verify in-place aliasing produces bit-identical matrices
        std::vector<float> W_V_inp = W_V, W_O_inp = W_O;
        absorb_rv_into_wv_wo(R_V.data(), W_V_inp.data(), W_O_inp.data(),
                             W_V_inp.data(), W_O_inp.data(), d_model, d_head);
        M4_CHECK(W_V_inp == W_V_abs);
        M4_CHECK(W_O_inp == W_O_abs);

        // Test exact invariance across 8 random inputs x: || (W_O R_V^T)(R_V W_V x) - W_O W_V x ||_inf < 1e-5
        for (int trial = 0; trial < 8; ++trial) {
            std::vector<float> x(d_model);
            for (float &v : x) v = dist(rng);

            std::vector<float> v_orig(d_head, 0.0f), v_abs(d_head, 0.0f);
            for (uint32_t r = 0u; r < d_head; ++r) {
                v_orig[r] = dot_f32_avx512(W_V.data()     + size_t(r) * d_model, x.data(), d_model);
                v_abs[r]  = dot_f32_avx512(W_V_abs.data() + size_t(r) * d_model, x.data(), d_model);
            }
            for (uint32_t r = 0u; r < d_model; ++r) {
                const float y_orig = dot_f32_avx512(W_O.data()     + size_t(r) * d_head, v_orig.data(), d_head);
                const float y_abs  = dot_f32_avx512(W_O_abs.data() + size_t(r) * d_head, v_abs.data(),  d_head);
                max_err_all = std::max(max_err_all, double(std::fabs(y_abs - y_orig)));
            }
        }
    }
    M4_CHECK(max_err_all < 1e-5);
    std::printf("[PASS] OptR offline R_V absorption invariance (W_V'=R_V W_V, W_O'=W_O R_V^T): max_err = %.2e (< 1e-5)\n",
                max_err_all);
}

// =============================================================================
// 3. OptR: (s, m) Algebraic Shortcut Exactness vs Explicit Dequantized FP32 Dot
// =============================================================================
static void test_optr_sm_shortcut_exactness() {
    std::mt19937 rng(20270402u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    struct Cfg { uint32_t d; uint32_t g; };
    const Cfg configs[] = {{64u, 64u}, {128u, 128u}, {128u, 64u}, {512u, 128u}, {512u, 64u}};
    constexpr uint32_t kTokens = 512u;

    float max_err_i2 = 0.0f, max_err_i4 = 0.0f, max_err_bfp2 = 0.0f;
    for (const auto &cfg : configs) {
        OptRHeadParams hp(cfg.d);
        std::vector<float> skew_k(OptRHeadParams::skew_param_count(cfg.d));
        for (float &v : skew_k) v = dist(rng) * (0.6f / std::sqrt(float(cfg.d)));
        hp.set_rotations_from_skew(skew_k.data(), nullptr);

        // Generate post-RoPE keys with strong per-channel mean offset
        std::vector<float> mean_shift(cfg.d);
        for (uint32_t j = 0u; j < cfg.d; ++j) mean_shift[j] = 1.5f * std::sin(float(j) * 0.27f);

        std::vector<float> keys(size_t(kTokens) * cfg.d);
        for (uint32_t t = 0u; t < kTokens; ++t) {
            for (uint32_t j = 0u; j < cfg.d; ++j) {
                keys[size_t(t) * cfg.d + j] = mean_shift[j] + dist(rng) * 0.6f;
            }
        }
        hp.fit_k_mean(keys.data(), kTokens);

        std::vector<float> k_rot(size_t(kTokens) * cfg.d);
        for (uint32_t t = 0u; t < kTokens; ++t) {
            hp.center_and_rotate_key(keys.data() + size_t(t) * cfg.d, k_rot.data() + size_t(t) * cfg.d);
        }

        OptRInt2Quantizer qz(cfg.d, cfg.g);
        if (cfg.g == 128u) {
            M4_CHECK(std::fabs(qz.int2_bpe() - 2.25f) < 1e-6f);
            M4_CHECK(std::fabs(qz.int4_bpe() - 4.25f) < 1e-6f);
        }
        M4_CHECK(std::fabs(qz.bfp2_bpe() - 2.50f) < 1e-6f);

        std::vector<uint8_t> c_i2(size_t(kTokens) * qz.int2_row_bytes());
        std::vector<uint8_t> c_i4(size_t(kTokens) * qz.int4_row_bytes());
        std::vector<uint8_t> c_b2(size_t(kTokens) * qz.bfp2_row_bytes());
        qz.quantize_int2_batch(k_rot.data(), kTokens, c_i2.data());
        qz.quantize_int4_batch(k_rot.data(), kTokens, c_i4.data());
        qz.quantize_bfp2_batch(k_rot.data(), kTokens, c_b2.data(), true);

        std::vector<float> q(cfg.d), q_rot(cfg.d);
        for (float &v : q) v = dist(rng) * 0.5f;
        hp.rotate_query(q.data(), q_rot.data());
        const float q_dot_km = dot_f32_avx512(q.data(), hp.k_mean.data(), cfg.d);

        std::vector<float> s_i2(kTokens), s_i4(kTokens), s_b2(kTokens);
        qz.score_optr_int2_shortcut_avx512(q.data(), hp, c_i2.data(), kTokens, s_i2.data());
        qz.score_optr_int4_shortcut_avx512(q.data(), hp, c_i4.data(), kTokens, s_i4.data());
        qz.score_optr_bfp2_avx512(q.data(), hp, c_b2.data(), kTokens, s_b2.data());

        // Compare against explicit dequantize + FP32 dot product
        std::vector<float> dec_rot(cfg.d), dec_orig(cfg.d);
        for (uint32_t t = 0u; t < kTokens; ++t) {
            qz.dequantize_int2_row(c_i2.data() + size_t(t) * qz.int2_row_bytes(), dec_rot.data());
            hp.unrotate_and_uncenter_key(dec_rot.data(), dec_orig.data());
            const float ref_i2_rot = dot_f32_avx512(q_rot.data(), dec_rot.data(), cfg.d) + q_dot_km;
            const float ref_i2_raw = dot_f32_avx512(q.data(), dec_orig.data(), cfg.d);
            max_err_i2 = std::max(max_err_i2, std::fabs(s_i2[t] - ref_i2_rot));
            M4_CHECK(std::fabs(s_i2[t] - ref_i2_raw) < (cfg.d <= 128u ? 1e-5f : 5e-5f));

            qz.dequantize_int4_row(c_i4.data() + size_t(t) * qz.int4_row_bytes(), dec_rot.data());
            const float ref_i4 = dot_f32_avx512(q_rot.data(), dec_rot.data(), cfg.d) + q_dot_km;
            max_err_i4 = std::max(max_err_i4, std::fabs(s_i4[t] - ref_i4));

            qz.dequantize_bfp2_row(c_b2.data() + size_t(t) * qz.bfp2_row_bytes(), dec_rot.data());
            const float ref_b2 = dot_f32_avx512(q_rot.data(), dec_rot.data(), cfg.d) + q_dot_km;
            max_err_bfp2 = std::max(max_err_bfp2, std::fabs(s_b2[t] - ref_b2));
        }
    }

    M4_CHECK(max_err_i2   < 1e-5f);
    M4_CHECK(max_err_i4   < 1e-5f);
    M4_CHECK(max_err_bfp2 < 1e-5f);
    std::printf("[PASS] OptR (s,m) algebraic shortcut exactness (d=64,128,512): INT2 err=%.2e, INT4 err=%.2e, BFP2_b err=%.2e (< 1e-5)\n",
                max_err_i2, max_err_i4, max_err_bfp2);
}

// =============================================================================
// 4. OptR: best_held INT4 Protection Needle Recall (100% Top-1 Hit at L = 4096)
// =============================================================================
static void test_optr_best_held_needle_recall() {
    constexpr uint32_t kHeadsN = 32u;
    constexpr uint32_t kDimN   = 128u;
    constexpr uint32_t kSeqL   = 4096u;
    constexpr uint32_t kKeep   = 1u; // 1/32 head protected -> exact 2.3125 BPE!
    constexpr uint32_t kTrials = 24u;
    const float attn_scale = 1.0f / std::sqrt(float(kDimN));

    std::mt19937 rng(20270403u);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    OptRInt2Quantizer qz(kDimN, 128u);
    const float eff_bpe = qz.effective_bpe(kHeadsN, kKeep);
    M4_CHECK(eff_bpe >= 2.25f && eff_bpe <= 2.32f);

    // Build shared orthogonal rotation for this layer's heads
    OptRHeadParams hp(kDimN);
    std::vector<float> skew(OptRHeadParams::skew_param_count(kDimN));
    for (float &v : skew) v = norm(rng) * (0.7f / std::sqrt(float(kDimN)));
    hp.set_rotations_from_skew(skew.data(), nullptr);

    // Calibration pass: Head 7 is the sharp retrieval head (tight peaky needle attention);
    // remaining 31 heads have smoother distributed attention.
    const uint32_t kRetrievalHead = 7u;
    std::vector<float> head_kl(kHeadsN, 0.0f);
    std::vector<float> cal_keys(size_t(kSeqL) * kDimN);
    std::vector<float> cal_krot(size_t(kSeqL) * kDimN);
    std::vector<uint8_t> cal_i2(size_t(kSeqL) * qz.int2_row_bytes());
    std::vector<float> cal_q(kDimN), cal_s_ref(kSeqL), cal_s_i2(kSeqL);

    for (uint32_t h = 0u; h < kHeadsN; ++h) {
        const float q_gain = (h == kRetrievalHead) ? 1.8f : 0.35f;
        for (float &v : cal_q) v = norm(rng) * q_gain;
        for (uint32_t t = 0u; t < kSeqL; ++t) {
            for (uint32_t j = 0u; j < kDimN; ++j) cal_keys[size_t(t) * kDimN + j] = norm(rng);
        }
        if (h == kRetrievalHead) {
            // Plant retrieval needle
            const uint32_t needle_pos = 1337u;
            for (uint32_t j = 0u; j < kDimN; ++j) {
                cal_keys[size_t(needle_pos) * kDimN + j] = cal_q[j] * 0.25f + norm(rng) * 0.55f;
            }
        }
        hp.fit_k_mean(cal_keys.data(), kSeqL);
        for (uint32_t t = 0u; t < kSeqL; ++t) {
            hp.center_and_rotate_key(cal_keys.data() + size_t(t) * kDimN, cal_krot.data() + size_t(t) * kDimN);
            cal_s_ref[t] = dot_f32_avx512(cal_q.data(), cal_keys.data() + size_t(t) * kDimN, kDimN);
        }
        qz.quantize_int2_batch(cal_krot.data(), kSeqL, cal_i2.data());
        qz.score_optr_int2_shortcut_avx512(cal_q.data(), hp, cal_i2.data(), kSeqL, cal_s_i2.data());
        head_kl[h] = OptRInt2Quantizer::compute_head_kl_sensitivity(cal_s_ref.data(), cal_s_i2.data(), kSeqL, attn_scale);
    }

    const std::vector<uint8_t> is_int4 = OptRInt2Quantizer::select_best_held_heads(head_kl.data(), kHeadsN, kKeep);
    M4_CHECK(is_int4[kRetrievalHead] == 1u);
    uint32_t kept_cnt = 0u;
    for (uint8_t b : is_int4) kept_cnt += b;
    M4_CHECK(kept_cnt == kKeep);

    // Evaluate needle top-1 recall at L = 4096 across 24 random needle placements
    uint32_t hits_fp32 = 0u, hits_int2 = 0u, hits_best_held = 0u;
    std::vector<uint8_t> codes_i4(size_t(kSeqL) * qz.int4_row_bytes());
    std::vector<float> s_fp32(kSeqL), s_i2(kSeqL), s_bh(kSeqL);

    for (uint32_t tr = 0u; tr < kTrials; ++tr) {
        const uint32_t needle_pos = (tr * 167u + 89u) % kSeqL;
        for (float &v : cal_q) v = norm(rng);
        for (uint32_t t = 0u; t < kSeqL; ++t) {
            for (uint32_t j = 0u; j < kDimN; ++j) cal_keys[size_t(t) * kDimN + j] = norm(rng);
        }
        // Plant subtle needle (clear FP32 top-1 margin over 4095 distractors, tight for 2-bit)
        for (uint32_t j = 0u; j < kDimN; ++j) {
            cal_keys[size_t(needle_pos) * kDimN + j] = cal_q[j] * 0.45f + norm(rng) * 0.30f;
        }
        hp.fit_k_mean(cal_keys.data(), kSeqL);
        for (uint32_t t = 0u; t < kSeqL; ++t) {
            hp.center_and_rotate_key(cal_keys.data() + size_t(t) * kDimN, cal_krot.data() + size_t(t) * kDimN);
            s_fp32[t] = dot_f32_avx512(cal_q.data(), cal_keys.data() + size_t(t) * kDimN, kDimN);
        }
        qz.quantize_int2_batch(cal_krot.data(), kSeqL, cal_i2.data());
        qz.quantize_int4_batch(cal_krot.data(), kSeqL, codes_i4.data());

        qz.score_optr_int2_shortcut_avx512(cal_q.data(), hp, cal_i2.data(), kSeqL, s_i2.data());
        if (is_int4[kRetrievalHead]) {
            qz.score_optr_int4_shortcut_avx512(cal_q.data(), hp, codes_i4.data(), kSeqL, s_bh.data());
        } else {
            s_bh = s_i2;
        }

        auto argmax = [](const std::vector<float> &v) -> uint32_t {
            return static_cast<uint32_t>(std::max_element(v.begin(), v.end()) - v.begin());
        };
        if (argmax(s_fp32) == needle_pos) ++hits_fp32;
        if (argmax(s_i2)   == needle_pos) ++hits_int2;
        if (argmax(s_bh)   == needle_pos) ++hits_best_held;
    }

    M4_CHECK(hits_fp32 == kTrials);
    M4_CHECK(hits_best_held == kTrials);
    std::printf("[PASS] OptR best_held INT4 needle recall (L=%u, H=%u, h_keep=%u, eff=%.4f BPE): FP32=%u/%u, INT2=%u/%u, best_held=%u/%u (100%%)\n",
                kSeqL, kHeadsN, kKeep, eff_bpe, hits_fp32, kTrials, hits_int2, kTrials, hits_best_held, kTrials);
}

// =============================================================================
// 5. OptR Bake-Off: OptR-INT2 (2.25 BPE) vs OptR-BFP2_b (2.50 bpw) SQNR, Cosine & AVX-512 Speed
// =============================================================================
static void test_optr_int2_vs_bfp2_bakeoff() {
    constexpr uint32_t kDim  = 128u;
    constexpr uint32_t kSeqL = 16384u;
    std::mt19937 rng(20270404u);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // Build realistic post-RoPE LLM keys with non-zero mean + heavy channel outliers
    std::vector<float> ch_scale(kDim, 1.0f), ch_mean(kDim, 0.0f);
    for (uint32_t j = 0u; j < kDim; ++j) {
        ch_mean[j] = 1.2f * std::cos(float(j) * 0.19f);
        if (j == 3u || j == 29u || j == 71u || j == 105u) ch_scale[j] = 8.0f; // 8x channel outliers
    }

    std::vector<float> keys(size_t(kSeqL) * kDim);
    for (uint32_t t = 0u; t < kSeqL; ++t) {
        for (uint32_t j = 0u; j < kDim; ++j) {
            keys[size_t(t) * kDim + j] = ch_mean[j] + norm(rng) * ch_scale[j];
        }
    }

    OptRHeadParams hp(kDim);
    std::vector<float> skew(OptRHeadParams::skew_param_count(kDim));
    for (float &v : skew) v = norm(rng) * (1.0f / std::sqrt(float(kDim)));
    hp.set_rotations_from_skew(skew.data(), nullptr);
    hp.fit_k_mean(keys.data(), kSeqL);

    std::vector<float> k_rot(size_t(kSeqL) * kDim);
    #pragma omp parallel for schedule(static)
    for (uint32_t t = 0u; t < kSeqL; ++t) {
        hp.center_and_rotate_key(keys.data() + size_t(t) * kDim, k_rot.data() + size_t(t) * kDim);
    }

    OptRInt2Quantizer qz(kDim, 128u);
    std::vector<uint8_t> raw_i2(size_t(kSeqL) * qz.int2_row_bytes());
    std::vector<uint8_t> optr_i2(size_t(kSeqL) * qz.int2_row_bytes());
    std::vector<uint8_t> optr_b2(size_t(kSeqL) * qz.bfp2_row_bytes());

    qz.quantize_int2_batch(keys.data(),  kSeqL, raw_i2.data());
    qz.quantize_int2_batch(k_rot.data(), kSeqL, optr_i2.data());
    qz.quantize_bfp2_batch(k_rot.data(), kSeqL, optr_b2.data(), true);

    std::vector<float> dec_raw_i2(keys.size()), dec_optr_i2(keys.size()), dec_optr_b2(keys.size());
    #pragma omp parallel for schedule(static)
    for (uint32_t t = 0u; t < kSeqL; ++t) {
        alignas(64) float tmp[kDim];
        qz.dequantize_int2_row(raw_i2.data() + size_t(t) * qz.int2_row_bytes(), dec_raw_i2.data() + size_t(t) * kDim);

        qz.dequantize_int2_row(optr_i2.data() + size_t(t) * qz.int2_row_bytes(), tmp);
        hp.unrotate_and_uncenter_key(tmp, dec_optr_i2.data() + size_t(t) * kDim);

        qz.dequantize_bfp2_row(optr_b2.data() + size_t(t) * qz.bfp2_row_bytes(), tmp);
        hp.unrotate_and_uncenter_key(tmp, dec_optr_b2.data() + size_t(t) * kDim);
    }

    const double sqnr_raw_i2  = sqnr_db(keys.data(), dec_raw_i2.data(),  keys.size());
    const double sqnr_optr_i2 = sqnr_db(keys.data(), dec_optr_i2.data(), keys.size());
    const double sqnr_optr_b2 = sqnr_db(keys.data(), dec_optr_b2.data(), keys.size());
    const double cos_raw_i2   = cos_sim(keys.data(), dec_raw_i2.data(),  keys.size());
    const double cos_optr_i2  = cos_sim(keys.data(), dec_optr_i2.data(), keys.size());
    const double cos_optr_b2  = cos_sim(keys.data(), dec_optr_b2.data(), keys.size());

    // OptR rotation + centering must dramatically improve SQNR over unrotated INT2, and beat 3-level BFP2_b at lower BPE!
    M4_CHECK(sqnr_optr_i2 > sqnr_raw_i2 + 2.0);
    M4_CHECK(sqnr_optr_i2 > sqnr_optr_b2);
    M4_CHECK(cos_optr_i2 > 0.94);

    // AVX-512 scoring throughput bake-off (L = 16,384)
    std::vector<float> q(kDim), q_rot(kDim), scores(kSeqL);
    for (float &v : q) v = norm(rng);
    hp.rotate_query(q.data(), q_rot.data());
    const float q_dot_km = dot_f32_avx512(q.data(), hp.k_mean.data(), kDim);

    // Prepare dense BF16 keys for reference throughput comparison
    std::vector<uint16_t> keys_bf16(size_t(kSeqL) * kDim), q_bf16(kDim);
    f32_to_bf16_avx512(keys.data(), keys_bf16.data(), keys.size());
    f32_to_bf16_avx512(q.data(), q_bf16.data(), kDim);

    // Warmup
    qz.score_optr_int2_shortcut_avx512(q_rot.data(), q_dot_km, optr_i2.data(), kSeqL, scores.data());
    qz.score_optr_bfp2_avx512(q_rot.data(), q_dot_km, optr_b2.data(), kSeqL, scores.data());

    volatile double sink = 0.0;
    constexpr int kReps = 400;

    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kReps; ++r) {
        q_rot[0] += 1e-6f;
        qz.score_optr_int2_shortcut_avx512(q_rot.data(), q_dot_km, optr_i2.data(), kSeqL, scores.data());
        sink += scores[size_t(r) & 1023u];
    }
    const double us_i2 = (elapsed_ms(t0) * 1e3) / double(kReps);

    auto t1 = std::chrono::steady_clock::now();
    for (int r = 0; r < kReps; ++r) {
        q_rot[0] -= 1e-6f;
        qz.score_optr_bfp2_avx512(q_rot.data(), q_dot_km, optr_b2.data(), kSeqL, scores.data());
        sink += scores[size_t(r) & 1023u];
    }
    const double us_b2 = (elapsed_ms(t1) * 1e3) / double(kReps);

    auto t2 = std::chrono::steady_clock::now();
    for (int r = 0; r < kReps; ++r) {
        #pragma omp parallel for schedule(static)
        for (uint32_t t = 0u; t < kSeqL; ++t) {
            scores[t] = dot_bf16_128_avx512(q_bf16.data(), keys_bf16.data() + size_t(t) * kDim);
        }
        sink += scores[size_t(r) & 1023u];
    }
    const double us_bf16 = (elapsed_ms(t2) * 1e3) / double(kReps);
    (void)sink;

    const double gbps_i2   = (double(optr_i2.size()) / (us_i2 * 1e-6)) / 1e9;
    const double gbps_b2   = (double(optr_b2.size()) / (us_b2 * 1e-6)) / 1e9;
    const double gbps_bf16 = (double(keys_bf16.size() * sizeof(uint16_t)) / (us_bf16 * 1e-6)) / 1e9;

    // Multi-head DDR5-scale decode bake-off (H = 32 heads x L = 16,384 = 128 MiB BF16 vs 18 MiB OptR-INT2 vs 20 MiB BFP2_b)
    constexpr uint32_t kMultiH = 32u;
    std::vector<uint8_t>  mh_i2(size_t(kMultiH) * optr_i2.size());
    std::vector<uint8_t>  mh_b2(size_t(kMultiH) * optr_b2.size());
    std::vector<uint16_t> mh_bf16(size_t(kMultiH) * keys_bf16.size());
    for (uint32_t h = 0u; h < kMultiH; ++h) {
        std::memcpy(mh_i2.data()   + size_t(h) * optr_i2.size(),   optr_i2.data(),   optr_i2.size());
        std::memcpy(mh_b2.data()   + size_t(h) * optr_b2.size(),   optr_b2.data(),   optr_b2.size());
        std::memcpy(mh_bf16.data() + size_t(h) * keys_bf16.size(), keys_bf16.data(), keys_bf16.size() * sizeof(uint16_t));
    }
    std::vector<float> mh_scores(size_t(kMultiH) * kSeqL);

    constexpr int kMhReps = 20;
    auto tm0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kMhReps; ++r) {
        #pragma omp parallel for schedule(static)
        for (uint32_t h = 0u; h < kMultiH; ++h) {
            qz.score_optr_int2_shortcut_avx512(q_rot.data(), q_dot_km,
                mh_i2.data() + size_t(h) * optr_i2.size(), kSeqL, mh_scores.data() + size_t(h) * kSeqL);
        }
        sink += mh_scores[size_t(r) & 1023u];
    }
    const double us_mh_i2 = (elapsed_ms(tm0) * 1e3) / double(kMhReps);

    auto tm1 = std::chrono::steady_clock::now();
    for (int r = 0; r < kMhReps; ++r) {
        #pragma omp parallel for schedule(static)
        for (uint32_t h = 0u; h < kMultiH; ++h) {
            qz.score_optr_bfp2_avx512(q_rot.data(), q_dot_km,
                mh_b2.data() + size_t(h) * optr_b2.size(), kSeqL, mh_scores.data() + size_t(h) * kSeqL);
        }
        sink += mh_scores[size_t(r) & 1023u];
    }
    const double us_mh_b2 = (elapsed_ms(tm1) * 1e3) / double(kMhReps);

    auto tm2 = std::chrono::steady_clock::now();
    for (int r = 0; r < kMhReps; ++r) {
        #pragma omp parallel for schedule(static)
        for (uint32_t h = 0u; h < kMultiH; ++h) {
            const uint16_t *kb = mh_bf16.data() + size_t(h) * keys_bf16.size();
            float *so = mh_scores.data() + size_t(h) * kSeqL;
            for (uint32_t t = 0u; t < kSeqL; ++t) {
                so[t] = dot_bf16_128_avx512(q_bf16.data(), kb + size_t(t) * kDim);
            }
        }
        sink += mh_scores[size_t(r) & 1023u];
    }
    const double us_mh_bf16 = (elapsed_ms(tm2) * 1e3) / double(kMhReps);
    (void)sink;

    std::printf("[PASS] OptR Bake-Off (d=128, L=%u):\n", kSeqL);
    std::printf("       Unrotated INT2 (2.25 BPE): SQNR=%5.2f dB, cos=%.5f\n", sqnr_raw_i2, cos_raw_i2);
    std::printf("       OptR-INT2      (2.25 BPE): SQNR=%5.2f dB, cos=%.5f | 1H=%5.1f us (%.1f GB/s) | 32H (18 vs 128 MiB)=%6.1f us (%.2fx vs BF16)\n",
                sqnr_optr_i2, cos_optr_i2, us_i2, gbps_i2, us_mh_i2, us_mh_bf16 / us_mh_i2);
    std::printf("       OptR-BFP2_b    (2.50 bpw): SQNR=%5.2f dB, cos=%.5f | 1H=%5.1f us (%.1f GB/s) | 32H (20 vs 128 MiB)=%6.1f us (%.2fx vs BF16)\n",
                sqnr_optr_b2, cos_optr_b2, us_b2, gbps_b2, us_mh_b2, us_mh_bf16 / us_mh_b2);
    std::printf("       Dense BF16     (16.0 bpe): reference                   | 1H=%5.1f us (%.1f GB/s) | 32H (128 MiB DDR5)  =%6.1f us (1.00x)\n",
                us_bf16, gbps_bf16, us_mh_bf16);
}

// =============================================================================
// Helper: Generate Correlated Multi-Pass Looped KV Tokens [n_tokens][T_c][head_dim]
// =============================================================================
static void generate_looped_kv(uint32_t n_tokens, uint32_t T_c, uint32_t head_dim,
                               uint32_t n_clusters, uint32_t seed,
                               std::vector<float> &keys_tc, std::vector<float> &vals_tc) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // Base prototypes with strong cross-pass correlation (pass p = alpha_p * base + beta_p * delta_p)
    std::vector<float> k_proto(size_t(n_clusters) * T_c * head_dim);
    std::vector<float> v_proto(size_t(n_clusters) * T_c * head_dim);
    for (uint32_t c = 0u; c < n_clusters; ++c) {
        std::vector<float> kb(head_dim), vb(head_dim);
        for (uint32_t d = 0u; d < head_dim; ++d) {
            kb[d] = norm(rng) * 0.9f;
            vb[d] = norm(rng) * 0.9f;
        }
        for (uint32_t p = 0u; p < T_c; ++p) {
            const float gain = 0.85f + 0.15f * float(p);
            for (uint32_t d = 0u; d < head_dim; ++d) {
                k_proto[(size_t(c) * T_c + p) * head_dim + d] = gain * kb[d] + 0.25f * norm(rng);
                v_proto[(size_t(c) * T_c + p) * head_dim + d] = gain * vb[d] + 0.25f * norm(rng);
            }
        }
    }

    keys_tc.resize(size_t(n_tokens) * T_c * head_dim);
    vals_tc.resize(size_t(n_tokens) * T_c * head_dim);
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        const uint32_t ck = t % n_clusters;
        const uint32_t cv = (t * 7u + 3u) % n_clusters;
        const float *kp = k_proto.data() + size_t(ck) * T_c * head_dim;
        const float *vp = v_proto.data() + size_t(cv) * T_c * head_dim;
        float *kd = keys_tc.data() + size_t(t) * T_c * head_dim;
        float *vd = vals_tc.data() + size_t(t) * T_c * head_dim;
        for (size_t i = 0u; i < size_t(T_c) * head_dim; ++i) {
            kd[i] = kp[i] + 0.18f * norm(rng);
            vd[i] = vp[i] + 0.18f * norm(rng);
        }
    }
}

// =============================================================================
// 6. LoopVQ: Loop-Axis Coupled Compression (T_c=3 Inkling-2-Mini & T_c=2 GLM-5.4, 32x & 64x)
// =============================================================================
static void test_loopvq_compression() {
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kTokens  = 1024u;

    // 6a. Inkling-2-Mini (T_c = 3): 0.50 BPE (32x) & 0.25 BPE (64x)
    auto ink_050 = LoopVqIndex::make_inkling2_mini_050bpe(kHeadDim);
    auto ink_025 = LoopVqIndex::make_inkling2_mini_025bpe(kHeadDim);
    M4_CHECK(std::fabs(ink_050.bpe() - 0.50f) < 1e-6f);
    M4_CHECK(std::fabs(ink_050.compression_ratio_vs_bf16() - 32.0f) < 1e-6f);
    M4_CHECK(ink_050.packed_row_bytes() == 24u && ink_050.bf16_row_bytes() == 768u);
    M4_CHECK(std::fabs(ink_025.bpe() - 0.25f) < 1e-6f);
    M4_CHECK(std::fabs(ink_025.compression_ratio_vs_bf16() - 64.0f) < 1e-6f);
    M4_CHECK(ink_025.packed_row_bytes() == 12u);

    std::vector<float> k_tc3, v_tc3;
    generate_looped_kv(kTokens, 3u, kHeadDim, 32u, 261105304u, k_tc3, v_tc3);
    ink_050.fit_codebook_kmeans(k_tc3.data(), v_tc3.data(), kTokens, 15);
    M4_CHECK(ink_050.is_fitted());

    std::vector<uint8_t> ck3(size_t(kTokens) * ink_050.num_subspaces());
    std::vector<uint8_t> cv3(size_t(kTokens) * ink_050.num_subspaces());
    ink_050.encode_k_batch(k_tc3.data(), kTokens, ck3.data());
    ink_050.encode_v_batch(v_tc3.data(), kTokens, cv3.data());

    // Exact bit-pack / unpack round-trip for 6-bit packed storage (24 B/row = 32x exact!)
    std::vector<uint8_t> packed_row(ink_050.packed_row_bytes()), unpacked_row(ink_050.num_subspaces());
    for (uint32_t t = 0u; t < kTokens; ++t) {
        const uint8_t *src = ck3.data() + size_t(t) * ink_050.num_subspaces();
        ink_050.pack_codes_row(src, packed_row.data());
        ink_050.unpack_codes_row(packed_row.data(), unpacked_row.data());
        M4_CHECK(std::memcmp(src, unpacked_row.data(), ink_050.num_subspaces()) == 0);
    }

    std::vector<float> dec_k3(k_tc3.size()), dec_v3(v_tc3.size());
    for (uint32_t t = 0u; t < kTokens; ++t) {
        ink_050.decode_k_token_all_passes(ck3.data() + size_t(t) * ink_050.num_subspaces(),
                                          dec_k3.data() + size_t(t) * 3u * kHeadDim);
        ink_050.decode_v_token_all_passes(cv3.data() + size_t(t) * ink_050.num_subspaces(),
                                          dec_v3.data() + size_t(t) * 3u * kHeadDim);
    }
    const double cos_ink_k = cos_sim(k_tc3.data(), dec_k3.data(), k_tc3.size());
    const double cos_ink_v = cos_sim(v_tc3.data(), dec_v3.data(), v_tc3.size());
    M4_CHECK(cos_ink_k > 0.96 && cos_ink_v > 0.96);

    // 6b. GLM-5.4 (T_c = 2): 0.50 BPE (32x) & 0.25 BPE (64x)
    auto glm_050 = LoopVqIndex::make_glm54_050bpe(kHeadDim);
    auto glm_025 = LoopVqIndex::make_glm54_025bpe(kHeadDim);
    M4_CHECK(std::fabs(glm_050.bpe() - 0.50f) < 1e-6f);
    M4_CHECK(std::fabs(glm_050.compression_ratio_vs_bf16() - 32.0f) < 1e-6f);
    M4_CHECK(glm_050.packed_row_bytes() == 16u && glm_050.bf16_row_bytes() == 512u);
    M4_CHECK(std::fabs(glm_025.bpe() - 0.25f) < 1e-6f);
    M4_CHECK(std::fabs(glm_025.compression_ratio_vs_bf16() - 64.0f) < 1e-6f);
    M4_CHECK(glm_025.packed_row_bytes() == 8u);

    std::vector<float> k_tc2, v_tc2;
    generate_looped_kv(kTokens, 2u, kHeadDim, 48u, 261105305u, k_tc2, v_tc2);
    glm_050.fit_codebook_kmeans(k_tc2.data(), v_tc2.data(), kTokens, 15);
    std::vector<uint8_t> ck2(size_t(kTokens) * glm_050.num_subspaces());
    std::vector<uint8_t> cv2(size_t(kTokens) * glm_050.num_subspaces());
    glm_050.encode_k_batch(k_tc2.data(), kTokens, ck2.data());
    glm_050.encode_v_batch(v_tc2.data(), kTokens, cv2.data());

    std::vector<float> dec_k2(k_tc2.size()), dec_v2(v_tc2.size());
    for (uint32_t t = 0u; t < kTokens; ++t) {
        glm_050.decode_k_token_all_passes(ck2.data() + size_t(t) * glm_050.num_subspaces(),
                                          dec_k2.data() + size_t(t) * 2u * kHeadDim);
        glm_050.decode_v_token_all_passes(cv2.data() + size_t(t) * glm_050.num_subspaces(),
                                          dec_v2.data() + size_t(t) * 2u * kHeadDim);
    }
    const double cos_glm_k = cos_sim(k_tc2.data(), dec_k2.data(), k_tc2.size());
    const double cos_glm_v = cos_sim(v_tc2.data(), dec_v2.data(), v_tc2.size());
    M4_CHECK(cos_glm_k > 0.96 && cos_glm_v > 0.96);

    std::printf("[PASS] LoopVQ coupled PQ: Inkling-2-Mini T_c=3 (0.50 BPE, 32x, 24B/tok) cos=(K:%.5f, V:%.5f) | GLM-5.4 T_c=2 (0.50 BPE, 32x, 16B/tok) cos=(K:%.5f, V:%.5f) + 64x (0.25 BPE) verified\n",
                cos_ink_k, cos_ink_v, cos_glm_k, cos_glm_v);
}

// =============================================================================
// 7. LoopVQ: STE-Free Exact-Gradient Output-KL Codebook Fine-Tuning
// =============================================================================
static void test_loopvq_ste_free_output_kl_finetuning() {
    constexpr uint32_t kTc      = 3u;
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kSeqL    = 256u;
    constexpr uint32_t kQueries = 32u;
    const float attn_scale = 1.0f / std::sqrt(float(kHeadDim));

    std::mt19937 rng(261105309u);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // 7a. Build realistic multi-pass KV with intentional quantization residual (0.25 BPE = 64x)
    auto lvq = LoopVqIndex::make_inkling2_mini_025bpe(kHeadDim); // T_c=3, M=16, G_sub=24, K=64 (0.25 BPE)
    std::vector<float> k_tc, v_tc;
    generate_looped_kv(kSeqL, kTc, kHeadDim, 96u, 777123u, k_tc, v_tc);
    // Add extra continuous variation so k-means centroids leave substantial KL/MSE to refine
    for (float &x : k_tc) x += 0.35f * norm(rng);
    for (float &x : v_tc) x += 0.35f * norm(rng);

    lvq.fit_codebook_kmeans(k_tc.data(), v_tc.data(), kSeqL, 10);
    std::vector<uint8_t> codes_k(size_t(kSeqL) * lvq.num_subspaces());
    std::vector<uint8_t> codes_v(size_t(kSeqL) * lvq.num_subspaces());
    lvq.encode_k_batch(k_tc.data(), kSeqL, codes_k.data());
    lvq.encode_v_batch(v_tc.data(), kSeqL, codes_v.data());

    // Build calibration queries Q[T_c][kQueries][kHeadDim] and exact FP32 P_ref, O_ref
    std::vector<float> Q(size_t(kTc) * kQueries * kHeadDim);
    for (float &x : Q) x = norm(rng) * 1.4f;

    std::vector<float> P_ref(size_t(kTc) * kQueries * kSeqL, 0.0f);
    std::vector<float> O_ref(size_t(kTc) * kQueries * kHeadDim, 0.0f);
    for (uint32_t p = 0u; p < kTc; ++p) {
        for (uint32_t qi = 0u; qi < kQueries; ++qi) {
            const float *q = Q.data() + (size_t(p) * kQueries + qi) * kHeadDim;
            float *pref = P_ref.data() + (size_t(p) * kQueries + qi) * kSeqL;
            float *oref = O_ref.data() + (size_t(p) * kQueries + qi) * kHeadDim;
            std::vector<double> sc(kSeqL);
            double mx = -1e30;
            for (uint32_t t = 0u; t < kSeqL; ++t) {
                const float *kt = k_tc.data() + (size_t(t) * kTc + p) * kHeadDim;
                double d = 0.0;
                for (uint32_t j = 0u; j < kHeadDim; ++j) d += double(q[j]) * double(kt[j]);
                sc[t] = d * double(attn_scale);
                if (sc[t] > mx) mx = sc[t];
            }
            double z = 0.0;
            for (uint32_t t = 0u; t < kSeqL; ++t) {
                sc[t] = std::exp(sc[t] - mx);
                z += sc[t];
            }
            std::vector<double> o_acc(kHeadDim, 0.0);
            for (uint32_t t = 0u; t < kSeqL; ++t) {
                const double pt = sc[t] / z;
                pref[t] = static_cast<float>(pt);
                const float *vt = v_tc.data() + (size_t(t) * kTc + p) * kHeadDim;
                for (uint32_t j = 0u; j < kHeadDim; ++j) o_acc[j] += pt * double(vt[j]);
            }
            for (uint32_t j = 0u; j < kHeadDim; ++j) oref[j] = static_cast<float>(o_acc[j]);
        }
    }

    // 7b. Verify STE-free analytical gradients against central finite differences on sampled centroids
    {
        std::vector<float> gk, gv;
        double kl0 = 0.0, mse0 = 0.0;
        lvq.compute_exact_output_kl_gradients(Q.data(), kQueries, codes_k.data(), codes_v.data(),
                                              kSeqL, P_ref.data(), O_ref.data(), attn_scale,
                                              gk, gv, kl0, mse0);
        const float eps_fd = 2e-3f;
        double max_rel_k = 0.0, max_rel_v = 0.0;
        uint32_t checked_k = 0u, checked_v = 0u;
        for (size_t idx = 0u; idx < lvq.codebook_elems() && (checked_k < 16u || checked_v < 16u); idx += 37u) {
            if (checked_k < 16u && std::fabs(gk[idx]) > 1e-6f) {
                const float orig = lvq.codebook_k_data()[idx];
                std::vector<float> dk_tmp, dv_tmp;
                double kl_p = 0.0, kl_m = 0.0, dummy = 0.0;
                lvq.codebook_k_data()[idx] = orig + eps_fd;
                lvq.compute_exact_output_kl_gradients(Q.data(), kQueries, codes_k.data(), codes_v.data(),
                                                      kSeqL, P_ref.data(), O_ref.data(), attn_scale,
                                                      dk_tmp, dv_tmp, kl_p, dummy);
                lvq.codebook_k_data()[idx] = orig - eps_fd;
                lvq.compute_exact_output_kl_gradients(Q.data(), kQueries, codes_k.data(), codes_v.data(),
                                                      kSeqL, P_ref.data(), O_ref.data(), attn_scale,
                                                      dk_tmp, dv_tmp, kl_m, dummy);
                lvq.codebook_k_data()[idx] = orig;
                const double fd = (kl_p - kl_m) / (2.0 * double(eps_fd));
                const double rel = std::fabs(fd - double(gk[idx])) / std::max(1e-7, std::fabs(fd));
                max_rel_k = std::max(max_rel_k, rel);
                ++checked_k;
            }
            if (checked_v < 16u && std::fabs(gv[idx]) > 1e-6f) {
                const float orig = lvq.codebook_v_data()[idx];
                std::vector<float> dk_tmp, dv_tmp;
                double mse_p = 0.0, mse_m = 0.0, dummy = 0.0;
                lvq.codebook_v_data()[idx] = orig + eps_fd;
                lvq.compute_exact_output_kl_gradients(Q.data(), kQueries, codes_k.data(), codes_v.data(),
                                                      kSeqL, P_ref.data(), O_ref.data(), attn_scale,
                                                      dk_tmp, dv_tmp, dummy, mse_p);
                lvq.codebook_v_data()[idx] = orig - eps_fd;
                lvq.compute_exact_output_kl_gradients(Q.data(), kQueries, codes_k.data(), codes_v.data(),
                                                      kSeqL, P_ref.data(), O_ref.data(), attn_scale,
                                                      dk_tmp, dv_tmp, dummy, mse_m);
                lvq.codebook_v_data()[idx] = orig;
                const double fd = (mse_p - mse_m) / (2.0 * double(eps_fd));
                const double rel = std::fabs(fd - double(gv[idx])) / std::max(1e-7, std::fabs(fd));
                max_rel_v = std::max(max_rel_v, rel);
                ++checked_v;
            }
        }
        M4_CHECK(checked_k >= 8u && checked_v >= 8u);
        M4_CHECK(max_rel_k < 5e-3);
        M4_CHECK(max_rel_v < 5e-3);
        std::printf("[PASS] LoopVQ STE-free exact gradient FD check (%u K, %u V coords): rel_err=(K:%.2e, V:%.2e)\n",
                    checked_k, checked_v, max_rel_k, max_rel_v);
    }

    // 7c. Run Adam STE-free Output-KL fine-tuning and assert strict >2x reduction on BOTH KL and MSE!
    LoopVqFinetuneConfig cfg;
    cfg.n_steps = 80u;
    cfg.lr_k = 5e-2f;
    cfg.lr_v = 5e-2f;
    cfg.attn_scale = attn_scale;

    const LoopVqFinetuneStats st = lvq.finetune_codebook_output_kl(
        Q.data(), kQueries, codes_k.data(), codes_v.data(), kSeqL, P_ref.data(), O_ref.data(), cfg);

    M4_CHECK(st.kl_before  > 0.0 && st.kl_after  < 0.5 * st.kl_before);
    M4_CHECK(st.mse_before > 0.0 && st.mse_after < 0.5 * st.mse_before);

    std::printf("[PASS] LoopVQ STE-free Output-KL fine-tuning (%u Adam steps): KL %.5f -> %.5f (%.2fx lower) | MSE %.5f -> %.5f (%.2fx lower)\n",
                st.steps_run,
                st.kl_before, st.kl_after, st.kl_before / std::max(st.kl_after, 1e-12),
                st.mse_before, st.mse_after, st.mse_before / std::max(st.mse_after, 1e-12));
}

// =============================================================================
// 8. LoopVQ: No-RoPE Q·C LUT + Histogram P·V Exact Equivalence & L = 16,384 Benchmark
// =============================================================================
static void dense_bf16_pv_avx512(const float *__restrict__ probs,
                                 const uint16_t *__restrict__ v_bf16,
                                 uint32_t L,
                                 uint32_t head_dim,
                                 float *__restrict__ out_f32) noexcept {
    std::memset(out_f32, 0, size_t(head_dim) * sizeof(float));
#if defined(__AVX512F__)
    if (head_dim == 128u) {
        auto run_range = [&](uint32_t t0, uint32_t t1, float *dst) noexcept {
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
            __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
            for (uint32_t t = t0; t < t1; ++t) {
                const uint16_t *vr = v_bf16 + size_t(t) * 128u;
                if (t + 2u < t1) _mm_prefetch(reinterpret_cast<const char *>(vr + 256u), _MM_HINT_T0);
                const __m512 vp = _mm512_set1_ps(probs[t]);
                auto cvt = [](const uint16_t *p) noexcept -> __m512 {
                    return _mm512_castsi512_ps(_mm512_slli_epi32(
                        _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p))), 16));
                };
                a0 = _mm512_fmadd_ps(vp, cvt(vr + 0u),   a0);
                a1 = _mm512_fmadd_ps(vp, cvt(vr + 16u),  a1);
                a2 = _mm512_fmadd_ps(vp, cvt(vr + 32u),  a2);
                a3 = _mm512_fmadd_ps(vp, cvt(vr + 48u),  a3);
                a4 = _mm512_fmadd_ps(vp, cvt(vr + 64u),  a4);
                a5 = _mm512_fmadd_ps(vp, cvt(vr + 80u),  a5);
                a6 = _mm512_fmadd_ps(vp, cvt(vr + 96u),  a6);
                a7 = _mm512_fmadd_ps(vp, cvt(vr + 112u), a7);
            }
            _mm512_storeu_ps(dst + 0u,   a0); _mm512_storeu_ps(dst + 16u,  a1);
            _mm512_storeu_ps(dst + 32u,  a2); _mm512_storeu_ps(dst + 48u,  a3);
            _mm512_storeu_ps(dst + 64u,  a4); _mm512_storeu_ps(dst + 80u,  a5);
            _mm512_storeu_ps(dst + 96u,  a6); _mm512_storeu_ps(dst + 112u, a7);
        };
        if (L < 4096u || omp_in_parallel()) {
            run_range(0u, L, out_f32);
            return;
        }
        constexpr int kMaxT = 64;
        alignas(64) float partial[kMaxT][128];
        int nt_used = 1;
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            const int nt = std::min(omp_get_num_threads(), kMaxT);
            if (tid == 0) nt_used = nt;
            if (tid < nt) {
                const uint32_t t0 = uint32_t((size_t(L) * size_t(tid)) / size_t(nt));
                const uint32_t t1 = uint32_t((size_t(L) * size_t(tid + 1)) / size_t(nt));
                run_range(t0, t1, partial[tid]);
            }
        }
        for (uint32_t d = 0u; d < 128u; d += 16u) {
            __m512 s = _mm512_load_ps(partial[0] + d);
            for (int r = 1; r < nt_used; ++r) s = _mm512_add_ps(s, _mm512_load_ps(partial[r] + d));
            _mm512_storeu_ps(out_f32 + d, s);
        }
        return;
    }
#endif
    for (uint32_t t = 0u; t < L; ++t) {
        const float pt = probs[t];
        const uint16_t *vr = v_bf16 + size_t(t) * head_dim;
        for (uint32_t d = 0u; d < head_dim; ++d) out_f32[d] += pt * bf16_to_f32_scalar(vr[d]);
    }
}

static void test_loopvq_norope_lut_hist_pv() {
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kSeqBig  = 16384u;
    const float attn_scale = 1.0f / std::sqrt(float(kHeadDim));

    std::mt19937 rng(261105311u);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // 8a. Exact equivalence check on BOTH Inkling-2-Mini (T_c=3, K=64, M=32) & GLM-5.4 (T_c=2, K=256, M=16)
    //     across both L=512 (single-thread path) and L=16,384 (parallel fused path)!
    float worst_err = 0.0f;
    for (int mode = 0; mode < 2; ++mode) {
        LoopVqIndex lvq = (mode == 0)
            ? LoopVqIndex::make_inkling2_mini_050bpe(kHeadDim)
            : LoopVqIndex::make_glm54_050bpe(kHeadDim);

        constexpr uint32_t kFitN = 512u;
        std::vector<float> k_fit, v_fit;
        generate_looped_kv(kFitN, lvq.num_passes(), kHeadDim, 48u, 1111u + uint32_t(mode), k_fit, v_fit);
        lvq.fit_codebook_kmeans(k_fit.data(), v_fit.data(), kFitN, 10);

        std::vector<uint8_t> ck_fit(size_t(kFitN) * lvq.num_subspaces());
        std::vector<uint8_t> cv_fit(size_t(kFitN) * lvq.num_subspaces());
        lvq.encode_k_batch(k_fit.data(), kFitN, ck_fit.data());
        lvq.encode_v_batch(v_fit.data(), kFitN, cv_fit.data());

        for (uint32_t L : {512u, kSeqBig}) {
            std::vector<uint8_t> ck(size_t(L) * lvq.num_subspaces());
            std::vector<uint8_t> cv(size_t(L) * lvq.num_subspaces());
            for (uint32_t t = 0u; t < L; ++t) {
                const uint32_t src_t = (t * 17u + 3u) % kFitN;
                std::memcpy(ck.data() + size_t(t) * lvq.num_subspaces(),
                            ck_fit.data() + size_t(src_t) * lvq.num_subspaces(), lvq.num_subspaces());
                std::memcpy(cv.data() + size_t(t) * lvq.num_subspaces(),
                            cv_fit.data() + size_t(src_t) * lvq.num_subspaces(), lvq.num_subspaces());
            }

            std::vector<float> q(kHeadDim);
            for (float &x : q) x = norm(rng);

            for (uint32_t pass = 0u; pass < lvq.num_passes(); ++pass) {
                std::vector<float> out_fast(kHeadDim, 0.0f);
                lvq.attn_norope_qc_lut_hist_pv(pass, q.data(), ck.data(), cv.data(), L, attn_scale, out_fast.data());

                // Explicit dequantized softmax(Q K_hat^T * scale) V_hat reference in FP64
                std::vector<double> sc(L);
                std::vector<float> k_hat(kHeadDim), v_hat(kHeadDim);
                double mx = -1e30;
                for (uint32_t t = 0u; t < L; ++t) {
                    lvq.decode_k_pass_token(pass, ck.data() + size_t(t) * lvq.num_subspaces(), k_hat.data());
                    double dot = 0.0;
                    for (uint32_t j = 0u; j < kHeadDim; ++j) dot += double(q[j]) * double(k_hat[j]);
                    sc[t] = dot * double(attn_scale);
                    if (sc[t] > mx) mx = sc[t];
                }
                double z = 0.0;
                for (uint32_t t = 0u; t < L; ++t) {
                    sc[t] = std::exp(sc[t] - mx);
                    z += sc[t];
                }
                std::vector<double> out_ref(kHeadDim, 0.0);
                for (uint32_t t = 0u; t < L; ++t) {
                    const double pt = sc[t] / z;
                    lvq.decode_v_pass_token(pass, cv.data() + size_t(t) * lvq.num_subspaces(), v_hat.data());
                    for (uint32_t j = 0u; j < kHeadDim; ++j) out_ref[j] += pt * double(v_hat[j]);
                }
                for (uint32_t j = 0u; j < kHeadDim; ++j) {
                    const float err = std::fabs(out_fast[j] - static_cast<float>(out_ref[j]));
                    worst_err = std::max(worst_err, err);
                }
            }
        }
    }
    M4_CHECK(worst_err < 1e-5f);

    // 8b. Latency benchmark at L = 16,384: LoopVQ Histogram P·V (and full No-RoPE LUT+Hist) vs Dense AVX-512 BF16 P·V
    auto ink = LoopVqIndex::make_inkling2_mini_025bpe(kHeadDim); // M=16, K=64 (16 B u8 codes/tok, 4 KiB L1D LUT)
    std::vector<float> k_fit, v_fit;
    generate_looped_kv(512u, 3u, kHeadDim, 48u, 9090u, k_fit, v_fit);
    ink.fit_codebook_kmeans(k_fit.data(), v_fit.data(), 512u, 8);

    std::vector<uint8_t> ck_16k(size_t(kSeqBig) * ink.num_subspaces());
    std::vector<uint8_t> cv_16k(size_t(kSeqBig) * ink.num_subspaces());
    for (size_t i = 0u; i < ck_16k.size(); ++i) {
        ck_16k[i] = uint8_t((i * 37u + 13u) & 63u);
        cv_16k[i] = uint8_t((i * 53u + 7u)  & 63u);
    }

    std::vector<float> q(kHeadDim), probs(kSeqBig), out_lvq(kHeadDim), out_bf16(kHeadDim);
    for (float &x : q) x = norm(rng);
    float sum_p = 0.0f;
    for (uint32_t t = 0u; t < kSeqBig; ++t) {
        probs[t] = std::exp(-0.001f * float(t % 512u));
        sum_p += probs[t];
    }
    for (float &p : probs) p /= sum_p;

    // Dense BF16 V matrix [16384][128] = 4 MiB
    std::vector<uint16_t> v_bf16(size_t(kSeqBig) * kHeadDim);
    for (uint32_t t = 0u; t < kSeqBig; ++t) {
        alignas(64) float v_row[kHeadDim];
        ink.decode_v_pass_token(0u, cv_16k.data() + size_t(t) * ink.num_subspaces(), v_row);
        f32_to_bf16_avx512(v_row, v_bf16.data() + size_t(t) * kHeadDim, kHeadDim);
    }

    // Warmup
    ink.attn_norope_qc_lut_hist_pv(0u, q.data(), ck_16k.data(), cv_16k.data(), kSeqBig, attn_scale, out_lvq.data());
    ink.hist_pv_only(0u, probs.data(), cv_16k.data(), kSeqBig, out_lvq.data());
    dense_bf16_pv_avx512(probs.data(), v_bf16.data(), kSeqBig, kHeadDim, out_bf16.data());

    volatile double sink = 0.0;
    constexpr int kReps = 300;

    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kReps; ++r) {
        probs[0] += 1e-7f;
        ink.hist_pv_only(0u, probs.data(), cv_16k.data(), kSeqBig, out_lvq.data());
        sink += out_lvq[size_t(r) & 127u];
    }
    const double us_hist_pv = (elapsed_ms(t0) * 1e3) / double(kReps);

    auto t1 = std::chrono::steady_clock::now();
    for (int r = 0; r < kReps; ++r) {
        q[0] += 1e-6f;
        ink.attn_norope_qc_lut_hist_pv(0u, q.data(), ck_16k.data(), cv_16k.data(), kSeqBig, attn_scale, out_lvq.data());
        sink += out_lvq[size_t(r) & 127u];
    }
    const double us_full_lvq = (elapsed_ms(t1) * 1e3) / double(kReps);

    auto t2 = std::chrono::steady_clock::now();
    for (int r = 0; r < kReps; ++r) {
        probs[0] -= 1e-7f;
        dense_bf16_pv_avx512(probs.data(), v_bf16.data(), kSeqBig, kHeadDim, out_bf16.data());
        sink += out_bf16[size_t(r) & 127u];
    }
    const double us_dense_pv = (elapsed_ms(t2) * 1e3) / double(kReps);
    (void)sink;

    // Multi-head DDR5-scale P·V benchmark (H = 32 heads x L = 16,384 = 128 MiB BF16 V vs 8 MiB LoopVQ codes!)
    constexpr uint32_t kMultiH = 32u;
    std::vector<uint8_t>  mh_cv(size_t(kMultiH) * cv_16k.size());
    std::vector<uint16_t> mh_vbf(size_t(kMultiH) * v_bf16.size());
    for (uint32_t h = 0u; h < kMultiH; ++h) {
        std::memcpy(mh_cv.data()  + size_t(h) * cv_16k.size(), cv_16k.data(), cv_16k.size());
        std::memcpy(mh_vbf.data() + size_t(h) * v_bf16.size(), v_bf16.data(), v_bf16.size() * sizeof(uint16_t));
    }
    std::vector<float> mh_out_lvq(size_t(kMultiH) * kHeadDim), mh_out_bf16(size_t(kMultiH) * kHeadDim);
    constexpr int kMhReps = 20;

    auto tm0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kMhReps; ++r) {
        #pragma omp parallel for schedule(static)
        for (uint32_t h = 0u; h < kMultiH; ++h) {
            ink.hist_pv_only(0u, probs.data(), mh_cv.data() + size_t(h) * cv_16k.size(),
                             kSeqBig, mh_out_lvq.data() + size_t(h) * kHeadDim);
        }
        sink += mh_out_lvq[size_t(r) & 127u];
    }
    const double us_mh_hist = (elapsed_ms(tm0) * 1e3) / double(kMhReps);

    auto tm1 = std::chrono::steady_clock::now();
    for (int r = 0; r < kMhReps; ++r) {
        #pragma omp parallel for schedule(static)
        for (uint32_t h = 0u; h < kMultiH; ++h) {
            dense_bf16_pv_avx512(probs.data(), mh_vbf.data() + size_t(h) * v_bf16.size(),
                                 kSeqBig, kHeadDim, mh_out_bf16.data() + size_t(h) * kHeadDim);
        }
        sink += mh_out_bf16[size_t(r) & 127u];
    }
    const double us_mh_dense = (elapsed_ms(tm1) * 1e3) / double(kMhReps);
    (void)sink;

    std::printf("[PASS] LoopVQ No-RoPE Q·C LUT + Histogram P·V: exact max_err=%.2e (< 1e-5)\n", worst_err);
    std::printf("       L=%u (1H L3-hot)          : Hist P·V=%5.1f us, Full LUT+Softmax+Hist=%5.1f us | Dense BF16 P·V=%5.1f us\n",
                kSeqBig, us_hist_pv, us_full_lvq, us_dense_pv);
    std::printf("       L=%u (32H: 8 vs 128 MiB)  : Hist P·V=%5.1f us (%.2fx vs Dense BF16 P·V=%5.1f us)\n",
                kSeqBig, us_mh_hist, us_mh_dense / us_mh_hist, us_mh_dense);
}

// =============================================================================
// 9. LoopVQ: SharedCosSinRoPE Multi-Request Batch AVX-512 (Bit-Exact & B=8, H=64 Speedup)
// =============================================================================
static void test_shared_cossin_rope() {
    std::mt19937 rng(261105313u);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // 9a. Bit-exact parity (memcmp == 0, 0 ULP!) across rope_dim = 64, 128, 48, forward & inverse,
    //     and deduplicated shared positions in a batch.
    for (uint32_t rope_dim : {64u, 128u, 48u}) {
        const uint32_t head_dim = (rope_dim <= 64u) ? 128u : rope_dim;
        const uint32_t rope_off = head_dim - rope_dim;
        constexpr uint32_t B = 8u, H = 64u;

        SharedCosSinRoPE rope;
        rope.init(rope_dim, 10000.0);

        const uint32_t positions[B] = {0u, 17u, 1023u, 1023u, 4096u, 8191u, 12345u, 17u};
        const float *cs_ptrs[B] = {};
        rope.gather_batch_ptrs(positions, B, cs_ptrs);
        M4_CHECK(cs_ptrs[2] == cs_ptrs[3]); // Deduplicated pointer check
        M4_CHECK(cs_ptrs[1] == cs_ptrs[7]);

        for (bool inv : {false, true}) {
            std::vector<float> orig(size_t(B) * H * head_dim);
            for (float &x : orig) x = norm(rng);

            std::vector<float> x_avx = orig;
            std::vector<float> x_tbl = orig;
            std::vector<float> x_trg = orig;

            SharedCosSinRoPE::apply_shared_cossin_batch_avx512(
                x_avx.data(), B, H, head_dim, rope_dim, rope_off, cs_ptrs, inv);
            SharedCosSinRoPE::apply_per_request_scalar(
                x_tbl.data(), B, H, head_dim, rope_dim, rope_off, cs_ptrs, inv);
            rope.apply_per_request_trig_scalar(
                x_trg.data(), B, H, head_dim, rope_off, positions, inv);

            // Bit-exact equality (0 ULP) against BOTH per-request table and per-request trig RoPE!
            M4_CHECK(std::memcmp(x_avx.data(), x_tbl.data(), orig.size() * sizeof(float)) == 0);
            M4_CHECK(std::memcmp(x_avx.data(), x_trg.data(), orig.size() * sizeof(float)) == 0);
        }
    }

    // 9b. Speedup microbenchmark at B = 8, H = 64 (head_dim = 128, rope_dim = 64 & rope_dim = 128)
    constexpr uint32_t B = 8u, H = 64u, kHeadDim = 128u;
    const uint32_t positions[B] = {1024u, 2048u, 3072u, 4096u, 5120u, 6144u, 7168u, 8192u};

    for (uint32_t rope_dim : {64u, 128u}) {
        const uint32_t rope_off = kHeadDim - rope_dim;
        SharedCosSinRoPE rope;
        rope.init(rope_dim, 10000.0);
        const float *cs_ptrs[B] = {};
        rope.gather_batch_ptrs(positions, B, cs_ptrs);

        std::vector<float> x_buf(size_t(B) * H * kHeadDim);
        for (float &x : x_buf) x = norm(rng);

        // Warmup
        SharedCosSinRoPE::apply_shared_cossin_batch_avx512(
            x_buf.data(), B, H, kHeadDim, rope_dim, rope_off, cs_ptrs, false);

        volatile double sink = 0.0;
        constexpr int kRepsFast = 4000;
        constexpr int kRepsTrig = 200;

        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < kRepsFast; ++r) {
            SharedCosSinRoPE::apply_shared_cossin_batch_avx512(
                x_buf.data(), B, H, kHeadDim, rope_dim, rope_off, cs_ptrs, false);
            sink += x_buf[size_t(r) & 4095u];
        }
        const double us_avx = (elapsed_ms(t0) * 1e3) / double(kRepsFast);

        auto t1 = std::chrono::steady_clock::now();
        for (int r = 0; r < kRepsFast; ++r) {
            SharedCosSinRoPE::apply_per_request_scalar(
                x_buf.data(), B, H, kHeadDim, rope_dim, rope_off, cs_ptrs, false);
            sink += x_buf[size_t(r) & 4095u];
        }
        const double us_tbl = (elapsed_ms(t1) * 1e3) / double(kRepsFast);

        auto t2 = std::chrono::steady_clock::now();
        for (int r = 0; r < kRepsTrig; ++r) {
            rope.apply_per_request_trig_scalar(
                x_buf.data(), B, H, kHeadDim, rope_off, positions, false);
            sink += x_buf[size_t(r) & 4095u];
        }
        const double us_trig = (elapsed_ms(t2) * 1e3) / double(kRepsTrig);
        (void)sink;

        M4_CHECK(us_avx < us_tbl);
        M4_CHECK(us_avx < us_trig);
        std::printf("[PASS] SharedCosSinRoPE (B=%u, H=%u, d=%u, rope=%u): bit-exact (0 ULP) | AVX-512=%.2f us vs unshared-table=%.2f us (%.2fx) vs per-req-trig=%.2f us (%.1fx)\n",
                    B, H, kHeadDim, rope_dim, us_avx, us_tbl, us_tbl / us_avx, us_trig, us_trig / us_avx);
    }
}

int main() {
    if (omp_get_max_threads() > 8) omp_set_num_threads(8);
    std::printf("=== ModuQB2 M4 Advanced kv-engine (OptR & LoopVQ) Unit Tests & AVX-512 Microbenchmarks (threads=%d) ===\n",
                omp_get_max_threads());

    test_optr_cayley_orthogonality();
    test_optr_rv_absorption();
    test_optr_sm_shortcut_exactness();
    test_optr_best_held_needle_recall();
    test_optr_int2_vs_bfp2_bakeoff();

    test_loopvq_compression();
    test_loopvq_ste_free_output_kl_finetuning();
    test_loopvq_norope_lut_hist_pv();
    test_shared_cossin_rope();

    std::printf("=== ALL M4 KV-ENGINE (OptR + LoopVQ) TESTS PASSED ===\n");
    return 0;
}
