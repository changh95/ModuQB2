// SPDX-License-Identifier: Apache-2.0
// Device-free mathematical verification test suite for NemoChonkTp4Engine (engine/models/nemochonk_engine.h).
// Verifies compilation under -Wall -Wextra -Werror, tiny engine footprint, API parity with run_alt_engine(),
// 3-stream Wide Residual read/write, GDP Householder-3 vs full square 128x128 reference,
// Squared-ReLU clamp16, LayerNorm + 4-head Lightning Indexer, and 512E top-10 sigmoid score-bias router.

#include "nemochonk_engine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

using moduqb2::NemoChonkOptions;
using moduqb2::NemoChonkTp4Engine;

// Verify engine object footprint stays tiny (< 16 KiB) with lazy per-slot heap allocation
static_assert(sizeof(NemoChonkTp4Engine) < 16384u, "NemoChonkTp4Engine must have sizeof < 16 KiB");

// Compile-time check that NemoChonkTp4Engine exposes every method expected by run_alt_engine() in engine/main.cpp
template <typename Eng>
struct CheckAltEngineApi {
    static constexpr bool check() {
        using OpenFn   = void (Eng::*)(const uint8_t *, size_t, const NemoChonkOptions &);
        using CloseFn  = void (Eng::*)();
        using MaxCtxFn = uint32_t (Eng::*)() const;
        using EosFn    = int32_t (Eng::*)() const;
        using ProfFn   = typename Eng::ProfileStats &(Eng::*)();
        using SlotOpFn = void (Eng::*)(uint32_t);
        using ResetFn  = void (Eng::*)();
        using FwdFn    = void (Eng::*)(const uint32_t *, const int32_t *, uint32_t, bool, uint32_t *,
                                       moduqb2::TopKLogits64 *, float, float, uint32_t, float);
        using GenFn    = typename Eng::GenStats (Eng::*)(const std::vector<int32_t> &, uint32_t,
                                                         const SamplingParams &,
                                                         const std::function<bool(int32_t)> &,
                                                         const std::vector<int32_t> &);
        using BenchFn  = typename Eng::BatchBenchResult (Eng::*)(const std::vector<std::vector<int32_t>> &,
                                                                 uint32_t, uint32_t);
        (void)static_cast<OpenFn>(&Eng::open);
        (void)static_cast<CloseFn>(&Eng::close);
        (void)static_cast<MaxCtxFn>(&Eng::max_ctx);
        (void)static_cast<EosFn>(&Eng::eos_token);
        (void)static_cast<ProfFn>(&Eng::prof);
        (void)static_cast<SlotOpFn>(&Eng::slot_open);
        (void)static_cast<SlotOpFn>(&Eng::slot_free);
        (void)static_cast<ResetFn>(&Eng::reset_kv);
        (void)static_cast<FwdFn>(&Eng::forward_multi_seq);
        (void)static_cast<GenFn>(&Eng::generate);
        (void)static_cast<BenchFn>(&Eng::run_continuous_batch_bench);
        return true;
    }
};
static_assert(CheckAltEngineApi<NemoChonkTp4Engine>::check(), "NemoChonkTp4Engine API parity check failed");

namespace {

static void require_true(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0u; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

// -----------------------------------------------------------------------------
// Test 1: 3-Stream Wide Residual Read & Write (including MoE shortcut ordering)
// -----------------------------------------------------------------------------
static void test_wide_residual() {
    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    for (uint32_t dim : {37u, 128u, NemoChonkTp4Engine::kDim}) {
        std::vector<float> streams(3u * dim);
        std::vector<float> norm_w(dim), sc_norm_w(dim), ffn_norm_w(dim), update(dim);
        for (float &v : streams) v = dist(rng);
        for (float &v : norm_w) v = 0.5f + dist(rng);
        for (float &v : sc_norm_w) v = 0.5f + dist(rng);
        for (float &v : ffn_norm_w) v = 0.5f + dist(rng);
        for (float &v : update) v = dist(rng);

        // Deliberately asymmetric non-diagonal 3x3 mix matrix to verify row/col orientation vs ggml_mul_mat
        const float read_w[3]  = {0.61f, -0.23f, 0.48f};
        const float moe_rw[3]  = {0.15f,  0.82f, 0.31f};
        const float write_w[3] = {0.35f,  1.25f, -0.40f};
        const float mix[9]     = {
             0.88f,  0.07f, -0.04f,
            -0.05f,  0.91f,  0.06f,
             0.03f, -0.02f,  0.94f
        };
        const float rms_eps = 1e-5f;

        // Reference read (FP64) matching ggml_mul_mat(weights, streams) + RMSNorm
        auto ref_read = [&](const std::vector<float> &st, const float rw[3], const std::vector<float> &nw) {
            std::vector<float> r(dim);
            double ss = 0.0;
            for (uint32_t d = 0u; d < dim; ++d) {
                const double s = double(rw[0]) * st[0u * dim + d]
                               + double(rw[1]) * st[1u * dim + d]
                               + double(rw[2]) * st[2u * dim + d];
                r[d] = float(s);
                ss += s * s;
            }
            const double inv = 1.0 / std::sqrt(ss / double(dim) + double(rms_eps));
            for (uint32_t d = 0u; d < dim; ++d) r[d] = float(double(r[d]) * inv * double(nw[d]));
            return r;
        };

        std::vector<float> out_cur(dim), out_sc(dim);
        NemoChonkTp4Engine::wide_res_read(streams.data(), read_w, norm_w.data(), out_cur.data(), dim, rms_eps);
        NemoChonkTp4Engine::wide_res_read(streams.data(), moe_rw, sc_norm_w.data(), out_sc.data(), dim, rms_eps);

        const auto ref_cur = ref_read(streams, read_w, norm_w);
        const auto ref_sc  = ref_read(streams, moe_rw, sc_norm_w);
        const float err_r1 = max_abs_diff(out_cur.data(), ref_cur.data(), dim);
        const float err_r2 = max_abs_diff(out_sc.data(), ref_sc.data(), dim);
        require_true(err_r1 < 1e-5f, "wide_res_read cur error >= 1e-5");
        require_true(err_r2 < 1e-5f, "wide_res_read shortcut error >= 1e-5");

        // Reference write (FP64) matching ggml_add(ggml_mul_mat(mix, streams), ggml_mul_mat(w, u))
        std::vector<float> ref_streams(3u * dim);
        for (uint32_t d = 0u; d < dim; ++d) {
            const double o0 = streams[0u * dim + d];
            const double o1 = streams[1u * dim + d];
            const double o2 = streams[2u * dim + d];
            const double u  = update[d];
            for (uint32_t dst = 0u; dst < 3u; ++dst) {
                ref_streams[dst * dim + d] = float(double(mix[dst * 3u + 0u]) * o0 +
                                                   double(mix[dst * 3u + 1u]) * o1 +
                                                   double(mix[dst * 3u + 2u]) * o2 +
                                                   double(write_w[dst]) * u);
            }
        }

        NemoChonkTp4Engine::wide_res_write(streams.data(), mix, write_w, update.data(), dim);
        const float err_w = max_abs_diff(streams.data(), ref_streams.data(), 3u * dim);
        require_true(err_w < 1e-5f, "wide_res_write error >= 1e-5");

        // Verify post-write read differs from pre-write shortcut (confirming shortcut ordering matters)
        std::vector<float> post_sc(dim);
        NemoChonkTp4Engine::wide_res_read(streams.data(), moe_rw, sc_norm_w.data(), post_sc.data(), dim, rms_eps);
        require_true(max_abs_diff(post_sc.data(), out_sc.data(), dim) > 1e-2f,
                     "shortcut should differ before vs after attn write");
    }
    std::printf("[PASS] test_wide_residual (3-stream read/write + asymmetric 3x3 mix + shortcut ordering)\n");
}

// -----------------------------------------------------------------------------
// Test 2: Exact GDP Householder-3 Recurrence vs Full Square 128x128 Reference
// -----------------------------------------------------------------------------
static void test_gdp_householder3_vs_square128() {
    constexpr uint32_t H = NemoChonkTp4Engine::kGdpHeads;       // 24
    constexpr uint32_t D = NemoChonkTp4Engine::kGdpDState;      // 128
    constexpr uint32_t V = NemoChonkTp4Engine::kGdpVHead;       // 64
    constexpr uint32_t R = NemoChonkTp4Engine::kGdpSteps;       // 3
    constexpr uint32_t K = NemoChonkTp4Engine::kGdpConvK;       // 4
    constexpr uint32_t C = NemoChonkTp4Engine::kGdpChannels;    // 16896
    constexpr uint32_t T = 10u;                                 // multi-token causal sequence

    std::mt19937 rng(1337u);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::uniform_real_distribution<float> neg_a(-5.0f, -0.05f);

    std::vector<float> conv_w(size_t(C) * K);
    for (float &x : conv_w) x = dist(rng) * 0.2f;
    std::vector<float> ssm_a(H), dt_b(H), ssm_norm(H * V);
    for (uint32_t h = 0u; h < H; ++h) {
        ssm_a[h] = neg_a(rng);
        dt_b[h] = dist(rng) * 2.0f;
    }
    for (float &x : ssm_norm) x = 0.5f + dist(rng) * 0.4f;

    // Compact engine state: [H][64][128] + conv history [C][3]
    std::vector<float> compact_state(size_t(H) * V * D, 0.0f);
    std::vector<float> compact_hist(size_t(C) * (K - 1u), 0.0f);

    // Full square 128x128 reference state (matching ggml_gated_delta_net): [H][128][128] + conv history [C][3]
    std::vector<float> ref_sq_state(size_t(H) * D * D, 0.0f);
    std::vector<float> ref_hist(size_t(C) * (K - 1u), 0.0f);

    float max_out_err = 0.0f;
    float max_state_err = 0.0f;
    float max_pad_nonzero = 0.0f;
    const float rms_eps = 1e-5f;

    for (uint32_t tok = 0u; tok < T; ++tok) {
        std::vector<float> qkv(C), gate(H * V);
        for (float &x : qkv) x = dist(rng);
        for (float &x : gate) x = dist(rng);

        float alpha_raw[H], beta_raw[R * H];
        for (uint32_t h = 0u; h < H; ++h) alpha_raw[h] = dist(rng);
        for (uint32_t i = 0u; i < R * H; ++i) beta_raw[i] = dist(rng);

        // Alternate decay_min = 0.0f (unclamped) and -1.5f (clamped) to test both branches
        const float decay_min = (tok % 2u == 0u) ? 0.0f : -1.5f;

        // ---- Engine path (compact 64x128 AVX-512) ----
        std::vector<float> mixed_eng(C);
        NemoChonkTp4Engine::gdp_conv_silu_step(qkv.data(), conv_w.data(), compact_hist.data(), mixed_eng.data(), C);

        std::vector<float> out_eng(H * V, 0.0f);
        for (uint32_t h = 0u; h < H; ++h) {
            float *qh  = mixed_eng.data() + size_t(h) * D;
            float *k0h = mixed_eng.data() + H * D + (0u * H + h) * D;
            float *k1h = mixed_eng.data() + H * D + (1u * H + h) * D;
            float *k2h = mixed_eng.data() + H * D + (2u * H + h) * D;
            const float *v0h = mixed_eng.data() + H * D * (1u + R) + (0u * H + h) * V;
            const float *v1h = mixed_eng.data() + H * D * (1u + R) + (1u * H + h) * V;
            const float *v2h = mixed_eng.data() + H * D * (1u + R) + (2u * H + h) * V;

            NemoChonkTp4Engine::l2_norm_inplace(qh,  D, 1e-6f);
            NemoChonkTp4Engine::l2_norm_inplace(k0h, D, 1e-6f);
            NemoChonkTp4Engine::l2_norm_inplace(k1h, D, 1e-6f);
            NemoChonkTp4Engine::l2_norm_inplace(k2h, D, 1e-6f);

            const float g0 = NemoChonkTp4Engine::gdp_decay_gate(alpha_raw[h], dt_b[h], ssm_a[h], decay_min);
            const float b0 = 1.0f / (1.0f + std::exp(-beta_raw[0u * H + h]));
            const float b1 = 1.0f / (1.0f + std::exp(-beta_raw[1u * H + h]));
            const float b2 = 1.0f / (1.0f + std::exp(-beta_raw[2u * H + h]));

            NemoChonkTp4Engine::gdp_householder3_head_step(
                compact_state.data() + size_t(h) * V * D,
                qh, k0h, k1h, k2h, v0h, v1h, v2h,
                g0, b0, b1, b2,
                out_eng.data() + size_t(h) * V);
        }
        NemoChonkTp4Engine::gdp_post_gate_norm(out_eng.data(), gate.data(), ssm_norm.data(), H, V, rms_eps);

        // ---- Independent full square 128x128 reference matching ggml_gated_delta_net verbatim ----
        std::vector<float> mixed_ref(C);
        for (uint32_t c = 0u; c < C; ++c) {
            float *hc = ref_hist.data() + size_t(c) * 3u;
            const float *wc = conv_w.data() + size_t(c) * 4u;
            const double val = double(hc[0]) * wc[0] + double(hc[1]) * wc[1] + double(hc[2]) * wc[2] + double(qkv[c]) * wc[3];
            mixed_ref[c] = float(val / (1.0 + std::exp(-val)));
            hc[0] = hc[1];
            hc[1] = hc[2];
            hc[2] = qkv[c];
        }

        auto ref_l2 = [](std::vector<float> &v, size_t off) {
            double ss = 0.0;
            for (uint32_t i = 0u; i < D; ++i) ss += double(v[off + i]) * double(v[off + i]);
            const double inv = 1.0 / std::max(std::sqrt(ss), 1e-6);
            for (uint32_t i = 0u; i < D; ++i) v[off + i] = float(double(v[off + i]) * inv);
        };

        std::vector<float> out_ref(H * V, 0.0f);
        const double scale = 1.0 / std::sqrt(double(D)); // S_v = 128 in ggml_gated_delta_net!

        for (uint32_t h = 0u; h < H; ++h) {
            ref_l2(mixed_ref, size_t(h) * D);
            for (uint32_t s = 0u; s < R; ++s) ref_l2(mixed_ref, H * D + (s * H + h) * D);

            const double a_in = double(alpha_raw[h]) + double(dt_b[h]);
            const double sp = (a_in > 20.0) ? a_in : std::log1p(std::exp(a_in));
            double g0 = sp * double(ssm_a[h]);
            if (decay_min < 0.0f) g0 = std::clamp(g0, double(decay_min), 0.0);

            // Pad q with R-1 leading zeros, pad g with R-1 trailing zeros, pad value from 64 -> 128 zeros
            float q_steps[R][D]{};
            std::memcpy(q_steps[R - 1u], mixed_ref.data() + size_t(h) * D, D * sizeof(float));
            double g_steps[R] = {g0, 0.0, 0.0};

            float *S = ref_sq_state.data() + size_t(h) * D * D;
            float attn_steps[R][D]{};

            for (uint32_t step = 0u; step < R; ++step) {
                const float *k_d = mixed_ref.data() + H * D + (step * H + h) * D;
                float v_pad[D]{};
                std::memcpy(v_pad, mixed_ref.data() + H * D * (1u + R) + (step * H + h) * V, V * sizeof(float));
                const double beta_val = 1.0 / (1.0 + std::exp(-double(beta_raw[step * H + h])));
                const double dec = std::exp(g_steps[step]);

                // 1. Scale full 128x128 state by exp(g)
                for (uint32_t j = 0u; j < D; ++j) {
                    for (uint32_t i = 0u; i < D; ++i) S[j * D + i] = float(double(S[j * D + i]) * dec);
                }
                // 2. delta[j] = (v_pad[j] - dot(S[j], k)) * beta
                double delta[D];
                for (uint32_t j = 0u; j < D; ++j) {
                    double dot = 0.0;
                    for (uint32_t i = 0u; i < D; ++i) dot += double(S[j * D + i]) * double(k_d[i]);
                    delta[j] = (double(v_pad[j]) - dot) * beta_val;
                }
                // 3. S[j][i] += delta[j] * k[i]
                for (uint32_t j = 0u; j < D; ++j) {
                    for (uint32_t i = 0u; i < D; ++i) S[j * D + i] = float(double(S[j * D + i]) + delta[j] * double(k_d[i]));
                }
                // 4. attn_out[j] = dot(S[j], q_steps[step]) * (1 / sqrt(128))
                for (uint32_t j = 0u; j < D; ++j) {
                    double dot = 0.0;
                    for (uint32_t i = 0u; i < D; ++i) dot += double(S[j * D + i]) * double(q_steps[step][i]);
                    attn_steps[step][j] = float(dot * scale);
                }
            }

            // Slice step == R-1, dims 0..63, apply SiLU(gate), per-head RMSNorm, * ssm_norm
            double ss = 0.0;
            for (uint32_t j = 0u; j < V; ++j) {
                const double gv = gate[h * V + j];
                const double val = double(attn_steps[R - 1u][j]) * (gv / (1.0 + std::exp(-gv)));
                out_ref[h * V + j] = float(val);
                ss += val * val;
            }
            const double rms_sc = 1.0 / std::sqrt(ss / double(V) + double(rms_eps));
            for (uint32_t j = 0u; j < V; ++j) {
                out_ref[h * V + j] = float(double(out_ref[h * V + j]) * rms_sc * double(ssm_norm[h * V + j]));
            }

            // Verify rows 64..127 of full 128x128 reference state remain identically 0.0f
            for (uint32_t j = V; j < D; ++j) {
                for (uint32_t i = 0u; i < D; ++i) {
                    max_pad_nonzero = std::max(max_pad_nonzero, std::fabs(S[j * D + i]));
                }
            }
            // Compare compact 64x128 state against rows 0..63 of full 128x128 reference state
            max_state_err = std::max(max_state_err,
                                     max_abs_diff(compact_state.data() + size_t(h) * V * D, S, V * D));
        }

        max_out_err = std::max(max_out_err, max_abs_diff(out_eng.data(), out_ref.data(), H * V));
    }

    require_true(max_pad_nonzero == 0.0f, "rows 64..127 of 128x128 GDP state were not identically zero");
    require_true(max_state_err < 1e-5f, "compact 64x128 GDP state max_err >= 1e-5 vs 128x128 reference");
    require_true(max_out_err < 1e-5f, "GDP Householder-3 output max_err >= 1e-5 vs 128x128 reference");
    std::printf("[PASS] test_gdp_householder3_vs_square128 (T=%u, H=%u | out_err=%.2e state_err=%.2e pad_zero=%.1e)\n",
                T, H, max_out_err, max_state_err, max_pad_nonzero);
}

// -----------------------------------------------------------------------------
// Test 3: Squared-ReLU clamp16 (exact math + SFPU sigmoid-identity equivalence)
// -----------------------------------------------------------------------------
static void test_relu2_clamp16() {
    const float samples[] = {-100.0f, -16.0f, -0.001f, -0.0f, 0.0f, 0.01f, 0.5f, 2.5f, 8.0f, 16.0f, 32.0f, 100.0f, 1000.0f};
    float max_err = 0.0f;
    for (float x : samples) {
        const float y = NemoChonkTp4Engine::act_relu2_clamp16(x);
        // Reference 1: relu(16 * tanh(x / 16))^2
        const double t = 16.0 * std::tanh(double(x) / 16.0);
        const double ref = (t > 0.0) ? (t * t) : 0.0;
        // Reference 2: exact Blackhole SFPU identity in bh_gsq_kernels.sfpu
        //   r = 16 * (2 * sigmoid(0.125 * max(x, 0)) - 1), out = r * r
        const double u = std::max(double(x), 0.0);
        const double sig = 1.0 / (1.0 + std::exp(-0.125 * u));
        const double r_sfpu = std::max(16.0 * (2.0 * sig - 1.0), 0.0);
        const double ref_sfpu = r_sfpu * r_sfpu;

        if (x <= 0.0f) {
            require_true(y == 0.0f, "act_relu2_clamp16 must return exact 0 for x <= 0");
        }
        max_err = std::max(max_err, float(std::fabs(double(y) - ref)));
        max_err = std::max(max_err, float(std::fabs(double(y) - ref_sfpu)));
    }
    // Verify saturation to 16^2 = 256.0f for large x
    require_true(std::fabs(NemoChonkTp4Engine::act_relu2_clamp16(1000.0f) - 256.0f) < 1e-5f,
                 "act_relu2_clamp16 must saturate to 256.0f");
    require_true(max_err < 1e-5f, "act_relu2_clamp16 max_err >= 1e-5");
    std::printf("[PASS] test_relu2_clamp16 (max_err=%.2e, saturation=256.0 exact)\n", max_err);
}

// -----------------------------------------------------------------------------
// Test 4: LayerNorm + 4-Head Lightning Indexer (n_kv <= 2048 & n_kv = 3000 > 2048)
// -----------------------------------------------------------------------------
static void test_layernorm_and_indexer() {
    std::mt19937 rng(2027u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const float ln_eps = 1e-6f;

    // 4a. LayerNorm accuracy for dim = 3072 (q_norm) and dim = 128 (k_norm) and non-16 tail (53)
    float max_ln_err = 0.0f;
    for (uint32_t dim : {53u, 128u, 3072u}) {
        std::vector<float> x(dim), w(dim), b(dim), out(dim), ref(dim);
        for (uint32_t i = 0u; i < dim; ++i) {
            x[i] = dist(rng) + 0.75f; // non-zero mean
            w[i] = 0.5f + 0.5f * dist(rng);
            b[i] = 0.25f * dist(rng);
        }
        NemoChonkTp4Engine::layer_norm_f32(x.data(), w.data(), b.data(), out.data(), dim, ln_eps);
        double mean = 0.0;
        for (float v : x) mean += double(v);
        mean /= double(dim);
        double var = 0.0;
        for (float v : x) { const double d = double(v) - mean; var += d * d; }
        var /= double(dim);
        const double inv = 1.0 / std::sqrt(var + double(ln_eps));
        for (uint32_t i = 0u; i < dim; ++i) {
            ref[i] = float((double(x[i]) - mean) * inv * double(w[i]) + double(b[i]));
        }
        max_ln_err = std::max(max_ln_err, max_abs_diff(out.data(), ref.data(), dim));
    }
    require_true(max_ln_err < 1e-5f, "layer_norm_f32 max_err >= 1e-5");

    // 4b. 4-head Lightning Indexer with n_kv = 3000 > top_k = 2048
    constexpr uint32_t n_kv = 3000u;
    constexpr uint32_t top_k = NemoChonkTp4Engine::kIdxTopK; // 2048
    constexpr uint32_t H = NemoChonkTp4Engine::kIdxHeads;   // 4
    constexpr uint32_t D = NemoChonkTp4Engine::kIdxDim;     // 128

    std::vector<float> k_norm(D), k_norm_b(D);
    for (uint32_t i = 0u; i < D; ++i) { k_norm[i] = 1.0f + 0.1f * dist(rng); k_norm_b[i] = 0.1f * dist(rng); }

    std::vector<uint16_t> idx_k_bf16(size_t(n_kv) * D);
    for (uint32_t p = 0u; p < n_kv; ++p) {
        float raw[D], ln[D];
        for (uint32_t d = 0u; d < D; ++d) raw[d] = dist(rng);
        NemoChonkTp4Engine::layer_norm_f32(raw, k_norm.data(), k_norm_b.data(), ln, D, ln_eps);
        moduqb2::f32_to_bf16_avx512(ln, idx_k_bf16.data() + size_t(p) * D, D);
    }

    float q_4x128[H * D];
    for (float &v : q_4x128) v = dist(rng);
    const float w_scale = 1.0f / std::sqrt(float(H * D));
    float w_4[H];
    for (uint32_t h = 0u; h < H; ++h) w_4[h] = (0.5f + std::fabs(dist(rng))) * w_scale;

    // Passthrough check when n_kv <= top_k
    std::vector<uint32_t> sel_small(100u);
    const uint32_t n_small = NemoChonkTp4Engine::indexer_score_topk_bf16(q_4x128, w_4, idx_k_bf16.data(), 100u, top_k, sel_small.data());
    require_true(n_small == 100u, "indexer passthrough count mismatch");
    for (uint32_t i = 0u; i < 100u; ++i) require_true(sel_small[i] == i, "indexer passthrough indices mismatch");

    // Sparse top-2048 check against scalar reference
    std::vector<uint32_t> sel_eng(top_k);
    const uint32_t n_sel = NemoChonkTp4Engine::indexer_score_topk_bf16(q_4x128, w_4, idx_k_bf16.data(), n_kv, top_k, sel_eng.data());
    require_true(n_sel == top_k, "indexer top-k count mismatch");

    struct RefItem { float score; uint32_t idx; };
    std::vector<RefItem> ref_items(n_kv);
    for (uint32_t p = 0u; p < n_kv; ++p) {
        const uint16_t *kp = idx_k_bf16.data() + size_t(p) * D;
        double s = 0.0;
        for (uint32_t h = 0u; h < H; ++h) {
            double dot = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                dot += double(q_4x128[h * D + d]) * double(moduqb2::bf16_to_f32_scalar(kp[d]));
            }
            if (dot > 0.0) s += dot * double(w_4[h]);
        }
        ref_items[p] = {float(s), p};
    }
    std::sort(ref_items.begin(), ref_items.end(), [](const RefItem &a, const RefItem &b) {
        return (a.score != b.score) ? (a.score > b.score) : (a.idx < b.idx);
    });
    std::vector<uint32_t> sel_ref(top_k);
    for (uint32_t i = 0u; i < top_k; ++i) sel_ref[i] = ref_items[i].idx;
    std::sort(sel_ref.begin(), sel_ref.end());

    // Check strict ascending order and match (boundary ties within 1e-6 of 2048th score allowed)
    for (uint32_t i = 1u; i < top_k; ++i) {
        require_true(sel_eng[i] > sel_eng[i - 1u], "indexer output must be strictly ascending");
    }
    uint32_t mismatches = 0u;
    for (uint32_t i = 0u; i < top_k; ++i) {
        if (sel_eng[i] != sel_ref[i]) ++mismatches;
    }
    require_true(mismatches == 0u, "4-head Lightning Indexer top-2048 mismatch vs reference");
    std::printf("[PASS] test_layernorm_and_indexer (ln_err=%.2e, top-%u/%u exact match)\n", max_ln_err, top_k, n_kv);
}

// -----------------------------------------------------------------------------
// Test 5: Sigmoid Score-Bias Router (512E top-10, scale=3.16, bias in score space)
// -----------------------------------------------------------------------------
static void test_sigmoid_score_bias_router() {
    constexpr uint32_t E = NemoChonkTp4Engine::kExperts; // 512
    constexpr uint32_t K = NemoChonkTp4Engine::kTopK;    // 10
    constexpr float kScale = 3.16f;

    std::mt19937 rng(95007u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> logits(E), bias(E);
    for (uint32_t e = 0u; e < E; ++e) {
        logits[e] = dist(rng);
        bias[e] = dist(rng) * 0.25f;
    }
    // Adversarially boost expert 7 with a huge score bias despite moderate logit,
    // proving selection uses sigmoid(logits) + bias while weight uses unbiased sigmoid(logits)!
    logits[7] = -1.0f;
    bias[7]   = +2.5f;

    uint32_t ids[K]{};
    float wts[K]{};
    NemoChonkTp4Engine::route_topk_sigmoid_score(logits.data(), bias.data(), E, K, kScale,
                                                 /*normalize=*/true, /*bias_on_logits=*/false, ids, wts);

    // Independent FP64 reference
    std::vector<double> probs(E), sel(E);
    std::vector<uint32_t> order(E);
    for (uint32_t e = 0u; e < E; ++e) {
        probs[e] = 1.0 / (1.0 + std::exp(-double(logits[e])));
        sel[e]   = probs[e] + double(bias[e]);
        order[e] = e;
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return (sel[a] != sel[b]) ? (sel[a] > sel[b]) : (a < b);
    });
    double sum_p = 0.0;
    for (uint32_t q = 0u; q < K; ++q) sum_p += probs[order[q]];

    require_true(ids[0] == 7u, "adversarial score-biased expert 7 must rank first");
    float sum_w = 0.0f;
    float max_w_err = 0.0f;
    for (uint32_t q = 0u; q < K; ++q) {
        require_true(ids[q] == order[q], "router selected wrong expert ID");
        const double ref_w = (probs[order[q]] / (sum_p + 1e-20)) * double(kScale);
        max_w_err = std::max(max_w_err, float(std::fabs(double(wts[q]) - ref_w)));
        sum_w += wts[q];
    }
    require_true(std::fabs(sum_w - kScale) < 1e-5f, "router normalized weights must sum to 3.16f");
    require_true(max_w_err < 1e-5f, "router weight max_err >= 1e-5");

    // Verify deterministic lower-index tie-breaking when all logits and biases are identical
    std::vector<float> zero_l(E, 0.0f), zero_b(E, 0.0f);
    NemoChonkTp4Engine::route_topk_sigmoid_score(zero_l.data(), zero_b.data(), E, K, kScale,
                                                 true, false, ids, wts);
    for (uint32_t q = 0u; q < K; ++q) {
        require_true(ids[q] == q, "router tie-breaking must pick lowest indices first");
        require_true(std::fabs(wts[q] - kScale / float(K)) < 1e-5f, "router uniform weight mismatch");
    }

    std::printf("[PASS] test_sigmoid_score_bias_router (512E top-10 | sum_w=%.6f max_w_err=%.2e)\n",
                sum_w, max_w_err);
}

// -----------------------------------------------------------------------------
// Test 6: Engine Footprint & Compile-Time Interface Parity
// -----------------------------------------------------------------------------
static void test_engine_footprint_and_api() {
    require_true(sizeof(NemoChonkTp4Engine) < 16384u, "sizeof(NemoChonkTp4Engine) must be < 16384 B");
    require_true(NemoChonkTp4Engine::kLayers == 40u, "kLayers must be 40");
    require_true(NemoChonkTp4Engine::kDim == 3072u, "kDim must be 3072");
    require_true(NemoChonkTp4Engine::kStreams == 3u, "kStreams must be 3");
    require_true(NemoChonkTp4Engine::kVocab == 262144u, "kVocab must be 262144");
    require_true(NemoChonkTp4Engine::kGdpChannels == 16896u, "kGdpChannels must be 16896");
    require_true(NemoChonkTp4Engine::kExperts == 512u && NemoChonkTp4Engine::kTopK == 10u, "512E top-10");
    require_true(NemoChonkTp4Engine::kMoELatent == 768u && NemoChonkTp4Engine::kExpInterChip == 1024u, "latent/inter");
    std::printf("[PASS] test_engine_footprint_and_api (sizeof(NemoChonkTp4Engine)=%zu B < 16384 B, run_alt_engine API verified)\n",
                sizeof(NemoChonkTp4Engine));
}

} // namespace

int main() {
    test_wide_residual();
    test_gdp_householder3_vs_square128();
    test_relu2_clamp16();
    test_layernorm_and_indexer();
    test_sigmoid_score_bias_router();
    test_engine_footprint_and_api();
    std::printf("ALL NEMOCHONK MATH TESTS PASSED.\n");
    return 0;
}
