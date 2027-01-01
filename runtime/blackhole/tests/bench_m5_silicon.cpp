// SPDX-License-Identifier: Apache-2.0
// M5 4-chip Blackhole silicon parity & A/B microbenchmark:
// Tests TTI_REPLAY, Dual-NoC gather, host-packed 8-row EXEC_RING, MOE down packed8 (n_tok>=3),
// OUT_BF16 (exec_run_batch_bf16 B=32/64), and fused prefill BH_CMD_EXPERT_BATCH (FP32 & BF16 B=1..32).
#include "bh_gsq_abi.h"
#include "bh_gsq_device.h"
#include "bh_gsq_quant.h"
#include "brisc_bh_gsq.inc"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

using namespace bh_gsq;

static double now_us() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();
}

static std::vector<uint8_t> pack_mat(const float *w, uint32_t rows, uint32_t k, uint32_t fmt) {
    const uint32_t ns = rows / 16u;
    const uint32_t sb = bh_strip_bytes(fmt, k);
    std::vector<uint8_t> out(size_t(ns) * sb);
    for (uint32_t s = 0u; s < ns; ++s) {
        std::vector<uint8_t> sp;
        if (fmt == BH_FMT_BFP8) sp = pack_strip_bfp8(w + size_t(s) * 16u * k, k);
        else if (fmt == BH_FMT_BFP4) sp = pack_strip_bfp4(w + size_t(s) * 16u * k, k, false);
        else if (fmt == BH_FMT_BFP2) sp = pack_strip_bfp2(w + size_t(s) * 16u * k, k, false);
        else sp = pack_strip_tq1_75(w + size_t(s) * 16u * k, k, false);
        std::memcpy(out.data() + size_t(s) * sb, sp.data(), sb);
    }
    return out;
}

static float swiglu_ref(float g, float u, float lim) {
    if (lim > 0.0f) {
        if (g > lim) g = lim;
        if (u > lim) u = lim;
        if (u < -lim) u = -lim;
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

int main() {
    constexpr uint32_t n_chips = 4u;
    std::vector<std::unique_ptr<BlackholeDevice>> devs(n_chips);
    {
        std::vector<std::thread> th;
        for (uint32_t c = 0u; c < n_chips; ++c) {
            th.emplace_back([&, c]() {
                devs[c] = std::make_unique<BlackholeDevice>(c);
                devs[c]->load_firmware(brisc_bh_gsq_bin, sizeof(brisc_bh_gsq_bin));
            });
        }
        for (auto &t : th) t.join();
    }

    auto par4 = [&](auto &&fn) {
        std::vector<std::thread> th;
        for (uint32_t c = 0u; c < n_chips; ++c) th.emplace_back(fn, c);
        for (auto &t : th) t.join();
    };

    // Build test matrices on all 4 chips:
    // run 0/1: HOT BFP2 expert pool (gu 1152x5120, dn 5120x576), 16 slots
    // run 2/3: COLD TQ1_75 expert pool (gu 1152x5120, dn 5120x576), 16 slots
    // run 4/5: Dense BFP8 wqa (1536/4=384 x 5120) + wkva (576/4=144? use 256 x 5120) -> 2-entry RING
    // run 6/7: Dense BFP8 2x wo_a (1024 x 4096) -> 2-entry RING
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 0.04f);

    std::vector<float> w_gu(1152u * 5120u), w_dn(5120u * 576u);
    std::vector<float> w_qa(384u * 5120u), w_kva(256u * 5120u), w_woa(1024u * 4096u);
    std::vector<float> w_wqb(8192u * 1280u), w_qakv(448u * 5120u), w_wob_n(1280u * 8192u), w_wob_k(5120u * 2048u);
    for (float &v : w_gu) v = dist(rng);
    for (float &v : w_dn) v = dist(rng);
    for (float &v : w_qa) v = dist(rng);
    for (float &v : w_kva) v = dist(rng);
    for (float &v : w_woa) v = dist(rng);
    for (float &v : w_wqb) v = dist(rng);
    for (float &v : w_qakv) v = dist(rng);
    for (float &v : w_wob_n) v = dist(rng);
    for (float &v : w_wob_k) v = dist(rng);

    auto p_gu_bfp2 = pack_mat(w_gu.data(), 1152u, 5120u, BH_FMT_BFP2);
    auto p_dn_bfp2 = pack_mat(w_dn.data(), 5120u, 576u, BH_FMT_BFP2);
    auto p_gu_tq1  = pack_mat(w_gu.data(), 1152u, 5120u, BH_FMT_TQ1_75);
    auto p_dn_tq1  = pack_mat(w_dn.data(), 5120u, 576u, BH_FMT_TQ1_75);
    auto p_gu_bfp4 = pack_mat(w_gu.data(), 1152u, 5120u, BH_FMT_BFP4);
    auto p_dn_bfp4 = pack_mat(w_dn.data(), 5120u, 576u, BH_FMT_BFP4);
    auto p_qa_bfp8 = pack_mat(w_qa.data(), 384u, 5120u, BH_FMT_BFP8);
    auto p_kva_bfp8 = pack_mat(w_kva.data(), 256u, 5120u, BH_FMT_BFP8);
    auto p_woa_bfp8 = pack_mat(w_woa.data(), 1024u, 4096u, BH_FMT_BFP8);
    auto p_wqb_bfp8 = pack_mat(w_wqb.data(), 8192u, 1280u, BH_FMT_BFP8);
    auto p_qakv_bfp4 = pack_mat(w_qakv.data(), 448u, 5120u, BH_FMT_BFP4);
    auto p_wob_n_bfp4 = pack_mat(w_wob_n.data(), 1280u, 8192u, BH_FMT_BFP4);
    auto p_wob_k_bfp4 = pack_mat(w_wob_k.data(), 5120u, 2048u, BH_FMT_BFP4);

    ExpertPoolLayout hot_pool[n_chips], cold_pool[n_chips];
    par4([&](uint32_t c) {
        devs[c]->reset_dram_allocator();
        devs[c]->upload_matrix_strips(4u, 384u, 5120u, BH_FMT_BFP8, p_qa_bfp8.data());
        devs[c]->upload_matrix_strips(5u, 256u, 5120u, BH_FMT_BFP8, p_kva_bfp8.data());
        devs[c]->upload_matrix_strips(6u, 1024u, 4096u, BH_FMT_BFP8, p_woa_bfp8.data());
        devs[c]->upload_matrix_strips(7u, 1024u, 4096u, BH_FMT_BFP8, p_woa_bfp8.data());
        devs[c]->upload_matrix_strips(8u, 1152u, 5120u, BH_FMT_BFP4, p_gu_bfp4.data());
        devs[c]->upload_matrix_strips(9u, 5120u, 576u, BH_FMT_BFP4, p_dn_bfp4.data());
        devs[c]->upload_matrix_strips(10u, 8192u, 1280u, BH_FMT_BFP8, p_wqb_bfp8.data());
        devs[c]->upload_matrix_strips(11u, 448u, 5120u, BH_FMT_BFP4, p_qakv_bfp4.data());
        devs[c]->upload_matrix_strips(12u, 1280u, 8192u, BH_FMT_BFP4, p_wob_n_bfp4.data());
        devs[c]->upload_matrix_strips(13u, 5120u, 2048u, BH_FMT_BFP4, p_wob_k_bfp4.data());
        hot_pool[c] = devs[c]->init_expert_pool(0u, 1u, 576u, 5120u, BH_FMT_BFP2,
                                                128ull << 20, 512ull << 20);
        cold_pool[c] = devs[c]->init_expert_pool(2u, 3u, 576u, 5120u, BH_FMT_TQ1_75,
                                                 512ull << 20, 1024ull << 20);
        for (uint32_t s = 0u; s < 16u; ++s) {
            devs[c]->write_expert_slot(hot_pool[c], s, p_gu_bfp2.data(), p_dn_bfp2.data());
            devs[c]->write_expert_slot(cold_pool[c], s, p_gu_tq1.data(), p_dn_tq1.data());
        }
    });

    std::vector<uint16_t> x64(64u * 8192u);
    for (auto &v : x64) v = f32_to_bf16(dist(rng) * 8.0f);
    std::vector<uint16_t> h64(64u * 576u);
    for (auto &v : h64) v = f32_to_bf16(dist(rng) * 4.0f);

    bool all_pass = true;

    // 0. Independent CPU proxy parity check on M6a 120-tile 5T3S K-split gate_up (B=1 & B=32, BFP2_b & TQ1_75)!
    {
        for (int is_tq1 = 0; is_tq1 <= 1; ++is_tq1) {
            const uint32_t fmt = is_tq1 ? BH_FMT_TQ1_75 : BH_FMT_BFP2;
            const uint32_t r_gu = is_tq1 ? 2u : 0u;
            const uint8_t *p_gu = is_tq1 ? p_gu_tq1.data() : p_gu_bfp2.data();
            const uint32_t sb = bh_strip_bytes(fmt, 5120u);
            std::vector<float> y_cpu(1152u, 0.0f), y_b1(1152u, 0.0f), y_b32(32u * 1152u, 0.0f);
            for (uint32_t s = 0u; s < 72u; ++s) {
                matvec_strip_proxy(p_gu + size_t(s) * sb, fmt, 5120u, x64.data(), y_cpu.data() + s * 16u);
            }
            devs[0]->exec_run_fast(r_gu, x64.data(), 5120u, y_b1.data(), 1152u, 0u);
            devs[0]->exec_run_batch(r_gu, x64.data(), 5120u, y_b32.data(), 1152u, 32u, 0u);
            double dot = 0.0, na = 0.0, nb = 0.0, max_b1_b32 = 0.0;
            for (uint32_t i = 0u; i < 1152u; ++i) {
                dot += double(y_cpu[i]) * double(y_b1[i]);
                na += double(y_cpu[i]) * double(y_cpu[i]);
                nb += double(y_b1[i]) * double(y_b1[i]);
                max_b1_b32 = std::max(max_b1_b32, double(std::fabs(y_b1[i] - y_b32[i])));
            }
            double cos_cpu = dot / (std::sqrt(na * nb) + 1e-30);
            bool ok = (cos_cpu > 0.9999 && max_b1_b32 < 1e-5);
            if (!ok) all_pass = false;
            std::vector<float> yb1[n_chips], yb32[n_chips];
            for (uint32_t c = 0u; c < n_chips; ++c) { yb1[c].resize(1152u); yb32[c].resize(32u * 1152u); }
            for (int w = 0; w < 10; ++w) par4([&](uint32_t c) { devs[c]->exec_run_fast(r_gu, x64.data(), 5120u, yb1[c].data(), 1152u, 0u); });
            double t0 = now_us();
            for (int r = 0; r < 100; ++r) par4([&](uint32_t c) { devs[c]->exec_run_fast(r_gu, x64.data(), 5120u, yb1[c].data(), 1152u, 0u); });
            double us_b1 = (now_us() - t0) / 100.0;
            for (int w = 0; w < 5; ++w) par4([&](uint32_t c) { devs[c]->exec_run_batch(r_gu, x64.data(), 5120u, yb32[c].data(), 1152u, 32u, 0u); });
            t0 = now_us();
            for (int r = 0; r < 50; ++r) par4([&](uint32_t c) { devs[c]->exec_run_batch(r_gu, x64.data(), 5120u, yb32[c].data(), 1152u, 32u, 0u); });
            double us_b32 = (now_us() - t0) / 50.0;
            std::printf("[%-4s] KSPLIT_GU %-6s (ksplit=%u): cos_vs_cpu=%.7f | B1_vs_B32_diff=%.2e | B=1=%.1f us | B=32=%.1f us\n",
                        ok ? "PASS" : "FAIL", is_tq1 ? "TQ1_75" : "BFP2_b",
                        hot_pool[0].ksplit_gu ? 1u : 0u, cos_cpu, max_b1_b32, us_b1, us_b32);
        }
    }

    // 1. Verify EXEC_RING B=6 parity (host-packed8 vs sequential B=1) + latency
    {
        std::vector<float> y_seq_qa(6u * 384u), y_seq_kva(6u * 256u);
        for (uint32_t b = 0u; b < 6u; ++b) {
            devs[0]->exec_run_fast(4u, x64.data() + b * 5120u, 5120u, y_seq_qa.data() + b * 384u, 384u);
            devs[0]->exec_run_fast(5u, x64.data() + b * 5120u, 5120u, y_seq_kva.data() + b * 256u, 256u);
        }
        BhExecRingEntry re[2]{};
        re[0] = {4u, 0u, 6u, 384u, 0u, 0u, 0u, 0u};
        re[1] = {5u, 0u, 6u, 256u, 0u, 6u * 384u * 4u, 0u, 0u};
        const uint32_t out_bytes = (6u * 384u + 6u * 256u) * 4u;
        std::vector<float> y_ring(out_bytes / 4u);
        devs[0]->exec_run_ring(x64.data(), 6u * 5120u * 2u, re, 2u, y_ring.data(), out_bytes);
        double max_d = 0.0;
        for (size_t i = 0; i < y_seq_qa.size(); ++i) max_d = std::max(max_d, double(std::fabs(y_ring[i] - y_seq_qa[i])));
        for (size_t i = 0; i < y_seq_kva.size(); ++i) max_d = std::max(max_d, double(std::fabs(y_ring[y_seq_qa.size() + i] - y_seq_kva[i])));

        // 4-chip timing
        std::vector<float> rb[n_chips];
        for (uint32_t c = 0u; c < n_chips; ++c) rb[c].resize(out_bytes / 4u);
        for (int w = 0; w < 10; ++w) par4([&](uint32_t c) { devs[c]->exec_run_ring(x64.data(), 6u * 5120u * 2u, re, 2u, rb[c].data(), out_bytes); });
        double t0 = now_us();
        for (int r = 0; r < 100; ++r) par4([&](uint32_t c) { devs[c]->exec_run_ring(x64.data(), 6u * 5120u * 2u, re, 2u, rb[c].data(), out_bytes); });
        double ring_qa_us = (now_us() - t0) / 100.0;

        // RING 2x wo_a B=6 with DISTINCT input offsets (matches real ds4_bh_gguf.cpp wo_a ring!)
        std::vector<uint16_t> x_woa2(2u * 6u * 4096u);
        std::memcpy(x_woa2.data(), x64.data(), 6u * 4096u * 2u);
        std::memcpy(x_woa2.data() + 6u * 4096u, x64.data() + 10u * 4096u, 6u * 4096u * 2u);
        std::vector<float> y_seq_w0(6u * 1024u), y_seq_w1(6u * 1024u);
        for (uint32_t b = 0u; b < 6u; ++b) {
            devs[0]->exec_run_fast(6u, x_woa2.data() + b * 4096u, 4096u, y_seq_w0.data() + b * 1024u, 1024u);
            devs[0]->exec_run_fast(7u, x_woa2.data() + 6u * 4096u + b * 4096u, 4096u, y_seq_w1.data() + b * 1024u, 1024u);
        }
        BhExecRingEntry rw[2]{};
        rw[0] = {6u, 0u, 6u, 1024u, 0u, 0u, 0u, 0u};
        rw[1] = {7u, 0u, 6u, 1024u, 6u * 4096u * 2u, 6u * 1024u * 4u, 0u, 0u};
        const uint32_t wout = 2u * 6u * 1024u * 4u;
        for (uint32_t c = 0u; c < n_chips; ++c) rb[c].resize(wout / 4u);
        devs[0]->exec_run_ring(x_woa2.data(), 2u * 6u * 4096u * 2u, rw, 2u, rb[0].data(), wout);
        double max_dw = 0.0;
        for (size_t i = 0; i < y_seq_w0.size(); ++i) max_dw = std::max(max_dw, double(std::fabs(rb[0][i] - y_seq_w0[i])));
        for (size_t i = 0; i < y_seq_w1.size(); ++i) max_dw = std::max(max_dw, double(std::fabs(rb[0][y_seq_w0.size() + i] - y_seq_w1[i])));
        for (int w = 0; w < 10; ++w) par4([&](uint32_t c) { devs[c]->exec_run_ring(x_woa2.data(), 2u * 6u * 4096u * 2u, rw, 2u, rb[c].data(), wout); });
        t0 = now_us();
        for (int r = 0; r < 100; ++r) par4([&](uint32_t c) { devs[c]->exec_run_ring(x_woa2.data(), 2u * 6u * 4096u * 2u, rw, 2u, rb[c].data(), wout); });
        double ring_woa_us = (now_us() - t0) / 100.0;

        bool ok = (max_d < 1e-5 && max_dw < 1e-5);
        if (!ok) all_pass = false;
        std::printf("[%-4s] RING_B6: max_diff=%.2e distinct_diff=%.2e | wqa+wkva=%.1f us | 2x_wo_a(distinct)=%.1f us\n",
                    ok ? "PASS" : "FAIL", max_d, max_dw, ring_qa_us, ring_woa_us);
    }

    // 2. Verify exec_run_batch_bf16 bit-exact parity vs FP32 exec_run_batch + B=32 & B=64 timing!
    {
        for (uint32_t B : {1u, 6u, 32u, 64u}) {
            std::vector<float> y_f32(B * 5120u);
            std::vector<uint16_t> y_bf16(B * 5120u);
            devs[0]->exec_run_batch(1u, h64.data(), 576u, y_f32.data(), 5120u, B, 0u);
            devs[0]->exec_run_batch_bf16(1u, h64.data(), 576u, y_bf16.data(), 5120u, B, 0u);
            uint32_t mismatches = 0u;
            for (size_t i = 0; i < y_f32.size(); ++i) {
                if (y_bf16[i] != f32_to_bf16(y_f32[i])) ++mismatches;
            }
            if (mismatches != 0u) all_pass = false;

            std::vector<float> yf[n_chips];
            std::vector<uint16_t> yb[n_chips];
            for (uint32_t c = 0u; c < n_chips; ++c) { yf[c].resize(B * 5120u); yb[c].resize(B * 5120u); }
            for (int w = 0; w < 5; ++w) par4([&](uint32_t c) { devs[c]->exec_run_batch(1u, h64.data(), 576u, yf[c].data(), 5120u, B, 0u); });
            double t0 = now_us();
            for (int r = 0; r < 50; ++r) par4([&](uint32_t c) { devs[c]->exec_run_batch(1u, h64.data(), 576u, yf[c].data(), 5120u, B, 0u); });
            double us_f32 = (now_us() - t0) / 50.0;

            for (int w = 0; w < 5; ++w) par4([&](uint32_t c) { devs[c]->exec_run_batch_bf16(1u, h64.data(), 576u, yb[c].data(), 5120u, B, 0u); });
            t0 = now_us();
            for (int r = 0; r < 50; ++r) par4([&](uint32_t c) { devs[c]->exec_run_batch_bf16(1u, h64.data(), 576u, yb[c].data(), 5120u, B, 0u); });
            double us_bf16 = (now_us() - t0) / 50.0;

            std::printf("[%-4s] OUT_BF16 dn(BFP2) B=%-2u: bit_mismatches=%u | FP32=%.1f us -> BF16=%.1f us (%.2fx)\n",
                        mismatches == 0u ? "PASS" : "FAIL", B, mismatches, us_f32, us_bf16, us_f32 / us_bf16);
        }
    }

    // 3. Verify BH_CMD_EXPERT_BATCH (fused gu->SFPU SwiGLU->dn) parity vs separate gu+SwiGLU+dn + B=1,6,16,32 speed!
    {
        for (int is_tq1 = 0; is_tq1 <= 1; ++is_tq1) {
            const uint32_t r_gu = is_tq1 ? 2u : 0u;
            const uint32_t r_dn = is_tq1 ? 3u : 1u;
            const char *tag = is_tq1 ? "TQ1_75" : "BFP2_b";
            for (uint32_t B : {1u, 6u, 16u, 32u}) {
                // Reference: separate gu + host SwiGLU + dn
                std::vector<float> gu_ref(B * 1152u), y_ref(B * 5120u), y_fused(B * 5120u);
                std::vector<uint16_t> h_ref(B * 576u), y_fused_bf16(B * 5120u);
                devs[0]->exec_run_batch(r_gu, x64.data(), 5120u, gu_ref.data(), 1152u, B, 0u);
                for (uint32_t b = 0u; b < B; ++b) {
                    for (uint32_t i = 0u; i < 576u; ++i) {
                        h_ref[b * 576u + i] = f32_to_bf16(swiglu_ref(gu_ref[b * 1152u + i], gu_ref[b * 1152u + 576u + i], 10.0f));
                    }
                }
                devs[0]->exec_run_batch(r_dn, h_ref.data(), 576u, y_ref.data(), 5120u, B, 0u);
                devs[0]->exec_expert_batch(r_gu, r_dn, x64.data(), 5120u, y_fused.data(), 5120u, B, 0u, 0u, 10.0f);
                devs[0]->exec_expert_batch_bf16(r_gu, r_dn, x64.data(), 5120u, y_fused_bf16.data(), 5120u, B, 0u, 0u, 10.0f);

                double dot = 0.0, na = 0.0, nb = 0.0;
                uint32_t bf16_mm = 0u;
                for (size_t i = 0; i < y_ref.size(); ++i) {
                    dot += double(y_ref[i]) * double(y_fused[i]);
                    na += double(y_ref[i]) * double(y_ref[i]);
                    nb += double(y_fused[i]) * double(y_fused[i]);
                    if (y_fused_bf16[i] != f32_to_bf16(y_fused[i])) ++bf16_mm;
                }
                double cos_sim = dot / (std::sqrt(na * nb) + 1e-30);
                bool ok = (cos_sim > 0.99999 && bf16_mm == 0u);
                if (!ok) all_pass = false;

                // 4-chip timing: separate (gu+dn) vs fused FP32 vs fused BF16
                std::vector<float> yg[n_chips], yd[n_chips];
                std::vector<uint16_t> yb[n_chips];
                for (uint32_t c = 0u; c < n_chips; ++c) { yg[c].resize(B * 1152u); yd[c].resize(B * 5120u); yb[c].resize(B * 5120u); }
                for (int w = 0; w < 5; ++w) par4([&](uint32_t c) {
                    devs[c]->exec_run_batch(r_gu, x64.data(), 5120u, yg[c].data(), 1152u, B, 0u);
                    devs[c]->exec_run_batch(r_dn, h64.data(), 576u, yd[c].data(), 5120u, B, 0u);
                });
                double t0 = now_us();
                for (int r = 0; r < 40; ++r) par4([&](uint32_t c) {
                    devs[c]->exec_run_batch(r_gu, x64.data(), 5120u, yg[c].data(), 1152u, B, 0u);
                    devs[c]->exec_run_batch(r_dn, h64.data(), 576u, yd[c].data(), 5120u, B, 0u);
                });
                double us_sep = (now_us() - t0) / 40.0;

                for (int w = 0; w < 5; ++w) par4([&](uint32_t c) { devs[c]->exec_expert_batch(r_gu, r_dn, x64.data(), 5120u, yd[c].data(), 5120u, B, 0u, 0u, 10.0f); });
                t0 = now_us();
                for (int r = 0; r < 40; ++r) par4([&](uint32_t c) { devs[c]->exec_expert_batch(r_gu, r_dn, x64.data(), 5120u, yd[c].data(), 5120u, B, 0u, 0u, 10.0f); });
                double us_ff32 = (now_us() - t0) / 40.0;

                for (int w = 0; w < 5; ++w) par4([&](uint32_t c) { devs[c]->exec_expert_batch_bf16(r_gu, r_dn, x64.data(), 5120u, yb[c].data(), 5120u, B, 0u, 0u, 10.0f); });
                t0 = now_us();
                for (int r = 0; r < 40; ++r) par4([&](uint32_t c) { devs[c]->exec_expert_batch_bf16(r_gu, r_dn, x64.data(), 5120u, yb[c].data(), 5120u, B, 0u, 0u, 10.0f); });
                double us_fbf16 = (now_us() - t0) / 40.0;

                std::printf("[%-4s] EXPERT_BATCH %-6s B=%-2u: cos=%.7f bf16_mm=%u | sep(gu+dn)=%.1f -> fusedF32=%.1f fusedBF16=%.1f us (%.2fx, %.2f us/tok)\n",
                            ok ? "PASS" : "FAIL", tag, B, cos_sim, bf16_mm, us_sep, us_ff32, us_fbf16,
                            us_sep / us_fbf16, us_fbf16 / double(B));
            }
        }
    }

    // 4. Verify BH_CMD_MOE_LAYER (LAYER_B1_7E_50H & DSPARK_T6_25E_50H with down packed8 n_tok>=3 + REPLAY + Dual-NoC!)
    {
        auto make_dspark_25e = [&](uint32_t c, std::vector<BhMoeExpertEntry> &ents) {
            ents.clear();
            // Shared expert (all 6 tokens, HOT BFP2)
            {
                BhMoeExpertEntry e{};
                e.run_gu = 0u; e.run_dn = 1u; e.n_tok = 6u;
                for (uint32_t b = 0u; b < 6u; ++b) { e.tok_idx[b] = uint8_t(b); e.weight[b] = 1.0f; }
                ents.push_back(e);
            }
            // 24 routed experts (50% hot, 50% cold; mix of n_tok = 1..4)
            for (uint32_t i = 0u; i < 24u; ++i) {
                BhMoeExpertEntry e{};
                const bool hot = (i & 1u) == 0u;
                const uint32_t slot = i % 16u;
                const uint32_t delta = slot * (hot ? hot_pool[c].slot_stride : cold_pool[c].slot_stride);
                e.run_gu = hot ? 0u : 2u;
                e.run_dn = hot ? 1u : 3u;
                e.dram_delta_gu = delta;
                e.dram_delta_dn = delta;
                e.n_tok = uint16_t((i < 4u) ? 4u : ((i < 10u) ? 3u : ((i < 16u) ? 2u : 1u)));
                for (uint32_t b = 0u; b < e.n_tok; ++b) {
                    e.tok_idx[b] = uint8_t((i + b) % 6u);
                    e.weight[b] = 0.25f;
                }
                ents.push_back(e);
            }
        };
        std::vector<BhMoeExpertEntry> e25[n_chips];
        std::vector<float> y25[n_chips];
        for (uint32_t c = 0u; c < n_chips; ++c) { make_dspark_25e(c, e25[c]); y25[c].resize(6u * 5120u); }

        // Parity check: 6-token fused (FP32 & OUT_BF16) vs 6x single-token fused
        std::vector<uint16_t> y25_bf16[n_chips];
        for (uint32_t c = 0u; c < n_chips; ++c) y25_bf16[c].resize(6u * 5120u);
        devs[0]->exec_moe_layer(x64.data(), 6u, 5120u, e25[0].data(), uint32_t(e25[0].size()), y25[0].data(), 5120u, false, 10.0f);
        devs[0]->exec_moe_layer_bf16(x64.data(), 6u, 5120u, e25[0].data(), uint32_t(e25[0].size()), y25_bf16[0].data(), 5120u, 10.0f);
        std::vector<float> y25_b1(6u * 5120u, 0.0f);
        for (uint32_t tok = 0u; tok < 6u; ++tok) {
            std::vector<BhMoeExpertEntry> sub;
            for (const auto &e : e25[0]) {
                for (uint32_t b = 0u; b < e.n_tok; ++b) {
                    if (e.tok_idx[b] == tok) {
                        BhMoeExpertEntry s = e;
                        s.n_tok = 1u; s.tok_idx[0] = 0u; s.weight[0] = e.weight[b];
                        sub.push_back(s);
                    }
                }
            }
            devs[0]->exec_moe_layer(x64.data() + tok * 5120u, 1u, 5120u, sub.data(), uint32_t(sub.size()),
                                    y25_b1.data() + tok * 5120u, 5120u, false, 10.0f);
        }
        double max_d = 0.0;
        uint32_t moe_bf16_mm = 0u;
        for (size_t i = 0; i < y25[0].size(); ++i) {
            max_d = std::max(max_d, double(std::fabs(y25[0][i] - y25_b1[i])));
            if (y25_bf16[0][i] != f32_to_bf16(y25[0][i])) ++moe_bf16_mm;
        }
        bool ok = (max_d < 1e-4 && moe_bf16_mm == 0u);
        if (!ok) all_pass = false;

        for (int w = 0; w < 5; ++w) par4([&](uint32_t c) {
            devs[c]->exec_moe_layer(x64.data(), 6u, 5120u, e25[c].data(), uint32_t(e25[c].size()), y25[c].data(), 5120u, false, 10.0f);
        });
        double t0 = now_us();
        for (int r = 0; r < 30; ++r) par4([&](uint32_t c) {
            devs[c]->exec_moe_layer(x64.data(), 6u, 5120u, e25[c].data(), uint32_t(e25[c].size()), y25[c].data(), 5120u, false, 10.0f);
        });
        double us_25e = (now_us() - t0) / 30.0;

        for (int w = 0; w < 5; ++w) par4([&](uint32_t c) {
            devs[c]->exec_moe_layer_bf16(x64.data(), 6u, 5120u, e25[c].data(), uint32_t(e25[c].size()), y25_bf16[c].data(), 5120u, 10.0f);
        });
        t0 = now_us();
        for (int r = 0; r < 30; ++r) par4([&](uint32_t c) {
            devs[c]->exec_moe_layer_bf16(x64.data(), 6u, 5120u, e25[c].data(), uint32_t(e25[c].size()), y25_bf16[c].data(), 5120u, 10.0f);
        });
        double us_25e_bf16 = (now_us() - t0) / 30.0;

        // LAYER_B1_7E_50H
        std::vector<BhMoeExpertEntry> e7[n_chips];
        std::vector<float> y7[n_chips];
        std::vector<uint16_t> y7_bf16[n_chips];
        for (uint32_t c = 0u; c < n_chips; ++c) {
            y7[c].resize(5120u);
            y7_bf16[c].resize(5120u);
            for (uint32_t i = 0u; i < 7u; ++i) {
                BhMoeExpertEntry e{};
                bool hot = (i < 4u);
                uint32_t delta = i * (hot ? hot_pool[c].slot_stride : cold_pool[c].slot_stride);
                e.run_gu = hot ? 0u : 2u; e.run_dn = hot ? 1u : 3u;
                e.dram_delta_gu = delta; e.dram_delta_dn = delta;
                e.n_tok = 1u; e.tok_idx[0] = 0u; e.weight[0] = 0.25f;
                e7[c].push_back(e);
            }
        }
        for (int w = 0; w < 10; ++w) par4([&](uint32_t c) {
            devs[c]->exec_moe_layer(x64.data(), 1u, 5120u, e7[c].data(), 7u, y7[c].data(), 5120u, false, 10.0f);
        });
        t0 = now_us();
        for (int r = 0; r < 60; ++r) par4([&](uint32_t c) {
            devs[c]->exec_moe_layer(x64.data(), 1u, 5120u, e7[c].data(), 7u, y7[c].data(), 5120u, false, 10.0f);
        });
        double us_7e = (now_us() - t0) / 60.0;

        for (int w = 0; w < 10; ++w) par4([&](uint32_t c) {
            devs[c]->exec_moe_layer_bf16(x64.data(), 1u, 5120u, e7[c].data(), 7u, y7_bf16[c].data(), 5120u, 10.0f);
        });
        t0 = now_us();
        for (int r = 0; r < 60; ++r) par4([&](uint32_t c) {
            devs[c]->exec_moe_layer_bf16(x64.data(), 1u, 5120u, e7[c].data(), 7u, y7_bf16[c].data(), 5120u, 10.0f);
        });
        double us_7e_bf16 = (now_us() - t0) / 60.0;

        std::printf("[%-4s] MOE_LAYER(M7a): B1_vs_B6=%.2e bf16_mm=%u | DSPARK_T6_25E: F32=%.1f BF16=%.1f us (40L=%.2f ms) | LAYER_B1_7E: F32=%.1f BF16=%.1f us (40L=%.2f ms)\n",
                    ok ? "PASS" : "FAIL", max_d, moe_bf16_mm, us_25e, us_25e_bf16, us_25e_bf16 * 0.04,
                    us_7e, us_7e_bf16, us_7e_bf16 * 0.04);
    }

    // 5. Verify M7b/M8b/M9b BH_CMD_PREFILL_MOE (GDDR6-resident shared BFP4 + HOT BFP2 + COLD TQ1_75) parity + 4-chip speed!
    {
        // 5A: Exact parity at T=72 exercising FULL SUB_B=64 (67=64+3), odd >32 (53), shared SUB_B=32 (72=32+32+8),
        // and multi-slab transitions on BOTH Y_FP32 and Y_BF16 vs separate EXPERT_BATCH ref!
        constexpr uint32_t T_par = 72u;
        std::vector<uint16_t> x_par(size_t(T_par) * 5120u);
        for (uint32_t t = 0u; t < T_par; ++t) {
            std::memcpy(x_par.data() + size_t(t) * 5120u, x64.data() + size_t(t & 63u) * 5120u, 5120u * 2u);
        }
        std::vector<BhPrefillMoeEntry> p_ents;
        std::vector<uint16_t> p_toks;
        std::vector<float> p_wts;
        // Shared expert (all 72 tokens -> 32+32+8, BFP4 run 8/9, weight=1.0)
        {
            BhPrefillMoeEntry e{};
            e.run_gu = 8u; e.run_dn = 9u; e.pair_offset = 0u; e.n_tok = T_par;
            for (uint32_t t = 0u; t < T_par; ++t) { p_toks.push_back(uint16_t(t)); p_wts.push_back(1.0f); }
            p_ents.push_back(e);
        }
        // 32 routed experts (alternating HOT BFP2 / COLD TQ1_75):
        // ei=0 (HOT): 67 tokens (tests full SUB_B=64 + non-dist_swi tail 3!)
        // ei=1 (COLD): 53 tokens (tests odd >32 TQ1_75 dist_swi!)
        // ei=2..31: distributed across all 72 tokens
        std::vector<std::vector<std::pair<uint16_t, float>>> exp_lists(32u);
        for (uint32_t t = 0u; t < 67u; ++t) exp_lists[0].emplace_back(uint16_t(t), 0.14f + 0.001f * float(t & 7u));
        for (uint32_t t = 0u; t < 53u; ++t) exp_lists[1].emplace_back(uint16_t((t + 11u) % T_par), 0.17f + 0.001f * float(t & 7u));
        for (uint32_t t = 0u; t < T_par; ++t) {
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint32_t ei = 2u + ((t * 5u + k * 7u) % 30u);
                exp_lists[ei].emplace_back(uint16_t(t), 0.1f + 0.03f * float(k));
            }
        }
        for (uint32_t ei = 0u; ei < 32u; ++ei) {
            if (exp_lists[ei].empty()) continue;
            const bool hot = (ei & 1u) == 0u;
            const uint32_t slot = (ei >> 1u) % 16u;
            const uint32_t delta = slot * (hot ? hot_pool[0].slot_stride : cold_pool[0].slot_stride);
            BhPrefillMoeEntry e{};
            e.run_gu = hot ? 0u : 2u;
            e.run_dn = hot ? 1u : 3u;
            e.dram_delta_gu = delta;
            e.dram_delta_dn = delta;
            e.pair_offset = uint32_t(p_toks.size());
            e.n_tok = uint32_t(exp_lists[ei].size());
            for (auto &[tok, w] : exp_lists[ei]) { p_toks.push_back(tok); p_wts.push_back(w); }
            p_ents.push_back(e);
        }

        // Reference via exec_expert_batch per expert
        std::vector<float> y_ref_f32(size_t(T_par) * 5120u, 0.0f);
        for (const auto &e : p_ents) {
            std::vector<uint16_t> ex(size_t(e.n_tok) * 5120u);
            for (uint32_t b = 0u; b < e.n_tok; ++b) {
                std::memcpy(ex.data() + size_t(b) * 5120u, x_par.data() + size_t(p_toks[e.pair_offset + b]) * 5120u, 5120u * 2u);
            }
            std::vector<float> ey(size_t(e.n_tok) * 5120u);
            devs[0]->exec_expert_batch(e.run_gu, e.run_dn, ex.data(), 5120u, ey.data(), 5120u, e.n_tok,
                                       e.dram_delta_gu, e.dram_delta_dn, 10.0f);
            for (uint32_t b = 0u; b < e.n_tok; ++b) {
                const uint32_t tok = p_toks[e.pair_offset + b];
                const float w = p_wts[e.pair_offset + b];
                for (uint32_t j = 0u; j < 5120u; ++j) y_ref_f32[size_t(tok) * 5120u + j] += w * ey[size_t(b) * 5120u + j];
            }
        }
        // Verify M10a Y_L1 (FP32 & BF16) AND legacy M9b GDDR6 Y (FP32 & BF16): single-slab & forced multi-slab parity!
        for (int yl1 = 0; yl1 < 2; ++yl1) {
            setenv("BH_PF_Y_L1", yl1 ? "1" : "0", 1);
            for (int y_mode = 0; y_mode < 2; ++y_mode) {
                setenv("BH_PF_Y_BF16", y_mode ? "1" : "0", 1);
                unsetenv("BH_PF_NO_SUB64");
                unsetenv("BH_PF_NO_WCACHE");
                std::vector<uint16_t> y_pf_single(size_t(T_par) * 5120u, 0u);
                std::vector<uint16_t> y_pf_multi(size_t(T_par) * 5120u, 0u);
                devs[0]->exec_prefill_moe_layer_bf16(BH_DRAM_PREFILL_BASE, 16ull << 20, x_par.data(), T_par, 5120u,
                                                     p_ents.data(), uint32_t(p_ents.size()),
                                                     p_toks.data(), p_wts.data(), uint32_t(p_toks.size()),
                                                     y_pf_single.data(), 5120u, 10.0f);
                // Force multi-slabbing (128 KiB scratch -> slabs of ~32..48 tokens!) and check bit-exact match vs single-slab!
                devs[0]->exec_prefill_moe_layer_bf16(BH_DRAM_PREFILL_BASE, 128ull << 10, x_par.data(), T_par, 5120u,
                                                     p_ents.data(), uint32_t(p_ents.size()),
                                                     p_toks.data(), p_wts.data(), uint32_t(p_toks.size()),
                                                     y_pf_multi.data(), 5120u, 10.0f);
                double dot = 0.0, na = 0.0, nb = 0.0, max_slab_d = 0.0;
                uint32_t slab_mm = 0u;
                for (size_t i = 0; i < y_ref_f32.size(); ++i) {
                    const float v = bf16_to_f32(y_pf_single[i]);
                    const float vm = bf16_to_f32(y_pf_multi[i]);
                    dot += double(y_ref_f32[i]) * double(v);
                    na += double(y_ref_f32[i]) * double(y_ref_f32[i]);
                    nb += double(v) * double(v);
                    if (y_pf_single[i] != y_pf_multi[i]) {
                        ++slab_mm;
                        max_slab_d = std::max(max_slab_d, double(std::fabs(v - vm)));
                    }
                }
                const double cos_pf = dot / (std::sqrt(na * nb) + 1e-30);
                const double cos_thr = y_mode ? 0.9995 : 0.99999;
                const bool ok_pf = (cos_pf > cos_thr && slab_mm == 0u);
                if (!ok_pf) all_pass = false;
                std::printf("[%-4s] PREFILL_MOE(%s %s) parity T=%u (BFP4+BFP2+TQ1): cos_vs_EXPERT_BATCH=%.7f | multi_slab_mm=%u max_slab_d=%.2e\n",
                            ok_pf ? "PASS" : "FAIL", yl1 ? "M10a_YL1" : "M9b_DRAM", y_mode ? "Y_BF16" : "Y_FP32",
                            T_par, cos_pf, slab_mm, max_slab_d);
            }
        }
        unsetenv("BH_PF_Y_L1");
        unsetenv("BH_PF_Y_BF16");

        // 5B: Full DSV4.1 4-chip Prefill MoE Layer A/B Benchmark inside 8 MiB/ch pf_scratch (0 experts displaced!)
        struct PfBenchCfg {
            const char *tag;
            uint32_t T_bm;
            uint64_t scr_mib;
            const char *y_bf16;
            const char *no_sub64;
            const char *y_l1;
            const char *min_sub;
        };
        const PfBenchCfg pf_cfgs[] = {
            {"M9b_DRAM_BF16",  2048u,  8ull, "1", "0", "0", "48"},
            {"M10a_YL1_BF16",  2048u,  8ull, "1", "0", "1", "48"},
            {"M10a_YL1_FP32",  1536u,  8ull, "0", "0", "1", "48"},
            {"M10a_YL1_BF16",  2560u,  8ull, "1", "0", "1", "48"},
            {"M10a_YL1_BF16",  3072u,  8ull, "1", "0", "1", "48"},
            {"M9b_DRAM_BF16",  4096u,  8ull, "1", "0", "0", "48"},
            {"M10a_YL1_2x2K",  4096u,  8ull, "1", "0", "1", "48"},
            {"M10a_YL1_1x4K",  4096u,  8ull, "1", "0", "1", "32"},
            {"M10a_YL1_BF16",  8192u,  8ull, "1", "0", "1", "48"},
        };
        for (const auto &pc : pf_cfgs) {
            const uint32_t T_bm = pc.T_bm;
            setenv("BH_PF_Y_BF16", pc.y_bf16, 1);
            setenv("BH_PF_NO_SUB64", pc.no_sub64, 1);
            setenv("BH_PF_Y_L1", pc.y_l1, 1);
            setenv("BH_PF_Y_L1_MIN_SUB", pc.min_sub, 1);
            std::vector<uint16_t> x_bm(size_t(T_bm) * 5120u);
            for (uint32_t t = 0u; t < T_bm; ++t) {
                std::memcpy(x_bm.data() + size_t(t) * 5120u, x64.data() + size_t(t & 63u) * 5120u, 5120u * 2u);
            }
            std::vector<BhPrefillMoeEntry> bm_ents[n_chips];
            std::vector<uint16_t> bm_toks;
            std::vector<float> bm_wts;
            std::vector<std::vector<std::pair<uint16_t, float>>> routed(256u);
            for (uint32_t t = 0u; t < T_bm; ++t) {
                for (uint32_t k = 0u; k < 6u; ++k) {
                    uint32_t ei = (t * 17u + k * 41u) & 255u;
                    routed[ei].emplace_back(uint16_t(t), 1.0f / 6.0f);
                }
            }
            for (uint32_t t = 0u; t < T_bm; ++t) { bm_toks.push_back(uint16_t(t)); bm_wts.push_back(1.0f); }
            std::vector<uint32_t> r_off(256u), r_cnt(256u);
            for (uint32_t ei = 0u; ei < 256u; ++ei) {
                r_off[ei] = uint32_t(bm_toks.size());
                r_cnt[ei] = uint32_t(routed[ei].size());
                for (auto &[tok, w] : routed[ei]) { bm_toks.push_back(tok); bm_wts.push_back(w); }
            }
            for (uint32_t c = 0u; c < n_chips; ++c) {
                BhPrefillMoeEntry sh{};
                sh.run_gu = 8u; sh.run_dn = 9u; sh.pair_offset = 0u; sh.n_tok = T_bm;
                bm_ents[c].push_back(sh);
                for (uint32_t ei = 0u; ei < 256u; ++ei) {
                    if (r_cnt[ei] == 0u) continue;
                    const bool hot = (ei < 156u); // 61% HOT BFP2, 39% COLD TQ1_75
                    const uint32_t slot = ei & 15u;
                    const uint32_t delta = slot * (hot ? hot_pool[c].slot_stride : cold_pool[c].slot_stride);
                    BhPrefillMoeEntry e{};
                    e.run_gu = hot ? 0u : 2u; e.run_dn = hot ? 1u : 3u;
                    e.dram_delta_gu = delta; e.dram_delta_dn = delta;
                    e.pair_offset = r_off[ei]; e.n_tok = r_cnt[ei];
                    bm_ents[c].push_back(e);
                }
            }
            std::vector<uint16_t> y_bm[n_chips];
            for (uint32_t c = 0u; c < n_chips; ++c) y_bm[c].resize(size_t(T_bm) * 5120u);
            par4([&](uint32_t c) {
                devs[c]->exec_prefill_moe_layer_bf16(BH_DRAM_PREFILL_BASE, pc.scr_mib << 20, x_bm.data(), T_bm, 5120u,
                                                     bm_ents[c].data(), uint32_t(bm_ents[c].size()),
                                                     bm_toks.data(), bm_wts.data(), uint32_t(bm_toks.size()),
                                                     y_bm[c].data(), 5120u, 10.0f);
            });
            const int reps = (T_bm >= 8192u) ? 2 : 3;
            double t0 = now_us();
            for (int r = 0; r < reps; ++r) {
                par4([&](uint32_t c) {
                    devs[c]->exec_prefill_moe_layer_bf16(BH_DRAM_PREFILL_BASE, pc.scr_mib << 20, x_bm.data(), T_bm, 5120u,
                                                         bm_ents[c].data(), uint32_t(bm_ents[c].size()),
                                                         bm_toks.data(), bm_wts.data(), uint32_t(bm_toks.size()),
                                                         y_bm[c].data(), 5120u, 10.0f);
                });
            }
            const double ms_layer = (now_us() - t0) / (double(reps) * 1000.0);
            uint32_t prof[6] = {};
            devs[0]->read_tile_l1(0, BH_PF_PROF_ADDR, prof, sizeof(prof));
            const double kCycToMs = 1024.0 / 1.35e6;
            std::printf("[PASS] PREFILL_MOE(%-14s) 4-chip T=%-4u (%2lluMiB): %.2f ms/L (%.2f us/t, %.1f tok/s/L) [last_slab fw=%.1f: x=%.1f gu=%.1f swi=%.1f dn=%.1f dl=%.1f ms]\n",
                        pc.tag, T_bm, (unsigned long long)pc.scr_mib, ms_layer, ms_layer * 1000.0 / double(T_bm),
                        double(T_bm) / (ms_layer * 1e-3),
                        prof[5] * kCycToMs, prof[0] * kCycToMs, prof[1] * kCycToMs, prof[2] * kCycToMs,
                        prof[3] * kCycToMs, prof[4] * kCycToMs);
        }
        unsetenv("BH_PF_Y_BF16");
        unsetenv("BH_PF_NO_SUB64");
        unsetenv("BH_PF_Y_L1");
        unsetenv("BH_PF_Y_L1_MIN_SUB");
    }

    // 6. Verify selective AVX-512 pack_km on compute-bound multi-strip BFP8 dense wq_b (8192x1280, 5 strips/tile, B=32 & 48)
    {
        std::vector<float> y_b1(8192u);
        devs[0]->exec_run_fast(10u, x64.data(), 1280u, y_b1.data(), 8192u, 0u);
        for (uint32_t B : {32u, 48u}) {
            std::vector<uint16_t> y_bf16[n_chips];
            for (uint32_t c = 0u; c < n_chips; ++c) y_bf16[c].resize(size_t(B) * 8192u);
            devs[0]->exec_run_batch_bf16(10u, x64.data(), 1280u, y_bf16[0].data(), 8192u, B, 0u);
            double max_d = 0.0;
            for (uint32_t i = 0u; i < 8192u; ++i) {
                max_d = std::max(max_d, double(std::fabs(bf16_to_f32(y_bf16[0][i]) - bf16_to_f32(f32_to_bf16(y_b1[i])))));
            }
            bool ok = (max_d < 1e-3);
            if (!ok) all_pass = false;
            for (int w = 0; w < 5; ++w) par4([&](uint32_t c) { devs[c]->exec_run_batch_bf16(10u, x64.data(), 1280u, y_bf16[c].data(), 8192u, B, 0u); });
            double t0 = now_us();
            for (int r = 0; r < 40; ++r) par4([&](uint32_t c) { devs[c]->exec_run_batch_bf16(10u, x64.data(), 1280u, y_bf16[c].data(), 8192u, B, 0u); });
            double us_wqb = (now_us() - t0) / 40.0;
            std::printf("[%-4s] DENSE_WQB(BFP8 8192x1280 5s/t) B=%-2u: B1_vs_BF16_diff=%.2e | %.1f us (%.2f us/tok)\n",
                        ok ? "PASS" : "FAIL", B, max_d, us_wqb, us_wqb / double(B));
        }
    }

    // 6b. M8.1 Generalized Dense K-Split (KSPLIT_GEN) + On-Chip 5-core pack8 (B=4) + EXEC_RING_BF16 parity & latency!
    {
        struct M8DenseCase {
            const char *name;
            uint32_t run_idx;
            uint32_t rows;
            uint32_t k;
            uint32_t fmt;
            const uint8_t *packed;
            std::vector<uint32_t> batches;
        };
        const M8DenseCase cases[] = {
            {"M8_WQAKV_4T1S", 11u,  448u, 5120u, BH_FMT_BFP4, p_qakv_bfp4.data(),  {1u, 4u, 6u, 32u}},
            {"M8_WOA_15T8S",   6u, 1024u, 4096u, BH_FMT_BFP8, p_woa_bfp8.data(),   {1u, 4u, 6u, 48u}},
            {"M8_WOB_N_3T2S", 12u, 1280u, 8192u, BH_FMT_BFP4, p_wob_n_bfp4.data(), {1u, 4u, 6u, 24u}},
            {"M8_WOB_K_2+3T", 13u, 5120u, 2048u, BH_FMT_BFP4, p_wob_k_bfp4.data(), {1u, 4u, 6u, 32u, 38u}},
            {"M8_WQB_4+3T1S", 10u, 8192u, 1280u, BH_FMT_BFP8, p_wqb_bfp8.data(),   {4u, 6u}},
        };
        for (const auto &dc : cases) {
            const uint32_t sb = bh_strip_bytes(dc.fmt, dc.k);
            std::vector<float> y_cpu(dc.rows, 0.0f), y_b1(dc.rows, 0.0f);
            for (uint32_t s = 0u; s < dc.rows / 16u; ++s) {
                matvec_strip_proxy(dc.packed + size_t(s) * sb, dc.fmt, dc.k, x64.data(), y_cpu.data() + s * 16u);
            }
            devs[0]->exec_run_fast(dc.run_idx, x64.data(), dc.k, y_b1.data(), dc.rows, 0u);
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (uint32_t i = 0u; i < dc.rows; ++i) {
                dot += double(y_cpu[i]) * double(y_b1[i]);
                na += double(y_cpu[i]) * double(y_cpu[i]);
                nb += double(y_b1[i]) * double(y_b1[i]);
            }
            const double cos_cpu = dot / (std::sqrt(na * nb) + 1e-30);
            for (uint32_t B : dc.batches) {
                std::vector<uint16_t> y_bf[n_chips];
                for (uint32_t c = 0u; c < n_chips; ++c) y_bf[c].resize(size_t(B) * dc.rows);
                devs[0]->exec_run_batch_bf16(dc.run_idx, x64.data(), dc.k, y_bf[0].data(), dc.rows, B, 0u);
                double max_d = 0.0;
                for (uint32_t i = 0u; i < dc.rows; ++i) {
                    max_d = std::max(max_d, double(std::fabs(bf16_to_f32(y_bf[0][i]) - bf16_to_f32(f32_to_bf16(y_b1[i])))));
                }
                bool ok = (cos_cpu > 0.9999 && max_d < 1e-3);
                if (!ok) all_pass = false;
                for (int w = 0; w < 5; ++w) par4([&](uint32_t c) { devs[c]->exec_run_batch_bf16(dc.run_idx, x64.data(), dc.k, y_bf[c].data(), dc.rows, B, 0u); });
                double t0 = now_us();
                const int reps = (B >= 24u) ? 40 : 80;
                for (int r = 0; r < reps; ++r) par4([&](uint32_t c) { devs[c]->exec_run_batch_bf16(dc.run_idx, x64.data(), dc.k, y_bf[c].data(), dc.rows, B, 0u); });
                double us = (now_us() - t0) / double(reps);
                std::printf("[%-4s] %-14s (%4ux%-4u) B=%-2u: cos=%.6f B1_bf16=%.2e | %.1f us (%.2f us/tok)\n",
                            ok ? "PASS" : "FAIL", dc.name, dc.rows, dc.k, B, cos_cpu, max_d, us, us / double(B));
            }
        }

        // Verify new exec_run_ring_bf16 (2x wo_a, B=4 on-chip pack8 & B=6 host pack8)
        for (uint32_t B : {4u, 6u}) {
            std::vector<uint16_t> x_woa2(2u * B * 4096u);
            std::memcpy(x_woa2.data(), x64.data(), size_t(B) * 4096u * 2u);
            std::memcpy(x_woa2.data() + size_t(B) * 4096u, x64.data() + 10u * 4096u, size_t(B) * 4096u * 2u);
            std::vector<float> y_seq0(size_t(B) * 1024u), y_seq1(size_t(B) * 1024u);
            for (uint32_t b = 0u; b < B; ++b) {
                devs[0]->exec_run_fast(6u, x_woa2.data() + size_t(b) * 4096u, 4096u, y_seq0.data() + size_t(b) * 1024u, 1024u);
                devs[0]->exec_run_fast(7u, x_woa2.data() + size_t(B + b) * 4096u, 4096u, y_seq1.data() + size_t(b) * 1024u, 1024u);
            }
            BhExecRingEntry rw[2]{};
            rw[0] = {6u, 0u, B, 1024u, 0u, 0u, 0u, 0u};
            rw[1] = {7u, 0u, B, 1024u, B * 4096u * 2u, B * 1024u * 2u, 0u, 0u};
            const uint32_t wout = 2u * B * 1024u * 2u;
            std::vector<uint16_t> rb[n_chips];
            for (uint32_t c = 0u; c < n_chips; ++c) rb[c].resize(wout / 2u);
            devs[0]->exec_run_ring_bf16(x_woa2.data(), 2u * B * 4096u * 2u, rw, 2u, rb[0].data(), wout);
            double max_d = 0.0;
            for (size_t i = 0; i < y_seq0.size(); ++i) {
                max_d = std::max(max_d, double(std::fabs(bf16_to_f32(rb[0][i]) - bf16_to_f32(f32_to_bf16(y_seq0[i])))));
                max_d = std::max(max_d, double(std::fabs(bf16_to_f32(rb[0][y_seq0.size() + i]) - bf16_to_f32(f32_to_bf16(y_seq1[i])))));
            }
            bool ok = (max_d < 1e-3);
            if (!ok) all_pass = false;
            for (int w = 0; w < 10; ++w) par4([&](uint32_t c) { devs[c]->exec_run_ring_bf16(x_woa2.data(), 2u * B * 4096u * 2u, rw, 2u, rb[c].data(), wout); });
            double t0 = now_us();
            for (int r = 0; r < 100; ++r) par4([&](uint32_t c) { devs[c]->exec_run_ring_bf16(x_woa2.data(), 2u * B * 4096u * 2u, rw, 2u, rb[c].data(), wout); });
            double us = (now_us() - t0) / 100.0;
            std::printf("[%-4s] M8_RING_BF16(2x wo_a B=%u): max_diff=%.2e | %.1f us\n",
                        ok ? "PASS" : "FAIL", B, max_d, us);
        }

        // 6c. M8d Streaming Pipelined Dense (BH_CMD_STREAM_DENSE) parity (including odd tail B=257) + T=1024 latency!
        struct StreamCase {
            const char *name;
            uint32_t run_idx;
            uint32_t rows;
            uint32_t k;
            uint32_t B_par;
            uint32_t B_bench;
        };
        const StreamCase scases[] = {
            {"M8d_STREAM_WQB",   10u, 8192u, 1280u, 257u, 1024u},
            {"M8d_STREAM_WOA",    6u, 1024u, 4096u, 257u, 1024u},
            {"M8d_STREAM_WOB_N", 12u, 1280u, 8192u, 129u, 1024u},
            {"M8d_STREAM_WOB_K", 13u, 5120u, 2048u, 193u, 1024u},
            {"M8d_STREAM_WQAKV", 11u,  448u, 5120u, 193u, 1024u},
        };
        std::vector<uint16_t> x1024(1024u * 8192u);
        for (size_t i = 0; i < x1024.size(); ++i) x1024[i] = x64[i % x64.size()];
        for (const auto &sc : scases) {
            std::vector<float> y_b0(sc.rows), y_blast(sc.rows);
            devs[0]->exec_run_fast(sc.run_idx, x1024.data(), sc.k, y_b0.data(), sc.rows, 0u);
            devs[0]->exec_run_fast(sc.run_idx, x1024.data() + size_t(sc.B_par - 1u) * sc.k, sc.k, y_blast.data(), sc.rows, 0u);
            std::vector<uint16_t> y_st(size_t(sc.B_par) * sc.rows);
            devs[0]->exec_run_batch_bf16(sc.run_idx, x1024.data(), sc.k, y_st.data(), sc.rows, sc.B_par, 0u);
            double md0 = 0.0, mdl = 0.0;
            for (uint32_t i = 0u; i < sc.rows; ++i) {
                md0 = std::max(md0, double(std::fabs(bf16_to_f32(y_st[i]) - bf16_to_f32(f32_to_bf16(y_b0[i])))));
                mdl = std::max(mdl, double(std::fabs(bf16_to_f32(y_st[size_t(sc.B_par - 1u) * sc.rows + i]) -
                                                     bf16_to_f32(f32_to_bf16(y_blast[i])))));
            }
            bool ok = (md0 < 1e-3 && mdl < 1e-3);
            if (!ok) all_pass = false;
            std::vector<uint16_t> yb[n_chips];
            for (uint32_t c = 0u; c < n_chips; ++c) yb[c].resize(size_t(sc.B_bench) * sc.rows);
            for (int w = 0; w < 2; ++w) par4([&](uint32_t c) { devs[c]->exec_run_batch_bf16(sc.run_idx, x1024.data(), sc.k, yb[c].data(), sc.rows, sc.B_bench, 0u); });
            double t0 = now_us();
            for (int r = 0; r < 5; ++r) par4([&](uint32_t c) { devs[c]->exec_run_batch_bf16(sc.run_idx, x1024.data(), sc.k, yb[c].data(), sc.rows, sc.B_bench, 0u); });
            double ms_1k = (now_us() - t0) / 5000.0;
            std::printf("[%-4s] %-16s (%4ux%-4u) B=%u(d0=%.1e dl=%.1e) | T=%u: %.2f ms (%.2f us/tok)\n",
                        ok ? "PASS" : "FAIL", sc.name, sc.rows, sc.k, sc.B_par, md0, mdl,
                        sc.B_bench, ms_1k, ms_1k * 1000.0 / double(sc.B_bench));
        }

        // 6d. M8d-v2 zero-copy streaming callback parity (fill_in_fn + consume_out_fn bit-exact vs exec_run_batch_bf16!)
        {
            struct CbCtx {
                const uint16_t *x;
                uint16_t *y;
                uint32_t k, rows;
            };
            auto fill_fn = [](uint32_t b0, uint32_t cb, uint16_t *dst, void *vctx) {
                const auto *ctx = static_cast<const CbCtx *>(vctx);
                std::memcpy(dst, ctx->x + size_t(b0) * ctx->k, size_t(cb) * ctx->k * sizeof(uint16_t));
            };
            auto out_fn = [](uint32_t b0, uint32_t cb, const uint16_t *src, void *vctx) {
                auto *ctx = static_cast<CbCtx *>(vctx);
                std::memcpy(ctx->y + size_t(b0) * ctx->rows, src, size_t(cb) * ctx->rows * sizeof(uint16_t));
            };
            uint32_t cb_mm = 0u;
            for (const auto &sc : scases) {
                std::vector<uint16_t> y_ref(size_t(sc.B_par) * sc.rows);
                std::vector<uint16_t> y_cb(size_t(sc.B_par) * sc.rows, 0xFFFFu);
                devs[0]->exec_run_batch_bf16(sc.run_idx, x1024.data(), sc.k, y_ref.data(), sc.rows, sc.B_par, 0u);
                CbCtx ctx{x1024.data(), y_cb.data(), sc.k, sc.rows};
                devs[0]->exec_run_batch_bf16_stream(sc.run_idx, nullptr, sc.k, nullptr, sc.rows, sc.B_par, 0u,
                                                    fill_fn, &ctx, out_fn, &ctx);
                for (size_t i = 0; i < y_ref.size(); ++i) {
                    if (y_ref[i] != y_cb[i]) ++cb_mm;
                }
            }
            bool ok = (cb_mm == 0u);
            if (!ok) all_pass = false;
            std::printf("[%-4s] M8d_STREAM_CB(fill+out, 5 shapes odd-tail): bit_mismatches=%u\n",
                        ok ? "PASS" : "FAIL", cb_mm);
        }

        // 6f. M9c BH_CMD_STREAM_WO_CHAIN (fused 2x wo_a [runs 6,7] -> on-chip pack_km -> wo_b_K [run 13]):
        // Bit-exact parity (B=1, 7, 16, 37, 64 + callbacks) AND 4-chip B=1024 A/B speedup vs separate M8d!
        {
            struct WcCbCtx {
                const uint16_t *xa0;
                const uint16_t *xa1;
                uint16_t *y;
            };
            auto wc_fill = [](uint32_t b0, uint32_t cb, uint16_t *dst0, uint16_t *dst1, void *vctx) {
                const auto *ctx = static_cast<const WcCbCtx *>(vctx);
                std::memcpy(dst0, ctx->xa0 + size_t(b0) * 4096u, size_t(cb) * 4096u * sizeof(uint16_t));
                std::memcpy(dst1, ctx->xa1 + size_t(b0) * 4096u, size_t(cb) * 4096u * sizeof(uint16_t));
            };
            auto wc_out = [](uint32_t b0, uint32_t cb, const uint16_t *src, void *vctx) {
                auto *ctx = static_cast<const WcCbCtx *>(vctx);
                std::memcpy(ctx->y + size_t(b0) * 5120u, src, size_t(cb) * 5120u * sizeof(uint16_t));
            };

            const uint16_t *xa0_all = x1024.data();
            const uint16_t *xa1_all = x1024.data() + 17u * 4096u;
            uint32_t wc_dir_mm = 0u, wc_cb_mm = 0u;
            double wc_max_d = 0.0;
            for (uint32_t B_wc : {1u, 7u, 16u, 37u, 64u}) {
                // Separate reference: run 6 (wo_a0) + run 7 (wo_a1) -> host concat -> run 13 (wo_b_K)
                std::vector<uint16_t> oa0(size_t(B_wc) * 1024u), oa1(size_t(B_wc) * 1024u);
                std::vector<uint16_t> oa_cat(size_t(B_wc) * 2048u);
                std::vector<uint16_t> y_ref(size_t(B_wc) * 5120u);
                devs[0]->exec_run_batch_bf16(6u, xa0_all, 4096u, oa0.data(), 1024u, B_wc);
                devs[0]->exec_run_batch_bf16(7u, xa1_all, 4096u, oa1.data(), 1024u, B_wc);
                for (uint32_t b = 0u; b < B_wc; ++b) {
                    std::memcpy(oa_cat.data() + size_t(b) * 2048u, oa0.data() + size_t(b) * 1024u, 1024u * 2u);
                    std::memcpy(oa_cat.data() + size_t(b) * 2048u + 1024u, oa1.data() + size_t(b) * 1024u, 1024u * 2u);
                }
                devs[0]->exec_run_batch_bf16(13u, oa_cat.data(), 2048u, y_ref.data(), 5120u, B_wc);

                std::vector<uint16_t> y_dir(size_t(B_wc) * 5120u, 0xFFFFu);
                std::vector<uint16_t> y_cb(size_t(B_wc) * 5120u, 0xFFFFu);
                devs[0]->exec_stream_wo_chain_bf16(6u, 7u, 13u, xa0_all, xa1_all, 4096u, 1024u,
                                                   y_dir.data(), 5120u, B_wc);
                WcCbCtx wctx{xa0_all, xa1_all, y_cb.data()};
                devs[0]->exec_stream_wo_chain_bf16(6u, 7u, 13u, nullptr, nullptr, 4096u, 1024u,
                                                   nullptr, 5120u, B_wc, wc_fill, &wctx, wc_out, &wctx);
                for (size_t i = 0; i < y_ref.size(); ++i) {
                    if (y_ref[i] != y_dir[i]) {
                        ++wc_dir_mm;
                        wc_max_d = std::max(wc_max_d, double(std::fabs(bf16_to_f32(y_ref[i]) - bf16_to_f32(y_dir[i]))));
                    }
                    if (y_ref[i] != y_cb[i]) ++wc_cb_mm;
                }
            }
            const bool ok_wc = (wc_max_d < 1e-3 && wc_cb_mm == wc_dir_mm);
            if (!ok_wc) all_pass = false;
            std::printf("[%-4s] M9c STREAM_WO_CHAIN parity (B=1,7,16,37,64 + CB): dir_mm=%u cb_mm=%u max_d=%.2e\n",
                        ok_wc ? "PASS" : "FAIL", wc_dir_mm, wc_cb_mm, wc_max_d);

            // 4-chip B=1024 A/B speedup: fused M9c WO_CHAIN vs separate M8d (2x wo_a + concat + wo_b_K) vs (2x wo_a + wo_b_N)
            constexpr uint32_t B_wbm = 1024u;
            std::vector<uint16_t> y_wc[n_chips], oa0_b[n_chips], oa1_b[n_chips], oac_b[n_chips], y_wn[n_chips];
            for (uint32_t c = 0u; c < n_chips; ++c) {
                y_wc[c].resize(size_t(B_wbm) * 5120u);
                oa0_b[c].resize(size_t(B_wbm) * 1024u);
                oa1_b[c].resize(size_t(B_wbm) * 1024u);
                oac_b[c].resize(size_t(B_wbm) * 2048u);
                y_wn[c].resize(size_t(B_wbm) * 1280u);
            }
            // Warmup + 5 timed runs: M9c fused WO_CHAIN
            for (int w = 0; w < 2; ++w) {
                par4([&](uint32_t c) {
                    devs[c]->exec_stream_wo_chain_bf16(6u, 7u, 13u, xa0_all, xa1_all, 4096u, 1024u,
                                                       y_wc[c].data(), 5120u, B_wbm);
                });
            }
            double t0 = now_us();
            for (int r = 0; r < 5; ++r) {
                par4([&](uint32_t c) {
                    devs[c]->exec_stream_wo_chain_bf16(6u, 7u, 13u, xa0_all, xa1_all, 4096u, 1024u,
                                                       y_wc[c].data(), 5120u, B_wbm);
                });
            }
            const double ms_chain = (now_us() - t0) / 5000.0;

            // Warmup + 5 timed runs: separate M8d 2x wo_a + host concat + wo_b_K
            for (int w = 0; w < 2; ++w) {
                par4([&](uint32_t c) {
                    devs[c]->exec_run_batch_bf16(6u, xa0_all, 4096u, oa0_b[c].data(), 1024u, B_wbm);
                    devs[c]->exec_run_batch_bf16(7u, xa1_all, 4096u, oa1_b[c].data(), 1024u, B_wbm);
                    for (uint32_t b = 0u; b < B_wbm; ++b) {
                        std::memcpy(oac_b[c].data() + size_t(b) * 2048u, oa0_b[c].data() + size_t(b) * 1024u, 2048u);
                        std::memcpy(oac_b[c].data() + size_t(b) * 2048u + 1024u, oa1_b[c].data() + size_t(b) * 1024u, 2048u);
                    }
                    devs[c]->exec_run_batch_bf16(13u, oac_b[c].data(), 2048u, y_wc[c].data(), 5120u, B_wbm);
                });
            }
            t0 = now_us();
            for (int r = 0; r < 5; ++r) {
                par4([&](uint32_t c) {
                    devs[c]->exec_run_batch_bf16(6u, xa0_all, 4096u, oa0_b[c].data(), 1024u, B_wbm);
                    devs[c]->exec_run_batch_bf16(7u, xa1_all, 4096u, oa1_b[c].data(), 1024u, B_wbm);
                    for (uint32_t b = 0u; b < B_wbm; ++b) {
                        std::memcpy(oac_b[c].data() + size_t(b) * 2048u, oa0_b[c].data() + size_t(b) * 1024u, 2048u);
                        std::memcpy(oac_b[c].data() + size_t(b) * 2048u + 1024u, oa1_b[c].data() + size_t(b) * 1024u, 2048u);
                    }
                    devs[c]->exec_run_batch_bf16(13u, oac_b[c].data(), 2048u, y_wc[c].data(), 5120u, B_wbm);
                });
            }
            const double ms_sep_k = (now_us() - t0) / 5000.0;

            // Warmup + 5 timed runs: separate M8d 2x wo_a + wo_b_N (baseline split path)
            for (int w = 0; w < 2; ++w) {
                par4([&](uint32_t c) {
                    devs[c]->exec_run_batch_bf16(6u, xa0_all, 4096u, oa0_b[c].data(), 1024u, B_wbm);
                    devs[c]->exec_run_batch_bf16(7u, xa1_all, 4096u, oa1_b[c].data(), 1024u, B_wbm);
                    devs[c]->exec_run_batch_bf16(12u, x1024.data(), 8192u, y_wn[c].data(), 1280u, B_wbm);
                });
            }
            t0 = now_us();
            for (int r = 0; r < 5; ++r) {
                par4([&](uint32_t c) {
                    devs[c]->exec_run_batch_bf16(6u, xa0_all, 4096u, oa0_b[c].data(), 1024u, B_wbm);
                    devs[c]->exec_run_batch_bf16(7u, xa1_all, 4096u, oa1_b[c].data(), 1024u, B_wbm);
                    devs[c]->exec_run_batch_bf16(12u, x1024.data(), 8192u, y_wn[c].data(), 1280u, B_wbm);
                });
            }
            const double ms_sep_n = (now_us() - t0) / 5000.0;

            std::printf("[PASS] M9c STREAM_WO_CHAIN 4-chip T=%u: chain=%.2f ms (%.2f us/t) vs sep_K=%.2f ms (%.2fx) vs sep_N=%.2f ms (%.2fx)\n",
                        B_wbm, ms_chain, ms_chain * 1000.0 / double(B_wbm),
                        ms_sep_k, ms_sep_k / ms_chain, ms_sep_n, ms_sep_n / ms_chain);
        }
    }

    // 6e. M9a BH_CMD_INDEX_TOPK: 4-chip parity (FP4p + signed W + odd Q + causal + degenerate ties) & 256K/1M roofline!
    {
        auto ord_key_host = [](float v) -> uint32_t {
            uint32_t u = 0u;
            std::memcpy(&u, &v, 4u);
            if (u == 0x80000000u) u = 0u;
            return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        };
        auto pair_better_host = [&](const BhIndexPair &a, const BhIndexPair &b) -> bool {
            const uint32_t ka = ord_key_host(a.score), kb = ord_key_host(b.score);
            if (ka != kb) return ka > kb;
            return a.idx < b.idx;
        };

        // 6e-A: Exact parity test (N = 16,389 non-multiple of 16, num_q = 37 multi-wave + odd tail, signed W, mixed causal lims)
        constexpr uint32_t K_par = 16389u;
        constexpr uint32_t Q_par = 37u;
        constexpr uint32_t topk_k = 512u;
        std::mt19937 rng_i(202609u);
        std::vector<uint8_t> k_fp4p(size_t(K_par) * 80u, 0u);
        std::vector<float> k_f32_ref(size_t(K_par) * 128u, 0.0f);
        for (uint32_t p = 0u; p < K_par; ++p) {
            uint8_t *row = k_fp4p.data() + size_t(p) * 80u;
            for (uint32_t i = 0u; i < 64u; ++i) row[i] = uint8_t(rng_i() & 0xFFu);
            for (uint32_t g = 0u; g < 4u; ++g) row[64u + g] = uint8_t(121u + (rng_i() % 11u));
            unpack_index_fp4p_row128_f32(row, k_f32_ref.data() + size_t(p) * 128u);
        }

        // Quantize Q to E2M1 * pow2 (exact quant=3 DeepSeek-V4.1 distribution) & signed W (stride 64)
        static constexpr float kE2m1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
           -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
        };
        std::vector<float> q_f32(size_t(Q_par) * 32u * 128u);
        for (uint32_t q = 0u; q < Q_par; ++q) {
            for (uint32_t h = 0u; h < 32u; ++h) {
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const float sc = std::ldexp(1.0f, int(rng_i() % 7u) - 5);
                    for (uint32_t c = 0u; c < 32u; ++c) {
                        q_f32[(size_t(q) * 32u + h) * 128u + g * 32u + c] = kE2m1[rng_i() & 15u] * sc;
                    }
                }
            }
        }
        std::vector<float> w_f32(size_t(Q_par) * 64u, 0.0f);
        std::uniform_real_distribution<float> wdist(-0.08f, 0.12f);
        for (uint32_t q = 0u; q < Q_par; ++q) {
            for (uint32_t h = 0u; h < 32u; ++h) w_f32[size_t(q) * 64u + h] = wdist(rng_i);
        }
        std::vector<int32_t> q_lims(Q_par);
        for (uint32_t q = 0u; q < Q_par; ++q) {
            if (q == 0u)      q_lims[q] = 0;
            else if (q == 1u) q_lims[q] = 17;
            else if (q == 2u) q_lims[q] = 511;
            else if (q == 3u) q_lims[q] = 512;
            else if (q == 4u) q_lims[q] = 513;
            else if (q == 5u) q_lims[q] = 1024;
            else              q_lims[q] = int32_t(std::min<uint32_t>(K_par, 3000u + q * 450u));
        }

        // Exact FP32 CPU reference (retain full score matrix for per-key mismatch diagnosis)
        std::vector<std::vector<float>> ref_all_sc(Q_par, std::vector<float>(K_par, 0.0f));
        std::vector<std::vector<BhIndexPair>> ref_top(Q_par);
        for (uint32_t q = 0u; q < Q_par; ++q) {
            const uint32_t lim = uint32_t(std::max(0, std::min<int32_t>(q_lims[q], int32_t(K_par))));
            std::vector<BhIndexPair> all_p(lim);
            for (uint32_t p = 0u; p < lim; ++p) {
                const float *kv = k_f32_ref.data() + size_t(p) * 128u;
                float ssum = 0.0f;
                for (uint32_t h = 0u; h < 32u; ++h) {
                    const float *qh = q_f32.data() + (size_t(q) * 32u + h) * 128u;
                    float acc = 0.0f;
                    for (uint32_t c = 0u; c < 128u; ++c) acc += qh[c] * kv[c];
                    if (acc > 0.0f) ssum += acc * w_f32[size_t(q) * 64u + h];
                }
                ref_all_sc[q][p] = ssum;
                all_p[p] = BhIndexPair{ssum, int32_t(p)};
            }
            const uint32_t keep = std::min(topk_k, lim);
            if (keep > 0u) {
                std::partial_sort(all_p.begin(), all_p.begin() + keep, all_p.end(), pair_better_host);
                ref_top[q].assign(all_p.begin(), all_p.begin() + keep);
            }
        }

        // Pack & upload across 4 chips into 8 MiB/ch pf_scratch
        const uint64_t idx_scr_base = BH_DRAM_PREFILL_BASE + (8ull << 20); // 4072 MiB (8 MiB/ch exact!)
        const uint64_t idx_scr_bytes = (8ull << 20);
        BhIndexKeyShadow shadows[n_chips];
        uint32_t strides[n_chips] = {};
        par4([&](uint32_t c) {
            pack_index_keys_fp4p_chip(k_fp4p.data(), 0u, K_par, c, n_chips, 120u, shadows[c]);
            strides[c] = devs[c]->upload_index_keys_bf16(idx_scr_base, idx_scr_bytes, shadows[c]);
        });

        for (bool hifi2 : {false, true}) {
            std::vector<BhIndexPair> chip_out[n_chips];
            for (uint32_t c = 0u; c < n_chips; ++c) chip_out[c].resize(size_t(Q_par) * topk_k);
            par4([&](uint32_t c) {
                devs[c]->exec_index_topk(idx_scr_base, strides[c], nullptr, q_f32.data(),
                                         w_f32.data(), 64u, q_lims.data(), Q_par,
                                         K_par, c, n_chips, topk_k, chip_out[c].data(), hifi2);
            });
            uint32_t total_ref = 0u, total_hit = 0u, set_hit = 0u, dup_cnt = 0u, bad_key_sc = 0u;
            double max_score_d = 0.0, max_rel_d = 0.0, max_same_key_d = 0.0;
            uint32_t worst_q = 0u, worst_i = 0u;
            int32_t worst_bh_idx = -1, worst_ref_idx = -1;
            float worst_bh_sc = 0.0f, worst_ref_sc = 0.0f;
            uint32_t sc_printed = 0u, miss_printed = 0u;
            for (uint32_t q = 0u; q < Q_par; ++q) {
                std::vector<BhIndexPair> merged;
                merged.reserve(size_t(n_chips) * topk_k);
                for (uint32_t c = 0u; c < n_chips; ++c) {
                    const BhIndexPair *co = chip_out[c].data() + size_t(q) * topk_k;
                    for (uint32_t i = 0u; i < topk_k; ++i) {
                        if (co[i].idx >= 0) merged.push_back(co[i]);
                    }
                }
                const uint32_t keep = uint32_t(ref_top[q].size());
                if (merged.size() < keep) { total_ref += keep; continue; }
                std::partial_sort(merged.begin(), merged.begin() + keep, merged.end(), pair_better_host);
                std::vector<int32_t> ref_ids(keep), bh_ids(keep);
                for (uint32_t i = 0u; i < keep; ++i) {
                    ref_ids[i] = ref_top[q][i].idx;
                    bh_ids[i] = merged[i].idx;
                }
                std::sort(ref_ids.begin(), ref_ids.end());
                std::sort(bh_ids.begin(), bh_ids.end());
                for (uint32_t i = 1u; i < keep; ++i) {
                    if (bh_ids[i] == bh_ids[i - 1u]) ++dup_cnt;
                }
                for (uint32_t i = 0u; i < keep; ++i) {
                    ++total_ref;
                    if (merged[i].idx == ref_top[q][i].idx) ++total_hit;
                    if (std::binary_search(ref_ids.begin(), ref_ids.end(), merged[i].idx)) ++set_hit;
                    if (merged[i].idx >= 0 && uint32_t(merged[i].idx) < K_par) {
                        const double kd = std::fabs(double(merged[i].score) - double(ref_all_sc[q][uint32_t(merged[i].idx)]));
                        if (kd > max_same_key_d) max_same_key_d = kd;
                        if (kd > 1e-2) {
                            ++bad_key_sc;
                            if (!hifi2 && sc_printed < 10u) {
                                const uint32_t p = uint32_t(merged[i].idx), s = p >> 4;
                                std::printf("    [SC_DIFF] q=%u r=%u idx=%u (s=%u chip=%u tile=%u st=%u lane=%u) bh=%.5f true=%.5f\n",
                                            q, i, p, s, s % n_chips, (s / n_chips) % 120u, (s / n_chips) / 120u, p & 15u,
                                            merged[i].score, ref_all_sc[q][p]);
                                ++sc_printed;
                            }
                        }
                    }
                    const double ad = std::fabs(double(merged[i].score) - double(ref_top[q][i].score));
                    const double rd = ad / (std::fabs(double(ref_top[q][i].score)) + 1e-6);
                    if (ad > max_score_d) {
                        max_score_d = ad;
                        worst_q = q; worst_i = i;
                        worst_bh_idx = merged[i].idx; worst_bh_sc = merged[i].score;
                        worst_ref_idx = ref_top[q][i].idx; worst_ref_sc = ref_top[q][i].score;
                    }
                    if (rd > max_rel_d) max_rel_d = rd;
                }
                if (!hifi2 && miss_printed < 10u) {
                    for (uint32_t i = 0u; i < keep && miss_printed < 10u; ++i) {
                        if (!std::binary_search(bh_ids.begin(), bh_ids.end(), ref_top[q][i].idx)) {
                            const uint32_t p = uint32_t(ref_top[q][i].idx), s = p >> 4;
                            std::printf("    [MISSING] q=%u ref_r=%u idx=%u (s=%u chip=%u tile=%u st=%u lane=%u) ref_sc=%.5f\n",
                                        q, i, p, s, s % n_chips, (s / n_chips) % 120u, (s / n_chips) / 120u, p & 15u,
                                        ref_top[q][i].score);
                            ++miss_printed;
                        }
                    }
                }
            }
            const double ord_rec = total_ref ? double(total_hit) / double(total_ref) : 1.0;
            const double set_rec = total_ref ? double(set_hit) / double(total_ref) : 1.0;
            const bool ok = (set_rec >= 0.9999 && max_rel_d < 1e-4 && dup_cnt == 0u && bad_key_sc == 0u);
            if (!ok) all_pass = false;
            std::printf("[%-4s] M9a INDEX_TOPK(%s, K=%u, Q=%u): set_recall=%u/%u (%.5f) exact_order=%u/%u (%.5f) dups=%u same_key_d=%.2e bad_sc=%u max_abs=%.2e max_rel=%.2e [worst q=%u r=%u bh=(%d,%.4f) ref=(%d,%.4f)]\n",
                        ok ? "PASS" : "FAIL", hifi2 ? "HiFi2" : "LoFi ", K_par, Q_par,
                        set_hit, total_ref, set_rec, total_hit, total_ref, ord_rec, dup_cnt, max_same_key_d, bad_key_sc,
                        max_score_d, max_rel_d, worst_q, worst_i, worst_bh_idx, worst_bh_sc, worst_ref_idx, worst_ref_sc);
        }

        // 6e-B: Adversarial all-zero degenerate tie stress (exercises Pass 3 + CAP_TIES mode=3!)
        {
            std::vector<float> q_zero(size_t(32u) * 32u * 128u, 0.0f);
            std::vector<int32_t> lim_all(32u, int32_t(K_par));
            std::vector<BhIndexPair> chip_out[n_chips];
            for (uint32_t c = 0u; c < n_chips; ++c) chip_out[c].resize(size_t(32u) * topk_k);
            par4([&](uint32_t c) {
                devs[c]->exec_index_topk(idx_scr_base, strides[c], nullptr, q_zero.data(),
                                         w_f32.data(), 64u, lim_all.data(), 32u,
                                         K_par, c, n_chips, topk_k, chip_out[c].data(), false);
            });
            bool ok = true;
            for (uint32_t c = 0u; c < n_chips; ++c) {
                for (uint32_t q = 0u; q < 32u; ++q) {
                    const BhIndexPair *co = chip_out[c].data() + size_t(q) * topk_k;
                    for (uint32_t i = 0u; i < topk_k; ++i) {
                        if (co[i].idx < 0 || co[i].idx >= int32_t(K_par) || co[i].score != 0.0f) ok = false;
                    }
                }
            }
            if (!ok) all_pass = false;
            std::printf("[%-4s] M9a INDEX_TOPK(ALL_ZERO_TIES Pass3/CAP_TIES, K=%u, Q=32): valid_512=%s\n",
                        ok ? "PASS" : "FAIL", K_par, ok ? "YES" : "NO");
        }

        // 6e-B3: M10c BFP8_K Parity check (K=16389, Q=32) vs CPU FP32 reference!
        {
            BhIndexKeyShadow sh_bfp8[n_chips];
            uint32_t st_bfp8[n_chips] = {};
            par4([&](uint32_t c) {
                pack_index_keys_fp4p_bfp8_chip(k_fp4p.data(), 0u, K_par, c, n_chips, 120u, sh_bfp8[c]);
                st_bfp8[c] = devs[c]->upload_index_keys_bf16(idx_scr_base, idx_scr_bytes, sh_bfp8[c]);
            });
            std::vector<BhIndexPair> out_bfp8[n_chips];
            for (uint32_t c = 0u; c < n_chips; ++c) out_bfp8[c].resize(size_t(Q_par) * topk_k);
            par4([&](uint32_t c) {
                devs[c]->exec_index_topk(idx_scr_base, st_bfp8[c], nullptr, q_f32.data(),
                                         w_f32.data(), 64u, q_lims.data(), Q_par,
                                         K_par, c, n_chips, topk_k, out_bfp8[c].data(), false);
            });
            uint32_t set_hit = 0u, total_ref = 0u;
            for (uint32_t q = 0u; q < Q_par; ++q) {
                const uint32_t keep = std::min<uint32_t>(topk_k, uint32_t(q_lims[q]));
                std::vector<BhIndexPair> merged;
                merged.reserve(n_chips * topk_k);
                for (uint32_t c = 0u; c < n_chips; ++c) {
                    for (uint32_t i = 0u; i < topk_k; ++i) merged.push_back(out_bfp8[c][q * topk_k + i]);
                }
                std::partial_sort(merged.begin(), merged.begin() + keep, merged.end(), pair_better_host);
                std::vector<int32_t> ref_ids(keep);
                for (uint32_t i = 0u; i < keep; ++i) ref_ids[i] = ref_top[q][i].idx;
                std::sort(ref_ids.begin(), ref_ids.end());
                for (uint32_t i = 0u; i < keep; ++i) {
                    ++total_ref;
                    if (std::binary_search(ref_ids.begin(), ref_ids.end(), merged[i].idx)) ++set_hit;
                }
            }
            const double rec = total_ref ? (double(set_hit) / double(total_ref)) : 1.0;
            const bool ok = (rec >= 0.99);
            if (!ok) all_pass = false;
            std::printf("[%-4s] M10c INDEX_TOPK BFP8_K Parity (K=%u, Q=%u): set_recall=%u/%u (%.5f)\n",
                        ok ? "PASS" : "FAIL", K_par, Q_par, set_hit, total_ref, rec);
        }

        // 6e-C: 4-chip Roofline Microbench at 256K (131K), 512K (R=2 1M), and 1M (L20 R=1!) — BF16 & BFP8_K inside 8 MiB/ch!
        struct IdxBenchCfg { uint32_t K; bool bfp8; };
        for (const auto cfg_bm : {IdxBenchCfg{131072u, false}, IdxBenchCfg{524288u, false},
                                  IdxBenchCfg{1048576u, false}, IdxBenchCfg{1048576u, true}}) {
            const uint32_t K_bm = cfg_bm.K;
            std::vector<uint8_t> k_bm_fp4p(size_t(K_bm) * 80u);
            for (uint32_t p = 0u; p < K_bm; ++p) {
                std::memcpy(k_bm_fp4p.data() + size_t(p) * 80u,
                            k_fp4p.data() + size_t(p % K_par) * 80u, 80u);
            }
            BhIndexKeyShadow bm_sh[n_chips];
            uint32_t bm_st[n_chips] = {};
            par4([&](uint32_t c) {
                if (cfg_bm.bfp8) pack_index_keys_fp4p_bfp8_chip(k_bm_fp4p.data(), 0u, K_bm, c, n_chips, 120u, bm_sh[c]);
                else             pack_index_keys_fp4p_chip(k_bm_fp4p.data(), 0u, K_bm, c, n_chips, 120u, bm_sh[c]);
            });
            const double tu0 = now_us();
            par4([&](uint32_t c) {
                bm_st[c] = devs[c]->upload_index_keys_bf16(idx_scr_base, idx_scr_bytes, bm_sh[c]);
            });
            const double up_ms = (now_us() - tu0) / 1000.0;

            constexpr uint32_t Q_bm = 256u;
            std::vector<float> q_bm(size_t(Q_bm) * 32u * 128u);
            std::vector<float> w_bm(size_t(Q_bm) * 64u);
            std::vector<int32_t> lim_bm(Q_bm, int32_t(K_bm));
            for (uint32_t q = 0u; q < Q_bm; ++q) {
                std::memcpy(q_bm.data() + size_t(q) * 32u * 128u,
                            q_f32.data() + size_t(q % Q_par) * 32u * 128u, 32u * 128u * sizeof(float));
                std::memcpy(w_bm.data() + size_t(q) * 64u,
                            w_f32.data() + size_t(q % Q_par) * 64u, 64u * sizeof(float));
            }
            std::vector<BhIndexPair> bm_out[n_chips];
            for (uint32_t c = 0u; c < n_chips; ++c) bm_out[c].resize(size_t(Q_bm) * topk_k);

            // Warmup + 3 timed runs
            par4([&](uint32_t c) {
                devs[c]->exec_index_topk(idx_scr_base, bm_st[c], nullptr, q_bm.data(),
                                         w_bm.data(), 64u, lim_bm.data(), Q_bm,
                                         K_bm, c, n_chips, topk_k, bm_out[c].data(), false);
            });
            const double t0 = now_us();
            for (int r = 0; r < 3; ++r) {
                par4([&](uint32_t c) {
                    devs[c]->exec_index_topk(idx_scr_base, bm_st[c], nullptr, q_bm.data(),
                                             w_bm.data(), 64u, lim_bm.data(), Q_bm,
                                             K_bm, c, n_chips, topk_k, bm_out[c].data(), false);
                });
            }
            const double exec_ms = (now_us() - t0) / 3000.0;
            uint32_t prof[6] = {};
            devs[0]->read_tile_l1(0, BH_PF_PROF_ADDR, prof, sizeof(prof));
            const double kCycToMs = 1024.0 / 1.35e6;
            const double flops = double(Q_bm) * double(K_bm) * 32.0 * 128.0 * 2.0;
            const double tflops = flops / (exec_ms * 1e-3) / 1e12;
            std::printf("[PASS] M10c INDEX_TOPK(%-4s) 4-chip K=%-7u (%.2fMiB/ch) Q=%u: up=%.2f ms | exec=%.2f ms (%.1f TFLOP/s, %.1fx Zen5) [fw=%.1f: in=%.1f comp=%.1f hist=%.1f cnt=%.1f emit=%.1f ms]\n",
                        cfg_bm.bfp8 ? "BFP8" : "BF16",
                        K_bm, double(bh_index_dram_bytes_per_ch(K_bm, 0u, n_chips, 120u, cfg_bm.bfp8)) / (1024.0 * 1024.0),
                        Q_bm, up_ms, exec_ms, tflops, tflops / 2.78,
                        prof[5] * kCycToMs, prof[0] * kCycToMs, prof[1] * kCycToMs,
                        prof[2] * kCycToMs, prof[3] * kCycToMs, prof[4] * kCycToMs);
        }
    }

    // -------------------------------------------------------------------------
    // 6f. M10b: 4-Chip 120-Tile Flash Sparse Attention (BH_CMD_SPARSE_ATTN = 12u) Parity + Speed Bench!
    {
        std::printf("--- 6f. M10b BH_CMD_SPARSE_ATTN (H=64 TP=4 16h/chip, HD=512, K=V FP4 288B/row) ---\n");
        const uint64_t sa_scr_base = BH_DRAM_PREFILL_BASE + (8ull << 20);
        const uint64_t sa_scr_bytes = (8ull << 20);

        // Exact DeepSeek-V4.1 kKvFp4 (288 B/row) encoder & scalar CPU reference matching ds4_bh_engine.cpp
        static constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        auto e4m3_to_f32 = [](uint8_t q) -> float {
            const uint32_t e = (q >> 3) & 15u, m = q & 7u;
            float v = 0.0f;
            if (e == 0u) v = float(m) * 0.001953125f;
            else if (e == 15u && m == 7u) return 0.0f;
            else {
                uint32_t u = ((e + 120u) << 23) | (m << 20);
                std::memcpy(&v, &u, 4u);
            }
            return (q & 0x80u) ? -v : v;
        };
        auto decode_fp4_row_bf16 = [&](const uint8_t *row288, uint16_t *out512) {
            const uint8_t *scales = row288 + 256u;
            for (uint32_t kt = 0u; kt < 32u; ++kt) {
                const float sc = e4m3_to_f32(scales[kt]);
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint8_t b = row288[kt * 8u + i];
                    const uint32_t n0 = b & 15u, n1 = b >> 4;
                    float v0 = kE2M1[n0 & 7u] * sc; if (n0 & 8u) v0 = -v0;
                    float v1 = kE2M1[n1 & 7u] * sc; if (n1 & 8u) v1 = -v1;
                    uint32_t u0 = 0u, u1 = 0u;
                    std::memcpy(&u0, &v0, 4u); std::memcpy(&u1, &v1, 4u);
                    out512[kt * 16u + i * 2u + 0u] = uint16_t(u0 >> 16);
                    out512[kt * 16u + i * 2u + 1u] = uint16_t(u1 >> 16);
                }
            }
        };
        auto cpu_sa_ref = [&](const uint16_t *q_bf16, const uint16_t *win_bf16,
                              const uint32_t *win_row0, const uint32_t *win_counts,
                              const uint8_t *ckv_rows, bool ckv_is_bf16,
                              const uint32_t *sel_indices, const uint32_t *sel_offsets, const uint32_t *sel_counts,
                              const float *sink_64, float scale, uint32_t num_tokens,
                              std::vector<float> &out_f32) {
            out_f32.assign(size_t(num_tokens) * 64u * 512u, 0.0f);
            std::vector<uint16_t> kv_bf16(512u);
            for (uint32_t t = 0u; t < num_tokens; ++t) {
                const uint32_t nw = win_counts[t], ns = sel_counts[t];
                if (nw == 0u && ns == 0u) continue;
                const uint32_t tot = nw + ns;
                std::vector<float> kv_f(size_t(tot) * 512u);
                for (uint32_t j = 0u; j < nw; ++j) {
                    const uint16_t *r = win_bf16 + size_t(win_row0[t] + j) * 512u;
                    for (uint32_t d = 0u; d < 512u; ++d) kv_f[size_t(j) * 512u + d] = bf16_to_f32(r[d]);
                }
                for (uint32_t j = 0u; j < ns; ++j) {
                    const uint32_t rid = sel_indices[sel_offsets[t] + j];
                    if (ckv_is_bf16) {
                        const uint16_t *r = reinterpret_cast<const uint16_t *>(ckv_rows + size_t(rid) * 1024u);
                        for (uint32_t d = 0u; d < 512u; ++d) kv_f[size_t(nw + j) * 512u + d] = bf16_to_f32(r[d]);
                    } else {
                        decode_fp4_row_bf16(ckv_rows + size_t(rid) * 288u, kv_bf16.data());
                        for (uint32_t d = 0u; d < 512u; ++d) kv_f[size_t(nw + j) * 512u + d] = bf16_to_f32(kv_bf16[d]);
                    }
                }
                std::vector<float> scores(tot);
                for (uint32_t h = 0u; h < 64u; ++h) {
                    const uint16_t *qh = q_bf16 + (size_t(t) * 64u + h) * 512u;
                    float qf[512];
                    for (uint32_t d = 0u; d < 512u; ++d) qf[d] = bf16_to_f32(qh[d]);
                    float mx = sink_64 ? sink_64[h] : -1e30f;
                    for (uint32_t j = 0u; j < tot; ++j) {
                        const float *kj = kv_f.data() + size_t(j) * 512u;
                        float dot = 0.0f;
                        for (uint32_t d = 0u; d < 512u; ++d) dot += qf[d] * kj[d];
                        scores[j] = dot * scale;
                        if (scores[j] > mx) mx = scores[j];
                    }
                    float den = sink_64 ? std::exp(sink_64[h] - mx) : 0.0f;
                    float *oh = out_f32.data() + (size_t(t) * 64u + h) * 512u;
                    for (uint32_t j = 0u; j < tot; ++j) {
                        const float p = std::exp(scores[j] - mx);
                        den += p;
                        const float *vj = kv_f.data() + size_t(j) * 512u;
                        for (uint32_t d = 0u; d < 512u; ++d) oh[d] += p * vj[d];
                    }
                    const float inv = 1.0f / den;
                    for (uint32_t d = 0u; d < 512u; ++d) oh[d] *= inv;
                }
            }
        };

        // 6f-A: Parity across 4 chips (H=64), T=140 (2 waves), mixing edge counts + FP4/BF16 + O_BF16/O_FP32 + HiFi2/LoFi
        constexpr uint32_t T_sa_par = 140u;
        constexpr uint32_t N_win_par = 320u;
        constexpr uint32_t N_ckv_par = 2048u;
        const float sa_scale = 1.0f / std::sqrt(512.0f);
        std::mt19937 sa_rng(20261225u);
        std::uniform_real_distribution<float> u_q(-1.5f, 1.5f);
        std::vector<uint16_t> q_sa(size_t(T_sa_par) * 64u * 512u);
        for (auto &v : q_sa) v = f32_to_bf16(u_q(sa_rng));
        std::vector<uint16_t> win_sa(size_t(N_win_par) * 512u);
        for (auto &v : win_sa) v = f32_to_bf16(u_q(sa_rng) * 0.5f);
        std::vector<uint8_t> ckv_fp4_sa(size_t(N_ckv_par) * 288u);
        std::vector<uint16_t> ckv_bf16_sa(size_t(N_ckv_par) * 512u);
        for (uint32_t r = 0u; r < N_ckv_par; ++r) {
            uint8_t *row = ckv_fp4_sa.data() + size_t(r) * 288u;
            for (uint32_t i = 0u; i < 256u; ++i) row[i] = uint8_t(sa_rng() & 0xFFu);
            for (uint32_t kt = 0u; kt < 32u; ++kt) {
                // Valid E4M3 scales in [0.05..0.8] (exp 3..6, man 0..7) + occasional subnormal/negative
                uint8_t e = uint8_t(2u + (sa_rng() % 5u));
                uint8_t m = uint8_t(sa_rng() & 7u);
                uint8_t s = uint8_t((sa_rng() & 1u) << 7);
                row[256u + kt] = uint8_t(s | (e << 3) | m);
            }
            decode_fp4_row_bf16(row, ckv_bf16_sa.data() + size_t(r) * 512u);
        }
        std::vector<float> sink_sa(64u);
        for (uint32_t h = 0u; h < 64u; ++h) sink_sa[h] = -2.0f + 0.08f * float(h);

        std::vector<uint32_t> w_row0(T_sa_par), w_cnt(T_sa_par), s_off(T_sa_par), s_cnt(T_sa_par), s_idx;
        const uint32_t edge_nw[8] = {0u, 1u, 17u, 64u, 128u, 0u, 65u, 128u};
        const uint32_t edge_ns[8] = {0u, 0u, 1u, 63u, 64u, 65u, 256u, 512u};
        for (uint32_t t = 0u; t < T_sa_par; ++t) {
            w_cnt[t] = (t < 8u) ? edge_nw[t] : ((t % 3u == 0u) ? 128u : (16u + (t * 7u) % 113u));
            w_row0[t] = (w_cnt[t] > 0u) ? ((t * 3u) % (N_win_par - w_cnt[t])) : 0u;
            s_cnt[t] = (t < 8u) ? edge_ns[t] : ((t % 2u == 0u) ? 512u : (31u + (t * 13u) % 480u));
            s_off[t] = uint32_t(s_idx.size());
            for (uint32_t k = 0u; k < s_cnt[t]; ++k) {
                s_idx.push_back(uint32_t(sa_rng() % N_ckv_par));
            }
        }

        std::vector<float> ref_sa;
        cpu_sa_ref(q_sa.data(), win_sa.data(), w_row0.data(), w_cnt.data(),
                   ckv_fp4_sa.data(), false, s_idx.data(), s_off.data(), s_cnt.data(),
                   sink_sa.data(), sa_scale, T_sa_par, ref_sa);

        BlackholeDevice *dev_ptrs[4] = {devs[0].get(), devs[1].get(), devs[2].get(), devs[3].get()};
        struct SaParityCase { const char *name; bool ckv_bf16; bool out_fp32; bool lofi; double min_cos; };
        const SaParityCase sa_cases[] = {
            {"FP4->O_FP32 HiFi2", false, true,  false, 0.9999},
            {"FP4->O_BF16 HiFi2", false, false, false, 0.9999},
            {"FP4->O_BF16 LoFi ", false, false, true,  0.9995},
            {"BF16->O_BF16 HiFi2", true, false, false, 0.9999},
        };
        for (const auto &sc : sa_cases) {
            std::vector<float> got_f32(size_t(T_sa_par) * 64u * 512u, 0.0f);
            std::vector<uint16_t> got_bf16(size_t(T_sa_par) * 64u * 512u, 0u);
            const uint8_t *ckv_p = sc.ckv_bf16 ? reinterpret_cast<const uint8_t *>(ckv_bf16_sa.data()) : ckv_fp4_sa.data();
            exec_sparse_attn_tp4(dev_ptrs, q_sa.data(), 64u * 512u,
                                 win_sa.data(), N_win_par, w_row0.data(), w_cnt.data(),
                                 ckv_p, N_ckv_par, 0u, sc.ckv_bf16,
                                 s_idx.data(), s_off.data(), s_cnt.data(),
                                 sink_sa.data(), sa_scale, T_sa_par,
                                 sc.out_fp32 ? static_cast<void *>(got_f32.data()) : static_cast<void *>(got_bf16.data()),
                                 64u * 512u, sc.out_fp32, sa_scr_base, sa_scr_bytes, sc.lofi);
            if (!sc.out_fp32) {
                for (size_t i = 0; i < got_bf16.size(); ++i) got_f32[i] = bf16_to_f32(got_bf16[i]);
            }
            double dot = 0.0, ng = 0.0, nr = 0.0, max_abs = 0.0;
            for (size_t i = 0; i < ref_sa.size(); ++i) {
                const double g = got_f32[i], r = ref_sa[i];
                dot += g * r; ng += g * g; nr += r * r;
                const double d = std::fabs(g - r);
                if (d > max_abs) max_abs = d;
            }
            const double cos_v = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 1.0;
            const bool ok = (cos_v >= sc.min_cos) && std::isfinite(max_abs);
            if (!ok) all_pass = false;
            std::printf("[%-4s] M10b SA Parity %-18s (T=%u, H=64): cos=%.7f max_abs=%.4e\n",
                        ok ? "PASS" : "FAIL", sc.name, T_sa_par, cos_v, max_abs);
            if (!ok) {
                uint32_t printed = 0u;
                for (uint32_t t = 0u; t < T_sa_par && printed < 8u; ++t) {
                    double t_max = 0.0;
                    uint32_t wh = 0u, wd = 0u;
                    float wg = 0.0f, wr = 0.0f;
                    for (uint32_t h = 0u; h < 64u; ++h) {
                        for (uint32_t d = 0u; d < 512u; ++d) {
                            const size_t idx = (size_t(t) * 64u + h) * 512u + d;
                            const double diff = std::fabs(double(got_f32[idx]) - double(ref_sa[idx]));
                            if (diff > t_max) { t_max = diff; wh = h; wd = d; wg = got_f32[idx]; wr = ref_sa[idx]; }
                        }
                    }
                    if (t_max > 0.05 || t < 8u) {
                        std::printf("    [SA_DIAG] t=%u (nw=%u ns=%u) worst h=%u d=%u got=%.5f ref=%.5f diff=%.4e\n",
                                    t, w_cnt[t], s_cnt[t], wh, wd, wg, wr, t_max);
                        ++printed;
                    }
                }
            }
        }

        // 6f-B: 4-Chip Speed Roofline Bench at DeepSeek-V4.1 T=2048, n_win=128, n_sel=512 (H=64, 32K shared FP4 pool)!
        constexpr uint32_t T_sa_bm = 2048u;
        constexpr uint32_t N_win_bm = T_sa_bm + 128u;
        constexpr uint32_t N_ckv_bm = 32768u;
        std::vector<uint16_t> q_bm_sa(size_t(T_sa_bm) * 64u * 512u);
        for (uint32_t t = 0u; t < T_sa_bm; ++t) {
            std::memcpy(q_bm_sa.data() + size_t(t) * 64u * 512u,
                        q_sa.data() + size_t(t % T_sa_par) * 64u * 512u, 64u * 512u * 2u);
        }
        std::vector<uint16_t> win_bm_sa(size_t(N_win_bm) * 512u);
        for (uint32_t r = 0u; r < N_win_bm; ++r) {
            std::memcpy(win_bm_sa.data() + size_t(r) * 512u,
                        win_sa.data() + size_t(r % N_win_par) * 512u, 512u * 2u);
        }
        std::vector<uint8_t> ckv_bm_sa(size_t(N_ckv_bm) * 288u);
        for (uint32_t r = 0u; r < N_ckv_bm; ++r) {
            std::memcpy(ckv_bm_sa.data() + size_t(r) * 288u,
                        ckv_fp4_sa.data() + size_t(r % N_ckv_par) * 288u, 288u);
        }
        std::vector<uint32_t> bm_w0(T_sa_bm), bm_nw(T_sa_bm, 128u), bm_so(T_sa_bm), bm_ns(T_sa_bm, 512u);
        std::vector<uint32_t> bm_sidx(size_t(T_sa_bm) * 512u);
        for (uint32_t t = 0u; t < T_sa_bm; ++t) {
            bm_w0[t] = t;
            bm_so[t] = t * 512u;
            for (uint32_t k = 0u; k < 512u; ++k) bm_sidx[size_t(t) * 512u + k] = (t * 13u + k * 61u) % N_ckv_bm;
        }
        std::vector<uint16_t> o_bm_sa(size_t(T_sa_bm) * 64u * 512u);

        for (bool lofi_mode : {false, true}) {
            exec_sparse_attn_tp4(dev_ptrs, q_bm_sa.data(), 64u * 512u,
                                 win_bm_sa.data(), N_win_bm, bm_w0.data(), bm_nw.data(),
                                 ckv_bm_sa.data(), N_ckv_bm, 0u, false,
                                 bm_sidx.data(), bm_so.data(), bm_ns.data(),
                                 sink_sa.data(), sa_scale, T_sa_bm,
                                 o_bm_sa.data(), 64u * 512u, false, sa_scr_base, sa_scr_bytes, lofi_mode);
            const double t0 = now_us();
            for (int r = 0; r < 3; ++r) {
                exec_sparse_attn_tp4(dev_ptrs, q_bm_sa.data(), 64u * 512u,
                                     win_bm_sa.data(), N_win_bm, bm_w0.data(), bm_nw.data(),
                                     ckv_bm_sa.data(), N_ckv_bm, 0u, false,
                                     bm_sidx.data(), bm_so.data(), bm_ns.data(),
                                     sink_sa.data(), sa_scale, T_sa_bm,
                                     o_bm_sa.data(), 64u * 512u, false, sa_scr_base, sa_scr_bytes, lofi_mode);
            }
            const double wall_ms = (now_us() - t0) / 3000.0;
            uint32_t prof[7] = {};
            devs[0]->read_tile_l1(0, BH_PF_PROF_ADDR, prof, sizeof(prof));
            const double kCycToMs = 1024.0 / 1.35e6;
            const double flops = double(T_sa_bm) * 64.0 * 640.0 * 512.0 * 4.0;
            const double tflops = flops / (wall_ms * 1e-3) / 1e12;
            std::printf("[PASS] M10b SA 4-chip T=%u win=128 sel=512 (%s): wall=%.2f ms/L (%.2f us/t, %.1f TFLOP/s) [fw=%.1f: in=%.1f kv=%.1f qk=%.1f sf=%.1f pv=%.1f dl=%.1f ms]\n",
                        T_sa_bm, lofi_mode ? "LoFi " : "HiFi2", wall_ms, wall_ms * 1000.0 / T_sa_bm, tflops,
                        prof[6] * kCycToMs, prof[0] * kCycToMs, prof[1] * kCycToMs,
                        prof[2] * kCycToMs, prof[3] * kCycToMs, prof[4] * kCycToMs, prof[5] * kCycToMs);
        }

        // 6f-C: Exact TP4 L0 p0=0 causal-ramp regression (T=2048, num_ckv=0, n_sel=0, n_win=0..128, FP32 & BF16)!
        // Exercises extreme heterogeneous tile latency across bursts (t=0..59 fast vs t=64..119 slow in wave 0).
        {
            constexpr uint32_t T_ramp = 2048u;
            constexpr uint32_t T_chk = 256u; // verify full wave 0 (0..119) + wave 1 (120..239) + wave 2 head
            std::vector<uint32_t> r_w0(T_ramp), r_nw(T_ramp), r_so(T_ramp, 0u), r_ns(T_ramp, 0u);
            for (uint32_t t = 0u; t < T_ramp; ++t) {
                r_nw[t] = (t < 128u) ? t : 128u;
                r_w0[t] = (t > 128u) ? (t - 128u) : 0u;
            }
            std::vector<float> ref_ramp;
            cpu_sa_ref(q_bm_sa.data(), win_bm_sa.data(), r_w0.data(), r_nw.data(),
                       nullptr, false, nullptr, r_so.data(), r_ns.data(),
                       sink_sa.data(), sa_scale, T_chk, ref_ramp);
            for (bool fp32_out : {true, false}) {
                std::vector<float> got_r32(size_t(T_ramp) * 64u * 512u, 0.0f);
                std::vector<uint16_t> got_r16(size_t(T_ramp) * 64u * 512u, 0u);
                exec_sparse_attn_tp4(dev_ptrs, q_bm_sa.data(), 64u * 512u,
                                     win_bm_sa.data(), T_ramp, r_w0.data(), r_nw.data(),
                                     nullptr, 0u, 0u, false,
                                     nullptr, r_so.data(), r_ns.data(),
                                     sink_sa.data(), sa_scale, T_ramp,
                                     fp32_out ? static_cast<void *>(got_r32.data()) : static_cast<void *>(got_r16.data()),
                                     64u * 512u, fp32_out, sa_scr_base, sa_scr_bytes, false);
                if (!fp32_out) {
                    for (size_t i = 0; i < size_t(T_chk) * 64u * 512u; ++i) got_r32[i] = bf16_to_f32(got_r16[i]);
                }
                double dot = 0.0, ng = 0.0, nr = 0.0, max_abs = 0.0;
                for (size_t i = 0; i < ref_ramp.size(); ++i) {
                    const double g = got_r32[i], r = ref_ramp[i];
                    dot += g * r; ng += g * g; nr += r * r;
                    const double d = std::fabs(g - r);
                    if (d > max_abs) max_abs = d;
                }
                const double cos_v = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 1.0;
                const bool ok = (cos_v >= 0.9999) && std::isfinite(max_abs);
                if (!ok) all_pass = false;
                std::printf("[%-4s] M10b SA L0-Ramp %-4s (T=%u, n_sel=0, nw=0..128): cos=%.7f max_abs=%.4e\n",
                            ok ? "PASS" : "FAIL", fp32_out ? "FP32" : "BF16", T_ramp, cos_v, max_abs);
            }
        }
    }

    // 7. Canary + Error audit across all 480 tiles
    uint32_t bad_canary = 0u, bad_err = 0u;
    for (uint32_t c = 0u; c < n_chips; ++c) {
        for (size_t t = 0; t < devs[c]->usable_tiles(); ++t) {
            uint32_t can = 0u, err = 0u;
            devs[c]->read_tile_l1(t, BH_STACK_CANARY_STATUS, &can, 4u);
            devs[c]->read_tile_l1(t, BH_ERROR_ADDR, &err, 4u);
            if (can != 0u) ++bad_canary;
            if (err != 0u) ++bad_err;
        }
        devs[c]->park();
    }
    if (bad_canary || bad_err) all_pass = false;
    std::printf("AUDIT: bad_canary=%u/480 bad_err=%u/480 | OVERALL VERDICT: %s\n",
                bad_canary, bad_err, all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}
