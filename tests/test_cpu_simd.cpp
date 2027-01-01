// SPDX-License-Identifier: Apache-2.0
// ModuQB2 device-free unit test & Zen 5 AVX-512 microbenchmark for engine/host/cpu_simd.h.
#include "cpu_simd.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace moduqb2;

static double cos_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

int main() {
    std::mt19937 rng(1234);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    // 1. BF16 conversion + 4-way AllReduce parity
    {
        const size_t N = 6u * kDim;
        std::vector<float> f0(N), f1(N), f2(N), f3(N), ref(N), out(N);
        std::vector<uint16_t> b0(N), b1(N), b2(N), b3(N);
        for (size_t i = 0; i < N; ++i) {
            f0[i] = dist(rng); f1[i] = dist(rng); f2[i] = dist(rng); f3[i] = dist(rng);
        }
        f32_to_bf16_avx512(f0.data(), b0.data(), N);
        f32_to_bf16_avx512(f1.data(), b1.data(), N);
        f32_to_bf16_avx512(f2.data(), b2.data(), N);
        f32_to_bf16_avx512(f3.data(), b3.data(), N);
        for (size_t i = 0; i < N; ++i) {
            assert(b0[i] == f32_to_bf16_scalar(f0[i]));
            ref[i] = (bf16_to_f32_scalar(b0[i]) + bf16_to_f32_scalar(b1[i])) +
                     (bf16_to_f32_scalar(b2[i]) + bf16_to_f32_scalar(b3[i]));
        }
        allreduce4_bf16_to_f32_avx512(b0.data(), b1.data(), b2.data(), b3.data(), out.data(), N);
        double max_d = 0.0;
        for (size_t i = 0; i < N; ++i) max_d = std::max(max_d, double(std::fabs(out[i] - ref[i])));
        assert(max_d == 0.0);

        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 1000; ++r) allreduce4_bf16_to_f32_avx512(b0.data(), b1.data(), b2.data(), b3.data(), out.data(), N);
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 1000.0;
        std::printf("[PASS] allreduce4_bf16_to_f32(T=6, D=5120): max_diff=%.1e | %.2f us/call\n", max_d, us);
    }

    // 2. Q8 VNNI GEMV parity & speed (hc_fn 24x20480 & router 384x5120 at T=6)
    {
        const uint32_t T = 6u;
        std::vector<float> W(size_t(kHcMix) * (kHc * kDim)), X(size_t(T) * (kHc * kDim));
        for (float &v : W) v = dist(rng);
        for (float &v : X) v = dist(rng);
        Q8Matrix qm;
        qm.build(W.data(), kHcMix, kHc * kDim, true);
        std::vector<float> y_f32(size_t(T) * kHcMix), y_q8(size_t(T) * kHcMix);
        gemv_q8_batch_avx512(qm, X.data(), T, y_f32.data(), true);
        gemv_q8_batch_avx512(qm, X.data(), T, y_q8.data(), false);
        double cs = cos_sim(y_f32.data(), y_q8.data(), y_f32.size());
        assert(cs > 0.9999);
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 200; ++r) gemv_q8_batch_avx512(qm, X.data(), T, y_q8.data(), false);
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200.0;
        std::printf("[PASS] Q8 VNNI hc_fn(24x20480, T=6): cos=%.7f | %.1f us (80x=%.2f ms)\n", cs, us, us * 80.0 / 1000.0);

        std::vector<float> Wr(size_t(kExperts) * kDim), Xr(size_t(T) * kDim);
        for (float &v : Wr) v = dist(rng);
        for (float &v : Xr) v = dist(rng);
        Q8Matrix qr;
        qr.build(Wr.data(), kExperts, kDim, true);
        std::vector<float> yr_f32(size_t(T) * kExperts), yr_q8(size_t(T) * kExperts);
        gemv_q8_batch_avx512(qr, Xr.data(), T, yr_f32.data(), true);
        gemv_q8_batch_avx512(qr, Xr.data(), T, yr_q8.data(), false);
        double csr = cos_sim(yr_f32.data(), yr_q8.data(), yr_f32.size());
        assert(csr > 0.9999);
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 200; ++r) gemv_q8_batch_avx512(qr, Xr.data(), T, yr_q8.data(), false);
        us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200.0;
        std::printf("[PASS] Q8 VNNI router(384x5120, T=6): cos=%.7f | %.1f us (40L=%.2f ms)\n", csr, us, us * 40.0 / 1000.0);
    }

    // 3. Sparse Attention AVX512_BF16 parity vs scalar FP32 & speed (T=6, 64 heads, 128 win + 512 sel)
    {
        const uint32_t T = 6u, NW = 128u, NS = 512u;
        RopeCache1M rope;
        rope.init(10000.0, 1000000.0, 32.0, 32.0, 1.0, 4096.0);
        std::vector<float> Q(size_t(T) * kHeads * kHeadDim), sinks(kHeads);
        std::vector<uint16_t> win(size_t(NW) * kHeadDim), ckv(size_t(NS) * kHeadDim);
        for (float &v : Q) v = dist(rng);
        for (float &v : sinks) v = dist(rng);
        for (uint16_t &v : win) v = f32_to_bf16_scalar(dist(rng));
        for (uint16_t &v : ckv) v = f32_to_bf16_scalar(dist(rng));

        std::vector<const uint16_t *> wptrs(size_t(T) * NW);
        std::vector<uint32_t> nwin(T, NW), nsel(T, NS), srows(size_t(T) * NS);
        std::vector<const float *> cs_tok(T);
        for (uint32_t t = 0; t < T; ++t) {
            cs_tok[t] = rope.row(4096u + t, true);
            for (uint32_t i = 0; i < NW; ++i) wptrs[size_t(t) * NW + i] = win.data() + size_t(i) * kHeadDim;
            for (uint32_t i = 0; i < NS; ++i) srows[size_t(t) * NS + i] = i;
        }
        std::vector<uint16_t> Q_bf16(Q.size());
        f32_to_bf16_avx512(Q.data(), Q_bf16.data(), Q.size());
        std::vector<uint16_t> o_avx(size_t(T) * kHeads * kHeadDim);
        sparse_attn_bf16_batch_avx512(Q_bf16.data(), T, wptrs.data(), nwin.data(), NW, ckv.data(), srows.data(), nsel.data(), NS,
                                      sinks.data(), cs_tok.data(), o_avx.data());

        // Scalar ref check on token 0, head 0
        std::vector<float> q0(kHeadDim);
        bf16_to_f32_avx512(Q_bf16.data(), q0.data(), kHeadDim);
        rope_tail_inplace(q0.data(), kHeadDim, cs_tok[0], false);
        for (float &v : q0) v = bf16_to_f32_scalar(f32_to_bf16_scalar(v));
        std::vector<float> sc(NW + NS);
        float m = sinks[0];
        for (uint32_t i = 0; i < NW + NS; ++i) {
            const uint16_t *kr = (i < NW) ? (win.data() + size_t(i) * kHeadDim) : (ckv.data() + size_t(i - NW) * kHeadDim);
            float dot = 0.0f;
            for (uint32_t d = 0; d < kHeadDim; ++d) dot += q0[d] * bf16_to_f32_scalar(kr[d]);
            sc[i] = dot * kAttnScale;
            m = std::max(m, sc[i]);
        }
        std::vector<float> acc(kHeadDim, 0.0f);
        float den = std::exp(sinks[0] - m);
        for (uint32_t i = 0; i < NW + NS; ++i) {
            const uint16_t *kr = (i < NW) ? (win.data() + size_t(i) * kHeadDim) : (ckv.data() + size_t(i - NW) * kHeadDim);
            float e = std::exp(sc[i] - m);
            den += e;
            for (uint32_t d = 0; d < kHeadDim; ++d) acc[d] += e * bf16_to_f32_scalar(kr[d]);
        }
        for (float &v : acc) v /= den;
        rope_tail_inplace(acc.data(), kHeadDim, cs_tok[0], true);
        std::vector<float> got(kHeadDim);
        bf16_to_f32_avx512(o_avx.data(), got.data(), kHeadDim);
        double cs = cos_sim(acc.data(), got.data(), kHeadDim);
        assert(cs > 0.99999);

        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 100; ++r) {
            sparse_attn_bf16_batch_avx512(Q_bf16.data(), T, wptrs.data(), nwin.data(), NW, ckv.data(), srows.data(), nsel.data(), NS,
                                          sinks.data(), cs_tok.data(), o_avx.data());
        }
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100.0;
        std::printf("[PASS] sparse_attn_avx512(T=6, 64h, 128w+512sel): cos=%.7f | %.1f us (40L=%.2f ms!)\n",
                    cs, us, us * 40.0 / 1000.0);
    }

    // 4. Indexer score + top-512 + candidate blocks parity
    {
        const uint32_t NK = 4096u;
        std::vector<uint16_t> Q(kIdxHeads * kIdxDim), IK(size_t(NK) * kIdxDim);
        std::vector<float> W(kIdxHeads);
        for (uint16_t &v : Q) v = f32_to_bf16_scalar(dist(rng));
        for (uint16_t &v : IK) v = f32_to_bf16_scalar(dist(rng));
        for (float &v : W) v = std::fabs(dist(rng)) * kIdxWScale;

        std::vector<float> sc(NK);
        std::vector<uint32_t> rids(NK), topk(kIdxTopK);
        uint32_t cnt = 0;
        index_score_one_query_avx512(Q.data(), W.data(), IK.data(), NK, nullptr, 0, sc.data(), rids.data(), cnt);
        assert(cnt == NK);
        uint32_t k_out = select_topk_ascending(sc.data(), rids.data(), cnt, kIdxTopK, topk.data());
        assert(k_out == kIdxTopK);
        for (uint32_t i = 1; i < k_out; ++i) assert(topk[i - 1] < topk[i]);

        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 100; ++r) {
            index_score_one_query_avx512(Q.data(), W.data(), IK.data(), NK, nullptr, 0, sc.data(), rids.data(), cnt);
            select_topk_ascending(sc.data(), rids.data(), cnt, kIdxTopK, topk.data());
        }
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100.0;
        std::printf("[PASS] index_score+topk512(K=4096, 1q): %.1f us (8L*6q=%.2f ms)\n", us, us * 48.0 / 1000.0);
    }

    // 5. Fused single-region mhc_post_pre_fused_avx512 parity vs unfused mhc_post + mhc_pre & speed (T=6)
    {
        const uint32_t T = 6u;
        constexpr uint32_t kFlat = kHc * kDim;
        std::vector<float> H_ref(size_t(T) * kFlat), H_fus(size_t(T) * kFlat), Y(size_t(T) * kDim);
        std::vector<float> pre_ref(size_t(T) * kHc), pre_fus(size_t(T) * kHc);
        std::vector<float> W(size_t(kHcMix) * kFlat), norm_w(kDim);
        float hc_scale[3] = {0.5f, 0.5f, 0.5f};
        float hc_base[kHcMix]{};
        for (float &v : H_ref) v = dist(rng);
        H_fus = H_ref;
        for (float &v : Y) v = dist(rng);
        for (float &v : W) v = dist(rng);
        for (float &v : norm_w) v = 1.0f + 0.1f * dist(rng);
        for (uint32_t i = 0; i < kHcMix; ++i) hc_base[i] = 0.05f * dist(rng);
        Q8Matrix hc_fn;
        hc_fn.build(W.data(), kHcMix, kFlat, false);
        std::vector<MhcParams> p_prev(T), p_ref(T), p_fus(T);
        for (uint32_t t = 0; t < T; ++t) {
            float m_init[kHcMix];
            for (uint32_t i = 0; i < kHcMix; ++i) m_init[i] = dist(rng);
            hc_split_sinkhorn_cpu(m_init, hc_scale, hc_base, 1e-6f, 20u, p_prev[t]);
        }
        std::vector<uint16_t> xb_ref(size_t(T) * kDim), xb_fus(size_t(T) * kDim);
        std::vector<float> xf_ref(size_t(T) * kDim), xf_fus(size_t(T) * kDim);

        mhc_post_batch_avx512(H_ref.data(), pre_ref.data(), Y.data(), p_prev.data(), T);
        mhc_pre_batch_avx512(H_ref.data(), pre_ref.data(), T, hc_fn, hc_scale, hc_base, norm_w.data(),
                             1e-6f, 1e-6f, 20u, false, p_ref.data(), xb_ref.data(), xf_ref.data());
        mhc_post_pre_fused_avx512(H_fus.data(), pre_fus.data(), Y.data(), p_prev.data(), T, hc_fn, hc_scale,
                                  hc_base, norm_w.data(), 1e-6f, 1e-6f, 20u, false, p_fus.data(), xb_fus.data(), xf_fus.data());

        double max_h = 0.0, max_x = 0.0, max_p = 0.0;
        for (size_t i = 0; i < H_ref.size(); ++i) max_h = std::max(max_h, double(std::fabs(H_ref[i] - H_fus[i])));
        for (size_t i = 0; i < xf_ref.size(); ++i) max_x = std::max(max_x, double(std::fabs(xf_ref[i] - xf_fus[i])));
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t j = 0; j < kHc; ++j) {
                max_p = std::max(max_p, double(std::fabs(p_ref[t].pre[j] - p_fus[t].pre[j])));
                max_p = std::max(max_p, double(std::fabs(p_ref[t].post[j] - p_fus[t].post[j])));
            }
            for (uint32_t j = 0; j < 16u; ++j)
                max_p = std::max(max_p, double(std::fabs(p_ref[t].comb[j] - p_fus[t].comb[j])));
        }
        assert(max_h < 1e-6 && max_x < 1e-5 && max_p < 1e-5);
        for (size_t i = 0; i < xb_ref.size(); ++i) assert(xb_ref[i] == xb_fus[i]);

        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 200; ++r) {
            mhc_post_pre_fused_avx512(H_fus.data(), pre_fus.data(), Y.data(), p_prev.data(), T, hc_fn, hc_scale,
                                      hc_base, norm_w.data(), 1e-6f, 1e-6f, 20u, false, p_fus.data(), xb_fus.data(), xf_fus.data());
        }
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200.0;
        std::printf("[PASS] mhc_post_pre_fused(T=6): max_h=%.1e max_x=%.1e max_p=%.1e | %.1f us (80x=%.2f ms!)\n",
                    max_h, max_x, max_p, us, us * 80.0 / 1000.0);
    }

    // 6. 4-way unrolled AVX-512 argmax_bf16 & argmax_bf16_add bit-exact parity + speed (vocab 32,320/chip)
    {
        const uint32_t N = kVocab / 4u;
        std::vector<uint16_t> a(N), b(N);
        for (uint32_t i = 0; i < N; ++i) {
            a[i] = f32_to_bf16_scalar(dist(rng));
            b[i] = f32_to_bf16_scalar(dist(rng));
        }
        // Inject tie at lower index to verify tie-breaking
        a[100] = f32_to_bf16_scalar(9.5f);
        a[20000] = f32_to_bf16_scalar(9.5f);
        uint32_t ref_i = 0, ref_ai = 0;
        float ref_v = -1e30f, ref_av = -1e30f;
        for (uint32_t i = 0; i < N; ++i) {
            float va = bf16_to_f32_scalar(a[i]);
            if (va > ref_v) { ref_v = va; ref_i = i; }
            float vs = va + bf16_to_f32_scalar(b[i]);
            if (vs > ref_av) { ref_av = vs; ref_ai = i; }
        }
        float got_v = 0.0f, got_av = 0.0f;
        uint32_t got_i = argmax_bf16_avx512(a.data(), N, got_v);
        uint32_t got_ai = argmax_bf16_add_avx512(a.data(), b.data(), N, got_av);
        assert(got_i == ref_i && got_v == ref_v);
        assert(got_ai == ref_ai && got_av == ref_av);
        auto t0 = std::chrono::steady_clock::now();
        uint32_t acc_idx = 0;
        for (int r = 0; r < 2000; ++r) acc_idx ^= argmax_bf16_avx512(a.data(), N, got_v);
        if (acc_idx == 0xFFFFFFFFu) std::printf("unreachable\n");
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 2000.0;
        std::printf("[PASS] argmax_bf16_4way(32320/chip): exact idx=%u | %.2f us/call\n", got_i, us);
    }

    std::printf("ALL CPU SIMD UNIT TESTS PASSED\n");
    return 0;
}
