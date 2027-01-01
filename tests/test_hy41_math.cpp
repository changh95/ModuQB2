// SPDX-License-Identifier: Apache-2.0
// Host unit tests for Hy4.1-Flash (220B + 63.4B Engram) forward math primitives (zero hardware required).
#include "hy41_engine.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace moduqb2;

static void die(const char *msg) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    std::exit(1);
}

static void test_ihc_pre_post_head() {
    constexpr uint32_t D = 64u;
    constexpr float rms_eps = 1e-5f, hc_eps = 1e-6f, hc_mag = 2.0f;
    std::vector<float> H(4u * D), fn(8u * 4u * D), base(8u), scale = {0.5f, 0.7f};
    for (size_t i = 0u; i < H.size(); ++i) H[i] = std::sin(0.13f * float(i));
    for (size_t i = 0u; i < fn.size(); ++i) fn[i] = 0.05f * std::cos(0.07f * float(i));
    for (size_t i = 0u; i < base.size(); ++i) base[i] = -0.2f + 0.1f * float(i);

    std::vector<float> cur(D), cur_ref(D, 0.0f);
    float post[4]{}, post_ref[4]{};
    Hy41Tp4Engine::ihc_pre_f32(H.data(), fn.data(), scale.data(), base.data(), D, rms_eps, hc_eps, hc_mag, cur.data(), post);

    double ss = 0.0;
    for (float v : H) ss += double(v) * double(v);
    const double inv = 1.0 / std::sqrt(ss / double(4u * D) + double(rms_eps));
    for (uint32_t i = 0u; i < 4u; ++i) {
        double m0 = 0.0, m1 = 0.0;
        for (uint32_t k = 0u; k < 4u * D; ++k) {
            m0 += double(fn[size_t(i) * 4u * D + k]) * double(H[k]) * inv;
            m1 += double(fn[size_t(4u + i) * 4u * D + k]) * double(H[k]) * inv;
        }
        const double pre = 1.0 / (1.0 + std::exp(-(m0 * scale[0] + base[i]))) + hc_eps;
        post_ref[i] = float((1.0 / (1.0 + std::exp(-(m1 * scale[1] + base[4u + i])))) * hc_mag + hc_eps);
        for (uint32_t d = 0u; d < D; ++d) cur_ref[d] += float(pre) * H[size_t(i) * D + d];
    }
    double max_err = 0.0;
    for (uint32_t d = 0u; d < D; ++d) max_err = std::max(max_err, std::fabs(double(cur[d] - cur_ref[d])));
    for (uint32_t i = 0u; i < 4u; ++i) max_err = std::max(max_err, std::fabs(double(post[i] - post_ref[i])));
    if (max_err > 1e-5) die("ihc_pre_f32 mismatch");

    // Verify identity post update
    std::vector<float> H_post = H, y(D);
    for (uint32_t d = 0u; d < D; ++d) y[d] = 0.3f * float(d) - 5.0f;
    Hy41Tp4Engine::ihc_post_f32(H_post.data(), y.data(), post, D);
    for (uint32_t i = 0u; i < 4u; ++i) {
        for (uint32_t d = 0u; d < D; ++d) {
            const float exp_v = H[size_t(i) * D + d] + post[i] * y[d];
            if (std::fabs(H_post[size_t(i) * D + d] - exp_v) > 1e-5f) die("ihc_post_f32 mismatch");
        }
    }

    // Verify head collapse matches pre with single scale
    std::vector<float> h_out(D);
    Hy41Tp4Engine::ihc_head_f32(H.data(), fn.data(), scale.data(), base.data(), D, rms_eps, hc_eps, h_out.data());
    double herr = 0.0;
    for (uint32_t d = 0u; d < D; ++d) herr = std::max(herr, std::fabs(double(h_out[d] - cur_ref[d])));
    if (herr > 1e-5) die("ihc_head_f32 mismatch");
    std::printf("[PASS] test_ihc_pre_post_head (max_err=%.2e)\n", std::max(max_err, herr));
}

static void test_engram_hash_and_gate() {
    std::vector<int32_t> tok_map = {10, 20, 30, 40, 50, 60};
    std::vector<uint64_t> mults = {1315423911ull, 2654435761ull, 97531ull};
    std::vector<uint32_t> primes(16u, 1009u), offs(16u, 0u);
    for (uint32_t c = 0u; c < 16u; ++c) { primes[c] = 1009u + 2u * c; offs[c] = c * 2000u; }

    std::vector<int32_t> seq = {1, 2, 3};
    int32_t ids[16]{}; float val[16]{};
    Hy41Tp4Engine::engram_hash_one(0u, seq, 2u, tok_map, 0u, mults, primes, offs, ids, val);
    // Expected rolling hash: ng1 = (40*m0) ^ (30*m1), ng2 = ng1 ^ (20*m2)
    const uint64_t r1 = (40ull * mults[0]) ^ (30ull * mults[1]);
    const uint64_t r2 = r1 ^ (20ull * mults[2]);
    for (uint32_t h = 0u; h < 8u; ++h) {
        if (ids[h] != int32_t(r1 % primes[h] + offs[h]) || val[h] != 1.0f) die("engram bigram hash mismatch");
        if (ids[8u + h] != int32_t(r2 % primes[8u + h] + offs[8u + h]) || val[8u + h] != 1.0f) die("engram trigram hash mismatch");
    }

    // Dead token must mask valid=0
    std::vector<int32_t> dead_seq = {1, 999};
    Hy41Tp4Engine::engram_hash_one(0u, dead_seq, 1u, tok_map, 0u, mults, primes, offs, ids, val);
    for (uint32_t c = 0u; c < 16u; ++c) if (val[c] != 0.0f) die("engram dead token not masked");

    // Gate + delta apply: verify copysign(sqrt(max(|dot|, 1e-6)), dot) and zero-delta when any_valid=false
    constexpr uint32_t D = 64u;
    std::vector<float> H(4u * D, 1.0f), H_copy = H, kv(5u * D), egate(4u * D, 1.0f), pgamma(D, 1.0f), hcs(4u * D, 0.25f);
    for (uint32_t i = 0u; i < 5u * D; ++i) kv[i] = (i < 4u * D) ? -1.0f : 2.0f;
    Hy41Tp4Engine::engram_apply_kv_f32(H_copy.data(), kv.data(), egate.data(), pgamma.data(), hcs.data(), false, D);
    for (size_t i = 0u; i < H.size(); ++i) if (H_copy[i] != H[i]) die("engram any_valid=false modified H");

    Hy41Tp4Engine::engram_apply_kv_f32(H.data(), kv.data(), egate.data(), pgamma.data(), hcs.data(), true, D);
    // H=1, key=-1 => normed x=1, normed k=-1 => dot = -D/sqrt(D) = -8.0 => gate = sigmoid(-sqrt(8))
    const float exp_gate = 1.0f / (1.0f + std::exp(std::sqrt(8.0f)));
    const float exp_h = 1.0f + 1.0f * (exp_gate + 0.25f); // normed value=2 => 1.0
    if (std::fabs(H[0] - exp_h) > 1e-4f) die("engram_apply_kv_f32 delta mismatch");
    std::printf("[PASS] test_engram_hash_and_gate (gate=%.6f, H0=%.6f == %.6f)\n", exp_gate, H[0], exp_h);
}

static void test_kpool4_indexer_compress() {
    constexpr uint32_t kpool = 4u, D = 128u;
    std::vector<float> pv(kpool * D), pg(kpool * D), ape(kpool * D), cn(D, 1.0f), out(D);
    for (uint32_t m = 0u; m < kpool; ++m) {
        for (uint32_t c = 0u; c < D; ++c) {
            pv[m * D + c] = float(m + 1u) * 0.25f * std::sin(0.1f * float(c + m));
            pg[m * D + c] = 0.2f * float(m) - 0.1f * std::cos(0.05f * float(c));
            ape[m * D + c] = 0.05f * float(m);
        }
    }
    Hy41Tp4Engine::kpool_compress_one(pv.data(), pg.data(), ape.data(), cn.data(), kpool, D, 1e-5f, out.data());
    // Reference FP64
    std::vector<double> ref(D, 0.0);
    double ss = 0.0;
    for (uint32_t c = 0u; c < D; ++c) {
        double mx = -1e30, lg[4];
        for (uint32_t m = 0u; m < kpool; ++m) {
            lg[m] = double(pg[m * D + c]) + double(ape[m * D + c]);
            if (lg[m] > mx) mx = lg[m];
        }
        double s = 0.0;
        for (uint32_t m = 0u; m < kpool; ++m) { lg[m] = std::exp(lg[m] - mx); s += lg[m]; }
        for (uint32_t m = 0u; m < kpool; ++m) ref[c] += (lg[m] / s) * double(pv[m * D + c]);
        ss += ref[c] * ref[c];
    }
    const double inv = 1.0 / std::sqrt(ss / double(D) + 1e-5);
    double max_err = 0.0;
    for (uint32_t c = 0u; c < D; ++c) max_err = std::max(max_err, std::fabs(double(out[c]) - ref[c] * inv));
    if (max_err > 1e-5) die("kpool_compress_one mismatch");
    std::printf("[PASS] test_kpool4_indexer_compress (max_err=%.2e)\n", max_err);
}

static void test_rope_and_footprint() {
    static_assert(sizeof(Hy41Tp4Engine) < 16384u, "Hy41Tp4Engine must have tiny stack footprint");
    // Verify RoPE preserves L2 norm on tail 64 dims and leaves nope front untouched
    float v[128];
    for (uint32_t i = 0u; i < 128u; ++i) v[i] = std::sin(0.2f * float(i + 1u));
    float front0 = v[0], front63 = v[63];
    double n_before = 0.0, n_after = 0.0;
    for (uint32_t i = 64u; i < 128u; ++i) n_before += double(v[i]) * double(v[i]);
    Hy41Tp4Engine::rope_tail_interleaved(v, 128u, 64u, 137u, 10000000.0);
    for (uint32_t i = 64u; i < 128u; ++i) n_after += double(v[i]) * double(v[i]);
    if (v[0] != front0 || v[63] != front63 || std::fabs(n_before - n_after) > 1e-4) die("rope_tail_interleaved mismatch");
    std::printf("[PASS] test_rope_and_footprint (sizeof(Hy41Tp4Engine)=%zu B < 16384 B, norm_diff=%.2e)\n",
                sizeof(Hy41Tp4Engine), std::fabs(n_before - n_after));
}

int main() {
    test_ihc_pre_post_head();
    test_engram_hash_and_gate();
    test_kpool4_indexer_compress();
    test_rope_and_footprint();
    std::printf("ALL HY4.1-FLASH MATH TESTS PASSED.\n");
    return 0;
}
