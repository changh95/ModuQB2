// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bh_gsq {

struct GlimmerGenParams {
    uint32_t max_new_tokens = 128;
    float temperature = 0.0f;  // 0.0 = greedy argmax
    float top_p = 0.95f;
    uint32_t seed = 42;
};

struct GlimmerGenResult {
    std::vector<uint32_t> generated_tokens;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
};

// Pack Muse-Glimmer-1.5-30B safetensors into 4-chip Blackhole TP=4 binary cache (<out_dir>/meta.bin + chip0..3.bin)
// preset: "bfp4" (BFP8 attn/head + BFP4_b GSQ MLP) or "rco35" (BFP8 attn/head + ISTA-DASLab RCO BFP2_b/4_b MLP)
void glimmer_pack_checkpoint(const std::string &hf_dir, const std::string &out_dir, const std::string &preset,
                             const std::string &rco_alloc_path = "");

// Run greedy/sampled generation or streaming daemon on 4 real Blackhole chips (0..3) from packed cache
int cmd_glimmer_run(const std::string &cache_dir, const std::vector<uint32_t> &prompt_tokens,
                    const GlimmerGenParams &params, bool daemon_mode);

} // namespace bh_gsq
