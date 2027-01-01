#pragma once

#include "artifact/gguf.h"
#include <cstdint>

namespace rocminfer::families::dense {

struct DenseConfig {
    int layers = 0, hidden = 0, inter = 0, heads = 0, kv_heads = 0, head_dim = 0;
    int rope_dim = 0, vocab = 0, experts = 0, top_k = 0;
    float eps = 1e-6f, rope_theta = 10000.0f;
    bool bitnet = false, qwen2 = false, qwen3 = false, phi3 = false, mistral3 = false,
         qk_norm = false, moe = false;
    // Muse-Glimmer (dense, hybrid SWA/global): embedding RMSNorm, per-head QK norm,
    // RoPE only on sliding-window layers, sigmoid attention gate, post-attention and
    // post-FFN RMSNorm (eps 1e-8), and logit scale + tanh softcap.
    bool muse = false;
    int window = 0;
    float post_eps = 1e-8f;
    float logit_scale = 1.0f;
    float logit_softcap = 0.0f;
    std::vector<std::uint8_t> swa_pattern;
    float rope_attn_scale = 1.0f; // phi3 longrope attn_factor (applied to q as factor^2)
    bool has_q_bias = false, has_k_bias = false, has_v_bias = false;
    bool has_attn_sub_norm = false, has_ffn_sub_norm = false;
};

} // namespace rocminfer::families::dense
