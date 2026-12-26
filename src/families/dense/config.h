#pragma once

#include "artifact/gguf.h"
#include <cstdint>

namespace rocminfer::families::dense {

struct DenseConfig {
    int layers = 0, hidden = 0, inter = 0, heads = 0, kv_heads = 0, head_dim = 0;
    int rope_dim = 0, vocab = 0, experts = 0, top_k = 0;
    float eps = 1e-6f, rope_theta = 10000.0f;
    bool bitnet = false, qwen2 = false, moe = false;
    bool has_q_bias = false, has_k_bias = false, has_v_bias = false;
    bool has_attn_sub_norm = false, has_ffn_sub_norm = false;
};

} // namespace rocminfer::families::dense
