#pragma once

#include "artifact/gguf.h"
#include <cstdint>
#include <vector>

namespace rocminfer::families::gemma4 {

struct Gemma4Config {
    int layers = 0, hidden = 0, inter = 0, heads = 0, vocab = 0, window = 0;
    int expert_count = 0, top_k = 0, expert_ff = 0;
    int head_dim_full = 0, head_dim_swa = 0;
    int per_layer_dim = 0; // Gemma 4 E2B/E4B per-layer input embedding width (0 = none)
    float eps = 1e-6f, rope_theta_full = 1e6f, rope_theta_swa = 1e4f, softcap = 0.0f;
    bool moe = false;
    std::vector<int> kv_heads; // per layer
    std::vector<int> head_dim; // per layer
    std::vector<char> full;    // 1 = full attention (K == V), 0 = sliding window
};

} // namespace rocminfer::families::gemma4
