#pragma once

#include "artifact/gguf.h"
#include <cstdint>
#include <vector>

namespace rocminfer::families::flint {

struct FlintConfig {
    int layers = 0, hidden = 0, inter = 0, heads = 0, kv_heads = 0, head_dim = 0;
    int experts = 0, top_k = 0, expert_ff = 0, shared_ff = 0, dense_blocks = 0;
    int window = 0, vocab = 0;
    float eps = 1e-6f, rope_theta = 10000.0f;
    std::vector<char> sliding; // 1 = sliding-window mask, 0 = full attention
    std::vector<char> rope;    // 1 = apply RoPE, 0 = no positional encoding
};

} // namespace rocminfer::families::flint
