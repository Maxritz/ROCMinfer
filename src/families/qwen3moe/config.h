#pragma once

#include <cstdint>

namespace rocminfer::families::qwen3moe {

struct Qwen3MoeConfig {
    int layers = 0;
    int hidden = 0;
    int heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int rope_dim = 0;
    int experts = 0;
    int top_k = 0;
    int expert_ff = 0;
    int vocab = 0;
    float eps = 1e-6f;
    float rope_theta = 1e7f;
};

} // namespace rocminfer::families::qwen3moe
