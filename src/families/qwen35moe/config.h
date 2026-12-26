#pragma once

#include <cstdint>
#include <vector>

namespace rocminfer::families::qwen35moe {

struct Qwen35MoeConfig {
    int layers = 0, nextn = 0, hidden = 0, heads = 0, kv_heads = 0, head_dim = 0, rope_dim = 0;
    int experts = 0, top_k = 0, expert_ff = 0, shared_ff = 0;
    int gdn_k_heads = 0, gdn_v_heads = 0, gdn_head_dim = 0, gdn_conv = 0;
    int vocab = 0;
    float eps = 1e-6f, rope_theta = 1e7f;
    std::vector<bool> recurrent;
};

} // namespace rocminfer::families::qwen35moe
