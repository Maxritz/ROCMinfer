#pragma once

#include "artifact/gguf.h"
#include <cstdint>
#include <vector>

namespace rocminfer::families::k2 {

struct K2Config {
    int layers = 0;
    int hidden = 0;
    int inter = 0;
    int heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int rope_dim = 0;
    int vocab = 0;
    int experts = 0;
    int top_k = 0;
    int expert_ff = 0;
    int shared_ff = 0;
    int dense_lead = 0;
    int val_experts = 0;
    int val_top_k = 0;
    int norm_groups = 1;
    float eps = 1e-6f;
    float rope_theta = 1e7f;
    float routed_scale = 1.0f;
    bool routed_norm = true;
};

} // namespace rocminfer::families::k2
