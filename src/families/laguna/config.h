#pragma once

#include "artifact/gguf.h"
#include <cstdint>
#include <vector>

namespace rocminfer::families::laguna {

struct LagunaConfig {
    int layers = 0;
    int hidden = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int eps_scale = 0;
    int vocab = 0;
    int experts = 0;
    int top_k = 0;
    int expert_ff = 0;
    int shared_ff = 0;
    int dense_ff = 0;
    int leading_dense = 0;
    int window = 0;
    int swa_period = 4;
    std::vector<std::uint8_t> swa_pattern; // optional per-layer sliding-window flags
    int rope_dim = 0;
    int rope_dim_swa = 0;
    float eps = 1e-6f;
    float rope_base = 500000.0f;
    float rope_base_swa = 10000.0f;
    float rope_factor = 1.0f;
    float rope_scale = 1.0f;
    int yarn_orig_ctx = 0;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    float routed_scale = 1.0f;
    bool routed_norm = true;
    std::vector<int> heads;
};

} // namespace rocminfer::families::laguna
