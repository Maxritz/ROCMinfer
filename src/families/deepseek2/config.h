#pragma once

#include "artifact/gguf.h"
#include <cstdint>
#include <vector>

namespace rocminfer::families::deepseek2 {

struct DeepSeek2Config {
    int layers = 0;
    int hidden = 0;
    int heads = 0;
    int head_dim_k = 0;
    int head_dim_v = 0;
    int rope_dim = 0;
    int nope_dim = 0;
    int kv_rank = 0;
    int q_lora_rank = 0;
    bool split_mla = false;
    bool gating_sigmoid = false;
    int dense_ff = 0;
    int experts = 0;
    int top_k = 0;
    int expert_ff = 0;
    int shared_ff = 0;
    int dense_layers = 1;
    int vocab = 0;
    float eps = 1e-6f;
    float rope_theta = 10000.0f;
    float rope_factor = 40.0f;
    int yarn_orig_ctx = 4096;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    float yarn_log_mul = 0.0f;
    float score_scale = 0.0f;
    float expert_weight_scale = 1.0f;
    bool expert_weight_norm = false;
};

} // namespace rocminfer::families::deepseek2
