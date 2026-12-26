#pragma once

#include "artifact/gguf.h"
#include <cstdint>
#include <vector>

namespace rocminfer::families::inkling2 {

struct InklingConfig {
    int layers = 0;
    int visits = 0;
    int hidden = 0;
    int q_heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int rel = 0;
    int rel_extent = 0;
    int window = 0;
    int block = 6;
    int taps = 4;
    int gate_rank = 64;
    int loop_start = 6;
    int loop_end = 18;
    int passes = 3;
    int experts = 0;
    int top_k = 0;
    int expert_ff = 0;
    int vocab = 0;
    int vocab_padded = 0;
    bool varying = false;
    float eps = 1e-6f;
    float qk_clip = 22.6274166f;
    float rel_clip = 8.0f;
    float log_alpha = 0.1f;
    float log_floor = 8192.0f;
    float route_scale = 8.0f;
    float gate_cap = 4.0f;
    float up_cap = 25.0f;
    float softcap = 30.0f;
    std::vector<bool> sliding;
};

} // namespace rocminfer::families::inkling2
