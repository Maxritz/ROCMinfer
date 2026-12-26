#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace rocminfer::families::qwen35 {

struct TensorView {
    std::string name;
    bool ptq1 = false;
    std::uint32_t rows = 0;
    std::uint32_t width = 0;
    std::uint64_t numel = 0;
    std::uint64_t bytes = 0;
    std::uint64_t payload_offset = 0;
    const void* host = nullptr;
    const void* dev = nullptr;
};

struct LayerWeights {
    bool full_attention = false;
    int gdn_index = -1;
    int attn_index = -1;
    TensorView input_norm;
    TensorView post_attention_norm;
    TensorView attn_qkv;
    TensorView attn_gate;
    TensorView ssm_out;
    TensorView ssm_alpha;
    TensorView ssm_beta;
    TensorView ssm_a;
    TensorView ssm_dt_bias;
    TensorView ssm_conv;
    TensorView ssm_norm;
    TensorView attn_q;
    TensorView attn_k;
    TensorView attn_v;
    TensorView attn_output;
    TensorView attn_q_norm;
    TensorView attn_k_norm;
    TensorView ffn_gate;
    TensorView ffn_up;
    TensorView ffn_down;
};

} // namespace rocminfer::families::qwen35
