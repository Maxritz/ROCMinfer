#pragma once

#include "artifact/gguf.h"
#include "core/device.h"

#include <cstdint>
#include <vector>

namespace rocminfer::families::qwen35moe {

struct Qwen35MoeLayer {
    bool recurrent = false;
    const rocminfer::artifact::GgufTensor* attn_norm = nullptr;
    const rocminfer::artifact::GgufTensor* post_attention_norm = nullptr;
    DeviceBuffer attn_norm_dev, post_norm_dev;
    const rocminfer::artifact::GgufTensor* attn_q = nullptr;
    const rocminfer::artifact::GgufTensor* attn_k = nullptr;
    const rocminfer::artifact::GgufTensor* attn_v = nullptr;
    const rocminfer::artifact::GgufTensor* attn_output = nullptr;
    DeviceBuffer q_norm_dev, k_norm_dev;
    DeviceBuffer k_cache, v_cache;
    const rocminfer::artifact::GgufTensor* attn_qkv = nullptr;
    const rocminfer::artifact::GgufTensor* attn_gate = nullptr;
    const rocminfer::artifact::GgufTensor* ssm_beta = nullptr;
    const rocminfer::artifact::GgufTensor* ssm_alpha = nullptr;
    const rocminfer::artifact::GgufTensor* ssm_out = nullptr;
    const rocminfer::artifact::GgufTensor* ssm_conv1d = nullptr;
    DeviceBuffer ssm_conv_dev, ssm_a_dev, ssm_dt_dev, ssm_norm_dev;
    DeviceBuffer conv_state, recurrent_state;
    const rocminfer::artifact::GgufTensor* ffn_gate_inp = nullptr;
    const rocminfer::artifact::GgufTensor* shexp_gate_inp = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_shexp = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_up_shexp = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down_shexp = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_up_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down_exps = nullptr;
    DeviceBuffer shexp_gate_dev;
    std::uint64_t gate_exp_row_bytes = 0;
    std::uint64_t up_exp_row_bytes = 0;
    std::uint64_t down_exp_row_bytes = 0;
};

} // namespace rocminfer::families::qwen35moe
