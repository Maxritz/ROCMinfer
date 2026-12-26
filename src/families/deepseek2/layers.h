#pragma once

#include "artifact/gguf.h"
#include "core/device.h"

#include <cstdint>
#include <vector>

namespace rocminfer::families::deepseek2 {

struct DeepSeek2Layer {
    const rocminfer::artifact::GgufTensor* attn_norm = nullptr;
    const rocminfer::artifact::GgufTensor* attn_q = nullptr;
    const rocminfer::artifact::GgufTensor* attn_q_a = nullptr;
    const rocminfer::artifact::GgufTensor* attn_q_a_norm = nullptr;
    const rocminfer::artifact::GgufTensor* attn_q_b = nullptr;
    const rocminfer::artifact::GgufTensor* attn_k_b = nullptr;
    const rocminfer::artifact::GgufTensor* attn_v_b = nullptr;
    const rocminfer::artifact::GgufTensor* attn_kv_a_mqa = nullptr;
    const rocminfer::artifact::GgufTensor* attn_kv_a_norm = nullptr;
    const rocminfer::artifact::GgufTensor* attn_output = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_norm = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_up = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_inp = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_up_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_shexp = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_up_shexp = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down_shexp = nullptr;
    const rocminfer::artifact::GgufTensor* exp_probs_b = nullptr;
    DeviceBuffer attn_norm_dev, kv_a_norm_dev, q_a_norm_dev, ffn_norm_dev, exp_bias_dev;
    std::uint64_t kv_b_offset = 0;
    std::uint64_t k_b_offset = 0;
    std::uint64_t v_b_offset = 0;
};

} // namespace rocminfer::families::deepseek2
