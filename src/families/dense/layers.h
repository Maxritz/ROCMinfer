#pragma once

#include "artifact/gguf.h"
#include "core/device.h"

#include <cstdint>

namespace rocminfer::families::dense {

struct DenseLayer {
    const rocminfer::artifact::GgufTensor* attn_norm = nullptr;
    const rocminfer::artifact::GgufTensor* attn_q = nullptr;
    const rocminfer::artifact::GgufTensor* attn_k = nullptr;
    const rocminfer::artifact::GgufTensor* attn_v = nullptr;
    const rocminfer::artifact::GgufTensor* attn_output = nullptr;
    const rocminfer::artifact::GgufTensor* attn_q_bias = nullptr;
    const rocminfer::artifact::GgufTensor* attn_k_bias = nullptr;
    const rocminfer::artifact::GgufTensor* attn_v_bias = nullptr;
    const rocminfer::artifact::GgufTensor* attn_sub_norm = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_norm = nullptr;
    const rocminfer::artifact::GgufTensor* attn_q_norm = nullptr;
    const rocminfer::artifact::GgufTensor* attn_k_norm = nullptr;
    const rocminfer::artifact::GgufTensor* attn_post_norm = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_post_norm = nullptr;
    const rocminfer::artifact::GgufTensor* attn_gate = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_up = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_sub_norm = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_inp = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_up_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down_exps = nullptr;
    DeviceBuffer attn_norm_dev, ffn_norm_dev, attn_sub_norm_dev, ffn_sub_norm_dev;
    DeviceBuffer q_norm_dev, k_norm_dev, attn_post_norm_dev, ffn_post_norm_dev;
    DeviceBuffer q_bias_dev, k_bias_dev, v_bias_dev;
    bool swa = false;
    DeviceBuffer k_cache, v_cache;
};

} // namespace rocminfer::families::dense
