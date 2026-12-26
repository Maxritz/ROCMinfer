#pragma once

#include "artifact/gguf.h"
#include "core/device.h"

#include <cstdint>

namespace rocminfer::families::qwen3moe {

struct Qwen3MoeLayer {
    const rocminfer::artifact::GgufTensor* attn_norm = nullptr;
    const rocminfer::artifact::GgufTensor* attn_q = nullptr;
    const rocminfer::artifact::GgufTensor* attn_k = nullptr;
    const rocminfer::artifact::GgufTensor* attn_v = nullptr;
    const rocminfer::artifact::GgufTensor* attn_output = nullptr;
    const rocminfer::artifact::GgufTensor* attn_q_norm = nullptr;
    const rocminfer::artifact::GgufTensor* attn_k_norm = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_norm = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_inp = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_up_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down_exps = nullptr;
    DeviceBuffer attn_norm_dev, ffn_norm_dev, q_norm_dev, k_norm_dev;
};

} // namespace rocminfer::families::qwen3moe
