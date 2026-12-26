#pragma once

#include "artifact/gguf.h"
#include "core/device.h"

#include <cstdint>
#include <vector>

namespace rocminfer::families::flint {

struct FlintLayer {
    const rocminfer::artifact::GgufTensor* attn_norm = nullptr;
    const rocminfer::artifact::GgufTensor* attn_q = nullptr;
    const rocminfer::artifact::GgufTensor* attn_k = nullptr;
    const rocminfer::artifact::GgufTensor* attn_v = nullptr;
    const rocminfer::artifact::GgufTensor* attn_output = nullptr;
    const rocminfer::artifact::GgufTensor* q_norm = nullptr;
    const rocminfer::artifact::GgufTensor* k_norm = nullptr;
    const rocminfer::artifact::GgufTensor* sinks = nullptr;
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
    DeviceBuffer attn_norm_dev, ffn_norm_dev, q_norm_dev, k_norm_dev, sinks_dev;
    DeviceBuffer k_cache, v_cache;
    int cache_rows = 0;
};

} // namespace rocminfer::families::flint
