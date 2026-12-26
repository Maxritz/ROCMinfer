#pragma once

#include "artifact/gguf.h"
#include "core/device.h"

#include <cstdint>
#include <vector>

namespace rocminfer::families::gemma4 {

struct Gemma4Layer {
    bool full = false;
    int kv_heads = 0, head_dim = 0;
    const rocminfer::artifact::GgufTensor* attn_norm = nullptr;
    const rocminfer::artifact::GgufTensor* attn_q = nullptr;
    const rocminfer::artifact::GgufTensor* attn_k = nullptr;
    const rocminfer::artifact::GgufTensor* attn_v = nullptr;
    const rocminfer::artifact::GgufTensor* attn_output = nullptr;
    const rocminfer::artifact::GgufTensor* q_norm = nullptr;
    const rocminfer::artifact::GgufTensor* k_norm = nullptr;
    const rocminfer::artifact::GgufTensor* post_attention_norm = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_norm = nullptr;
    const rocminfer::artifact::GgufTensor* post_ffw_norm = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_up = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down = nullptr;
    const rocminfer::artifact::GgufTensor* post_ffw_norm_1 = nullptr;
    const rocminfer::artifact::GgufTensor* post_ffw_norm_2 = nullptr;
    const rocminfer::artifact::GgufTensor* pre_ffw_norm_2 = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_inp = nullptr;
    const rocminfer::artifact::GgufTensor* router_scale = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_up_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ple_inp_gate = nullptr;
    const rocminfer::artifact::GgufTensor* ple_proj = nullptr;
    const rocminfer::artifact::GgufTensor* ple_post_norm = nullptr;
    DeviceBuffer ple_post_norm_dev;
    DeviceBuffer attn_norm_dev, post_attn_norm_dev, ffn_norm_dev, post_ffw_norm_dev;
    DeviceBuffer post_ffw_norm_1_dev, post_ffw_norm_2_dev, pre_ffw_norm_2_dev;
    DeviceBuffer q_norm_dev, k_norm_dev, router_scale_dev;
    float layer_scale = 1.0f;
    std::vector<float> expert_scale;
    DeviceBuffer k_cache, v_cache;
    int cache_rows = 0; // ring rows for sliding layers, 0 (linear) for full layers
    int host_kv_index = -1; // index into the host-backed full-attention KV store
};

} // namespace rocminfer::families::gemma4
