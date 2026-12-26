#pragma once

#include "artifact/gguf.h"
#include "core/device.h"

#include <cstdint>
#include <vector>

namespace rocminfer::families::deepseek_v41 {

struct DeepSeek41Layer {
    const rocminfer::artifact::GgufTensor* attn_q_a = nullptr;
    const rocminfer::artifact::GgufTensor* attn_kv = nullptr;
    const rocminfer::artifact::GgufTensor* attn_q_b = nullptr;
    const rocminfer::artifact::GgufTensor* attn_output_a = nullptr;
    const rocminfer::artifact::GgufTensor* attn_output_b = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_inp = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_up_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_shexp = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_up_shexp = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down_shexp = nullptr;
    const rocminfer::artifact::GgufTensor* hc_attn_fn = nullptr;
    const rocminfer::artifact::GgufTensor* hc_ffn_fn = nullptr;
    const rocminfer::artifact::GgufTensor* compressor_kv = nullptr;
    const rocminfer::artifact::GgufTensor* compressor_gate = nullptr;
    const rocminfer::artifact::GgufTensor* index_attn_k = nullptr;
    const rocminfer::artifact::GgufTensor* index_attn_q_b = nullptr;
    const rocminfer::artifact::GgufTensor* index_proj = nullptr;
    const rocminfer::artifact::GgufTensor* engram_kv = nullptr;
    DeviceBuffer attn_norm_dev, q_a_norm_dev, kv_a_norm_dev, ffn_norm_dev;
    DeviceBuffer sinks_dev, router_bias_dev;
    DeviceBuffer hc_attn_base_dev, hc_attn_scale_dev, hc_ffn_base_dev, hc_ffn_scale_dev;
    DeviceBuffer compressor_norm_dev, index_k_norm_dev, engram_gate_dev;
    DeviceBuffer window_cache, latent_cache, key_cache, key_scale_cache, tail_kv, tail_score;
    int ratio = 0;
    bool kv_source = false;
    bool index_source = false;
    bool candidate_source = false;
    bool uses_candidates = false;
    int kv_from = -1;
    int index_from = -1;
    int engram_module = -1;
    std::uint64_t output_a_row_bytes = 0;
    std::uint64_t gate_exp_row_bytes = 0;
    std::uint64_t up_exp_row_bytes = 0;
    std::uint64_t down_exp_row_bytes = 0;
    // DeepSeek-V4 extensions
    bool hash_layer = false;
    float swiglu_limit = 10.0f;
    float swiglu_limit_shexp = 10.0f;
    const rocminfer::artifact::GgufTensor* ffn_gate_tid2eid = nullptr;
    std::vector<std::int32_t> tid2eid_host;
    const rocminfer::artifact::GgufTensor* comp_ape = nullptr;
    const rocminfer::artifact::GgufTensor* idx_comp_kv = nullptr;
    const rocminfer::artifact::GgufTensor* idx_comp_gate = nullptr;
    const rocminfer::artifact::GgufTensor* idx_comp_ape = nullptr;
    DeviceBuffer comp_ape_dev, idx_comp_ape_dev, idx_comp_norm_dev;
    DeviceBuffer state_kv, state_score, lid_state_kv, lid_state_score;
};

} // namespace rocminfer::families::deepseek_v41
