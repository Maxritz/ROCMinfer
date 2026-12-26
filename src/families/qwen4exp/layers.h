#pragma once

#include "artifact/gguf.h"
#include "core/device.h"

#include <cstdint>
#include <vector>

namespace rocminfer::families::qwen4exp {

struct Qwen4Layer {
    bool recurrent = false;
    const rocminfer::artifact::GgufTensor* hc_attn_norm = nullptr;
    const rocminfer::artifact::GgufTensor* hc_attn_up = nullptr;
    const rocminfer::artifact::GgufTensor* hc_attn_down_inject = nullptr;
    const rocminfer::artifact::GgufTensor* hc_attn_down = nullptr;
    const rocminfer::artifact::GgufTensor* hc_attn_inject = nullptr;
    const rocminfer::artifact::GgufTensor* hc_ffn_norm = nullptr;
    const rocminfer::artifact::GgufTensor* hc_ffn_up = nullptr;
    const rocminfer::artifact::GgufTensor* hc_ffn_down_inject = nullptr;
    const rocminfer::artifact::GgufTensor* hc_ffn_down = nullptr;
    const rocminfer::artifact::GgufTensor* hc_ffn_inject = nullptr;
    DeviceBuffer hc_attn_norm_dev, hc_ffn_norm_dev;
    // GDN
    const rocminfer::artifact::GgufTensor* attn_qkv_gate = nullptr;
    const rocminfer::artifact::GgufTensor* attn_qkv = nullptr;
    const rocminfer::artifact::GgufTensor* attn_gate = nullptr;
    const rocminfer::artifact::GgufTensor* ssm_beta_alpha = nullptr;
    const rocminfer::artifact::GgufTensor* ssm_beta = nullptr;
    const rocminfer::artifact::GgufTensor* ssm_alpha = nullptr;
    const rocminfer::artifact::GgufTensor* ssm_out = nullptr;
    const rocminfer::artifact::GgufTensor* ssm_conv1d = nullptr;
    DeviceBuffer ssm_conv_dev, ssm_a_dev, ssm_dt_dev, ssm_norm_dev;
    DeviceBuffer conv_state, recurrent_state;
    // QSA
    const rocminfer::artifact::GgufTensor* attn_q = nullptr;
    const rocminfer::artifact::GgufTensor* attn_k = nullptr;
    const rocminfer::artifact::GgufTensor* attn_v = nullptr;
    const rocminfer::artifact::GgufTensor* attn_output = nullptr;
    const rocminfer::artifact::GgufTensor* idx_q_proj = nullptr;
    const rocminfer::artifact::GgufTensor* idx_k_proj = nullptr;
    DeviceBuffer q_norm_dev, k_norm_dev, idx_q_norm_dev, idx_k_norm_dev;
    DeviceBuffer k_cache, v_cache;
    // Paged KIVI side buffers: FP32 residual window and 32-token K group scales.
    DeviceBuffer kivi_k_window, kivi_v_window, kivi_k_group_scales;
    // MoE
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
    // PLE (layer 1)
    int ple_module = -1;
    const rocminfer::artifact::GgufTensor* ple_key = nullptr;
    const rocminfer::artifact::GgufTensor* ple_value = nullptr;
    const rocminfer::artifact::GgufTensor* ple_conv1d = nullptr;
    DeviceBuffer ple_norm_key_dev, ple_norm_query_dev, ple_norm_conv_dev, ple_conv_dev;
};

} // namespace rocminfer::families::qwen4exp
