#pragma once

#include "artifact/gguf.h"
#include "core/device.h"

#include <cstdint>
#include <vector>

namespace rocminfer::families::hy4 {

struct Hy4Layer {
    bool swa = false;
    int heads = 0;
    const rocminfer::artifact::GgufTensor* attn_q_a = nullptr;
    const rocminfer::artifact::GgufTensor* attn_q_b = nullptr;
    const rocminfer::artifact::GgufTensor* attn_kv_a_mqa = nullptr;
    const rocminfer::artifact::GgufTensor* attn_k_b = nullptr;
    const rocminfer::artifact::GgufTensor* attn_v_b = nullptr;
    const rocminfer::artifact::GgufTensor* attn_gate = nullptr;
    const rocminfer::artifact::GgufTensor* attn_output = nullptr;
    const rocminfer::artifact::GgufTensor* attn_sinks = nullptr;
    const rocminfer::artifact::GgufTensor* hc_attn_fn = nullptr;
    const rocminfer::artifact::GgufTensor* hc_ffn_fn = nullptr;
    DeviceBuffer attn_norm_dev, post_attn_norm_dev, ffn_norm_dev, post_ffw_norm_dev;
    DeviceBuffer q_a_norm_dev, kv_a_norm_dev, sinks_dev;
    DeviceBuffer hc_attn_base_dev, hc_attn_scale_dev, hc_ffn_base_dev, hc_ffn_scale_dev;
    DeviceBuffer k_cache;
    int cache_rows = 0;
    // Indexer (sparse layers only)
    const rocminfer::artifact::GgufTensor* idx_q_b = nullptr;
    const rocminfer::artifact::GgufTensor* idx_k = nullptr;
    const rocminfer::artifact::GgufTensor* idx_proj = nullptr;
    const rocminfer::artifact::GgufTensor* idx_comp_value = nullptr;
    const rocminfer::artifact::GgufTensor* idx_comp_gate = nullptr;
    DeviceBuffer idx_k_norm_dev, idx_comp_norm_dev, idx_comp_ape_dev;
    DeviceBuffer idx_pooled, idx_tail_iv, idx_tail_ig;
    // Engram block (if layer is in engram_layers)
    int engram_module = -1;
    const rocminfer::artifact::GgufTensor* engram_kv = nullptr;
    DeviceBuffer engram_kv_b_dev, engram_gate_dev, engram_lookup_norm_dev,
        engram_pre_gamma_dev, engram_hc_scale_dev;
    // Dense or latent MoE FFN
    const rocminfer::artifact::GgufTensor* ffn_gate = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_up = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_inp = nullptr;
    const rocminfer::artifact::GgufTensor* router_bias = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_routed_down = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_routed_up = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_up_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down_exps = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_shexp = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_up_shexp = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down_shexp = nullptr;
    DeviceBuffer router_bias_dev;
    std::uint64_t gate_slice_bytes = 0, up_slice_bytes = 0, down_slice_bytes = 0;
    int shared_ff = 0;
    std::unique_ptr<std::uint16_t[]> host_kv;
};

} // namespace rocminfer::families::hy4
