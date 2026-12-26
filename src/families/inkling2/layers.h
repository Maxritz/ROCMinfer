#pragma once

#include "artifact/gguf.h"
#include "core/device.h"

#include <cstdint>
#include <vector>

namespace rocminfer::families::inkling2 {

struct InklingLayer {
    bool full = false;
    bool core = false;
    int n_attn_queries = 1;
    const rocminfer::artifact::GgufTensor* attn_norm = nullptr;
    const rocminfer::artifact::GgufTensor* q_inp_norm = nullptr;
    const rocminfer::artifact::GgufTensor* k_inp_norm = nullptr;
    const rocminfer::artifact::GgufTensor* v_inp_norm = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_norm = nullptr;
    DeviceBuffer attn_norm_dev, q_inp_norm_dev, k_inp_norm_dev, v_inp_norm_dev, ffn_norm_dev;
    const rocminfer::artifact::GgufTensor* attn_q = nullptr;
    const rocminfer::artifact::GgufTensor* attn_k = nullptr;
    const rocminfer::artifact::GgufTensor* attn_v = nullptr;
    const rocminfer::artifact::GgufTensor* attn_output = nullptr;
    const rocminfer::artifact::GgufTensor* attn_rel = nullptr;
    const rocminfer::artifact::GgufTensor* attn_gate = nullptr;
    const rocminfer::artifact::GgufTensor* attn_sink_proj = nullptr;
    const rocminfer::artifact::GgufTensor* attn_k_conv_proj = nullptr;
    const rocminfer::artifact::GgufTensor* attn_v_conv_proj = nullptr;
    const rocminfer::artifact::GgufTensor* attn_res_query = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_res_query = nullptr;
    const rocminfer::artifact::GgufTensor* loop_msg_query = nullptr;
    const rocminfer::artifact::GgufTensor* ctrl_down[4] = {};
    const rocminfer::artifact::GgufTensor* ctrl_gain[4] = {};
    const rocminfer::artifact::GgufTensor* ctrl_forget[4] = {};
    const rocminfer::artifact::GgufTensor* ffn_gate_inp = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_gate_up = nullptr;
    const rocminfer::artifact::GgufTensor* ffn_down = nullptr;
    DeviceBuffer q_clip_dev, rel_clip_dev, rel_bias_dev;
    DeviceBuffer k_conv_dev, v_conv_dev, attn_post_conv_dev, ffn_post_conv_dev;
    DeviceBuffer attn_res_dev, ffn_res_dev, msg_query_dev, ffn_bias_dev;
    DeviceBuffer gu_scale_dev, down_scale_dev;
    std::uint64_t gu_slice_bytes = 0;
    std::uint64_t down_slice_bytes = 0;
};


struct InklingVisit {
    int layer = 0;
    int pass = 0;
    bool core = false;
    bool has_messages = false;
    bool full = false;
    bool block_start = false;
    int kv_ring = 0;
    // LooM KV sharing (ROCMINFER_RDNA2_INK_LOOM=1): a core layer's loop passes may read the
    // K/V cache of an earlier visit instead of keeping caches of their own.
    // kv_owner is the index of the cache-owning visit, or -1 when this visit owns its cache.
    // kv_write is false on reads-only visits (the paper's publish-once), true when the visit
    // still computes K/V and overwrites the owner's entry (approximation modes).
    int kv_owner = -1;
    bool kv_write = true;
    DeviceBuffer k_cache, v_cache;
};

} // namespace rocminfer::families::inkling2
