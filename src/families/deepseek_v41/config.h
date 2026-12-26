#pragma once

#include "artifact/gguf.h"
#include <cstdint>
#include <vector>

namespace rocminfer::families::deepseek_v41 {

struct DeepSeek41Config {
    int layers = 0;
    int hidden = 0;
    int heads = 0;
    int head_dim = 0;
    int rope_dim = 0;
    int q_lora_rank = 0;
    int o_groups = 0;
    int o_lora_rank = 0;
    int window = 0;
    int experts = 0;
    int top_k = 0;
    int expert_ff = 0;
    int expert_shared_count = 1;
    int shared_ff = 0;
    int vocab = 0;
    int hc_streams = 4;
    int hc_iters = 20;
    int index_heads = 0;
    int index_dim = 0;
    int index_topk = 0;
    int candidate_source = -1;
    int candidate_block = 8;
    int candidate_keep = 2048;
    float eps = 1e-20f;
    float hc_eps = 1e-6f;
    float swiglu_limit = 10.0f;
    float routed_scale = 1.5f;
    bool v4 = false;
    int hash_layers = 0;
    std::vector<float> swiglu_limits;
    std::vector<float> swiglu_limits_shexp;
    std::vector<int> ratio;
    std::vector<bool> kv_source;
    std::vector<bool> index_source;
    std::vector<int> kv_from;
    std::vector<int> index_from;
    std::vector<int> engram_layers;
    int engram_columns = 0;
    int engram_head_dim = 256;
    int engram_ngram = 4;
    int engram_pad_id = 2;
    std::vector<std::uint64_t> engram_multipliers;
    std::vector<std::uint64_t> engram_offsets;
    std::vector<std::uint64_t> engram_vocab_sizes;
    std::vector<int> engram_token_map;
};

} // namespace rocminfer::families::deepseek_v41
