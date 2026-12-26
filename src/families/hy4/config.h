#pragma once

#include "artifact/gguf.h"
#include <cstdint>
#include <vector>

namespace rocminfer::families::hy4 {

struct Hy4Config {
    int layers = 0, hidden = 0, inter = 0, vocab = 0;
    int hc_streams = 4;
    float eps = 1e-5f, hc_eps = 1e-6f, hc_mag = 2.0f;
    int kv_lora = 0, q_lora = 0, qk_dim = 0, qk_nope = 0, rope_dim = 0, v_dim = 0;
    int window = 0;
    float rope_theta = 10000000.0f, rope_theta_swa = 10000.0f;
    int dense_layers = 0;
    int experts = 0, top_k = 0, expert_ff = 0, expert_lat = 0, shared_count = 1;
    int shared_ff = 0;
    float routed_scale = 1.0f;
    int idx_heads = 0, idx_dim = 0, idx_topk = 0, kpool = 0;
    int n_picks = 0;
    bool select_tail = true;
    std::vector<int> heads;       // per layer
    std::vector<char> swa;        // per layer: 1 sliding window, 0 sparse full
    std::vector<float> swiglu_limits;
    // Engram metadata
    std::vector<int> engram_layers;
    int engram_ngram = 0, engram_heads_per_ngram = 0, engram_head_dim = 0;
    int engram_cols = 0, engram_pad_id = 0;
    std::vector<std::uint64_t> engram_multipliers;
    std::vector<std::uint64_t> engram_offsets;
    std::vector<std::uint64_t> engram_vocab_sizes;
    std::vector<int> engram_token_map;
};

} // namespace rocminfer::families::hy4
