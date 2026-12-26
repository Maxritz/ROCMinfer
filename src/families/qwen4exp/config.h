#pragma once

#include "artifact/gguf.h"
#include <cstdint>
#include <vector>

namespace rocminfer::families::qwen4exp {

struct Qwen4Config {
    int layers = 40;
    int hidden = 2048;
    int hc_streams = 4;
    int hc_lowrank = 256;
    int q_heads = 16;
    int kv_heads = 2;
    int head_dim = 256;
    int rope_dim = 64;
    float rope_theta = 1e7f;
    int idx_heads = 4;
    int idx_dim = 128;
    int idx_topk = 2048;
    int idx_block = 4;
    int experts = 256;
    int top_k = 8;
    int expert_ff = 512;
    int shared_ff = 512;
    int vocab = 248320;
    int gdn_k_heads = 16;
    int gdn_v_heads = 32;
    int gdn_head_dim = 128;
    int gdn_conv = 4;
    bool gdn_gate_silu = false;
    float eps = 1e-6f;
    int ple_layer = 1;
    int ple_heads = 16;
    int ple_head_dim = 128;
    int ple_ngram = 3;
    int ple_heads_per_ngram = 8;
    int ple_conv_kernel = 4;
    int ple_eos = 248044;
    int idx_budget_blocks = 512;
    bool qsa_sparse = false;
    std::vector<bool> recurrent;
    std::vector<std::uint64_t> ple_multipliers;
    std::vector<std::uint64_t> ple_offsets;
    std::vector<std::uint64_t> ple_vocab_sizes;
    const rocminfer::artifact::GgufTensor* tok_embd = nullptr;
    const rocminfer::artifact::GgufTensor* output = nullptr;
    const rocminfer::artifact::GgufTensor* ple_table = nullptr;
    const rocminfer::artifact::GgufTensor* output_hc_up = nullptr;
    const rocminfer::artifact::GgufTensor* output_hc_down = nullptr;
};

} // namespace rocminfer::families::qwen4exp
