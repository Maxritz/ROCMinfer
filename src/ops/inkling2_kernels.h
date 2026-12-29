#pragma once
// Inkling 2 native RDNA2 kernels: depth mix, loop controllers, short convolutions, relative
// attention with per-query sinks, MoE routing, SiTU activation and logit softcap.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace rocminfer::ops::inkling2 {

struct MixPtrs {
    const float* p[32];
};

// y = x * rsqrt(mean(x^2) + eps) * (w ? w : 1), FP32 output.
void rmsnorm_rows_f32(const float* x, const float* w, int rows, int width, float eps,
                      float* out, hipStream_t stream);
// Depth attention: out[q][t] = sum_s softmax_s(dot(query[q], rms(states[s][t]))/sqrt(H)) *
// rms(states[s][t]), with eps 1e-6 for the state normalization. out layout is
// [n_queries][tokens][hidden]; queries layout [n_queries][hidden].
void mix_f32(const MixPtrs& states, int n_states, const float* queries, int n_queries, int tokens,
             int hidden, float* out, hipStream_t stream);
// concat[t] = [rms(x[t]); rms(message[t])] (weightless, eps).
void control_inputs_f32(const float* x, const float* message, float* concat, int tokens,
                        int hidden, float eps, hipStream_t stream);
// out = x - tanh(forget) * x + tanh(gain) * message (elementwise over n).
void control_apply_f32(const float* x, const float* message, const float* gain,
                       const float* forget, float* out, int n, hipStream_t stream);
// Per-head clip of q and relative feature with optional log-scaled positions.
// q_raw/q_out layout [tokens][heads][head_dim]; r_raw/r_out layout [tokens][heads][rel].
// q_clip layout [heads][head_dim]; r_clip layout [heads][rel]. May run in place.
void clip_qr_f32(const float* q_raw, const float* r_raw, const float* q_clip,
                 const float* r_clip, float* q_out, float* r_out, int tokens, int heads,
                 int head_dim, int rel, float qk_clip, float rel_clip, bool log_scale,
                 float alpha, float floor, int pos0, hipStream_t stream);
// Causal 4-tap short convolution with static weights [channels][4] and optional per-head
// dynamic taps [tokens][dyn_heads*4] (row index head*4 + lag), reading previous positions from
// the per-visit history ring [history_slots][slot_stride] at site_offset.
void shortconv_f32(const float* x, int x_stride, int col_offset, const float* weight,
                   const float* dynamic, int dyn_heads, const float* history,
                   int history_slots, int slot_stride, int site_offset, int tokens,
                   int channels, int pos0, float scale, float* out, int out_stride,
                   hipStream_t stream);
// Commit raw input rows [tokens][channels] (at x_stride/col_offset) into history slots
// position % history_slots.
void history_commit_f32(const float* x, int x_stride, int col_offset, int tokens, int channels,
                        int pos0, float* history, int history_slots, int slot_stride,
                        int site_offset, hipStream_t stream);
// K L2 clip and V weightless RMSNorm, both stored as FP16 in the cache layout
// [kv_heads][ring_slots][head_dim], slot = position % ring_slots.
void kv_finalize_f16(const float* kconv, const float* vconv, int tokens, int kv_heads,
                     int head_dim, float qk_clip, float v_eps, std::uint16_t* k_cache,
                     std::uint16_t* v_cache, int ring_slots, int pos0, hipStream_t stream);
// Same K L2 clip / V RMSNorm finalized into the rotated 4/8-bit quantized cache layout
// [ring_slots][kv_heads][data | scales] matching ops::ggml::kv_store_rot (head_dim 128).
void kv_finalize_rot(const float* kconv, const float* vconv, int tokens, int kv_heads,
                     int head_dim, float qk_clip, float v_eps, std::uint8_t* k_cache,
                     std::uint8_t* v_cache, int ring_slots, int pos0, int k_bits, int v_bits,
                     hipStream_t stream);
// KIVI preparation: applies the same K L2 clip / V RMSNorm and the Hadamard rotation in
// place on [tokens][kv_heads*head_dim] rows; the caller then stores them with
// ops::ggml::kv_store_kivi (per-channel K over 32-token groups, per-token V groups).
void kv_prepare_kivi(float* k, float* v, int tokens, int kv_heads, int head_dim,
                     float qk_clip, float v_eps, hipStream_t stream);
// Relative-bias attention over the sliding window or full history, with per-head sinks and
// optional sigmoid gate multiplication. Output FP32 [tokens][q_heads*head_dim].
void attention_f32(const float* q, const float* r, const float* table, const float* sinks,
                   const std::uint16_t* k_cache, const std::uint16_t* v_cache, const float* gate,
                   float* out, int tokens, int q_heads, int kv_heads, int head_dim, int rel,
                   int extent, int window, int ring_slots, int pos0, bool sliding, float scale,
                   hipStream_t stream, float* split_state = nullptr, int split_chunks = 0);
void attention_rot_f32(int k_bits, int v_bits, const float* q, const float* r,
                       const float* table, const float* sinks, const std::uint8_t* k_cache,
                       const std::uint8_t* v_cache, const float* gate, float* out, int tokens,
                       int q_heads, int kv_heads, int head_dim, int rel, int extent, int window,
                       int ring_slots, int pos0, bool sliding, float scale,
                       hipStream_t stream, float* split_state = nullptr,
                       int split_chunks = 0);
// Inkling router: sigmoid scores, selection by prob + bias, weights = prob/(sum+1e-20) *
// scale * down_scale[e], pair_scale = gate_up_scale[e] (optional scale tensors).
void route_f32(const float* logits, const float* bias, const float* gu_scale,
               const float* down_scale, int tokens, int experts, int top_k, float scale,
               std::int32_t* ids, float* weights, float* pair_scale, hipStream_t stream);
// SiTU activation of combined [gate(width); up(width)] rows with scalar pair scale.
void situ_mul_f32(const float* gu, int pairs, int width, float pair_scale, float gate_cap,
                  float up_cap, float* out, hipStream_t stream);
// x = cap * tanh(x / cap), in place.
void softcap_f32(float* x, int n, float cap, hipStream_t stream);

// Neutrino native-bit matrix multiply. `data` is the GGUF `nf_data` layout
// [rows/32][groups][16 + group*bits] with scales and codes interleaved by row;
// `table` is nf_table[1347]; activations are row-major int8 with one float scale
// per 128 columns. Output is [tokens][rows]. Supports 3/4/5-bit weights.
void nf_matmul_i8(const std::uint32_t* data, const std::uint32_t* table,
                  const float* activation_scales, const std::int8_t* activation,
                  int n_words, int n_groups, int n_rows, int n_cols, int tokens,
                  float* out, hipStream_t stream,
                  const std::int32_t* row_to_vocab = nullptr, int output_stride = 0);
// Apply Neutrino's sign/Q/Hadamard rotation and quantize to the NF matmul's
// symmetric int8 activation format (one scale per 128 columns).
void nf_rotate_quant_f32(const float* x, const float* sign, const float* q,
                         int n_cols, int n_q, int tokens, float* scales,
                         std::int8_t* quantized, hipStream_t stream);
void nf_scatter_rows_f32(const float* src, const std::int32_t* row_to_vocab,
                         int tokens, int rows, int vocab, float* dst,
                         hipStream_t stream);

// ---- DSpark drafter (Inkling 2 companion, verified by the target) ----
struct DSparkMixArgs {
    const float* taps[8];   // [tap_count][tokens][hidden] (last tap: final normed hidden)
    const float* mix;       // [context_count + 1][tap_count] F32 device
    const float* norm[8];   // [context_count + 1] each [hidden] F32 device
    int tap_count = 0;
    int context_count = 0;  // mixes 0..context_count-1 per layer; mix context_count -> ring
    int tokens = 0;
    int hidden = 0;
    int pos0 = 0;
    int ring_slots = 32;
    int ring_begin = 0;
    float eps = 1e-6f;
    float* out = nullptr;   // [context_count + 1][tokens][hidden] F32
    float* ring = nullptr;  // [ring_slots][hidden] F32
};
void ds_mix_f32(const DSparkMixArgs& args, hipStream_t stream);

// Per-head RMSNorm + NeoX halves RoPE (theta), in place on q [rows][heads][head_dim].
void ds_rotate_q_f32(float* q, const float* norm, int rows, int heads, int head_dim, int pos0,
                     float eps, float theta, hipStream_t stream);

// Projected K/V rows [rows][2*kv_heads*head_dim]: K RMSNorm (key_norm) + RoPE, V raw; F16
// cache layout [kv_heads][slots][head_dim], slot = ring > 0 ? pos % ring : pos, for rows
// [begin, end).
void ds_store_kv_f32(const float* kv, const float* key_norm, int rows, int kv_heads,
                     int head_dim, int stride, int pos0, float eps, float theta, int begin,
                     int end, std::uint16_t* k_cache, std::uint16_t* v_cache, int slots,
                     int ring, hipStream_t stream);

// Joint input [state | embed[prev] | hidden | ctx] and projection (F32 or BF16 rows).
void ds_joint_input_f32(const float* state, const std::uint16_t* embed, const std::int32_t* prev,
                        const float* hidden, const float* ctx, int rank, int hidden_size,
                        float* out, hipStream_t stream);
void ds_joint_f32(const float* x, const void* weight, int weight_type, const float* bias,
                  int rows, int k, float* joint, hipStream_t stream);

// One recurrent step: candidate logits = base + bias + markov_out[v].tanh(joint[2R:3R]),
// softcapped; writes argmax (lowest id ties) to prev and draft, updates state.
void ds_markov_step_f32(const float* joint, float* state, const std::uint16_t* markov_out,
                        const float* out_bias, const std::int32_t* candidate_ids,
                        const float* candidate_values, std::int32_t* prev,
                        std::int32_t* draft, int rank, int candidates, float cap,
                        hipStream_t stream);

// Top `count` candidates per base row by the BF16-truncated float order (ties arbitrary).
void ds_candidates_f32(const float* base, int rows, int vocab, int count, std::int32_t* ids,
                       float* values, hipStream_t stream);

// Uniform (non-causal) GQA attention over [lo, hi] of one sequence's F16 caches.
void ds_attention_f32(const float* q, const std::uint16_t* k_cache,
                      const std::uint16_t* v_cache, float* out, float* partial, int max_splits,
                      int rows, int q_heads, int kv_heads, int head_dim, int slots, int ring,
                      int pos0, int window, float scale, hipStream_t stream);

} // namespace rocminfer::ops::inkling2
