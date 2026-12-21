#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace ninfer::rdna2::ops::ggml {

// Generic GGUF/GGML block-format GPU ops used by the streaming model runtime. All activation
// matrices are FP32 token-major [tokens][width]; weights are the stored ggml blocks.

// out[t * out_stride + r] = dot(dequant(w[r]), x[row_ids ? row_ids[t] : t]).
// w holds `rows` contiguous rows of width `k` in format `type`.
void matmul_f32(std::uint32_t type, const void* w_dev, int rows, int k, const float* x,
                int tokens, int out_stride, float* out, hipStream_t stream,
                const int* x_row_ids = nullptr);

// Decode `rows` contiguous rows of `row_elems` elements from `src_dev` to FP32.
void dequant_rows_f32(std::uint32_t type, const void* src_dev, int rows, int row_elems,
                      float* out, hipStream_t stream);

void rmsnorm_f32(const float* x, const float* weight, float eps, int tokens, int width,
                 float* out, hipStream_t stream, int row_stride = 0);
// DFlash encoder preparation: input is [aux][row_stride_rows][width] (aux-major captured
// target hidden states); sanitize non-finite values (NaN->0, +/-inf->+/-65504), RMS-normalize
// each (aux, token) feature over `width`, multiply by per-aux weights [aux][width], and write
// token-major [tokens][aux * width] ready for the encoder fc matmul.
void rmsnorm_aux_pack_f32(const float* features, const float* aux_weights, float eps,
                          int tokens, int row_stride_rows, int aux_count, int width,
                          float* out, hipStream_t stream);
void copy_f32(const float* src, float* dst, int n, hipStream_t stream);
// Per-head RMSNorm with one shared weight vector of `head_dim` (Qwen3 QK norm).
void rmsnorm_heads_f32(float* x, const float* weight, float eps, int tokens, int heads,
                       int head_dim, hipStream_t stream);
void add_inplace_f32(float* dst, const float* src, int n, hipStream_t stream);
void add_bias_rows_f32(float* x, const float* bias, int tokens, int width,
                       hipStream_t stream);
void silu_mul_f32(const float* gate, const float* up, int n, float* out, hipStream_t stream,
                  float gate_clamp = 0.0f, float up_clamp = 0.0f);
void relu2_mul_f32(const float* gate, const float* up, int n, float* out,
                   hipStream_t stream);
void rope_f32(float* x, const int* positions, int tokens, int heads, int head_dim,
              int rope_start, int rope_dim, const float* inv_freq, bool interleaved,
              hipStream_t stream, int token_stride = 0, int head_stride = 0,
              float rope_scale = 1.0f);
// Same as rope_f32 with implicit positions pos0 + t, avoiding a per-forward host->device
// position copy and its stream synchronization.
void rope_pos_f32(float* x, int pos0, int tokens, int heads, int head_dim, int rope_start,
                  int rope_dim, const float* inv_freq, bool interleaved, hipStream_t stream,
                  int token_stride = 0, int head_stride = 0, float rope_scale = 1.0f);
// Per-row RoPE with explicit host positions (rows may belong to different sequences in one
// launch; positions are passed by value in chunks of 64 rows, avoiding a device copy).
void rope_rows_f32(float* x, const int* positions, int rows, int heads, int head_dim,
                   int rope_start, int rope_dim, const float* inv_freq, bool interleaved,
                   hipStream_t stream, int token_stride = 0, int head_stride = 0,
                   float rope_scale = 1.0f);
// Row-wise argmax over the first `valid` columns of `rows` contiguous `vocab`-wide rows.
// Ties keep the lowest index, matching a strict-greater left-to-right scan.
void argmax_rows_f32(const float* logits, int rows, int vocab, int valid, std::int32_t* out,
                     hipStream_t stream);
// Same argmax plus the softmax probability of the winning token for each row (used to gate
// speculative DFlash verification rows).
void argmax_rows_with_prob_f32(const float* logits, int rows, int vocab, int valid,
                               std::int32_t* out, float* out_prob, hipStream_t stream);
void kv_store_bf16(std::uint16_t* k_cache, std::uint16_t* v_cache, const float* k,
                   const float* v, int tokens, int pos0, int kv_heads, int head_dim,
                   int max_context, hipStream_t stream, int cache_rows = 0);
void attention_gqa_f32(const float* q, const std::uint16_t* k_cache,
                       const std::uint16_t* v_cache, int tokens, int pos0, int max_context,
                       int q_heads, int kv_heads, int head_dim, float* out,
                       hipStream_t stream, float score_scale = 0.0f, int window = 0,
                       int cache_rows = 0);
// Opt-in int8 KV cache: per-(token, kv_head) symmetric int8 K/V plus FP32 scales stored in
// the aligned tail of each cache buffer (which must be at least data + scales bytes).
void kv_store_int8(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                   const float* v, int tokens, int pos0, int kv_heads, int head_dim,
                   int max_context, hipStream_t stream, int cache_rows = 0);
void attention_gqa_int8_f32(const float* q, const std::uint8_t* k_cache,
                            const std::uint8_t* v_cache, int tokens, int pos0,
                            int max_context, int q_heads, int kv_heads, int head_dim,
                            float* out, hipStream_t stream, float score_scale = 0.0f,
                            int window = 0, int cache_rows = 0);
// Opt-in ROT/NVFP4 KV cache (head_dims 32..512 powers of two). bits=4: normalized FWHT +
// symmetric 4-bit per-32-block nibbles with BF16 scales (0.5625 B/elem); bits=8: FWHT + int8
// with FP32 per-32-block scales (1.125 B/elem); bits=16: upstream-compatible NVFP4 (after
// normalized H_D rotation, E2M1 codes + UE4M3 per-16 scales, 144 B per 256-dim head);
// bits=32: FlagRot K-only hybrid of per-32 {I,H32} / whole-head H_D flags in scale-byte bit 7,
// with V fixed to NVFP4; bits=96: query-moment weighted FlagRot K (same layout/flags, each
// candidate chosen by e^T M e over the same-token GQA query vectors; q/q_heads optional, falls
// back to unweighted MSE when q is null); bits=48: SAW-INT4 (block-diagonal H128 rotation +
// per-head asymmetric 4-bit codes with FP32 scale/zero, K and V together; head_dim 128/256/512);
// bits=64: TurboQuant QJL K residual sketch (sign masks + norm) on top of NVFP4 K, with
// V=bits 16 fixed NVFP4 (pair 64/16 only); bits=128: KVLinC 2-bit cache (channel-wise K per
// 128-token group, H_D-rotated token-wise V per 128-channel group, FP16 scale/zero, FP16
// residual tail for the current 128-token group; flat cache, pair 128/128 only); bits=129:
// KVLinC K with a QJL residual sketch (sign-Hadamard of K_residual as R uint32 lane masks +
// FP32 norm per token-head, training-free score correction), pair 129/128 only.
// K and V widths may differ (only 16/16, 32/16, 96/16, 64/16, 128/128 and 129/128).
// Data and scales live in the same k_cache/v_cache buffers; allocate each with
// kv_rot_bytes(rows, kv_heads, head_dim, bits).
std::size_t kv_rot_bytes(int rows, int kv_heads, int head_dim, int bits);
std::size_t kv_rot4_bytes(int rows, int kv_heads, int head_dim);
void kv_store_rot(int k_bits, int v_bits, std::uint8_t* k_cache, std::uint8_t* v_cache,
                  const float* k, const float* v, int tokens, int pos0, int kv_heads,
                  int head_dim, int max_context, hipStream_t stream, int cache_rows = 0,
                  const float* q = nullptr, int q_heads = 0);
void attention_gqa_rot_f32(int k_bits, int v_bits, const float* q,
                           const std::uint8_t* k_cache, const std::uint8_t* v_cache,
                           int tokens, int pos0, int max_context, int q_heads, int kv_heads,
                           int head_dim, float* out, hipStream_t stream,
                           float score_scale = 0.0f, int window = 0, int cache_rows = 0);
// Host-streamed ROT attention (k/v bits 2/4/8, including 4/8 and 8/4 hybrids). The staging
// caches hold `stage_rows` rows in the flat ROT layout; a chunk starts at `chunk_pos0` and
// covers `chunk_rows` rows of history. state_m/state_l are [tokens][q_heads][4] per-warp
// online-softmax state and state_acc is [tokens][q_heads][4][head_dim] in the rotated domain.
// `reset` starts a fresh sequence on the first chunk; call finalize once after the last chunk.
void attention_gqa_rot_stream_chunk_f32(
    int k_bits, int v_bits, const float* q, const std::uint8_t* k_stage,
    const std::uint8_t* v_stage, int stage_rows, int tokens, int q_pos0, int chunk_pos0,
    int chunk_rows, int q_heads, int kv_heads, int head_dim, float* state_m,
    float* state_l, float* state_acc, bool reset, hipStream_t stream,
    float score_scale = 0.0f);
void attention_gqa_rot_stream_finalize_f32(const float* state_m, const float* state_l,
                                           const float* state_acc, int tokens, int q_heads,
                                           int head_dim, float* out, hipStream_t stream);
void kv_store_rot4(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                   const float* v, int tokens, int pos0, int kv_heads, int head_dim,
                   int max_context, hipStream_t stream, int cache_rows = 0);
void attention_gqa_rot4_f32(const float* q, const std::uint8_t* k_cache,
                            const std::uint8_t* v_cache, int tokens, int pos0,
                            int max_context, int q_heads, int kv_heads, int head_dim,
                            float* out, hipStream_t stream, float score_scale = 0.0f,
                            int window = 0, int cache_rows = 0);
// 4 KiB paged BF16 KV cache: page_table[logical_page >> 4] points to a 16-page (64 KiB)
// slab, and page `(logical_page & 15)` lives at slab + (logical_page & 15) * 4096. Each page
// holds `tpp` tokens, each slot laid out as K row then V row (both kv_heads*head_dim bf16).
void kv_store_paged_bf16(const std::uint64_t* page_table, const float* k, const float* v,
                         int tokens, int pos0, int kv_heads, int head_dim, int tpp,
                         int max_context, hipStream_t stream);
void attention_gqa_paged_f32(const float* q, const std::uint64_t* page_table, int tokens,
                             int pos0, int q_heads, int kv_heads, int head_dim, int tpp,
                             float* out, hipStream_t stream, float score_scale = 0.0f,
                             int window = 0);
// Per-page (evictable) 4 KiB paged BF16 KV: page_table[logical_page] is the device address of
// a 4 KiB page (0 if absent); each page slot stores K row then V row. Supports ring caches
// (cache_rows > 0 maps logical positions modulo cache_rows).
void kv_store_paged_page_bf16(const std::uint64_t* page_table, const float* k, const float* v,
                              int tokens, int pos0, int kv_heads, int head_dim, int tpp,
                              int max_context, int cache_rows, hipStream_t stream);
void attention_gqa_paged_page_f32(const float* q, const std::uint64_t* page_table,
                                  int tokens, int pos0, int q_heads, int kv_heads,
                                  int head_dim, int tpp, float* out, hipStream_t stream,
                                  float score_scale = 0.0f, int window = 0,
                                  int cache_rows = 0);
// Fused per-row paged BF16 KV/attention: each row has its own page-table device pointer and
// position (rows may be independent sequences); host arrays are passed by value in 32-row
// launch chunks, preserving the single-table page kernel arithmetic per row.
void kv_store_paged_rows_bf16(const std::uint64_t* const* page_tables, const int* positions,
                              int rows, const float* k, const float* v, int kv_heads,
                              int head_dim, int tpp, int max_context, int cache_rows,
                              hipStream_t stream);
void attention_gqa_paged_rows_f32(const float* q, const std::uint64_t* const* page_tables,
                                  int rows, const int* positions, int q_heads, int kv_heads,
                                  int head_dim, int tpp, float* out, hipStream_t stream,
                                  float score_scale = 0.0f, int window = 0,
                                  int cache_rows = 0);
// Per-head softplus attention output gate: out[t, h, d] *= softplus(gate[t, h]).
void attn_gate_softplus_mul_f32(float* out, const float* gate, int tokens, int heads,
                                int head_dim, hipStream_t stream);
void row_store_bf16(std::uint16_t* dst, const float* src, int tokens, int pos0, int width,
                    int max_context, hipStream_t stream);
// DeepSeek-V2 MLA: q_absorbed[t,h,0..512) = W_k[h]^T q_nope[t,h] using Q4_K rows of
// attn_kv_b [512, 4096] (k rows h*256+0..127) and copies the 64 rotated q_pe values.
// Batched DeepSeek-V2 MLA value projection: one launch for all heads, tokens <= 8.
// wv head h begins at kv_b_dev + (h * 2 * vdim + vdim) * row_bytes (Q4_K, k=kv_rank);
// latent is [heads][tokens][kv_rank]; out writes [tokens][out_stride] at h*vdim columns.
void mla_v_q4k_batched_f32(const void* kv_b_dev, int heads, int vdim, int kv_rank, int tokens,
                           const float* latent, float* out, int out_stride, hipStream_t stream);
// Split MLA value projection (Q4_K rows): head h starts at row head_rows*h + row_offset.
void mla_v_batched_q4k_f32(const void* wv_b_dev, int head_rows, int row_offset, int heads,
                           int vdim, int kv_rank, int tokens, const float* latent, float* out,
                           int out_stride, hipStream_t stream);
void mla_absorb_q4k(const void* kv_b_dev, int tokens, int heads, int nope_dim, int kv_rank,
                    int rope_dim, const float* q_proj, int q_row_stride, int head_dim_q,
                    float* q_cat, hipStream_t stream);
// Split MLA K absorption for block-32 weights [nope_dim, kv_rank, heads] (e.g. GLM-4.7 Q5_0).
void mla_absorb_wk_f32(std::uint32_t type, const void* wk_b_dev, int tokens, int heads,
                       int nope_dim, int kv_rank, int rope_dim, const float* q_proj,
                       int q_row_stride, int head_dim_q, float* q_cat, hipStream_t stream);
// DeepSeek-V2 MLA attention: q_cat [T, heads, 576] against BF16 cache [max_context, 576];
// output latent [heads, T, 512] with the attention score scale applied.
void mla_attention_f32(const float* q_cat, const std::uint16_t* k_cache, int tokens, int pos0,
                       int max_context, int heads, int qk_dim, int v_dim, float score_scale,
                       float* out, hipStream_t stream);
// Softmax over all experts then top-k (descending); optionally renormalize top-k to sum 1.
void route_topk_f32(const float* logits, int tokens, int n_experts, int top_k, bool normalize,
                    std::int32_t* out_ids, float* out_weights, hipStream_t stream);
// Laguna routing: scores = sigmoid(logits); select top-k by scores + bias; route weights are
// the selected unbiased sigmoid scores, optionally sum-normalized and scaled.
void route_sigmoid_topk_f32(const float* logits, const float* bias, int tokens, int n_experts,
                            int top_k, bool normalize, float scale, std::int32_t* out_ids,
                            float* out_weights, hipStream_t stream);
void moe_scatter_add_f32(float* dst, const float* src, const std::int32_t* token_ids,
                         const float* weights, int count, int width, hipStream_t stream);
// Fused MoE expert stages (tokens <= 8):
//   gate/up: out[t*out_stride + r] = silu(gate_w[r].x[t]) * (up_w[r].x[t]),
//            x[t] = x_row_ids ? x[x_row_ids[t]] : x[t].
//   down:    out[token_ids ? token_ids[t] : t][r] += weights[t] * (w[r].x[t]).
bool fused_moe_supported(std::uint32_t type);
bool fused_moe_gate_up_silu_f32(std::uint32_t type, const void* gate_w, const void* up_w,
                                int rows, int k, const float* x, int tokens, int out_stride,
                                float* out, const int* x_row_ids, hipStream_t stream);
bool fused_moe_down_scatter_f32(std::uint32_t type, const void* w, int rows, int k,
                                const float* x, int tokens, int out_stride, float* out,
                                const std::int32_t* token_ids, const float* weights,
                                hipStream_t stream);
// Grouped active-expert stages (arbitrary token count per expert, one launch per batch):
//   gate_up: out[route_slot][r] = silu(gate[r].x_row) * (up[r].x_row), route slots are
//            slot_offsets[e] + local token, x_row selected by x_row_ids[route_slot].
//   down:    partial[route_slot][r] = down[r].x[route_slot].
//   reduce:  out[t][r] = sum_j weights[token_routes[t*top_k + j]] *
//                              partial[token_routes[t*top_k + j]][r].
bool grouped_moe_gate_up_silu_f32(std::uint32_t type, const void* const* gate_ptrs,
                                  const void* const* up_ptrs, const int* counts,
                                  const int* slot_offsets, int n_experts, int rows, int k,
                                  const float* x, int x_tokens, int max_count,
                                  const int* x_row_ids, int out_stride, float* out,
                                  hipStream_t stream);
// DeepSeek-V4.1 variant: BF16-rounds gate/up, clamps gate to <= limit, clamps up to
// [-limit, limit], and BF16-rounds the activation product.
bool grouped_moe_gate_up_clamped_f32(std::uint32_t type, const void* const* gate_ptrs,
                                     const void* const* up_ptrs, const int* counts,
                                     const int* slot_offsets, int n_experts, int rows, int k,
                                     const float* x, int x_tokens, int max_count,
                                     const int* x_row_ids, int out_stride, float* out,
                                     float swiglu_limit, hipStream_t stream);
bool grouped_moe_down_f32(std::uint32_t type, const void* const* w_ptrs, const int* counts,
                          const int* slot_offsets, int n_experts, int rows, int k,
                          const float* x, int x_stride, float* out, int out_stride,
                          int max_count, hipStream_t stream);
void grouped_moe_reduce_f32(const float* partial, const float* weights,
                            const int* token_routes, int tokens, int top_k, int width,
                            float* out, hipStream_t stream);
void moe_build_device_jobs_f32(const int* route_ids, const float* route_w,
                               const std::uint64_t* slot_table, std::uint64_t off_gate,
                               std::uint64_t off_up, std::uint64_t off_down,
                               float weight_scale, int jobs, int topk, std::uint64_t* wg,
                               std::uint64_t* wu, std::uint64_t* wd, float* weighted_w,
                               int* counts, int* offsets, int* token_routes, int* row_ids,
                               hipStream_t stream);
void gather_rows_f32(const float* src, const std::int32_t* row_ids, int count, int width,
                     float* dst, hipStream_t stream);


// Int8 activation quantization and dot4 grouped-MoE stages (Q8_0/Q4_K/Q5_K/Q6_K/IQ2_XXS).
void quantize_x_i8_f32(const float* x, int rows, int k, std::int8_t* xq, float* sx,
                       std::int32_t* sumq, hipStream_t stream);
// Dense Q8_0 matrix multiply against int8-quantized activation rows (V_DOT4_I32_I8 route).
void matmul_q8_0_i8_f32(const void* w_dev, int rows, int k, const std::int8_t* xq,
                        const float* sx, int tokens, int out_stride, float* out,
                        hipStream_t stream);
// Single-token variant that quantizes x into LDS inside the workgroup (one launch instead of
// a separate quantize kernel plus matmul).
void matmul_q8_0_i8_fused_t1_f32(const void* w_dev, int rows, int k, const float* x,
                                 float* out, hipStream_t stream);
// Two-term int8 activation quantization (residual of the first rounding stored as a
// second int8 plane) and Q8_0 matmul consuming both planes; near-int16 activation precision.
void quantize_x_i8_x2_f32(const float* x, int rows, int k, std::int8_t* xq0,
                          std::int8_t* xq1, float* sx0, float* sx1, std::int32_t* sumq0,
                          std::int32_t* sumq1, hipStream_t stream);
void matmul_q8_0_i8_x2_f32(const void* w_dev, int rows, int k, const std::int8_t* xq0,
                           const std::int8_t* xq1, const float* sx0, const float* sx1,
                           int tokens, int out_stride, float* out, hipStream_t stream);

bool ggml_i8_type_supported(std::uint32_t type);
bool grouped_moe_gate_up_silu_i8_f32(std::uint32_t type, const void* const* gate_ptrs,
                                     const void* const* up_ptrs, const int* counts,
                                     const int* slot_offsets, int n_experts, int rows, int k,
                                     const std::int8_t* xq, const float* sx,
                                     const std::int32_t* sumq, int x_tokens, int max_count,
                                     const int* x_row_ids, int out_stride, float* out,
                                     hipStream_t stream);
bool grouped_moe_down_i8_f32(std::uint32_t type, const void* const* w_ptrs, const int* counts,
                             const int* slot_offsets, int n_experts, int rows, int k,
                             const std::int8_t* xq, const float* sx, const std::int32_t* sumq,
                             int max_count, float* out, int out_stride, hipStream_t stream);
bool grouped_moe_gate_up_silu_i8_x2_f32(
    std::uint32_t type, const void* const* gate_ptrs, const void* const* up_ptrs,
    const int* counts, const int* slot_offsets, int n_experts, int rows, int k,
    const std::int8_t* xq0, const std::int8_t* xq1, const float* sx0, const float* sx1,
    const std::int32_t* sumq0, const std::int32_t* sumq1, int x_tokens, int max_count,
    const int* x_row_ids, int out_stride, float* out, hipStream_t stream);
bool grouped_moe_down_i8_x2_f32(
    std::uint32_t type, const void* const* w_ptrs, const int* counts, const int* slot_offsets,
    int n_experts, int rows, int k, const std::int8_t* xq0, const std::int8_t* xq1,
    const float* sx0, const float* sx1, const std::int32_t* sumq0,
    const std::int32_t* sumq1, int max_count, float* out, int out_stride,
    hipStream_t stream);

} // namespace ninfer::rdna2::ops::ggml
