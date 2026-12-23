#pragma once
// Hy4-Flash (hy_v4_flash) native RDNA2 kernels: identity hyper-connections with a
// learned stream collapse, hybrid absorbed gated-MLA attention (learned sinks, sliding
// windows and compressed k-pool top-k sparse selection), Engram block and clamped latent
// MoE SwiGLU. All activations are token-major FP32 rows; KV caches are BF16 rows of
// [kv_lora_rank, qk_rope_head_dim].
#include <hip/hip_runtime.h>
#include <cstdint>

namespace rocminfer::engine::ops::hy4 {

// Expand token embeddings [T][H] into [T][streams][H] identical streams.
void expand_streams_f32(float* h, const float* x, int tokens, int streams, int hidden,
                        hipStream_t stream);

// Hyper-connection gates from mixes [T][2*streams] = (fn * rms(flat(h))):
//   pre = sigmoid(mixes[:, :S] * scale[0] + base[:S]) + hc_eps
//   post = hc_mag * sigmoid(mixes[:, S:] * scale[1] + base[S:]) + hc_eps
void ihc_gates_f32(const float* mixes, const float* scale, const float* base, int tokens,
                   int streams, float hc_eps, float hc_mag, float* pre, float* post,
                   hipStream_t stream);

// Collapse streams: cur[t][d] = sum_s pre[t][s] * h[t][s][d].
// If normalize != 0, also apply out[t][d] = rms(cur[t]) * weight[d] (eps).
void ihc_collapse_norm_f32(const float* h, const float* pre, const float* weight, int tokens,
                           int streams, int hidden, float eps, int normalize, float* out,
                           hipStream_t stream);

// h[t][s][d] += post[t][s] * y[t][d] in place.
void ihc_post_f32(float* h, const float* y, const float* post, int tokens, int streams,
                  int hidden, hipStream_t stream);

// Transpose per-head slices: in layout [t][head][in_head_stride], out layout [head][t][width]
// copied from columns [offset, offset + width).
void transpose_heads_f32(const float* in, int tokens, int heads, int in_head_stride, int offset,
                         int width, float* out, hipStream_t stream);

// Copy last tail_dim columns of each head/token row from [T][heads][src_stride] into
// [T][heads][dst_stride] at its last tail_dim columns.
void copy_head_tail_f32(const float* src, float* dst, int tokens, int heads, int src_stride,
                        int dst_stride, int tail_dim, hipStream_t stream);

// Store BF16 KV latent rows [T][width] into cache rows (flat or ring) at positions pos0+t.
void kv_store_bf16_f32(std::uint16_t* cache, const float* kv, int tokens, int pos0,
                       int cache_rows, int width, hipStream_t stream);

// Absorbed MLA attention with per-head learned sinks. q is [T][heads][qk_dim] (q_nope
// absorbed into kv_rank columns, followed by q_pe); cache rows are BF16 [width=qk_dim]
// holding [kv latent (v_dim), k_pe]. Output is [T][heads][v_dim] latent attention values.
// window > 0 applies a causal sliding-window mask; cache_rows > 0 maps positions mod rows.
// picks != nullptr selects compressed blocks: if qpos/kpool <= n_picks the query attends
// all prior positions; otherwise it attends picks[t*n_picks + j]*kpool .. +kpool-1 for each
// selected block, plus its own incomplete tail block [grp*kpool, qpos] when select_tail.
void mla_attention_f32(const float* q, const std::uint16_t* cache, int tokens, int pos0,
                       int heads, int qk_dim, int v_dim, const float* sinks, float score_scale,
                       int window, int cache_rows, const std::int32_t* picks, int n_picks,
                       int kpool, int select_tail, float* out, hipStream_t stream);

// Host-backed staging variant of absorbed MLA attention. `stage_cache` holds `uint16_t`
// rows staged contiguously by the runtime; rows [0, early_count) are absolute positions
// 0,1,..., then selected complete kpool blocks (each block's rows contiguous) whose staged
// starts are in `stage_picks[t*n_picks + j]` (-1 for unused), then a per-token tail slot
// at tail_start + t*kpool holding tail_len = qpos-grp*kpool+1 rows. Queries with
// grp=qpos/kpool <= n_picks read rows 0..qpos directly.
void mla_attention_staged_f32(const float* q, const std::uint16_t* stage_cache,
                              const std::int32_t* stage_picks, int tokens, int pos0,
                              int heads, int qk_dim, int v_dim, const float* sinks,
                              float score_scale, int n_picks, int kpool, int select_tail,
                              int tail_start, float* out, hipStream_t stream);

// Indexer: pool completed kpool-token blocks (iv = compressor value projection, ig = gate
// projection) with per-position ape softmax over the kpool tokens, compressor RMS norm and
// RoPE on the last rope_dim dims at position block*kpool. Writes pooled rows at block index.
void indexer_pool_f32(const float* iv, const float* ig, const float* tail_iv,
                      const float* tail_ig, const float* ape, const float* comp_norm,
                      const float* inv_freq, float* pooled_cache, int pos0, int tokens,
                      int kpool, int idx_dim, int rope_dim, int b_first, int n_blocks,
                      float eps, hipStream_t stream);

// Copy the chunk's compressor iv/ig rows into the kpool-slot tail ring (slot pos % kpool)
// for blocks that complete in later chunks.
void indexer_tail_write_f32(const float* iv, const float* ig, float* tail_iv, float* tail_ig,
                            int pos0, int tokens, int kpool, int idx_dim, hipStream_t stream);

// Indexer scores[t][g] = sum_h relu(dot(iq[t,h], pooled[g])) * iweights[t,h] for g < grp
// where grp = (pos0+t)/kpool. scores stride is max_blocks.
void indexer_scores_f32(const float* iq, const float* iweights, const float* pooled_cache,
                        float* scores, int tokens, int pos0, int kpool, int idx_heads,
                        int idx_dim, int max_blocks, hipStream_t stream);

// Select top n_picks blocks by score (descending, stable lower-index tie break) for tokens
// whose completed block count exceeds n_picks; writes picks[t*n_picks + j].
void indexer_select_f32(const float* scores, std::int32_t* picks, int tokens, int pos0,
                        int kpool, int max_blocks, int n_picks, hipStream_t stream);

// Engram lookup normalization: out[(t*cols+c)*hd+d] = valid[t*cols+c] *
// rms(rows[(t*cols+c)][hd], eps) * lookup_norm[c][d].
void engram_lookup_norm_f32(const float* rows, const float* lookup_norm, const float* valid,
                            int tokens, int cols, int head_dim, float eps, float* out,
                            hipStream_t stream);

// Engram residual update on the HC stream x [T][streams][H] given kv [T][streams+1][H]:
// key = kv[:, :streams], value = kv[:, streams], dot = sum_d rms(x)*rms(key)*gate /
// sqrt(H), gate_scale = sigmoid(copysign(sqrt(max(|dot|,1e-6)), dot)), signal =
// rms(value, pre_gamma), x += signal * (gate_scale + hc_scale) when any valid column.
void engram_apply_f32(float* h, const float* kv, const float* gate_w, const float* pre_gamma,
                      const float* hc_scale, const float* valid, int tokens, int streams,
                      int hidden, int cols, float eps, hipStream_t stream);

// SwiGLU with Hy4 clamping: out = silu(min(gate, limit)) * clamp(up, -limit, limit).
void swiglu_clamped_f32(const float* gate, const float* up, int n, float limit, float* out,
                        hipStream_t stream);

// Batched per-head MLA value projection for block-32 GGUF weights laid out as
// [heads][v_dim][kv_rank] rows (the stored attn_v_b layout). latent is [T][heads][kv_rank]
// (the attention output), out is [T][out_stride] with row h*v_dim + v written for each head.
// Supported types: Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/IQ4_NL/MXFP4 and the ROCm block-32 formats.
void mla_v_batched_f32(std::uint32_t type, const void* wv_b, int tokens, int heads, int v_dim,
                       int kv_rank, const float* latent, int out_stride, float* out,
                       hipStream_t stream);

} // namespace rocminfer::engine::ops::hy4
