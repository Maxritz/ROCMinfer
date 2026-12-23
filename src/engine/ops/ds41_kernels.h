#pragma once
// DeepSeek-V4.1-Flash native RDNA2 kernels: hyper-connections, packed window/compressed latent
// caches, compressor/indexer, sparse latent attention, MoE routing and the Engram block.
// All activation buffers are token-major FP32 rows; packed cache formats and roundings follow the
// release and llama.cpp's DeepSeek-V4.1 implementation (MIT, ggml-org/llama.cpp deepseek41.cpp /
// deepseek4.cpp) as documented in docs/rdna2/STREAMING_MODELS.md.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace rocminfer::engine::ops::ds41 {

inline constexpr int kLatent = 512;
inline constexpr int kRope = 64;
inline constexpr int kIndexDim = 128;
inline constexpr int kWindowRowBytes = 528; // 512 E4M3 codes + 16 E8M0 scales
inline constexpr int kLatentRowBytes = 288; // 256 bytes E2M1 codes + 32 E4M3 scales
inline constexpr int kKeyRowBytes = 64;     // 128 E2M1 nibbles
inline constexpr int kKeyScaleBytes = 4;    // 4 E8M0 scales

// h[t][s][i] = src[t][i] for every stream s (embedding expansion).
void expand_streams_copy(float* h, const float* src, int tokens, int streams, int hidden,
                         hipStream_t stream);

// Hyper-connection coefficients from the precomputed mixes [T][(2+S)*S] = fn * flatten(h).
void hc_split(const float* h, const float* mixes, int tokens, int streams, int hidden,
              const float* scale, const float* base, float norm_eps, float hc_eps, int iterations,
              float* pre, float* post, float* comb, hipStream_t stream);
// Collapse streams by mix [T][S] (null: stream 0), RMS norm with weight, BF16-round output.
void hc_pre_norm(const float* h, const float* mix, const float* weight, int tokens, int streams,
                 int hidden, float eps, float* out, hipStream_t stream);
// h[t][k] = post[t][k] * y[t] + sum_j comb[t][j][k] * h[t][j], in place.
void hc_post(float* h, const float* y, const float* post, const float* comb, int tokens,
             int streams, int hidden, hipStream_t stream);
// out = bf16(rms(bf16(x)) * w) for rows of n values at stride x_stride.
void rms_rows(const float* x, int x_stride, int n, int tokens, const float* w, float eps,
              float* out, hipStream_t stream);
// Norm + adjacent-pair RoPE (last 64) + BF16 + FP8 (E4M3, per 32) into the window ring.
void kv_post(const float* kv, int kv_stride, int tokens, const float* norm, float eps, int pos0,
             const float* freq, std::uint8_t* cache, int ring, hipStream_t stream);
// Per-head BF16 round + RoPE (last 64 of dim) + optional FP4 E8M0 rounding; out may alias x.
void rotate_heads(const float* x, int tokens, int heads, int dim, int pos0, const float* freq,
                  bool fp4, float* out, hipStream_t stream);
// ratio 1: latent[t] = bf16(rms(bf16(kv[t])) * norm). ratio 2: odd positions pool the pair with
// softmax score weights (previous row in call or tail slot). Non-completing rows get zeros.
void compress(const float* kv, const float* score, int tokens, int ratio, int pos0,
              float* tail_kv, float* tail_score, int slots, int tail_from, const float* norm,
              float eps, float* latent, hipStream_t stream);
void compress_tail(const float* kv, const float* score, int tokens, int pos0, int tail_from,
                   float* tail_kv, float* tail_score, int slots, hipStream_t stream);
// Pack completed compressed rows into the latent cache and the indexer key cache.
void latent_post(const float* latent, const float* key, int tokens, int ratio, int pos0,
                 const float* key_norm, float eps, const float* freq, std::uint8_t* index_cache,
                 std::uint8_t* index_scales, std::uint8_t* kv_cache, hipStream_t stream);
// Index scores per row: sum_h relu(q[t,h] . key[j]) * w[t,h] * weight_scale over j < width.
// Masked-out candidate blocks and j beyond the row's visible count get -infinity.
void index_scores(const float* q, const float* weights, int tokens, int heads, int ratio, int pos0,
                  const std::uint8_t* keys, const std::uint8_t* key_scales,
                  const std::uint32_t* candidate_mask, int candidate_words, int block_size,
                  int width, float weight_scale, float* scores, hipStream_t stream);
// Sparse latent attention: window ring positions then selected compressed latents, with a sink
// logit per head. Output rows are BF16-rounded values in FP32.
void sparse_attention(const float* q, int tokens, int heads, int pos0, const std::uint8_t* window,
                      int ring, int window_size, const std::uint8_t* compressed,
                      const std::int32_t* topk, int k, const float* sinks, float scale, float* out,
                      hipStream_t stream, int win_start = 0);
// De-rope (last 64), BF16, FP8 (E4M3 per 32), then grouped layout [g][T][per*512].
void attention_output(const float* o, int tokens, int heads, int groups, int pos0,
                      const float* freq, float* grouped, hipStream_t stream);
// out = bf16(silu(min(bf16(g), limit)) * clamp(bf16(u), -limit, limit)); out may alias gate.
void clamped_swiglu(const float* gate, const float* up, int rows, int width, float limit,
                    float* out, hipStream_t stream);
// sqrt(softplus) scoring, top-k by s+bias, weights = s / (sum s + 1e-20) * scale.
void route(const float* logits, const float* bias, int tokens, int experts, int top_k, float scale,
           std::int32_t* ids, float* weights, hipStream_t stream);
// In-place BF16 rounding of a float buffer.
void bf16_round_inplace(float* x, std::int64_t n, hipStream_t stream);
// Engram gate: per stream dot of rms(h)*rms(bf16(key))*w, sigmoid(copysign(sqrt(max(|d|,1e-6)),d)),
// h += gate * bf16(value).
void engram_gate(float* h, const float* kv, const float* w, int tokens, int streams, int hidden,
                 float eps, hipStream_t stream);

// ---- DeepSeek-V4 (deepseek4) helpers ----
// Overlap compressor (ratio 4): completed blocks b in [b_first, b_first+n_blocks) pool an
// 8-token softmax window per channel from state tables (state_size rows of width 2*width_out)
// and current-call rows new_kv/new_score (tokens rows of width 2*width_out). First half of
// each row feeds the "previous" 4 tokens, second half the "current" 4 tokens. Output rows are
// raw pooled values, pre-normalization.
void overlap_pool_f32(const float* state_kv, const float* state_score,
                      const float* new_kv, const float* new_score, float* out, int tokens,
                      int pos0, int width_out, int state_size, int b_first, int n_blocks,
                      hipStream_t stream);
// HCA compressor (ratio 128): completed blocks pool 128 rows (state tables state_size rows of
// width 512 plus current rows) with per-channel softmax.
void hca_pool_f32(const float* state_kv, const float* state_score, const float* new_kv,
                  const float* new_score, float* out, int tokens, int pos0, int width,
                  int state_size, int b_first, int n_blocks, hipStream_t stream);
// Normalize pooled compressed rows and pack them into the packed FP4 caches:
//   width 512 (is_key=false): E4M3-scaled E2M1 latent cache row (288 B) at row b;
//   width 128 (is_key=true): E8M0-scaled E2M1 indexer key cache row (64 B + 4 B scales).
// RoPE is applied to the last 64 values at position b*ratio.
void compress_post_pack_f32(const float* lat, int n_blocks, int width, int ratio, int b_base,
                            const float* norm_w, float eps, const float* freq, bool is_key,
                            std::uint8_t* kv_cache, std::uint8_t* key_cache,
                            std::uint8_t* key_scales, hipStream_t stream);
// Persist current-call rows into the per-layer compressor state ring (slot = pos % state_size).
void state_update_f32(float* state_kv, float* state_score, const float* new_kv,
                      const float* new_score, int tokens, int width, int pos0, int state_size,
                      hipStream_t stream);
// DeepSeek-V4 hash-layer routing weights: sqrt(softplus(logit[id])) normalized over the given
// top_k ids (sum clamped below by clamp_min) and scaled.
void route_sqrtsoftplus_given_f32(const float* logits, const int* ids, int tokens, int experts,
                                  int top_k, float scale, float clamp_min, float* weights,
                                  hipStream_t stream);
// Sparse/compressed window attention for DeepSeek-V4: window plus either top-k selected
// compressed rows (all_visible=false) or every visible compressed row j < (p+1)/comp_ratio.
void sparse_attention_v4(const float* q, int tokens, int heads, int pos0,
                         const std::uint8_t* window, int ring, int window_size,
                         const std::uint8_t* compressed, const std::int32_t* topk, int k,
                         int comp_ratio, bool all_visible, const float* sinks, float scale,
                         float* out, hipStream_t stream);
// Weightless per-head RMSNorm in place (DeepSeek-V4 query normalization before RoPE).
void head_rmsnorm_f32(float* x, int tokens, int heads, int head_dim, float eps,
                      hipStream_t stream);
// DeepSeek-V4 output hyper-connection head: mixes[t][0..streams-1] from hc_head_fn applied to
// the flattened streams (before the scalar rms factor), scale[0], base[streams]; collapse
// streams, RMSNorm with out_weight, BF16-round into out.
void hc_head_pre_norm_f32(const float* h, const float* mixes, const float* scale,
                          const float* base, int tokens, int streams, int hidden,
                          float norm_eps, float hc_eps, const float* out_weight, float eps,
                          float* out, hipStream_t stream);

} // namespace rocminfer::engine::ops::ds41
