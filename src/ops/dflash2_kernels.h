#pragma once
// DFlash2 masked-block drafter native RDNA2 kernels: dynamic grouped 2-tap convolution,
// symmetric-window attention over a context ring plus a proposal block, top-16 candidates and
// the conditional codebook selector.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace rocminfer::ops::dflash2 {

// Dynamic grouped 2-tap convolution (group width 16, hidden = 16 * groups):
// side 0 writes out[t,h] = (base[0,h] + coeff[t,0,g]) * x[t,h]
//                        + I(t>0) (base[1,h] + coeff[t,1,g]) * x[t-1,h]
// side 1 adds to out:      out[t,h] += (base[2,h] + coeff[t,2,g]) * x[t,h]
//                        + I(t>0) (base[3,h] + coeff[t,3,g]) * x[t-1,h]
// base is F32 [4][hidden] in (side*2 + tap) order; coeff is F32 [rows][4*groups].
// Pack target taps [taps][tap_rows_cap][hidden] rows [row0, row0+rows) into
// out [rows][taps * hidden].
void pack_features_f32(const float* taps, int tap_rows_cap, int row0, int rows, int taps_count,
                       int hidden, float* out, hipStream_t stream);

void conv2_f32(const float* x, const float* coeff, const float* base, int rows, int hidden,
               int groups, int side, float* out, hipStream_t stream);

// Normalize keys with key_norm (per head, RMSNorm) and NeoX halves RoPE at rope_pos0+t;
// store K/V into a proposal-block F16 cache [kv_heads][rows][head_dim], slot t.
// kv layout [rows][2 * kv_heads * head_dim].
void store_block_kv_f32(const float* kv, const float* key_norm, int rows, int kv_heads,
                        int head_dim, int stride, int rope_pos0, float eps, float theta,
                        std::uint16_t* k_cache, std::uint16_t* v_cache, hipStream_t stream);

// Non-causal symmetric-window GQA attention over a context ring [kv_heads][ctx_slots][D] and
// the current block [kv_heads][rows][D], both F16. Query row t has position frontier + t;
// context keys are visible for |pos_key - pos_query| < window, block keys for all j.</br>
// q/out layout [rows][q_heads * head_dim] F32. group = q_heads / kv_heads must be 1..8.
// causal: block row t sees block rows j <= t only (Qwen4's DFlash2); the window term is
// unchanged.
void attention_f32(const float* q, const std::uint16_t* ctx_k, const std::uint16_t* ctx_v,
                   int ctx_slots, const std::uint16_t* blk_k, const std::uint16_t* blk_v,
                   float* out, int rows, int q_heads, int kv_heads, int head_dim, int frontier,
                   int window, float scale, bool causal, hipStream_t stream);

// Top-k candidates per row of mutable FP32 logits [rows][vocab], over columns [0, valid),
// descending score with lower id first on ties (NaN skipped). Selected columns are set to
// -INFINITY in logits. out_ids/out_scores layout [rows][k]; unfilled slots hold id 0, -inf.
void topk_f32(float* logits, int rows, int vocab, int valid, int k, std::int32_t* out_ids,
              float* out_scores, hipStream_t stream);

// One step of the DFlash2 conditional selector over Q4_K codebook rows of rank 256:
//   prod[r] = pred[pred_token][r] * g[r]
//   edge[c] = unary[c] + sum_r prod[r] * succ[cand_ids[c]][r]
//   edge[c] = softcap > 0 ? softcap * tanh(edge[c] / softcap) : edge[c]
// selects the lowest-rank argmax and writes it to *draft and *prev.
void selector_step_q4k_f32(const std::uint8_t* pred_codebook, const std::uint8_t* succ_codebook,
                           const float* g, const std::int32_t* cand_ids, const float* cand_scores,
                           std::int32_t* prev, std::int32_t* draft, int rank, int count,
                           float softcap, hipStream_t stream);
// Same selector over Q2_0 (type 42) codebook rows: 256 values = 4 x 64-value blocks x 18 B.
void selector_step_q2_0_f32(const std::uint8_t* pred_codebook, const std::uint8_t* succ_codebook,
                            const float* g, const std::int32_t* cand_ids,
                            const float* cand_scores, std::int32_t* prev, std::int32_t* draft,
                            int rank, int count, float softcap, hipStream_t stream);
// Same selector over Q8_0 (type 8) codebook rows: 256 values = 8 x 32-value blocks x 34 B.
void selector_step_q8_0_f32(const std::uint8_t* pred_codebook, const std::uint8_t* succ_codebook,
                            const float* g, const std::int32_t* cand_ids,
                            const float* cand_scores, std::int32_t* prev, std::int32_t* draft,
                            int rank, int count, float softcap, hipStream_t stream);
// Same selector over BF16 (type 30) codebook rows: 256 values = 256 bf16 = 512 B.
void selector_step_bf16_f32(const std::uint8_t* pred_codebook, const std::uint8_t* succ_codebook,
                            const float* g, const std::int32_t* cand_ids,
                            const float* cand_scores, std::int32_t* prev, std::int32_t* draft,
                            int rank, int count, float softcap, hipStream_t stream);

} // namespace rocminfer::ops::dflash2
