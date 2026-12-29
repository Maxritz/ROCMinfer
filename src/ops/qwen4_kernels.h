#pragma once
// Qwen4Exp (Qwen4-35B-A3B / Qwen3.8-Flash-Next) native RDNA2 kernels: grouped-stream
// hyper-connections, PLE convolution/gate, Gated DeltaNet convolution/recurrence/gated norm,
// QSA projection split/gate and MoE shared-expert helpers. Token-major FP32 activations.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace rocminfer::ops::qwen4 {

// Per-stream grouped RMSNorm: out[t][g][d] = in[t][g][d] * rsqrt(mean_d(in^2)+eps) *
// weight[g][d]. GGUF zero-centred norms are stored as 1+w, so the stored weight is used directly.
void group_rmsnorm_f32(const float* in, const float* weight, float eps, int tokens, int groups,
                       int width, float* out, hipStream_t stream);

// HC read step: lo = silu(down[0..lowrank) / streams) where down rows are [lowrank + streams].
void hc_lo_f32(const float* down, int tokens, int lowrank, int streams, float* lo,
               hipStream_t stream);
// Gate = sigmoid(up @ lo) folded here: mixed[t][d] = (1/S) sum_c sigmoid(gate[t][c][d]) *
// xn[t][c][d]; w_inj[t][c] = 2*sigmoid(down[t][LR+c]/S) when has_inject.
void hc_read_combine_f32(const float* xn, const float* gate, const float* down, int tokens,
                         int streams, int hidden, int lowrank, float* mixed, float* w_inj,
                         bool has_inject, hipStream_t stream);
// R[t][c][d] += y[t][d] * w_inj[t][c].
void hc_post_f32(float* h, const float* y, const float* w_inj, int tokens, int streams,
                 int hidden, hipStream_t stream);

// PLE gate: per token/stream g = sigmoid(copysign(sqrt(max(|dot(k,q)/sqrt(H)|,1e-6)), dot));
// out[t][c][d] = g * value[t][d].
void ple_gate_f32(const float* k, const float* q, const float* value, int tokens, int streams,
                  int hidden, float* g_out, hipStream_t stream);
// Depthwise causal conv (kernel taps oldest first, dilation = history_rows/(kernel-1) = 3) + SiLU.
// history is [9][channels] updated in place; weight is [channels][kernel] oldest first.
void ple_conv_f32(float* history, const float* n_new, const float* weight, int tokens,
                  int channels, float* out, hipStream_t stream);
// Batched one-token PLE conv for independent sequences: histories is a host array of `rows`
// device history pointers, n_new/out are [rows][channels]. Rows are processed in chunks of 32.
void ple_conv_batch_f32(float* const* histories, const float* n_new, const float* weight,
                        int rows, int channels, float* out, hipStream_t stream);
// R += G + conv.
void ple_add_f32(float* h, const float* g, const float* conv, int tokens, int streams,
                 int hidden, hipStream_t stream);

// Gated DeltaNet causal conv (kernel 4, no dilation) + SiLU in place on channels [0,channels)
// of qkvz [tokens][stride]; state is [3][channels] raw pre-conv values, updated in place.
void gdn_conv_silu_f32(float* qkvz, const float* weight, float* state, int tokens, int channels,
                       int stride, hipStream_t stream);
// Fused GDN preparation: conv+SiLU on q/k/v channels followed by per-head L2 norm of q (scale
// 1/sqrt(head_dim)) and k (scale 1) in place. v heads are conv+SiLU only; z channels untouched.
void gdn_prep_f32(float* qkvz, const float* weight, float* state, int tokens, int v_heads,
                  int k_heads, int head_dim, int stride, float eps, hipStream_t stream);
// Batched one-token GDN prep for independent sequences: states is a host array of `rows`
// per-sequence conv-state device pointers; qkvz is [rows][stride]. Chunks of 32.
void gdn_prep_batch_f32(float* qkvz, const float* weight, float* const* states, int rows,
                        int v_heads, int k_heads, int head_dim, int stride, float eps,
                        hipStream_t stream);
// Fused GDN controls + recurrence + gated RMS norm with sigmoid(z) gate. Computes
// beta = sigmoid(ba), decay = exp(a * softplus(ba + dt_bias)), updates the coalesced
// recurrent state, and writes the gated output [tokens][v_heads*head_dim].
void gdn_recurrent_norm_f32(const float* qkvz, float* state, float* out, int tokens, int v_heads,
                            int k_heads, int head_dim, int q_offset, int k_offset, int v_offset,
                            int z_offset, int stride, const float* ba, const float* dt_bias,
                            const float* ssm_a, const float* norm_w, float eps,
                            hipStream_t stream, bool gate_silu = false);
// Tree verification of the gated delta rule (Twig): solves every node of a proposal tree
// exactly from one immutable pre-tree state (`state_pre` is not modified) using the
// ancestor-masked (I+G)^-1 Neumann solve, and writes the gated output per node. `parent`
// is a device int array in topological order; `nodes` <= 8; `head_dim` must be 128.
// Chunkwise GDN prefill (WY/UT form), chunk 16, head_dim 128. Algebra validated on the
// host with a nonzero initial state; the serial GDN kernel is the GPU oracle.
void gdn_chunk_prefill_f32(const float* qkvz, float* state, float* out, int tokens,
                           int v_heads, int k_heads, int head_dim, int q_offset, int k_offset,
                           int v_offset, int z_offset, int stride, const float* ba,
                           const float* dt_bias, const float* ssm_a, const float* norm_w,
                           float eps, hipStream_t stream, bool gate_silu = false);
// `u_out` [node][v_heads][head_dim] and `p_out` [node][v_heads] (both optional) receive
// the solved factors for gdn_tree_commit_f32.
void gdn_tree_verify_f32(const float* qkvz, const float* state_pre, const int* parent,
                         float* out, int nodes, int v_heads, int k_heads, int head_dim,
                         int q_offset, int k_offset, int v_offset, int z_offset, int stride,
                         const float* ba, const float* dt_bias, const float* ssm_a,
                         const float* norm_w, float eps, hipStream_t stream,
                         bool gate_silu = false, float* u_out = nullptr,
                         float* p_out = nullptr);
// Accepted-path commit: advances `state` (holding S_pre) by the accepted nodes,
// S_new = P_A S_pre + sum k_t U_t^T, using the factors exported by the tree verify.
void gdn_tree_commit_f32(const float* qkvz, float* state, const int* accepted,
                         int accepted_count, const float* u_factors, const float* p_factors,
                         int v_heads, int k_heads, int head_dim, int k_offset, int stride,
                         hipStream_t stream);
// Batched one-token GDN recurrence/norm for independent sequences: states is a host array of
// `rows` per-sequence recurrent-state device pointers; qkvz/ba/out are row-major. Chunks of 32.
void gdn_recurrent_norm_batch_f32(const float* qkvz, float* const* states, float* out, int rows,
                                  int v_heads, int k_heads, int head_dim, int q_offset,
                                  int k_offset, int v_offset, int z_offset, int stride,
                                  const float* ba, const float* dt_bias, const float* ssm_a,
                                  const float* norm_w, float eps, hipStream_t stream,
                                  bool gate_silu = false);
// Per-head L2 norm (eps 1e-6), scaled by `scale`, in place at base_offset within token_stride.
void l2norm_heads_f32(float* x, int tokens, int heads, int head_dim, int token_stride,
                      int base_offset, float scale, float eps, hipStream_t stream);
// beta = sigmoid(ba[t][c]); g = ssm_a[c] * softplus(ba[t][heads+c] + dt_bias[c]).
void gdn_controls_f32(const float* ba, const float* dt_bias, const float* ssm_a, int tokens,
                      int heads, float* beta, float* g, hipStream_t stream);
// Gated DeltaNet recurrence. qkvz holds q|k|v|z with token stride; stored tiled v-head s pairs
// with key head s % k_heads. State layout is coalesced per 512-thread block:
// [v_heads][i = j & 31][tid = d * 4 + (j >> 5)] for head_dim == 128.
// out layout [tokens][v_heads*head_dim] (stored tiled head order).
// gdn_recurrent_norm_f32 above fuses gdn_controls_f32 + this recurrence + gated_norm_gate_f32.
void gdn_recurrent_f32(const float* qkvz, float* state, float* out, int tokens, int v_heads,
                       int k_heads, int head_dim, int q_offset, int k_offset, int v_offset,
                       int stride, const float* beta, const float* g, hipStream_t stream);
// out[t][c][d] = rmsnorm(rec[t][c]) * norm_w[d] * sigmoid(z[t][z_offset + c][d]).
void gated_norm_gate_f32(const float* rec, const float* z_base, int z_stride, int z_offset,
                         const float* norm_w, int tokens, int heads, int head_dim, float eps,
                         float* out, hipStream_t stream, bool gate_silu = false);
// Split head-interleaved attn_q output [t][h][2*head_dim] into q and gate [t][h][head_dim].
void qsa_extract_qg_f32(const float* qg, float* q, float* gate, int tokens, int heads,
                        int head_dim, hipStream_t stream);
// attn *= sigmoid(gate).
void gate_mul_f32(float* attn, const float* gate, std::int64_t n, hipStream_t stream);
// out[t] = sigmoid(dot(x[t], w)).
void shared_gate_f32(const float* x, const float* w, int tokens, int hidden, float* out,
                     hipStream_t stream);
// dst[t][d] += src[t][d] * scale[t].
void scale_add_rows_f32(float* dst, const float* src, const float* scale, int tokens, int width,
                        hipStream_t stream);
// Build the MTP stem input rows [tokens * streams][2 * hidden] with the normalized embedding
// chunk first and the normalized per-stream hidden chunk second (matches fused eh_proj).
void mtp_stem_concat_f32(const float* e_norm, const float* h_norm, int tokens, int streams,
                         int hidden, float* out, hipStream_t stream);

// Normalized block Sylvester Walsh-Hadamard with explicit signs, applied per width-channel
// row over `block`-element segments (512 for Prism Bonsai-2B artifacts, 1024 for the
// block-1024 Prism qwen35 artifacts). forward: out = H/sqrt(block) * (signs * in);
// inverse: out = signs * (H/sqrt(block) * in). width must be a multiple of block.
void hadamard_f32(const float* in, const float* signs, float* out, int tokens, int width,
                  int block, bool inverse, hipStream_t stream);
// Reorder GDN value-head output from stored tiled order to grouped order for ssm_out columns:
// grouped head h = (s % k_heads) * (v_heads / k_heads) + s / k_heads for stored tiled head s.
void gdn_reorder_v_heads_f32(const float* in, float* out, int tokens, int k_heads, int v_heads,
                             int head_dim, hipStream_t stream);

// ---- QSA block indexer (ratio 4, idx_dim 128, partial 64-dim NeoX RoPE) ----
// Pool every 4-token block whose completion position 4b+3 lies in [pos0, pos0+tokens) into
// pooled[b] = RoPE(RMSNorm(mean_raw(k[4b..4b+3]), k_norm), position=4b). Raw keys for
// positions before pos0 come from the persistent 3-slot tail (indexed by position % 4).
void qsa_indexer_pool_f32(const float* k_raw, const float* tail, float* pooled,
                          const float* k_norm, int b_first, int b_last, int pos0, int tokens,
                          int idx_dim, int rope_dim, int pooled_slots, float eps,
                          const float* inv_freq, hipStream_t stream);
// Write the raw keys of the final incomplete 4-token block into tail[pos % 4].
void qsa_indexer_tail_update_f32(const float* k_raw, float* tail, int pos0, int tokens,
                                 int idx_dim, hipStream_t stream);
// Restore tail from the pre-verification snapshot and replay the accepted raw keys.
void qsa_indexer_tail_replay_f32(float* tail, const float* tail_snap, const float* k_hist,
                                 int accepted, int pos0, int idx_dim, hipStream_t stream);
// scores[t][b] = sum_h ReLU(q[t][h] . pooled[b]) for all visible complete blocks b <
// floor((pos0+t+1)/4), for b < max_v.
void qsa_indexer_score_f32(const float* q_idx, const float* pooled, float* scores, int tokens,
                           int pos0, int idx_heads, int idx_dim, int pooled_slots, int max_v,
                           hipStream_t stream);
// Per-token block selection: all visible blocks when visible <= block_budget, else the top
// block_budget blocks by score (ties to lower block index), emitted in increasing block order.
void qsa_indexer_select_f32(const float* scores, int* selected, int* counts, int tokens,
                            int pos0, int block_budget, int pooled_slots, hipStream_t stream);
// Sparse GQA attention over selected complete blocks (4 tokens each) plus the query's own
// incomplete tail block, BF16 flat / slab-paged / per-page-paged caches.
void qsa_sparse_attention_bf16_f32(const float* q, const std::uint16_t* k_cache,
                                   const std::uint16_t* v_cache, const int* selected,
                                   const int* counts, int tokens, int pos0, int max_context,
                                   int q_heads, int kv_heads, int head_dim, int block_budget,
                                   float* out, hipStream_t stream, float score_scale,
                                   int cache_rows);
void qsa_sparse_attention_bf16_grouped_f32(
    const float* q, const std::uint16_t* k_cache, const std::uint16_t* v_cache,
    const int* selected, const int* counts, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int head_dim, int block_budget, float* out,
    hipStream_t stream, float score_scale, int cache_rows);
// Tree-masked variant of qsa_sparse_attention_bf16_grouped_f32 (the path Qwen3.8 uses at
// q_per_kv in [8, 32]): the shared KV staging is gated by an ancestor validity flag.
void qsa_sparse_attention_bf16_grouped_tree_f32(
    const float* q, const std::uint16_t* k_cache, const std::uint16_t* v_cache,
    const int* selected, const int* counts, const int* parent, int tokens, int pos0,
    int max_context, int q_heads, int kv_heads, int head_dim, int block_budget, float* out,
    hipStream_t stream, float score_scale, int cache_rows);
// Tree-masked variant of qsa_sparse_attention_bf16_f32 for verification rows (tokens <= 8):
// `parent` is a device int array in topological order and inside the verify batch only
// ancestors are visible. A chain parent array reproduces the causal kernel exactly.
void qsa_sparse_attention_bf16_tree_f32(
    const float* q, const std::uint16_t* k_cache, const std::uint16_t* v_cache,
    const int* selected, const int* counts, const int* parent, int tokens, int pos0,
    int max_context, int q_heads, int kv_heads, int head_dim, int block_budget, float* out,
    hipStream_t stream, float score_scale, int cache_rows);
// Sparse GQA attention over selected complete blocks plus the query's own tail for
// INT8 and rotated (ROT 4/8-bit, including hybrid K/V) quantized flat caches.
void qsa_sparse_attention_int8_f32(const float* q, const std::uint8_t* k_cache,
                                   const std::uint8_t* v_cache, const int* selected,
                                   const int* counts, int tokens, int pos0, int max_context,
                                   int q_heads, int kv_heads, int head_dim, int block_budget,
                                   float* out, hipStream_t stream, float score_scale,
                                   int cache_rows, const int* parent = nullptr);
void qsa_sparse_attention_rot_f32(int k_bits, int v_bits, const float* q,
                                  const std::uint8_t* k_cache, const std::uint8_t* v_cache,
                                  const int* selected, const int* counts, int tokens, int pos0,
                                  int max_context, int q_heads, int kv_heads, int head_dim,
                                  int block_budget, float* out, hipStream_t stream,
                                  float score_scale, int cache_rows);
// Sparse QSA over the remaining flat ops::ggml::kv_store_rot codecs: NVFP4/FlagRot
// (K 16/32/96, V 16; flagrot_k selects flag-relative query transforms), QJL-corrected
// NVFP4 K (64/16), SAW-INT4 (48/48) and KVLinC 2-bit (128/128, or 129/128 with qjl).
void qsa_sparse_attention_nvfp4_f32(const float* q, const std::uint8_t* k_cache,
                                    const std::uint8_t* v_cache, const int* selected,
                                    const int* counts, int tokens, int pos0, int max_context,
                                    int q_heads, int kv_heads, int head_dim, int block_budget,
                                    float* out, hipStream_t stream, float score_scale,
                                    int cache_rows, bool flagrot_k);
void qsa_sparse_attention_nvfp4_qjl_f32(const float* q, const std::uint8_t* k_cache,
                                        const std::uint8_t* v_cache, const int* selected,
                                        const int* counts, int tokens, int pos0,
                                        int max_context, int q_heads, int kv_heads,
                                        int head_dim, int block_budget, float* out,
                                        hipStream_t stream, float score_scale,
                                        int cache_rows);
void qsa_sparse_attention_saw_f32(const float* q, const std::uint8_t* k_cache,
                                  const std::uint8_t* v_cache, const int* selected,
                                  const int* counts, int tokens, int pos0, int max_context,
                                  int q_heads, int kv_heads, int head_dim, int block_budget,
                                  float* out, hipStream_t stream, float score_scale,
                                  int cache_rows);
void qsa_sparse_attention_kvlinc_f32(const float* q, const std::uint8_t* k_cache,
                                     const std::uint8_t* v_cache, const int* selected,
                                     const int* counts, int tokens, int pos0,
                                     int max_context, int q_heads, int kv_heads, int head_dim,
                                     int block_budget, float* out, hipStream_t stream,
                                     float score_scale, bool qjl);

void qsa_sparse_attention_paged_f32(const float* q, const std::uint64_t* page_table,
                                    const int* selected, const int* counts, int tokens,
                                    int pos0, int q_heads, int kv_heads, int head_dim,
                                    int tpp, int block_budget, float* out,
                                    hipStream_t stream, float score_scale);
void qsa_sparse_attention_paged_page_f32(const float* q, const std::uint64_t* page_table,
                                         const int* selected, const int* counts, int tokens,
                                         int pos0, int q_heads, int kv_heads, int head_dim,
                                         int tpp, int block_budget, float* out,
                                         hipStream_t stream, float score_scale,
                                         int cache_rows);
// Paged 4 KiB ROT KV (2/4/8-bit K/V and hybrids) shared by dense, MTP and sparse-QSA
// attention. `per_page` selects a direct page table (host-backed evict pool) versus a
// 16-page slab table; each 4 KiB page holds `tpp` token slots in the packed slot layout
// used by these kernels (K/V code data + per-head block scales).
void kv_store_paged_rot_f32(int k_bits, int v_bits, int per_page,
                            const std::uint64_t* page_table, const float* k, const float* v,
                            int tokens, int pos0, int kv_heads, int head_dim, int tpp,
                            int max_context, int cache_rows, hipStream_t stream);
// Paged ROT attention; KIVI (k_bits 130, v_bits 131/132) reads the packed rows from the
// pages and the FP32 window / 32-token K group scales from the side buffers.
void attention_gqa_paged_rot_f32(int k_bits, int v_bits, int per_page, const float* q,
                                 const std::uint64_t* page_table, int tokens, int pos0,
                                 int max_context, int q_heads, int kv_heads, int head_dim,
                                 int tpp, float* out, hipStream_t stream, float score_scale,
                                 int window, int cache_rows,
                                 const float* k_window = nullptr,
                                 const float* v_window = nullptr,
                                 const float* k_group_scales = nullptr);
// KIVI store over the paged pool: writes the packed per-token rows into the page slots and
// the FP32 window / 32-token K group scales into the side buffers.
void kv_store_paged_kivi_f32(int v_bits, int per_page, const std::uint64_t* page_table,
                             const float* k, const float* v, int tokens, int pos0,
                             int kv_heads, int head_dim, int tpp, int max_context,
                             hipStream_t stream, float* k_window, float* v_window,
                             float* k_group_scales);
std::size_t qsa_paged_kivi_slot_bytes(int kv_heads, int head_dim, int v_bits);
void qsa_sparse_attention_paged_rot_f32(int k_bits, int v_bits, int per_page, const float* q,
                                        const std::uint64_t* page_table, const int* selected,
                                        const int* counts, int tokens, int pos0,
                                        int max_context, int q_heads, int kv_heads,
                                        int head_dim, int tpp, int block_budget, float* out,
                                        hipStream_t stream, float score_scale,
                                        int cache_rows, const float* k_window = nullptr,
                                        const float* v_window = nullptr,
                                        const float* k_group_scales = nullptr);

} // namespace rocminfer::ops::qwen4
