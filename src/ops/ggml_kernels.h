#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace rocminfer::ops::ggml {

// Target compute units for split/tile occupancy thresholds (default 40, gfx1031 RX 6700 XT).
// The runtime sets this from Device::facts().compute_units once the device is open.
void set_device_compute_units(int compute_units);
int device_compute_units();

// Refresh cached dispatch environment flags (ROCMINFER_RDNA2_*) after programmatic
// env var changes (e.g. in tests or A/B harnesses). Production hot paths never call getenv.
void refresh_dispatch_env();

// Drop the cached PTQ1_0 trit sidecar (pre-decoded 28 B blocks -> 32 B packed trits).
// Call after replacing weight content at an address that was already used, so the
// next prefill re-decodes the sidecar for the new matrix.
void reset_ptq1_sidecar_cache();
// Model-level VRAM budget for the PTQ1_0 trit sidecar in bytes; the loader sets
// the total sidecar size for the model so allocation is all-or-nothing.
void set_ptq1_sidecar_budget(std::uint64_t bytes);
// Drop the cached sidecar(s) for one weight address (call when a weight slot is
// overwritten with different content).
void invalidate_ptq1_sidecar(const void* wb);

// Generic GGUF/GGML block-format GPU ops used by the streaming model runtime. All activation
// matrices are FP32 token-major [tokens][width]; weights are the stored ggml blocks.

// out[t * out_stride + r] = dot(dequant(w[r]), x[row_ids ? row_ids[t] : t]).
// w holds `rows` contiguous rows of width `k` in format `type`. When splitk_scratch is
// non-null, launches whose row/token grid leaves most CUs idle are split along K and
// reduced deterministically; the scratch holds up to 8 * grid tiles * 2048 floats.
void matmul_f32(std::uint32_t type, const void* w_dev, int rows, int k, const float* x,
                int tokens, int out_stride, float* out, hipStream_t stream,
                const int* x_row_ids = nullptr, float* splitk_scratch = nullptr,
                std::uint64_t splitk_floats = 0,
                const std::uint8_t* sidecar = nullptr);

// Decode `rows` contiguous rows of `row_elems` elements from `src_dev` to FP32.
void dequant_rows_f32(std::uint32_t type, const void* src_dev, int rows, int row_elems,
                      float* out, hipStream_t stream);
// Fast GPU GEMV / small-batch (tokens 1..8) for PTQ1_0, PQ2_0, TQ1_0, TQ2_0.
// Returns false if type/alignment/shape is unsupported.
bool ternary_matmul_small_m_f32(std::uint32_t type, const void* w_dev, int rows, int k,
                                const float* x_dev, int tokens, int out_stride,
                                float* out_dev, hipStream_t stream);
// rocBLAS Tensile FP16 GEMM (FP32 accumulate) with direct-to-FP16 dequantization for
// dense prefill projections. Returns false when built without ROCMINFER_USE_ROCBLAS or
// for unsupported shapes/types so the caller falls back cleanly to custom kernels.
bool rocblas_matmul_quant_f32(std::uint32_t type, const void* w_dev, int rows, int k,
                              const float* x_dev, int tokens, int out_stride,
                              float* out_dev, hipStream_t stream);
void gather_dequant_rows_f32(std::uint32_t type, const void* src_dev, const int* row_ids_dev, int rows_total, int count, int row_elems, float* out, hipStream_t stream);

void rmsnorm_f32(const float* x, const float* weight, float eps, int tokens, int width,
                 float* out, hipStream_t stream, int row_stride = 0);
// Fused RMSNorm + per-column scale + scalar scale (out = ((x*inv*w)*col_scale)*scalar).
void rmsnorm_scale_cols_f32(const float* x, const float* weight, float eps,
                            const float* col_scale, float scalar, int tokens, int width,
                            float* out, hipStream_t stream, int row_stride = 0);
// residual += rmsnorm(x, weight) in one launch.
void rmsnorm_add_inplace_f32(const float* x, const float* weight, float eps,
                             float* residual, int tokens, int width, hipStream_t stream,
                             int row_stride = 0);
// out = rmsnorm(a + b, weight) in one launch.
void add_rmsnorm_f32(const float* a, const float* b, const float* weight, float eps,
                     int tokens, int width, float* out, hipStream_t stream,
                     int row_stride = 0);
// Two independent RMSNorms in one launch (grid.y selects the pair element).
void rmsnorm_pair_f32(const float* x0, const float* w0, float* out0, const float* x1,
                      const float* w1, float* out1, float eps, int tokens, int width,
                      hipStream_t stream, int row_stride = 0);
// x[i] = (x[i] + src[i]) * s in one launch.
void add_scale_inplace_f32(float* x, const float* src, int n, float s, hipStream_t stream);
// Single-launch non-interleaved RoPE for Q and K sharing one cos/sin table per token.
void rope_qk_f32(float* q, float* k, int q_heads, int kv_heads, int tokens, int pos0,
                 int head_dim, const float* inv_freq, hipStream_t stream,
                 float rope_scale = 1.0f);
// DFlash encoder preparation: input is [aux][row_stride_rows][width] (aux-major captured
// target hidden states); sanitize non-finite values (NaN->0, +/-inf->+/-65504), RMS-normalize
// each (aux, token) feature over `width`, multiply by per-aux weights [aux][width], and write
// token-major [tokens][aux * width] ready for the encoder fc matmul.
void rmsnorm_aux_pack_f32(const float* features, const float* aux_weights, float eps,
                          int tokens, int row_stride_rows, int aux_count, int width,
                          float* out, hipStream_t stream);
// Copy one row of a device tensor selected by a device-resident row id (chained decode).
void copy_row_by_id_u8(const std::uint8_t* src, const int* row_id_dev, int rows_total,
                       std::uint64_t row_bytes, std::uint8_t* dst, hipStream_t stream);
void copy_f32(const float* src, float* dst, int n, hipStream_t stream);
// Per-head RMSNorm with one shared weight vector of `head_dim` (Qwen3 QK norm).
void rmsnorm_heads_f32(float* x, const float* weight, float eps, int tokens, int heads,
                       int head_dim, hipStream_t stream);
// Fused Q/K/V per-head RMSNorm (one launch; V has no weight). Falls back internally
// to three rmsnorm_heads_f32 launches for unsupported head_dim values.
void rmsnorm_qkv_heads_f32(float* q, float* k, float* v, const float* q_weight,
                           const float* k_weight, float eps, int tokens, int q_heads,
                           int kv_heads, int head_dim, hipStream_t stream);
// Gemma 4 per-layer input embedding preparation (E2B/E4B/assistant): raw [tokens, layers*per]
// and projected hidden [tokens, layers*per] -> out [layers, tokens, per]. Returns the per-layer
// input after scaled raw embeddings plus normalized weighted projection.
void gemma4_ple_prepare_f32(const float* raw, const float* proj, const float* norm_w,
                            float* out, int tokens, int layers, int per, float proj_eps,
                            float raw_scale, float norm_scale, hipStream_t stream);
// Gemma4 block tail in one launch: post1 = rmsnorm(dense_out)*w1,
// post2 = rmsnorm(moe_out)*w2, proj = rmsnorm(post1+post2)*post_norm,
// x = (x + proj) * layer_scale. Returns false when width is not a supported
// multiple of 256 (caller must use the individual ops).
bool gemma4_post_norms_f32(const float* dense_out, const float* w1, const float* moe_out,
                           const float* w2, const float* post_norm, float eps,
                           float layer_scale, float* x, int tokens, int width,
                           hipStream_t stream, const float* next_weight = nullptr,
                           float* next_norm = nullptr);
// Fused MoE pre-norm + int8 activation quantization: norm_out = rmsnorm(x, weight),
// xq/sx/sumq = quantize_x_i8(norm_out) with the same per-32 block rounding as the
// separate ops. Returns false for widths outside the fixed 256-thread templates.
bool rmsnorm_quantize_i8_f32(const float* x, const float* weight, float eps, int tokens,
                             int width, float* norm_out, std::int8_t* xq, float* sx,
                             std::int32_t* sumq, hipStream_t stream);
// Fused attention residual + FFN pre-norm: x += rmsnorm(proj, post_weight), then
// norm_out = rmsnorm(x, ffn_weight). Same FP32 order as the two separate launches.
bool rmsnorm_add_then_norm_f32(const float* proj, const float* post_weight, float eps,
                               float* x, const float* ffn_weight, float* norm_out,
                               int tokens, int width, hipStream_t stream);
// Fused Q/K/V RMSNorm + RoPE (Q/K) for Gemma4 attention: computes sin/cos once per token
// block in shared memory and keeps normalized Q/K values in registers for the rotation.
void gemma4_qkv_norm_rope_f32(float* q, float* k, float* v, const float* q_weight,
                              const float* k_weight, const float* inv_freq, float eps,
                              int tokens, int pos0, int q_heads, int kv_heads, int head_dim,
                              hipStream_t stream);
void add_inplace_f32(float* dst, const float* src, int n, hipStream_t stream);
void add_bias_rows_f32(float* x, const float* bias, int tokens, int width,
                       hipStream_t stream);
void silu_mul_f32(const float* gate, const float* up, int n, float* out, hipStream_t stream,
                  float gate_clamp = 0.0f, float up_clamp = 0.0f);
void relu2_mul_f32(const float* gate, const float* up, int n, float* out,
                   hipStream_t stream);
// GeGLU (Gemma 4): out[i] = gelu_tanh(gate[i]) * up[i]; out may alias gate.
void gelu_tanh_mul_f32(const float* gate, const float* up, int n, float* out,
                       hipStream_t stream);
void scale_inplace_f32(float* x, int n, float s, hipStream_t stream);
// Inner-loop regularization (arXiv:2602.14759): x = alpha * x + beta * src.
void lerp_inplace_f32(float* x, const float* src, int n, float alpha, float beta,
                      hipStream_t stream);
// Relative L1 change ||x-prev||_1/||prev||_1 for InfiLoop early-exit (arXiv:2610.11570).
// scratch must hold >= 2*ceil(n/256) floats; out is a single device float.
void rel_l1_change_f32(const float* x, const float* prev, std::int64_t n,
                       float* scratch, float* out, hipStream_t stream);
void scale_cols_f32(float* x, const float* scale, int rows, int width, hipStream_t stream);
// Logit soft cap (Gemma 4): x[i] = cap * tanh(x[i] / cap) in place.
void softcap_f32(float* x, int n, float cap, hipStream_t stream);
void rope_f32(float* x, const int* positions, int tokens, int heads, int head_dim,
              int rope_start, int rope_dim, const float* inv_freq, bool interleaved,
              hipStream_t stream, int token_stride = 0, int head_stride = 0,
              float rope_scale = 1.0f);
// Same as rope_f32 with implicit positions pos0 + t, avoiding a per-forward host->device
// position copy and its stream synchronization.
void rope_pos_f32(float* x, int pos0, int tokens, int heads, int head_dim, int rope_start,
                  int rope_dim, const float* inv_freq, bool interleaved, hipStream_t stream,
                  int token_stride = 0, int head_stride = 0, float rope_scale = 1.0f);
void rope_pos_dev_f32(float* x, const int* pos_dev, int tokens, int heads, int head_dim, int rope_start,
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
                    int max_context, hipStream_t stream, int cache_rows = 0,
                    const int* pos_dev = nullptr);
void attention_gqa_f32(const float* q, const std::uint16_t* k_cache,
                       const std::uint16_t* v_cache, int tokens, int pos0, int max_context,
                       int q_heads, int kv_heads, int head_dim, float* out,
                       hipStream_t stream, float score_scale = 0.0f, int window = 0,
                       int cache_rows = 0, float* split_state = nullptr,
                       int split_chunks = 0, const int* pos_dev = nullptr,
                       bool non_causal = false);
// Host-staged BF16 GQA attention: accumulate a chunk [chunk_pos0, chunk_pos0 + chunk_rows)
// of a BF16 K/V staging buffer into per-(token, query head, warp) online-softmax state (same
// row order as attention_gqa_f32), then finalize all chunks into out.
void attention_gqa_bf16_stream_chunk_f32(
    const float* q, const std::uint16_t* k_stage, const std::uint16_t* v_stage, int tokens,
    int q_pos0, int chunk_pos0, int chunk_rows, int q_heads, int kv_heads, int head_dim,
    float* state_m, float* state_l, float* state_acc, bool reset, hipStream_t stream,
    float score_scale = 0.0f);
void attention_gqa_bf16_stream_finalize_f32(
    const float* state_m, const float* state_l, const float* state_acc, int tokens,
    int q_heads, int head_dim, float* out, hipStream_t stream);
// Same causal GQA attention with one learned sink logit per query head included in the
// softmax denominator without a value (Flint).
void attention_gqa_sink_f32(const float* q, const std::uint16_t* k_cache,
                            const std::uint16_t* v_cache, int tokens, int pos0,
                            int max_context, int q_heads, int kv_heads, int head_dim,
                            const float* sinks, float* out, hipStream_t stream,
                            float score_scale = 0.0f, int window = 0, int cache_rows = 0);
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

// KIVI 2-bit KV codec (per-channel K over 32-token groups, per-token V, 32-token
// FP32 residual window). Flat cache; the two caches have independent layouts.
std::size_t kv_kivi_k_bytes(int rows, int kv_heads, int head_dim);
std::size_t kv_kivi_v_bytes(int rows, int kv_heads, int head_dim);
// 1-bit V tier of K2V1 (one uint32 per 32-value group, same scale/zero pairs).
std::size_t kv_kivi_v1_bytes(int rows, int kv_heads, int head_dim);
void kv_store_kivi(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                   const float* v, int tokens, int pos0, int kv_heads, int head_dim,
                   int rows, int v_bits, hipStream_t stream);
void kv_dequant_kivi(const std::uint8_t* k_cache, const std::uint8_t* v_cache, float* k_out,
                     float* v_out, int pos, int kv_heads, int head_dim, int rows,
                     int v_bits, hipStream_t stream);
void kv_dequant_kivi_bf16(const std::uint8_t* k_cache, const std::uint8_t* v_cache,
                          std::uint16_t* k_out, std::uint16_t* v_out, int pos, int kv_heads,
                          int head_dim, int rows, int v_bits, hipStream_t stream);
void attention_gqa_kivi_f32(const float* q, const std::uint8_t* k_cache,
                            const std::uint8_t* v_cache, std::uint16_t* k_stage,
                            std::uint16_t* v_stage, int tokens, int pos0, int q_heads,
                            int kv_heads, int head_dim, float* out, hipStream_t stream,
                            float score_scale, int window, int rows, int v_bits);
// Packed-cache KIVI attention: decodes the 2-bit codes in place, no staging buffer.
void attention_gqa_kivi_packed_f32(const float* q, const std::uint8_t* k_cache,
                                   const std::uint8_t* v_cache, int tokens, int pos0,
                                   int max_context, int q_heads, int kv_heads, int head_dim,
                                   float* out, hipStream_t stream, float score_scale,
                                   int window, int cache_rows, int v_bits);
std::size_t kv_rot4_bytes(int rows, int kv_heads, int head_dim);
void kv_store_rot(int k_bits, int v_bits, std::uint8_t* k_cache, std::uint8_t* v_cache,
                  const float* k, const float* v, int tokens, int pos0, int kv_heads,
                  int head_dim, int max_context, hipStream_t stream, int cache_rows = 0,
                  const float* q = nullptr, int q_heads = 0,
                   const int* pos_dev = nullptr);
void attention_gqa_rot_f32(int k_bits, int v_bits, const float* q,
                           const std::uint8_t* k_cache, const std::uint8_t* v_cache,
                           int tokens, int pos0, int max_context, int q_heads, int kv_heads,
                           int head_dim, float* out, hipStream_t stream,
                           float score_scale = 0.0f, int window = 0, int cache_rows = 0,
                           float* split_state = nullptr, int split_chunks = 0,
                            const int* pos_dev = nullptr);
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
                                           int head_dim, float* out, hipStream_t stream,
                                           bool rotate = true);
// Host KIVI tier for the host-backed KV path (layout from kivi_layout.cuh): copy newly
// stored staging rows into the flat host cache and stage a history chunk back.
// stage_rows and max_context must be multiples of the 32-token group.
void kv_kivi_store_host(std::uint8_t* host_k, std::uint8_t* host_v,
                        const std::uint8_t* stg_k, const std::uint8_t* stg_v,
                        int stage_rows, int max_context, int kv_heads, int head_dim,
                        int tokens, int pos0, int v_bits, hipStream_t stream);
void kv_kivi_stage_host(std::uint8_t* stg_k, std::uint8_t* stg_v,
                        const std::uint8_t* host_k, const std::uint8_t* host_v,
                        int stage_rows, int max_context, int kv_heads, int head_dim,
                        int pos0, int rows, int v_bits, hipStream_t stream);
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
// Elementwise attention output gate: out[i] *= sigmoid(gate[i]) for n elements.
void attn_gate_sigmoid_mul_f32(float* out, const float* gate, int n, hipStream_t stream);
// Per-head sigmoid attention output gate: out[t, h, d] *= sigmoid(gate[t, h]).
void attn_gate_sigmoid_head_mul_f32(float* out, const float* gate, int tokens, int heads,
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
// When `split_state` is non-null and `split_chunks > 1`, decode (tokens < 8) splits the KV
// position range across `chunks` blocks per (token, head group) and merges the partial
// online-softmax states deterministically via a second kernel. `split_state` must hold at
// least tokens * ceil(heads/4) * split_chunks * 4 * (2 + v_dim) floats.
void mla_attention_f32(const float* q_cat, const std::uint16_t* k_cache, int tokens, int pos0,
                       int max_context, int heads, int qk_dim, int v_dim, float score_scale,
                       float* out, hipStream_t stream, float* split_state = nullptr,
                       int split_chunks = 0);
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
// Device-side routing histogram: counts[e] += 1 for every selected expert id.
// Pure GPU work (no host sync), so it can observe routing on the device-routed fast
// path where the route ids never leave the device. `counts` must be zeroed by the
// caller. Fused with the existing route kernel launch when possible.
void route_histogram_i32(const std::int32_t* ids, int count, int n_experts,
                         std::uint32_t* counts, hipStream_t stream);
// Fused MoE expert stages (tokens <= 8):
//   gate/up: out[t*out_stride + r] = silu(gate_w[r].x[t]) * (up_w[r].x[t]),
//            x[t] = x_row_ids ? x[x_row_ids[t]] : x[t].
//   down:    out[token_ids ? token_ids[t] : t][r] += weights[t] * (w[r].x[t]).
bool fused_moe_supported(std::uint32_t type);
// Broader predicate for the grouped A16 MoE path, which supports Q2_0/NVFP4
// even though the per-expert fused kernel does not.
bool grouped_moe_supported(std::uint32_t type);
bool fused_moe_gate_up_silu_f32(std::uint32_t type, const void* gate_w, const void* up_w,
                                int rows, int k, const float* x, int tokens, int out_stride,
                                float* out, const int* x_row_ids, hipStream_t stream);
bool fused_moe_gate_up_geglu_f32(std::uint32_t type, const void* gate_w, const void* up_w,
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
// Gemma 4 variant: out = gelu_tanh(gate) * up (standard tanh GeGLU).
bool grouped_moe_gate_up_geglu_f32(std::uint32_t type, const void* const* gate_ptrs,
                                   const void* const* up_ptrs, const int* counts,
                                   const int* slot_offsets, int n_experts, int rows, int k,
                                   const float* x, int x_tokens, int max_count,
                                   const int* x_row_ids, int out_stride, float* out,
                                   hipStream_t stream);
// DeepSeek-V4.1 variant: BF16-rounds gate/up, clamps gate to <= limit, clamps up to
// [-limit, limit], and BF16-rounds the activation product.
bool grouped_moe_gate_up_situ_f32(std::uint32_t type, const void* const* gate_ptrs,
                                  const void* const* up_ptrs, const int* counts,
                                  const int* slot_offsets, int n_experts, int rows, int k,
                                  const float* x, int x_tokens, int max_count,
                                  const int* x_row_ids, int out_stride, float* out,
                                  const float* pair_scale, float gate_cap, float up_cap,
                                  hipStream_t stream);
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
void grouped_moe_reduce_add_window_f32(const float* partial, const float* weights,
                                       const int* token_routes, int tokens, int top_k,
                                       int width, float* out, hipStream_t stream);
void moe_group_routes_f32(
    const int* route_ids, const float* route_w, const float* expert_scale, float weight_scale,
    const std::uint64_t* slot_table, std::uint64_t off_gate, std::uint64_t off_up,
    std::uint64_t off_down, int experts, int jobs, int topk, std::uint64_t* wg,
    std::uint64_t* wu, std::uint64_t* wd, float* grouped_w, int* grouped_token,
     int* token_routes, int* counts, int* offsets, hipStream_t stream);
void moe_group_routes_window_f32(
    const int* route_ids, const float* route_w, const std::uint8_t* active_mask,
    int experts, int jobs, int topk, const std::uint64_t* slot_table,
    std::uint64_t off_gate, std::uint64_t off_up, std::uint64_t off_down,
    std::uint64_t* wg, std::uint64_t* wu, std::uint64_t* wd, float* grouped_w,
    int* grouped_token, int* token_routes, int* counts, int* offsets,
    hipStream_t stream);

void moe_build_device_jobs_f32(const int* route_ids, const float* route_w,
                               const std::uint64_t* slot_table, std::uint64_t off_gate,
                               std::uint64_t off_up, std::uint64_t off_down,
                               float weight_scale, const float* expert_scale, int jobs, int topk,
                               std::uint64_t* wg, std::uint64_t* wu, std::uint64_t* wd,
                               float* weighted_w, int* counts, int* offsets, int* token_routes,
                               int* row_ids, hipStream_t stream);
// Window variant of the per-route device job table: routes whose expert is not in the
// resident `active` mask (size >= experts) are skipped (counts = 0, token_routes = -1).
// When `active` is null this is identical to moe_build_device_jobs_f32.
void moe_build_device_jobs_window_f32(
    const int* route_ids, const float* route_w, const std::uint8_t* active,
    const std::uint64_t* slot_table, std::uint64_t off_gate, std::uint64_t off_up,
    std::uint64_t off_down, float weight_scale, const float* expert_scale, int jobs, int topk,
    std::uint64_t* wg, std::uint64_t* wu, std::uint64_t* wd, float* weighted_w, int* counts,
    int* offsets, int* token_routes, int* row_ids, hipStream_t stream);
// Sorts each token's top-k route slots by expert id (ascending, skipped routes last) so
// the device-routed reduce accumulates in the same order as the host-routed path.
void moe_sort_token_routes_i32(const int* route_ids, int* token_routes, int tokens, int topk,
                                 hipStream_t stream);
void gather_rows_f32(const float* src, const std::int32_t* row_ids, int count, int width,
                     float* dst, hipStream_t stream);


// Int8 activation quantization and dot4 grouped-MoE stages (Q8_0/Q4_K/Q5_K/Q6_K/IQ2_XXS).
void quantize_x_i8_f32(const float* x, int rows, int k, std::int8_t* xq, float* sx,
                       std::int32_t* sumq, hipStream_t stream);
// Lossless re-layout of stored Q4_K superblocks into the native prepacked block
// (148 B: d, dmin, 8 u8 scales, 8 u8 mins, 128 code bytes). Dispatch uses kQ4_K_NATIVE.
void q4k_native_convert(const std::uint8_t* src, std::uint64_t blocks, std::uint8_t* dst);
// Dense Q8_0 matrix multiply against int8-quantized activation rows (V_DOT4_I32_I8 route).
bool matmul_i8_tiled_dense_f32(std::uint32_t type, const void* w_dev, int rows, int k,
                               const std::int8_t* xq, const float* sx,
                               const std::int32_t* sumq, int tokens, int out_stride,
                               float* out, hipStream_t stream);
void matmul_q8_0_i8_f32(const void* w_dev, int rows, int k, const std::int8_t* xq,
                        const float* sx, int tokens, int out_stride, float* out,
                        hipStream_t stream);
int q8_0_prepack_qs_stride(int k);
int q8_0_prepack_d_stride(int k);
void prepack_q8_0_cpu(const void* src, int rows, int k,
                      std::uint8_t* dst_qs, float* dst_d);
void prepack_q8_0_gpu(const void* src_dev, int rows, int k, void* dst_qs_dev,
                      void* dst_d_dev, hipStream_t stream);
void matmul_q8_0_i8_prepacked_dense_f32(const void* qs_dev, const void* d_dev, int rows, int k,
                                        const std::int8_t* xq, const float* sx, int tokens,
                                        int out_stride, float* out, hipStream_t stream);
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

// True for types handled by the dense int8 dot4 route for the given shape (tokens, k).
bool ggml_i8_dense_type_supported(std::uint32_t type, int tokens, int k);
// True for types handled by the int8 dot4 grouped-MoE route.
bool ggml_i8_grouped_type_supported(std::uint32_t type);
// Legacy union predicate (see ggml_ops.hip); prefer the precise predicates above.
bool ggml_i8_type_supported(std::uint32_t type);
bool matmul_i8_dense_f32(std::uint32_t type, const void* w_dev, int rows, int k,
                         const std::int8_t* xq0, const std::int8_t* xq1, const float* sx0,
                         const float* sx1, const std::int32_t* sumq0,
                         const std::int32_t* sumq1, int tokens, int out_stride, float* out,
                         hipStream_t stream);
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
                             int max_count, float* out, int out_stride, hipStream_t stream,
                             bool loop_tiles = false);
bool grouped_moe_gate_up_silu_i8_x2_f32(
    std::uint32_t type, const void* const* gate_ptrs, const void* const* up_ptrs,
    const int* counts, const int* slot_offsets, int n_experts, int rows, int k,
    const std::int8_t* xq0, const std::int8_t* xq1, const float* sx0, const float* sx1,
    const std::int32_t* sumq0, const std::int32_t* sumq1, int x_tokens, int max_count,
    const int* x_row_ids, int out_stride, float* out, hipStream_t stream);
bool grouped_moe_gate_up_geglu_i8_f32(
    std::uint32_t type, const void* const* gate_ptrs, const void* const* up_ptrs,
    const int* counts, const int* slot_offsets, int n_experts, int rows, int k,
    const std::int8_t* xq, const float* sx, const std::int32_t* sumq, int x_tokens,
    int max_count, const int* x_row_ids, int out_stride, float* out, hipStream_t stream,
    bool loop_tiles = false);
bool grouped_moe_gate_up_geglu_i8_x2_f32(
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

// ════════════════════════════════════════════════════════════════════════
// HIP Kernel Opportunities — new specialized kernel variants.
// See docs/HIP_KERNEL_OPPORTUNITIES.md for the full analysis.
// Each kernel processes a specific data "chunk" type with a specialized
// instruction path ("extension"), maximizing throughput via dispatch.
// ════════════════════════════════════════════════════════════════════════

// #1: BF16 dot2 attention — uses V_DOT2_F32_F16 (__builtin_amdgcn_fdot2)
// for the QK dot product, 2× throughput vs FP32 FMA. P0 highest impact.
// Behind ROCMINFER_RDNA2_ATTN_DOT2=1.
// #2: Bitpacked in-register 2-bit GEMV (ExaGEMM concept, arXiv:2607.14622).
// Weights packed 16-per-uint32, decoded in VGPRs — no LDS for weights.
// Enables FORGE/DropByDrop/BITCOS 2-bit weight formats at full speed.
void launch_bitpacked_gemv_2bit(const std::uint32_t* w_packed, const float* scales,
                                 const float* x, int rows, int k, int tokens,
                                 float* out, hipStream_t stream);

// #3: Ternary LUT GEMV (CascadeLUT + BITCOS concept).
// Ternary {-1,0,+1} weights packed 4-per-byte, decoded via FMA.
// Enables BITCOS ternary weights on GPU.
void launch_ternary_lut_gemv(const std::uint8_t* w_packed, const float* x,
                              int rows, int k, int tokens,
                              float* out, hipStream_t stream);

// #5: Async double-buffered attention (latency hiding for long context).
// Double-buffers KV chunks in LDS: compute chunk N while loading chunk N+1.
void launch_attention_gqa_async_doublebuf(const float* q, const std::uint16_t* k_cache,
                                           const std::uint16_t* v_cache, int tokens, int pos0,
                                           int max_context, int q_heads, int kv_heads,
                                           float* out, float score_scale, int window,
                                           int cache_rows, int chunk_size,
                                           hipStream_t stream);

} // namespace rocminfer::ops::ggml

// Trellis-coded quantization kernels (Fermion / Neutrino-2 packed format).
// Port of neutrino2-vulkan Vulkan shaders to HIP.
namespace rocminfer::ops::ggml {

// Rotate input vectors and quantize to int8 with one scale per tile.
void trellis_rotate_quant_f32(const float* x, const float* sign, const float* q,
                               std::uint32_t* y, int n_cols, int n_q, int n_b,
                               int n_tokens, hipStream_t stream);

// Fused RMSNorm + rotate + quantize. Combines inkling2::rmsnorm_rows_f32 +
// trellis_rotate_quant_f32 into one launch, saving one kernel per visit
// (48 per Neutrino-2 decode step). Output is identical to the two-kernel path.
void trellis_rmsnorm_rotate_quant_f32(const float* x, const float* norm_weight,
                                      float eps, const float* sign, const float* q,
                                      std::uint32_t* y, int n_cols, int n_q,
                                      int n_b, int n_tokens, hipStream_t stream);

// Trellis-coded MoE matmul: decode expert tiles on-the-fly and multiply.
// shared_input=true: one rotated vector per token, shared across all routes
//   (gate_up path — input is ffn_normed, same for all experts).
// shared_input=false: one rotated vector per (token, route) pair
//   (down path — input is the per-route activation, different per expert).
// When scatter_dst != nullptr: fused scatter-add — accumulates the weighted
//   result (route_w * sum * scale) directly into scatter_dst via atomicAdd,
//   eliminating the separate moe_scatter_add_f32 kernel + intermediate buffer.
//   route_w layout: [token, used] = route_w[token * n_used + used].
//   scatter_dst layout: [token, scatter_stride].
void trellis_mul_mat_id_tb(const std::uint32_t* data, const std::uint32_t* y,
                            const std::int32_t* ids, const std::int32_t* index,
                            const float* scale, const std::uint32_t* codebook,
                            const std::uint32_t* map, float* dst,
                            int n_rows, int n_tiles, int n_used, int n_b,
                            int n_tokens, int n_as, bool grouped,
                            hipStream_t stream, bool shared_input = true,
                            const float* route_w = nullptr,
                            float* scatter_dst = nullptr,
                            int scatter_stride = 0,
                            const std::int32_t* row_to_vocab = nullptr,
                            int output_stride = 0);

// V3 §3: Fused gate_up + SiLU activation variant.
// Computes the gate_up trellis matmul and applies SiTU activation in one kernel
// launch, eliminating the separate situ_mul_f32 kernel. Output is [T, n_used,
// n_rows_act] where n_rows_act = EF (half of 2*EF). Always shared_input=true.
// gate_cap/up_cap match the situ_mul_kernel constants.
void trellis_mul_mat_id_tb_fused_silu(
    const std::uint32_t* data, const std::uint32_t* y,
    const std::int32_t* ids, const std::int32_t* index,
    const float* scale, const std::uint32_t* codebook,
    const std::uint32_t* map, float* dst,
    int n_rows_act, int n_tiles, int n_used, int n_b,
    int n_tokens, int n_as, bool grouped,
    float gate_cap, float up_cap,
    hipStream_t stream);

// Deterministic MoE reduction for trellis down path.
// Replaces atomicAdd scatter + hipMemsetAsync with a fixed-order sum:
//   out[t, h] = sum_u route_w[t, u] * partial[t, u, h]
// Eliminates the per-visit hipMemsetAsync (48/decode step on Neutrino-2) and
// the non-determinism of atomicAdd accumulation.
void trellis_moe_reduce_f32(float* out, const float* partial,
                            const float* route_w, int T, int TOPK, int H,
                            hipStream_t stream);

// MonoMoE: fused mega-kernel for the entire MoE layer in a single launch.
// Combines: route grouping + gate_up SiLU GEMM + down GEMM + weighted reduction.
// Eliminates 3-4 kernel launches per MoE layer, reducing launch overhead by ~15-20µs.
// The kernel processes all tokens, all active experts, and all output dimensions in
// one grid. Each block handles one (token, expert, output_tile) triple.
// Behind ROCMINFER_RDNA2_MONOMOE=1.
// This is the FP32 reference path — the actual fused kernel delegates to the existing
// grouped kernels but batches them into a single launch via a mega-dispatch wrapper.
void monomoe_fused_forward_f32(
    const void* const* gate_w, const void* const* up_w, const void* const* down_w,
    std::uint32_t gate_type, std::uint32_t up_type, std::uint32_t down_type,
    const float* x, int x_tokens, int hidden, int inter,
    const std::int32_t* route_ids, const float* route_weights,
    const int* counts, const int* slot_offsets,
    int n_experts, int topk, int max_count,
    float* out, float* scratch_gate_up, float* scratch_partial,
    hipStream_t stream);

// Advance consolidated DecodeParams in place for chained HIP Graph decode:
// writes out_ids_dev[params[6]] = params[5], sets token_id = next_token_id,
// increments position, seq_len, and step index (params[6]).
void decode_params_advance_i32(std::int32_t* params_dev, std::int32_t* out_ids_dev,
                               hipStream_t stream);

} // namespace rocminfer::ops::ggml
