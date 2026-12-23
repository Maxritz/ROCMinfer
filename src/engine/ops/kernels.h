#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace rocminfer::engine::ops {

// Model-level native kernels. All activation matrices are token-major: [tokens][width].
// BF16 tensors are stored as little-endian uint16 bit patterns.

void embedding_gather_ptq(const void* table_ptq_dev, const std::int32_t* ids_dev, int tokens,
                          const float* signs_2048_dev, std::uint16_t* out_bf16,
                          hipStream_t stream);

void rotate_bf16_to_fp32(const std::uint16_t* in_bf16, const float* signs_dev, int tokens,
                         int width, float* out_fp32, hipStream_t stream);

// Fused normalized rotation + A16-fast / A8 producer prep (writes FP32 rotated output too
// for the exact fallback path and per-token fallback flags).
void rotate_bf16_to_fp32_a16fast(const std::uint16_t* in_bf16, const float* signs_dev, int tokens,
                                 int width, float* out_fp32, std::uint16_t* out_half,
                                 float* inv_scale, std::int32_t* token_flags,
                                 hipStream_t stream);

void rotate_bf16_to_fp32_a8(const std::uint16_t* in_bf16, const float* signs_dev, int tokens,
                            int width, float* out_fp32, std::int8_t* out_i8, float* scales,
                            std::int32_t* sums, std::int32_t* token_flags, hipStream_t stream);

void rmsnorm_bf16_f32_gain(const std::uint16_t* in_bf16, const float* gain_f32, float eps,
                           int tokens, int width, std::uint16_t* out_bf16, hipStream_t stream);

void gdn_norm_control(const std::uint16_t* residual_bf16, const float* norm_gain_f32, float eps,
                      const float* alpha_weight_f32, const float* beta_weight_f32,
                      const float* ssm_a_f32, const float* dt_bias_f32, int tokens,
                      std::uint16_t* hidden_bf16, float* g_f32, float* beta_f32,
                      hipStream_t stream);

void gdn_norm_control_parallel(const std::uint16_t* residual_bf16, const float* norm_gain_f32,
                               float eps, const float* alpha_weight_f32,
                               const float* beta_weight_f32, const float* ssm_a_f32,
                               const float* dt_bias_f32, int tokens,
                               std::uint16_t* hidden_bf16, float* g_f32, float* beta_f32,
                               hipStream_t stream);

void gdn_conv_silu_split(const float* qkv_raw_f32, const float* conv_weight_f32,
                         std::uint16_t* conv_state_bf16, int tokens,
                         std::uint16_t* q_bf16, std::uint16_t* k_bf16, std::uint16_t* v_bf16,
                         hipStream_t stream);

void gdn_normalize_qk(const std::uint16_t* q_bf16, const std::uint16_t* k_bf16, int tokens,
                      float* qn_f32, float* kn_f32, hipStream_t stream);

void gdn_recurrent_token(const float* qn_f32, const float* kn_f32,
                         const std::uint16_t* v_bf16, const float* g_f32, const float* beta_f32,
                         float* state_f32, float* pred_workspace_f32, int token_index,
                         std::uint16_t* out_bf16, hipStream_t stream);

void gdn_norm_control_parallel_alpha(const std::uint16_t* residual_bf16,
                                     const float* norm_gain_f32, float eps,
                                     const float* alpha_weight_f32, const float* beta_weight_f32,
                                     const float* ssm_a_f32, const float* dt_bias_f32, int tokens,
                                     std::uint16_t* hidden_bf16, float* alpha_f32,
                                     float* beta_f32, hipStream_t stream);

void gdn_recurrent_decode_alpha(const float* qn_f32, const float* kn_f32,
                                const std::uint16_t* v_bf16, const float* alpha_f32,
                                const float* beta_f32, float* state_f32,
                                std::uint16_t* out_bf16, hipStream_t stream);

void gdn_recurrent_chunk_alpha(const float* qn_f32, const float* kn_f32,
                               const std::uint16_t* v_bf16, const float* alpha_f32,
                               const float* beta_f32, float* state_f32, int tokens,
                               std::uint16_t* out_bf16, hipStream_t stream);

void gdn_recurrent_chunk(const float* qn_f32, const float* kn_f32,
                         const std::uint16_t* v_bf16, const float* g_f32, const float* beta_f32,
                         float* state_f32, int tokens, std::uint16_t* out_bf16,
                         hipStream_t stream);

void gdn_gated_norm_silu(const std::uint16_t* o_bf16, const std::uint16_t* z_bf16,
                         const float* ssm_norm_f32, float eps, int tokens,
                         std::uint16_t* out_bf16, hipStream_t stream);

void attention_norm_rope(const std::uint16_t* qg_bf16, const std::uint16_t* k_bf16,
                         const float* q_norm_f32, const float* k_norm_f32, float eps,
                         int tokens, int start_position, std::uint16_t* q_out_bf16,
                         std::uint16_t* k_out_bf16, hipStream_t stream);

void append_kv_default(const std::uint16_t* k_bf16, const std::uint16_t* v_bf16, int tokens,
                       int start_position, int max_context, std::uint16_t* k_cache_bf16,
                       std::uint16_t* v_cache_fp16, hipStream_t stream);

void attention_forward_default(const std::uint16_t* q_bf16, const std::uint16_t* k_cache_bf16,
                               const std::uint16_t* v_cache_fp16, int tokens, int start_position,
                               int max_context, std::uint16_t* out_bf16, hipStream_t stream);

// Dense Qwen3.5 ROT/NVFP4 KV (8 Q / 2 KV heads, D=256): normalized FWHT + symmetric
// per-32-block quantization (bits=4: 4-bit nibbles + BF16 scales = 144 B/token-head; bits=8:
// int8 + FP32 scales = 288 B/token-head) or upstream NVFP4/FlagRot (bits=16: E2M1 + UE4M3
// per 16 = 144 B/token-head; bits=32: FlagRot K flags + NVFP4 V; bits=96: query-moment
// weighted FlagRot K (same layout; optional q_bf16/q_heads for same-token GQA queries);
// bits=48: SAW-INT4 dense block-diagonal H128 + per-head asymmetric 4-bit = 136 B/token-head;
// bits=64: QJL residual sketch on NVFP4 K = 180 B/token-head, with V=bits 16 NVFP4;
// bits=128: KVLinC 2-bit cache: channel-wise K per 128-token group + H256-rotated
// token-wise V per 128-channel group with FP16 scale/zero and a 128-token FP16 residual
// tail, pair 128/128 only, flat cache; bits=129: KVLinC K with QJL residual sketch,
// pair 129/128 only). K/V widths may differ for the symmetric modes. Each layer's K or V
// buffer occupies qwen35_kv_rot_bytes(max_context, bits) bytes.
std::size_t qwen35_kv_rot_bytes(int max_context, int bits);
std::size_t qwen35_kv_rot4_bytes(int max_context);
void append_kv_rot(int k_bits, int v_bits, const std::uint16_t* k_bf16,
                   const std::uint16_t* v_bf16, int tokens, int start_position,
                   int max_context, std::uint8_t* k_cache, std::uint8_t* v_cache,
                   hipStream_t stream, const std::uint16_t* q_bf16 = nullptr,
                   int q_heads = 0);
void append_kv_rot4(const std::uint16_t* k_bf16, const std::uint16_t* v_bf16, int tokens,
                    int start_position, int max_context, std::uint8_t* k_cache,
                    std::uint8_t* v_cache, hipStream_t stream);
void attention_forward_rot(int k_bits, int v_bits, const std::uint16_t* q_bf16,
                           const std::uint8_t* k_cache, const std::uint8_t* v_cache,
                           int tokens, int start_position, int max_context,
                           std::uint16_t* out_bf16, hipStream_t stream);
void attention_forward_rot4(const std::uint16_t* q_bf16, const std::uint8_t* k_cache,
                            const std::uint8_t* v_cache, int tokens, int start_position,
                            int max_context, std::uint16_t* out_bf16, hipStream_t stream);

void sigmoid_mul_gate(const std::uint16_t* qg_bf16, const std::uint16_t* attn_bf16, int tokens,
                      std::uint16_t* out_bf16, hipStream_t stream);

void swiglu_f32_to_bf16(const float* gate_f32, const float* up_f32, int tokens, int width,
                        std::uint16_t* out_bf16, hipStream_t stream);

void linear_ptq_f32(const void* weight_ptq_dev, int n, int k, const float* x_f32, int tokens,
                    float* out_f32, int lanes_per_row, hipStream_t stream);

void linear_ptq_bf16(const void* weight_ptq_dev, int n, int k, const float* x_f32, int tokens,
                     std::uint16_t* out_bf16, int lanes_per_row, hipStream_t stream);

void linear_ptq_add_bf16(const void* weight_ptq_dev, int n, int k, const float* x_f32, int tokens,
                         std::uint16_t* residual_bf16, int lanes_per_row, hipStream_t stream);

void argmax_logits_f32(const float* logits_f32, int valid_tokens, std::int32_t* out_token,
                       float* out_value, float* scratch_val, std::int32_t* scratch_idx,
                       hipStream_t stream, std::int32_t* out_history = nullptr,
                       int history_slot = 0);

// A16-fast folded route: producer scales each 32-value normalized rotated slice by a
// power of two into FP16 normal range, emits FP16 values + per-slice inverse scale +
// token fallback flags; linear kernels use V_DOT2_F32_F16 with an FP16 trit LUT and
// fall back to exact FP32 per tile when a token flag is set.
void a16fast_prepare(const float* x_f32, int tokens, int k, std::uint16_t* x_half,
                     float* inv_scale, std::int32_t* token_flags, hipStream_t stream);

void linear_ptq_a16fast_f32(const void* weight_ptq_dev, int n, int k,
                            const std::uint16_t* x_half, const float* inv_scale,
                            const std::int32_t* token_flags, int tokens,
                            const float* x_f32_original, float* out_f32, int lanes_per_row,
                            hipStream_t stream);

void linear_ptq_a16fast_bf16(const void* weight_ptq_dev, int n, int k,
                             const std::uint16_t* x_half, const float* inv_scale,
                             const std::int32_t* token_flags, int tokens,
                             const float* x_f32_original, std::uint16_t* out_bf16,
                             int lanes_per_row, hipStream_t stream);

void linear_ptq_a16fast_add_bf16(const void* weight_ptq_dev, int n, int k,
                                 const std::uint16_t* x_half, const float* inv_scale,
                                 const std::int32_t* token_flags, int tokens,
                                 const float* x_f32_original, std::uint16_t* residual_bf16,
                                 int lanes_per_row, hipStream_t stream);

// Fused T=1 k=2048 decode GEMV: two or three matrices share one activation LDS load and
// launch. Modes: 0 = FP32 output, 1 = BF16 output; requires lanes_per_row=16.
void linear_ptq_a16fast_gemv_fused(const void* w0, int n0, float* o0f, std::uint16_t* o0h,
                                   int mode0, const void* w1, int n1, float* o1f,
                                   std::uint16_t* o1h, int mode1, const void* w2, int n2,
                                   float* o2f, std::uint16_t* o2h, int mode2,
                                   const std::uint16_t* x_half, const float* inv_scale,
                                   const std::int32_t* token_flags, int tokens,
                                   const float* x_f32_original, int lanes_per_row,
                                   hipStream_t stream);

// A8 opt-in folded route (LinearPolicy::AllowA8): signed int8 activation codes with
// per-32-slice FP32 scale and exact int32 sum, V_DOT4_I32_I8 weight dot.
void a8_prepare(const float* x_f32, int tokens, int k, std::int8_t* codes, float* scales,
                std::int32_t* sums, std::int32_t* token_flags, hipStream_t stream);

void linear_ptq_a8_f32(const void* weight_ptq_dev, int n, int k, const std::int8_t* x_i8,
                       const float* scales, const std::int32_t* sums,
                       const std::int32_t* token_flags, int tokens, const float* x_f32_original,
                       float* out_f32, int lanes_per_row, hipStream_t stream);

void linear_ptq_a8_bf16(const void* weight_ptq_dev, int n, int k, const std::int8_t* x_i8,
                        const float* scales, const std::int32_t* sums,
                        const std::int32_t* token_flags, int tokens,
                        const float* x_f32_original, std::uint16_t* out_bf16,
                        int lanes_per_row, hipStream_t stream);

void linear_ptq_a8_add_bf16(const void* weight_ptq_dev, int n, int k, const std::int8_t* x_i8,
                            const float* scales, const std::int32_t* sums,
                            const std::int32_t* token_flags, int tokens,
                            const float* x_f32_original, std::uint16_t* residual_bf16,
                            int lanes_per_row, hipStream_t stream);

// Fused T=1 k=2048 decode A8 GEMV (two or three matrices, modes 0=FP32 / 1=BF16).
void linear_ptq_a8_gemv_fused(const void* w0, int n0, float* o0f, std::uint16_t* o0h, int mode0,
                              const void* w1, int n1, float* o1f, std::uint16_t* o1h, int mode1,
                              const void* w2, int n2, float* o2f, std::uint16_t* o2h, int mode2,
                              const std::int8_t* x_i8, const float* scales,
                              const std::int32_t* sums, const std::int32_t* token_flags,
                              int tokens, const float* x_f32_original, int lanes_per_row,
                              hipStream_t stream);

void rmsnorm_rotate_fused_a16fast(const std::uint16_t* in_bf16, const float* gain_f32, float eps,
                                  const float* signs_dev, int tokens, float* out_f32,
                                  std::uint16_t* out_half, float* inv_scale,
                                  std::int32_t* token_flags, hipStream_t stream);
void rmsnorm_rotate_fused_a8(const std::uint16_t* in_bf16, const float* gain_f32, float eps,
                             const float* signs_dev, int tokens, float* out_f32,
                             std::int8_t* out_i8, float* scales, std::int32_t* sums,
                             std::int32_t* token_flags, hipStream_t stream);

// Fused producer kernels: norm/gate/SwiGLU -> BF16-RNE -> signs -> FWHT512 -> A16/A8 prep.
void rmsnorm_rotate_fused_a16fast(const std::uint16_t* in, const float* gain, float eps,
                                  const float* signs, int tokens, float* out_f32,
                                  std::uint16_t* out_half, float* inv_scale,
                                  std::int32_t* token_flags, hipStream_t stream);
void rmsnorm_rotate_fused_a8(const std::uint16_t* in, const float* gain, float eps,
                             const float* signs, int tokens, float* out_f32, std::int8_t* out_i8,
                             float* scales, std::int32_t* sums, std::int32_t* token_flags,
                             hipStream_t stream);
void gated_norm_rotate_fused_a16fast(const std::uint16_t* o, const std::uint16_t* z,
                                     const float* norm, float eps, const float* signs, int tokens,
                                     float* out_f32, std::uint16_t* out_half, float* inv_scale,
                                     std::int32_t* token_flags, hipStream_t stream);
void gated_norm_rotate_fused_a8(const std::uint16_t* o, const std::uint16_t* z,
                                const float* norm, float eps, const float* signs, int tokens,
                                float* out_f32, std::int8_t* out_i8, float* scales,
                                std::int32_t* sums, std::int32_t* token_flags,
                                hipStream_t stream);
void sigmoid_gate_rotate_fused_a16fast(const std::uint16_t* qg, const std::uint16_t* attn,
                                       const float* signs, int tokens, float* out_f32,
                                       std::uint16_t* out_half, float* inv_scale,
                                       std::int32_t* token_flags, hipStream_t stream);
void sigmoid_gate_rotate_fused_a8(const std::uint16_t* qg, const std::uint16_t* attn,
                                  const float* signs, int tokens, float* out_f32,
                                  std::int8_t* out_i8, float* scales, std::int32_t* sums,
                                  std::int32_t* token_flags, hipStream_t stream);
void swiglu_rotate_fused_a16fast(const float* gate, const float* up, const float* signs,
                                 int tokens, float* out_f32, std::uint16_t* out_half,
                                 float* inv_scale, std::int32_t* token_flags, hipStream_t stream);
void swiglu_rotate_fused_a8(const float* gate, const float* up, const float* signs, int tokens,
                            float* out_f32, std::int8_t* out_i8, float* scales,
                            std::int32_t* sums, std::int32_t* token_flags, hipStream_t stream);

} // namespace rocminfer::engine::ops
