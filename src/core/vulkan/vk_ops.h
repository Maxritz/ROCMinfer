#pragma once
// RocmInfer Vulkan compute backend — dense-family compute kernels.
//
// Each op records one dispatch on the runtime's command stream, submits it,
// and waits (the v1 stream is fully synchronous, so ops compose freely with
// host code touching the mapped buffers between calls). Buffer arguments are
// activation tensors held in DeviceBuffers; weight tensors passed to GEMV /
// dequant are views (buffer + byte offset) into the pinned weight pool.
//
// Push-constant layout (64 bytes, matches the shaders in shaders/):
//   p0 = {wbase_bytes, in_dim/elems, rows/tokens, aux}
//   p1 = {blocks_per_row, block_bytes, row_stride_bytes, block_elems}
//   p2 = {f0 bits, f1 bits, f2 bits, f3 bits}
//   p3 = reserved
#include <cstdint>
#include <string>

#include "core/vulkan/vk_mem.h"
#include "core/vulkan/vk_runtime.h"

namespace rocminfer::vk {

// Quantized-type table entry for the GEMV / dequant shaders. block_bytes is
// the stored size of one block; for F16/BF16/F32 the "block" is a 32-element
// tile (64/64/128 bytes).
struct QuantInfo {
    const char* suffix = nullptr; // shader name infix, e.g. "q4_0"
    std::uint32_t block_elems = 0;
    std::uint32_t block_bytes = 0;
    // True when the type also has an integer-dot (DP4A/sdot4) GEMV shader
    // (gemv_sdot_<suffix>) for the decode path; see op_linear.
    bool sdot = false;
};

// Looks up shader info for a GGML stored type id (the same ids used by
// ops/ggml_host.h: 0=F32, 1=F16, 2=Q4_0, 6=Q5_0, 7=Q5_1, 8=Q8_0, 11=Q3_K,
// 12=Q4_K, 13=Q5_K, 14=Q6_K, 20=IQ4_NL, 30=BF16, 34=TQ1_0, 35=TQ2_0,
// 39=MXFP4, 41=Q1_0, 42=Q2_0, 142=PQ2_0, 143=PTQ1_0, 144=PQ1_0,
// 145=PQ2_0M). Returns false for types without a shader — callers fall
// back to the host kernels in ggml_host.h.
[[nodiscard]] bool vk_quant_info(std::uint32_t ggml_type, QuantInfo& out);

// Stored bytes of one weight row of `in_dim` columns; 0 when unsupported or
// when in_dim is not a multiple of the block size.
[[nodiscard]] std::uint64_t vk_row_bytes(std::uint32_t ggml_type, std::uint32_t in_dim);

[[nodiscard]] std::uint32_t fbits(float f) noexcept;

// y[t][r] = dot(W[r], x[t]) for t tokens. W is bound at `w_byte_off`
// (64-bit: a discrete-GPU weight pool easily exceeds 4 GiB; the binding
// offset carries the high bits, shaders index relative to it).
// y_stride: float row stride of the output (0 = compact `rows`). Nonzero
// values write y[t * y_stride + r] relative to y_float_off — needed for
// fused multi-projection buffers (e.g. Qwen3.5 GDN qkvz [q|k|v|z] slices).
void op_gemv(Runtime& rt, const QuantInfo& qi, const Buffer& w, std::uint64_t w_byte_off,
             std::uint32_t rows, std::uint32_t in_dim, std::uint32_t row_stride_bytes,
             const Buffer& x, std::uint32_t x_float_off, std::uint32_t tokens, const Buffer& y,
             std::uint32_t y_float_off, std::uint32_t y_stride = 0);

// Tiled GEMM (prefill): same math as op_gemv, but weights are dequantized
// into a shared tile once per (row-block x K-block) and reused across a
// 32-token block, instead of being re-read from VRAM per token. This is
// the cooperative-matrix-free prefill path (portable FMA on a dequantized
// shared tile); it needs no optional extension. Returns false when the
// device cannot run it (workgroup size) so callers fall back to GEMV.
bool op_gemm(Runtime& rt, const QuantInfo& qi, const Buffer& w, std::uint64_t w_byte_off,
             std::uint32_t rows, std::uint32_t in_dim, std::uint32_t row_stride_bytes,
             const Buffer& x, std::uint32_t x_float_off, std::uint32_t tokens, const Buffer& y,
             std::uint32_t y_float_off, std::uint32_t y_stride = 0);

// Linear dispatcher: GEMM for prefill-sized token counts; for decode,
// the integer-dot (DP4A) GEMV when the device exposes
// shaderIntegerDotProduct and the type has an sdot shader (activations
// int8-quantized per 32 elements by act_q8_0), else the float GEMV.
// ROCMINFER_VK_SDOT=0 forces the float path (bit-exact vs host).
// Threshold defaults to 8 tokens (ROCMINFER_VK_GEMM_MIN_TOKENS, 0 = always
// GEMV); ROCMINFER_VK_PREFILL_GEMM=0 also forces GEMV.
void op_linear(Runtime& rt, const QuantInfo& qi, const Buffer& w, std::uint64_t w_byte_off,
               std::uint32_t rows, std::uint32_t in_dim, std::uint32_t row_stride_bytes,
               const Buffer& x, std::uint32_t x_float_off, std::uint32_t tokens, const Buffer& y,
               std::uint32_t y_float_off, std::uint32_t y_stride = 0);

// Dequantizes ONE stored row (at w_byte_off) into y[y_float_off .. +elems).
// Used for embedding gathers (one dispatch per token).
void op_dequant_one(Runtime& rt, const QuantInfo& qi, const Buffer& w, std::uint64_t w_byte_off,
                    std::uint32_t elems, std::uint32_t row_stride_bytes, const Buffer& y,
                    std::uint32_t y_float_off);

// y[t][i] = x[t][i] * rsqrt(mean(x[t]^2) + eps) * gain[i], t tokens of width.
void op_rmsnorm(Runtime& rt, const Buffer& x, std::uint32_t x_float_off, const Buffer& gain,
                std::uint32_t gain_float_off, const Buffer& y, std::uint32_t y_float_off,
                std::uint32_t tokens, std::uint32_t width, float eps);

// In-place per-head RMSNorm over [tokens][heads][head_dim] (Muse QK norm).
void op_rmsnorm_heads(Runtime& rt, const Buffer& x, std::uint32_t x_float_off,
                      const Buffer& gain, std::uint32_t gain_float_off, std::uint32_t tokens,
                      std::uint32_t heads, std::uint32_t head_dim, float eps);

// In-place RoPE over [tokens][heads][head_dim]; the shader strides over
// tokens * heads * (rope_dim/2) pairs starting at absolute position pos0.
void op_rope(Runtime& rt, const Buffer& qk, std::uint32_t float_off, const Buffer& inv_freq,
             std::uint32_t inv_freq_float_off, std::uint32_t tokens, std::uint32_t heads,
             std::uint32_t head_dim, std::uint32_t pos0, std::uint32_t rope_dim,
             bool interleaved);

// dst[pos * kv_width + (i % kv_width)] = src[i] for i in [0, tokens*kv_width),
// pos = pos0 + i / kv_width (F32 KV cache store).
void op_scatter_kv(Runtime& rt, const Buffer& src, std::uint32_t src_float_off,
                   const Buffer& cache, std::uint32_t pos0, std::uint32_t kv_width,
                   std::uint32_t tokens);

// Causal GQA attention with optional sliding window (0 = full history).
// q/out are [tokens][heads][head_dim]; kc/vc are [ctx][kv_heads][head_dim].
// head_dim <= 128 uses the 32-position-tile shader; 129..256 uses the
// 16-position-tile `attention256` (~18.7 KiB shared).
void op_attention(Runtime& rt, const Buffer& q, std::uint32_t q_float_off, const Buffer& kc,
                  const Buffer& vc, const Buffer& out, std::uint32_t out_float_off,
                  std::uint32_t tokens, std::uint32_t heads, std::uint32_t kv_heads,
                  std::uint32_t head_dim, std::uint32_t pos0, std::uint32_t window);

// out = act(gate, up): SiLU(g)*u, or ReLU(g)^2*u when bitnet_relu2.
void op_ffn_act(Runtime& rt, const Buffer& gate, std::uint32_t gate_float_off,
                const Buffer& up, std::uint32_t up_float_off, const Buffer& out,
                std::uint32_t out_float_off, std::uint32_t n, bool bitnet_relu2);

// act[i] *= sigmoid(gate[i]) (Muse attention gate).
void op_sigmoid_mul(Runtime& rt, const Buffer& gate, std::uint32_t gate_float_off,
                    const Buffer& act, std::uint32_t act_float_off, std::uint32_t n);

// x[i] += y[i].
void op_add_inplace(Runtime& rt, const Buffer& x, std::uint32_t x_float_off, const Buffer& y,
                    std::uint32_t y_float_off, std::uint32_t n);

// x[i] += a * y[i].
void op_axpy_inplace(Runtime& rt, const Buffer& x, std::uint32_t x_float_off, const Buffer& y,
                     std::uint32_t y_float_off, std::uint32_t n, float a);

// buf[i] = cap > 0 ? cap*tanh(buf[i]*scale/cap) : buf[i]*scale.
void op_scale_softcap(Runtime& rt, const Buffer& buf, std::uint32_t float_off, std::uint32_t n,
                      float scale, float cap);

} // namespace rocminfer::vk
