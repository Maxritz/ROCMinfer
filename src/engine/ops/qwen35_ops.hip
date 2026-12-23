#include "engine/ops/kernels.h"
#include "engine/ops/device_math.cuh"
#include "engine/core/hip_check.h"
#include "engine/core/trace_device.cuh"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace rocminfer::engine::ops {
namespace {
using namespace dev;

constexpr float kFwhtInvSqrt512 = 0.04419417382415922f; // 1/sqrt(512)
constexpr float kGdnScale = 0.08838834764831845f;       // 1/sqrt(128)

// Register-only normalized Sylvester FWHT over one 512-element block. Lane l owns element
// indices l + 32*r (r=0..15): five cross-lane stages (stride 1,2,4,8,16) then four in-register
// stages (span 1,2,4,8) and one final 1/sqrt(512) scale. The butterfly order matches the RDNA2
// first-flow contract and the FP64 oracle within FP32 reduction tolerances.
__device__ __forceinline__ void warp_fwht512_normalized(float (&v)[16], int lane) {
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const float own = v[r];
            const float peer = __shfl_xor(own, stride, 32);
            v[r] = ((lane & stride) == 0) ? (own + peer) : (peer - own);
        }
    }
#pragma unroll
    for (int span = 1; span < 16; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 16; base += 2 * span) {
#pragma unroll
            for (int off = 0; off < span; ++off) {
                const float low = v[base + off];
                const float high = v[base + off + span];
                v[base + off] = low + high;
                v[base + off + span] = low - high;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) v[r] *= kFwhtInvSqrt512;
}

__device__ __forceinline__ float pow3_u32(int t) {
    return 0.0f; // unused
}

__device__ __forceinline__ std::uint32_t pow3_int(int t) {
    return t == 0 ? 1u : t == 1 ? 3u : t == 2 ? 9u : t == 3 ? 27u : 81u;
}

// Decode one value from a 128-value PTQ1_0 block at natural feature index j (0..127).
__device__ __forceinline__ float ptq_block_value_at(const std::uint8_t* __restrict__ block,
                                                    int j) {
    const std::uint16_t d_bits =
        static_cast<std::uint16_t>(block[26]) | (static_cast<std::uint16_t>(block[27]) << 8);
    const float d = fp16_to_f32(d_bits);
    std::uint32_t q = 0;
    std::uint32_t mult = 1;
    if (j < 80) {
        const int t = j / 16;
        const int i = j - t * 16;
        q = block[i];
        mult = pow3_int(t);
    } else if (j < 120) {
        const int jj = j - 80;
        const int t = jj / 8;
        const int i = jj - t * 8;
        q = block[16 + i];
        mult = pow3_int(t);
    } else {
        const int jj = j - 120;
        const int t = jj / 2;
        const int h = jj - t * 2;
        q = block[24 + h];
        mult = pow3_int(t);
    }
    const std::uint32_t rem = (q * mult) & 0xffu;
    const int digit = static_cast<int>((rem * 3u) >> 8u);
    return (static_cast<float>(digit) - 1.0f) * d;
}

// ---------------------------------------------------------------------------
// Embedding inverse: z = w D H  =>  w = z H D. One warp per (token, 512-block).
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void embedding_gather_kernel(
    const std::uint8_t* __restrict__ table, const std::int32_t* __restrict__ ids,
    int tokens, const float* __restrict__ signs, std::uint16_t* __restrict__ out, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int unit = static_cast<int>(blockIdx.x) * 8 + warp_in_block;
    const int total = tokens * 4; // 2048 / 512
    if (unit >= total) return;
    const int token = unit >> 2;
    const int block512 = unit & 3;
    const int token_id = ids[token];
    if (token_id < 0) return;
    // token_embd.weight logical [248320, 2048], 16 PTQ blocks per row, 28 bytes each.
    const std::uint8_t* row = table + static_cast<std::uint64_t>(token_id) * (16ull * 28ull) +
                              static_cast<std::uint64_t>(block512) * (4ull * 28ull);
    float v[16];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const std::uint8_t* blk = row + sub * 28;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = lane + q * 32; // local index within the 128-value block
            v[sub * 4 + q] = ptq_block_value_at(blk, idx);
        }
    }
    warp_fwht512_normalized(v, lane);
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int feature = block512 * 512 + lane + 32 * r;
        const float w = v[r] * signs[feature]; // D after H
        out[static_cast<std::uint64_t>(token) * 2048 + feature] = f32_to_bf16_rne(w);
    }
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// Folded forward rotation producer: R(x) = (x D) H_512, normalized. One warp per 512-block.
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void rotate_bf16_to_fp32_kernel(
    const std::uint16_t* __restrict__ in, const float* __restrict__ signs, int tokens, int width,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int blocks = width / 512;
    const int unit = static_cast<int>(blockIdx.x) * 8 + warp_in_block;
    const int total = tokens * blocks;
    if (unit >= total) return;
    const int token = unit / blocks;
    const int block = unit - token * blocks;
    const std::uint64_t base = static_cast<std::uint64_t>(token) * width +
                               static_cast<std::uint64_t>(block) * 512;
    float v[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int idx = lane + 32 * r;
        v[r] = bf16_to_f32(in[base + idx]) * signs[static_cast<std::uint64_t>(block) * 512 + idx];
    }
    warp_fwht512_normalized(v, lane);
#pragma unroll
    for (int r = 0; r < 16; ++r) out[base + lane + 32 * r] = v[r];
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// RMSNorm with F32 direct gain (stored zero-centred weights already include 1+w). Width 2048.
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void rmsnorm_bf16_f32_gain_kernel(
    const std::uint16_t* __restrict__ in, const float* __restrict__ gain, float eps,
    std::uint16_t* __restrict__ out, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float warp_sums[8];
    const int token = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const std::uint64_t base = static_cast<std::uint64_t>(token) * 2048;
    float xv[8];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        xv[i] = bf16_to_f32(in[base + tid * 8 + i]);
        sum = fmaf(xv[i], xv[i], sum);
    }
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float s = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(s);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] * (1.0f / 2048.0f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = tid * 8 + i;
        out[base + idx] = f32_to_bf16_rne(xv[i] * inv * gain[idx]);
    }
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// GDN norm + control projections: n FP32 (hidden BF16 publication), g/beta FP32.
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void gdn_norm_control_kernel(
    const std::uint16_t* __restrict__ residual, const float* __restrict__ gain, float eps,
    const float* __restrict__ alpha_w, const float* __restrict__ beta_w,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias,
    std::uint16_t* __restrict__ hidden, float* __restrict__ g_out,
    float* __restrict__ beta_out, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float nvec[2048];
    __shared__ float warp_sums[8];
    const int token = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const std::uint64_t base = static_cast<std::uint64_t>(token) * 2048;
    float xv[8];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        xv[i] = bf16_to_f32(residual[base + tid * 8 + i]);
        sum = fmaf(xv[i], xv[i], sum);
    }
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float s = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(s);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] * (1.0f / 2048.0f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = tid * 8 + i;
        const float n = xv[i] * inv * gain[idx];
        nvec[idx] = n;
        hidden[base + idx] = f32_to_bf16_rne(n);
    }
    __syncthreads();
    // 8 warps x 4 control rows each = 32 rows: [0..15] A, [16..31] B.
    for (int rr = 0; rr < 4; ++rr) {
        const int row = warp * 4 + rr;
        const bool is_a = row < 16;
        const int h = is_a ? row : row - 16;
        const float* w = is_a ? alpha_w + static_cast<std::uint64_t>(h) * 2048
                              : beta_w + static_cast<std::uint64_t>(h) * 2048;
        float accum = 0.0f;
        for (int k = lane; k < 2048; k += 32) accum = fmaf(nvec[k], w[k], accum);
        accum = warp_sum_32(accum);
        if (lane == 0) {
            if (is_a) {
                g_out[static_cast<std::uint64_t>(token) * 16 + h] =
                    ssm_a[h] * softplus_f32(accum + dt_bias[h]);
            } else {
                beta_out[static_cast<std::uint64_t>(token) * 16 + h] = sigmoid_f32(accum);
            }
        }
    }
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// GDN causal conv (width 4) + SiLU, token-sequential per channel with BF16 state publication.
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void gdn_conv_silu_split_kernel(
    const float* __restrict__ qkv_raw, const float* __restrict__ conv_weight,
    std::uint16_t* __restrict__ conv_state, int tokens, std::uint16_t* __restrict__ q_out,
    std::uint16_t* __restrict__ k_out, std::uint16_t* __restrict__ v_out, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= 6144) return;
    const float w0 = conv_weight[c * 4 + 0];
    const float w1 = conv_weight[c * 4 + 1];
    const float w2 = conv_weight[c * 4 + 2];
    const float w3 = conv_weight[c * 4 + 3];
    std::uint16_t* st = conv_state + c * 3;
    float h0 = bf16_to_f32(st[0]);
    float h1 = bf16_to_f32(st[1]);
    float h2 = bf16_to_f32(st[2]);
    std::uint16_t* dst = c < 2048 ? q_out : c < 4096 ? k_out : v_out;
    const int row = c < 2048 ? c : c < 4096 ? c - 2048 : c - 4096;
    for (int t = 0; t < tokens; ++t) {
        const float p = qkv_raw[static_cast<std::uint64_t>(t) * 6144 + c];
        float sum = w0 * h0;
        sum = fmaf(w1, h1, sum);
        sum = fmaf(w2, h2, sum);
        sum = fmaf(w3, p, sum);
        dst[static_cast<std::uint64_t>(t) * 2048 + row] = f32_to_bf16_rne(silu_f32(sum));
        h0 = h1;
        h1 = h2;
        const std::uint16_t p_bits = f32_to_bf16_rne(p);
        h2 = bf16_to_f32(p_bits);
    }
    st[0] = f32_to_bf16_rne(h0);
    st[1] = f32_to_bf16_rne(h1);
    st[2] = f32_to_bf16_rne(h2);
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// GDN q/k L2 normalization: x / sqrt(sum(x^2) + 1e-6), per 128-vector.
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void gdn_normalize_qk_kernel(
    const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ k, int tokens,
    float* __restrict__ qn, float* __restrict__ kn, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int units_per_token = 32; // 16 q + 16 k
    const int unit = static_cast<int>(blockIdx.x) * 8 + warp_in_block;
    if (unit >= tokens * units_per_token) return;
    const int token = unit / units_per_token;
    const int rem = unit - token * units_per_token;
    const bool is_q = rem < 16;
    const int head = is_q ? rem : rem - 16;
    const std::uint64_t base = static_cast<std::uint64_t>(token) * 2048 +
                               static_cast<std::uint64_t>(head) * 128;
    const std::uint16_t* src = is_q ? q : k;
    float* dst = is_q ? qn : kn;
    float xv[4];
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        xv[r] = bf16_to_f32(src[base + lane + 32 * r]);
        sum = fmaf(xv[r], xv[r], sum);
    }
    sum = warp_sum_32(sum);
    const float inv = 1.0f / sqrtf(sum + 1.0e-6f);
#pragma unroll
    for (int r = 0; r < 4; ++r) dst[base + lane + 32 * r] = xv[r] * inv;
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// GDN recurrence for one token (two deterministic warp-per-row passes over the FP32 state).
// State layout: [head][dv=128][dqk=128], contiguous dqk.
// ---------------------------------------------------------------------------
__launch_bounds__(32) __global__ void gdn_recurrent_pred_kernel(
    const float* __restrict__ kn, float* __restrict__ state,
    float* __restrict__ pred, int token_index, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int head = static_cast<int>(blockIdx.x) >> 7;
    const int dv = static_cast<int>(blockIdx.x) & 127;
    const int lane = static_cast<int>(threadIdx.x);
    const float* kvec = kn + static_cast<std::uint64_t>(token_index) * 2048 +
                        static_cast<std::uint64_t>(head) * 128;
    const float* srow = state + (static_cast<std::uint64_t>(head) * 128 + dv) * 128;
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int c = lane + 32 * r;
        acc = fmaf(srow[c], kvec[c], acc);
    }
    acc = warp_sum_32(acc);
    if (lane == 0) pred[head * 128 + dv] = acc;
    trace_slot_end(trace_slot, trace_block_end);
}

__launch_bounds__(32) __global__ void gdn_recurrent_update_kernel(
    const float* __restrict__ qn, const float* __restrict__ kn,
    const std::uint16_t* __restrict__ v_bf16, const float* __restrict__ g,
    const float* __restrict__ beta, float* __restrict__ state,
    const float* __restrict__ pred, int token_index, std::uint16_t* __restrict__ out, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int head = static_cast<int>(blockIdx.x) >> 7;
    const int dv = static_cast<int>(blockIdx.x) & 127;
    const int lane = static_cast<int>(threadIdx.x);
    const std::uint64_t feature_base = static_cast<std::uint64_t>(token_index) * 2048 +
                                       static_cast<std::uint64_t>(head) * 128;
    const float* qvec = qn + feature_base;
    const float* kvec = kn + feature_base;
    float* srow = state + (static_cast<std::uint64_t>(head) * 128 + dv) * 128;
    const float alpha = expf(g[static_cast<std::uint64_t>(token_index) * 16 + head]);
    const float b = beta[static_cast<std::uint64_t>(token_index) * 16 + head];
    const float v = bf16_to_f32(v_bf16[feature_base + dv]);
    const float delta = b * (v - alpha * pred[head * 128 + dv]);
    float out_acc = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int c = lane + 32 * r;
        const float s = fmaf(alpha, srow[c], delta * kvec[c]);
        srow[c] = s;
        out_acc = fmaf(s, qvec[c], out_acc);
    }
    out_acc = warp_sum_32(out_acc);
    if (lane == 0) out[feature_base + dv] = f32_to_bf16_rne(out_acc * kGdnScale);
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// GDN gated RMSNorm + SiLU: out = rmsnorm(o, norm) * SiLU(z), per 128-vector.
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void gdn_gated_norm_silu_kernel(
    const std::uint16_t* __restrict__ o, const std::uint16_t* __restrict__ z,
    const float* __restrict__ norm, float eps, int tokens, std::uint16_t* __restrict__ out, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int unit = static_cast<int>(blockIdx.x) * 8 + warp_in_block;
    if (unit >= tokens * 16) return;
    const int token = unit >> 4;
    const int head = unit & 15;
    const std::uint64_t base = static_cast<std::uint64_t>(token) * 2048 +
                               static_cast<std::uint64_t>(head) * 128;
    float ov[4], zv[4];
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int d = lane + 32 * r;
        ov[r] = bf16_to_f32(o[base + d]);
        zv[r] = bf16_to_f32(z[base + d]);
        sum = fmaf(ov[r], ov[r], sum);
    }
    sum = warp_sum_32(sum);
    const float inv = 1.0f / sqrtf(sum * (1.0f / 128.0f) + eps);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int d = lane + 32 * r;
        const float val = ov[r] * inv * norm[d] * silu_f32(zv[r]);
        out[base + d] = f32_to_bf16_rne(val);
    }
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// Attention Q/K RMSNorm (direct F32 gains) + partial NeoX RoPE (first 64 of 256 dims).
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void attention_norm_rope_kernel(
    const std::uint16_t* __restrict__ qg, const std::uint16_t* __restrict__ k_raw,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm, float eps,
    int tokens, int start_position, std::uint16_t* __restrict__ q_out,
    std::uint16_t* __restrict__ k_out, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int unit = static_cast<int>(blockIdx.x) * 8 + warp_in_block;
    if (unit >= tokens * 10) return;
    const int token = unit / 10;
    const int kind = unit - token * 10;
    const bool is_q = kind < 8;
    const int head = is_q ? kind : kind - 8;
    float raw[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        if (is_q)
            raw[r] = bf16_to_f32(
                qg[static_cast<std::uint64_t>(token) * 4096 +
                   static_cast<std::uint64_t>(head) * 512 + d]);
        else
            raw[r] = bf16_to_f32(
                k_raw[static_cast<std::uint64_t>(token) * 512 +
                      static_cast<std::uint64_t>(head) * 256 + d]);
    }
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) sum = fmaf(raw[r], raw[r], sum);
    sum = warp_sum_32(sum);
    const float inv = 1.0f / sqrtf(sum * (1.0f / 256.0f) + eps);
    const float* gain = is_q ? q_norm : k_norm;
    std::uint16_t nbits[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        nbits[r] = f32_to_bf16_rne(raw[r] * inv * gain[d]);
    }
    // Partial NeoX RoPE over dims [0,64): pair (l, l+32) is held by lane l in r=0,1.
    const float n0 = bf16_to_f32(nbits[0]);
    const float n1 = bf16_to_f32(nbits[1]);
    constexpr float kLog2Theta = 23.253496664211536f; // log2(1e7)
    const int pos = start_position + token;
    const float freq = exp2f(-static_cast<float>(lane) * (1.0f / 32.0f) * kLog2Theta);
    const float angle = static_cast<float>(pos) * freq;
    float s = 0.0f, c = 0.0f;
    sincosf(angle, &s, &c);
    nbits[0] = f32_to_bf16_rne(n0 * c - n1 * s);
    nbits[1] = f32_to_bf16_rne(n1 * c + n0 * s);
    std::uint16_t* dst = is_q ? q_out : k_out;
    const int stride = is_q ? 2048 : 512;
    const int head_stride = is_q ? 256 : 256;
    const std::uint64_t base = static_cast<std::uint64_t>(token) * stride +
                               static_cast<std::uint64_t>(head) * head_stride;
#pragma unroll
    for (int r = 0; r < 8; ++r) dst[base + lane + 32 * r] = nbits[r];
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// KV append: K BF16, V FP16_RNE(BF16 input); cache [2][max_context][256].
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void append_kv_default_kernel(
    const std::uint16_t* __restrict__ k_in, const std::uint16_t* __restrict__ v_in, int tokens,
    int start_position, int max_context, std::uint16_t* __restrict__ k_cache,
    std::uint16_t* __restrict__ v_cache, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int unit = static_cast<int>(blockIdx.x);
    const int t = unit >> 1;
    const int h = unit & 1;
    const int d = static_cast<int>(threadIdx.x);
    if (t >= tokens || d >= 256) return;
    const int pos = start_position + t;
    if (pos >= max_context) return;
    const std::uint64_t in_idx = static_cast<std::uint64_t>(t) * 512 +
                                 static_cast<std::uint64_t>(h) * 256 + d;
    const std::uint64_t cache_idx =
        (static_cast<std::uint64_t>(h) * max_context + pos) * 256 + d;
    k_cache[cache_idx] = k_in[in_idx];
    v_cache[cache_idx] = f32_to_fp16_rne(bf16_to_f32(v_in[in_idx]));
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// Default BF16-K / FP16-V causal GQA attention (8 Q heads / 2 KV heads, D=256).
// One 256-thread block (8 warps) per (token, query head). Each warp handles a deterministic
// strided subset of positions with FP32 online softmax; partials are merged in fixed warp order.
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void attention_forward_default_kernel(
    const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int start_position, int max_context,
    std::uint16_t* __restrict__ out, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][256];
    const int token = static_cast<int>(blockIdx.x);
    const int qhead = static_cast<int>(blockIdx.y);
    const int kvhead = qhead >> 2;
    const int last_pos = start_position + token;
    if (last_pos >= max_context) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t qbase = static_cast<std::uint64_t>(token) * 2048 +
                                static_cast<std::uint64_t>(qhead) * 256;
    float qreg[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) qreg[r] = bf16_to_f32(q[qbase + lane + 32 * r]);
    float m = -INFINITY;
    float l = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int pos = warp; pos <= last_pos; pos += 8) {
        const std::uint64_t cache_idx =
            (static_cast<std::uint64_t>(kvhead) * max_context + pos) * 256;
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            dot = fmaf(qreg[r], bf16_to_f32(k_cache[cache_idx + d]), dot);
        }
        dot = warp_sum_32(dot) * 0.0625f; // 1/sqrt(256)
        const float new_m = fmaxf(m, dot);
        const float a = (m == -INFINITY) ? 0.0f : expf(m - new_m);
        const float b = expf(dot - new_m);
        l = l * a + b;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            const float v = fp16_to_f32(v_cache[cache_idx + d]);
            acc[r] = fmaf(acc[r], a, b * v);
        }
        m = new_m;
    }
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) sm_acc[warp][lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp == 0) {
        float gm = -INFINITY, gl = 0.0f;
        float gout[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float mw = sm_m[w];
            const float lw = sm_l[w];
            if (lw == 0.0f) continue;
            const float nm = fmaxf(gm, mw);
            const float ga = (gm == -INFINITY) ? 0.0f : expf(gm - nm);
            const float gb = expf(mw - nm);
            gl = gl * ga + lw * gb;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int d = lane + 32 * r;
                gout[r] = fmaf(gout[r], ga, sm_acc[w][d] * gb);
            }
            gm = nm;
        }
        const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
        const std::uint64_t obase = static_cast<std::uint64_t>(token) * 2048 +
                                    static_cast<std::uint64_t>(qhead) * 256;
#pragma unroll
        for (int r = 0; r < 8; ++r) out[obase + lane + 32 * r] = f32_to_bf16_rne(gout[r] * inv);
    }
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// ROT4 dense KV (8 Q heads / 2 KV heads, D=256): normalized FWHT rotation plus symmetric
// signed 4-bit quantization with one BF16 scale per 32-value block. Layout per layer buffer:
// data [2][max_context][128 packed nibble bytes], then scales [2][max_context][8 bf16].
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dense_fwht256(float (&v)[8], int lane) {
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float own = v[r];
            const float peer = __shfl_xor(own, stride, 32);
            v[r] = ((lane & stride) == 0) ? (own + peer) : (peer - own);
        }
    }
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int off = 0; off < span; ++off) {
                const float lo = v[base + off];
                const float hi = v[base + off + span];
                v[base + off] = lo + hi;
                v[base + off + span] = lo - hi;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) v[r] *= 0.0625f; // 1/sqrt(256), exact in FP32
}

template <int Bits>
__device__ __forceinline__ constexpr int dense_rot_data_head() {
    return Bits == 4 ? 128 : 256;
}

template <int Bits>
__device__ __forceinline__ std::size_t dense_rot_data_bytes(int max_context) {
    return (std::size_t(2) * std::size_t(max_context) *
                std::size_t(dense_rot_data_head<Bits>()) +
            3u) &
           ~std::size_t(3u);
}

template <int Bits>
__device__ __forceinline__ void dense_rot_store(std::uint8_t* cache, std::uint64_t hp,
                                                std::size_t data_bytes, float (&v)[8],
                                                int lane) {
    std::uint8_t* data = cache + hp * std::size_t(dense_rot_data_head<Bits>());
    const std::size_t scale_head = Bits == 4 ? 16u : 32u;
    auto* scales = reinterpret_cast<std::uint8_t*>(cache + data_bytes) + hp * scale_head;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float amax = fabsf(v[r]);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        if constexpr (Bits == 4) {
            const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            int q = __float2int_rn(v[r] * inv);
            q = max(-7, min(7, q));
            const int qp = __shfl_xor(q, 1);
            if ((lane & 1) == 0)
                data[r * 16 + (lane >> 1)] =
                    static_cast<std::uint8_t>((q & 0xF) | ((qp & 0xF) << 4));
            if (lane == 0)
                reinterpret_cast<std::uint16_t*>(scales)[r] =
                    f32_to_bf16_rne(amax * (1.0f / 7.0f));
        } else {
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v[r] * inv);
            q = max(-127, min(127, q));
            data[r * 32 + lane] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            if (lane == 0)
                reinterpret_cast<float*>(scales)[r] = amax * (1.0f / 127.0f);
        }
    }
}

template <int Bits>
__device__ __forceinline__ float dense_rot_value(const std::uint8_t* data,
                                                 const std::uint8_t* scales, int r, int lane) {
    if constexpr (Bits == 4) {
        const std::uint8_t byte = data[r * 16 + (lane >> 1)];
        const int nib = (lane & 1) ? (byte >> 4) : (byte & 0xF);
        const int q = (nib & 8) ? (nib - 16) : nib;
        return static_cast<float>(q) *
               bf16_to_f32(reinterpret_cast<const std::uint16_t*>(scales)[r]);
    } else {
        const int q = static_cast<int>(static_cast<std::int8_t>(data[r * 32 + lane]));
        return static_cast<float>(q) * reinterpret_cast<const float*>(scales)[r];
    }
}

// Dense NVFP4 (E2M1 + UE4M3 per 16) and FlagRot (K-only selective H32/H256 flags in scale
// byte bit 7) helpers. Layout per D=256 head: 128 code bytes + 16 scale bytes; same footprint
// as the 4-bit symmetric dense ROT layout.
__device__ __forceinline__ float dense_nvfp4_e2m1(unsigned n) {
    const unsigned e = (n >> 1) & 3u, m = n & 1u;
    const float a =
        e == 0 ? (m != 0 ? 0.5f : 0.0f) : __uint_as_float(((e - 1u + 127u) << 23) | (m << 22));
    return (n & 8u) != 0 ? -a : a;
}

__device__ __forceinline__ float dense_nvfp4_ue4m3(unsigned x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const unsigned e = (x >> 3) & 15u, m = x & 7u;
    return e == 0 ? float(m) * 0.001953125f
                  : __uint_as_float(((e - 7u + 127u) << 23) | (m << 20));
}

__device__ __forceinline__ unsigned dense_nvfp4_e4m3_encode(float mag) {
    if (mag >= 448.0f) return 0x7Eu;
    if (mag < 0.015625f) {
        int q = __float2int_rn(mag * 512.0f);
        if (q > 8) q = 8;
        return static_cast<unsigned>(q);
    }
    int e2 = 0;
    const float m = frexpf(mag, &e2);
    int e = e2 - 1;
    int mant16 = __float2int_rn(m * 16.0f);
    if (mant16 >= 16) {
        mant16 = 8;
        ++e;
    }
    if (e > 8) return 0x7Eu;
    int mant = mant16 - 8;
    if (mant < 0) mant = 0;
    if (mant > 7) mant = 7;
    return static_cast<unsigned>(((e + 7) << 3) | mant);
}

__device__ __forceinline__ unsigned dense_nvfp4_e2m1_encode(float x) {
    const unsigned sign = (__float_as_uint(x) >> 31) ? 8u : 0u;
    const float a = fabsf(x);
    int code;
    if (a >= 6.0f) code = 7;
    else if (a >= 5.0f) code = (a > 5.0f) ? 7 : 6;
    else if (a >= 4.0f) code = 6;
    else if (a >= 3.5f) code = 6;
    else if (a > 2.5f) code = 5;
    else if (a >= 2.0f) code = 4;
    else if (a >= 1.75f) code = 4;
    else if (a > 1.25f) code = 3;
    else if (a >= 1.0f) code = 2;
    else if (a >= 0.75f) code = 2;
    else if (a > 0.5f) code = 1;
    else if (a >= 0.5f) code = 1;
    else if (a > 0.25f) code = 1;
    else code = 0;
    return sign | static_cast<unsigned>(code);
}

__device__ __forceinline__ float dense_nvfp4_group16_amax(float v) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    return amax;
}

__device__ __forceinline__ void dense_nvfp4_quantize_lane(float x, unsigned& code,
                                                           unsigned& sc_code, float& deq) {
    const float amax = dense_nvfp4_group16_amax(x);
    if (amax == 0.0f) {
        sc_code = 0;
        code = 0;
        deq = 0.0f;
        return;
    }
    const float bounded = fminf(448.0f, fmaxf(0.001953125f, amax / 6.0f));
    sc_code = dense_nvfp4_e4m3_encode(bounded);
    const float sc = dense_nvfp4_ue4m3(sc_code);
    code = dense_nvfp4_e2m1_encode(x / sc);
    deq = dense_nvfp4_e2m1(code) * sc;
}

__device__ __forceinline__ void dense_h32(float& v, int lane) {
    float vals[1] = {v};
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        const float own = vals[0];
        const float peer = __shfl_xor(own, stride, 32);
        vals[0] = ((lane & stride) == 0) ? (own + peer) : (peer - own);
    }
    v = vals[0] * rsqrtf(32.0f);
}

__device__ __forceinline__ float dense_nvfp4_value(const std::uint8_t* data,
                                                   const std::uint8_t* scales, int r, int lane) {
    const std::uint8_t byte = data[r * 16 + (lane >> 1)];
    const unsigned nib = (lane & 1) ? (unsigned(byte) >> 4) : (unsigned(byte) & 0xFu);
    const unsigned raw = scales[2 * r + (lane >> 4)];
    const unsigned sc = raw & 0x7Fu;
    if (sc == 0u) return 0.0f;
    return dense_nvfp4_e2m1(nib) * dense_nvfp4_ue4m3(sc);
}

__device__ __forceinline__ void dense_nvfp4_store_fixed(std::uint8_t* cache, std::uint64_t hp,
                                                        std::size_t data_bytes, float (&v)[8],
                                                        int lane) {
    std::uint8_t* data = cache + hp * 128ull;
    std::uint8_t* scales = cache + data_bytes + hp * 16ull;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        unsigned sc_code = 0;
        float deq;
        unsigned code;
        dense_nvfp4_quantize_lane(v[r], code, sc_code, deq);
        const unsigned peer = __shfl_xor(code, 1);
        if ((lane & 1) == 0)
            data[r * 16 + (lane >> 1)] =
                static_cast<std::uint8_t>((code & 0xF) | ((peer & 0xF) << 4));
        if ((lane & 15) == 0) scales[2 * r + (lane >> 4)] = static_cast<std::uint8_t>(sc_code);
    }
}

__device__ __forceinline__ void dense_nvfp4_store_flagrot_write(
    std::uint8_t* cache, std::uint64_t hp, std::size_t data_bytes, int lane, bool use_whole,
    const unsigned (&sel_code)[8], const unsigned (&sel_sc)[8], const bool (&sel_h32)[8],
    const unsigned (&whole_code)[8], const unsigned (&whole_sc)[8]) {
    std::uint8_t* data = cache + hp * 128ull;
    std::uint8_t* scales = cache + data_bytes + hp * 16ull;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const unsigned fc = use_whole ? whole_code[r] : sel_code[r];
        const unsigned fs = use_whole ? whole_sc[r] : sel_sc[r];
        const unsigned peer = __shfl_xor(fc, 1);
        const unsigned sc_lo = __shfl(fs, 0);
        const unsigned sc_hi = __shfl(fs, 16);
        if ((lane & 1) == 0)
            data[r * 16 + (lane >> 1)] =
                static_cast<std::uint8_t>((fc & 0xF) | ((peer & 0xF) << 4));
        if (lane == 0) {
            unsigned b0 = sc_lo & 0x7Fu;
            if (!use_whole && sel_h32[r]) b0 |= 0x80u;
            unsigned b1 = sc_hi & 0x7Fu;
            if (r == 7 && use_whole) b1 |= 0x80u;
            scales[2 * r] = static_cast<std::uint8_t>(b0);
            scales[2 * r + 1] = static_cast<std::uint8_t>(b1);
        }
    }
}

__device__ __forceinline__ void dense_nvfp4_store_flagrot_mse(std::uint8_t* cache,
                                                              std::uint64_t hp,
                                                              std::size_t data_bytes,
                                                              float (&v)[8], int lane) {
    unsigned sel_code[8];
    unsigned sel_sc[8];
    bool sel_h32[8];
    float piece_err = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        unsigned id_code, id_sc;
        float id_deq;
        dense_nvfp4_quantize_lane(v[r], id_code, id_sc, id_deq);
        const float id_err = warp_sum_32((v[r] - id_deq) * (v[r] - id_deq));
        float hv = v[r];
        dense_h32(hv, lane);
        unsigned h_code, h_sc;
        float h_deq;
        dense_nvfp4_quantize_lane(hv, h_code, h_sc, h_deq);
        const float h_err = warp_sum_32((hv - h_deq) * (hv - h_deq));
        const bool use_h32 = h_err < id_err;
        sel_h32[r] = use_h32;
        sel_code[r] = use_h32 ? h_code : id_code;
        sel_sc[r] = use_h32 ? h_sc : id_sc;
        piece_err += use_h32 ? h_err : id_err;
    }
    float hvR[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) hvR[r] = v[r];
    dense_fwht256(hvR, lane);
    unsigned whole_code[8];
    unsigned whole_sc[8];
    float whole_err = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float deq;
        dense_nvfp4_quantize_lane(hvR[r], whole_code[r], whole_sc[r], deq);
        whole_err += warp_sum_32((hvR[r] - deq) * (hvR[r] - deq));
    }
    const bool use_whole = whole_err < piece_err;
    dense_nvfp4_store_flagrot_write(cache, hp, data_bytes, lane, use_whole, sel_code,
                                    sel_sc, sel_h32, whole_code, whole_sc);
}

// Dense query-moment weighted FlagRot: same layout as MSE FlagRot, selection minimizes
// sum_g (q_g,T . e_T)^2 over the G = q_heads/kv_heads same-token query vectors.
__device__ __forceinline__ void dense_nvfp4_store_flagrot_qw(std::uint8_t* cache,
                                                              std::uint64_t hp,
                                                              std::size_t data_bytes,
                                                              float (&v)[8], int lane,
                                                              const std::uint16_t* q_in,
                                                              int q_base_off, int g_count) {
    unsigned sel_code[8];
    unsigned sel_sc[8];
    bool sel_h32[8];
    float piece_err = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        unsigned id_code, id_sc;
        float id_deq;
        dense_nvfp4_quantize_lane(v[r], id_code, id_sc, id_deq);
        const float id_e = v[r] - id_deq;
        float hv = v[r];
        dense_h32(hv, lane);
        unsigned h_code, h_sc;
        float h_deq;
        dense_nvfp4_quantize_lane(hv, h_code, h_sc, h_deq);
        const float h_e = hv - h_deq;
        float id_err = 0.0f;
        float h_err = 0.0f;
        for (int g = 0; g < g_count; ++g) {
            const float qp = bf16_to_f32(q_in[q_base_off + g * 256 + 32 * r + lane]);
            const float id_dot = warp_sum_32(id_e * qp);
            id_err = fmaf(id_dot, id_dot, id_err);
            float qh = qp;
            dense_h32(qh, lane);
            const float h_dot = warp_sum_32(h_e * qh);
            h_err = fmaf(h_dot, h_dot, h_err);
        }
        const bool use_h32 = h_err < id_err;
        sel_h32[r] = use_h32;
        sel_code[r] = use_h32 ? h_code : id_code;
        sel_sc[r] = use_h32 ? h_sc : id_sc;
        piece_err += use_h32 ? h_err : id_err;
    }
    float hvR[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) hvR[r] = v[r];
    dense_fwht256(hvR, lane);
    unsigned whole_code[8];
    unsigned whole_sc[8];
    float whole_e[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float deq;
        dense_nvfp4_quantize_lane(hvR[r], whole_code[r], whole_sc[r], deq);
        whole_e[r] = hvR[r] - deq;
    }
    float whole_err = 0.0f;
    for (int g = 0; g < g_count; ++g) {
        float qw[8];
#pragma unroll
        for (int r = 0; r < 8; ++r)
            qw[r] = bf16_to_f32(q_in[q_base_off + g * 256 + lane + 32 * r]);
        dense_fwht256(qw, lane);
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) dot = fmaf(whole_e[r], qw[r], dot);
        const float wg = warp_sum_32(dot);
        whole_err = fmaf(wg, wg, whole_err);
    }
    const bool use_whole = whole_err < piece_err;
    dense_nvfp4_store_flagrot_write(cache, hp, data_bytes, lane, use_whole, sel_code,
                                    sel_sc, sel_h32, whole_code, whole_sc);
}

// FlagMode: 0 = fixed H_D NVFP4, 1 = FlagRot MSE, 2 = FlagRot query-moment (bits 96).
template <int FlagMode>
__launch_bounds__(256) __global__ void append_kv_nvfp4_kernel(
    const std::uint16_t* __restrict__ k_in, const std::uint16_t* __restrict__ v_in, int tokens,
    int start_position, int max_context, std::uint8_t* __restrict__ k_cache,
    std::uint8_t* __restrict__ v_cache, const std::uint16_t* __restrict__ q_in, int q_heads,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * 2;
    if (warp_global >= total) return;
    const int t = warp_global >> 1;
    const int h = warp_global & 1;
    const int pos = start_position + t;
    if (pos < 0 || pos >= max_context) return;
    const std::size_t data_bytes = dense_rot_data_bytes<4>(max_context);
    const std::uint64_t hp = std::uint64_t(h) * std::uint64_t(max_context) + std::uint64_t(pos);
    const std::uint64_t in = std::uint64_t(t) * 512ull + std::uint64_t(h) * 256ull;
    float kr[8];
    float vr[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        kr[r] = bf16_to_f32(k_in[in + std::size_t(d)]);
        vr[r] = bf16_to_f32(v_in[in + std::size_t(d)]);
    }
    if constexpr (FlagMode == 2) {
        const int g_count = (q_in != nullptr && q_heads > 0 && (q_heads % 2) == 0)
                                ? (q_heads / 2)
                                : 0;
        if (g_count > 0) {
            const int q_base_off = (t * q_heads + h * g_count) * 256;
            dense_nvfp4_store_flagrot_qw(k_cache, hp, data_bytes, kr, lane, q_in, q_base_off,
                                         g_count);
        } else {
            dense_nvfp4_store_flagrot_mse(k_cache, hp, data_bytes, kr, lane);
        }
    } else if constexpr (FlagMode == 1) {
        dense_nvfp4_store_flagrot_mse(k_cache, hp, data_bytes, kr, lane);
    } else {
        dense_fwht256(kr, lane);
        dense_nvfp4_store_fixed(k_cache, hp, data_bytes, kr, lane);
    }
    dense_fwht256(vr, lane);
    dense_nvfp4_store_fixed(v_cache, hp, data_bytes, vr, lane);
    trace_slot_end(trace_slot, trace_block_end);
}

template <bool FlagRotK>
__launch_bounds__(256) __global__ void attention_forward_nvfp4_kernel(
    const std::uint16_t* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int start_position, int max_context,
    std::uint16_t* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][256];
    const int token = static_cast<int>(blockIdx.x);
    const int qhead = static_cast<int>(blockIdx.y);
    const int kvhead = qhead >> 2;
    const int last_pos = start_position + token;
    if (last_pos >= max_context) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t qbase =
        std::uint64_t(token) * 2048ull + std::uint64_t(qhead) * 256ull;
    float q_plain[8];
    float q_whole[8];
    float q_h32[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) q_plain[r] = bf16_to_f32(q[qbase + std::size_t(lane + 32 * r)]);
#pragma unroll
    for (int r = 0; r < 8; ++r) q_whole[r] = q_plain[r];
    dense_fwht256(q_whole, lane);
    if constexpr (FlagRotK) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            q_h32[r] = q_plain[r];
            dense_h32(q_h32[r], lane);
        }
    }
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY;
    float l = 0.0f;
    const std::size_t data_bytes = dense_rot_data_bytes<4>(max_context);
    const auto* kscales_base = k_cache + data_bytes;
    const auto* vscales_base = v_cache + data_bytes;
    for (int pos = warp; pos <= last_pos; pos += 8) {
        const std::uint64_t hp =
            std::uint64_t(kvhead) * std::uint64_t(max_context) + std::uint64_t(pos);
        const std::uint8_t* kdata = k_cache + hp * 128ull;
        const std::uint8_t* kscale = kscales_base + hp * 16ull;
        bool whole_flag = false;
        if constexpr (FlagRotK) whole_flag = (kscale[15] & 0x80u) != 0;
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float kv = dense_nvfp4_value(kdata, kscale, r, lane);
            float qv = q_whole[r];
            if constexpr (FlagRotK) {
                if (!whole_flag) {
                    const bool pf = (kscale[2 * r] & 0x80u) != 0;
                    qv = pf ? q_h32[r] : q_plain[r];
                }
            }
            dot = fmaf(qv, kv, dot);
        }
        dot = warp_sum_32(dot) * 0.0625f;
        const float new_m = fmaxf(m, dot);
        const float a = (m == -INFINITY) ? 0.0f : expf(m - new_m);
        const float b = expf(dot - new_m);
        l = l * a + b;
        const std::uint8_t* vdata = v_cache + hp * 128ull;
        const std::uint8_t* vscale = vscales_base + hp * 16ull;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float v = dense_nvfp4_value(vdata, vscale, r, lane);
            acc[r] = fmaf(acc[r], a, b * v);
        }
        m = new_m;
    }
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) sm_acc[warp][lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    float gm = -INFINITY;
    float gl = 0.0f;
    float gout[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float mw = sm_m[w];
        const float lw = sm_l[w];
        if (lw == 0.0f) continue;
        const float nm = fmaxf(gm, mw);
        const float ga = (gm == -INFINITY) ? 0.0f : expf(gm - nm);
        const float gb = expf(mw - nm);
        gl = gl * ga + lw * gb;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            gout[r] = fmaf(gout[r], ga, sm_acc[w][d] * gb);
        }
        gm = nm;
    }
    const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
    dense_fwht256(gout, lane);
    const std::uint64_t obase =
        std::uint64_t(token) * 2048ull + std::uint64_t(qhead) * 256ull;
#pragma unroll
    for (int r = 0; r < 8; ++r)
        out[obase + std::size_t(lane + 32 * r)] = f32_to_bf16_rne(gout[r] * inv);
    trace_slot_end(trace_slot, trace_block_end);
}

// Dense SAW-INT4 (D=256, block-diagonal H128 rotation + per-head asymmetric 4-bit with FP32
// scale/zero). Codes: 128 bytes/head; tail: 2 floats/head.
__device__ __forceinline__ void dense_fwht128(float (&v)[4], int lane) {
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float own = v[r];
            const float peer = __shfl_xor(own, stride, 32);
            v[r] = ((lane & stride) == 0) ? (own + peer) : (peer - own);
        }
    }
#pragma unroll
    for (int span = 1; span < 4; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 4; base += 2 * span) {
#pragma unroll
            for (int off = 0; off < span; ++off) {
                const float lo = v[base + off];
                const float hi = v[base + off + span];
                v[base + off] = lo + hi;
                v[base + off + span] = lo - hi;
            }
        }
    }
    constexpr float inv = 0.08838834764831845f; // 1/sqrt(128)
#pragma unroll
    for (int r = 0; r < 4; ++r) v[r] *= inv;
}

__device__ __forceinline__ void dense_saw_rotate(float (&v)[8], int lane) {
    float a[4] = {v[0], v[1], v[2], v[3]};
    float b[4] = {v[4], v[5], v[6], v[7]};
    dense_fwht128(a, lane);
    dense_fwht128(b, lane);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        v[r] = a[r];
        v[4 + r] = b[r];
    }
}

__device__ __forceinline__ std::size_t dense_saw_data_bytes(int max_context) {
    return (std::size_t(2) * std::size_t(max_context) * 128u + 3u) & ~std::size_t(3u);
}

__device__ __forceinline__ void dense_saw_store(std::uint8_t* cache, std::uint64_t hp,
                                                std::size_t data_bytes, float (&v)[8],
                                                int lane) {
    dense_saw_rotate(v, lane);
    float minv = INFINITY;
    float maxv = -INFINITY;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        minv = fminf(minv, v[r]);
        maxv = fmaxf(maxv, v[r]);
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        minv = fminf(minv, __shfl_xor(minv, off, 32));
        maxv = fmaxf(maxv, __shfl_xor(maxv, off, 32));
    }
    const float span = maxv - minv;
    const float scale = span > 0.0f ? span * (1.0f / 15.0f) : 0.0f;
    const float inv = span > 0.0f ? 15.0f / span : 0.0f;
    std::uint8_t* data = cache + hp * 128ull;
    auto* tail = reinterpret_cast<float*>(cache + data_bytes) + hp * 2ull;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        int q = __float2int_rn((v[r] - minv) * inv);
        q = max(0, min(15, q));
        const int qp = __shfl_xor(q, 1);
        if ((lane & 1) == 0)
            data[r * 16 + (lane >> 1)] =
                static_cast<std::uint8_t>((q & 0xF) | ((qp & 0xF) << 4));
    }
    if (lane == 0) {
        tail[0] = scale;
        tail[1] = minv;
    }
}

__device__ __forceinline__ float dense_saw_decode(const std::uint8_t* data, int r, int lane,
                                                  float scale, float zero) {
    const std::uint8_t byte = data[r * 16 + (lane >> 1)];
    const unsigned nib = (lane & 1) ? (unsigned(byte) >> 4) : (unsigned(byte) & 0xFu);
    return fmaf(float(nib), scale, zero);
}

__launch_bounds__(256) __global__ void append_kv_saw_kernel(
    const std::uint16_t* __restrict__ k_in, const std::uint16_t* __restrict__ v_in, int tokens,
    int start_position, int max_context, std::uint8_t* __restrict__ k_cache,
    std::uint8_t* __restrict__ v_cache, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * 2;
    if (warp_global >= total) return;
    const int t = warp_global >> 1;
    const int h = warp_global & 1;
    const int pos = start_position + t;
    if (pos < 0 || pos >= max_context) return;
    const std::size_t data_bytes = dense_saw_data_bytes(max_context);
    const std::uint64_t hp = std::uint64_t(h) * std::uint64_t(max_context) + std::uint64_t(pos);
    const std::uint64_t in = std::uint64_t(t) * 512ull + std::uint64_t(h) * 256ull;
    float kr[8];
    float vr[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        kr[r] = bf16_to_f32(k_in[in + std::size_t(d)]);
        vr[r] = bf16_to_f32(v_in[in + std::size_t(d)]);
    }
    dense_saw_store(k_cache, hp, data_bytes, kr, lane);
    dense_saw_store(v_cache, hp, data_bytes, vr, lane);
    trace_slot_end(trace_slot, trace_block_end);
}

__launch_bounds__(256) __global__ void attention_forward_saw_kernel(
    const std::uint16_t* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int start_position, int max_context,
    std::uint16_t* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][256];
    const int token = static_cast<int>(blockIdx.x);
    const int qhead = static_cast<int>(blockIdx.y);
    const int kvhead = qhead >> 2;
    const int last_pos = start_position + token;
    if (last_pos >= max_context) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t qbase =
        std::uint64_t(token) * 2048ull + std::uint64_t(qhead) * 256ull;
    float qreg[8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
        qreg[r] = bf16_to_f32(q[qbase + std::size_t(lane + 32 * r)]);
    dense_saw_rotate(qreg, lane);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY;
    float l = 0.0f;
    const std::size_t data_bytes = dense_saw_data_bytes(max_context);
    const auto* ktails_base = reinterpret_cast<const float*>(k_cache + data_bytes);
    const auto* vtails_base = reinterpret_cast<const float*>(v_cache + data_bytes);
    for (int pos = warp; pos <= last_pos; pos += 8) {
        const std::uint64_t hp =
            std::uint64_t(kvhead) * std::uint64_t(max_context) + std::uint64_t(pos);
        const std::uint8_t* kdata = k_cache + hp * 128ull;
        const float* ktail = ktails_base + hp * 2ull;
        const float ks = ktail[0];
        const float kz = ktail[1];
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r)
            dot = fmaf(qreg[r], dense_saw_decode(kdata, r, lane, ks, kz), dot);
        dot = warp_sum_32(dot) * 0.0625f;
        const float new_m = fmaxf(m, dot);
        const float a = (m == -INFINITY) ? 0.0f : expf(m - new_m);
        const float b = expf(dot - new_m);
        l = l * a + b;
        const std::uint8_t* vdata = v_cache + hp * 128ull;
        const float* vtail = vtails_base + hp * 2ull;
        const float vs = vtail[0];
        const float vz = vtail[1];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float v = dense_saw_decode(vdata, r, lane, vs, vz);
            acc[r] = fmaf(acc[r], a, b * v);
        }
        m = new_m;
    }
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) sm_acc[warp][lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    float gm = -INFINITY;
    float gl = 0.0f;
    float gout[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float mw = sm_m[w];
        const float lw = sm_l[w];
        if (lw == 0.0f) continue;
        const float nm = fmaxf(gm, mw);
        const float ga = (gm == -INFINITY) ? 0.0f : expf(gm - nm);
        const float gb = expf(mw - nm);
        gl = gl * ga + lw * gb;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            gout[r] = fmaf(gout[r], ga, sm_acc[w][d] * gb);
        }
        gm = nm;
    }
    const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
    dense_saw_rotate(gout, lane);
    const std::uint64_t obase =
        std::uint64_t(token) * 2048ull + std::uint64_t(qhead) * 256ull;
#pragma unroll
    for (int r = 0; r < 8; ++r)
        out[obase + std::size_t(lane + 32 * r)] = f32_to_bf16_rne(gout[r] * inv);
    trace_slot_end(trace_slot, trace_block_end);
}

// Dense TurboQuant QJL residual correction on K (D=256): NVFP4 K codes/scales + residual
// sign sketch (8 uint32 lane masks per head) + FP32 residual norm; V stays NVFP4.
__device__ __forceinline__ float dense_qjl_sign(int d, int h) {
    unsigned x = (static_cast<unsigned>(d) + 1u) * 0x9E3779B1u ^
                 (static_cast<unsigned>(h) + 1u) * 0x85EBCA6Bu;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return (x & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ std::size_t dense_nvfp4_scales_off(int max_context) {
    return dense_rot_data_bytes<4>(max_context);
}

__device__ __forceinline__ std::size_t dense_qjl_signs_off(int max_context) {
    const std::size_t scales = std::size_t(2) * std::size_t(max_context) * 16u;
    return (dense_nvfp4_scales_off(max_context) + scales + 3u) & ~std::size_t(3u);
}

__device__ __forceinline__ std::size_t dense_qjl_norms_off(int max_context) {
    const std::size_t signs = std::size_t(2) * std::size_t(max_context) * 32u;
    return (dense_qjl_signs_off(max_context) + signs + 3u) & ~std::size_t(3u);
}

__launch_bounds__(256) __global__ void append_kv_nvfp4_qjl_kernel(
    const std::uint16_t* __restrict__ k_in, const std::uint16_t* __restrict__ v_in, int tokens,
    int start_position, int max_context, std::uint8_t* __restrict__ k_cache,
    std::uint8_t* __restrict__ v_cache, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * 2;
    if (warp_global >= total) return;
    const int t = warp_global >> 1;
    const int h = warp_global & 1;
    const int pos = start_position + t;
    if (pos < 0 || pos >= max_context) return;
    const std::size_t data_bytes = dense_nvfp4_scales_off(max_context);
    const std::size_t signs_off = dense_qjl_signs_off(max_context);
    const std::size_t norms_off = dense_qjl_norms_off(max_context);
    const std::uint64_t hp = std::uint64_t(h) * std::uint64_t(max_context) + std::uint64_t(pos);
    const std::uint64_t in = std::uint64_t(t) * 512ull + std::uint64_t(h) * 256ull;
    float kr[8];
    float vr[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        kr[r] = bf16_to_f32(k_in[in + std::size_t(d)]);
        vr[r] = bf16_to_f32(v_in[in + std::size_t(d)]);
    }
    dense_fwht256(kr, lane);
    std::uint8_t* kdata = k_cache + hp * 128ull;
    std::uint8_t* kscales = k_cache + data_bytes + hp * 16ull;
    auto* sign_words = reinterpret_cast<std::uint32_t*>(k_cache + signs_off) + hp * 8ull;
    float residual[8];
    float norm2 = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        unsigned sc_code = 0;
        unsigned code = 0;
        float dq = 0.0f;
        dense_nvfp4_quantize_lane(kr[r], code, sc_code, dq);
        const unsigned peer = __shfl_xor(code, 1);
        if ((lane & 1) == 0)
            kdata[r * 16 + (lane >> 1)] =
                static_cast<std::uint8_t>((code & 0xF) | ((peer & 0xF) << 4));
        if ((lane & 15) == 0) kscales[2 * r + (lane >> 4)] = static_cast<std::uint8_t>(sc_code);
        residual[r] = kr[r] - dq;
        norm2 = fmaf(residual[r], residual[r], norm2);
    }
    const float norm = sqrtf(warp_sum_32(norm2));
#pragma unroll
    for (int r = 0; r < 8; ++r) residual[r] *= dense_qjl_sign(lane + 32 * r, h);
    dense_fwht256(residual, lane);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const unsigned bit = (residual[r] >= 0.0f) ? 1u : 0u;
        unsigned mask = 0;
        for (int src = 0; src < 32; ++src)
            mask |= (__shfl(bit, src, 32) ? (1u << src) : 0u);
        if (lane == 0) sign_words[r] = mask;
    }
    if (lane == 0) reinterpret_cast<float*>(k_cache + norms_off)[hp] = norm;
    dense_fwht256(vr, lane);
    dense_nvfp4_store_fixed(v_cache, hp, data_bytes, vr, lane);
    trace_slot_end(trace_slot, trace_block_end);
}

__launch_bounds__(256) __global__ void attention_forward_nvfp4_qjl_kernel(
    const std::uint16_t* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int start_position, int max_context,
    std::uint16_t* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][256];
    const int token = static_cast<int>(blockIdx.x);
    const int qhead = static_cast<int>(blockIdx.y);
    const int kvhead = qhead >> 2;
    const int last_pos = start_position + token;
    if (last_pos >= max_context) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t qbase =
        std::uint64_t(token) * 2048ull + std::uint64_t(qhead) * 256ull;
    float q_whole[8];
    float q_sq[8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
        q_whole[r] = bf16_to_f32(q[qbase + std::size_t(lane + 32 * r)]);
    dense_fwht256(q_whole, lane);
#pragma unroll
    for (int r = 0; r < 8; ++r) q_sq[r] = q_whole[r] * dense_qjl_sign(lane + 32 * r, kvhead);
    dense_fwht256(q_sq, lane);
    const float qjl_factor = 1.2533141373155f * 0.0625f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY;
    float l = 0.0f;
    const std::size_t data_bytes = dense_nvfp4_scales_off(max_context);
    const std::size_t signs_off = dense_qjl_signs_off(max_context);
    const std::size_t norms_off = dense_qjl_norms_off(max_context);
    const auto* kscales_base = k_cache + data_bytes;
    const auto* vscales_base = v_cache + data_bytes;
    const auto* signs_base = reinterpret_cast<const std::uint32_t*>(k_cache + signs_off);
    const auto* norms_base = reinterpret_cast<const float*>(k_cache + norms_off);
    for (int pos = warp; pos <= last_pos; pos += 8) {
        const std::uint64_t hp =
            std::uint64_t(kvhead) * std::uint64_t(max_context) + std::uint64_t(pos);
        const std::uint8_t* kdata = k_cache + hp * 128ull;
        const std::uint8_t* kscale = kscales_base + hp * 16ull;
        const std::uint32_t* sign_words = signs_base + hp * 8ull;
        float base_dot = 0.0f;
        float corr_dot = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            base_dot = fmaf(q_whole[r], dense_nvfp4_value(kdata, kscale, r, lane), base_dot);
            const float sgn = ((sign_words[r] >> lane) & 1u) ? 1.0f : -1.0f;
            corr_dot = fmaf(q_sq[r], sgn, corr_dot);
        }
        base_dot = warp_sum_32(base_dot);
        corr_dot = warp_sum_32(corr_dot);
        const float norm = norms_base[hp];
        const float dot = base_dot + qjl_factor * norm * corr_dot;
        const float new_m = fmaxf(m, dot * 0.0625f);
        const float a = (m == -INFINITY) ? 0.0f : expf(m - new_m);
        const float b = expf(dot * 0.0625f - new_m);
        l = l * a + b;
        const std::uint8_t* vdata = v_cache + hp * 128ull;
        const std::uint8_t* vscale = vscales_base + hp * 16ull;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float v = dense_nvfp4_value(vdata, vscale, r, lane);
            acc[r] = fmaf(acc[r], a, b * v);
        }
        m = new_m;
    }
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) sm_acc[warp][lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    float gm = -INFINITY;
    float gl = 0.0f;
    float gout[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float mw = sm_m[w];
        const float lw = sm_l[w];
        if (lw == 0.0f) continue;
        const float nm = fmaxf(gm, mw);
        const float ga = (gm == -INFINITY) ? 0.0f : expf(gm - nm);
        const float gb = expf(mw - nm);
        gl = gl * ga + lw * gb;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            gout[r] = fmaf(gout[r], ga, sm_acc[w][d] * gb);
        }
        gm = nm;
    }
    const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
    dense_fwht256(gout, lane);
    const std::uint64_t obase =
        std::uint64_t(token) * 2048ull + std::uint64_t(qhead) * 256ull;
#pragma unroll
    for (int r = 0; r < 8; ++r)
        out[obase + std::size_t(lane + 32 * r)] = f32_to_bf16_rne(gout[r] * inv);
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// Dense KVLinC 2-bit KV cache (bits 128/128, 2 KV heads, D=256):
//   K raw keys quantized channel-wise per 128-token group (asymmetric 2-bit, FP16 scale/zero);
//   V rotated by normalized H256 then token-wise quantized in 128-channel groups (2 groups),
//   FP16 scale/zero; the current incomplete 128-token group lives in an FP16 tail (K plain,
//   V rotated) and is finalized when the group completes.
// Layout per buffer: data [rows][2][16 uint32] (2-bit codes), scales at align4(data)
// (K: [ng][2][256] half pairs, V: [rows][2][2] half pairs), tail at
// align4(scales_off + max(scale bytes)) = FP16 [128][2][256].
// ---------------------------------------------------------------------------
constexpr int kDenseKvLinCGroup = 128;

__device__ __forceinline__ std::size_t dense_kvlinc_data_bytes(int rows) {
    return std::size_t(rows) * 2u * 64u;
}
__device__ __forceinline__ std::size_t dense_kvlinc_k_scale_bytes(int rows) {
    return std::size_t((rows + 127) / 128) * 2u * 256u * 4u;
}
__device__ __forceinline__ std::size_t dense_kvlinc_v_scale_bytes(int rows) {
    return std::size_t(rows) * 2u * 2u * 4u;
}
__device__ __forceinline__ std::size_t dense_kvlinc_scales_off(int rows) {
    return (dense_kvlinc_data_bytes(rows) + 3u) & ~std::size_t(3u);
}
__device__ __forceinline__ std::size_t dense_kvlinc_tail_off(int rows) {
    const std::size_t ks = dense_kvlinc_k_scale_bytes(rows);
    const std::size_t vs = dense_kvlinc_v_scale_bytes(rows);
    const std::size_t sm = ks > vs ? ks : vs;
    return (dense_kvlinc_scales_off(rows) + sm + 3u) & ~std::size_t(3u);
}
__device__ __forceinline__ std::size_t dense_kvlinc_total_bytes(int rows) {
    return dense_kvlinc_tail_off(rows) +
           std::size_t(kDenseKvLinCGroup) * 2u * 256u * 2u;
}
__device__ __forceinline__ void dense_kvlinc_pack_word(std::uint32_t* dst, int base_index,
                                                       int r, int lane, int q) {
    std::uint32_t part = (static_cast<std::uint32_t>(q) & 3u) << (2 * (lane & 15));
    part |= __shfl_xor(part, 8, 32);
    part |= __shfl_xor(part, 4, 32);
    part |= __shfl_xor(part, 2, 32);
    part |= __shfl_xor(part, 1, 32);
    if (lane == 0) dst[base_index + 2 * r] = part;
    if (lane == 16) dst[base_index + 2 * r + 1] = part;
}

__launch_bounds__(256) __global__ void append_kv_kvlinc_kernel(
    const std::uint16_t* __restrict__ k_in, const std::uint16_t* __restrict__ v_in, int tokens,
    int start_position, int max_context, std::uint8_t* __restrict__ k_cache,
    std::uint8_t* __restrict__ v_cache, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * 2;
    if (warp_global >= total) return;
    const int t = warp_global >> 1;
    const int h = warp_global & 1;
    const int pos = start_position + t;
    if (pos < 0 || pos >= max_context) return;
    const std::size_t tail_off = dense_kvlinc_tail_off(max_context);
    auto* ktail = reinterpret_cast<std::uint16_t*>(k_cache + tail_off);
    auto* vtail = reinterpret_cast<std::uint16_t*>(v_cache + tail_off);
    const std::uint64_t in = std::uint64_t(t) * 512ull + std::uint64_t(h) * 256ull;
    float kr[8];
    float vr[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        kr[r] = bf16_to_f32(k_in[in + std::size_t(d)]);
        vr[r] = bf16_to_f32(v_in[in + std::size_t(d)]);
    }
    dense_fwht256(vr, lane);
    const int slot = pos % kDenseKvLinCGroup;
    const std::uint64_t dst = (std::uint64_t(slot) * 2ull + h) * 256ull;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        ktail[dst + std::size_t(d)] = f32_to_fp16_rne(kr[r]);
        vtail[dst + std::size_t(d)] = f32_to_fp16_rne(vr[r]);
    }
}

template <bool Qjl>
__launch_bounds__(256) __global__ void kv_finalize_kvlinc_k_kernel(
    std::uint8_t* __restrict__ k_cache, int group, int rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (warp_global >= 2) return;
    const int h = warp_global;
    auto* kdata = reinterpret_cast<std::uint32_t*>(k_cache);
    auto* kscales =
        reinterpret_cast<std::uint16_t*>(k_cache + dense_kvlinc_scales_off(rows));
    const auto* ktail =
        reinterpret_cast<const std::uint16_t*>(k_cache + dense_kvlinc_tail_off(rows));
    const int base_pos = group * kDenseKvLinCGroup;
    float sdec[8];
    float zdec[8];
    float inv[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        float lo = INFINITY;
        float hi = -INFINITY;
        for (int slot = 0; slot < kDenseKvLinCGroup; ++slot) {
            const float x =
                fp16_to_f32(ktail[(std::size_t(slot) * 2u + h) * 256u + std::size_t(d)]);
            lo = fminf(lo, x);
            hi = fmaxf(hi, x);
        }
        const float span = hi - lo;
        const std::uint16_t s16 = f32_to_fp16_rne(span > 0.0f ? span * (1.0f / 3.0f) : 0.0f);
        const std::uint16_t z16 = f32_to_fp16_rne(lo);
        const std::size_t sidx = ((std::size_t(group) * 2u + h) * 256u + std::size_t(d)) * 2u;
        kscales[sidx] = s16;
        kscales[sidx + 1] = z16;
        sdec[r] = fp16_to_f32(s16);
        zdec[r] = fp16_to_f32(z16);
        inv[r] = sdec[r] > 0.0f ? 1.0f / sdec[r] : 0.0f;
    }
    std::uint32_t* sign_out = nullptr;
    float* norm_out = nullptr;
    if constexpr (Qjl) {
        const std::size_t sketch_off = dense_kvlinc_total_bytes(rows);
        sign_out = reinterpret_cast<std::uint32_t*>(k_cache + sketch_off);
        norm_out = reinterpret_cast<float*>(
            k_cache + sketch_off + std::size_t(rows) * 2u * 8u * 4u);
    }
    for (int slot = 0; slot < kDenseKvLinCGroup; ++slot) {
        const std::size_t head_index = std::size_t(base_pos + slot) * 2u + h;
        float x[8];
        float resid[8];
#pragma unroll
        for (int r = 0; r < 8; ++r)
            x[r] = fp16_to_f32(ktail[(std::size_t(slot) * 2u + h) * 256u +
                                     std::size_t(32 * r + lane)]);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            int q = __float2int_rn((x[r] - zdec[r]) * inv[r]);
            q = max(0, min(3, q));
            dense_kvlinc_pack_word(kdata, int(head_index * 16u), r, lane, q);
            resid[r] = x[r] - (float(q) * sdec[r] + zdec[r]);
        }
        if constexpr (Qjl) {
            float norm2 = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) norm2 = fmaf(resid[r], resid[r], norm2);
            const float norm = sqrtf(warp_sum_32(norm2));
#pragma unroll
            for (int r = 0; r < 8; ++r) resid[r] *= dense_qjl_sign(32 * r + lane, h);
            dense_fwht256(resid, lane);
            std::uint32_t* sw = sign_out + head_index * 8u;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const unsigned bit = (resid[r] >= 0.0f) ? 1u : 0u;
                unsigned mask = 0;
                for (int src = 0; src < 32; ++src)
                    mask |= (__shfl(bit, src, 32) ? (1u << src) : 0u);
                if (lane == 0) sw[r] = mask;
            }
            if (lane == 0) norm_out[head_index] = norm;
        }
    }
}

__launch_bounds__(256) __global__ void kv_finalize_kvlinc_v_kernel(
    std::uint8_t* __restrict__ v_cache, int group, int rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (warp_global >= kDenseKvLinCGroup * 2) return;
    const int slot = warp_global >> 1;
    const int h = warp_global & 1;
    const int pos = group * kDenseKvLinCGroup + slot;
    if (pos >= rows) return;
    auto* vdata = reinterpret_cast<std::uint32_t*>(v_cache);
    auto* vscales =
        reinterpret_cast<std::uint16_t*>(v_cache + dense_kvlinc_scales_off(rows));
    const auto* vtail =
        reinterpret_cast<const std::uint16_t*>(v_cache + dense_kvlinc_tail_off(rows));
    float vv[8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
        vv[r] = fp16_to_f32(vtail[(std::size_t(slot) * 2u + h) * 256u +
                                 std::size_t(32 * r + lane)]);
#pragma unroll
    for (int cg = 0; cg < 2; ++cg) {
        float lo = INFINITY;
        float hi = -INFINITY;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float x = vv[4 * cg + k];
            lo = fminf(lo, x);
            hi = fmaxf(hi, x);
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            lo = fminf(lo, __shfl_xor(lo, off, 32));
            hi = fmaxf(hi, __shfl_xor(hi, off, 32));
        }
        const float span = hi - lo;
        const std::uint16_t s16 = f32_to_fp16_rne(span > 0.0f ? span * (1.0f / 3.0f) : 0.0f);
        const std::uint16_t z16 = f32_to_fp16_rne(lo);
        const std::size_t sidx = ((std::size_t(pos) * 2u + h) * 2u + std::size_t(cg)) * 2u;
        if (lane == 0) {
            vscales[sidx] = s16;
            vscales[sidx + 1] = z16;
        }
        const float sdec = fp16_to_f32(s16);
        const float zdec = fp16_to_f32(z16);
        const float inv = sdec > 0.0f ? 1.0f / sdec : 0.0f;
        const int base = int((std::size_t(pos) * 2u + h) * 16u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = 4 * cg + k;
            int q = __float2int_rn((vv[r] - zdec) * inv);
            q = max(0, min(3, q));
            dense_kvlinc_pack_word(vdata, base, r, lane, q);
        }
    }
}

template <bool Qjl>
__launch_bounds__(256) __global__ void attention_forward_kvlinc_kernel(
    const std::uint16_t* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int start_position,
    int max_context, std::uint16_t* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][256];
    const int token = static_cast<int>(blockIdx.x);
    const int qhead = static_cast<int>(blockIdx.y);
    const int kvhead = qhead >> 2;
    const int last_pos = start_position + token;
    if (last_pos >= max_context) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rows = max_context;
    const int completed = ((start_position + tokens) / kDenseKvLinCGroup) * kDenseKvLinCGroup;
    const std::size_t scales_off = dense_kvlinc_scales_off(rows);
    const std::size_t tail_off = dense_kvlinc_tail_off(rows);
    const auto* kdata = reinterpret_cast<const std::uint32_t*>(k_cache);
    const auto* vdata = reinterpret_cast<const std::uint32_t*>(v_cache);
    const auto* kscales = reinterpret_cast<const std::uint16_t*>(k_cache + scales_off);
    const auto* vscales = reinterpret_cast<const std::uint16_t*>(v_cache + scales_off);
    const auto* ktail = reinterpret_cast<const std::uint16_t*>(k_cache + tail_off);
    const auto* vtail = reinterpret_cast<const std::uint16_t*>(v_cache + tail_off);
    const auto* signs_base = reinterpret_cast<const std::uint32_t*>(
        k_cache + dense_kvlinc_total_bytes(rows));
    const auto* norms_base = reinterpret_cast<const float*>(
        k_cache + dense_kvlinc_total_bytes(rows) + std::size_t(rows) * 2u * 8u * 4u);
    const std::uint64_t qbase =
        std::uint64_t(token) * 2048ull + std::uint64_t(qhead) * 256ull;
    float qreg[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) qreg[r] = bf16_to_f32(q[qbase + std::size_t(lane + 32 * r)]);
    float qsq[8];
    if constexpr (Qjl) {
#pragma unroll
        for (int r = 0; r < 8; ++r) qsq[r] = qreg[r] * dense_qjl_sign(32 * r + lane, kvhead);
        dense_fwht256(qsq, lane);
    }
    const float qjl_factor = 1.2533141373155f * 0.0625f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY;
    float l = 0.0f;
    float kscale[8];
    float kzero[8];
    int cached_group = -1;
    for (int pos = warp; pos <= last_pos; pos += 8) {
        float dot = 0.0f;
        float corr = 0.0f;
        const bool quant = pos < completed;
        if (quant) {
            const int g = pos >> 7;
            if (g != cached_group) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const std::size_t sidx =
                        (((std::size_t(g) * 2u + kvhead) * 256u + std::size_t(32 * r + lane)) * 2u);
                    kscale[r] = fp16_to_f32(kscales[sidx]);
                    kzero[r] = fp16_to_f32(kscales[sidx + 1]);
                }
                cached_group = g;
            }
            const std::uint32_t* kw =
                kdata + (std::size_t(pos) * 2u + kvhead) * 16u;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const std::uint32_t word = kw[2 * r + (lane >> 4)];
                const unsigned qc = (word >> (2 * (lane & 15))) & 3u;
                dot = fmaf(qreg[r], float(qc) * kscale[r] + kzero[r], dot);
            }
            if constexpr (Qjl) {
                const std::uint32_t* sw = signs_base + (std::size_t(pos) * 2u + kvhead) * 8u;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float sgn = ((sw[r] >> lane) & 1u) ? 1.0f : -1.0f;
                    corr = fmaf(qsq[r], sgn, corr);
                }
            }
        } else {
            const int slot = pos % kDenseKvLinCGroup;
            const std::uint16_t* kt = ktail + (std::size_t(slot) * 2u + kvhead) * 256u;
#pragma unroll
            for (int r = 0; r < 8; ++r)
                dot = fmaf(qreg[r], fp16_to_f32(kt[32 * r + lane]), dot);
        }
        float dot_sum = warp_sum_32(dot);
        if constexpr (Qjl) {
            if (quant) {
                const float corr_sum = warp_sum_32(corr);
                const float norm = norms_base[std::size_t(pos) * 2u + kvhead];
                dot_sum += qjl_factor * norm * corr_sum;
            }
        }
        dot = dot_sum * 0.0625f;
        float vv[8];
        if (pos < completed) {
            const std::uint32_t* vw =
                vdata + (std::size_t(pos) * 2u + kvhead) * 16u;
            float vs[2];
            float vz[2];
#pragma unroll
            for (int cg = 0; cg < 2; ++cg) {
                const std::size_t sidx =
                    ((std::size_t(pos) * 2u + kvhead) * 2u + std::size_t(cg)) * 2u;
                vs[cg] = fp16_to_f32(vscales[sidx]);
                vz[cg] = fp16_to_f32(vscales[sidx + 1]);
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const std::uint32_t word = vw[2 * r + (lane >> 4)];
                const unsigned qc = (word >> (2 * (lane & 15))) & 3u;
                const int cg = r >> 2;
                vv[r] = float(qc) * vs[cg] + vz[cg];
            }
        } else {
            const int slot = pos % kDenseKvLinCGroup;
            const std::uint16_t* vt = vtail + (std::size_t(slot) * 2u + kvhead) * 256u;
#pragma unroll
            for (int r = 0; r < 8; ++r) vv[r] = fp16_to_f32(vt[32 * r + lane]);
        }
        const float new_m = fmaxf(m, dot);
        const float a = (m == -INFINITY) ? 0.0f : expf(m - new_m);
        const float b = expf(dot - new_m);
        l = l * a + b;
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = fmaf(acc[r], a, b * vv[r]);
        m = new_m;
    }
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) sm_acc[warp][lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    float gm = -INFINITY;
    float gl = 0.0f;
    float gout[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float mw = sm_m[w];
        const float lw = sm_l[w];
        if (lw == 0.0f) continue;
        const float nm = fmaxf(gm, mw);
        const float ga = (gm == -INFINITY) ? 0.0f : expf(gm - nm);
        const float gb = expf(mw - nm);
        gl = gl * ga + lw * gb;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            gout[r] = fmaf(gout[r], ga, sm_acc[w][d] * gb);
        }
        gm = nm;
    }
    const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
    dense_fwht256(gout, lane);
    const std::uint64_t obase =
        std::uint64_t(token) * 2048ull + std::uint64_t(qhead) * 256ull;
#pragma unroll
    for (int r = 0; r < 8; ++r)
        out[obase + std::size_t(lane + 32 * r)] = f32_to_bf16_rne(gout[r] * inv);
    trace_slot_end(trace_slot, trace_block_end);
}

template <int KBits, int VBits>
__launch_bounds__(256) __global__ void append_kv_rot_kernel(
    const std::uint16_t* __restrict__ k_in, const std::uint16_t* __restrict__ v_in, int tokens,
    int start_position, int max_context, std::uint8_t* __restrict__ k_cache,
    std::uint8_t* __restrict__ v_cache, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * 2;
    if (warp_global >= total) return;
    const int t = warp_global >> 1;
    const int h = warp_global & 1;
    const int pos = start_position + t;
    if (pos < 0 || pos >= max_context) return;
    const std::size_t k_data_bytes = dense_rot_data_bytes<KBits>(max_context);
    const std::size_t v_data_bytes = dense_rot_data_bytes<VBits>(max_context);
    const std::uint64_t hp = std::uint64_t(h) * std::uint64_t(max_context) + std::uint64_t(pos);
    const std::uint64_t in = std::uint64_t(t) * 512ull + std::uint64_t(h) * 256ull;
    float kr[8];
    float vr[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        kr[r] = bf16_to_f32(k_in[in + std::size_t(d)]);
        vr[r] = bf16_to_f32(v_in[in + std::size_t(d)]);
    }
    dense_fwht256(kr, lane);
    dense_fwht256(vr, lane);
    dense_rot_store<KBits>(k_cache, hp, k_data_bytes, kr, lane);
    dense_rot_store<VBits>(v_cache, hp, v_data_bytes, vr, lane);
    trace_slot_end(trace_slot, trace_block_end);
}

template <int KBits, int VBits>
__launch_bounds__(256) __global__ void attention_forward_rot_kernel(
    const std::uint16_t* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int start_position, int max_context,
    std::uint16_t* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][256];
    const int token = static_cast<int>(blockIdx.x);
    const int qhead = static_cast<int>(blockIdx.y);
    const int kvhead = qhead >> 2;
    const int last_pos = start_position + token;
    if (last_pos >= max_context) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t qbase =
        std::uint64_t(token) * 2048ull + std::uint64_t(qhead) * 256ull;
    float qreg[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) qreg[r] = bf16_to_f32(q[qbase + std::size_t(lane + 32 * r)]);
    dense_fwht256(qreg, lane);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY;
    float l = 0.0f;
    const std::size_t k_data_bytes = dense_rot_data_bytes<KBits>(max_context);
    const std::size_t v_data_bytes = dense_rot_data_bytes<VBits>(max_context);
    const auto* kscales_base = k_cache + k_data_bytes;
    const auto* vscales_base = v_cache + v_data_bytes;
    constexpr int k_data_head = dense_rot_data_head<KBits>();
    constexpr int v_data_head = dense_rot_data_head<VBits>();
    constexpr int k_scale_head = KBits == 4 ? 16 : 32;
    constexpr int v_scale_head = VBits == 4 ? 16 : 32;
    for (int pos = warp; pos <= last_pos; pos += 8) {
        const std::uint64_t hp =
            std::uint64_t(kvhead) * std::uint64_t(max_context) + std::uint64_t(pos);
        const std::uint8_t* kdata = k_cache + hp * std::size_t(k_data_head);
        const std::uint8_t* kscale = kscales_base + hp * std::size_t(k_scale_head);
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r)
            dot = fmaf(qreg[r], dense_rot_value<KBits>(kdata, kscale, r, lane), dot);
        dot = warp_sum_32(dot) * 0.0625f;
        const float new_m = fmaxf(m, dot);
        const float a = (m == -INFINITY) ? 0.0f : expf(m - new_m);
        const float b = expf(dot - new_m);
        l = l * a + b;
        const std::uint8_t* vdata = v_cache + hp * std::size_t(v_data_head);
        const std::uint8_t* vscale = vscales_base + hp * std::size_t(v_scale_head);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float v = dense_rot_value<VBits>(vdata, vscale, r, lane);
            acc[r] = fmaf(acc[r], a, b * v);
        }
        m = new_m;
    }
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) sm_acc[warp][lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    float gm = -INFINITY;
    float gl = 0.0f;
    float gout[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float mw = sm_m[w];
        const float lw = sm_l[w];
        if (lw == 0.0f) continue;
        const float nm = fmaxf(gm, mw);
        const float ga = (gm == -INFINITY) ? 0.0f : expf(gm - nm);
        const float gb = expf(mw - nm);
        gl = gl * ga + lw * gb;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            gout[r] = fmaf(gout[r], ga, sm_acc[w][d] * gb);
        }
        gm = nm;
    }
    const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
    dense_fwht256(gout, lane);
    const std::uint64_t obase =
        std::uint64_t(token) * 2048ull + std::uint64_t(qhead) * 256ull;
#pragma unroll
    for (int r = 0; r < 8; ++r)
        out[obase + std::size_t(lane + 32 * r)] = f32_to_bf16_rne(gout[r] * inv);
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// Elementwise gate / SwiGLU / argmax helpers.
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void sigmoid_mul_gate_kernel(
    const std::uint16_t* __restrict__ qg, const std::uint16_t* __restrict__ attn, int tokens,
    std::uint16_t* __restrict__ out, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int e = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = tokens * 2048;
    if (e >= total) return;
    const int t = e >> 11;
    const int idx = e & 2047;
    const int head = idx >> 8;
    const int d = idx & 255;
    const float gate = bf16_to_f32(
        qg[static_cast<std::uint64_t>(t) * 4096 + static_cast<std::uint64_t>(head) * 512 + 256 + d]);
    const float a = bf16_to_f32(attn[static_cast<std::uint64_t>(e)]);
    out[e] = f32_to_bf16_rne(a * sigmoid_f32(gate));
    trace_slot_end(trace_slot, trace_block_end);
}

__launch_bounds__(256) __global__ void swiglu_f32_to_bf16_kernel(
    const float* __restrict__ gate, const float* __restrict__ up, int elements,
    std::uint16_t* __restrict__ out, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int e = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (e >= elements) return;
    out[e] = f32_to_bf16_rne(silu_f32(gate[e]) * up[e]);
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// Fused rotation producers: normalized FWHT output written as FP32 (for exact fallback)
// plus A16-fast scaled FP16 slices / inverse scales, or A8 int8 codes / FP32 scales /
// exact int32 sums, with one block per token so token fallback flags need no atomics.
// After warp_fwht512_normalized, fixed r holds one contiguous 32-value slice across lanes.
// ---------------------------------------------------------------------------
// Multi-warp fused rotation producer: warp 0 performs the 512-point FWHT once into LDS
// scratch and publishes FP32; four warps then quantize the 16 slices in parallel (4 each).
__launch_bounds__(256) __global__ void rotate_bf16_fused_a16fast_kernel(
    const std::uint16_t* __restrict__ in, const float* __restrict__ signs, int tokens, int width,
    float* __restrict__ out_f32, std::uint16_t* __restrict__ out_half,
    float* __restrict__ inv_scale, std::int32_t* __restrict__ token_flags,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float scratch[512];
    __shared__ int warp_bad[8];
    const int blk = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    const int blocks = width / 512;
    if (token >= tokens || blk >= blocks) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slices = width / 32;
    const std::uint64_t token_base = static_cast<std::uint64_t>(token) * width;
    const std::uint64_t blk_base = token_base + static_cast<std::uint64_t>(blk) * 512;
    if (warp == 0) {
        float v[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int idx = lane + 32 * r;
            v[r] = bf16_to_f32(in[blk_base + idx]) * signs[blk * 512 + idx];
        }
        warp_fwht512_normalized(v, lane);
        float* out_p = out_f32 + blk_base + lane;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int local = lane + 32 * r;
            scratch[local] = v[r];
            out_p[r * 32] = v[r];
        }
    }
    __syncthreads();
    std::uint16_t* half_p = out_half + blk_base + lane;
    float* srow = inv_scale + static_cast<std::uint64_t>(token) * slices + blk * 16;
    bool bad_any = false;
    // Warp w handles slices w, w+4, w+8, w+12; each slice is one contiguous 32-element group.
    for (int r = warp; r < 16; r += 8) {
        const int local = r * 32 + lane;
        const float x = scratch[local];
        const std::uint32_t bits = __float_as_uint(x);
        const std::uint32_t exp_bits = bits & 0x7f800000u;
        bool bad = (exp_bits == 0x7f800000u) ||
                   (exp_bits == 0u && (bits & 0x007fffffu) != 0u);
        float amax = fabsf(x);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        float inv = 1.0f;
        std::uint16_t hbits = 0;
        if (amax != 0.0f && !bad) {
            const int e = static_cast<int>((__float_as_uint(amax) >> 23) & 0xffu);
            const int p = 141 - e;
            if (p < -100 || p > 100 || e <= 0 || e >= 255) {
                bad = true;
            } else {
                const float scale = __uint_as_float(static_cast<std::uint32_t>(127 + p) << 23);
                inv = __uint_as_float(static_cast<std::uint32_t>(127 - p) << 23);
                const float sv = x * scale;
                if (x != 0.0f && fabsf(sv) < 6.103515625e-5f) bad = true;
                if (!isfinite(sv)) bad = true;
                if (!bad) {
                    const __half h = __float2half_rn(sv);
                    hbits = *reinterpret_cast<const std::uint16_t*>(&h);
                }
            }
        }
        if (bad) {
            bad_any = true;
            inv = 1.0f;
            hbits = 0;
        }
        half_p[r * 32] = hbits;
        if (lane == 0) srow[r] = inv;
    }
    int any = bad_any ? 1 : 0;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) any |= __shfl_xor(any, off, 32);
    if (lane == 0) warp_bad[warp] = any;
    __syncthreads();
    if (tid == 0) token_flags[token * blocks + blk] = warp_bad[0] | warp_bad[1] | warp_bad[2] | warp_bad[3] | warp_bad[4] | warp_bad[5] | warp_bad[6] | warp_bad[7];
    trace_slot_end(trace_slot, trace_block_end);
}

__launch_bounds__(256) __global__ void rotate_bf16_fused_a8_kernel(
    const std::uint16_t* __restrict__ in, const float* __restrict__ signs, int tokens, int width,
    float* __restrict__ out_f32, std::int8_t* __restrict__ out_i8, float* __restrict__ scales,
    std::int32_t* __restrict__ sums, std::int32_t* __restrict__ token_flags,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float scratch[512];
    __shared__ int warp_bad[8];
    const int blk = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    const int blocks = width / 512;
    if (token >= tokens || blk >= blocks) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slices = width / 32;
    const std::uint64_t token_base = static_cast<std::uint64_t>(token) * width;
    const std::uint64_t blk_base = token_base + static_cast<std::uint64_t>(blk) * 512;
    if (warp == 0) {
        float v[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int idx = lane + 32 * r;
            v[r] = bf16_to_f32(in[blk_base + idx]) * signs[blk * 512 + idx];
        }
        warp_fwht512_normalized(v, lane);
        float* out_p = out_f32 + blk_base + lane;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int local = lane + 32 * r;
            scratch[local] = v[r];
            out_p[r * 32] = v[r];
        }
    }
    __syncthreads();
    std::int8_t* code_p = out_i8 + blk_base + lane;
    float* srow = scales + static_cast<std::uint64_t>(token) * slices + blk * 16;
    std::int32_t* urow = sums + static_cast<std::uint64_t>(token) * slices + blk * 16;
    bool bad_any = false;
    for (int r = warp; r < 16; r += 8) {
        const int local = r * 32 + lane;
        const float x = scratch[local];
        const std::uint32_t bits = __float_as_uint(x);
        bool bad = ((bits & 0x7f800000u) == 0x7f800000u) ||
                   ((bits & 0x7f800000u) == 0u && (bits & 0x007fffffu) != 0u);
        float amax = fabsf(x);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        float scale = 0.0f;
        int qcode = 0;
        if (!bad && amax != 0.0f) {
            scale = amax * (1.0f / 127.0f);
            if (!(scale > 0.0f) || !isfinite(scale)) {
                bad = true;
            } else {
                int qi = __float2int_rn(x / scale);
                qi = max(-127, min(127, qi));
                qcode = qi;
            }
        }
        if (bad) {
            bad_any = true;
            scale = 0.0f;
            qcode = 0;
        }
        code_p[r * 32] = static_cast<std::int8_t>(qcode);
        int qsum = qcode;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor(qsum, off, 32);
        if (lane == 0) {
            srow[r] = scale;
            urow[r] = qsum;
        }
    }
    int any = bad_any ? 1 : 0;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) any |= __shfl_xor(any, off, 32);
    if (lane == 0) warp_bad[warp] = any;
    __syncthreads();
    if (tid == 0) token_flags[token * blocks + blk] = warp_bad[0] | warp_bad[1] | warp_bad[2] | warp_bad[3] | warp_bad[4] | warp_bad[5] | warp_bad[6] | warp_bad[7];
    trace_slot_end(trace_slot, trace_block_end);
}

// Single-token GDN recurrence with 8 warps per block sharing one head's staged q/k/v/alpha/beta.
// Each warp owns one dv state row in registers; grid = 16 heads * 16 blocks * 8 dv rows.
__launch_bounds__(256) __global__ void gdn_recurrent_decode_alpha_kernel(
    const float* __restrict__ qn, const float* __restrict__ kn,
    const std::uint16_t* __restrict__ v_bf16, const float* __restrict__ alpha_f32,
    const float* __restrict__ beta_f32, float* __restrict__ state, std::uint16_t* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float q_s[128];
    __shared__ float k_s[128];
    __shared__ float v_s[8];
    __shared__ float alpha_s;
    __shared__ float beta_s;
    const int blk = static_cast<int>(blockIdx.x);
    const int head = blk >> 4;
    const int dv_base = (blk & 15) * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < 128) {
        q_s[tid] = qn[head * 128 + tid];
        k_s[tid] = kn[head * 128 + tid];
    }
    if (tid < 8) v_s[tid] = bf16_to_f32(v_bf16[head * 128 + dv_base + tid]);
    if (tid == 0) {
        alpha_s = alpha_f32[head];
        beta_s = beta_f32[head];
    }
    __syncthreads();
    const int dv = dv_base + warp;
    float* srow = state + (static_cast<std::uint64_t>(head) * 128 + dv) * 128;
    float s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) s[r] = srow[lane + 32 * r];
    float pred = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) pred = fmaf(s[r], k_s[lane + 32 * r], pred);
    pred = warp_sum_32(pred);
    const float alpha = alpha_s;
    const float b = beta_s;
    const float v = v_s[warp];
    const float delta = b * (v - alpha * pred);
    float out_acc = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int c = lane + 32 * r;
        const float sv = fmaf(alpha, s[r], delta * k_s[c]);
        s[r] = sv;
        out_acc = fmaf(sv, q_s[c], out_acc);
    }
    out_acc = warp_sum_32(out_acc);
#pragma unroll
    for (int r = 0; r < 4; ++r) srow[lane + 32 * r] = s[r];
    if (lane == 0)
        out[head * 128 + dv] = f32_to_bf16_rne(out_acc * kGdnScale);
    trace_slot_end(trace_slot, trace_block_end);
}

// Fused GDN recurrence over a chunk: one warp owns one (head, dv) state row, keeps the
// row in registers across all T tokens, and writes state once. Preserves the exact
// pred/update FMA and warp_sum_32 order of the two-kernel single-token reference.
template <bool GIsAlpha>
__launch_bounds__(32) __global__ void gdn_recurrent_chunk_kernel(
    const float* __restrict__ qn, const float* __restrict__ kn,
    const std::uint16_t* __restrict__ v_bf16, const float* __restrict__ g,
    const float* __restrict__ beta, float* __restrict__ state, int tokens,
    std::uint16_t* __restrict__ out, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    const int head = static_cast<int>(blockIdx.x) >> 7;
    const int dv = static_cast<int>(blockIdx.x) & 127;
    const int lane = static_cast<int>(threadIdx.x);
    float* srow = state + (static_cast<std::uint64_t>(head) * 128 + dv) * 128;
    float s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) s[r] = srow[lane + 32 * r];
    for (int t = 0; t < tokens; ++t) {
        const std::uint64_t feature_base =
            static_cast<std::uint64_t>(t) * 2048 + static_cast<std::uint64_t>(head) * 128;
        const float* kvec = kn + feature_base;
        const float* qvec = qn + feature_base;
        float pred = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) pred = fmaf(s[r], kvec[lane + 32 * r], pred);
        pred = warp_sum_32(pred);
        const float gval = g[static_cast<std::uint64_t>(t) * 16 + head];
        const float alpha = GIsAlpha ? gval : expf(gval);
        const float b = beta[static_cast<std::uint64_t>(t) * 16 + head];
        const float v = bf16_to_f32(v_bf16[feature_base + dv]);
        const float delta = b * (v - alpha * pred);
        float out_acc = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int c = lane + 32 * r;
            const float sv = fmaf(alpha, s[r], delta * kvec[c]);
            s[r] = sv;
            out_acc = fmaf(sv, qvec[c], out_acc);
        }
        out_acc = warp_sum_32(out_acc);
        if (lane == 0)
            out[feature_base + dv] = f32_to_bf16_rne(out_acc * kGdnScale);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) srow[lane + 32 * r] = s[r];
    trace_slot_end(trace_slot, trace_block_end);
}

// Parallel GDN RMSNorm + control projections: grid tokens*32, one block per control row.
// Each block recomputes RMSNorm (identical warp/block reduction to rmsnorm_bf16_f32_gain,
// so hidden BF16 matches the serial kernel bit-for-bit); row 0 writes the hidden BF16
// workspace, every row writes its g or beta output. This spreads the 256 KiB alpha/beta
// weights across 32 blocks per token instead of serializing all 32 rows in one block.
template <bool OutputAlpha>
__launch_bounds__(256) __global__ void gdn_norm_control_parallel_kernel(
    const std::uint16_t* __restrict__ residual, const float* __restrict__ gain, float eps,
    const float* __restrict__ alpha_w, const float* __restrict__ beta_w,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_bias,
    std::uint16_t* __restrict__ hidden, float* __restrict__ g_out,
    float* __restrict__ beta_out, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float warp_sums[8];
    __shared__ float warp_ctrl[8];
    const int blk = static_cast<int>(blockIdx.x);
    const int token = blk >> 5;
    const int row = blk & 31;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = static_cast<std::uint64_t>(token) * 2048;
    float xv[8], gv[8];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        xv[i] = bf16_to_f32(residual[base + tid * 8 + i]);
        gv[i] = gain[tid * 8 + i];
        sum = fmaf(xv[i], xv[i], sum);
    }
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float s = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(s);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] * (1.0f / 2048.0f) + eps);
    float nv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        nv[i] = xv[i] * inv * gv[i];
        if (row == 0) hidden[base + tid * 8 + i] = f32_to_bf16_rne(nv[i]);
    }
    const bool is_a = row < 16;
    const int h = is_a ? row : row - 16;
    const float* w = is_a ? alpha_w + static_cast<std::uint64_t>(h) * 2048
                          : beta_w + static_cast<std::uint64_t>(h) * 2048;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc = fmaf(nv[i], w[tid * 8 + i], acc);
    acc = warp_sum_32(acc);
    if (lane == 0) warp_ctrl[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        const float s = (lane < 8) ? warp_ctrl[lane] : 0.0f;
        const float total = warp_sum_32(s);
        if (lane == 0) {
            if (is_a) {
                const float gval = ssm_a[h] * softplus_f32(total + dt_bias[h]);
                g_out[static_cast<std::uint64_t>(token) * 16 + h] =
                    OutputAlpha ? expf(gval) : gval;
            }
            else
                beta_out[static_cast<std::uint64_t>(token) * 16 + h] = sigmoid_f32(total);
        }
    }
    trace_slot_end(trace_slot, trace_block_end);
}

} // namespace

void embedding_gather_ptq(const void* table_ptq_dev, const std::int32_t* ids_dev, int tokens,
                          const float* signs_2048_dev, std::uint16_t* out_bf16,
                          hipStream_t stream) {
    if (!table_ptq_dev || !ids_dev || !signs_2048_dev || !out_bf16 || tokens <= 0)
        throw std::invalid_argument("embedding_gather_ptq: invalid operands");
    const int units = tokens * 4;
    const unsigned blocks = static_cast<unsigned>((units + 7) / 8);
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * (16ull * 28ull) + 2048ull * 4ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * 2048ull * 2ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "embedding_gather_kernel", blocks, 1, 1, 256, 1, 1, 0, rb, wb);
    embedding_gather_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(table_ptq_dev), ids_dev, tokens, signs_2048_dev, out_bf16,
        ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void rotate_bf16_to_fp32(const std::uint16_t* in_bf16, const float* signs_dev, int tokens,
                         int width, float* out_fp32, hipStream_t stream) {
    if (!in_bf16 || !signs_dev || !out_fp32 || tokens <= 0 ||
        (width != 2048 && width != 6144))
        throw std::invalid_argument("rotate_bf16_to_fp32: invalid operands");
    const int units = tokens * (width / 512);
    const unsigned blocks = static_cast<unsigned>((units + 7) / 8);
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * width * 2ull + width * 4ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * width * 4ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "rotate_bf16_to_fp32_kernel", blocks, 1, 1, 256, 1, 1, 0, rb, wb);
    rotate_bf16_to_fp32_kernel<<<blocks, 256, 0, stream>>>(in_bf16, signs_dev, tokens, width,
                                                           out_fp32, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void rmsnorm_bf16_f32_gain(const std::uint16_t* in_bf16, const float* gain_f32, float eps,
                           int tokens, int width, std::uint16_t* out_bf16, hipStream_t stream) {
    if (!in_bf16 || !gain_f32 || !out_bf16 || tokens <= 0 || width != 2048)
        throw std::invalid_argument("rmsnorm_bf16_f32_gain: width must be 2048");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 2048ull * 2ull + 2048ull * 4ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * 2048ull * 2ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "rmsnorm_bf16_f32_gain_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0, rb, wb);
    rmsnorm_bf16_f32_gain_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        in_bf16, gain_f32, eps, out_bf16, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void gdn_norm_control(const std::uint16_t* residual_bf16, const float* norm_gain_f32, float eps,
                      const float* alpha_weight_f32, const float* beta_weight_f32,
                      const float* ssm_a_f32, const float* dt_bias_f32, int tokens,
                      std::uint16_t* hidden_bf16, float* g_f32, float* beta_f32,
                      hipStream_t stream) {
    if (!residual_bf16 || !norm_gain_f32 || !alpha_weight_f32 || !beta_weight_f32 ||
        !ssm_a_f32 || !dt_bias_f32 || !hidden_bf16 || !g_f32 || !beta_f32 || tokens <= 0)
        throw std::invalid_argument("gdn_norm_control: invalid operands");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 2048ull * 2ull +
                             32ull * 2048ull * 4ull + 2048ull * 4ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * (2048ull * 2ull + 32ull * 4ull);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "gdn_norm_control_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0, rb, wb);
    gdn_norm_control_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        residual_bf16, norm_gain_f32, eps, alpha_weight_f32, beta_weight_f32, ssm_a_f32,
        dt_bias_f32, hidden_bf16, g_f32, beta_f32, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void gdn_conv_silu_split(const float* qkv_raw_f32, const float* conv_weight_f32,
                         std::uint16_t* conv_state_bf16, int tokens, std::uint16_t* q_bf16,
                         std::uint16_t* k_bf16, std::uint16_t* v_bf16, hipStream_t stream) {
    if (!qkv_raw_f32 || !conv_weight_f32 || !conv_state_bf16 || !q_bf16 || !k_bf16 || !v_bf16 ||
        tokens <= 0)
        throw std::invalid_argument("gdn_conv_silu_split: invalid operands");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 6144ull * 4ull +
                             6144ull * 4ull * 4ull + 6144ull * 3ull * 2ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * 6144ull * 2ull +
                             6144ull * 3ull * 2ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "gdn_conv_silu_split_kernel", 24, 1, 1, 256, 1, 1, 0, rb, wb);
    gdn_conv_silu_split_kernel<<<24, 256, 0, stream>>>(qkv_raw_f32, conv_weight_f32,
                                                      conv_state_bf16, tokens, q_bf16, k_bf16,
                                                      v_bf16, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void gdn_normalize_qk(const std::uint16_t* q_bf16, const std::uint16_t* k_bf16, int tokens,
                      float* qn_f32, float* kn_f32, hipStream_t stream) {
    if (!q_bf16 || !k_bf16 || !qn_f32 || !kn_f32 || tokens <= 0)
        throw std::invalid_argument("gdn_normalize_qk: invalid operands");
    const int units = tokens * 32;
    const unsigned blocks = static_cast<unsigned>((units + 7) / 8);
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 2048ull * 2ull * 2ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * 2048ull * 4ull * 2ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "gdn_normalize_qk_kernel", blocks, 1, 1, 256, 1, 1, 0, rb, wb);
    gdn_normalize_qk_kernel<<<blocks, 256, 0, stream>>>(q_bf16, k_bf16, tokens, qn_f32, kn_f32, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void gdn_recurrent_token(const float* qn_f32, const float* kn_f32,
                         const std::uint16_t* v_bf16, const float* g_f32, const float* beta_f32,
                         float* state_f32, float* pred_workspace_f32, int token_index,
                         std::uint16_t* out_bf16, hipStream_t stream) {
    if (!qn_f32 || !kn_f32 || !v_bf16 || !g_f32 || !beta_f32 || !state_f32 ||
        !pred_workspace_f32 || !out_bf16 || token_index < 0)
        throw std::invalid_argument("gdn_recurrent_token: invalid operands");
    const std::uint64_t st = 16ull * 128ull * 128ull * 4ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "gdn_recurrent_pred_kernel", 2048, 1, 1, 32, 1, 1, 0, st + 2048ull * 4ull, 2048ull * 4ull);
    gdn_recurrent_pred_kernel<<<2048, 32, 0, stream>>>(kn_f32, state_f32,
                                                       pred_workspace_f32, token_index, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "gdn_recurrent_update_kernel", 2048, 1, 1, 32, 1, 1, 0,
        st + 2ull * 2048ull * 4ull + 2048ull * 2ull + 32ull * 4ull + 2048ull * 4ull,
        st + 2048ull * 2ull);
    gdn_recurrent_update_kernel<<<2048, 32, 0, stream>>>(
        qn_f32, kn_f32, v_bf16, g_f32, beta_f32, state_f32, pred_workspace_f32, token_index,
        out_bf16, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void gdn_gated_norm_silu(const std::uint16_t* o_bf16, const std::uint16_t* z_bf16,
                         const float* ssm_norm_f32, float eps, int tokens,
                         std::uint16_t* out_bf16, hipStream_t stream) {
    if (!o_bf16 || !z_bf16 || !ssm_norm_f32 || !out_bf16 || tokens <= 0)
        throw std::invalid_argument("gdn_gated_norm_silu: invalid operands");
    const int units = tokens * 16;
    const unsigned blocks = static_cast<unsigned>((units + 7) / 8);
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 2048ull * 2ull * 2ull + 128ull * 4ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * 2048ull * 2ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "gdn_gated_norm_silu_kernel", blocks, 1, 1, 256, 1, 1, 0, rb, wb);
    gdn_gated_norm_silu_kernel<<<blocks, 256, 0, stream>>>(o_bf16, z_bf16, ssm_norm_f32, eps,
                                                           tokens, out_bf16, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void attention_norm_rope(const std::uint16_t* qg_bf16, const std::uint16_t* k_bf16,
                         const float* q_norm_f32, const float* k_norm_f32, float eps,
                         int tokens, int start_position, std::uint16_t* q_out_bf16,
                         std::uint16_t* k_out_bf16, hipStream_t stream) {
    if (!qg_bf16 || !k_bf16 || !q_norm_f32 || !k_norm_f32 || !q_out_bf16 || !k_out_bf16 ||
        tokens <= 0)
        throw std::invalid_argument("attention_norm_rope: invalid operands");
    const int units = tokens * 10;
    const unsigned blocks = static_cast<unsigned>((units + 7) / 8);
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * (4096ull + 512ull) * 2ull +
                             512ull * 4ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * (2048ull + 512ull) * 2ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "attention_norm_rope_kernel", blocks, 1, 1, 256, 1, 1, 0, rb, wb);
    attention_norm_rope_kernel<<<blocks, 256, 0, stream>>>(
        qg_bf16, k_bf16, q_norm_f32, k_norm_f32, eps, tokens, start_position, q_out_bf16,
        k_out_bf16, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void append_kv_default(const std::uint16_t* k_bf16, const std::uint16_t* v_bf16, int tokens,
                       int start_position, int max_context, std::uint16_t* k_cache_bf16,
                       std::uint16_t* v_cache_fp16, hipStream_t stream) {
    if (!k_bf16 || !v_bf16 || !k_cache_bf16 || !v_cache_fp16 || tokens <= 0 || max_context <= 0 ||
        start_position < 0 || start_position + tokens > max_context)
        throw std::invalid_argument("append_kv_default: invalid geometry");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 512ull * 2ull * 2ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * 512ull * 2ull * 2ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "append_kv_default_kernel", static_cast<unsigned>(tokens * 2), 1, 1, 256, 1, 1, 0, rb, wb);
    append_kv_default_kernel<<<static_cast<unsigned>(tokens * 2), 256, 0, stream>>>(
        k_bf16, v_bf16, tokens, start_position, max_context, k_cache_bf16, v_cache_fp16, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void attention_forward_default(const std::uint16_t* q_bf16, const std::uint16_t* k_cache_bf16,
                               const std::uint16_t* v_cache_fp16, int tokens, int start_position,
                               int max_context, std::uint16_t* out_bf16, hipStream_t stream) {
    if (!q_bf16 || !k_cache_bf16 || !v_cache_fp16 || !out_bf16 || tokens <= 0 ||
        max_context <= 0 || start_position < 0 || start_position + tokens > max_context)
        throw std::invalid_argument("attention_forward_default: invalid geometry");
    dim3 grid(static_cast<unsigned>(tokens), 8, 1);
    const std::uint64_t cache_read =
        static_cast<std::uint64_t>(8) * 1024ull * tokens *
        (static_cast<std::uint64_t>(start_position) + 1ull + static_cast<std::uint64_t>(tokens - 1) / 2ull);
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 2048ull * 2ull + cache_read;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * 2048ull * 2ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "attention_forward_default_kernel", grid.x, grid.y, grid.z, 256, 1, 1, 0, rb, wb);
    attention_forward_default_kernel<<<grid, 256, 0, stream>>>(
        q_bf16, k_cache_bf16, v_cache_fp16, start_position, max_context, out_bf16, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

std::size_t qwen35_kv_rot_bytes(int max_context, int bits) {
    if (max_context <= 0 ||
        !(bits == 4 || bits == 8 || bits == 16 || bits == 32 || bits == 48 || bits == 64 ||
          bits == 96 || bits == 128 || bits == 129))
        throw std::invalid_argument("qwen35_kv_rot_bytes: invalid geometry");
    if (bits == 128 || bits == 129) {
        const std::size_t rows = std::size_t(max_context);
        const std::size_t ng = (rows + 127u) / 128u;
        const std::size_t data = rows * 2u * 64u;
        const std::size_t ks = ng * 2u * 256u * 4u;
        const std::size_t vs = rows * 2u * 2u * 4u;
        const std::size_t sm = ks > vs ? ks : vs;
        const std::size_t scales_off = (data + 3u) & ~std::size_t(3u);
        const std::size_t tail_off = (scales_off + sm + 3u) & ~std::size_t(3u);
        std::size_t total = tail_off + std::size_t(128) * 2u * 256u * 2u;
        if (bits == 129) total += rows * 2u * (8u * 4u + 4u);
        return total;
    }
    if (bits == 64) {
        const std::size_t data =
            (std::size_t(2) * std::size_t(max_context) * 128u + 3u) & ~std::size_t(3u);
        const std::size_t he = std::size_t(2) * std::size_t(max_context);
        const std::size_t signs_off = (data + he * 16u + 3u) & ~std::size_t(3u);
        const std::size_t norms_off = (signs_off + he * 32u + 3u) & ~std::size_t(3u);
        return norms_off + he * 4u;
    }
    if (bits == 48) {
        const std::size_t data =
            (std::size_t(2) * std::size_t(max_context) * 128u + 3u) & ~std::size_t(3u);
        return data + std::size_t(2) * std::size_t(max_context) * 8u;
    }
    const bool nvfp4 = bits >= 16;
    const std::size_t block_bytes = (bits == 8) ? 256u : 128u;
    if (nvfp4) {
        const std::size_t data =
            (std::size_t(2) * std::size_t(max_context) * block_bytes + 3u) & ~std::size_t(3u);
        return data + std::size_t(2) * std::size_t(max_context) * 16u;
    }
    const std::size_t scale_bytes = (bits == 4) ? 2u : 4u;
    const std::size_t data =
        (std::size_t(2) * std::size_t(max_context) * block_bytes + 3u) & ~std::size_t(3u);
    return data + std::size_t(2) * std::size_t(max_context) * 8u * scale_bytes;
}

std::size_t qwen35_kv_rot4_bytes(int max_context) {
    return qwen35_kv_rot_bytes(max_context, 4);
}

void launch_append_kv_kvlinc(const std::uint16_t* k, const std::uint16_t* v, int tokens,
                             int pos, int rows, std::uint8_t* k_cache, std::uint8_t* v_cache,
                             hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>((tokens * 2 + 7) / 8);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "append_kv_kvlinc_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * 512ull * 4ull, std::uint64_t(tokens) * 512ull * 4ull);
    append_kv_kvlinc_kernel<<<blocks, 256, 0, stream>>>(
        k, v, tokens, pos, rows, k_cache, v_cache, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

template <bool Qjl>
void launch_finalize_kvlinc(std::uint8_t* k_cache, std::uint8_t* v_cache, int group,
                            int rows, hipStream_t stream) {
    {
        auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
            "kv_finalize_kvlinc_k_kernel", 1, 1, 1, 256, 1, 1, 0,
            std::uint64_t(128) * 2ull * 256ull * 2ull,
            std::uint64_t(128) * 2ull * 256ull * 2ull +
                (Qjl ? std::uint64_t(128) * 2ull * 36ull : 0ull));
        kv_finalize_kvlinc_k_kernel<Qjl><<<1, 256, 0, stream>>>(
            k_cache, group, rows, ts.slot, ts.block_end);
        ::rocminfer::engine::detail::trace_end_kernel();
        NINFER_HIP_CHECK(hipGetLastError());
    }
    {
        const unsigned blocks = static_cast<unsigned>((128 * 2 + 7) / 8);
        auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
            "kv_finalize_kvlinc_v_kernel", blocks, 1, 1, 256, 1, 1, 0,
            std::uint64_t(128) * 2ull * 256ull * 2ull,
            std::uint64_t(128) * 2ull * 256ull * 2ull);
        kv_finalize_kvlinc_v_kernel<<<blocks, 256, 0, stream>>>(
            v_cache, group, rows, ts.slot, ts.block_end);
        ::rocminfer::engine::detail::trace_end_kernel();
        NINFER_HIP_CHECK(hipGetLastError());
    }
}

template <bool Qjl>
void launch_attention_kvlinc(const std::uint16_t* q, const std::uint8_t* k_cache,
                             const std::uint8_t* v_cache, int tokens, int pos0, int rows,
                             std::uint16_t* out, hipStream_t stream) {
    dim3 grid(static_cast<unsigned>(tokens), 8, 1);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "attention_forward_kvlinc_kernel", grid.x, grid.y, grid.z, 256, 1, 1, 0,
        std::uint64_t(tokens) * 2048ull * 2ull, std::uint64_t(tokens) * 2048ull * 2ull);
    attention_forward_kvlinc_kernel<Qjl><<<grid, 256, 0, stream>>>(
        q, k_cache, v_cache, tokens, pos0, rows, out, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void append_kv_rot(int k_bits, int v_bits, const std::uint16_t* k_bf16,
                   const std::uint16_t* v_bf16, int tokens, int start_position,
                   int max_context, std::uint8_t* k_cache, std::uint8_t* v_cache,
                   hipStream_t stream, const std::uint16_t* q_bf16, int q_heads) {
    if (!k_bf16 || !v_bf16 || !k_cache || !v_cache || tokens <= 0 || max_context <= 0 ||
        start_position < 0 || start_position + tokens > max_context)
        throw std::invalid_argument("append_kv_rot: invalid geometry");
    if (k_bits == 128 || k_bits == 129 || v_bits == 128 || v_bits == 129) {
        const bool qjl = k_bits == 129;
        if (v_bits != 128 || !(k_bits == 128 || k_bits == 129))
            throw std::invalid_argument(
                "append_kv_rot: kvlinc supports (128,128) or (129/128 QJL)");
        int pos = start_position;
        int left = tokens;
        int src_tok = 0;
        while (left > 0) {
            const int slot = pos % kDenseKvLinCGroup;
            const int room = kDenseKvLinCGroup - slot;
            const int take = left < room ? left : room;
            launch_append_kv_kvlinc(k_bf16 + std::size_t(src_tok) * 512u,
                                    v_bf16 + std::size_t(src_tok) * 512u, take, pos,
                                    max_context, k_cache, v_cache, stream);
            pos += take;
            left -= take;
            src_tok += take;
            if (pos % kDenseKvLinCGroup == 0) {
                if (qjl)
                    launch_finalize_kvlinc<true>(k_cache, v_cache,
                                                 pos / kDenseKvLinCGroup - 1,
                                                 max_context, stream);
                else
                    launch_finalize_kvlinc<false>(k_cache, v_cache,
                                                  pos / kDenseKvLinCGroup - 1,
                                                  max_context, stream);
            }
        }
        return;
    }
    const unsigned blocks = static_cast<unsigned>((tokens * 2 + 7) / 8);
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 512ull * 2ull * 2ull;
    const auto k_bytes = [](int bits) {
        return std::uint64_t(bits == 8 ? 288
                                       : (bits == 48 ? 136 : (bits == 64 ? 180 : 144)));
    };
    const std::uint64_t wb =
        static_cast<std::uint64_t>(tokens) * 2ull * (k_bytes(k_bits) + k_bytes(v_bits));
    const bool qjl = k_bits == 64 || v_bits == 64;
    const bool saw = k_bits == 48 || v_bits == 48;
    const bool flag_qw = k_bits == 96 && v_bits == 16;
    const bool nvfp4 = k_bits >= 16 || v_bits >= 16;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        qjl ? "append_kv_nvfp4_qjl_kernel"
            : (saw ? "append_kv_saw_kernel"
                   : (flag_qw ? "append_kv_nvfp4_qw_kernel"
                              : (nvfp4 ? "append_kv_nvfp4_kernel" : "append_kv_rot_kernel"))),
        blocks, 1, 1, 256, 1, 1, 0, rb, wb);
    if (k_bits == 64 && v_bits == 16)
        append_kv_nvfp4_qjl_kernel<<<blocks, 256, 0, stream>>>(
            k_bf16, v_bf16, tokens, start_position, max_context, k_cache, v_cache, ts.slot,
            ts.block_end);
    else if (k_bits == 48 && v_bits == 48)
        append_kv_saw_kernel<<<blocks, 256, 0, stream>>>(
            k_bf16, v_bf16, tokens, start_position, max_context, k_cache, v_cache, ts.slot,
            ts.block_end);
    else if (k_bits == 16 && v_bits == 16)
        append_kv_nvfp4_kernel<0><<<blocks, 256, 0, stream>>>(
            k_bf16, v_bf16, tokens, start_position, max_context, k_cache, v_cache, q_bf16,
            q_heads, ts.slot, ts.block_end);
    else if (k_bits == 32 && v_bits == 16)
        append_kv_nvfp4_kernel<1><<<blocks, 256, 0, stream>>>(
            k_bf16, v_bf16, tokens, start_position, max_context, k_cache, v_cache, q_bf16,
            q_heads, ts.slot, ts.block_end);
    else if (k_bits == 96 && v_bits == 16)
        append_kv_nvfp4_kernel<2><<<blocks, 256, 0, stream>>>(
            k_bf16, v_bf16, tokens, start_position, max_context, k_cache, v_cache, q_bf16,
            q_heads, ts.slot, ts.block_end);
    else if (k_bits == 8 && v_bits == 4)
        append_kv_rot_kernel<8, 4><<<blocks, 256, 0, stream>>>(
            k_bf16, v_bf16, tokens, start_position, max_context, k_cache, v_cache, ts.slot,
            ts.block_end);
    else if (k_bits == 4 && v_bits == 8)
        append_kv_rot_kernel<4, 8><<<blocks, 256, 0, stream>>>(
            k_bf16, v_bf16, tokens, start_position, max_context, k_cache, v_cache, ts.slot,
            ts.block_end);
    else if (k_bits == 8 && v_bits == 8)
        append_kv_rot_kernel<8, 8><<<blocks, 256, 0, stream>>>(
            k_bf16, v_bf16, tokens, start_position, max_context, k_cache, v_cache, ts.slot,
            ts.block_end);
    else if (k_bits == 4 && v_bits == 4)
        append_kv_rot_kernel<4, 4><<<blocks, 256, 0, stream>>>(
            k_bf16, v_bf16, tokens, start_position, max_context, k_cache, v_cache, ts.slot,
            ts.block_end);
    else
        throw std::invalid_argument("append_kv_rot: unsupported bit width");
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void append_kv_rot4(const std::uint16_t* k_bf16, const std::uint16_t* v_bf16, int tokens,
                    int start_position, int max_context, std::uint8_t* k_cache,
                    std::uint8_t* v_cache, hipStream_t stream) {
    append_kv_rot(4, 4, k_bf16, v_bf16, tokens, start_position, max_context, k_cache, v_cache,
                  stream);
}

void attention_forward_rot(int k_bits, int v_bits, const std::uint16_t* q_bf16,
                           const std::uint8_t* k_cache, const std::uint8_t* v_cache,
                           int tokens, int start_position, int max_context,
                           std::uint16_t* out_bf16, hipStream_t stream) {
    if (!q_bf16 || !k_cache || !v_cache || !out_bf16 || tokens <= 0 || max_context <= 0 ||
        start_position < 0 || start_position + tokens > max_context)
        throw std::invalid_argument("attention_forward_rot: invalid geometry");
    if (k_bits == 128 || k_bits == 129 || v_bits == 128 || v_bits == 129) {
        const bool qjl = k_bits == 129;
        if (v_bits != 128 || !(k_bits == 128 || k_bits == 129))
            throw std::invalid_argument(
                "attention_forward_rot: kvlinc supports (128,128) or (129/128 QJL)");
        if (qjl)
            launch_attention_kvlinc<true>(q_bf16, k_cache, v_cache, tokens, start_position,
                                          max_context, out_bf16, stream);
        else
            launch_attention_kvlinc<false>(q_bf16, k_cache, v_cache, tokens, start_position,
                                           max_context, out_bf16, stream);
        return;
    }
    dim3 grid(static_cast<unsigned>(tokens), 8, 1);
    const std::uint64_t cache_read =
        static_cast<std::uint64_t>(8) * 288ull * tokens *
        (static_cast<std::uint64_t>(start_position) + 1ull +
         static_cast<std::uint64_t>(tokens - 1) / 2ull);
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 2048ull * 2ull + cache_read;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * 2048ull * 2ull;
    const bool qjl = k_bits == 64 || v_bits == 64;
    const bool saw = k_bits == 48 || v_bits == 48;
    const bool flag_qw = k_bits == 96 && v_bits == 16;
    const bool nvfp4 = k_bits >= 16 || v_bits >= 16;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        qjl ? "attention_forward_nvfp4_qjl_kernel"
            : (saw ? "attention_forward_saw_kernel"
                   : (flag_qw ? "attention_forward_nvfp4_qw_kernel"
                              : (nvfp4 ? "attention_forward_nvfp4_kernel"
                                       : "attention_forward_rot_kernel"))),
        grid.x, grid.y, grid.z, 256, 1, 1, 0, rb, wb);
    if (k_bits == 64 && v_bits == 16)
        attention_forward_nvfp4_qjl_kernel<<<grid, 256, 0, stream>>>(
            q_bf16, k_cache, v_cache, start_position, max_context, out_bf16, ts.slot,
            ts.block_end);
    else if (k_bits == 48 && v_bits == 48)
        attention_forward_saw_kernel<<<grid, 256, 0, stream>>>(
            q_bf16, k_cache, v_cache, start_position, max_context, out_bf16, ts.slot,
            ts.block_end);
    else if (k_bits == 16 && v_bits == 16)
        attention_forward_nvfp4_kernel<false><<<grid, 256, 0, stream>>>(
            q_bf16, k_cache, v_cache, start_position, max_context, out_bf16, ts.slot,
            ts.block_end);
    else if (v_bits == 16 && (k_bits == 32 || k_bits == 96))
        attention_forward_nvfp4_kernel<true><<<grid, 256, 0, stream>>>(
            q_bf16, k_cache, v_cache, start_position, max_context, out_bf16, ts.slot,
            ts.block_end);
    else if (k_bits == 8 && v_bits == 4)
        attention_forward_rot_kernel<8, 4><<<grid, 256, 0, stream>>>(
            q_bf16, k_cache, v_cache, start_position, max_context, out_bf16, ts.slot,
            ts.block_end);
    else if (k_bits == 4 && v_bits == 8)
        attention_forward_rot_kernel<4, 8><<<grid, 256, 0, stream>>>(
            q_bf16, k_cache, v_cache, start_position, max_context, out_bf16, ts.slot,
            ts.block_end);
    else if (k_bits == 8 && v_bits == 8)
        attention_forward_rot_kernel<8, 8><<<grid, 256, 0, stream>>>(
            q_bf16, k_cache, v_cache, start_position, max_context, out_bf16, ts.slot,
            ts.block_end);
    else if (k_bits == 4 && v_bits == 4)
        attention_forward_rot_kernel<4, 4><<<grid, 256, 0, stream>>>(
            q_bf16, k_cache, v_cache, start_position, max_context, out_bf16, ts.slot,
            ts.block_end);
    else
        throw std::invalid_argument("attention_forward_rot: unsupported bit width");
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void attention_forward_rot4(const std::uint16_t* q_bf16, const std::uint8_t* k_cache,
                            const std::uint8_t* v_cache, int tokens, int start_position,
                            int max_context, std::uint16_t* out_bf16, hipStream_t stream) {
    attention_forward_rot(4, 4, q_bf16, k_cache, v_cache, tokens, start_position, max_context,
                          out_bf16, stream);
}

void sigmoid_mul_gate(const std::uint16_t* qg_bf16, const std::uint16_t* attn_bf16, int tokens,
                      std::uint16_t* out_bf16, hipStream_t stream) {
    if (!qg_bf16 || !attn_bf16 || !out_bf16 || tokens <= 0)
        throw std::invalid_argument("sigmoid_mul_gate: invalid operands");
    const int elements = tokens * 2048;
    const unsigned blocks = static_cast<unsigned>((elements + 255) / 256);
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 2ull * 2048ull * 2ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * 2048ull * 2ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "sigmoid_mul_gate_kernel", blocks, 1, 1, 256, 1, 1, 0, rb, wb);
    sigmoid_mul_gate_kernel<<<blocks, 256, 0, stream>>>(qg_bf16, attn_bf16, tokens, out_bf16, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void swiglu_f32_to_bf16(const float* gate_f32, const float* up_f32, int tokens, int width,
                        std::uint16_t* out_bf16, hipStream_t stream) {
    if (!gate_f32 || !up_f32 || !out_bf16 || tokens <= 0 || width <= 0)
        throw std::invalid_argument("swiglu_f32_to_bf16: invalid operands");
    const int elements = tokens * width;
    const unsigned blocks = static_cast<unsigned>((elements + 255) / 256);
    const std::uint64_t rb = static_cast<std::uint64_t>(elements) * 8ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(elements) * 2ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "swiglu_f32_to_bf16_kernel", blocks, 1, 1, 256, 1, 1, 0, rb, wb);
    swiglu_f32_to_bf16_kernel<<<blocks, 256, 0, stream>>>(gate_f32, up_f32, elements, out_bf16, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}


void rotate_bf16_to_fp32_a16fast(const std::uint16_t* in_bf16, const float* signs_dev, int tokens,
                                 int width, float* out_fp32, std::uint16_t* out_half,
                                 float* inv_scale, std::int32_t* token_flags,
                                 hipStream_t stream) {
    if (!in_bf16 || !signs_dev || !out_fp32 || !out_half || !inv_scale || !token_flags ||
        tokens <= 0 || (width != 2048 && width != 6144))
        throw std::invalid_argument("rotate_bf16_to_fp32_a16fast: invalid operands");
    const unsigned blocks = static_cast<unsigned>(width / 512);
    dim3 grid(blocks, static_cast<unsigned>(tokens), 1);
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * width * 2ull + width * 4ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) *
                             (static_cast<std::uint64_t>(width) * 6ull + (width / 32) * 4ull);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "rotate_bf16_fused_a16fast_kernel", grid.x, grid.y, grid.z, 256, 1, 1, 0, rb, wb);
    rotate_bf16_fused_a16fast_kernel<<<grid, 256, 0, stream>>>(
        in_bf16, signs_dev, tokens, width, out_fp32, out_half, inv_scale, token_flags, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void rotate_bf16_to_fp32_a8(const std::uint16_t* in_bf16, const float* signs_dev, int tokens,
                            int width, float* out_fp32, std::int8_t* out_i8, float* scales,
                            std::int32_t* sums, std::int32_t* token_flags,
                            hipStream_t stream) {
    if (!in_bf16 || !signs_dev || !out_fp32 || !out_i8 || !scales || !sums || !token_flags ||
        tokens <= 0 || (width != 2048 && width != 6144))
        throw std::invalid_argument("rotate_bf16_to_fp32_a8: invalid operands");
    const unsigned blocks = static_cast<unsigned>(width / 512);
    dim3 grid(blocks, static_cast<unsigned>(tokens), 1);
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * width * 2ull + width * 4ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) *
                             (static_cast<std::uint64_t>(width) * 5ull + (width / 32) * 8ull);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "rotate_bf16_fused_a8_kernel", grid.x, grid.y, grid.z, 256, 1, 1, 0, rb, wb);
    rotate_bf16_fused_a8_kernel<<<grid, 256, 0, stream>>>(
        in_bf16, signs_dev, tokens, width, out_fp32, out_i8, scales, sums, token_flags, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}


void gdn_recurrent_chunk(const float* qn_f32, const float* kn_f32,
                         const std::uint16_t* v_bf16, const float* g_f32, const float* beta_f32,
                         float* state_f32, int tokens, std::uint16_t* out_bf16,
                         hipStream_t stream) {
    if (!qn_f32 || !kn_f32 || !v_bf16 || !g_f32 || !beta_f32 || !state_f32 || !out_bf16 ||
        tokens <= 0)
        throw std::invalid_argument("gdn_recurrent_chunk: invalid operands");
    const std::uint64_t st = 16ull * 128ull * 128ull * 4ull;
    const std::uint64_t rb = st + static_cast<std::uint64_t>(tokens) *
                                       (2ull * 2048ull * 4ull + 2048ull * 2ull + 32ull * 4ull);
    const std::uint64_t wb = st + static_cast<std::uint64_t>(tokens) * 2048ull * 2ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "gdn_recurrent_chunk_kernel", 2048, 1, 1, 32, 1, 1, 0, rb, wb);
    gdn_recurrent_chunk_kernel<false><<<2048, 32, 0, stream>>>(
        qn_f32, kn_f32, v_bf16, g_f32, beta_f32, state_f32, tokens, out_bf16, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void gdn_recurrent_chunk_alpha(const float* qn_f32, const float* kn_f32,
                               const std::uint16_t* v_bf16, const float* alpha_f32,
                               const float* beta_f32, float* state_f32, int tokens,
                               std::uint16_t* out_bf16, hipStream_t stream) {
    if (!qn_f32 || !kn_f32 || !v_bf16 || !alpha_f32 || !beta_f32 || !state_f32 || !out_bf16 ||
        tokens <= 0)
        throw std::invalid_argument("gdn_recurrent_chunk_alpha: invalid operands");
    const std::uint64_t st = 16ull * 128ull * 128ull * 4ull;
    const std::uint64_t rb = st + static_cast<std::uint64_t>(tokens) *
                                       (2ull * 2048ull * 4ull + 2048ull * 2ull + 32ull * 4ull);
    const std::uint64_t wb = st + static_cast<std::uint64_t>(tokens) * 2048ull * 2ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "gdn_recurrent_chunk_alpha_kernel", 2048, 1, 1, 32, 1, 1, 0, rb, wb);
    gdn_recurrent_chunk_kernel<true><<<2048, 32, 0, stream>>>(
        qn_f32, kn_f32, v_bf16, alpha_f32, beta_f32, state_f32, tokens, out_bf16, ts.slot,
        ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}


void gdn_norm_control_parallel(const std::uint16_t* residual_bf16, const float* norm_gain_f32,
                               float eps, const float* alpha_weight_f32,
                               const float* beta_weight_f32, const float* ssm_a_f32,
                               const float* dt_bias_f32, int tokens,
                               std::uint16_t* hidden_bf16, float* g_f32, float* beta_f32,
                               hipStream_t stream) {
    if (!residual_bf16 || !norm_gain_f32 || !alpha_weight_f32 || !beta_weight_f32 ||
        !ssm_a_f32 || !dt_bias_f32 || !hidden_bf16 || !g_f32 || !beta_f32 || tokens <= 0)
        throw std::invalid_argument("gdn_norm_control_parallel: invalid operands");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) *
                             (2048ull * 2ull + 2048ull * 4ull + 32ull * 2048ull * 4ull);
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * (2048ull * 2ull + 32ull * 4ull);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "gdn_norm_control_parallel_kernel", static_cast<unsigned>(tokens * 32), 1, 1, 256, 1, 1, 0,
        rb, wb);
    gdn_norm_control_parallel_kernel<false><<<static_cast<unsigned>(tokens * 32), 256, 0, stream>>>(
        residual_bf16, norm_gain_f32, eps, alpha_weight_f32, beta_weight_f32, ssm_a_f32,
        dt_bias_f32, hidden_bf16, g_f32, beta_f32, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void gdn_recurrent_decode_alpha(const float* qn_f32, const float* kn_f32,
                                const std::uint16_t* v_bf16, const float* alpha_f32,
                                const float* beta_f32, float* state_f32,
                                std::uint16_t* out_bf16, hipStream_t stream) {
    if (!qn_f32 || !kn_f32 || !v_bf16 || !alpha_f32 || !beta_f32 || !state_f32 || !out_bf16)
        throw std::invalid_argument("gdn_recurrent_decode_alpha: invalid operands");
    const std::uint64_t st = 16ull * 128ull * 128ull * 4ull;
    const std::uint64_t rb = st + 2ull * 2048ull * 4ull + 2048ull * 2ull + 32ull * 4ull;
    const std::uint64_t wb = st + 2048ull * 2ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "gdn_recurrent_decode_alpha_kernel", 256, 1, 1, 256, 1, 1, 0, rb, wb);
    gdn_recurrent_decode_alpha_kernel<<<256, 256, 0, stream>>>(
        qn_f32, kn_f32, v_bf16, alpha_f32, beta_f32, state_f32, out_bf16, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void gdn_norm_control_parallel_alpha(const std::uint16_t* residual_bf16,
                                     const float* norm_gain_f32, float eps,
                                     const float* alpha_weight_f32, const float* beta_weight_f32,
                                     const float* ssm_a_f32, const float* dt_bias_f32, int tokens,
                                     std::uint16_t* hidden_bf16, float* alpha_f32,
                                     float* beta_f32, hipStream_t stream) {
    if (!residual_bf16 || !norm_gain_f32 || !alpha_weight_f32 || !beta_weight_f32 ||
        !ssm_a_f32 || !dt_bias_f32 || !hidden_bf16 || !alpha_f32 || !beta_f32 || tokens <= 0)
        throw std::invalid_argument("gdn_norm_control_parallel_alpha: invalid operands");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) *
                             (2048ull * 2ull + 2048ull * 4ull + 32ull * 2048ull * 4ull);
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * (2048ull * 2ull + 32ull * 4ull);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "gdn_norm_control_parallel_alpha_kernel", static_cast<unsigned>(tokens * 32), 1, 1, 256, 1,
        1, 0, rb, wb);
    gdn_norm_control_parallel_kernel<true>
        <<<static_cast<unsigned>(tokens * 32), 256, 0, stream>>>(
            residual_bf16, norm_gain_f32, eps, alpha_weight_f32, beta_weight_f32, ssm_a_f32,
            dt_bias_f32, hidden_bf16, alpha_f32, beta_f32, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}


} // namespace rocminfer::engine::ops
