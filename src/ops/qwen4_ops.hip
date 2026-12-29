// Qwen4Exp (Qwen4-35B-A3B / Qwen3.8-Flash-Next) native RDNA2 kernels.
#include "ops/qwen4_kernels.h"
#include "ops/device_math.cuh"
#include "ops/ggml_quant.cuh"
#include "kv/kivi_layout.cuh"
#include "core/hip_check.h"
#include "core/trace_device.cuh"
#include "core/trace_slot.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace rocminfer::ops::qwen4 {
namespace {
using namespace dev;

// Per-row device state pointers passed by value for batched decode (up to 32 rows per launch).
struct BatchStatePtrs32 {
    float* p[32];
};

__device__ __forceinline__ float block_sum(float v, float* warp_sums) {
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int nwarps = int(blockDim.x) >> 5;
    v = warp_sum_32(v);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = lane < nwarps ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(total);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    return warp_sums[0];
}

__launch_bounds__(256) __global__ void group_rmsnorm_kernel(
    const float* __restrict__ in, const float* __restrict__ weight, float eps, int tokens,
    int groups, int width, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int block = int(blockIdx.x);
    const int t = block / groups;
    const int g = block % groups;
    if (t >= tokens) return;
    const float* src = in + (std::uint64_t(t) * groups + g) * width;
    float* dst = out + (std::uint64_t(t) * groups + g) * width;
    const float* w = weight + std::size_t(g) * width;
    float sum = 0.0f;
    for (int d = int(threadIdx.x); d < width; d += 256) {
        const float v = src[d];
        sum = fmaf(v, v, sum);
    }
    sum = block_sum(sum, warp_sums);
    const float inv = rsqrtf(sum / float(width) + eps);
    for (int d = int(threadIdx.x); d < width; d += 256)
        dst[d] = src[d] * inv * w[d];
}

__launch_bounds__(256) __global__ void hc_lo_kernel(const float* __restrict__ down, int tokens,
                                                    int lowrank, int streams, float* __restrict__ lo,
                                                    TraceSlot* __restrict__ trace_slot,
                                                    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * lowrank;
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int t = int(i / lowrank);
    const int c = int(i % lowrank);
    const float v = down[std::size_t(t) * (lowrank + streams) + c] / float(streams);
    lo[i] = silu_f32(v);
}

__launch_bounds__(256) __global__ void hc_read_combine_kernel(
    const float* __restrict__ xn, const float* __restrict__ gate, const float* __restrict__ down,
    int tokens, int streams, int hidden, int lowrank, float* __restrict__ mixed,
    float* __restrict__ w_inj, bool has_inject, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const int tid = int(threadIdx.x);
    if (has_inject && tid < streams) {
        const float v = down[std::size_t(t) * (lowrank + streams) + lowrank + tid] / float(streams);
        w_inj[std::size_t(t) * streams + tid] = 2.0f * sigmoid_f32(v);
    }
    const float inv_s = 1.0f / float(streams);
    for (int d = tid; d < hidden; d += 256) {
        float sum = 0.0f;
        for (int c = 0; c < streams; ++c) {
            const std::uint64_t idx = (std::uint64_t(t) * streams + c) * hidden + d;
            sum += sigmoid_f32(gate[idx]) * xn[idx];
        }
        mixed[std::size_t(t) * hidden + d] = sum * inv_s;
    }
}

__launch_bounds__(256) __global__ void hc_post_kernel(float* __restrict__ h,
                                                      const float* __restrict__ y,
                                                      const float* __restrict__ w_inj,
                                                      int tokens, int streams, int hidden,
                                                      TraceSlot* __restrict__ trace_slot,
                                                      unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * streams * hidden;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int d = int(i % hidden);
        const int c = int((i / hidden) % streams);
        const int t = int(i / (std::int64_t(streams) * hidden));
        h[i] += y[std::size_t(t) * hidden + d] * w_inj[std::size_t(t) * streams + c];
    }
}

__launch_bounds__(256) __global__ void ple_gate_kernel(
    const float* __restrict__ k, const float* __restrict__ q, const float* __restrict__ value,
    int tokens, int streams, int hidden, float* __restrict__ g_out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int block = int(blockIdx.x);
    const int t = block / streams;
    const int c = block % streams;
    if (t >= tokens) return;
    const std::uint64_t row = (std::uint64_t(t) * streams + c) * hidden;
    float dot = 0.0f;
    for (int d = int(threadIdx.x); d < hidden; d += 256)
        dot = fmaf(k[row + d], q[row + d], dot);
    dot = block_sum(dot, warp_sums);
    const float s = dot / sqrtf(float(hidden));
    const float sr = s == 0.0f ? 0.0f
                               : copysignf(sqrtf(fmaxf(fabsf(s), 1.0e-6f)), s);
    const float g = sigmoid_f32(sr);
    for (int d = int(threadIdx.x); d < hidden; d += 256)
        g_out[row + d] = g * value[std::size_t(t) * hidden + d];
}

__launch_bounds__(256) __global__ void ple_conv_kernel(
    float* __restrict__ history, const float* __restrict__ n_new, const float* __restrict__ weight,
    int tokens, int channels, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= channels) return;
    float h[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = history[std::size_t(i) * channels + c];
    float w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = weight[std::size_t(c) * 4 + i];
    for (int t = 0; t < tokens; ++t) {
        const float x = n_new[std::size_t(t) * channels + c];
        const float conv = w[0] * h[0] + w[1] * h[3] + w[2] * h[6] + w[3] * x;
        out[std::size_t(t) * channels + c] = silu_f32(conv);
#pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = x;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) history[std::size_t(i) * channels + c] = h[i];
}

__launch_bounds__(256) __global__ void ple_conv_batch_kernel(
    BatchStatePtrs32 histories, const float* __restrict__ n_new,
    const float* __restrict__ weight, int rows, int channels, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int row = int(blockIdx.y);
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (row >= rows || c >= channels) return;
    float* history = histories.p[row];
    float h[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = history[std::size_t(i) * channels + c];
    float w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = weight[std::size_t(c) * 4 + i];
    const float x = n_new[std::size_t(row) * channels + c];
    const float conv = w[0] * h[0] + w[1] * h[3] + w[2] * h[6] + w[3] * x;
    out[std::size_t(row) * channels + c] = silu_f32(conv);
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
    h[8] = x;
#pragma unroll
    for (int i = 0; i < 9; ++i) history[std::size_t(i) * channels + c] = h[i];
}

__launch_bounds__(256) __global__ void ple_add_kernel(float* __restrict__ h,
                                                     const float* __restrict__ g,
                                                     const float* __restrict__ conv,
                                                     std::int64_t n,
                                                     TraceSlot* __restrict__ trace_slot,
                                                     unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < n;
         i += std::int64_t(gridDim.x) * 256)
        h[i] += g[i] + conv[i];
}

__launch_bounds__(256) __global__ void gdn_conv_silu_kernel(
    float* __restrict__ qkvz, const float* __restrict__ weight, float* __restrict__ state,
    int tokens, int channels, int stride, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= channels) return;
    float h0 = state[std::size_t(0) * channels + c];
    float h1 = state[std::size_t(1) * channels + c];
    float h2 = state[std::size_t(2) * channels + c];
    float w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = weight[std::size_t(c) * 4 + i];
    for (int t = 0; t < tokens; ++t) {
        const std::uint64_t idx = std::uint64_t(t) * stride + c;
        const float x = qkvz[idx];
        const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
        qkvz[idx] = silu_f32(conv);
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    state[std::size_t(0) * channels + c] = h0;
    state[std::size_t(1) * channels + c] = h1;
    state[std::size_t(2) * channels + c] = h2;
}

__launch_bounds__(32) __global__ void l2norm_heads_kernel(float* __restrict__ x, int tokens,
                                                          int heads, int head_dim,
                                                          int token_stride, int base_offset,
                                                          float scale, float eps,
                                                          TraceSlot* __restrict__ trace_slot,
                                                          unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int t = block / heads;
    const int h = block % heads;
    if (t >= tokens) return;
    const int lane = int(threadIdx.x);
    float* ptr = x + std::uint64_t(t) * token_stride + base_offset + std::size_t(h) * head_dim;
    float sum = 0.0f;
    for (int d = lane; d < head_dim; d += 32) sum = fmaf(ptr[d], ptr[d], sum);
    sum = warp_sum_32(sum);
    const float inv = scale / sqrtf(sum + eps);
    for (int d = lane; d < head_dim; d += 32) ptr[d] *= inv;
}

__launch_bounds__(256) __global__ void gdn_controls_kernel(
    const float* __restrict__ ba, const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a, int tokens, int heads, float* __restrict__ beta,
    float* __restrict__ g, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * heads;
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int t = int(i / heads);
    const int c = int(i % heads);
    const float b = sigmoid_f32(ba[std::size_t(t) * 2 * heads + c]);
    const float a = ba[std::size_t(t) * 2 * heads + heads + c] + dt_bias[c];
    beta[i] = b;
    g[i] = ssm_a[c] * softplus_f32(a);
}

__launch_bounds__(512) __global__ void gdn_recurrent_kernel(
    const float* __restrict__ qkvz, float* __restrict__ state, float* __restrict__ out,
    int tokens, int v_heads, int k_heads, int head_dim, int q_offset, int k_offset,
    int v_offset, int stride, const float* __restrict__ beta, const float* __restrict__ g,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float qsh[128];
    __shared__ float ksh[128];
    __shared__ float vsh[128];
    const int s = int(blockIdx.x);
    if (s >= v_heads) return;
    const int tid = int(threadIdx.x);
    const int d = tid >> 2;
    const int p = tid & 3;
    const int j0 = p * 32;
    const int kh = s % k_heads;
    // State layout [v_head][i = j & 31][tid = d * 4 + (j >> 5)]: every state load/store below
    // reads 512 contiguous floats (four coalesced 128-byte warp transactions) instead of
    // striding 512 bytes between lane groups in the old [v_head][d][j] layout.
    const std::size_t state_base = std::size_t(s) * head_dim * head_dim;
    float S[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] = state[state_base + std::size_t(i) * 512 + tid];
    for (int t = 0; t < tokens; ++t) {
        if (tid < head_dim) {
            const std::uint64_t base = std::uint64_t(t) * stride;
            qsh[tid] = qkvz[base + q_offset + std::size_t(kh) * head_dim + tid];
            ksh[tid] = qkvz[base + k_offset + std::size_t(kh) * head_dim + tid];
            vsh[tid] = qkvz[base + v_offset + std::size_t(s) * head_dim + tid];
        }
        __syncthreads();
        const float decay = expf(g[std::size_t(t) * v_heads + s]);
        const float b = beta[std::size_t(t) * v_heads + s];
#pragma unroll
        for (int i = 0; i < 32; ++i) S[i] *= decay;
        float pred = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) pred = fmaf(ksh[j0 + i], S[i], pred);
        pred += __shfl_xor(pred, 1, 32);
        pred += __shfl_xor(pred, 2, 32);
        const float delta = vsh[d] - pred;
#pragma unroll
        for (int i = 0; i < 32; ++i) S[i] = fmaf(b * ksh[j0 + i], delta, S[i]);
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) o = fmaf(qsh[j0 + i], S[i], o);
        o += __shfl_xor(o, 1, 32);
        o += __shfl_xor(o, 2, 32);
        if (p == 0)
            out[std::size_t(t) * v_heads * head_dim + std::size_t(s) * head_dim + d] = o;
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) state[state_base + std::size_t(i) * 512 + tid] = S[i];
}

// Fused GDN prep: one block per q/k/v head (128 threads). Conv+SiLU for all tokens with the
// per-channel conv state updated in registers, then warp 0 applies the per-head L2 norm in the
// same summation order as l2norm_heads_kernel. v heads skip normalization.
__launch_bounds__(128) __global__ void gdn_prep_kernel(
    float* __restrict__ qkvz, const float* __restrict__ weight, float* __restrict__ state,
    int tokens, int v_heads, int k_heads, int head_dim, int stride, float eps,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    extern __shared__ float sh[];
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int channels = 2 * k_heads * head_dim + v_heads * head_dim;
    int base = 0;
    int kind = 2; // 0 q, 1 k, 2 v
    if (blk < k_heads) {
        kind = 0;
        base = blk * head_dim;
    } else if (blk < 2 * k_heads) {
        kind = 1;
        base = k_heads * head_dim + (blk - k_heads) * head_dim;
    } else {
        kind = 2;
        base = 2 * k_heads * head_dim + (blk - 2 * k_heads) * head_dim;
    }
    if (tid < head_dim) {
        const int c = base + tid;
        float h0 = state[c];
        float h1 = state[std::size_t(channels) + c];
        float h2 = state[std::size_t(2) * channels + c];
        float w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = weight[std::size_t(c) * 4 + i];
        for (int t = 0; t < tokens; ++t) {
            const std::uint64_t idx = std::uint64_t(t) * stride + base + tid;
            const float x = qkvz[idx];
            const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
            h0 = h1;
            h1 = h2;
            h2 = x;
            const float v = silu_f32(conv);
            if (kind == 2) {
                qkvz[idx] = v;
            } else {
                sh[t * head_dim + tid] = v;
            }
        }
        state[c] = h0;
        state[std::size_t(channels) + c] = h1;
        state[std::size_t(2) * channels + c] = h2;
    }
    if (kind == 2) return;
    __syncthreads();
    const int warp = tid >> 5;
    if (warp != 0) return;
    const int lane = tid & 31;
    const float scale = (kind == 0) ? (1.0f / sqrtf(float(head_dim))) : 1.0f;
    for (int t = 0; t < tokens; ++t) {
        float sum = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            const float v = sh[t * head_dim + d];
            sum = fmaf(v, v, sum);
        }
        sum = warp_sum_32(sum);
        const float inv = scale / sqrtf(sum + eps);
        for (int d = lane; d < head_dim; d += 32) {
            const float v = sh[t * head_dim + d] * inv;
            qkvz[std::uint64_t(t) * stride + base + d] = v;
        }
    }
}

__launch_bounds__(128) __global__ void gdn_prep_batch_kernel(
    float* __restrict__ qkvz, const float* __restrict__ weight, BatchStatePtrs32 states,
    int rows, int v_heads, int k_heads, int head_dim, int stride, float eps,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    extern __shared__ float sh[];
    const int row = int(blockIdx.y);
    const int blk = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const int channels = 2 * k_heads * head_dim + v_heads * head_dim;
    int base = 0;
    int kind = 2;
    if (blk < k_heads) {
        kind = 0;
        base = blk * head_dim;
    } else if (blk < 2 * k_heads) {
        kind = 1;
        base = k_heads * head_dim + (blk - k_heads) * head_dim;
    } else {
        kind = 2;
        base = 2 * k_heads * head_dim + (blk - 2 * k_heads) * head_dim;
    }
    float* row_qkvz = qkvz + std::uint64_t(row) * std::uint64_t(stride);
    if (tid < head_dim) {
        const int c = base + tid;
        float* state = states.p[row];
        const float h0 = state[c];
        const float h1 = state[std::size_t(channels) + c];
        const float h2 = state[std::size_t(2) * channels + c];
        float w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = weight[std::size_t(c) * 4 + i];
        const float x = row_qkvz[base + tid];
        const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
        state[c] = h1;
        state[std::size_t(channels) + c] = h2;
        state[std::size_t(2) * channels + c] = x;
        const float v = silu_f32(conv);
        if (kind == 2) {
            row_qkvz[base + tid] = v;
        } else {
            sh[tid] = v;
        }
    }
    if (kind == 2) return;
    __syncthreads();
    const int warp = tid >> 5;
    if (warp != 0) return;
    const int lane = tid & 31;
    const float scale = (kind == 0) ? (1.0f / sqrtf(float(head_dim))) : 1.0f;
    float sum = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        const float v = sh[d];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    const float inv = scale / sqrtf(sum + eps);
    for (int d = lane; d < head_dim; d += 32)
        row_qkvz[base + d] = sh[d] * inv;
}

// Fused GDN controls + recurrence + gated RMS norm/gate. Same block/thread/state mapping as
// gdn_recurrent_kernel; osh carries the per-value-head output into warp 0 for RMS norm and
// sigmoid(z) gating, eliminating beta/g/rec global round-trips and two launches.
__launch_bounds__(512) __global__ void gdn_recurrent_norm_kernel(
    const float* __restrict__ qkvz, float* __restrict__ state, float* __restrict__ out,
    int tokens, int v_heads, int k_heads, int head_dim, int q_offset, int k_offset,
    int v_offset, int z_offset, int stride, const float* __restrict__ ba,
    const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
    const float* __restrict__ norm_w, float eps, bool gate_silu,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    // Pad each 32-value q/k segment by one float (132 total) so the four thread groups
    // p = tid & 3 hit distinct LDS banks instead of a 4-way conflict.
    __shared__ float qsh[132];
    __shared__ float ksh[132];
    __shared__ float vsh[128];
    __shared__ float osh[128];
    __shared__ float s_ctrl[2];
    const int s = int(blockIdx.x);
    if (s >= v_heads) return;
    const int tid = int(threadIdx.x);
    const int d = tid >> 2;
    const int p = tid & 3;
    const int kh = s % k_heads;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t state_base = std::size_t(s) * head_dim * head_dim;
    float S[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] = state[state_base + std::size_t(i) * 512 + tid];
    for (int t = 0; t < tokens; ++t) {
        if (tid < head_dim) {
            const std::uint64_t base = std::uint64_t(t) * stride;
            const int pd = (tid >> 5) * 33 + (tid & 31);
            qsh[pd] = qkvz[base + q_offset + std::size_t(kh) * head_dim + tid];
            ksh[pd] = qkvz[base + k_offset + std::size_t(kh) * head_dim + tid];
            vsh[tid] = qkvz[base + v_offset + std::size_t(s) * head_dim + tid];
        }
        if (tid == 0) {
            const float b = sigmoid_f32(ba[std::size_t(t) * 2 * v_heads + s]);
            const float a = ba[std::size_t(t) * 2 * v_heads + v_heads + s] + dt_bias[s];
            s_ctrl[0] = b;
            s_ctrl[1] = expf(ssm_a[s] * softplus_f32(a));
        }
        __syncthreads();
        const float b = s_ctrl[0];
        const float decay = s_ctrl[1];
        const int po = p * 33;
#pragma unroll
        for (int i = 0; i < 32; ++i) S[i] *= decay;
        float pred = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) pred = fmaf(ksh[po + i], S[i], pred);
        pred += __shfl_xor(pred, 1, 32);
        pred += __shfl_xor(pred, 2, 32);
        const float delta = vsh[d] - pred;
#pragma unroll
        for (int i = 0; i < 32; ++i) S[i] = fmaf(b * ksh[po + i], delta, S[i]);
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) o = fmaf(qsh[po + i], S[i], o);
        o += __shfl_xor(o, 1, 32);
        o += __shfl_xor(o, 2, 32);
        if (p == 0) osh[d] = o;
        __syncthreads();
        if (warp == 0) {
            float sum = 0.0f;
            for (int dd = lane; dd < head_dim; dd += 32) {
                const float val = osh[dd];
                sum = fmaf(val, val, sum);
            }
            sum = warp_sum_32(sum);
            const float inv = rsqrtf(sum / float(head_dim) + eps);
            for (int dd = lane; dd < head_dim; dd += 32) {
                const float zv = qkvz[std::uint64_t(t) * stride + z_offset +
                                     std::size_t(s) * head_dim + dd];
                const float gate = gate_silu ? silu_f32(zv) : sigmoid_f32(zv);
                out[std::uint64_t(t) * v_heads * head_dim + std::size_t(s) * head_dim + dd] =
                    osh[dd] * inv * norm_w[dd] * gate;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) state[state_base + std::size_t(i) * 512 + tid] = S[i];
}

// Chunkwise GDN prefill (WY/UT form of the gated delta rule): chunk C = 16,
// head_dim = 128, one block per v-head, the serial kernel's state layout (thread (d,p)
// owns k = 32p+i of v column d). The algebra is validated on the host to 1.1e-16 with a
// NONZERO initial state (chunk_algebra sweep):
//   Aw = strictLower(diag(beta) K K^T)            Tw = (I + Aw)^-1 diag(beta)  W = Tw K
//   Au = strictLower(diag(beta) Gamma K K^T Gamma^-1) Tu = (I + Au)^-1 diag(beta)  U = Tu V
//   P_t = U_t/Gamma_t - W_t S0
//   S'  = Gamma_C (S0 + sum_t K_t P_t)
//   O_t = Gamma_t Q_t S0 + Gamma_t sum_{j<=t} (q_t.k_j) P_j
__launch_bounds__(512) __global__ void gdn_chunk_prefill_kernel(
    const float* __restrict__ qkvz, float* __restrict__ state, float* __restrict__ out,
    int tokens, int v_heads, int k_heads, int head_dim, int q_offset, int k_offset,
    int v_offset, int z_offset, int stride, const float* __restrict__ ba,
    const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
    const float* __restrict__ norm_w, float eps, bool gate_silu,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    // C = 8 keeps the LDS footprint near 26 KB (two blocks per CU on RDNA2's 64 KB)
    // and makes the single-thread T solve 8x cheaper than C = 16.
    constexpr int kC = 8;
    __shared__ float qsh[kC][132];
    __shared__ float ksh[kC][132];
    __shared__ float vsh[kC][128];
    __shared__ float Am[kC][kC];
    __shared__ float Awm[kC][kC];
    __shared__ float Tm[kC][kC];
    __shared__ float Twm[kC][kC];
    __shared__ float Wm[kC][128];
    __shared__ float Um[kC][128];
    __shared__ float WSm[kC][128];
    __shared__ float Oshm[kC][128];
    __shared__ float bsh[kC];
    __shared__ float Gsh[kC];
    __shared__ float lGsh[kC];
    const int s = int(blockIdx.x);
    if (s >= v_heads || head_dim != 128) return;
    const int tid = int(threadIdx.x);
    const int p = tid & 3;
    const int d = tid >> 2;
    const int kh = s % k_heads;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t state_base = std::size_t(s) * head_dim * head_dim;
    float S[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] = state[state_base + std::size_t(i) * 512 + tid];
    auto kat = [&](int row, int x) { return ksh[row][(x >> 5) * 33 + (x & 31)]; };
    for (int c0 = 0; c0 < tokens; c0 += kC) {
        const int rows = min(kC, tokens - c0);
        for (int t = 0; t < rows; ++t) {
            if (tid < head_dim) {
                const std::uint64_t base = std::uint64_t(c0 + t) * stride;
                const int pd = (tid >> 5) * 33 + (tid & 31);
                qsh[t][pd] = qkvz[base + q_offset + std::size_t(kh) * head_dim + tid];
                ksh[t][pd] = qkvz[base + k_offset + std::size_t(kh) * head_dim + tid];
                vsh[t][tid] = qkvz[base + v_offset + std::size_t(s) * head_dim + tid];
            }
            if (tid == 0) {
                bsh[t] = sigmoid_f32(ba[std::size_t(c0 + t) * 2 * v_heads + s]);
                const float a =
                    ba[std::size_t(c0 + t) * 2 * v_heads + v_heads + s] + dt_bias[s];
                const float dec = std::max(expf(ssm_a[s] * softplus_f32(a)), 1e-30f);
                // Log-space path products: Gamma_i/Gamma_j = exp(lG_i - lG_j) is bounded
                // by 1 for j <= i and cannot blow up when a long path underflows.
                lGsh[t] = logf(dec) + (t > 0 ? lGsh[t - 1] : 0.0f);
                Gsh[t] = expf(lGsh[t]);
            }
        }
        __syncthreads();
        // Pairwise K K^T: Am carries the Gamma ratio (delta correction), Awm is plain
        // (state transition, since the decay multiplies the state, not the correction).
        {
            const int pp = tid & 3;
            for (int pair = tid >> 2; pair < rows * (rows - 1) / 2; pair += 128) {
                int i = 0;
                while ((i + 1) * i / 2 <= pair) ++i;
                const int j = pair - i * (i - 1) / 2;
                float kk = 0.0f;
#pragma unroll
                for (int x = 0; x < 32; ++x)
                    kk = fmaf(ksh[i][pp * 33 + x], ksh[j][pp * 33 + x], kk);
                kk += __shfl_xor(kk, 1, 32);
                kk += __shfl_xor(kk, 2, 32);
                if (pp == 0) {
                    Am[i][j] = bsh[i] * expf(lGsh[i] - lGsh[j]) * kk;
                    Awm[i][j] = bsh[i] * kk;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            for (int c2 = 0; c2 < rows; ++c2) {
                Tm[c2][c2] = bsh[c2];
                Twm[c2][c2] = bsh[c2];
                for (int i = c2 + 1; i < rows; ++i) {
                    float acc = 0.0f;
                    float accw = 0.0f;
                    for (int j = c2; j < i; ++j) {
                        acc = fmaf(Am[i][j], Tm[j][c2], acc);
                        accw = fmaf(Awm[i][j], Twm[j][c2], accw);
                    }
                    Tm[i][c2] = -acc;
                    Twm[i][c2] = -accw;
                }
            }
        }
        __syncthreads();
        // W = Tw K (transition), U = Tu V (delta correction).
        for (int idx2 = tid; idx2 < rows * 128; idx2 += 512) {
            const int i = idx2 / 128;
            const int dd = idx2 % 128;
            float wv = 0.0f;
            float uv = 0.0f;
            for (int j = 0; j <= i; ++j) {
                wv = fmaf(Twm[i][j], kat(j, dd), wv);
                uv = fmaf(Tm[i][j], vsh[j][dd], uv);
            }
            Wm[i][dd] = wv;
            Um[i][dd] = uv;
        }
        __syncthreads();
        // W S0 into vsh (V rows are consumed by now).
        for (int t = 0; t < rows; ++t) {
            float pf = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) pf = fmaf(Wm[t][p * 32 + i], S[i], pf);
            pf += __shfl_xor(pf, 1, 32);
            pf += __shfl_xor(pf, 2, 32);
            if (p == 0) WSm[t][d] = pf;
        }
        __syncthreads();
        // Q S0 into vsh again, and Q K^T into Am for the intra-chunk mask.
        for (int t = 0; t < rows; ++t) {
            float pf = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) pf = fmaf(qsh[t][p * 33 + i], S[i], pf);
            pf += __shfl_xor(pf, 1, 32);
            pf += __shfl_xor(pf, 2, 32);
            if (p == 0) vsh[t][d] = pf;
        }
        {
            const int pp = tid & 3;
            const int npairs = rows * (rows + 1) / 2;
            for (int pair = tid >> 2; pair < npairs; pair += 128) {
                int i = 0;
                while ((i + 1) * (i + 2) / 2 <= pair) ++i;
                const int j = pair - i * (i + 1) / 2;
                float qk = 0.0f;
#pragma unroll
                for (int x = 0; x < 32; ++x)
                    qk = fmaf(qsh[i][pp * 33 + x], ksh[j][pp * 33 + x], qk);
                qk += __shfl_xor(qk, 1, 32);
                qk += __shfl_xor(qk, 2, 32);
                if (pp == 0) Am[i][j] = qk;
            }
        }
        __syncthreads();
        // State: S = Gamma_C S0 + sum_t Gamma_C/Gamma_t K_t U_t - Gamma_C sum_t K_t (W_t S0).
        // Gamma ratios are formed in log space so a strong-decay chunk whose Gamma_t
        // underflows to zero stays exact instead of dividing by zero.
        const float gC = Gsh[rows - 1];
        const float lC = lGsh[rows - 1];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            float acc = 0.0f;
            for (int t = 0; t < rows; ++t)
                acc = fmaf(kat(t, p * 32 + i),
                           expf(lC - lGsh[t]) * Um[t][d] - gC * WSm[t][d], acc);
            S[i] = gC * S[i] + acc;
        }
        // Output rows: O_t = Gamma_t Q_t S0 + sum_j Gamma_t/Gamma_j (q_t.k_j) U_j
        //                          - Gamma_t sum_j (q_t.k_j) (W_j S0).
        // All rows are computed first and normalized in one pass: two barriers per
        // CHUNK instead of two per row.
        for (int idx2 = tid; idx2 < rows * 128; idx2 += 512) {
            const int t = idx2 / 128;
            const int dd = idx2 % 128;
            float acc = Gsh[t] * vsh[t][dd];
            float accw = 0.0f;
            for (int j = 0; j <= t; ++j) {
                acc = fmaf(expf(lGsh[t] - lGsh[j]) * Am[t][j], Um[j][dd], acc);
                accw = fmaf(Am[t][j], WSm[j][dd], accw);
            }
            Oshm[t][dd] = acc - Gsh[t] * accw;
        }
        __syncthreads();
        if (warp == 0) {
            for (int t = 0; t < rows; ++t) {
                float sum = 0.0f;
                for (int dd = lane; dd < head_dim; dd += 32) {
                    const float val = Oshm[t][dd];
                    sum = fmaf(val, val, sum);
                }
                sum = warp_sum_32(sum);
                const float inv = rsqrtf(sum / float(head_dim) + eps);
                for (int dd = lane; dd < head_dim; dd += 32) {
                    const float zv = qkvz[std::uint64_t(c0 + t) * stride + z_offset +
                                         std::size_t(s) * head_dim + dd];
                    const float gate = gate_silu ? silu_f32(zv) : sigmoid_f32(zv);
                    out[std::uint64_t(c0 + t) * v_heads * head_dim +
                        std::size_t(s) * head_dim + dd] = Oshm[t][dd] * inv * norm_w[dd] * gate;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) state[state_base + std::size_t(i) * 512 + tid] = S[i];
}

// Tree verification of the gated delta rule (Twig): every proposal node is solved
// exactly from ONE immutable pre-tree state instead of replaying the chain. With the
// parent array pi(t) and path decay products P_t = prod_{r in anc(t) u {t}} gamma_r,
//     G = D_beta D_P [(K K^T) o M^-] D_P^-1      (strict ancestors, strictly lower)
//     C = D_P [(Q K^T) o M^+] D_P^-1             (ancestors or self)
//     R = D_beta (V - D_P K S_pre)
//     O = D_P Q S_pre + C (I + G)^-1 R.
// G is depth-bounded nilpotent (G^(depth) = 0), so (I+G)^-1 is the finite Neumann
// series sum_{m<depth} (-G)^m solved on chip. state_pre is NOT modified; the caller
// commits the accepted path (restore + replay today). Nodes are in topological order
// (parent index < child index), nodes <= 8, head_dim == 128. Same thread/state layout
// as gdn_recurrent_norm_kernel so the serial kernel is the oracle.
__launch_bounds__(512) __global__ void gdn_tree_verify_kernel(
    const float* __restrict__ qkvz, const float* __restrict__ state_pre,
    const int* __restrict__ parent, float* __restrict__ out, int nodes, int v_heads,
    int k_heads, int head_dim, int q_offset, int k_offset, int v_offset, int z_offset,
    int stride, const float* __restrict__ ba, const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a, const float* __restrict__ norm_w, float eps,
    bool gate_silu, float* __restrict__ u_out, float* __restrict__ p_out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxNodes = 8;
    __shared__ float qsh[kMaxNodes][132];
    __shared__ float ksh[kMaxNodes][132];
    __shared__ float vsh[kMaxNodes][128];
    __shared__ float Psh[kMaxNodes];
    __shared__ float lPsh[kMaxNodes];
    __shared__ float bsh[kMaxNodes];
    __shared__ int par[kMaxNodes];
    __shared__ unsigned char anc[kMaxNodes][kMaxNodes];
    __shared__ float G[kMaxNodes][kMaxNodes];
    __shared__ float Cm[kMaxNodes][kMaxNodes];
    __shared__ float pred[kMaxNodes][128];
    __shared__ float qbase[kMaxNodes][128];
    __shared__ float Rt[kMaxNodes][128];
    __shared__ float Ua[kMaxNodes][128];
    __shared__ float Ub[kMaxNodes][128];
    __shared__ float Osh[kMaxNodes][128];
    const int s = int(blockIdx.x);
    if (s >= v_heads) return;
    const int tid = int(threadIdx.x);
    const int d = tid >> 2;
    const int p = tid & 3;
    const int kh = s % k_heads;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t state_base = std::size_t(s) * head_dim * head_dim;
    float S[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] = state_pre[state_base + std::size_t(i) * 512 + tid];
    if (nodes > kMaxNodes) nodes = kMaxNodes;
    for (int t = 0; t < nodes; ++t) {
        if (tid < head_dim) {
            const std::uint64_t base = std::uint64_t(t) * stride;
            const int pd = (tid >> 5) * 33 + (tid & 31);
            qsh[t][pd] = qkvz[base + q_offset + std::size_t(kh) * head_dim + tid];
            ksh[t][pd] = qkvz[base + k_offset + std::size_t(kh) * head_dim + tid];
            vsh[t][tid] = qkvz[base + v_offset + std::size_t(s) * head_dim + tid];
        }
        if (tid == 0) {
            bsh[t] = sigmoid_f32(ba[std::size_t(t) * 2 * v_heads + s]);
            // A null parent array is the identity (chain) tree used by the existing
            // linear verify path, so the kernel can be wired in before tree drafting.
            par[t] = parent ? parent[t] : t - 1;
        }
    }
    if (tid == 0) {
        for (int t = 0; t < nodes; ++t) {
            const float a = ba[std::size_t(t) * 2 * v_heads + v_heads + s] + dt_bias[s];
            const float dec = std::max(expf(ssm_a[s] * softplus_f32(a)), 1e-30f);
            // Log-space path products: P_i/P_j = exp(logP_i - logP_j) is bounded by 1
            // for an ancestor j and cannot blow up when a long path underflows.
            lPsh[t] = logf(dec) + (par[t] >= 0 && par[t] < t ? lPsh[par[t]] : 0.0f);
            Psh[t] = expf(lPsh[t]);
        }
        for (int i = 0; i < nodes; ++i)
            for (int j = 0; j < nodes; ++j) {
                unsigned char is = 0;
                if (j == i) {
                    is = 1;
                } else if (j < i) {
                    int a2 = par[i];
                    while (a2 >= 0) {
                        if (a2 == j) {
                            is = 1;
                            break;
                        }
                        a2 = par[a2];
                    }
                }
                anc[i][j] = is;
            }
    }
    __syncthreads();
    // Pairwise K K^T and Q K^T over the ancestor structure (four-thread k segments).
    for (int i = 0; i < nodes; ++i) {
        for (int j = 0; j <= i; ++j) {
            float kk = 0.0f;
            float qk = 0.0f;
#pragma unroll
            for (int ii = 0; ii < 32; ++ii) {
                const int kx = p * 33 + ii;
                kk = fmaf(ksh[i][kx], ksh[j][kx], kk);
                qk = fmaf(qsh[i][kx], ksh[j][kx], qk);
            }
            kk += __shfl_xor(kk, 1, 32);
            kk += __shfl_xor(kk, 2, 32);
            qk += __shfl_xor(qk, 1, 32);
            qk += __shfl_xor(qk, 2, 32);
            if (p == 0) {
                const float ratio = expf(lPsh[i] - lPsh[j]);
                G[i][j] = (anc[i][j] && j != i) ? bsh[i] * ratio * kk : 0.0f;
                Cm[i][j] = anc[i][j] ? ratio * qk : 0.0f;
            }
        }
    }
    __syncthreads();
    // k_t . S_pre and q_t . S_pre (S_pre is never updated here).
    for (int t = 0; t < nodes; ++t) {
        float pr = 0.0f;
        float qb = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int kx = p * 33 + i;
            pr = fmaf(ksh[t][kx], S[i], pr);
            qb = fmaf(qsh[t][kx], S[i], qb);
        }
        pr += __shfl_xor(pr, 1, 32);
        pr += __shfl_xor(pr, 2, 32);
        qb += __shfl_xor(qb, 1, 32);
        qb += __shfl_xor(qb, 2, 32);
        if (p == 0) {
            pred[t][d] = pr;
            qbase[t][d] = qb;
        }
    }
    __syncthreads();
    int depth = 0;
    for (int t = 0; t < nodes; ++t) {
        int len = 0;
        for (int a2 = t; a2 >= 0; a2 = par[a2]) ++len;
        depth = depth > len ? depth : len;
    }
    if (tid < 128) {
        for (int t = 0; t < nodes; ++t) {
            Rt[t][tid] = bsh[t] * (vsh[t][tid] - Psh[t] * pred[t][tid]);
            Ua[t][tid] = Rt[t][tid];
        }
    }
    __syncthreads();
    // Neumann series U = (I+G)^-1 R = R - G R + G^2 R - ... (depth terms).
    for (int m = 1; m < depth; ++m) {
        if (tid < 128) {
            for (int t = 0; t < nodes; ++t) {
                float acc = Rt[t][tid];
                for (int j = 0; j < t; ++j) acc = fmaf(-G[t][j], Ua[j][tid], acc);
                Ub[t][tid] = acc;
            }
        }
        __syncthreads();
        if (tid < 128)
            for (int t = 0; t < nodes; ++t) Ua[t][tid] = Ub[t][tid];
        __syncthreads();
    }
    if (tid < 128) {
        for (int t = 0; t < nodes; ++t) {
            float acc = Psh[t] * qbase[t][tid];
            for (int j = 0; j <= t; ++j) acc = fmaf(Cm[t][j], Ua[j][tid], acc);
            Osh[t][tid] = acc;
            // Export the solved factors for the accepted-path commit
            // (S_A = P_A S_pre + K_A^T U_A).
            if (u_out != nullptr)
                u_out[(std::size_t(t) * v_heads + s) * head_dim + tid] = Ua[t][tid];
        }
    }
    __syncthreads();
    if (tid == 0 && p_out != nullptr)
        for (int t = 0; t < nodes; ++t) p_out[std::size_t(t) * v_heads + s] = lPsh[t];
    // L2-normalized output and z gate, exactly as the serial kernel does per row.
    if (warp == 0) {
        for (int t = 0; t < nodes; ++t) {
            float sum = 0.0f;
            for (int dd = lane; dd < head_dim; dd += 32) {
                const float val = Osh[t][dd];
                sum = fmaf(val, val, sum);
            }
            sum = warp_sum_32(sum);
            const float inv = rsqrtf(sum / float(head_dim) + eps);
            for (int dd = lane; dd < head_dim; dd += 32) {
                const float zv = qkvz[std::uint64_t(t) * stride + z_offset +
                                     std::size_t(s) * head_dim + dd];
                const float gate = gate_silu ? silu_f32(zv) : sigmoid_f32(zv);
                out[std::uint64_t(t) * v_heads * head_dim + std::size_t(s) * head_dim + dd] =
                    Osh[t][dd] * inv * norm_w[dd] * gate;
            }
        }
    }
}

// Accepted-path commit for Twig verification: S_new = P_A S_pre + sum_{t in A} k_t U_t^T,
// one matmul per layer instead of the dense snapshot copy plus token replay. `state`
// holds S_pre on entry (tree verify never advanced it) and S_new on exit. `accepted` is a
// device int array of node indices in topological order; `u_factors` is
// [node][v_heads][head_dim] and `p_factors` [node][v_heads], as exported by the tree kernel.
__launch_bounds__(512) __global__ void gdn_tree_commit_kernel(
    const float* __restrict__ qkvz, float* __restrict__ state,
    const int* __restrict__ accepted, int accepted_count,
    const float* __restrict__ u_factors, const float* __restrict__ p_factors, int v_heads,
    int k_heads, int head_dim, int k_offset, int stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float ksh[132];
    __shared__ float ush[128];
    const int s = int(blockIdx.x);
    if (s >= v_heads) return;
    const int tid = int(threadIdx.x);
    const int p = tid & 3;
    const int d = tid >> 2;
    const int kh = s % k_heads;
    const std::size_t state_base = std::size_t(s) * head_dim * head_dim;
    float S[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] = state[state_base + std::size_t(i) * 512 + tid];
    // p_factors holds the LOG path product; the per-node contribution carries the decay
    // from that node to the accepted tip: S_A = P_A S_pre + sum (P_A/P_t) k_t U_t.
    float lA = 0.0f;
    if (accepted_count > 0)
        lA = p_factors[std::size_t(accepted[accepted_count - 1]) * v_heads + s];
    const float pA = expf(lA);
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] *= pA;
    for (int a = 0; a < accepted_count; ++a) {
        const int t = accepted[a];
        if (tid < head_dim) {
            const int pd = (tid >> 5) * 33 + (tid & 31);
            // k comes from the gathered accepted-path rows (position a), while the
            // factor is indexed by the original node index accepted[a].
            ksh[pd] =
                qkvz[std::uint64_t(a) * stride + k_offset + std::size_t(kh) * head_dim + tid];
            ush[tid] = u_factors[(std::size_t(t) * v_heads + s) * head_dim + tid];
        }
        __syncthreads();
        const float u = ush[d] * expf(lA - p_factors[std::size_t(t) * v_heads + s]);
#pragma unroll
        for (int i = 0; i < 32; ++i) S[i] = fmaf(ksh[p * 33 + i], u, S[i]);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) state[state_base + std::size_t(i) * 512 + tid] = S[i];
}

__launch_bounds__(512) __global__ void gdn_recurrent_norm_batch_kernel(
    const float* __restrict__ qkvz, BatchStatePtrs32 states, float* __restrict__ out,
    int rows, int v_heads, int k_heads, int head_dim, int q_offset, int k_offset,
    int v_offset, int z_offset, int stride, const float* __restrict__ ba,
    const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
    const float* __restrict__ norm_w, float eps, bool gate_silu,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float qsh[128];
    __shared__ float ksh[128];
    __shared__ float vsh[128];
    __shared__ float osh[128];
    const int row = int(blockIdx.y);
    const int s = int(blockIdx.x);
    if (row >= rows || s >= v_heads) return;
    const int tid = int(threadIdx.x);
    const int d = tid >> 2;
    const int p = tid & 3;
    const int j0 = p * 32;
    const int kh = s % k_heads;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float* state = states.p[row] + std::size_t(s) * head_dim * head_dim;
    const float* row_qkvz = qkvz + std::uint64_t(row) * std::uint64_t(stride);
    const float* row_ba = ba + std::size_t(row) * 2 * v_heads;
    float* row_out = out + std::size_t(row) * v_heads * head_dim;
    float S[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] = state[std::size_t(i) * 512 + tid];
    if (tid < head_dim) {
        qsh[tid] = row_qkvz[q_offset + std::size_t(kh) * head_dim + tid];
        ksh[tid] = row_qkvz[k_offset + std::size_t(kh) * head_dim + tid];
        vsh[tid] = row_qkvz[v_offset + std::size_t(s) * head_dim + tid];
    }
    __syncthreads();
    const float b = sigmoid_f32(row_ba[s]);
    const float a = row_ba[v_heads + s] + dt_bias[s];
    const float decay = expf(ssm_a[s] * softplus_f32(a));
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] *= decay;
    float pred = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) pred = fmaf(ksh[j0 + i], S[i], pred);
    pred += __shfl_xor(pred, 1, 32);
    pred += __shfl_xor(pred, 2, 32);
    const float delta = vsh[d] - pred;
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] = fmaf(b * ksh[j0 + i], delta, S[i]);
    float o = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) o = fmaf(qsh[j0 + i], S[i], o);
    o += __shfl_xor(o, 1, 32);
    o += __shfl_xor(o, 2, 32);
    if (p == 0) osh[d] = o;
    __syncthreads();
    if (warp == 0) {
        float sum = 0.0f;
        for (int dd = lane; dd < head_dim; dd += 32) {
            const float val = osh[dd];
            sum = fmaf(val, val, sum);
        }
        sum = warp_sum_32(sum);
        const float inv = rsqrtf(sum / float(head_dim) + eps);
        for (int dd = lane; dd < head_dim; dd += 32) {
            const float zv = row_qkvz[z_offset + std::size_t(s) * head_dim + dd];
            const float gate = gate_silu ? silu_f32(zv) : sigmoid_f32(zv);
            row_out[std::size_t(s) * head_dim + dd] =
                osh[dd] * inv * norm_w[dd] * gate;
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) state[std::size_t(i) * 512 + tid] = S[i];
}

__launch_bounds__(32) __global__ void gated_norm_gate_kernel(
    const float* __restrict__ rec, const float* __restrict__ z_base, int z_stride, int z_offset,
    const float* __restrict__ norm_w, int tokens, int heads, int head_dim, float eps,
    bool gate_silu, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int t = block / heads;
    const int h = block % heads;
    if (t >= tokens) return;
    const int lane = int(threadIdx.x);
    const float* src = rec + (std::size_t(t) * heads + h) * head_dim;
    const float* z = z_base + std::uint64_t(t) * z_stride + z_offset +
                     std::size_t(h) * head_dim;
    float* dst = out + (std::size_t(t) * heads + h) * head_dim;
    float sum = 0.0f;
    for (int d = lane; d < head_dim; d += 32) sum = fmaf(src[d], src[d], sum);
    sum = warp_sum_32(sum);
    const float inv = rsqrtf(sum / float(head_dim) + eps);
    for (int d = lane; d < head_dim; d += 32) {
        const float gate = gate_silu ? silu_f32(z[d]) : sigmoid_f32(z[d]);
        dst[d] = src[d] * inv * norm_w[d] * gate;
    }
}

__launch_bounds__(256) __global__ void qsa_extract_qg_kernel(
    const float* __restrict__ qg, float* __restrict__ q, float* __restrict__ gate, int tokens,
    int heads, int head_dim, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * heads * head_dim;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int d = int(i % head_dim);
        const int h = int((i / head_dim) % heads);
        const int t = int(i / (std::int64_t(heads) * head_dim));
        const std::uint64_t src = (std::uint64_t(t) * heads + h) * 2 * head_dim + d;
        q[i] = qg[src];
        gate[i] = qg[src + head_dim];
    }
}

__launch_bounds__(256) __global__ void gate_mul_kernel(float* __restrict__ attn,
                                                       const float* __restrict__ gate,
                                                       std::int64_t n,
                                                       TraceSlot* __restrict__ trace_slot,
                                                       unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < n;
         i += std::int64_t(gridDim.x) * 256)
        attn[i] *= sigmoid_f32(gate[i]);
}

__launch_bounds__(256) __global__ void shared_gate_kernel(const float* __restrict__ x,
                                                          const float* __restrict__ w,
                                                          int tokens, int hidden,
                                                          float* __restrict__ out,
                                                          TraceSlot* __restrict__ trace_slot,
                                                          unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const float* row = x + std::size_t(t) * hidden;
    float sum = 0.0f;
    for (int d = int(threadIdx.x); d < hidden; d += 256) sum = fmaf(row[d], w[d], sum);
    sum = block_sum(sum, warp_sums);
    if (threadIdx.x == 0) out[t] = sigmoid_f32(sum);
}

__launch_bounds__(256) __global__ void scale_add_rows_kernel(float* __restrict__ dst,
                                                             const float* __restrict__ src,
                                                             const float* __restrict__ scale,
                                                             int tokens, int width,
                                                             TraceSlot* __restrict__ trace_slot,
                                                             unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * width;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int t = int(i / width);
        dst[i] += src[i] * scale[t];
    }
}

__launch_bounds__(256) __global__ void mtp_stem_concat_kernel(
    const float* __restrict__ e_norm, const float* __restrict__ h_norm, int tokens, int streams,
    int hidden, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total =
        std::int64_t(tokens) * streams * std::int64_t(2 * hidden);
    const std::int64_t width = std::int64_t(2 * hidden);
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const std::int64_t row = i / width;
        const int d = int(i - row * width);
        const int t = int(row / streams);
        const int s = int(row - std::int64_t(t) * streams);
        out[i] = d < hidden
                     ? e_norm[std::int64_t(t) * hidden + d]
                     : h_norm[(std::int64_t(t) * streams + s) * hidden + (d - hidden)];
    }
}

} // namespace

void group_rmsnorm_f32(const float* in, const float* weight, float eps, int tokens, int groups,
                       int width, float* out, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * groups);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_group_rmsnorm", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * groups * (std::uint64_t(width) * 4ull + width * 4ull),
        std::uint64_t(tokens) * groups * width * 4ull);
    group_rmsnorm_kernel<<<grid, 256, 0, stream>>>(in, weight, eps, tokens, groups, width, out,
                                                   ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void mtp_stem_concat_f32(const float* e_norm, const float* h_norm, int tokens, int streams,
                         int hidden, float* out, hipStream_t stream) {
    if (tokens <= 0 || streams <= 0 || hidden <= 0) return;
    const std::int64_t total =
        std::int64_t(tokens) * streams * std::int64_t(2 * hidden);
    const unsigned grid = static_cast<unsigned>(
        std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_mtp_stem_concat", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (hidden + streams * hidden) * 4ull,
        std::uint64_t(total) * 4ull);
    mtp_stem_concat_kernel<<<grid, 256, 0, stream>>>(
        e_norm, h_norm, tokens, streams, hidden, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void hc_lo_f32(const float* down, int tokens, int lowrank, int streams, float* lo,
               hipStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * lowrank;
    if (total <= 0) return;
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_hc_lo", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 4ull, std::uint64_t(total) * 4ull);
    hc_lo_kernel<<<grid, 256, 0, stream>>>(down, tokens, lowrank, streams, lo, ts.slot,
                                           ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void hc_read_combine_f32(const float* xn, const float* gate, const float* down, int tokens,
                         int streams, int hidden, int lowrank, float* mixed, float* w_inj,
                         bool has_inject, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_hc_read_combine", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * streams * hidden * 8ull,
        std::uint64_t(tokens) * (hidden * 4ull + streams * 4ull));
    hc_read_combine_kernel<<<grid, 256, 0, stream>>>(xn, gate, down, tokens, streams, hidden,
                                                     lowrank, mixed, w_inj, has_inject, ts.slot,
                                                     ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void hc_post_f32(float* h, const float* y, const float* w_inj, int tokens, int streams,
                 int hidden, hipStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * streams * hidden;
    if (total <= 0) return;
    const unsigned grid = static_cast<unsigned>(
        std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_hc_post", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 4ull + std::uint64_t(tokens) * hidden * 4ull,
        std::uint64_t(total) * 4ull);
    hc_post_kernel<<<grid, 256, 0, stream>>>(h, y, w_inj, tokens, streams, hidden, ts.slot,
                                             ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void ple_gate_f32(const float* k, const float* q, const float* value, int tokens, int streams,
                  int hidden, float* g_out, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * streams);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_ple_gate", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * streams * hidden * 8ull +
            std::uint64_t(tokens) * hidden * 4ull,
        std::uint64_t(tokens) * streams * hidden * 4ull);
    ple_gate_kernel<<<grid, 256, 0, stream>>>(k, q, value, tokens, streams, hidden, g_out,
                                              ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void ple_conv_f32(float* history, const float* n_new, const float* weight, int tokens,
                  int channels, float* out, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>((channels + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_ple_conv", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(channels) * (9ull + 4ull) * 4ull +
            std::uint64_t(tokens) * channels * 4ull,
        std::uint64_t(tokens) * channels * 4ull);
    ple_conv_kernel<<<grid, 256, 0, stream>>>(history, n_new, weight, tokens, channels, out,
                                              ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void ple_conv_batch_f32(float* const* histories, const float* n_new, const float* weight,
                        int rows, int channels, float* out, hipStream_t stream) {
    if (rows <= 0 || channels <= 0) return;
    const unsigned blocks = static_cast<unsigned>((channels + 255) / 256);
    for (int r0 = 0; r0 < rows; r0 += 32) {
        const int chunk = std::min(32, rows - r0);
        BatchStatePtrs32 hs{};
        for (int i = 0; i < chunk; ++i) hs.p[i] = histories[r0 + i];
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "qwen4_ple_conv_batch", blocks, static_cast<unsigned>(chunk), 1, 256, 1, 1, 0,
            std::uint64_t(chunk) * channels * (9ull + 4ull) * 4ull +
                std::uint64_t(chunk) * channels * 4ull,
            std::uint64_t(chunk) * channels * 4ull);
        ple_conv_batch_kernel<<<dim3(blocks, static_cast<unsigned>(chunk)), 256, 0, stream>>>(
            hs, n_new + std::size_t(r0) * channels, weight, chunk, channels,
            out + std::size_t(r0) * channels, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    }
}

void ple_add_f32(float* h, const float* g, const float* conv, int tokens, int streams,
                 int hidden, hipStream_t stream) {
    const std::int64_t n = std::int64_t(tokens) * streams * hidden;
    if (n <= 0) return;
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((n + 255) / 256, 4096));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_ple_add", grid, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 12ull,
        std::uint64_t(n) * 4ull);
    ple_add_kernel<<<grid, 256, 0, stream>>>(h, g, conv, n, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void gdn_conv_silu_f32(float* qkvz, const float* weight, float* state, int tokens, int channels,
                       int stride, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>((channels + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_gdn_conv_silu", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * channels * 8ull, std::uint64_t(tokens) * channels * 4ull);
    gdn_conv_silu_kernel<<<grid, 256, 0, stream>>>(qkvz, weight, state, tokens, channels, stride,
                                                   ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void l2norm_heads_f32(float* x, int tokens, int heads, int head_dim, int token_stride,
                      int base_offset, float scale, float eps, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_l2norm_heads", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * heads * head_dim * 8ull,
        std::uint64_t(tokens) * heads * head_dim * 4ull);
    l2norm_heads_kernel<<<grid, 32, 0, stream>>>(x, tokens, heads, head_dim, token_stride,
                                                 base_offset, scale, eps, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void gdn_controls_f32(const float* ba, const float* dt_bias, const float* ssm_a, int tokens,
                      int heads, float* beta, float* g, hipStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * heads;
    if (total <= 0) return;
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_gdn_controls", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull + std::uint64_t(heads) * 8ull,
        std::uint64_t(total) * 8ull);
    gdn_controls_kernel<<<grid, 256, 0, stream>>>(ba, dt_bias, ssm_a, tokens, heads, beta, g,
                                                  ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void gdn_recurrent_f32(const float* qkvz, float* state, float* out, int tokens, int v_heads,
                       int k_heads, int head_dim, int q_offset, int k_offset, int v_offset,
                       int stride, const float* beta, const float* g, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(v_heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_gdn_recurrent", grid, 1, 1, 512, 1, 1, 0,
        std::uint64_t(v_heads) * head_dim * head_dim * 8ull +
            std::uint64_t(tokens) * v_heads * head_dim * 16ull,
        std::uint64_t(tokens) * v_heads * head_dim * 4ull);
    gdn_recurrent_kernel<<<grid, 512, 0, stream>>>(qkvz, state, out, tokens, v_heads, k_heads,
                                                   head_dim, q_offset, k_offset, v_offset, stride,
                                                   beta, g, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void gdn_prep_f32(float* qkvz, const float* weight, float* state, int tokens, int v_heads,
                  int k_heads, int head_dim, int stride, float eps, hipStream_t stream) {
    if (tokens <= 0 || head_dim <= 0 || head_dim > 128) return;
    const int grid = 2 * k_heads + v_heads;
    const std::uint64_t channels =
        std::uint64_t(2 * k_heads + v_heads) * std::uint64_t(head_dim);
    // The q/k conv outputs are staged in dynamic LDS so warp 0 can normalize each token.
    // Cap the staged block at 32 KiB and continue the per-channel conv state across segments,
    // keeping the same arithmetic order while allowing prefill chunks wider than 64 tokens.
    const int step = std::max(1, 32768 / (head_dim * 4));
    for (int t0 = 0; t0 < tokens; t0 += step) {
        const int n = std::min(step, tokens - t0);
        const std::size_t smem =
            static_cast<std::size_t>(n) * static_cast<std::size_t>(head_dim) * sizeof(float);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "qwen4_gdn_prep", static_cast<unsigned>(grid), 1, 1, 128, 1, 1,
            static_cast<unsigned>(smem),
            std::uint64_t(n) * channels * 8ull + channels * 12ull + channels * 16ull,
            std::uint64_t(n) * channels * 4ull + channels * 12ull);
        gdn_prep_kernel<<<grid, 128, smem, stream>>>(
            qkvz + std::uint64_t(t0) * std::uint64_t(stride), weight, state, n, v_heads,
            k_heads, head_dim, stride, eps, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
    }
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void gdn_prep_batch_f32(float* qkvz, const float* weight, float* const* states, int rows,
                        int v_heads, int k_heads, int head_dim, int stride, float eps,
                        hipStream_t stream) {
    if (rows <= 0 || head_dim <= 0 || head_dim > 128) return;
    const int heads = 2 * k_heads + v_heads;
    const std::size_t smem = static_cast<std::size_t>(head_dim) * sizeof(float);
    const std::uint64_t channels =
        std::uint64_t(2 * k_heads + v_heads) * std::uint64_t(head_dim);
    for (int r0 = 0; r0 < rows; r0 += 32) {
        const int chunk = std::min(32, rows - r0);
        BatchStatePtrs32 sp{};
        for (int i = 0; i < chunk; ++i) sp.p[i] = states[r0 + i];
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "qwen4_gdn_prep_batch", static_cast<unsigned>(heads),
            static_cast<unsigned>(chunk), 1, 128, 1, 1, static_cast<unsigned>(smem),
            std::uint64_t(chunk) * channels * 8ull + channels * 12ull + channels * 16ull,
            std::uint64_t(chunk) * channels * 4ull + channels * 12ull);
        gdn_prep_batch_kernel<<<dim3(static_cast<unsigned>(heads),
                                     static_cast<unsigned>(chunk)),
                                128, smem, stream>>>(
            qkvz + std::size_t(r0) * std::size_t(stride), weight, sp, chunk, v_heads,
            k_heads, head_dim, stride, eps, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    }
}

void gdn_recurrent_norm_f32(const float* qkvz, float* state, float* out, int tokens, int v_heads,
                            int k_heads, int head_dim, int q_offset, int k_offset, int v_offset,
                            int z_offset, int stride, const float* ba, const float* dt_bias,
                            const float* ssm_a, const float* norm_w, float eps,
                            hipStream_t stream, bool gate_silu) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(v_heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_gdn_recurrent_norm", grid, 1, 1, 512, 1, 1, 0,
        std::uint64_t(v_heads) * head_dim * head_dim * 8ull +
            std::uint64_t(tokens) * v_heads * head_dim * 20ull,
        std::uint64_t(tokens) * v_heads * head_dim * 4ull);
    gdn_recurrent_norm_kernel<<<grid, 512, 0, stream>>>(
        qkvz, state, out, tokens, v_heads, k_heads, head_dim, q_offset, k_offset, v_offset,
        z_offset, stride, ba, dt_bias, ssm_a, norm_w, eps, gate_silu, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void gdn_chunk_prefill_f32(const float* qkvz, float* state, float* out, int tokens,
                           int v_heads, int k_heads, int head_dim, int q_offset, int k_offset,
                           int v_offset, int z_offset, int stride, const float* ba,
                           const float* dt_bias, const float* ssm_a, const float* norm_w,
                           float eps, hipStream_t stream, bool gate_silu) {
    if (tokens <= 0 || head_dim != 128) return;
    const unsigned grid = static_cast<unsigned>(v_heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_gdn_chunk_prefill", grid, 1, 1, 512, 1, 1, 0,
        std::uint64_t(v_heads) * head_dim * head_dim * 8ull +
            std::uint64_t(tokens) * v_heads * head_dim * 20ull,
        std::uint64_t(tokens) * v_heads * head_dim * 4ull);
    gdn_chunk_prefill_kernel<<<grid, 512, 0, stream>>>(
        qkvz, state, out, tokens, v_heads, k_heads, head_dim, q_offset, k_offset, v_offset,
        z_offset, stride, ba, dt_bias, ssm_a, norm_w, eps, gate_silu, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void gdn_tree_verify_f32(const float* qkvz, const float* state_pre, const int* parent,
                         float* out, int nodes, int v_heads, int k_heads, int head_dim,
                         int q_offset, int k_offset, int v_offset, int z_offset, int stride,
                         const float* ba, const float* dt_bias, const float* ssm_a,
                         const float* norm_w, float eps, hipStream_t stream, bool gate_silu,
                         float* u_out, float* p_out) {
    if (nodes <= 0 || nodes > 8 || head_dim != 128) {
        if (nodes > 8 || (nodes > 0 && head_dim != 128))
            throw std::invalid_argument("gdn_tree_verify_f32: nodes <= 8 and head_dim == 128");
        return;
    }
    const unsigned grid = static_cast<unsigned>(v_heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_gdn_tree_verify", grid, 1, 1, 512, 1, 1, 0,
        std::uint64_t(v_heads) * head_dim * head_dim * 8ull +
            std::uint64_t(nodes) * v_heads * head_dim * 20ull,
        std::uint64_t(nodes) * v_heads * head_dim * 4ull);
    gdn_tree_verify_kernel<<<grid, 512, 0, stream>>>(
        qkvz, state_pre, parent, out, nodes, v_heads, k_heads, head_dim, q_offset, k_offset,
        v_offset, z_offset, stride, ba, dt_bias, ssm_a, norm_w, eps, gate_silu, u_out, p_out,
        ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void gdn_tree_commit_f32(const float* qkvz, float* state, const int* accepted,
                         int accepted_count, const float* u_factors, const float* p_factors,
                         int v_heads, int k_heads, int head_dim, int k_offset, int stride,
                         hipStream_t stream) {
    if (accepted_count <= 0 || v_heads <= 0 || head_dim != 128) return;
    const unsigned grid = static_cast<unsigned>(v_heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_gdn_tree_commit", grid, 1, 1, 512, 1, 1, 0,
        std::uint64_t(accepted_count) * v_heads * head_dim * 8ull,
        std::uint64_t(v_heads) * head_dim * head_dim * 4ull);
    gdn_tree_commit_kernel<<<grid, 512, 0, stream>>>(
        qkvz, state, accepted, accepted_count, u_factors, p_factors, v_heads, k_heads,
        head_dim, k_offset, stride, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void gdn_recurrent_norm_batch_f32(const float* qkvz, float* const* states, float* out,
                                  int rows, int v_heads, int k_heads, int head_dim,
                                  int q_offset, int k_offset, int v_offset, int z_offset,
                                  int stride, const float* ba, const float* dt_bias,
                                  const float* ssm_a, const float* norm_w, float eps,
                                  hipStream_t stream, bool gate_silu) {
    if (rows <= 0) return;
    const int heads = v_heads;
    for (int r0 = 0; r0 < rows; r0 += 32) {
        const int chunk = std::min(32, rows - r0);
        BatchStatePtrs32 sp{};
        for (int i = 0; i < chunk; ++i) sp.p[i] = states[r0 + i];
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "qwen4_gdn_recurrent_norm_batch", static_cast<unsigned>(heads),
            static_cast<unsigned>(chunk), 1, 512, 1, 1, 0,
            std::uint64_t(chunk) * v_heads * head_dim * head_dim * 8ull +
                std::uint64_t(chunk) * v_heads * head_dim * 20ull,
            std::uint64_t(chunk) * v_heads * head_dim * 4ull);
        gdn_recurrent_norm_batch_kernel<<<dim3(static_cast<unsigned>(heads),
                                               static_cast<unsigned>(chunk)),
                                          512, 0, stream>>>(
            qkvz + std::size_t(r0) * std::size_t(stride), sp,
            out + std::size_t(r0) * v_heads * head_dim, chunk, v_heads, k_heads, head_dim,
            q_offset, k_offset, v_offset, z_offset, stride,
            ba + std::size_t(r0) * 2 * v_heads, dt_bias, ssm_a, norm_w, eps, gate_silu,
            ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    }
}

void gated_norm_gate_f32(const float* rec, const float* z_base, int z_stride, int z_offset,
                         const float* norm_w, int tokens, int heads, int head_dim, float eps,
                         float* out, hipStream_t stream, bool gate_silu) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_gated_norm_gate", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * heads * head_dim * 12ull,
        std::uint64_t(tokens) * heads * head_dim * 4ull);
    gated_norm_gate_kernel<<<grid, 32, 0, stream>>>(rec, z_base, z_stride, z_offset, norm_w,
                                                    tokens, heads, head_dim, eps, gate_silu, out,
                                                    ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void qsa_extract_qg_f32(const float* qg, float* q, float* gate, int tokens, int heads,
                        int head_dim, hipStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * heads * head_dim;
    if (total <= 0) return;
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_extract_qg", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull, std::uint64_t(total) * 8ull);
    qsa_extract_qg_kernel<<<grid, 256, 0, stream>>>(qg, q, gate, tokens, heads, head_dim, ts.slot,
                                                    ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void gate_mul_f32(float* attn, const float* gate, std::int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((n + 255) / 256, 4096));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_gate_mul", grid, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 8ull,
        std::uint64_t(n) * 4ull);
    gate_mul_kernel<<<grid, 256, 0, stream>>>(attn, gate, n, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void shared_gate_f32(const float* x, const float* w, int tokens, int hidden, float* out,
                     hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_shared_gate", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * hidden * 4ull + std::uint64_t(hidden) * 4ull,
        std::uint64_t(tokens) * 4ull);
    shared_gate_kernel<<<grid, 256, 0, stream>>>(x, w, tokens, hidden, out, ts.slot,
                                                 ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void scale_add_rows_f32(float* dst, const float* src, const float* scale, int tokens, int width,
                        hipStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * width;
    if (total <= 0) return;
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_scale_add_rows", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull + std::uint64_t(tokens) * 4ull,
        std::uint64_t(total) * 4ull);
    scale_add_rows_kernel<<<grid, 256, 0, stream>>>(dst, src, scale, tokens, width, ts.slot,
                                                    ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

// ---------------------------------------------------------------------------
// QSA block indexer + sparse attention
// ---------------------------------------------------------------------------
namespace {
__device__ __forceinline__ unsigned int qsa_float_key(float f) {
    const unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// One warp per completed 4-token block (idx_dim == 128, rope_dim == 64).
__launch_bounds__(32) __global__ void qsa_indexer_pool_kernel(
    const float* __restrict__ k_raw, const float* __restrict__ tail,
    float* __restrict__ pooled, const float* __restrict__ k_norm, int b_first, int b_last,
    int pos0, int idx_dim, int rope_dim, int pooled_slots, float eps,
    const float* __restrict__ inv_freq, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int b = b_first + int(blockIdx.x);
    if (b > b_last || b >= pooled_slots) return;
    if (idx_dim != 128 || rope_dim != 64) return;
    const int lane = int(threadIdx.x);
    const int block_start = b * 4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = 0; r < 4; ++r) {
        const int qpos = block_start + r;
        const float* src;
        if (qpos < pos0) {
            src = tail + std::size_t(qpos & 3) * idx_dim;
        } else {
            src = k_raw + std::size_t(qpos - pos0) * idx_dim;
        }
        acc[0] += src[lane];
        acc[1] += src[lane + 32];
        acc[2] += src[lane + 64];
        acc[3] += src[lane + 96];
    }
    for (int i = 0; i < 4; ++i) acc[i] *= 0.25f;
    float ss = acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2] + acc[3] * acc[3];
    ss = warp_sum_32(ss);
    const float rstd = rsqrtf(ss / float(idx_dim) + eps);
    const float v0 = acc[0] * rstd * k_norm[lane];
    const float v1 = acc[1] * rstd * k_norm[lane + 32];
    const float v2 = acc[2] * rstd * k_norm[lane + 64];
    const float v3 = acc[3] * rstd * k_norm[lane + 96];
    // Partial 64-dim NeoX RoPE at the block start position.
    const float angle = float(block_start) * inv_freq[lane];
    const float c = cosf(angle);
    const float s = sinf(angle);
    float* dst = pooled + std::size_t(b) * idx_dim;
    dst[lane] = v0 * c - v1 * s;
    dst[lane + 32] = v0 * s + v1 * c;
    dst[lane + 64] = v2;
    dst[lane + 96] = v3;
}

__launch_bounds__(128) __global__ void qsa_indexer_tail_update_kernel(
    const float* __restrict__ k_raw, float* __restrict__ tail, int pos0, int tokens,
    int idx_dim, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int d = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (d >= idx_dim) return;
    const int last = pos0 + tokens - 1;
    const int rlast = last & 3;
    if (rlast == 3) return;
    const int base = last - rlast;
    for (int r = 0; r <= rlast; ++r) {
        const int qpos = base + r;
        if (qpos >= pos0)
            tail[std::size_t(r) * idx_dim + d] =
                k_raw[std::size_t(qpos - pos0) * idx_dim + d];
    }
}

__launch_bounds__(128) __global__ void qsa_indexer_tail_replay_kernel(
    float* __restrict__ tail, const float* __restrict__ tail_snap,
    const float* __restrict__ k_hist, int accepted, int pos0, int idx_dim,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int d = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (d >= idx_dim) return;
    for (int k = 0; k < 3; ++k)
        tail[std::size_t(k) * idx_dim + d] = tail_snap[std::size_t(k) * idx_dim + d];
    for (int t = 0; t < accepted; ++t) {
        const int p = pos0 + t;
        if ((p & 3) != 3)
            tail[std::size_t(p & 3) * idx_dim + d] =
                k_hist[std::size_t(t) * idx_dim + d];
    }
}

// One warp computes one (token, block) score; 4 warps per 128-thread block.
__launch_bounds__(128) __global__ void qsa_indexer_score_kernel(
    const float* __restrict__ q_idx, const float* __restrict__ pooled,
    float* __restrict__ scores, int tokens, int pos0, int idx_heads, int idx_dim,
    int pooled_slots, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int t = int(blockIdx.y);
    if (t >= tokens || idx_dim > 128) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * 4 + warp;
    const int vt = (pos0 + t + 1) / 4;
    if (b >= vt) return;
    const int dr = (idx_dim + 31) / 32;
    const float* pk = pooled + std::size_t(b) * idx_dim;
    float pkr[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int d = lane + 32 * r;
        pkr[r] = (r < dr && d < idx_dim) ? pk[d] : 0.0f;
    }
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float* qh = q_idx + (std::size_t(t) * idx_heads + h) * idx_dim;
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < dr) {
                const int d = lane + 32 * r;
                if (d < idx_dim) dot = fmaf(qh[d], pkr[r], dot);
            }
        }
        dot = warp_sum_32(dot);
        total += fmaxf(dot, 0.0f);
    }
    if (lane == 0) scores[std::size_t(t) * pooled_slots + b] = total;
}

__launch_bounds__(256) __global__ void qsa_indexer_select_kernel(
    const float* __restrict__ scores, int* __restrict__ selected, int* __restrict__ counts,
    int tokens, int pos0, int block_budget, int pooled_slots,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const int tid = int(threadIdx.x);
    int vt = (pos0 + t + 1) / 4;
    if (vt > pooled_slots) vt = pooled_slots;
    int* sel = selected + std::size_t(t) * block_budget;
    if (vt <= block_budget) {
        for (int i = tid; i < vt; i += 256) sel[i] = i;
        if (tid == 0) counts[t] = vt;
        return;
    }
    __shared__ unsigned int hist[256];
    const float* sc = scores + std::size_t(t) * pooled_slots;
    unsigned int prefix = 0;
    int rem = block_budget;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0u;
        __syncthreads();
        for (int b = tid; b < vt; b += 256) {
            const unsigned int key = qsa_float_key(sc[b]);
            const unsigned int hi_key =
                (shift >= 24) ? 0u : (key >> (shift + 8));
            const unsigned int hi_pre =
                (shift >= 24) ? 0u : (prefix >> (shift + 8));
            if (hi_key == hi_pre)
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        int chosen = 0;
        unsigned int higher = 0;
        for (int byte = 255; byte >= 0; --byte) {
            const unsigned int c = hist[byte];
            if (static_cast<unsigned int>(rem) <= higher + c) {
                chosen = byte;
                break;
            }
            higher += c;
        }
        rem -= static_cast<int>(higher);
        prefix |= (static_cast<unsigned int>(chosen) << shift);
        __syncthreads();
    }
    const unsigned int thr = prefix;
    const int eq_take = rem;
    if (tid == 0) {
        int outn = 0;
        int eq_used = 0;
        for (int b = 0; b < vt; ++b) {
            const unsigned int key = qsa_float_key(sc[b]);
            if (key > thr) {
                sel[outn++] = b;
            } else if (key == thr && eq_used < eq_take) {
                sel[outn++] = b;
                ++eq_used;
            }
        }
        counts[t] = outn;
    }
}

// Sparse BF16 flat-cache attention (4 warps split the selected positions).
__launch_bounds__(128) __global__ void qsa_sparse_attention_bf16_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, const int* __restrict__ selected,
    const int* __restrict__ counts, int tokens, int pos0, int max_context, int q_heads,
    int kv_heads, int head_dim, int block_budget, float* __restrict__ out,
    float score_scale, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens || head_dim > kMaxD) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
    const int dr = (head_dim + 31) / 32;
    float qreg[kMaxD / 32];
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        qreg[r] = (d < head_dim) ? qvec[d] : 0.0f;
    }
    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int count = counts[t];
    const int* sel = selected + std::size_t(t) * block_budget;
    const int vt = (qpos + 1) / 4;
    const int tail_begin = vt * 4;
    const int tail_count = qpos + 1 - tail_begin;
    const int total = count * 4 + tail_count;
    for (int i = warp; i < total; i += kMaxWarps) {
        int pos;
        if (i < count * 4) {
            const int b = sel[i >> 2];
            pos = b * 4 + (i & 3);
        } else {
            pos = tail_begin + (i - count * 4);
        }
        const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
        if (pos < 0 || pos >= max_context || row < 0 || row >= max_context) continue;
        const std::uint16_t* krow =
            k_cache + (std::uint64_t(row) * kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (int r = 0; r < dr; ++r) {
            const int d = lane + 32 * r;
            if (d < head_dim) dot = fmaf(qreg[r], bf16_to_f32(krow[d]), dot);
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            const std::uint16_t* vrow =
                v_cache + (std::uint64_t(row) * kv_heads + kvh) * head_dim;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                if (d < head_dim)
                    acc[r] = acc[r] * alpha + bf16_to_f32(vrow[d]);
            }
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            const std::uint16_t* vrow =
                v_cache + (std::uint64_t(row) * kv_heads + kvh) * head_dim;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                if (d < head_dim) acc[r] = fmaf(w, bf16_to_f32(vrow[d]), acc[r]);
            }
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        if (d < head_dim) part_out[warp * kMaxD + d] = acc[r];
    }
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, total);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[kMaxD / 32];
    for (int r = 0; r < dr; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
        for (int r = 0; r < dr; ++r) {
            const int d = lane + 32 * r;
            if (d < head_dim) gout[r] += scale * part_out[w * kMaxD + d];
        }
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        if (d < head_dim) ovec[d] = gout[r] * inv;
    }
}

// Compile-time head-dim sparse attention for decode: keeps qreg/acc in registers and
// unrolls the BF16 load/dot/accumulate like dense attention_gqa_kernel_fixed<D>.
template <int D>
__launch_bounds__(128) __global__ void qsa_sparse_attention_bf16_fixed_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, const int* __restrict__ selected,
    const int* __restrict__ counts, int tokens, int pos0, int max_context, int q_heads,
    int kv_heads, int block_budget, float* __restrict__ out, float score_scale,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int R = D / 32;
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * D;
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int count = counts[t];
    const int* sel = selected + std::size_t(t) * block_budget;
    const int vt = (qpos + 1) / 4;
    const int tail_begin = vt * 4;
    const int tail_count = qpos + 1 - tail_begin;
    const int total = count * 4 + tail_count;
    for (int i = warp; i < total; i += kMaxWarps) {
        int pos;
        if (i < count * 4) {
            const int b = sel[i >> 2];
            pos = b * 4 + (i & 3);
        } else {
            pos = tail_begin + (i - count * 4);
        }
        const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
        if (pos < 0 || pos >= max_context || row < 0 || row >= max_context) continue;
        const std::uint16_t* krow =
            k_cache + (std::uint64_t(row) * kv_heads + kvh) * D;
        float kv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) kv[r] = bf16_to_f32(krow[lane + 32 * r]);
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) dot = fmaf(qreg[r], kv[r], dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            const std::uint16_t* vrow =
                v_cache + (std::uint64_t(row) * kv_heads + kvh) * D;
            float vv[R];
#pragma unroll
            for (int r = 0; r < R; ++r) vv[r] = bf16_to_f32(vrow[lane + 32 * r]);
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            const std::uint16_t* vrow =
                v_cache + (std::uint64_t(row) * kv_heads + kvh) * D;
            float vv[R];
#pragma unroll
            for (int r = 0; r < R; ++r) vv[r] = bf16_to_f32(vrow[lane + 32 * r]);
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, total);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * D;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

// Tree-masked head-grouped QSA attention: the grouped kernel's shared KV staging is
// gated by an ancestor validity flag (one token per block, so the mask is uniform).
// A chain parent array reproduces the grouped causal kernel exactly.
__launch_bounds__(1024) __global__ void qsa_sparse_attention_bf16_grouped_tree_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, const int* __restrict__ selected,
    const int* __restrict__ counts, const int* __restrict__ parent, int tokens, int pos0,
    int max_context, int q_heads, int kv_heads, int head_dim, int block_budget,
    float* __restrict__ out, float score_scale, int cache_rows,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kBatch = 16;
    constexpr int kMaxC = 2;
    __shared__ int s_ok[kBatch];
    extern __shared__ __align__(16) float smem[];
    const int task = int(blockIdx.x);
    const int t = task / kv_heads;
    const int kvh = task - t * kv_heads;
    if (t >= tokens) return;
    unsigned int anc_mask = 0;
    for (int a2 = t; a2 >= 0 && a2 < 8;) {
        anc_mask |= (1u << a2);
        a2 = parent[a2];
    }
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_per_kv = q_heads / kv_heads;
    if (warp >= q_per_kv || head_dim > 256) return;
    const int qh = kvh * q_per_kv + warp;
    const int qpos = pos0 + t;
    const int count = counts[t];
    const int* sel = selected + std::size_t(t) * block_budget;
    const int vt = (qpos + 1) / 4;
    const int tail_begin = vt * 4;
    const int tail_count = qpos + 1 - tail_begin;
    const int total = count * 4 + tail_count;
    const int chunks = (head_dim + 127) / 128;
    float4 qreg[kMaxC];
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) qreg[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float* qrow = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) {
        const int d = c * 128 + lane * 4;
        if (c < chunks && d + 3 < head_dim)
            qreg[c] = *reinterpret_cast<const float4*>(qrow + d);
    }
    float m = -INFINITY;
    float l = 0.0f;
    float4 acc[kMaxC];
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) acc[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i0 = 0; i0 < total; i0 += kBatch) {
        __syncthreads();
        const int nb = min(kBatch, total - i0);
        if ((head_dim & 7) == 0) {
            // Vectorized BF16 row staging: each thread moves 16 B (8 BF16) instead of
            // issuing 2 B scalar loads per selected position. This keeps the K/V
            // staging latency inside the 96 MiB Infinity Cache budget and cuts the
            // load-loop instruction/latency cost that made grouped QSA ~60 GB/s.
            const int vecs = head_dim >> 3;
            const int vecs_per_pos = 2 * vecs;
            const int total_vecs = nb * vecs_per_pos;
            for (int v = tid; v < total_vecs; v += int(blockDim.x)) {
                const int p = v / vecs_per_pos;
                const int rem = v - p * vecs_per_pos;
                const int side = rem >= vecs ? 1 : 0;
                const int cv = rem - side * vecs;
                const int ii = i0 + p;
                int pos;
                if (ii < count * 4) {
                    const int b = sel[ii >> 2];
                    pos = b * 4 + (ii & 3);
                } else {
                    pos = tail_begin + (ii - count * 4);
                }
                const bool valid = pos >= 0 && pos < max_context;
                const int row = valid ? (cache_rows > 0 ? (pos % cache_rows) : pos) : -1;
                const bool row_ok = row >= 0 && row < max_context;
                const std::uint64_t rowoff =
                    row_ok ? (std::uint64_t(row) * kv_heads + kvh) * head_dim : 0;
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (row_ok) {
                    const std::uint16_t* cache = (side == 0) ? k_cache : v_cache;
                    raw = *reinterpret_cast<const uint4*>(cache + rowoff + cv * 8);
                }
                float* dst = smem + (p * 2 + side) * head_dim + cv * 8;
                dst[0] = dev::bf16_to_f32(static_cast<std::uint16_t>(raw.x & 0xFFFFu));
                dst[1] = dev::bf16_to_f32(static_cast<std::uint16_t>(raw.x >> 16));
                dst[2] = dev::bf16_to_f32(static_cast<std::uint16_t>(raw.y & 0xFFFFu));
                dst[3] = dev::bf16_to_f32(static_cast<std::uint16_t>(raw.y >> 16));
                dst[4] = dev::bf16_to_f32(static_cast<std::uint16_t>(raw.z & 0xFFFFu));
                dst[5] = dev::bf16_to_f32(static_cast<std::uint16_t>(raw.z >> 16));
                dst[6] = dev::bf16_to_f32(static_cast<std::uint16_t>(raw.w & 0xFFFFu));
                dst[7] = dev::bf16_to_f32(static_cast<std::uint16_t>(raw.w >> 16));
            }
        } else {
            const int elems = 2 * head_dim;
            for (int p = 0; p < nb; ++p) {
                const int ii = i0 + p;
                int pos;
                if (ii < count * 4) {
                    const int b = sel[ii >> 2];
                    pos = b * 4 + (ii & 3);
                } else {
                    pos = tail_begin + (ii - count * 4);
                }
                const bool valid = pos >= 0 && pos < max_context;
                const int row = valid ? (cache_rows > 0 ? (pos % cache_rows) : pos) : -1;
                const bool row_ok = row >= 0 && row < max_context;
                const std::uint64_t rowoff =
                    row_ok ? (std::uint64_t(row) * kv_heads + kvh) * head_dim : 0;
                for (int e = tid; e < elems; e += int(blockDim.x)) {
                    const int side = (e >= head_dim) ? 1 : 0;
                    const int d = e - side * head_dim;
                    float val = 0.0f;
                    if (row_ok) {
                        const std::uint16_t* cache = (side == 0) ? k_cache : v_cache;
                        val = dev::bf16_to_f32(cache[rowoff + d]);
                    }
                    smem[(p * 2 + side) * head_dim + d] = val;
                }
            }
        }
        // Per-position visibility for this query row: prefix positions are visible, while
        // positions inside the verification batch are visible only when they are ancestors
        // of this row. The flag gates the shared KV consumption below for all warps.
        if (tid < nb) {
            const int ii = i0 + tid;
            int pos;
            if (ii < count * 4) {
                const int b = sel[ii >> 2];
                pos = b * 4 + (ii & 3);
            } else {
                pos = tail_begin + (ii - count * 4);
            }
            bool ok = pos >= 0 && pos < max_context;
            if (ok && pos >= pos0) {
                const int node = pos - pos0;
                ok = node < 8 && ((anc_mask >> node) & 1u) != 0;
            }
            if (ok) {
                const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
                ok = row >= 0 && row < max_context;
            }
            s_ok[tid] = ok ? 1 : 0;
        }
        __syncthreads();
        for (int p = 0; p < nb; ++p) {
            if (s_ok[p] == 0) continue;
            const float* kp = smem + (p * 2) * head_dim;
            const float* vp = smem + (p * 2 + 1) * head_dim;
            float dot = 0.0f;
#pragma unroll
            for (int c = 0; c < kMaxC; ++c) {
                const int d = c * 128 + lane * 4;
                if (c < chunks && d + 3 < head_dim) {
                    const float4 kv = *reinterpret_cast<const float4*>(kp + d);
                    dot = fmaf(qreg[c].x, kv.x, dot);
                    dot = fmaf(qreg[c].y, kv.y, dot);
                    dot = fmaf(qreg[c].z, kv.z, dot);
                    dot = fmaf(qreg[c].w, kv.w, dot);
                }
            }
            dot = dev::warp_sum_32(dot);
            const float scaled = dot * score_scale;
            if (scaled > m) {
                const float alpha = expf(m - scaled);
                l = l * alpha + 1.0f;
#pragma unroll
                for (int c = 0; c < kMaxC; ++c) {
                    const int d = c * 128 + lane * 4;
                    if (c < chunks && d + 3 < head_dim) {
                        const float4 vv = *reinterpret_cast<const float4*>(vp + d);
                        acc[c].x = fmaf(acc[c].x, alpha, vv.x);
                        acc[c].y = fmaf(acc[c].y, alpha, vv.y);
                        acc[c].z = fmaf(acc[c].z, alpha, vv.z);
                        acc[c].w = fmaf(acc[c].w, alpha, vv.w);
                    }
                }
                m = scaled;
            } else {
                const float w = expf(scaled - m);
                l += w;
#pragma unroll
                for (int c = 0; c < kMaxC; ++c) {
                    const int d = c * 128 + lane * 4;
                    if (c < chunks && d + 3 < head_dim) {
                        const float4 vv = *reinterpret_cast<const float4*>(vp + d);
                        acc[c].x = fmaf(w, vv.x, acc[c].x);
                        acc[c].y = fmaf(w, vv.y, acc[c].y);
                        acc[c].z = fmaf(w, vv.z, acc[c].z);
                        acc[c].w = fmaf(w, vv.w, acc[c].w);
                    }
                }
            }
        }
    }
    const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    float* orow = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) {
        const int d = c * 128 + lane * 4;
        if (c < chunks && d + 3 < head_dim) {
            float4 o;
            o.x = acc[c].x * inv;
            o.y = acc[c].y * inv;
            o.z = acc[c].z * inv;
            o.w = acc[c].w * inv;
            *reinterpret_cast<float4*>(orow + d) = o;
        }
    }
}

// Tree-masked QSA sparse attention for verification rows: identical to
// qsa_sparse_attention_bf16_kernel except that positions inside the verify batch are
// visible only to their descendants. `parent` is a device int array in topological
// order; a chain (parent[t] = t - 1) reproduces the causal kernel exactly.
__launch_bounds__(128) __global__ void qsa_sparse_attention_bf16_tree_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, const int* __restrict__ selected,
    const int* __restrict__ counts, const int* __restrict__ parent, int tokens, int pos0,
    int max_context, int q_heads, int kv_heads, int head_dim, int block_budget,
    float* __restrict__ out, float score_scale, int cache_rows,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens || head_dim > kMaxD) return;
    // Ancestor-or-self bitmask of this verify row (topological order, nodes <= 8).
    unsigned int anc_mask = 0;
    for (int a2 = t; a2 >= 0 && a2 < 8;) {
        anc_mask |= (1u << a2);
        a2 = parent[a2];
    }
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
    const int dr = (head_dim + 31) / 32;
    float qreg[kMaxD / 32];
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        qreg[r] = (d < head_dim) ? qvec[d] : 0.0f;
    }
    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int count = counts[t];
    const int* sel = selected + std::size_t(t) * block_budget;
    const int vt = (qpos + 1) / 4;
    const int tail_begin = vt * 4;
    const int tail_count = qpos + 1 - tail_begin;
    const int total = count * 4 + tail_count;
    for (int i = warp; i < total; i += kMaxWarps) {
        int pos;
        if (i < count * 4) {
            const int b = sel[i >> 2];
            pos = b * 4 + (i & 3);
        } else {
            pos = tail_begin + (i - count * 4);
        }
        // Tree mask: prefix positions stay visible; verify-batch positions only when
        // they are ancestors of this row.
        if (pos >= pos0) {
            const int node = pos - pos0;
            if (node >= 8 || ((anc_mask >> node) & 1u) == 0) continue;
        }
        const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
        if (pos < 0 || pos >= max_context || row < 0 || row >= max_context) continue;
        const std::uint16_t* krow =
            k_cache + (std::uint64_t(row) * kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (int r = 0; r < dr; ++r) {
            const int d = lane + 32 * r;
            if (d < head_dim) dot = fmaf(qreg[r], bf16_to_f32(krow[d]), dot);
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        const std::uint16_t* vrow =
            v_cache + (std::uint64_t(row) * kv_heads + kvh) * head_dim;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                if (d < head_dim) acc[r] = acc[r] * alpha + bf16_to_f32(vrow[d]);
            }
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                if (d < head_dim) acc[r] = fmaf(w, bf16_to_f32(vrow[d]), acc[r]);
            }
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        if (d < head_dim) part_out[warp * kMaxD + d] = acc[r];
    }
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, total);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[kMaxD / 32];
    for (int r = 0; r < dr; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
        for (int r = 0; r < dr; ++r) {
            const int d = lane + 32 * r;
            if (d < head_dim) gout[r] += scale * part_out[w * kMaxD + d];
        }
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        if (d < head_dim) ovec[d] = gout[r] * inv;
    }
}

// Sparse slab-paged BF16 attention (16-page slabs, tpp tokens per 4 KiB page).
__launch_bounds__(128) __global__ void qsa_sparse_attention_paged_kernel(
    const float* __restrict__ q, const std::uint64_t* __restrict__ page_table,
    const int* __restrict__ selected, const int* __restrict__ counts, int tokens, int pos0,
    int q_heads, int kv_heads, int head_dim, int tpp, int block_budget,
    float* __restrict__ out, float score_scale, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens || head_dim > kMaxD) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
    const int dr = (head_dim + 31) / 32;
    float qreg[kMaxD / 32];
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        qreg[r] = (d < head_dim) ? qvec[d] : 0.0f;
    }
    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int count = counts[t];
    const int* sel = selected + std::size_t(t) * block_budget;
    const int vt = (qpos + 1) / 4;
    const int tail_begin = vt * 4;
    const int tail_count = qpos + 1 - tail_begin;
    const int total = count * 4 + tail_count;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim) * 2;
    for (int i = warp; i < total; i += kMaxWarps) {
        int pos;
        if (i < count * 4) {
            const int b = sel[i >> 2];
            pos = b * 4 + (i & 3);
        } else {
            pos = tail_begin + (i - count * 4);
        }
        if (pos < 0) continue;
        const int page = pos / tpp;
        const int slot = pos - page * tpp;
        const std::uint64_t seg = page_table[page >> 4];
        if (seg == 0) continue;
        const std::uint64_t base = seg + std::uint64_t(page & 15) * 4096ull;
        const std::size_t slot_off = static_cast<std::size_t>(slot) * 2 * row_bytes;
        const auto* kbase = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(reinterpret_cast<const void*>(base)) +
            slot_off) + std::size_t(kvh) * head_dim;
        const auto* vbase = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(reinterpret_cast<const void*>(base)) +
            slot_off + row_bytes) + std::size_t(kvh) * head_dim;
        float dot = 0.0f;
        for (int r = 0; r < dr; ++r) {
            const int d = lane + 32 * r;
            if (d < head_dim) dot = fmaf(qreg[r], bf16_to_f32(kbase[d]), dot);
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                if (d < head_dim) acc[r] = acc[r] * alpha + bf16_to_f32(vbase[d]);
            }
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                if (d < head_dim) acc[r] = fmaf(w, bf16_to_f32(vbase[d]), acc[r]);
            }
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        if (d < head_dim) part_out[warp * kMaxD + d] = acc[r];
    }
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, total);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[kMaxD / 32];
    for (int r = 0; r < dr; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
        for (int r = 0; r < dr; ++r) {
            const int d = lane + 32 * r;
            if (d < head_dim) gout[r] += scale * part_out[w * kMaxD + d];
        }
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        if (d < head_dim) ovec[d] = gout[r] * inv;
    }
}

// Sparse per-page paged BF16 attention (page_table[logical_page] = page device address).
__launch_bounds__(128) __global__ void qsa_sparse_attention_paged_page_kernel(
    const float* __restrict__ q, const std::uint64_t* __restrict__ page_table,
    const int* __restrict__ selected, const int* __restrict__ counts, int tokens, int pos0,
    int q_heads, int kv_heads, int head_dim, int tpp, int block_budget,
    float* __restrict__ out, float score_scale, int cache_rows,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens || head_dim > kMaxD) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
    const int dr = (head_dim + 31) / 32;
    float qreg[kMaxD / 32];
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        qreg[r] = (d < head_dim) ? qvec[d] : 0.0f;
    }
    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int count = counts[t];
    const int* sel = selected + std::size_t(t) * block_budget;
    const int vt = (qpos + 1) / 4;
    const int tail_begin = vt * 4;
    const int tail_count = qpos + 1 - tail_begin;
    const int total = count * 4 + tail_count;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim) * 2;
    for (int i = warp; i < total; i += kMaxWarps) {
        int pos;
        if (i < count * 4) {
            const int b = sel[i >> 2];
            pos = b * 4 + (i & 3);
        } else {
            pos = tail_begin + (i - count * 4);
        }
        if (pos < 0) continue;
        const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
        const int page = row / tpp;
        const int slot = row - page * tpp;
        const std::uint64_t base = page_table[page];
        if (base == 0) continue;
        const std::size_t slot_off = static_cast<std::size_t>(slot) * 2 * row_bytes;
        const auto* kbase = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(reinterpret_cast<const void*>(base)) +
            slot_off) + std::size_t(kvh) * head_dim;
        const auto* vbase = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(reinterpret_cast<const void*>(base)) +
            slot_off + row_bytes) + std::size_t(kvh) * head_dim;
        float dot = 0.0f;
        for (int r = 0; r < dr; ++r) {
            const int d = lane + 32 * r;
            if (d < head_dim) dot = fmaf(qreg[r], bf16_to_f32(kbase[d]), dot);
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                if (d < head_dim) acc[r] = acc[r] * alpha + bf16_to_f32(vbase[d]);
            }
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                if (d < head_dim) acc[r] = fmaf(w, bf16_to_f32(vbase[d]), acc[r]);
            }
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        if (d < head_dim) part_out[warp * kMaxD + d] = acc[r];
    }
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, total);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[kMaxD / 32];
    for (int r = 0; r < dr; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
        for (int r = 0; r < dr; ++r) {
            const int d = lane + 32 * r;
            if (d < head_dim) gout[r] += scale * part_out[w * kMaxD + d];
        }
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        if (d < head_dim) ovec[d] = gout[r] * inv;
    }
}

// Sparse QSA attention over rotated 4/8-bit quantized KV caches (same data/scale layout
// and FWHT rotation as ops::ggml::kv_store_rot/attention_gqa_rot_f32).
template <int R>
__device__ __forceinline__ void qsa_rot_fwht(float (&v)[R], int lane) {
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float own = v[r];
            const float peer = __shfl_xor(own, stride, 32);
            v[r] = ((lane & stride) == 0) ? (own + peer) : (peer - own);
        }
    }
#pragma unroll
    for (int span = 1; span < R; span <<= 1) {
#pragma unroll
        for (int base = 0; base < R; base += 2 * span) {
#pragma unroll
            for (int off = 0; off < span; ++off) {
                const float lo = v[base + off];
                const float hi = v[base + off + span];
                v[base + off] = lo + hi;
                v[base + off + span] = lo - hi;
            }
        }
    }
    const float inv = (R == 8) ? 0.0625f : rsqrtf(float(32 * R));
#pragma unroll
    for (int r = 0; r < R; ++r) v[r] *= inv;
}

template <int R, int Bits>
__device__ __forceinline__ constexpr int qsa_rot_head_bytes() {
    return R * (Bits * 4);
}

template <int R, int Bits>
__device__ __forceinline__ std::size_t qsa_rot_data_bytes(int rows, int kv_heads) {
    return (std::size_t(rows) * std::size_t(kv_heads) *
                std::size_t(qsa_rot_head_bytes<R, Bits>()) +
            3u) &
           ~std::size_t(3u);
}

template <int Bits>
__device__ __forceinline__ float qsa_rot_load(const std::uint8_t* data,
                                              const std::uint8_t* scales, int r, int lane) {
    if constexpr (Bits == 2) {
        const std::uint8_t byte = data[r * 8 + (lane >> 2)];
        const int code = (byte >> ((lane & 3) * 2)) & 3;
        return (static_cast<float>(code) - 1.5f) *
               bf16_to_f32(reinterpret_cast<const std::uint16_t*>(scales)[r]);
    } else if constexpr (Bits == 4) {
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

template <int R, int KBits, int VBits>
__launch_bounds__(128) __global__ void qsa_sparse_attention_rot_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, const int* __restrict__ selected,
    const int* __restrict__ counts, int tokens, int pos0, int max_context, int q_heads,
    int kv_heads, int block_budget, float* __restrict__ out, float score_scale,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    constexpr int kD = R * 32;
    constexpr int kDataHead = qsa_rot_head_bytes<R, KBits>();
    constexpr int vDataHead = qsa_rot_head_bytes<R, VBits>();
    constexpr int kScaleHead = (KBits == 2 || KBits == 4) ? R * 2 : R * 4;
    constexpr int vScaleHead = (VBits == 2 || VBits == 4) ? R * 2 : R * 4;
    constexpr bool kKivi = (KBits == 130 && (VBits == 131 || VBits == 132));
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    // KIVI stores its codes in the unrotated domain (kv_store_kivi), unlike the ROT cache.
    if constexpr (!kKivi) qsa_rot_fwht<R>(qreg, lane);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int count = counts[t];
    const int* sel = selected + std::size_t(t) * block_budget;
    const int vt = (qpos + 1) / 4;
    const int tail_begin = vt * 4;
    const int tail_count = qpos + 1 - tail_begin;
    const int total = count * 4 + tail_count;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::size_t k_data_bytes = qsa_rot_data_bytes<R, KBits>(rows, kv_heads);
    const std::size_t v_data_bytes = qsa_rot_data_bytes<R, VBits>(rows, kv_heads);
    const std::uint8_t* k_scales = k_cache + k_data_bytes;
    const std::uint8_t* v_scales = v_cache + v_data_bytes;
    // KIVI layout (shared with kv_store_kivi and the generic attention): a 32-token FP32
    // window at the front, then packed 2-bit K/V and their scales.
    const int pos_total = pos0 + tokens;
    const std::size_t elems = std::size_t(kv_heads) * kD;
    std::size_t k_pack_off = 0, k_sc_off = 0, v_sc_off = 0;
    if constexpr (kKivi) {
        k_pack_off = kivi::align256(kivi::win_bytes(kv_heads, kD));
        k_sc_off = kivi::align256(k_pack_off + kivi::pack_bytes(rows, kv_heads, kD));
        v_sc_off = kivi::align256(
            k_pack_off + (VBits == 132 ? kivi::v1_pack_bytes(rows, kv_heads, kD)
                                      : kivi::pack_bytes(rows, kv_heads, kD)));
    }
    const float* k_win = reinterpret_cast<const float*>(k_cache);
    const float* v_win = reinterpret_cast<const float*>(v_cache);
    const std::uint8_t* k_pack = k_cache + k_pack_off;
    const std::uint8_t* v_pack = v_cache + k_pack_off;
    const float* k_sc = reinterpret_cast<const float*>(k_cache + k_sc_off);
    const float* v_sc = reinterpret_cast<const float*>(v_cache + v_sc_off);
    for (int i = warp; i < total; i += kMaxWarps) {
        int pos;
        if (i < count * 4) {
            const int b = sel[i >> 2];
            pos = b * 4 + (i & 3);
        } else {
            pos = tail_begin + (i - count * 4);
        }
        if (pos < 0 || pos >= max_context) continue;
        const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
        if (row < 0 || row >= rows) continue;
        const std::size_t head_index =
            std::size_t(row) * std::size_t(kv_heads) + std::size_t(kvh);
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(kDataHead);
        const std::uint8_t* kscale = k_scales + head_index * std::size_t(kScaleHead);
        float dot = 0.0f;
        if constexpr (kKivi) {
            if ((pos + kivi::kWindow) > pos_total) {
                const float* kw = k_win + std::size_t(pos % kivi::kWindow) * elems +
                                  std::size_t(kvh) * kD;
#pragma unroll
                for (int r = 0; r < R; ++r) dot = fmaf(qreg[r], kw[lane + 32 * r], dot);
            } else {
                const int kgroup = row / kivi::kGroup;
                const std::uint8_t* kbytes =
                    k_pack + std::size_t(row) * kv_heads * (kD / 4) +
                    std::size_t(kvh) * (kD / 4);
                const float* kscale2 =
                    k_sc + (std::size_t(kgroup) * kv_heads + kvh) * kD * 2;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int d = lane + 32 * r;
                    const unsigned code = (kbytes[d >> 2] >> (2 * (d & 3))) & 3u;
                    dot = fmaf(qreg[r], float(code) * kscale2[d * 2] + kscale2[d * 2 + 1],
                               dot);
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r)
                dot = fmaf(qreg[r], qsa_rot_load<KBits>(kdata, kscale, r, lane), dot);
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        const std::uint8_t* vdata = v_cache + head_index * std::size_t(vDataHead);
        const std::uint8_t* vscale = v_scales + head_index * std::size_t(vScaleHead);
        float vv[R];
        if constexpr (kKivi) {
            if ((pos + kivi::kWindow) > pos_total) {
                const float* vw = v_win + std::size_t(pos % kivi::kWindow) * elems +
                                  std::size_t(kvh) * kD;
#pragma unroll
                for (int r = 0; r < R; ++r) vv[r] = vw[lane + 32 * r];
            } else {
                const float* vscale2 =
                    v_sc + (std::size_t(row) * kv_heads + kvh) * (kD / 32) * 2;
                if constexpr (VBits == 132) {
                    const unsigned* vwords = reinterpret_cast<const unsigned*>(
                        v_pack + (std::size_t(row) * kv_heads + kvh) * (kD / 8));
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        vv[r] = float((vwords[r] >> lane) & 1u) * vscale2[r * 2] +
                                vscale2[r * 2 + 1];
                } else {
                    const std::uint8_t* vbytes =
                        v_pack + std::size_t(row) * kv_heads * (kD / 4) +
                        kvh * (kD / 4);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int d = lane + 32 * r;
                        const unsigned code = (vbytes[d >> 2] >> (2 * (d & 3))) & 3u;
                        vv[r] = float(code) * vscale2[r * 2] + vscale2[r * 2 + 1];
                    }
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r)
                vv[r] = qsa_rot_load<VBits>(vdata, vscale, r, lane);
        }
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, total);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    if constexpr (!kKivi) qsa_rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

// Sparse QSA attention over the per-(row, kv_head) INT8 cache layout of
// ops::ggml::kv_store_int8 (aligned int8 data then FP32 per-row scales).
template <int R>
__launch_bounds__(128) __global__ void qsa_sparse_attention_int8_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, const int* __restrict__ selected,
    const int* __restrict__ counts, int tokens, int pos0, int max_context, int q_heads,
    int kv_heads, int block_budget, float* __restrict__ out, float score_scale,
    int cache_rows, const int* __restrict__ parent, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    constexpr int kD = R * 32;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int count = counts[t];
    const int* sel = selected + std::size_t(t) * block_budget;
    const int vt = (qpos + 1) / 4;
    const int tail_begin = vt * 4;
    const int tail_count = qpos + 1 - tail_begin;
    const int total = count * 4 + tail_count;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::uint64_t data_bytes =
        (std::uint64_t(rows) * std::uint64_t(kv_heads) * std::uint64_t(kD) + 3ull) & ~3ull;
    const float* k_scales = reinterpret_cast<const float*>(k_cache + data_bytes);
    const float* v_scales = reinterpret_cast<const float*>(v_cache + data_bytes);
    for (int i = warp; i < total; i += kMaxWarps) {
        int pos;
        if (i < count * 4) {
            const int b = sel[i >> 2];
            pos = b * 4 + (i & 3);
        } else {
            pos = tail_begin + (i - count * 4);
        }
        if (pos < 0 || pos >= max_context) continue;
        // Optional verification tree: inside the verify batch only ancestors are visible
        // (a chain parent array reproduces the causal kernel exactly).
        if (parent != nullptr && pos >= pos0) {
            const int node = pos - pos0;
            bool vis = false;
            for (int a2 = t; a2 >= 0 && a2 < 8; a2 = parent[a2])
                if (a2 == node) {
                    vis = true;
                    break;
                }
            if (!vis) continue;
        }
        const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
        if (row < 0 || row >= rows) continue;
        const std::size_t kvrow =
            std::size_t(row) * std::size_t(kv_heads) + std::size_t(kvh);
        const std::int8_t* krow =
            reinterpret_cast<const std::int8_t*>(k_cache) + kvrow * std::size_t(kD);
        const std::int8_t* vrow =
            reinterpret_cast<const std::int8_t*>(v_cache) + kvrow * std::size_t(kD);
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) dot = fmaf(qreg[r], float(krow[lane + 32 * r]), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale * k_scales[kvrow];
        const float vscale = v_scales[kvrow];
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r)
                acc[r] = acc[r] * alpha + float(vrow[lane + 32 * r]) * vscale;
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            const float wv = w * vscale;
#pragma unroll
            for (int r = 0; r < R; ++r)
                acc[r] = fmaf(wv, float(vrow[lane + 32 * r]), acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, total);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

/**
 * @brief Grouped GQA QSA sparse attention for INT8 KV caches.
 *
 * One workgroup per (token, KV head); each warp owns one query head of that KV group.
 * Selected key rows and their int8 scales are staged once into shared memory in batches, so
 * all query heads in the KV group reuse each staged row instead of re-reading it from global
 * memory. Supports the optional verification tree (`parent`), where verify-batch positions
 * are visible only to descendants.
 */
template <int R>
__launch_bounds__(1024) __global__ void qsa_sparse_attention_int8_grouped_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, const int* __restrict__ selected,
    const int* __restrict__ counts, int tokens, int pos0, int max_context, int q_heads,
    int kv_heads, int block_budget, float* __restrict__ out, float score_scale,
    int cache_rows, const int* __restrict__ parent, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kD = R * 32;
    constexpr int kBatch = 16;
    __shared__ std::int8_t sk[kBatch * kD];
    __shared__ std::int8_t sv[kBatch * kD];
    __shared__ float sks[kBatch];
    __shared__ float svs[kBatch];
    __shared__ int s_pos[kBatch];
    const int task = int(blockIdx.x);
    const int t = task / kv_heads;
    const int kvh = task - t * kv_heads;
    if (t >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_per_kv = q_heads / kv_heads;
    const bool active = warp < q_per_kv;
    const int qh = kvh * q_per_kv + warp;
    const int qpos = pos0 + t;
    const int count = counts[t];
    const int* sel = selected + std::size_t(t) * block_budget;
    const int vt = (qpos + 1) / 4;
    const int tail_begin = vt * 4;
    const int tail_count = qpos + 1 - tail_begin;
    const int total = count * 4 + tail_count;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::uint64_t data_bytes =
        (std::uint64_t(rows) * std::uint64_t(kv_heads) * std::uint64_t(kD) + 3ull) & ~3ull;
    const float* k_scales = reinterpret_cast<const float*>(k_cache + data_bytes);
    const float* v_scales = reinterpret_cast<const float*>(v_cache + data_bytes);
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = 0.0f;
    if (active) {
        const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
        for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    }
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (int i0 = 0; i0 < total; i0 += kBatch) {
        __syncthreads();
        const int nb = min(kBatch, total - i0);
        if (tid < nb) {
            const int ii = i0 + tid;
            int pos;
            if (ii < count * 4) {
                const int b = sel[ii >> 2];
                pos = b * 4 + (ii & 3);
            } else {
                pos = tail_begin + (ii - count * 4);
            }
            bool ok = pos >= 0 && pos < max_context;
            if (ok && parent != nullptr && pos >= pos0) {
                const int node = pos - pos0;
                bool vis = false;
                for (int a2 = t; a2 >= 0 && a2 < 8; a2 = parent[a2]) {
                    if (a2 == node) {
                        vis = true;
                        break;
                    }
                }
                ok = vis;
            }
            if (ok) {
                const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
                ok = row >= 0 && row < rows;
            }
            s_pos[tid] = ok ? pos : -1;
        }
        __syncthreads();
        const int elems = nb * kD;
        for (int idx = tid; idx < elems; idx += int(blockDim.x)) {
            const int p = idx / kD;
            const int d = idx - p * kD;
            const int pos = s_pos[p];
            if (pos < 0) {
                sk[idx] = 0;
                sv[idx] = 0;
            } else {
                const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
                const std::size_t kvrow =
                    std::size_t(row) * std::size_t(kv_heads) + std::size_t(kvh);
                sk[idx] =
                    reinterpret_cast<const std::int8_t*>(k_cache)[kvrow * kD + d];
                sv[idx] =
                    reinterpret_cast<const std::int8_t*>(v_cache)[kvrow * kD + d];
            }
        }
        if (tid < nb) {
            const int pos = s_pos[tid];
            if (pos < 0) {
                sks[tid] = 0.0f;
                svs[tid] = 0.0f;
            } else {
                const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
                const std::size_t kvrow =
                    std::size_t(row) * std::size_t(kv_heads) + std::size_t(kvh);
                sks[tid] = k_scales[kvrow];
                svs[tid] = v_scales[kvrow];
            }
        }
        __syncthreads();
        if (active) {
            for (int p = 0; p < nb; ++p) {
                if (s_pos[p] < 0) continue;
                float dot = 0.0f;
#pragma unroll
                for (int r = 0; r < R; ++r)
                    dot = fmaf(qreg[r], float(sk[p * kD + lane + 32 * r]), dot);
                dot = warp_sum_32(dot);
                const float scaled = dot * score_scale * sks[p];
                const float vscale = svs[p];
                if (scaled > m) {
                    const float alpha = expf(m - scaled);
                    l = l * alpha + 1.0f;
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        acc[r] = acc[r] * alpha +
                                 float(sv[p * kD + lane + 32 * r]) * vscale;
                    m = scaled;
                } else {
                    const float w = expf(scaled - m);
                    l += w;
                    const float wv = w * vscale;
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        acc[r] = fmaf(wv, float(sv[p * kD + lane + 32 * r]), acc[r]);
                }
            }
        }
    }
    if (active) {
        const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
        float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
        for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = acc[r] * inv;
    }
}

// ---------------------------------------------------------------------------
// Sparse QSA attention over the remaining flat ops::ggml::kv_store_rot codecs:
// NVFP4/FlagRot (K 16/32/96, V 16), QJL-corrected NVFP4 K (64/16), SAW-INT4
// (48/48) and KVLinC 2-bit (128/128 and 129/128 with QJL). Each kernel mirrors the
// dense decoder arithmetic but visits only the selected 4-token blocks plus the
// query's own tail block, splitting rows across four warps like the BF16 sparse kernel.
// ---------------------------------------------------------------------------
__device__ __forceinline__ std::size_t qsa_nvfp4_data_bytes(int rows, int kv_heads,
                                                             int r_count) {
    return (std::size_t(rows) * std::size_t(kv_heads) * std::size_t(r_count) * 16u + 3u) &
           ~std::size_t(3u);
}

__device__ __forceinline__ float qsa_nvfp4_value(const std::uint8_t* data,
                                                 const std::uint8_t* scales, int r,
                                                 int lane) {
    const std::uint8_t byte = data[r * 16 + (lane >> 1)];
    const unsigned nib = (lane & 1) ? (unsigned(byte) >> 4) : (unsigned(byte) & 0xFu);
    const unsigned raw = scales[2 * r + (lane >> 4)];
    const unsigned sc = raw & 0x7Fu;
    if (sc == 0u) return 0.0f;
    return ::rocminfer::ops::ggml::nvfp4_e2m1(nib) *
           ::rocminfer::ops::ggml::nvfp4_ue4m3(sc);
}

template <int R, bool FlagRotK>
__launch_bounds__(128) __global__ void qsa_sparse_attention_nvfp4_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, const int* __restrict__ selected,
    const int* __restrict__ counts, int tokens, int pos0, int max_context, int q_heads,
    int kv_heads, int block_budget, float* __restrict__ out, float score_scale,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    constexpr int kD = R * 32;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::size_t data_bytes = qsa_nvfp4_data_bytes(rows, kv_heads, R);
    const auto* kscales_base = k_cache + data_bytes;
    const auto* vscales_base = v_cache + data_bytes;
    float q_plain[R];
    float q_whole[R];
    float q_h32[R];
#pragma unroll
    for (int r = 0; r < R; ++r) q_plain[r] = qvec[lane + 32 * r];
#pragma unroll
    for (int r = 0; r < R; ++r) q_whole[r] = q_plain[r];
    qsa_rot_fwht<R>(q_whole, lane);
    if constexpr (FlagRotK) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float hv[1] = {q_plain[r]};
            qsa_rot_fwht<1>(hv, lane);
            q_h32[r] = hv[0];
        }
    }
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int count = counts[t];
    const int* sel = selected + std::size_t(t) * block_budget;
    const int vt = (qpos + 1) / 4;
    const int tail_begin = vt * 4;
    const int tail_count = qpos + 1 - tail_begin;
    const int total = count * 4 + tail_count;
    for (int i = warp; i < total; i += kMaxWarps) {
        int pos;
        if (i < count * 4) {
            const int b = sel[i >> 2];
            pos = b * 4 + (i & 3);
        } else {
            pos = tail_begin + (i - count * 4);
        }
        if (pos < 0 || pos >= max_context) continue;
        const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
        if (row < 0 || row >= rows) continue;
        const std::size_t head_index =
            std::size_t(row) * std::size_t(kv_heads) + std::size_t(kvh);
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(R * 16);
        const std::uint8_t* kscale = kscales_base + head_index * std::size_t(R * 2);
        bool whole_flag = false;
        if constexpr (FlagRotK) whole_flag = (kscale[2 * R - 1] & 0x80u) != 0;
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float kv = qsa_nvfp4_value(kdata, kscale, r, lane);
            float qv = q_whole[r];
            if constexpr (FlagRotK) {
                if (!whole_flag) {
                    const bool piece_flag = (kscale[2 * r] & 0x80u) != 0;
                    qv = piece_flag ? q_h32[r] : q_plain[r];
                }
            }
            dot = fmaf(qv, kv, dot);
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        const std::uint8_t* vdata = v_cache + head_index * std::size_t(R * 16);
        const std::uint8_t* vscale = vscales_base + head_index * std::size_t(R * 2);
        float vv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vv[r] = qsa_nvfp4_value(vdata, vscale, r, lane);
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, total);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    qsa_rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

__device__ __forceinline__ float qsa_qjl_sign(int d, int h) {
    unsigned x = (static_cast<unsigned>(d) + 1u) * 0x9E3779B1u ^
                 (static_cast<unsigned>(h) + 1u) * 0x85EBCA6Bu;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return (x & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ std::size_t qsa_qjl_signs_off(int rows, int kv_heads,
                                                          int r_count) {
    const std::size_t scales = std::size_t(rows) * std::size_t(kv_heads) *
                               std::size_t(r_count) * 2u;
    return (qsa_nvfp4_data_bytes(rows, kv_heads, r_count) + scales + 3u) &
           ~std::size_t(3u);
}

__device__ __forceinline__ std::size_t qsa_qjl_norms_off(int rows, int kv_heads,
                                                          int r_count) {
    const std::size_t signs = std::size_t(rows) * std::size_t(kv_heads) *
                              std::size_t(r_count) * 4u;
    return (qsa_qjl_signs_off(rows, kv_heads, r_count) + signs + 3u) & ~std::size_t(3u);
}

template <int R>
__launch_bounds__(128) __global__ void qsa_sparse_attention_nvfp4_qjl_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, const int* __restrict__ selected,
    const int* __restrict__ counts, int tokens, int pos0, int max_context, int q_heads,
    int kv_heads, int block_budget, float* __restrict__ out, float score_scale,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    constexpr int kD = R * 32;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::size_t data_bytes = qsa_nvfp4_data_bytes(rows, kv_heads, R);
    const std::size_t signs_off = qsa_qjl_signs_off(rows, kv_heads, R);
    const std::size_t norms_off = qsa_qjl_norms_off(rows, kv_heads, R);
    const auto* kscales_base = k_cache + data_bytes;
    const auto* vscales_base = v_cache + data_bytes;
    const auto* ksigns_base = reinterpret_cast<const std::uint32_t*>(k_cache + signs_off);
    const auto* knorms_base = reinterpret_cast<const float*>(k_cache + norms_off);
    float q_whole[R];
    float q_sq[R];
#pragma unroll
    for (int r = 0; r < R; ++r) q_whole[r] = qvec[lane + 32 * r];
    qsa_rot_fwht<R>(q_whole, lane);
#pragma unroll
    for (int r = 0; r < R; ++r) q_sq[r] = q_whole[r] * qsa_qjl_sign(lane + 32 * r, kvh);
    qsa_rot_fwht<R>(q_sq, lane);
    const float qjl_factor = 1.2533141373155f * rsqrtf(float(32 * R));
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int count = counts[t];
    const int* sel = selected + std::size_t(t) * block_budget;
    const int vt = (qpos + 1) / 4;
    const int tail_begin = vt * 4;
    const int tail_count = qpos + 1 - tail_begin;
    const int total = count * 4 + tail_count;
    for (int i = warp; i < total; i += kMaxWarps) {
        int pos;
        if (i < count * 4) {
            const int b = sel[i >> 2];
            pos = b * 4 + (i & 3);
        } else {
            pos = tail_begin + (i - count * 4);
        }
        if (pos < 0 || pos >= max_context) continue;
        const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
        if (row < 0 || row >= rows) continue;
        const std::size_t head_index =
            std::size_t(row) * std::size_t(kv_heads) + std::size_t(kvh);
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(R * 16);
        const std::uint8_t* kscale = kscales_base + head_index * std::size_t(R * 2);
        const std::uint32_t* sign_words = ksigns_base + head_index * std::size_t(R);
        float base_dot = 0.0f;
        float corr_dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            base_dot = fmaf(q_whole[r], qsa_nvfp4_value(kdata, kscale, r, lane), base_dot);
            const float sgn = ((sign_words[r] >> lane) & 1u) ? 1.0f : -1.0f;
            corr_dot = fmaf(q_sq[r], sgn, corr_dot);
        }
        base_dot = warp_sum_32(base_dot);
        corr_dot = warp_sum_32(corr_dot);
        const float norm = knorms_base[head_index];
        const float scaled = (base_dot + qjl_factor * norm * corr_dot) * score_scale;
        const std::uint8_t* vdata = v_cache + head_index * std::size_t(R * 16);
        const std::uint8_t* vscale = vscales_base + head_index * std::size_t(R * 2);
        float vv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vv[r] = qsa_nvfp4_value(vdata, vscale, r, lane);
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, total);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    qsa_rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

template <int R>
__device__ __forceinline__ void qsa_saw_rotate(float (&v)[R], int lane) {
#pragma unroll
    for (int base = 0; base < R; base += 4) {
        float sub[4] = {v[base], v[base + 1], v[base + 2], v[base + 3]};
        qsa_rot_fwht<4>(sub, lane);
        v[base] = sub[0];
        v[base + 1] = sub[1];
        v[base + 2] = sub[2];
        v[base + 3] = sub[3];
    }
}

__device__ __forceinline__ std::size_t qsa_saw_data_bytes(int rows, int kv_heads,
                                                           int r_count) {
    return (std::size_t(rows) * std::size_t(kv_heads) * std::size_t(r_count) * 16u + 3u) &
           ~std::size_t(3u);
}

__device__ __forceinline__ float qsa_saw_decode(const std::uint8_t* data, int r, int lane,
                                                float scale, float zero) {
    const std::uint8_t byte = data[r * 16 + (lane >> 1)];
    const unsigned nib = (lane & 1) ? (unsigned(byte) >> 4) : (unsigned(byte) & 0xFu);
    return fmaf(float(nib), scale, zero);
}

template <int R>
__launch_bounds__(128) __global__ void qsa_sparse_attention_saw_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, const int* __restrict__ selected,
    const int* __restrict__ counts, int tokens, int pos0, int max_context, int q_heads,
    int kv_heads, int block_budget, float* __restrict__ out, float score_scale,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    constexpr int kD = R * 32;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::size_t data_bytes = qsa_saw_data_bytes(rows, kv_heads, R);
    const auto* ktails = reinterpret_cast<const float*>(k_cache + data_bytes);
    const auto* vtails = reinterpret_cast<const float*>(v_cache + data_bytes);
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    qsa_saw_rotate<R>(qreg, lane);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int count = counts[t];
    const int* sel = selected + std::size_t(t) * block_budget;
    const int vt = (qpos + 1) / 4;
    const int tail_begin = vt * 4;
    const int tail_count = qpos + 1 - tail_begin;
    const int total = count * 4 + tail_count;
    for (int i = warp; i < total; i += kMaxWarps) {
        int pos;
        if (i < count * 4) {
            const int b = sel[i >> 2];
            pos = b * 4 + (i & 3);
        } else {
            pos = tail_begin + (i - count * 4);
        }
        if (pos < 0 || pos >= max_context) continue;
        const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
        if (row < 0 || row >= rows) continue;
        const std::size_t head_index =
            std::size_t(row) * std::size_t(kv_heads) + std::size_t(kvh);
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(R * 16);
        const float ks = ktails[head_index * 2u];
        const float kz = ktails[head_index * 2u + 1u];
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r)
            dot = fmaf(qreg[r], qsa_saw_decode(kdata, r, lane, ks, kz), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        const std::uint8_t* vdata = v_cache + head_index * std::size_t(R * 16);
        const float vs = vtails[head_index * 2u];
        const float vz = vtails[head_index * 2u + 1u];
        float vv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vv[r] = qsa_saw_decode(vdata, r, lane, vs, vz);
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, total);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    qsa_saw_rotate<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

constexpr int qsa_kvlinc_group = 128;

__device__ __forceinline__ std::size_t qsa_kvlinc_data_bytes(int rows, int h, int d) {
    return std::size_t(rows) * std::size_t(h) * std::size_t(d / 4);
}

__device__ __forceinline__ std::size_t qsa_kvlinc_k_scale_bytes(int rows, int h, int d) {
    const int ng = (rows + qsa_kvlinc_group - 1) / qsa_kvlinc_group;
    return std::size_t(ng) * std::size_t(h) * std::size_t(d) * 4u;
}

__device__ __forceinline__ std::size_t qsa_kvlinc_v_scale_bytes(int rows, int h, int d) {
    return std::size_t(rows) * std::size_t(h) * std::size_t(d / 128) * 4u;
}

__device__ __forceinline__ std::size_t qsa_kvlinc_scales_off(int rows, int h, int d) {
    return (qsa_kvlinc_data_bytes(rows, h, d) + 3u) & ~std::size_t(3u);
}

__device__ __forceinline__ std::size_t qsa_kvlinc_tail_off(int rows, int h, int d) {
    const std::size_t ks = qsa_kvlinc_k_scale_bytes(rows, h, d);
    const std::size_t vs = qsa_kvlinc_v_scale_bytes(rows, h, d);
    const std::size_t sm = ks > vs ? ks : vs;
    return (qsa_kvlinc_scales_off(rows, h, d) + sm + 3u) & ~std::size_t(3u);
}

__device__ __forceinline__ std::size_t qsa_kvlinc_total_bytes(int rows, int h, int d) {
    return qsa_kvlinc_tail_off(rows, h, d) +
           std::size_t(qsa_kvlinc_group) * std::size_t(h) * std::size_t(d) * 2u;
}

template <int R, bool Qjl>
__launch_bounds__(128) __global__ void qsa_sparse_attention_kvlinc_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, const int* __restrict__ selected,
    const int* __restrict__ counts, int tokens, int pos0, int max_context, int q_heads,
    int kv_heads, int block_budget, float* __restrict__ out, float score_scale,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    constexpr int kD = R * 32;
    constexpr int kNCG = R / 4;
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int H = kv_heads;
    const int gsize = q_heads / kv_heads;
    const int kvh = qh / gsize;
    const int rows = max_context;
    const int words = 2 * R;
    const int completed = ((pos0 + tokens) / qsa_kvlinc_group) * qsa_kvlinc_group;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const std::size_t scales_off = qsa_kvlinc_scales_off(rows, H, kD);
    const std::size_t tail_off = qsa_kvlinc_tail_off(rows, H, kD);
    const auto* kdata = reinterpret_cast<const std::uint32_t*>(k_cache);
    const auto* vdata = reinterpret_cast<const std::uint32_t*>(v_cache);
    const auto* kscales = reinterpret_cast<const std::uint16_t*>(k_cache + scales_off);
    const auto* vscales = reinterpret_cast<const std::uint16_t*>(v_cache + scales_off);
    const auto* ktail = reinterpret_cast<const std::uint16_t*>(k_cache + tail_off);
    const auto* vtail = reinterpret_cast<const std::uint16_t*>(v_cache + tail_off);
    const auto* signs_base = reinterpret_cast<const std::uint32_t*>(
        k_cache + qsa_kvlinc_total_bytes(rows, H, kD));
    const auto* norms_base = reinterpret_cast<const float*>(
        k_cache + qsa_kvlinc_total_bytes(rows, H, kD) + std::size_t(rows) * H * R * 4u);
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    float qsq[R];
    if constexpr (Qjl) {
#pragma unroll
        for (int r = 0; r < R; ++r) qsq[r] = qreg[r] * qsa_qjl_sign(32 * r + lane, kvh);
        qsa_rot_fwht<R>(qsq, lane);
    }
    const float qjl_factor = 1.2533141373155f * rsqrtf(float(32 * R));
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int count = counts[t];
    const int* sel = selected + std::size_t(t) * block_budget;
    const int vt = (qpos + 1) / 4;
    const int tail_begin = vt * 4;
    const int tail_count = qpos + 1 - tail_begin;
    const int total = count * 4 + tail_count;
    for (int i = warp; i < total; i += kMaxWarps) {
        int pos;
        if (i < count * 4) {
            const int b = sel[i >> 2];
            pos = b * 4 + (i & 3);
        } else {
            pos = tail_begin + (i - count * 4);
        }
        if (pos < 0 || pos >= max_context) continue;
        const int s = pos;
        const bool quant = s < completed;
        float dot = 0.0f;
        float corr = 0.0f;
        if (quant) {
            const int g = s >> 7;
            const std::uint32_t* kw =
                kdata + (std::size_t(s) * H + kvh) * std::size_t(words);
            float kscale[R];
            float kzero[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const std::size_t sidx =
                    (((std::size_t(g) * H + kvh) * kD + std::size_t(32 * r + lane)) * 2u);
                kscale[r] = fp16_to_f32(kscales[sidx]);
                kzero[r] = fp16_to_f32(kscales[sidx + 1u]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const std::uint32_t word = kw[2 * r + (lane >> 4)];
                const unsigned qc = (word >> (2 * (lane & 15))) & 3u;
                dot = fmaf(qreg[r], float(qc) * kscale[r] + kzero[r], dot);
            }
            if constexpr (Qjl) {
                const std::uint32_t* sw =
                    signs_base + (std::size_t(s) * H + kvh) * R;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float sgn = ((sw[r] >> lane) & 1u) ? 1.0f : -1.0f;
                    corr = fmaf(qsq[r], sgn, corr);
                }
            }
        } else {
            const int slot = s % qsa_kvlinc_group;
            const std::uint16_t* kt = ktail + (std::size_t(slot) * H + kvh) * kD;
#pragma unroll
            for (int r = 0; r < R; ++r)
                dot = fmaf(qreg[r], fp16_to_f32(kt[32 * r + lane]), dot);
        }
        float dot_sum = warp_sum_32(dot);
        if constexpr (Qjl) {
            if (quant) {
                const float corr_sum = warp_sum_32(corr);
                const float norm = norms_base[std::size_t(s) * H + kvh];
                dot_sum += qjl_factor * norm * corr_sum;
            }
        }
        const float scaled = dot_sum * score_scale;
        float vv[R];
        if (quant) {
            const std::uint32_t* vw =
                vdata + (std::size_t(s) * H + kvh) * std::size_t(words);
            float vs[kNCG];
            float vz[kNCG];
#pragma unroll
            for (int cg = 0; cg < kNCG; ++cg) {
                const std::size_t sidx =
                    ((std::size_t(s) * H + kvh) * kNCG + std::size_t(cg)) * 2u;
                vs[cg] = fp16_to_f32(vscales[sidx]);
                vz[cg] = fp16_to_f32(vscales[sidx + 1u]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const std::uint32_t word = vw[2 * r + (lane >> 4)];
                const unsigned qc = (word >> (2 * (lane & 15))) & 3u;
                const int cg = r >> 2;
                vv[r] = float(qc) * vs[cg] + vz[cg];
            }
        } else {
            const int slot = s % qsa_kvlinc_group;
            const std::uint16_t* vt = vtail + (std::size_t(slot) * H + kvh) * kD;
#pragma unroll
            for (int r = 0; r < R; ++r) vv[r] = fp16_to_f32(vt[32 * r + lane]);
        }
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, total);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    qsa_rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

// ---------------------------------------------------------------------------
// Paged ROT KV cache: 4 KiB pages hold `tpp` token slots in a token-major slot
// layout shared by dense, MTP and sparse-QSA attention. Per token slot:
//   K data [H][R*KBits*4 bytes], V data [H][R*VBits*4 bytes],
//   align4 K scales [H][R*(Bits<=4 ? 2 : 4) bytes],
//   align4 V scales [H][R*(Bits<=4 ? 2 : 4) bytes].
// `per_page` selects table[page] (host-backed evict pool) vs 16-page slab
// table[page>>4] + (page&15)*4096 (lazily allocated shared slabs).
// ---------------------------------------------------------------------------
template <int R, int Bits>
__device__ __forceinline__ constexpr std::size_t qsa_paged_rot_head_data_bytes() {
    return std::size_t(R) * std::size_t(Bits * 4);
}

template <int R, int Bits>
__device__ __forceinline__ constexpr std::size_t qsa_paged_rot_head_scale_bytes() {
    return std::size_t(R) * (Bits <= 4 ? 2u : 4u);
}

template <int R, int Bits>
__device__ __forceinline__ void qsa_paged_rot_store_head(std::uint8_t* data,
                                                          std::uint8_t* scale,
                                                          float (&v)[R], int lane) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float amax = fabsf(v[r]);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        if constexpr (Bits == 2) {
            const float inv = (amax > 0.0f) ? (1.5f / amax) : 0.0f;
            int q = __float2int_rd(v[r] * inv + 2.0f);
            q = max(0, min(3, q));
            const int base = 4 * (lane & 7);
            const int q0 = __shfl(q, base + 0, 32);
            const int q1 = __shfl(q, base + 1, 32);
            const int q2 = __shfl(q, base + 2, 32);
            const int q3 = __shfl(q, base + 3, 32);
            if (lane < 8)
                data[r * 8 + lane] = static_cast<std::uint8_t>(
                    (q0 & 3) | ((q1 & 3) << 2) | ((q2 & 3) << 4) | ((q3 & 3) << 6));
            if (lane == 0)
                reinterpret_cast<std::uint16_t*>(scale)[r] =
                    f32_to_bf16_rne(amax * (2.0f / 3.0f));
        } else if constexpr (Bits == 4) {
            const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            int q = __float2int_rn(v[r] * inv);
            q = max(-7, min(7, q));
            const int qp = __shfl_xor(q, 1);
            if ((lane & 1) == 0)
                data[r * 16 + (lane >> 1)] =
                    static_cast<std::uint8_t>((q & 0xF) | ((qp & 0xF) << 4));
            if (lane == 0)
                reinterpret_cast<std::uint16_t*>(scale)[r] =
                    f32_to_bf16_rne(amax * (1.0f / 7.0f));
        } else {
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v[r] * inv);
            q = max(-127, min(127, q));
            data[r * 32 + lane] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            if (lane == 0)
                reinterpret_cast<float*>(scale)[r] = amax * (1.0f / 127.0f);
        }
    }
}

__device__ __forceinline__ std::uint64_t qsa_paged_rot_page_base(
    int per_page, const std::uint64_t* __restrict__ page_table, int page) {
    if (per_page) return page_table[page];
    const std::uint64_t seg = page_table[page >> 4];
    if (seg == 0) return 0;
    return seg + std::uint64_t(page & 15) * 4096ull;
}

// KIVI over the paged pool: the per-token page slot holds the packed 2-bit K and V rows
// plus the per-token V scales; the 32-token K group scales and the FP32 residual window
// live in flat per-layer side buffers (they cannot be expressed in per-token slots).
template <int R>
struct KiviPagedSlot {
    static constexpr int kD = R * 32;
    static constexpr int k_pack_head = kD / 4;
    static constexpr int v_pack_head = kD / 4;
    static constexpr int v1_pack_head = (kD / 32) * 4;
    static constexpr int v_scale_head = (kD / 32) * 8;
    __host__ __device__ static int bytes(int kv_heads, int v_bits) {
        const int vp = v_bits == 1 ? v1_pack_head : v_pack_head;
        return static_cast<int>(
            (std::size_t(kv_heads) * std::size_t(k_pack_head + vp + v_scale_head) + 3u) &
            ~std::size_t(3u));
    }
    __host__ __device__ static int off_vpack(int kv_heads) { return kv_heads * k_pack_head; }
    __host__ __device__ static int off_vscale(int kv_heads, int v_bits) {
        const int vp = v_bits == 1 ? v1_pack_head : v_pack_head;
        return kv_heads * k_pack_head + kv_heads * vp;
    }
};

template <int R, int VBits>
__launch_bounds__(256) __global__ void kv_store_paged_kivi_kernel(
    int per_page, const std::uint64_t* __restrict__ page_table, const float* __restrict__ k,
    const float* __restrict__ v, int tokens, int pos0, int H, int D, int rows, int tpp,
    float* __restrict__ k_window, float* __restrict__ v_window,
    float* __restrict__ k_group_scales, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int elems = H * D;
    const int v_pack_off = KiviPagedSlot<R>::off_vpack(H);
    const int v_scale_off = KiviPagedSlot<R>::off_vscale(H, VBits == 1 ? 1 : 2);
    const int slot_bytes = KiviPagedSlot<R>::bytes(H, VBits == 1 ? 1 : 2);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int tok = 0; tok < tokens; ++tok) {
        const int pos = pos0 + tok;
        const float* krow = k + std::size_t(tok) * elems;
        const float* vrow = v + std::size_t(tok) * elems;
        const int wrow = pos % kivi::kWindow;
        const int rrow = pos % rows;
        const int page = rrow / tpp;
        const int slot = rrow - page * tpp;
        const std::uint64_t base = qsa_paged_rot_page_base(per_page, page_table, page);
        std::uint8_t* slotp = nullptr;
        if (base != 0)
            slotp = reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(base)) +
                    std::size_t(slot) * std::size_t(slot_bytes);
        for (int i = tid; i < elems; i += int(blockDim.x)) {
            k_window[std::size_t(wrow) * elems + i] = krow[i];
            v_window[std::size_t(wrow) * elems + i] = vrow[i];
        }
        __syncthreads();
        // Per-token V quantization: one warp per 32-value group.
        for (int gi = warp; gi < elems / 32; gi += int(blockDim.x) / 32) {
            const int idx = gi * 32 + lane;
            const float val = vrow[idx];
            const float mn = kivi::warp_min(val);
            const float mx = kivi::warp_max(val);
            const float scale = mx > mn ? (mx - mn) / (VBits == 1 ? 1.0f : 3.0f) : 1.0f;
            const float zero = mn;
            unsigned code = unsigned(kivi::round_code(val, scale, zero));
            if (slotp == nullptr) continue;
            if constexpr (VBits == 1) {
                code = code > 1u ? 1u : code;
                const unsigned word = __ballot(code != 0u);
                if (lane == 0) {
                    reinterpret_cast<unsigned*>(slotp + v_pack_off)[gi] = word;
                    const std::size_t so = std::size_t(v_scale_off) / 4u + std::size_t(gi) * 2u;
                    reinterpret_cast<float*>(slotp)[so] = scale;
                    reinterpret_cast<float*>(slotp)[so + 1] = zero;
                }
                continue;
            }
            const int b0 = __shfl(code, (lane & ~3) + 0, 32);
            const int b1 = __shfl(code, (lane & ~3) + 1, 32);
            const int b2 = __shfl(code, (lane & ~3) + 2, 32);
            const int b3 = __shfl(code, (lane & ~3) + 3, 32);
            const int byte = (gi * 32 + lane) / 4;
            if ((lane & 3) == 0)
                slotp[v_pack_off + byte] =
                    std::uint8_t(b0 | (b1 << 2) | (b2 << 4) | (b3 << 6));
            if (lane == 0) {
                const std::size_t so = std::size_t(v_scale_off) / 4u + std::size_t(gi) * 2u;
                reinterpret_cast<float*>(slotp)[so] = scale;
                reinterpret_cast<float*>(slotp)[so + 1] = zero;
            }
        }
        // Finalize a completed 32-token K group: per-channel asymmetric 2-bit over the
        // window rows, written into the side scale buffer and every row's page slot.
        if ((pos + 1) % kivi::kGroup == 0) {
            __syncthreads();
            const int group = rrow / kivi::kGroup;
            for (int t = tid; t < H * (D / 4); t += int(blockDim.x)) {
                const int h = t / (D / 4);
                const int byte = t % (D / 4);
                const int c0 = byte * 4;
                float sc[4], zr[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float mn = 1e30f, mx = -1e30f;
                    for (int i = 0; i < kivi::kGroup; ++i) {
                        const int row = pos - (kivi::kGroup - 1) + i;
                        const int wr = row % kivi::kWindow;
                        const float val = k_window[std::size_t(wr) * elems + h * D + c0 + j];
                        mn = val < mn ? val : mn;
                        mx = val > mx ? val : mx;
                    }
                    sc[j] = mx > mn ? (mx - mn) / 3.0f : 1.0f;
                    zr[j] = mn;
                }
                float* gs = k_group_scales + (std::size_t(group) * H + h) * D * 2 + c0 * 2;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    gs[2 * j] = sc[j];
                    gs[2 * j + 1] = zr[j];
                }
                for (int i = 0; i < kivi::kGroup; ++i) {
                    const int row = pos - (kivi::kGroup - 1) + i;
                    const int rr = row % rows;
                    const int pg = rr / tpp;
                    const int sl = rr - pg * tpp;
                    const std::uint64_t b = qsa_paged_rot_page_base(per_page, page_table, pg);
                    if (b == 0) continue;
                    std::uint8_t* sp =
                        reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(b)) +
                        std::size_t(sl) * std::size_t(slot_bytes);
                    const int wr = row % kivi::kWindow;
                    std::uint8_t packed = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float val = k_window[std::size_t(wr) * elems + h * D + c0 + j];
                        const unsigned code =
                            unsigned(kivi::round_code(val, sc[j], zr[j]));
                        packed |= std::uint8_t(code << (2 * j));
                    }
                    sp[std::size_t(h) * (KiviPagedSlot<R>::kD / 4) + std::size_t(byte)] = packed;
                }
            }
        }
        __syncthreads();
    }
}

template <int R, int KBits, int VBits>
__launch_bounds__(256) __global__ void kv_store_paged_rot_kernel(
    int per_page, const std::uint64_t* __restrict__ page_table,
    const float* __restrict__ k, const float* __restrict__ v, int tokens, int pos0,
    int kv_heads, int max_context, int tpp, int cache_rows,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * kv_heads;
    if (warp_global >= total) return;
    const int t = warp_global / kv_heads;
    const int h = warp_global - t * kv_heads;
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const int page = row / tpp;
    const int slot = row - page * tpp;
    const std::uint64_t base = qsa_paged_rot_page_base(per_page, page_table, page);
    if (base == 0) return;
    constexpr int kDataHead = int(qsa_paged_rot_head_data_bytes<R, KBits>());
    constexpr int vDataHead = int(qsa_paged_rot_head_data_bytes<R, VBits>());
    constexpr int kScaleHead = int(qsa_paged_rot_head_scale_bytes<R, KBits>());
    constexpr int vScaleHead = int(qsa_paged_rot_head_scale_bytes<R, VBits>());
    const std::size_t kDataBytes = std::size_t(kv_heads) * kDataHead;
    const std::size_t vDataBytes = std::size_t(kv_heads) * vDataHead;
    const std::size_t off_vdata = kDataBytes;
    const std::size_t off_kscale = off_vdata + vDataBytes;
    const std::size_t off_vscale =
        (off_kscale + std::size_t(kv_heads) * kScaleHead + 3u) & ~std::size_t(3u);
    const std::size_t slot_bytes =
        (off_vscale + std::size_t(kv_heads) * vScaleHead + 3u) & ~std::size_t(3u);
    const std::uint64_t src = (std::uint64_t(t) * kv_heads + h) * std::size_t(R * 32);
    float kr[R];
    float vr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        kr[r] = k[src + std::size_t(d)];
        vr[r] = v[src + std::size_t(d)];
    }
    qsa_rot_fwht<R>(kr, lane);
    qsa_rot_fwht<R>(vr, lane);
    auto* slotp = reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(base)) +
                  std::size_t(slot) * slot_bytes;
    qsa_paged_rot_store_head<R, KBits>(
        slotp + std::size_t(h) * kDataHead,
        slotp + off_kscale + std::size_t(h) * kScaleHead, kr, lane);
    qsa_paged_rot_store_head<R, VBits>(
        slotp + off_vdata + std::size_t(h) * vDataHead,
        slotp + off_vscale + std::size_t(h) * vScaleHead, vr, lane);
}

template <int R, int KBits, int VBits>
__launch_bounds__(128) __global__ void attention_gqa_paged_rot_kernel(
    int per_page, const float* __restrict__ q, const std::uint64_t* __restrict__ page_table,
    int tokens, int pos0, int max_context, int q_heads, int kv_heads, float* __restrict__ out,
    float score_scale, int window, int tpp, int cache_rows, const float* __restrict__ k_window,
    const float* __restrict__ v_window, const float* __restrict__ k_group_scales,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    constexpr int kD = R * 32;
    constexpr int kDataHead = int(qsa_paged_rot_head_data_bytes<R, KBits>());
    constexpr int vDataHead = int(qsa_paged_rot_head_data_bytes<R, VBits>());
    constexpr int kScaleHead = int(qsa_paged_rot_head_scale_bytes<R, KBits>());
    constexpr int vScaleHead = int(qsa_paged_rot_head_scale_bytes<R, VBits>());
    constexpr bool kKivi = (KBits == 130 && (VBits == 131 || VBits == 132));
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const std::size_t kDataBytes = std::size_t(kv_heads) * kDataHead;
    const std::size_t vDataBytes = std::size_t(kv_heads) * vDataHead;
    const std::size_t off_vdata = kDataBytes;
    const std::size_t off_kscale = off_vdata + vDataBytes;
    const std::size_t off_vscale =
        (off_kscale + std::size_t(kv_heads) * kScaleHead + 3u) & ~std::size_t(3u);
    const std::size_t slot_bytes =
        (off_vscale + std::size_t(kv_heads) * vScaleHead + 3u) & ~std::size_t(3u);
    const std::size_t slot_stride =
        kKivi ? std::size_t(KiviPagedSlot<R>::bytes(kv_heads, VBits == 132 ? 1 : 2))
              : slot_bytes;
    const std::size_t elems = std::size_t(kv_heads) * std::size_t(kD);
    const int pos_total = pos0 + tokens;
    const std::size_t v_slot_pack = std::size_t(KiviPagedSlot<R>::off_vpack(kv_heads));
    const std::size_t v_slot_scale =
        std::size_t(KiviPagedSlot<R>::off_vscale(kv_heads, VBits == 132 ? 1 : 2));
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    if constexpr (!kKivi) qsa_rot_fwht<R>(qreg, lane);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        if (s < 0 || s >= max_context) continue;
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const int page = row / tpp;
        const int slot = row - page * tpp;
        const std::uint64_t base = qsa_paged_rot_page_base(per_page, page_table, page);
        if (base == 0) continue;
        const auto* slotp = reinterpret_cast<const std::uint8_t*>(
                                static_cast<std::uintptr_t>(base)) +
                            std::size_t(slot) * slot_stride;
        float dot = 0.0f;
        if constexpr (kKivi) {
            if ((s + kivi::kWindow) > pos_total) {
                const float* kw = k_window + std::size_t(s % kivi::kWindow) * elems +
                                  std::size_t(kvh) * kD;
#pragma unroll
                for (int r = 0; r < R; ++r) dot = fmaf(qreg[r], kw[lane + 32 * r], dot);
            } else {
                const int kgroup = row / kivi::kGroup;
                const float* ks =
                    k_group_scales + (std::size_t(kgroup) * kv_heads + kvh) * kD * 2;
                const std::uint8_t* kbytes = slotp + std::size_t(kvh) * (kD / 4);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int d = lane + 32 * r;
                    const unsigned code = (kbytes[d >> 2] >> (2 * (d & 3))) & 3u;
                    dot = fmaf(qreg[r], float(code) * ks[2 * d] + ks[2 * d + 1], dot);
                }
            }
        } else {
            const std::uint8_t* kdata = slotp + std::size_t(kvh) * kDataHead;
            const std::uint8_t* kscale =
                slotp + off_kscale + std::size_t(kvh) * kScaleHead;
#pragma unroll
            for (int r = 0; r < R; ++r)
                dot = fmaf(qreg[r], qsa_rot_load<KBits>(kdata, kscale, r, lane), dot);
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        float vv[R];
        if constexpr (kKivi) {
            if ((s + kivi::kWindow) > pos_total) {
                const float* vw = v_window + std::size_t(s % kivi::kWindow) * elems +
                                  std::size_t(kvh) * kD;
#pragma unroll
                for (int r = 0; r < R; ++r) vv[r] = vw[lane + 32 * r];
            } else {
                const float* vs = reinterpret_cast<const float*>(slotp + v_slot_scale) +
                                  std::size_t(kvh) * (kD / 32) * 2;
                if constexpr (VBits == 132) {
                    const unsigned* vwords =
                        reinterpret_cast<const unsigned*>(slotp + v_slot_pack) +
                        std::size_t(kvh) * (kD / 32);
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        vv[r] = float((vwords[r] >> lane) & 1u) * vs[2 * r] + vs[2 * r + 1];
                } else {
                    const std::uint8_t* vbytes = slotp + v_slot_pack + std::size_t(kvh) * (kD / 4);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int d = lane + 32 * r;
                        const unsigned code = (vbytes[d >> 2] >> (2 * (d & 3))) & 3u;
                        vv[r] = float(code) * vs[2 * r] + vs[2 * r + 1];
                    }
                }
            }
        } else {
            const std::uint8_t* vdata = slotp + off_vdata + std::size_t(kvh) * vDataHead;
            const std::uint8_t* vscale =
                slotp + off_vscale + std::size_t(kvh) * vScaleHead;
#pragma unroll
            for (int r = 0; r < R; ++r) vv[r] = qsa_rot_load<VBits>(vdata, vscale, r, lane);
        }
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    if constexpr (!kKivi) qsa_rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

template <int R, int KBits, int VBits>
__launch_bounds__(128) __global__ void qsa_sparse_attention_paged_rot_kernel(
    int per_page, const float* __restrict__ q, const std::uint64_t* __restrict__ page_table,
    const int* __restrict__ selected, const int* __restrict__ counts, int tokens, int pos0,
    int max_context, int q_heads, int kv_heads, int tpp, int block_budget,
    float* __restrict__ out, float score_scale, int cache_rows,
    const float* __restrict__ k_window, const float* __restrict__ v_window,
    const float* __restrict__ k_group_scales,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    constexpr int kD = R * 32;
    constexpr int kDataHead = int(qsa_paged_rot_head_data_bytes<R, KBits>());
    constexpr int vDataHead = int(qsa_paged_rot_head_data_bytes<R, VBits>());
    constexpr int kScaleHead = int(qsa_paged_rot_head_scale_bytes<R, KBits>());
    constexpr int vScaleHead = int(qsa_paged_rot_head_scale_bytes<R, VBits>());
    constexpr bool kKivi = (KBits == 130 && (VBits == 131 || VBits == 132));
    extern __shared__ float smem[];
    float* part_out = smem;
    float* part_m = smem + kMaxWarps * kMaxD;
    float* part_l = part_m + kMaxWarps;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const std::size_t kDataBytes = std::size_t(kv_heads) * kDataHead;
    const std::size_t vDataBytes = std::size_t(kv_heads) * vDataHead;
    const std::size_t off_vdata = kDataBytes;
    const std::size_t off_kscale = off_vdata + vDataBytes;
    const std::size_t off_vscale =
        (off_kscale + std::size_t(kv_heads) * kScaleHead + 3u) & ~std::size_t(3u);
    const std::size_t slot_bytes =
        (off_vscale + std::size_t(kv_heads) * vScaleHead + 3u) & ~std::size_t(3u);
    const std::size_t slot_stride =
        kKivi ? std::size_t(KiviPagedSlot<R>::bytes(kv_heads, VBits == 132 ? 1 : 2))
              : slot_bytes;
    const std::size_t elems = std::size_t(kv_heads) * std::size_t(kD);
    const int pos_total = pos0 + tokens;
    const std::size_t v_slot_pack = std::size_t(KiviPagedSlot<R>::off_vpack(kv_heads));
    const std::size_t v_slot_scale =
        std::size_t(KiviPagedSlot<R>::off_vscale(kv_heads, VBits == 132 ? 1 : 2));
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    if constexpr (!kKivi) qsa_rot_fwht<R>(qreg, lane);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int count = counts[t];
    const int* sel = selected + std::size_t(t) * block_budget;
    const int vt = (qpos + 1) / 4;
    const int tail_begin = vt * 4;
    const int tail_count = qpos + 1 - tail_begin;
    const int total = count * 4 + tail_count;
    for (int i = warp; i < total; i += kMaxWarps) {
        int pos;
        if (i < count * 4) {
            const int b = sel[i >> 2];
            pos = b * 4 + (i & 3);
        } else {
            pos = tail_begin + (i - count * 4);
        }
        if (pos < 0 || pos >= max_context) continue;
        const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
        const int page = row / tpp;
        const int slot = row - page * tpp;
        const std::uint64_t base = qsa_paged_rot_page_base(per_page, page_table, page);
        if (base == 0) continue;
        const auto* slotp = reinterpret_cast<const std::uint8_t*>(
                                static_cast<std::uintptr_t>(base)) +
                            std::size_t(slot) * slot_stride;
        float dot = 0.0f;
        if constexpr (kKivi) {
            if ((pos + kivi::kWindow) > pos_total) {
                const float* kw = k_window + std::size_t(pos % kivi::kWindow) * elems +
                                  std::size_t(kvh) * kD;
#pragma unroll
                for (int r = 0; r < R; ++r) dot = fmaf(qreg[r], kw[lane + 32 * r], dot);
            } else {
                const int kgroup = row / kivi::kGroup;
                const float* ks =
                    k_group_scales + (std::size_t(kgroup) * kv_heads + kvh) * kD * 2;
                const std::uint8_t* kbytes = slotp + std::size_t(kvh) * (kD / 4);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int d = lane + 32 * r;
                    const unsigned code = (kbytes[d >> 2] >> (2 * (d & 3))) & 3u;
                    dot = fmaf(qreg[r], float(code) * ks[2 * d] + ks[2 * d + 1], dot);
                }
            }
        } else {
            const std::uint8_t* kdata = slotp + std::size_t(kvh) * kDataHead;
            const std::uint8_t* kscale =
                slotp + off_kscale + std::size_t(kvh) * kScaleHead;
#pragma unroll
            for (int r = 0; r < R; ++r)
                dot = fmaf(qreg[r], qsa_rot_load<KBits>(kdata, kscale, r, lane), dot);
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        float vv[R];
        if constexpr (kKivi) {
            if ((pos + kivi::kWindow) > pos_total) {
                const float* vw = v_window + std::size_t(pos % kivi::kWindow) * elems +
                                  std::size_t(kvh) * kD;
#pragma unroll
                for (int r = 0; r < R; ++r) vv[r] = vw[lane + 32 * r];
            } else {
                const float* vs =
                    reinterpret_cast<const float*>(slotp + v_slot_scale) +
                    std::size_t(kvh) * (kD / 32) * 2;
                if constexpr (VBits == 132) {
                    const unsigned* vwords =
                        reinterpret_cast<const unsigned*>(slotp + v_slot_pack) +
                        std::size_t(kvh) * (kD / 32);
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        vv[r] = float((vwords[r] >> lane) & 1u) * vs[2 * r] + vs[2 * r + 1];
                } else {
                    const std::uint8_t* vbytes = slotp + v_slot_pack;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int d = lane + 32 * r;
                        const unsigned code = (vbytes[d >> 2] >> (2 * (d & 3))) & 3u;
                        vv[r] = float(code) * vs[2 * r] + vs[2 * r + 1];
                    }
                }
            }
        } else {
            const std::uint8_t* vdata = slotp + off_vdata + std::size_t(kvh) * vDataHead;
            const std::uint8_t* vscale =
                slotp + off_vscale + std::size_t(kvh) * vScaleHead;
#pragma unroll
            for (int r = 0; r < R; ++r) vv[r] = qsa_rot_load<VBits>(vdata, vscale, r, lane);
        }
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(w, vv[r], acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, total);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    if constexpr (!kKivi) qsa_rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}
} // namespace

void qsa_indexer_pool_f32(const float* k_raw, const float* tail, float* pooled,
                          const float* k_norm, int b_first, int b_last, int pos0, int tokens,
                          int idx_dim, int rope_dim, int pooled_slots, float eps,
                          const float* inv_freq, hipStream_t stream) {
    const int count = b_last - b_first + 1;
    if (count <= 0) return;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_indexer_pool", static_cast<unsigned>(count), 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * idx_dim * 4ull + std::uint64_t(count) * 3ull * idx_dim * 4ull,
        std::uint64_t(count) * idx_dim * 4ull);
    qsa_indexer_pool_kernel<<<static_cast<unsigned>(count), 32, 0, stream>>>(
        k_raw, tail, pooled, k_norm, b_first, b_last, pos0, idx_dim, rope_dim, pooled_slots,
        eps, inv_freq, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void qsa_indexer_tail_update_f32(const float* k_raw, float* tail, int pos0, int tokens,
                                 int idx_dim, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>((idx_dim + 127) / 128);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_indexer_tail", grid, 1, 1, 128, 1, 1, 0,
        std::uint64_t(tokens) * idx_dim * 4ull,
        std::uint64_t(std::min(tokens, 3)) * idx_dim * 4ull);
    qsa_indexer_tail_update_kernel<<<grid, 128, 0, stream>>>(
        k_raw, tail, pos0, tokens, idx_dim, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void qsa_indexer_tail_replay_f32(float* tail, const float* tail_snap, const float* k_hist,
                                 int accepted, int pos0, int idx_dim, hipStream_t stream) {
    const unsigned grid = static_cast<unsigned>((idx_dim + 127) / 128);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_indexer_tail_replay", grid, 1, 1, 128, 1, 1, 0,
        std::uint64_t(3 + std::max(accepted, 0)) * idx_dim * 4ull,
        std::uint64_t(3) * idx_dim * 4ull);
    qsa_indexer_tail_replay_kernel<<<grid, 128, 0, stream>>>(
        tail, tail_snap, k_hist, accepted, pos0, idx_dim, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void qsa_indexer_score_f32(const float* q_idx, const float* pooled, float* scores, int tokens,
                           int pos0, int idx_heads, int idx_dim, int pooled_slots, int max_v,
                           hipStream_t stream) {
    if (tokens <= 0 || max_v <= 0) return;
    const unsigned gx = static_cast<unsigned>((max_v + 3) / 4);
    const unsigned gy = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_indexer_score", gx, gy, 1, 128, 1, 1, 0,
        std::uint64_t(tokens) * idx_heads * idx_dim * 4ull +
            std::uint64_t(max_v) * std::min(std::uint64_t(tokens), 4ull) * idx_dim * 4ull,
        std::uint64_t(tokens) * max_v * 4ull);
    qsa_indexer_score_kernel<<<dim3(gx, gy), 128, 0, stream>>>(
        q_idx, pooled, scores, tokens, pos0, idx_heads, idx_dim, pooled_slots, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void qsa_indexer_select_f32(const float* scores, int* selected, int* counts, int tokens,
                            int pos0, int block_budget, int pooled_slots,
                            hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_indexer_select", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * pooled_slots * 4ull,
        std::uint64_t(tokens) * block_budget * 4ull + std::uint64_t(tokens) * 4ull);
    qsa_indexer_select_kernel<<<grid, 256, 0, stream>>>(
        scores, selected, counts, tokens, pos0, block_budget, pooled_slots, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void qsa_sparse_attention_bf16_f32(const float* q, const std::uint16_t* k_cache,
                                   const std::uint16_t* v_cache, const int* selected,
                                   const int* counts, int tokens, int pos0, int max_context,
                                   int q_heads, int kv_heads, int head_dim, int block_budget,
                                   float* out, hipStream_t stream, float score_scale,
                                   int cache_rows) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_sparse_attention", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * std::uint64_t(block_budget * 4 + 3) * kv_heads *
                head_dim * 4ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    if (head_dim == 256) {
        qsa_sparse_attention_bf16_fixed_kernel<256><<<static_cast<unsigned>(blocks), 128, smem,
                                                      stream>>>(
            q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
            kv_heads, block_budget, out, score_scale, cache_rows, ts.slot, ts.block_end);
    } else if (head_dim == 128) {
        qsa_sparse_attention_bf16_fixed_kernel<128><<<static_cast<unsigned>(blocks), 128, smem,
                                                      stream>>>(
            q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
            kv_heads, block_budget, out, score_scale, cache_rows, ts.slot, ts.block_end);
    } else if (head_dim == 512) {
        qsa_sparse_attention_bf16_fixed_kernel<512><<<static_cast<unsigned>(blocks), 128, smem,
                                                      stream>>>(
            q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
            kv_heads, block_budget, out, score_scale, cache_rows, ts.slot, ts.block_end);
    } else {
        qsa_sparse_attention_bf16_kernel<<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
            q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
            kv_heads, head_dim, block_budget, out, score_scale, cache_rows, ts.slot,
            ts.block_end);
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void qsa_sparse_attention_bf16_tree_f32(
    const float* q, const std::uint16_t* k_cache, const std::uint16_t* v_cache,
    const int* selected, const int* counts, const int* parent, int tokens, int pos0,
    int max_context, int q_heads, int kv_heads, int head_dim, int block_budget, float* out,
    hipStream_t stream, float score_scale, int cache_rows) {
    if (tokens <= 0) return;
    if (tokens > 8) throw std::invalid_argument("qsa tree attention: tokens <= 8");
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_sparse_attention_tree", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * std::uint64_t(block_budget * 4 + 3) * kv_heads *
                head_dim * 4ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    qsa_sparse_attention_bf16_tree_kernel<<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, k_cache, v_cache, selected, counts, parent, tokens, pos0, max_context, q_heads,
        kv_heads, head_dim, block_budget, out, score_scale, cache_rows, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

// Head-grouped QSA sparse attention: one block per (token, kv_head) stages a batch of
// selected K/V positions into shared memory once and all q_heads/kv_heads query warps
// consume it, cutting K/V reads by the GQA group factor (8x-12x on Qwen4/Qwen3.8).
__launch_bounds__(1024) __global__ void qsa_sparse_attention_bf16_grouped_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, const int* __restrict__ selected,
    const int* __restrict__ counts, int tokens, int pos0, int max_context, int q_heads,
    int kv_heads, int head_dim, int block_budget, float* __restrict__ out,
    float score_scale, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kBatch = 16;
    constexpr int kMaxC = 2;
    extern __shared__ __align__(16) float smem[];
    const int task = int(blockIdx.x);
    const int t = task / kv_heads;
    const int kvh = task - t * kv_heads;
    if (t >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_per_kv = q_heads / kv_heads;
    if (warp >= q_per_kv || head_dim > 256) return;
    const int qh = kvh * q_per_kv + warp;
    const int qpos = pos0 + t;
    const int count = counts[t];
    const int* sel = selected + std::size_t(t) * block_budget;
    const int vt = (qpos + 1) / 4;
    const int tail_begin = vt * 4;
    const int tail_count = qpos + 1 - tail_begin;
    const int total = count * 4 + tail_count;
    const int chunks = (head_dim + 127) / 128;
    float4 qreg[kMaxC];
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) qreg[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float* qrow = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) {
        const int d = c * 128 + lane * 4;
        if (c < chunks && d + 3 < head_dim)
            qreg[c] = *reinterpret_cast<const float4*>(qrow + d);
    }
    float m = -INFINITY;
    float l = 0.0f;
    float4 acc[kMaxC];
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) acc[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i0 = 0; i0 < total; i0 += kBatch) {
        __syncthreads();
        const int nb = min(kBatch, total - i0);
        const int elems = 2 * head_dim;
        for (int p = 0; p < nb; ++p) {
            const int ii = i0 + p;
            int pos;
            if (ii < count * 4) {
                const int b = sel[ii >> 2];
                pos = b * 4 + (ii & 3);
            } else {
                pos = tail_begin + (ii - count * 4);
            }
            const bool valid = pos >= 0 && pos < max_context;
            const int row = valid ? (cache_rows > 0 ? (pos % cache_rows) : pos) : -1;
            const bool row_ok = row >= 0 && row < max_context;
            const std::uint64_t rowoff =
                row_ok ? (std::uint64_t(row) * kv_heads + kvh) * head_dim : 0;
            for (int e = tid; e < elems; e += int(blockDim.x)) {
                const int side = (e >= head_dim) ? 1 : 0;
                const int d = e - side * head_dim;
                float val = 0.0f;
                if (row_ok) {
                    const std::uint16_t* cache = (side == 0) ? k_cache : v_cache;
                    val = dev::bf16_to_f32(cache[rowoff + d]);
                }
                smem[(p * 2 + side) * head_dim + d] = val;
            }
        }
        __syncthreads();
        for (int p = 0; p < nb; ++p) {
            const float* kp = smem + (p * 2) * head_dim;
            const float* vp = smem + (p * 2 + 1) * head_dim;
            float dot = 0.0f;
#pragma unroll
            for (int c = 0; c < kMaxC; ++c) {
                const int d = c * 128 + lane * 4;
                if (c < chunks && d + 3 < head_dim) {
                    const float4 kv = *reinterpret_cast<const float4*>(kp + d);
                    dot = fmaf(qreg[c].x, kv.x, dot);
                    dot = fmaf(qreg[c].y, kv.y, dot);
                    dot = fmaf(qreg[c].z, kv.z, dot);
                    dot = fmaf(qreg[c].w, kv.w, dot);
                }
            }
            dot = dev::warp_sum_32(dot);
            const float scaled = dot * score_scale;
            if (scaled > m) {
                const float alpha = expf(m - scaled);
                l = l * alpha + 1.0f;
#pragma unroll
                for (int c = 0; c < kMaxC; ++c) {
                    const int d = c * 128 + lane * 4;
                    if (c < chunks && d + 3 < head_dim) {
                        const float4 vv = *reinterpret_cast<const float4*>(vp + d);
                        acc[c].x = fmaf(acc[c].x, alpha, vv.x);
                        acc[c].y = fmaf(acc[c].y, alpha, vv.y);
                        acc[c].z = fmaf(acc[c].z, alpha, vv.z);
                        acc[c].w = fmaf(acc[c].w, alpha, vv.w);
                    }
                }
                m = scaled;
            } else {
                const float w = expf(scaled - m);
                l += w;
#pragma unroll
                for (int c = 0; c < kMaxC; ++c) {
                    const int d = c * 128 + lane * 4;
                    if (c < chunks && d + 3 < head_dim) {
                        const float4 vv = *reinterpret_cast<const float4*>(vp + d);
                        acc[c].x = fmaf(w, vv.x, acc[c].x);
                        acc[c].y = fmaf(w, vv.y, acc[c].y);
                        acc[c].z = fmaf(w, vv.z, acc[c].z);
                        acc[c].w = fmaf(w, vv.w, acc[c].w);
                    }
                }
            }
        }
    }
    const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    float* orow = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) {
        const int d = c * 128 + lane * 4;
        if (c < chunks && d + 3 < head_dim) {
            float4 o;
            o.x = acc[c].x * inv;
            o.y = acc[c].y * inv;
            o.z = acc[c].z * inv;
            o.w = acc[c].w * inv;
            *reinterpret_cast<float4*>(orow + d) = o;
        }
    }
}

void qsa_sparse_attention_bf16_grouped_f32(
    const float* q, const std::uint16_t* k_cache, const std::uint16_t* v_cache,
    const int* selected, const int* counts, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int head_dim, int block_budget, float* out,
    hipStream_t stream, float score_scale, int cache_rows) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int q_per_kv = q_heads / kv_heads;
    const unsigned blocks = static_cast<unsigned>(tokens * kv_heads);
    const unsigned threads = static_cast<unsigned>(q_per_kv * 32);
    const int smem = 16 * 2 * head_dim * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_sparse_attention_grouped", blocks, 1, 1, threads, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * std::uint64_t(block_budget * 4 + 3) * kv_heads *
                head_dim * 2ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    qsa_sparse_attention_bf16_grouped_kernel<<<blocks, threads, smem, stream>>>(
        q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
        kv_heads, head_dim, block_budget, out, score_scale, cache_rows, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void qsa_sparse_attention_bf16_grouped_tree_f32(
    const float* q, const std::uint16_t* k_cache, const std::uint16_t* v_cache,
    const int* selected, const int* counts, const int* parent, int tokens, int pos0,
    int max_context, int q_heads, int kv_heads, int head_dim, int block_budget, float* out,
    hipStream_t stream, float score_scale, int cache_rows) {
    if (tokens <= 0 || tokens > 8) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int q_per_kv = q_heads / kv_heads;
    const int tasks = tokens * kv_heads;
    const unsigned threads = static_cast<unsigned>(q_per_kv * 32);
    const int smem = 16 * 2 * head_dim * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_sparse_attention_grouped_tree", static_cast<unsigned>(tasks), 1, 1, threads,
        1, 1, static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * std::uint64_t(block_budget * 4 + 3) * kv_heads *
                head_dim * 2ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    qsa_sparse_attention_bf16_grouped_tree_kernel<<<static_cast<unsigned>(tasks), threads,
                                                    smem, stream>>>(
        q, k_cache, v_cache, selected, counts, parent, tokens, pos0, max_context, q_heads,
        kv_heads, head_dim, block_budget, out, score_scale, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void qsa_sparse_attention_paged_f32(const float* q, const std::uint64_t* page_table,
                                    const int* selected, const int* counts, int tokens,
                                    int pos0, int q_heads, int kv_heads, int head_dim,
                                    int tpp, int block_budget, float* out,
                                    hipStream_t stream, float score_scale) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_sparse_attention_paged", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * std::uint64_t(block_budget * 4 + 3) * kv_heads *
                head_dim * 4ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    qsa_sparse_attention_paged_kernel<<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, page_table, selected, counts, tokens, pos0, q_heads, kv_heads, head_dim, tpp,
        block_budget, out, score_scale, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void qsa_sparse_attention_paged_page_f32(const float* q, const std::uint64_t* page_table,
                                         const int* selected, const int* counts, int tokens,
                                         int pos0, int q_heads, int kv_heads, int head_dim,
                                         int tpp, int block_budget, float* out,
                                         hipStream_t stream, float score_scale,
                                         int cache_rows) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_sparse_attention_paged_page", static_cast<unsigned>(blocks), 1, 1, 128, 1,
        1, static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * std::uint64_t(block_budget * 4 + 3) * kv_heads *
                head_dim * 4ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    qsa_sparse_attention_paged_page_kernel<<<static_cast<unsigned>(blocks), 128, smem,
                                              stream>>>(
        q, page_table, selected, counts, tokens, pos0, q_heads, kv_heads, head_dim, tpp,
        block_budget, out, score_scale, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

namespace {

template <int R>
void launch_qsa_sparse_attention_rot(int k_bits, int v_bits, const float* q,
                                     const std::uint8_t* k_cache,
                                     const std::uint8_t* v_cache, const int* selected,
                                     const int* counts, int tokens, int pos0, int max_context,
                                     int q_heads, int kv_heads, int block_budget, float* out,
                                     float score_scale, int cache_rows, hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(tokens * q_heads);
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    const std::uint64_t kv_elems =
        std::uint64_t(tokens) *
        (std::uint64_t(block_budget) * 4ull + 3ull) * std::uint64_t(kv_heads) *
        std::size_t(R * 32);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_sparse_attention_rot", blocks, 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull + kv_elems * 2ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    if (k_bits == 130 && v_bits == 132) {
        qsa_sparse_attention_rot_kernel<R, 130, 132>
            <<<blocks, 128, smem, stream>>>(
                q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
                kv_heads, block_budget, out, score_scale, cache_rows, ts.slot, ts.block_end);
    } else if (k_bits == 130 && v_bits == 131) {
        qsa_sparse_attention_rot_kernel<R, 130, 131>
            <<<blocks, 128, smem, stream>>>(
                q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
                kv_heads, block_budget, out, score_scale, cache_rows, ts.slot, ts.block_end);
    } else if (k_bits == 2 && v_bits == 2) {
        qsa_sparse_attention_rot_kernel<R, 2, 2>
            <<<blocks, 128, smem, stream>>>(
                q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
                kv_heads, block_budget, out, score_scale, cache_rows, ts.slot, ts.block_end);
    } else if (k_bits == 4 && v_bits == 4) {
        qsa_sparse_attention_rot_kernel<R, 4, 4>
            <<<blocks, 128, smem, stream>>>(
                q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
                kv_heads, block_budget, out, score_scale, cache_rows, ts.slot, ts.block_end);
    } else if (k_bits == 4 && v_bits == 8) {
        qsa_sparse_attention_rot_kernel<R, 4, 8>
            <<<blocks, 128, smem, stream>>>(
                q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
                kv_heads, block_budget, out, score_scale, cache_rows, ts.slot, ts.block_end);
    } else if (k_bits == 8 && v_bits == 4) {
        qsa_sparse_attention_rot_kernel<R, 8, 4>
            <<<blocks, 128, smem, stream>>>(
                q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
                kv_heads, block_budget, out, score_scale, cache_rows, ts.slot, ts.block_end);
    } else {
        qsa_sparse_attention_rot_kernel<R, 8, 8>
            <<<blocks, 128, smem, stream>>>(
                q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
                kv_heads, block_budget, out, score_scale, cache_rows, ts.slot, ts.block_end);
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_qsa_sparse_attention_int8(const float* q, const std::uint8_t* k_cache,
                                      const std::uint8_t* v_cache, const int* selected,
                                      const int* counts, int tokens, int pos0,
                                      int max_context, int q_heads, int kv_heads,
                                      int block_budget, float* out, float score_scale,
                                      int cache_rows, const int* parent, hipStream_t stream) {
    const std::uint64_t kv_elems =
        std::uint64_t(tokens) *
        (std::uint64_t(block_budget) * 4ull + 3ull) * std::uint64_t(kv_heads) *
        std::size_t(R * 32);
    const int q_per_kv = (kv_heads > 0) ? (q_heads / kv_heads) : 0;
    if (tokens >= 8 && kv_heads > 0 && q_heads % kv_heads == 0 && q_per_kv >= 4 &&
        q_per_kv <= 32) {
        const unsigned blocks = static_cast<unsigned>(tokens * kv_heads);
        const unsigned threads = static_cast<unsigned>(q_per_kv * 32);
        const int smem = 2 * 16 * (R * 32) + 2 * 16 * int(sizeof(float)) +
                          16 * int(sizeof(int));
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "qwen4_qsa_sparse_attention_int8_grouped", blocks, 1, 1, threads, 1, 1,
            static_cast<unsigned>(smem),
            std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull + kv_elems * 2ull,
            std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
        qsa_sparse_attention_int8_grouped_kernel<R><<<blocks, threads, 0, stream>>>(
            q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
            kv_heads, block_budget, out, score_scale, cache_rows, parent, ts.slot,
            ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
        return;
    }
    const unsigned blocks = static_cast<unsigned>(tokens * q_heads);
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_sparse_attention_int8", blocks, 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull + kv_elems * 2ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    qsa_sparse_attention_int8_kernel<R><<<blocks, 128, smem, stream>>>(
        q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads, kv_heads,
        block_budget, out, score_scale, cache_rows, parent, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R, bool FlagRotK>
void launch_qsa_sparse_attention_nvfp4(const float* q, const std::uint8_t* k_cache,
                                       const std::uint8_t* v_cache, const int* selected,
                                       const int* counts, int tokens, int pos0,
                                       int max_context, int q_heads, int kv_heads,
                                       int block_budget, float* out, float score_scale,
                                       int cache_rows, hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(tokens * q_heads);
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    const std::uint64_t kv_bytes = std::uint64_t(tokens) *
                                   std::uint64_t(block_budget * 4 + 3) *
                                   std::uint64_t(kv_heads) * std::size_t(R * 18);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        FlagRotK ? "qwen4_qsa_sparse_attention_nvfp4_flagrot"
                 : "qwen4_qsa_sparse_attention_nvfp4",
        blocks, 1, 1, 128, 1, 1, static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull + kv_bytes * 2ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    qsa_sparse_attention_nvfp4_kernel<R, FlagRotK><<<blocks, 128, smem, stream>>>(
        q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads, kv_heads,
        block_budget, out, score_scale, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_qsa_sparse_attention_nvfp4_qjl(const float* q, const std::uint8_t* k_cache,
                                           const std::uint8_t* v_cache, const int* selected,
                                           const int* counts, int tokens, int pos0,
                                           int max_context, int q_heads, int kv_heads,
                                           int block_budget, float* out, float score_scale,
                                           int cache_rows, hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(tokens * q_heads);
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    const std::uint64_t kv_bytes =
        std::uint64_t(tokens) * std::uint64_t(block_budget * 4 + 3) *
        std::uint64_t(kv_heads) * std::size_t(R * 18 + R * 4 + 4);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_sparse_attention_nvfp4_qjl", blocks, 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull + kv_bytes * 2ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    qsa_sparse_attention_nvfp4_qjl_kernel<R><<<blocks, 128, smem, stream>>>(
        q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads, kv_heads,
        block_budget, out, score_scale, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_qsa_sparse_attention_saw(const float* q, const std::uint8_t* k_cache,
                                     const std::uint8_t* v_cache, const int* selected,
                                     const int* counts, int tokens, int pos0,
                                     int max_context, int q_heads, int kv_heads,
                                     int block_budget, float* out, float score_scale,
                                     int cache_rows, hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(tokens * q_heads);
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    const std::uint64_t kv_bytes =
        std::uint64_t(tokens) * std::uint64_t(block_budget * 4 + 3) *
        std::uint64_t(kv_heads) * std::size_t(R * 16 + 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_sparse_attention_saw", blocks, 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull + kv_bytes * 2ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    qsa_sparse_attention_saw_kernel<R><<<blocks, 128, smem, stream>>>(
        q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads, kv_heads,
        block_budget, out, score_scale, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R, bool Qjl>
void launch_qsa_sparse_attention_kvlinc(const float* q, const std::uint8_t* k_cache,
                                        const std::uint8_t* v_cache, const int* selected,
                                        const int* counts, int tokens, int pos0,
                                        int max_context, int q_heads, int kv_heads,
                                        int block_budget, float* out, float score_scale,
                                        hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(tokens * q_heads);
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    const std::uint64_t kv_bytes =
        std::uint64_t(tokens) * std::uint64_t(block_budget * 4 + 3) *
        std::uint64_t(kv_heads) * std::size_t(R * 10 + (Qjl ? R * 4 + 4 : 0));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        Qjl ? "qwen4_qsa_sparse_attention_kvlinc_qjl"
            : "qwen4_qsa_sparse_attention_kvlinc",
        blocks, 1, 1, 128, 1, 1, static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull + kv_bytes * 2ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    qsa_sparse_attention_kvlinc_kernel<R, Qjl><<<blocks, 128, smem, stream>>>(
        q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads, kv_heads,
        block_budget, out, score_scale, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_kv_store_paged_rot(int k_bits, int v_bits, int per_page,
                               const std::uint64_t* page_table, const float* k,
                               const float* v, int tokens, int pos0, int kv_heads,
                               int max_context, int tpp, int cache_rows,
                               hipStream_t stream) {
    const int warps = tokens * kv_heads;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_paged_rot_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 32) * 8ull,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 18) * 2ull);
    if (k_bits == 2 && v_bits == 2)
        kv_store_paged_rot_kernel<R, 2, 2><<<blocks, 256, 0, stream>>>(
            per_page, page_table, k, v, tokens, pos0, kv_heads, max_context, tpp, cache_rows,
            ts.slot, ts.block_end);
    else if (k_bits == 4 && v_bits == 4)
        kv_store_paged_rot_kernel<R, 4, 4><<<blocks, 256, 0, stream>>>(
            per_page, page_table, k, v, tokens, pos0, kv_heads, max_context, tpp, cache_rows,
            ts.slot, ts.block_end);
    else if (k_bits == 4 && v_bits == 8)
        kv_store_paged_rot_kernel<R, 4, 8><<<blocks, 256, 0, stream>>>(
            per_page, page_table, k, v, tokens, pos0, kv_heads, max_context, tpp, cache_rows,
            ts.slot, ts.block_end);
    else if (k_bits == 8 && v_bits == 4)
        kv_store_paged_rot_kernel<R, 8, 4><<<blocks, 256, 0, stream>>>(
            per_page, page_table, k, v, tokens, pos0, kv_heads, max_context, tpp, cache_rows,
            ts.slot, ts.block_end);
    else
        kv_store_paged_rot_kernel<R, 8, 8><<<blocks, 256, 0, stream>>>(
            per_page, page_table, k, v, tokens, pos0, kv_heads, max_context, tpp, cache_rows,
            ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_attention_gqa_paged_rot(int k_bits, int v_bits, int per_page, const float* q,
                                    const std::uint64_t* page_table, int tokens, int pos0,
                                    int max_context, int q_heads, int kv_heads, float* out,
                                    float score_scale, int window, int tpp, int cache_rows,
                                    const float* k_window, const float* v_window,
                                const float* k_group_scales, hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(tokens * q_heads);
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    const std::uint64_t kv_elems =
        std::uint64_t(tokens) *
        (std::uint64_t(std::min(max_context, pos0 + tokens)) + 1ull) *
        std::uint64_t(kv_heads) * std::size_t(R * 32);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_paged_rot_kernel", blocks, 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull + kv_elems * 2ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    if (k_bits == 130 && v_bits == 132)
        attention_gqa_paged_rot_kernel<R, 130, 132><<<blocks, 128, smem, stream>>>(
            per_page, q, page_table, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, tpp, cache_rows, k_window, v_window, k_group_scales, ts.slot,
            ts.block_end);
    else if (k_bits == 130 && v_bits == 131)
        attention_gqa_paged_rot_kernel<R, 130, 131><<<blocks, 128, smem, stream>>>(
            per_page, q, page_table, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, tpp, cache_rows, k_window, v_window, k_group_scales, ts.slot,
            ts.block_end);
    else if (k_bits == 2 && v_bits == 2)
        attention_gqa_paged_rot_kernel<R, 2, 2><<<blocks, 128, smem, stream>>>(
            per_page, q, page_table, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, tpp, cache_rows, k_window, v_window, k_group_scales, ts.slot,
                                   ts.block_end);
    else if (k_bits == 4 && v_bits == 4)
        attention_gqa_paged_rot_kernel<R, 4, 4><<<blocks, 128, smem, stream>>>(
            per_page, q, page_table, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, tpp, cache_rows, k_window, v_window, k_group_scales, ts.slot,
                                   ts.block_end);
    else if (k_bits == 4 && v_bits == 8)
        attention_gqa_paged_rot_kernel<R, 4, 8><<<blocks, 128, smem, stream>>>(
            per_page, q, page_table, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, tpp, cache_rows, k_window, v_window, k_group_scales, ts.slot,
                                   ts.block_end);
    else if (k_bits == 8 && v_bits == 4)
        attention_gqa_paged_rot_kernel<R, 8, 4><<<blocks, 128, smem, stream>>>(
            per_page, q, page_table, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, tpp, cache_rows, k_window, v_window, k_group_scales, ts.slot,
                                   ts.block_end);
    else
        attention_gqa_paged_rot_kernel<R, 8, 8><<<blocks, 128, smem, stream>>>(
            per_page, q, page_table, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, tpp, cache_rows, k_window, v_window, k_group_scales, ts.slot,
                                   ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_qsa_sparse_attention_paged_rot(int k_bits, int v_bits, int per_page,
                                           const float* q,
                                           const std::uint64_t* page_table,
                                           const int* selected, const int* counts, int tokens,
                                           int pos0, int max_context, int q_heads,
                                           int kv_heads, int tpp, int block_budget, float* out,
                                           float score_scale, int cache_rows, const float* k_window,
                                           const float* v_window,
                                           const float* k_group_scales,
                                           hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(tokens * q_heads);
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    const std::uint64_t kv_elems =
        std::uint64_t(tokens) * (std::uint64_t(block_budget) * 4ull + 3ull) *
        std::uint64_t(kv_heads) * std::size_t(R * 32);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_qsa_sparse_attention_paged_rot", blocks, 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull + kv_elems * 2ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    if (k_bits == 2 && v_bits == 2)
        qsa_sparse_attention_paged_rot_kernel<R, 2, 2><<<blocks, 128, smem, stream>>>(
            per_page, q, page_table, selected, counts, tokens, pos0, max_context, q_heads,
            kv_heads, tpp, block_budget, out, score_scale, cache_rows, k_window, v_window, k_group_scales,
                                   ts.slot, ts.block_end);
    else if (k_bits == 4 && v_bits == 4)
        qsa_sparse_attention_paged_rot_kernel<R, 4, 4><<<blocks, 128, smem, stream>>>(
            per_page, q, page_table, selected, counts, tokens, pos0, max_context, q_heads,
            kv_heads, tpp, block_budget, out, score_scale, cache_rows, k_window, v_window, k_group_scales,
                                   ts.slot, ts.block_end);
    else if (k_bits == 4 && v_bits == 8)
        qsa_sparse_attention_paged_rot_kernel<R, 4, 8><<<blocks, 128, smem, stream>>>(
            per_page, q, page_table, selected, counts, tokens, pos0, max_context, q_heads,
            kv_heads, tpp, block_budget, out, score_scale, cache_rows, k_window, v_window, k_group_scales,
                                   ts.slot, ts.block_end);
    else if (k_bits == 8 && v_bits == 4)
        qsa_sparse_attention_paged_rot_kernel<R, 8, 4><<<blocks, 128, smem, stream>>>(
            per_page, q, page_table, selected, counts, tokens, pos0, max_context, q_heads,
            kv_heads, tpp, block_budget, out, score_scale, cache_rows, k_window, v_window, k_group_scales,
                                   ts.slot, ts.block_end);
    else
        qsa_sparse_attention_paged_rot_kernel<R, 8, 8><<<blocks, 128, smem, stream>>>(
            per_page, q, page_table, selected, counts, tokens, pos0, max_context, q_heads,
            kv_heads, tpp, block_budget, out, score_scale, cache_rows, k_window, v_window, k_group_scales,
                                   ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

} // namespace

void qsa_sparse_attention_rot_f32(int k_bits, int v_bits, const float* q,
                                  const std::uint8_t* k_cache, const std::uint8_t* v_cache,
                                  const int* selected, const int* counts, int tokens, int pos0,
                                  int max_context, int q_heads, int kv_heads, int head_dim,
                                  int block_budget, float* out, hipStream_t stream,
                                  float score_scale, int cache_rows) {
    if (tokens <= 0) return;
    const bool kivi = (k_bits == 130 && (v_bits == 131 || v_bits == 132));
    const bool bits_ok =
        (k_bits == 2 && v_bits == 2) ||
        ((k_bits == 4 || k_bits == 8) && (v_bits == 4 || v_bits == 8)) || kivi;
    if (!bits_ok)
        throw std::invalid_argument(
            "qsa_sparse_attention_rot_f32: supports 2/2 and 4/8-bit K and V, or kivi");
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    switch (head_dim) {
    case 32:
        launch_qsa_sparse_attention_rot<1>(k_bits, v_bits, q, k_cache, v_cache, selected,
                                           counts, tokens, pos0, max_context, q_heads, kv_heads,
                                           block_budget, out, score_scale, cache_rows, stream);
        break;
    case 64:
        launch_qsa_sparse_attention_rot<2>(k_bits, v_bits, q, k_cache, v_cache, selected,
                                           counts, tokens, pos0, max_context, q_heads, kv_heads,
                                           block_budget, out, score_scale, cache_rows, stream);
        break;
    case 128:
        launch_qsa_sparse_attention_rot<4>(k_bits, v_bits, q, k_cache, v_cache, selected,
                                           counts, tokens, pos0, max_context, q_heads, kv_heads,
                                           block_budget, out, score_scale, cache_rows, stream);
        break;
    case 256:
        launch_qsa_sparse_attention_rot<8>(k_bits, v_bits, q, k_cache, v_cache, selected,
                                           counts, tokens, pos0, max_context, q_heads, kv_heads,
                                           block_budget, out, score_scale, cache_rows, stream);
        break;
    case 512:
        launch_qsa_sparse_attention_rot<16>(k_bits, v_bits, q, k_cache, v_cache, selected,
                                            counts, tokens, pos0, max_context, q_heads,
                                            kv_heads, block_budget, out, score_scale, cache_rows,
                                            stream);
        break;
    default:
        throw std::invalid_argument(
            "qsa_sparse_attention_rot_f32: unsupported head_dim");
    }
}

void qsa_sparse_attention_nvfp4_f32(const float* q, const std::uint8_t* k_cache,
                                    const std::uint8_t* v_cache, const int* selected,
                                    const int* counts, int tokens, int pos0, int max_context,
                                    int q_heads, int kv_heads, int head_dim, int block_budget,
                                    float* out, hipStream_t stream, float score_scale,
                                    int cache_rows, bool flagrot_k) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    auto run = [&](auto tag) {
        constexpr int R = decltype(tag)::value;
        if (flagrot_k)
            launch_qsa_sparse_attention_nvfp4<R, true>(
                q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
                kv_heads, block_budget, out, score_scale, cache_rows, stream);
        else
            launch_qsa_sparse_attention_nvfp4<R, false>(
                q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
                kv_heads, block_budget, out, score_scale, cache_rows, stream);
    };
    switch (head_dim) {
    case 32: run(std::integral_constant<int, 1>{}); break;
    case 64: run(std::integral_constant<int, 2>{}); break;
    case 128: run(std::integral_constant<int, 4>{}); break;
    case 256: run(std::integral_constant<int, 8>{}); break;
    case 512: run(std::integral_constant<int, 16>{}); break;
    default:
        throw std::invalid_argument("qsa_sparse_attention_nvfp4_f32: unsupported head_dim");
    }
}

void qsa_sparse_attention_nvfp4_qjl_f32(const float* q, const std::uint8_t* k_cache,
                                        const std::uint8_t* v_cache, const int* selected,
                                        const int* counts, int tokens, int pos0,
                                        int max_context, int q_heads, int kv_heads,
                                        int head_dim, int block_budget, float* out,
                                        hipStream_t stream, float score_scale,
                                        int cache_rows) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    auto run = [&](auto tag) {
        constexpr int R = decltype(tag)::value;
        launch_qsa_sparse_attention_nvfp4_qjl<R>(
            q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
            kv_heads, block_budget, out, score_scale, cache_rows, stream);
    };
    switch (head_dim) {
    case 32: run(std::integral_constant<int, 1>{}); break;
    case 64: run(std::integral_constant<int, 2>{}); break;
    case 128: run(std::integral_constant<int, 4>{}); break;
    case 256: run(std::integral_constant<int, 8>{}); break;
    case 512: run(std::integral_constant<int, 16>{}); break;
    default:
        throw std::invalid_argument("qsa_sparse_attention_nvfp4_qjl_f32: unsupported head_dim");
    }
}

void qsa_sparse_attention_saw_f32(const float* q, const std::uint8_t* k_cache,
                                  const std::uint8_t* v_cache, const int* selected,
                                  const int* counts, int tokens, int pos0, int max_context,
                                  int q_heads, int kv_heads, int head_dim, int block_budget,
                                  float* out, hipStream_t stream, float score_scale,
                                  int cache_rows) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    auto run = [&](auto tag) {
        constexpr int R = decltype(tag)::value;
        launch_qsa_sparse_attention_saw<R>(
            q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
            kv_heads, block_budget, out, score_scale, cache_rows, stream);
    };
    switch (head_dim) {
    case 128: run(std::integral_constant<int, 4>{}); break;
    case 256: run(std::integral_constant<int, 8>{}); break;
    case 512: run(std::integral_constant<int, 16>{}); break;
    default:
        throw std::invalid_argument("qsa_sparse_attention_saw_f32: unsupported head_dim");
    }
}

void qsa_sparse_attention_kvlinc_f32(const float* q, const std::uint8_t* k_cache,
                                     const std::uint8_t* v_cache, const int* selected,
                                     const int* counts, int tokens, int pos0,
                                     int max_context, int q_heads, int kv_heads, int head_dim,
                                     int block_budget, float* out, hipStream_t stream,
                                     float score_scale, bool qjl) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    auto run = [&](auto tag) {
        constexpr int R = decltype(tag)::value;
        if (qjl)
            launch_qsa_sparse_attention_kvlinc<R, true>(
                q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
                kv_heads, block_budget, out, score_scale, stream);
        else
            launch_qsa_sparse_attention_kvlinc<R, false>(
                q, k_cache, v_cache, selected, counts, tokens, pos0, max_context, q_heads,
                kv_heads, block_budget, out, score_scale, stream);
    };
    switch (head_dim) {
    case 128: run(std::integral_constant<int, 4>{}); break;
    case 256: run(std::integral_constant<int, 8>{}); break;
    case 512: run(std::integral_constant<int, 16>{}); break;
    default:
        throw std::invalid_argument("qsa_sparse_attention_kvlinc_f32: unsupported head_dim");
    }
}

void kv_store_paged_rot_f32(int k_bits, int v_bits, int per_page,
                            const std::uint64_t* page_table, const float* k, const float* v,
                            int tokens, int pos0, int kv_heads, int head_dim, int tpp,
                            int max_context, int cache_rows, hipStream_t stream) {
    if (tokens <= 0) return;
    const bool bits_ok =
        (k_bits == 2 && v_bits == 2) ||
        ((k_bits == 4 || k_bits == 8) && (v_bits == 4 || v_bits == 8));
    if (!bits_ok)
        throw std::invalid_argument("kv_store_paged_rot_f32: supports 2/2 and 4/8-bit K/V");
    auto run = [&](auto tag) {
        constexpr int R = decltype(tag)::value;
        launch_kv_store_paged_rot<R>(k_bits, v_bits, per_page, page_table, k, v, tokens,
                                     pos0, kv_heads, max_context, tpp, cache_rows, stream);
    };
    switch (head_dim) {
    case 32: run(std::integral_constant<int, 1>{}); break;
    case 64: run(std::integral_constant<int, 2>{}); break;
    case 128: run(std::integral_constant<int, 4>{}); break;
    case 256: run(std::integral_constant<int, 8>{}); break;
    case 512: run(std::integral_constant<int, 16>{}); break;
    default:
        throw std::invalid_argument("kv_store_paged_rot_f32: unsupported head_dim");
    }
}

void kv_store_paged_kivi_f32(int v_bits, int per_page, const std::uint64_t* page_table,
                             const float* k, const float* v, int tokens, int pos0,
                             int kv_heads, int head_dim, int tpp, int max_context,
                             hipStream_t stream, float* k_window, float* v_window,
                             float* k_group_scales) {
    if (tokens <= 0) return;
    if (head_dim <= 0 || (head_dim % 32) != 0 || head_dim > 512)
        throw std::invalid_argument("kv_store_paged_kivi_f32: head_dim must be 32..512");
    if ((max_context % 32) != 0)
        throw std::invalid_argument("kv_store_paged_kivi_f32: max_context must be % 32");
    const unsigned warps = static_cast<unsigned>(tokens * kv_heads);
    const unsigned blocks = (warps + 7) / 8;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_paged_kivi_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * head_dim * 9ull,
        std::uint64_t(tokens) * kv_heads * head_dim * 2ull);
    auto run = [&](auto tag) {
        constexpr int R = decltype(tag)::value;
        if (v_bits == 1)
            kv_store_paged_kivi_kernel<R, 1><<<blocks, 256, 0, stream>>>(
                per_page, page_table, k, v, tokens, pos0, kv_heads, head_dim, max_context,
                tpp, k_window, v_window, k_group_scales, ts.slot, ts.block_end);
        else
            kv_store_paged_kivi_kernel<R, 2><<<blocks, 256, 0, stream>>>(
                per_page, page_table, k, v, tokens, pos0, kv_heads, head_dim, max_context,
                tpp, k_window, v_window, k_group_scales, ts.slot, ts.block_end);
    };
    switch (head_dim) {
    case 32: run(std::integral_constant<int, 1>{}); break;
    case 64: run(std::integral_constant<int, 2>{}); break;
    case 128: run(std::integral_constant<int, 4>{}); break;
    case 256: run(std::integral_constant<int, 8>{}); break;
    case 512: run(std::integral_constant<int, 16>{}); break;
    default:
        throw std::invalid_argument("kv_store_paged_kivi_f32: unsupported head_dim");
    }
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

std::size_t qsa_paged_kivi_slot_bytes(int kv_heads, int head_dim, int v_bits) {
    if (kv_heads <= 0 || head_dim <= 0 || (head_dim % 32) != 0 || head_dim > 512) return 0;
    if (v_bits != 1 && v_bits != 2) return 0;
    switch (head_dim) {
    case 32: return std::size_t(KiviPagedSlot<1>::bytes(kv_heads, v_bits));
    case 64: return std::size_t(KiviPagedSlot<2>::bytes(kv_heads, v_bits));
    case 128: return std::size_t(KiviPagedSlot<4>::bytes(kv_heads, v_bits));
    case 256: return std::size_t(KiviPagedSlot<8>::bytes(kv_heads, v_bits));
    case 512: return std::size_t(KiviPagedSlot<16>::bytes(kv_heads, v_bits));
    default: return 0;
    }
}

void attention_gqa_paged_rot_f32(int k_bits, int v_bits, int per_page, const float* q,
                                 const std::uint64_t* page_table, int tokens, int pos0,
                                 int max_context, int q_heads, int kv_heads, int head_dim,
                                 int tpp, float* out, hipStream_t stream, float score_scale,
                                 int window, int cache_rows, const float* k_window,
                                   const float* v_window, const float* k_group_scales) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const bool kivi = (k_bits == 130 && (v_bits == 131 || v_bits == 132));
    const bool bits_ok =
        (k_bits == 2 && v_bits == 2) ||
        ((k_bits == 4 || k_bits == 8) && (v_bits == 4 || v_bits == 8)) || kivi;
    if (!bits_ok)
        throw std::invalid_argument(
            "attention_gqa_paged_rot_f32: supports 2/2, 4/8-bit K/V and kivi");
    if (kivi && (k_window == nullptr || v_window == nullptr || k_group_scales == nullptr))
        throw std::invalid_argument(
            "attention_gqa_paged_rot_f32: kivi needs the window and group-scale buffers");
    if (kivi && (max_context % 32) != 0)
        throw std::invalid_argument(
            "attention_gqa_paged_rot_f32: kivi needs max_context %% 32 == 0");
    auto run = [&](auto tag) {
        constexpr int R = decltype(tag)::value;
        launch_attention_gqa_paged_rot<R>(k_bits, v_bits, per_page, q, page_table, tokens,
                                         pos0, max_context, q_heads, kv_heads, out, score_scale,
                                         window, tpp, cache_rows, k_window, v_window, k_group_scales,
                                  stream);
    };
    switch (head_dim) {
    case 32: run(std::integral_constant<int, 1>{}); break;
    case 64: run(std::integral_constant<int, 2>{}); break;
    case 128: run(std::integral_constant<int, 4>{}); break;
    case 256: run(std::integral_constant<int, 8>{}); break;
    case 512: run(std::integral_constant<int, 16>{}); break;
    default:
        throw std::invalid_argument("attention_gqa_paged_rot_f32: unsupported head_dim");
    }
}

void qsa_sparse_attention_paged_rot_f32(int k_bits, int v_bits, int per_page, const float* q,
                                        const std::uint64_t* page_table, const int* selected,
                                        const int* counts, int tokens, int pos0,
                                        int max_context, int q_heads, int kv_heads,
                                        int head_dim, int tpp, int block_budget, float* out,
                                        hipStream_t stream, float score_scale,
                                        int cache_rows, const float* k_window,
                                           const float* v_window,
                                           const float* k_group_scales) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const bool bits_ok =
        (k_bits == 2 && v_bits == 2) ||
        ((k_bits == 4 || k_bits == 8) && (v_bits == 4 || v_bits == 8));
    if (!bits_ok)
        throw std::invalid_argument(
            "qsa_sparse_attention_paged_rot_f32: supports 2/2 and 4/8-bit K/V");
    auto run = [&](auto tag) {
        constexpr int R = decltype(tag)::value;
        launch_qsa_sparse_attention_paged_rot<R>(
            k_bits, v_bits, per_page, q, page_table, selected, counts, tokens, pos0,
            max_context, q_heads, kv_heads, tpp, block_budget, out, score_scale, cache_rows,
            k_window, v_window, k_group_scales, stream);
    };
    switch (head_dim) {
    case 32: run(std::integral_constant<int, 1>{}); break;
    case 64: run(std::integral_constant<int, 2>{}); break;
    case 128: run(std::integral_constant<int, 4>{}); break;
    case 256: run(std::integral_constant<int, 8>{}); break;
    case 512: run(std::integral_constant<int, 16>{}); break;
    default:
        throw std::invalid_argument("qsa_sparse_attention_paged_rot_f32: unsupported head_dim");
    }
}

void qsa_sparse_attention_int8_f32(const float* q, const std::uint8_t* k_cache,
                                   const std::uint8_t* v_cache, const int* selected,
                                   const int* counts, int tokens, int pos0, int max_context,
                                   int q_heads, int kv_heads, int head_dim, int block_budget,
                                   float* out, hipStream_t stream, float score_scale,
                                   int cache_rows, const int* parent) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    switch (head_dim) {
    case 32:
        launch_qsa_sparse_attention_int8<1>(q, k_cache, v_cache, selected, counts, tokens,
                                            pos0, max_context, q_heads, kv_heads, block_budget,
                                            out, score_scale, cache_rows, parent, stream);
        break;
    case 64:
        launch_qsa_sparse_attention_int8<2>(q, k_cache, v_cache, selected, counts, tokens,
                                            pos0, max_context, q_heads, kv_heads, block_budget,
                                            out, score_scale, cache_rows, parent, stream);
        break;
    case 128:
        launch_qsa_sparse_attention_int8<4>(q, k_cache, v_cache, selected, counts, tokens,
                                            pos0, max_context, q_heads, kv_heads, block_budget,
                                            out, score_scale, cache_rows, parent, stream);
        break;
    case 256:
        launch_qsa_sparse_attention_int8<8>(q, k_cache, v_cache, selected, counts, tokens,
                                            pos0, max_context, q_heads, kv_heads, block_budget,
                                            out, score_scale, cache_rows, parent, stream);
        break;
    case 512:
        launch_qsa_sparse_attention_int8<16>(q, k_cache, v_cache, selected, counts, tokens,
                                             pos0, max_context, q_heads, kv_heads, block_budget,
                                             out, score_scale, cache_rows, parent, stream);
        break;
    default:
        throw std::invalid_argument("qsa_sparse_attention_int8_f32: unsupported head_dim");
    }
}

__launch_bounds__(256) __global__ void hadamard_f32_kernel(
    const float* __restrict__ in, const float* __restrict__ signs, float* __restrict__ out,
    int tokens, int width, int block, int blocks_per_row, bool inverse,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int task = int(blockIdx.x);
    const int t = task / blocks_per_row;
    const int b = task % blocks_per_row;
    if (t >= tokens) return;
    __shared__ float s[1024];
    const int base_col = b * block;
    for (int i = int(threadIdx.x); i < block; i += 256) {
        float v = in[std::size_t(t) * width + base_col + i];
        if (!inverse) v *= signs[base_col + i];
        s[i] = v;
    }
    __syncthreads();
    for (int len = 1; len < block; len <<= 1) {
        for (int p = int(threadIdx.x); p < 512; p += 256) {
            const int blk = p / len;
            const int off = p % len;
            const int i0 = blk * 2 * len + off;
            const int i1 = i0 + len;
            const float a = s[i0];
            const float bb = s[i1];
            s[i0] = a + bb;
            s[i1] = a - bb;
        }
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(float(block));
    for (int i = int(threadIdx.x); i < block; i += 256) {
        float v = s[i] * inv;
        if (inverse) v *= signs[base_col + i];
        out[std::size_t(t) * width + base_col + i] = v;
    }
}

__launch_bounds__(256) __global__ void gdn_reorder_v_heads_kernel(
    const float* __restrict__ in, float* __restrict__ out, int tokens, int k_heads,
    int v_heads, int head_dim, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * v_heads * head_dim;
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int d = int(i % head_dim);
    const int s = int((i / head_dim) % v_heads);
    const int t = int(i / (std::int64_t(head_dim) * v_heads));
    const int per = v_heads / k_heads;
    const int h = (s % k_heads) * per + s / k_heads;
    out[std::size_t(t) * v_heads * head_dim + std::size_t(h) * head_dim + d] = in[i];
}

void hadamard_f32(const float* in, const float* signs, float* out, int tokens, int width,
                  int block, bool inverse, hipStream_t stream) {
    if (tokens <= 0 || width <= 0) return;
    if (block <= 0 || (block & (block - 1)) != 0 || block > 1024)
        throw std::invalid_argument("hadamard_f32: block must be a power of two <= 1024");
    if (width % block != 0) throw std::invalid_argument("hadamard_f32: width % block != 0");
    const int blocks_per_row = width / block;
    const unsigned grid = static_cast<unsigned>(tokens * blocks_per_row);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_hadamard", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * width * 8ull, std::uint64_t(tokens) * width * 4ull);
    hadamard_f32_kernel<<<grid, 256, 0, stream>>>(in, signs, out, tokens, width, block,
                                                  blocks_per_row, inverse, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void gdn_reorder_v_heads_f32(const float* in, float* out, int tokens, int k_heads, int v_heads,
                             int head_dim, hipStream_t stream) {
    if (tokens <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * v_heads * head_dim;
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "qwen4_gdn_reorder", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 4ull, std::uint64_t(total) * 4ull);
    gdn_reorder_v_heads_kernel<<<grid, 256, 0, stream>>>(
        in, out, tokens, k_heads, v_heads, head_dim, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

} // namespace rocminfer::ops::qwen4
