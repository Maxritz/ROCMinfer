// Inkling 2 native RDNA2 kernels.
#include "ops/inkling2_kernels.h"
#include "kv/kivi_layout.cuh"
#include "ops/device_math.cuh"
#include "core/hip_check.h"
#include "core/trace_device.cuh"
#include "core/trace_slot.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace rocminfer::ops::inkling2 {
namespace {
using namespace dev;

template <int N_COLS, int N_Q>
__launch_bounds__(256) __global__ void nf_rotate_quant_kernel(
    const float* __restrict__ x, const float* __restrict__ sign,
    const float* __restrict__ q, int tokens, float* __restrict__ scales,
    std::int8_t* __restrict__ quantized, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    constexpr int NH = N_COLS / N_Q;
    constexpr int GROUP = 128;
    constexpr int N_GROUPS = N_COLS / GROUP;
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int token = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    if (token >= tokens) return;
    __shared__ float sx[N_COLS];
    __shared__ int peak_bits[N_GROUPS];
    const float* xt = x + std::int64_t(token) * N_COLS;
    for (int i = lane; i < N_COLS; i += 256) sx[i] = xt[i] * sign[i];
    if (lane < N_GROUPS) peak_bits[lane] = 0;
    __syncthreads();

    int len = 1;
    if ((31 - __clz(NH)) & 1) {
        for (int i = lane; i < N_COLS / 2; i += 256) {
            const float a = sx[2 * i];
            const float b = sx[2 * i + 1];
            sx[2 * i] = a + b;
            sx[2 * i + 1] = a - b;
        }
        __syncthreads();
        len = 2;
    }
    for (; len < NH; len *= 4) {
        for (int i = lane; i < N_COLS / 4; i += 256) {
            const int j = ((i & ~(len - 1)) << 2) | (i & (len - 1));
            const float a = sx[j];
            const float b = sx[j + len];
            const float c = sx[j + 2 * len];
            const float d = sx[j + 3 * len];
            const float s0 = a + b, d0 = a - b, s1 = c + d, d1 = c - d;
            sx[j] = s0 + s1;
            sx[j + len] = d0 + d1;
            sx[j + 2 * len] = s0 - s1;
            sx[j + 3 * len] = d0 - d1;
        }
        __syncthreads();
    }

    const float inv_h = rsqrtf(float(NH));
    for (int j = lane; j < NH; j += 256) {
        float col[N_Q];
#pragma unroll
        for (int k = 0; k < N_Q; ++k) col[k] = inv_h * sx[k * NH + j];
#pragma unroll
        for (int i = 0; i < N_Q; ++i) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < N_Q; ++k) sum += q[i * N_Q + k] * col[k];
            sx[i * NH + j] = sum;
        }
    }
    __syncthreads();

    for (int i = lane; i < N_COLS; i += 256)
        atomicMax(&peak_bits[i / GROUP], __float_as_int(fabsf(sx[i])));
    __syncthreads();
    for (int i = lane; i < N_COLS; i += 256) {
        const int g = i / GROUP;
        const float peak = __int_as_float(peak_bits[g]);
        const float scale = peak > 0.0f ? peak / 127.0f : 0.0f;
        if (i % GROUP == 0) scales[std::int64_t(token) * N_GROUPS + g] = scale;
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        int value = static_cast<int>(nearbyintf(sx[i] * inv));
        value = max(-127, min(127, value));
        quantized[std::int64_t(token) * N_COLS + i] = static_cast<std::int8_t>(value);
    }
}

__launch_bounds__(256) __global__ void nf_scatter_rows_kernel(
    const float* __restrict__ src, const std::int32_t* __restrict__ row_to_vocab,
    int tokens, int rows, int vocab, float* __restrict__ dst,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = std::int64_t(tokens) * rows;
    if (i >= total) return;
    const int token = static_cast<int>(i / rows);
    const int row = static_cast<int>(i - std::int64_t(token) * rows);
    const int vocab_row = row_to_vocab[row];
    if (vocab_row >= 0 && vocab_row < vocab)
        dst[std::int64_t(token) * vocab + vocab_row] = src[i];
}

template <int N_COLS, int N_Q>
void launch_nf_rotate(const float* x, const float* sign, const float* q, int tokens,
                      float* scales, std::int8_t* quantized, hipStream_t stream) {
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.nf_rotate_quant", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * N_COLS * 8ull + std::uint64_t(N_COLS + N_Q * N_Q) * 4ull,
        std::uint64_t(tokens) * (N_COLS + N_COLS / 128) * 4ull);
    nf_rotate_quant_kernel<N_COLS, N_Q><<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        x, sign, q, tokens, scales, quantized, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

__device__ __forceinline__ float block_sum(float v, float* red, int nwarps) {
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    v = warp_sum_32(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < nwarps; ++w) total += red[w];
    __syncthreads();
    return total;
}

__launch_bounds__(256) __global__ void rmsnorm_rows_kernel(
    const float* __restrict__ x, const float* __restrict__ w, int rows, int width, float eps,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float red[8];
    const int t = int(blockIdx.x);
    if (t >= rows) return;
    const float* xt = x + std::int64_t(t) * width;
    float* ot = out + std::int64_t(t) * width;
    float ss = 0.0f;
    for (int d = int(threadIdx.x); d < width; d += 256) {
        const float v = xt[d];
        ss += v * v;
    }
    const float total = block_sum(ss, red, 8);
    const float inv = rsqrtf(total / float(width) + eps);
    for (int d = int(threadIdx.x); d < width; d += 256) {
        const float wv = w != nullptr ? w[d] : 1.0f;
        ot[d] = xt[d] * inv * wv;
    }
}

__launch_bounds__(256) __global__ void mix_kernel(
    MixPtrs states, int n_states, const float* __restrict__ queries, int n_queries, int tokens,
    int hidden, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float red[8];
    __shared__ float rmsv[32];
    __shared__ float score[32];
    const int task = int(blockIdx.x);
    const int t = task / n_queries;
    const int qi = task - t * n_queries;
    if (t >= tokens) return;
    const float* qrow = queries + std::int64_t(qi) * hidden;
    for (int s = 0; s < n_states; ++s) {
        const float* st = states.p[s] + std::int64_t(t) * hidden;
        float ss = 0.0f;
        for (int d = int(threadIdx.x); d < hidden; d += 256) {
            const float v = st[d];
            ss += v * v;
        }
        const float total = block_sum(ss, red, 8);
        const float r = rsqrtf(total / float(hidden) + 1e-6f);
        float dot = 0.0f;
        for (int d = int(threadIdx.x); d < hidden; d += 256)
            dot += st[d] * qrow[d];
        const float dtot = block_sum(dot, red, 8);
        if (threadIdx.x == 0) {
            rmsv[s] = r;
            score[s] = dtot * r * rsqrtf(float(hidden));
        }
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int s = 0; s < n_states; ++s) mx = fmaxf(mx, score[s]);
    float sum = 0.0f;
    float wt[32];
    for (int s = 0; s < n_states; ++s) {
        wt[s] = expf(score[s] - mx);
        sum += wt[s];
    }
    const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int s = 0; s < n_states; ++s) wt[s] *= inv_sum;
    float* orow = out + (std::int64_t(qi) * tokens + t) * hidden;
    for (int d = int(threadIdx.x); d < hidden; d += 256) {
        float acc = 0.0f;
        for (int s = 0; s < n_states; ++s)
            acc += wt[s] * (states.p[s][std::int64_t(t) * hidden + d] * rmsv[s]);
        orow[d] = acc;
    }
}

__launch_bounds__(256) __global__ void control_inputs_kernel(
    const float* __restrict__ x, const float* __restrict__ msg, float* __restrict__ concat,
    int tokens, int hidden, float eps, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float red[8];
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const float* xt = x + std::int64_t(t) * hidden;
    const float* mt = msg + std::int64_t(t) * hidden;
    float sx = 0.0f, sm = 0.0f;
    for (int d = int(threadIdx.x); d < hidden; d += 256) {
        const float a = xt[d], b = mt[d];
        sx += a * a;
        sm += b * b;
    }
    const float tx = block_sum(sx, red, 8);
    const float tm = block_sum(sm, red, 8);
    const float ix = rsqrtf(tx / float(hidden) + eps);
    const float im = rsqrtf(tm / float(hidden) + eps);
    float* out = concat + std::int64_t(t) * 2 * hidden;
    for (int d = int(threadIdx.x); d < hidden; d += 256) {
        out[d] = xt[d] * ix;
        out[hidden + d] = mt[d] * im;
    }
}

__launch_bounds__(256) __global__ void control_apply_kernel(
    const float* __restrict__ x, const float* __restrict__ msg, const float* __restrict__ gain,
    const float* __restrict__ forget, float* __restrict__ out, int n, TraceSlot* trace_slot,
    unsigned int* trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    for (int i = int(blockIdx.x) * 256 + int(threadIdx.x); i < n;
         i += int(gridDim.x) * 256) {
        const float xv = x[i];
        const float f = tanhf(forget[i]);
        const float g = tanhf(gain[i]);
        out[i] = xv - f * xv + g * msg[i];
    }
}

__launch_bounds__(128) __global__ void clip_qr_kernel(
    const float* __restrict__ q_raw, const float* __restrict__ r_raw,
    const float* __restrict__ q_clip, const float* __restrict__ r_clip,
    float* __restrict__ q_out, float* __restrict__ r_out, int tokens, int heads, int head_dim,
    int rel, float qk_clip, float rel_clip, bool log_scale, float alpha, float floor, int pos0,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float red[4];
    const int task = int(blockIdx.x);
    const int t = task / heads;
    const int h = task - t * heads;
    if (t >= tokens) return;
    const int tid = int(threadIdx.x);
    const int pos = pos0 + t;
    float tau = 1.0f;
    if (log_scale)
        tau = 1.0f + alpha * logf(fmaxf(1.0f, float(pos + 1) / floor));
    // Query head clip.
    const float* qp = q_raw + (std::int64_t(t) * heads + h) * head_dim;
    float* qo = q_out + (std::int64_t(t) * heads + h) * head_dim;
    float qv = 0.0f;
    if (tid < head_dim) {
        qv = qp[tid] * q_clip[std::int64_t(h) * head_dim + tid];
    }
    float total = block_sum(qv * qv, red, 4);
    if (tid < head_dim) {
        const float scale = fminf(1.0f, fmaxf(0.0f, qk_clip / (sqrtf(total) + 1e-6f))) * tau;
        qo[tid] = qv * scale;
    }
    // Relative feature clip (rel <= 32).
    const float* rp = r_raw + (std::int64_t(t) * heads + h) * rel;
    float* ro = r_out + (std::int64_t(t) * heads + h) * rel;
    float rv = 0.0f;
    if (tid < rel) rv = rp[tid] * r_clip[std::int64_t(h) * rel + tid];
    float rs = 0.0f;
    if (tid < rel) rs = rv * rv;
    // Sum over the first rel lanes via a full-block reduction (other lanes contribute 0).
    __syncthreads();
    const float rtot = block_sum(rs, red, 4);
    if (tid < rel) {
        const float scale = fminf(1.0f, fmaxf(0.0f, rel_clip / (sqrtf(rtot) + 1e-6f))) * tau;
        ro[tid] = rv * scale;
    }
}

__launch_bounds__(256) __global__ void shortconv_kernel(
    const float* __restrict__ x, int x_stride, int col_offset, const float* __restrict__ weight,
    const float* __restrict__ dynamic, int dyn_heads, const float* __restrict__ history,
    int history_slots, int slot_stride, int site_offset, int tokens, int channels, int pos0,
    float scale, float* __restrict__ out, int out_stride, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * channels;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int t = int(i / channels);
        const int ch = int(i - std::int64_t(t) * channels);
        const int p = pos0 + t;
        float in[4];
#pragma unroll
        for (int lag = 0; lag < 4; ++lag) {
            const int q = p - lag;
            float v = 0.0f;
            if (q < 0) {
                v = 0.0f;
            } else if (q >= pos0 && q - pos0 < tokens) {
                v = x[std::int64_t(q - pos0) * x_stride + col_offset + ch];
            } else {
                const int slot = q % history_slots;
                v = history[std::int64_t(slot) * slot_stride + site_offset + ch];
            }
            in[lag] = v;
        }
        float acc = in[0];
        const float* w = weight + std::int64_t(ch) * 4;
        acc += w[0] * in[3] + w[1] * in[2] + w[2] * in[1] + w[3] * in[0];
        if (dynamic != nullptr && dyn_heads > 0) {
            const int head_width = channels / dyn_heads;
            const int head = ch / head_width;
            const float* d = dynamic + (std::int64_t(t) * dyn_heads + head) * 4;
            acc += d[0] * in[0] + d[1] * in[1] + d[2] * in[2] + d[3] * in[3];
        }
        out[std::int64_t(t) * out_stride + ch] = acc * scale;
    }
}

__launch_bounds__(256) __global__ void history_commit_kernel(
    const float* __restrict__ x, int x_stride, int col_offset, int tokens, int channels,
    int pos0, float* __restrict__ history, int history_slots, int slot_stride, int site_offset,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * channels;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int t = int(i / channels);
        const int ch = int(i - std::int64_t(t) * channels);
        const int slot = (pos0 + t) % history_slots;
        history[std::int64_t(slot) * slot_stride + site_offset + ch] =
            x[std::int64_t(t) * x_stride + col_offset + ch];
    }
}

__launch_bounds__(32) __global__ void kv_finalize_f16_kernel(
    const float* __restrict__ kconv, const float* __restrict__ vconv, int tokens, int kv_heads,
    int head_dim, float qk_clip, float v_eps, std::uint16_t* __restrict__ k_cache,
    std::uint16_t* __restrict__ v_cache, int ring_slots, int pos0,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int task = int(blockIdx.x);
    const int t = task / kv_heads;
    const int kh = task - t * kv_heads;
    if (t >= tokens) return;
    const int lane = int(threadIdx.x);
    const int kv_dim = kv_heads * head_dim;
    const float* kp = kconv + std::int64_t(t) * kv_dim + kh * head_dim;
    const float* vp = vconv + std::int64_t(t) * kv_dim + kh * head_dim;
    float kv[4], vv[4];
    float sk = 0.0f, sv = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = 4 * lane + j;
        kv[j] = kp[d];
        vv[j] = vp[d];
        sk += kv[j] * kv[j];
        sv += vv[j] * vv[j];
    }
    const float tk = warp_sum_32(sk);
    const float tv = warp_sum_32(sv);
    const float kscale = fminf(1.0f, fmaxf(0.0f, qk_clip / (sqrtf(tk) + 1e-6f)));
    const float vinv = rsqrtf(tv / float(head_dim) + v_eps);
    const int slot = (pos0 + t) % ring_slots;
    const std::int64_t base = (std::int64_t(kh) * ring_slots + slot) * head_dim;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = 4 * lane + j;
        k_cache[base + d] = f32_to_fp16_rne(kv[j] * kscale);
        v_cache[base + d] = f32_to_fp16_rne(vv[j] * vinv);
    }
}

__launch_bounds__(256) __global__ void attention_kernel(
    const float* __restrict__ q, const float* __restrict__ r,
    const float* __restrict__ table, const float* __restrict__ sinks,
    const std::uint16_t* __restrict__ k_cache, const std::uint16_t* __restrict__ v_cache,
    const float* __restrict__ gate, float* __restrict__ out, int tokens, int q_heads,
    int kv_heads, int head_dim, int rel, int extent, int window, int ring_slots, int pos0,
    bool sliding, float scale, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int task = int(blockIdx.x) * 8 + warp;
    const int total = tokens * q_heads;
    if (task >= total) return;
    const int t = task / q_heads;
    const int h = task - t * q_heads;
    const int group = q_heads / kv_heads;
    const int kh = h / group;
    const int p = pos0 + t;
    const std::int64_t qbase = (std::int64_t(t) * q_heads + h) * head_dim;
    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = q[qbase + 4 * lane + j];
    const std::int64_t rbase = (std::int64_t(t) * q_heads + h) * rel;
    const float rreg = lane < rel ? r[rbase + lane] : 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY, l = 0.0f;
    const int lo = sliding ? max(0, p - window + 1) : 0;
    for (int kp = lo; kp <= p; ++kp) {
        const int slot = kp % ring_slots;
        const std::int64_t base = (std::int64_t(kh) * ring_slots + slot) * head_dim;
        float qk = 0.0f;
        float kvv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = 4 * lane + j;
            const float kxf = fp16_to_f32(k_cache[base + d]);
            qk += qv[j] * kxf;
            kvv[j] = kxf;
        }
        const float dotq = warp_sum_32(qk) * scale;
        const int dist = p - kp;
        float relb = 0.0f;
        if (rel > 0 && dist < extent && lane < rel)
            relb = rreg * table[std::int64_t(dist) * rel + lane];
        relb = warp_sum_32(relb);
        const float s = dotq + relb;
        if (s > m) {
            const float alpha = expf(m - s);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float vv = fp16_to_f32(v_cache[base + 4 * lane + j]);
                acc[j] = acc[j] * alpha + vv;
            }
            m = s;
        } else {
            const float w = expf(s - m);
            l += w;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float vv = fp16_to_f32(v_cache[base + 4 * lane + j]);
                acc[j] += w * vv;
            }
        }
        (void)kvv;
    }
    const float sink = sinks[std::int64_t(t) * q_heads + h];
    const float top = fmaxf(m, sink);
    const float w = expf(m - top);
    const float denom = l * w + expf(sink - top);
    const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
    const std::int64_t obase = (std::int64_t(t) * q_heads + h) * head_dim;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = 4 * lane + j;
        float o = acc[j] * w * inv;
        if (gate != nullptr) o *= sigmoid_f32(gate[obase + d]);
        out[obase + d] = o;
    }
}

// Split-KV decode variant of attention_kernel (F16 caches): one CTA per (pair, chunk),
// 8 warps stride the chunk's kp range into per-warp online-softmax state;
// attention_split_finalize_kernel merges chunks*8 states and applies the sink and gate.
__launch_bounds__(256) __global__ void attention_split_kernel(
    const float* __restrict__ q, const float* __restrict__ r,
    const float* __restrict__ table, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int q_heads, int kv_heads,
    int head_dim, int rel, int extent, int window, int ring_slots, int pos0, bool sliding,
    float scale, int chunks, float* __restrict__ state_m, float* __restrict__ state_l,
    float* __restrict__ state_acc, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int pair_block = int(blockIdx.x);
    const int pair = pair_block / chunks;
    const int chunk = pair_block - pair * chunks;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int t = pair / q_heads;
    const int h = pair - t * q_heads;
    if (t >= tokens) return;
    const int group = q_heads / kv_heads;
    const int kh = h / group;
    const int p = pos0 + t;
    const std::int64_t qbase = (std::int64_t(t) * q_heads + h) * head_dim;
    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = q[qbase + 4 * lane + j];
    const std::int64_t rbase = (std::int64_t(t) * q_heads + h) * rel;
    const float rreg = lane < rel ? r[rbase + lane] : 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY, l = 0.0f;
    const int lo = sliding ? max(0, p - window + 1) : 0;
    const int span = p - lo + 1;
    const int per = ((span + chunks - 1) / chunks + 7) & ~7;
    const int c0 = lo + chunk * per;
    const int c1 = min(p + 1, c0 + per);
    for (int kp = c0 + warp; kp < c1; kp += 8) {
        const int slot = kp % ring_slots;
        const std::int64_t base = (std::int64_t(kh) * ring_slots + slot) * head_dim;
        float qk = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = 4 * lane + j;
            qk += qv[j] * fp16_to_f32(k_cache[base + d]);
        }
        const float dotq = warp_sum_32(qk) * scale;
        const int dist = p - kp;
        float relb = 0.0f;
        if (rel > 0 && dist < extent && lane < rel)
            relb = rreg * table[std::int64_t(dist) * rel + lane];
        relb = warp_sum_32(relb);
        const float s = dotq + relb;
        if (s > m) {
            const float alpha = expf(m - s);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float vv = fp16_to_f32(v_cache[base + 4 * lane + j]);
                acc[j] = acc[j] * alpha + vv;
            }
            m = s;
        } else {
            const float w = expf(s - m);
            l += w;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float vv = fp16_to_f32(v_cache[base + 4 * lane + j]);
                acc[j] += w * vv;
            }
        }
    }
    const std::size_t sidx =
        (std::size_t(pair) * std::size_t(chunks) + std::size_t(chunk)) * 8ull +
        std::size_t(warp);
    if (lane == 0) {
        state_m[sidx] = m;
        state_l[sidx] = l;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) state_acc[sidx * 128 + 4 * lane + j] = acc[j];
}

__launch_bounds__(32) __global__ void attention_split_finalize_kernel(
    const float* __restrict__ state_m, const float* __restrict__ state_l,
    const float* __restrict__ state_acc, int tokens, int q_heads, int groups, int head_dim,
    const float* __restrict__ sinks, const float* __restrict__ gate, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int pair = int(blockIdx.x);
    const int t = pair / q_heads;
    const int h = pair - t * q_heads;
    if (t >= tokens) return;
    const int lane = int(threadIdx.x) & 31;
    const std::size_t base = std::size_t(pair) * std::size_t(groups);
    float gm = -INFINITY;
    for (int g = 0; g < groups; ++g) gm = fmaxf(gm, state_m[base + std::size_t(g)]);
    float gl = 0.0f;
    float gout[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = 0; g < groups; ++g) {
        const float mg = state_m[base + std::size_t(g)];
        const float s = (mg == -INFINITY) ? 0.0f : expf(mg - gm);
        gl += state_l[base + std::size_t(g)] * s;
        const float* aw = state_acc + (base + std::size_t(g)) * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j) gout[j] += s * aw[4 * lane + j];
    }
    const float sink = sinks[std::int64_t(t) * q_heads + h];
    const float top = fmaxf(gm, sink);
    const float w = expf(gm - top);
    const float denom = gl * w + expf(sink - top);
    const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
    const std::int64_t obase = (std::int64_t(t) * q_heads + h) * head_dim;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = 4 * lane + j;
        float o = gout[j] * w * inv;
        if (gate != nullptr) o *= sigmoid_f32(gate[obase + d]);
        out[obase + d] = o;
    }
}

__launch_bounds__(32) __global__ void route_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    const float* __restrict__ gu_scale, const float* __restrict__ down_scale, int tokens,
    int experts, int top_k, float scale, std::int32_t* __restrict__ ids,
    float* __restrict__ weights, float* __restrict__ pair_scale,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    if (threadIdx.x != 0) return;
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const float* row = logits + std::int64_t(t) * experts;
    unsigned used[4] = {0u, 0u, 0u, 0u};
    float psum = 0.0f;
    std::int32_t chosen[16];
    float probs[16];
    for (int k = 0; k < top_k && k < 16; ++k) {
        float best_sel = -INFINITY;
        int best_e = 0;
        float best_p = 0.0f;
        for (int e = 0; e < experts; ++e) {
            if (used[e >> 5] & (1u << (e & 31))) continue;
            const float p = sigmoid_f32(row[e]);
            const float sel = p + (bias != nullptr ? bias[e] : 0.0f);
            if (sel > best_sel ||
                (sel == best_sel && e < best_e)) {
                best_sel = sel;
                best_e = e;
                best_p = p;
            }
        }
        used[best_e >> 5] |= 1u << (best_e & 31);
        chosen[k] = best_e;
        probs[k] = best_p;
        psum += best_p;
    }
    const float inv = scale / (psum + 1e-20f);
    for (int k = 0; k < top_k && k < 16; ++k) {
        const int e = chosen[k];
        const std::size_t idx = std::size_t(t) * top_k + k;
        ids[idx] = e;
        const float ds = down_scale != nullptr ? down_scale[e] : 1.0f;
        weights[idx] = probs[k] * inv * ds;
        pair_scale[idx] = gu_scale != nullptr ? gu_scale[e] : 1.0f;
    }
}

__launch_bounds__(256) __global__ void situ_mul_kernel(
    const float* __restrict__ gu, int pairs, int width, float pair_scale, float gate_cap,
    float up_cap, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(pairs) * width;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int p = int(i / width);
        const int r = int(i - std::int64_t(p) * width);
        const std::int64_t base = std::int64_t(p) * 2 * width;
        const float g = gu[base + r] * pair_scale;
        const float u = gu[base + width + r] * pair_scale;
        const float gate = gate_cap * tanhf(g / gate_cap) * sigmoid_f32(g);
        out[i] = gate * (up_cap * tanhf(u / up_cap));
    }
}

__launch_bounds__(256) __global__ void softcap_kernel(float* __restrict__ x, std::int64_t n,
                                                      float cap,
                                                      TraceSlot* __restrict__ trace_slot,
                                                      unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < n;
         i += std::int64_t(gridDim.x) * 256)
        x[i] = cap * tanhf(x[i] / cap);
}

// ---- Quantized ROT KV for Inkling2 visits (head_dim == 128, R=4, 4/8-bit) ----
template <int R>
__device__ __forceinline__ void ink_rot_fwht(float (&v)[R], int lane) {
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
__device__ __forceinline__ constexpr int ink_rot_head_bytes() {
    return R * (Bits * 4);
}

template <int R, int Bits>
__device__ __forceinline__ std::size_t ink_rot_data_bytes(int rows, int kv_heads) {
    return (std::size_t(rows) * std::size_t(kv_heads) *
                std::size_t(ink_rot_head_bytes<R, Bits>()) +
            3u) &
           ~std::size_t(3u);
}

template <int R, int Bits>
__device__ __forceinline__ void ink_rot_store(std::uint8_t* cache, std::size_t head_index,
                                              std::size_t data_bytes, float (&v)[R],
                                              int lane) {
    std::uint8_t* data = cache + head_index * std::size_t(ink_rot_head_bytes<R, Bits>());
    std::uint8_t* scale_bytes = cache + data_bytes;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float amax = fabsf(v[r]);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        if constexpr (Bits == 4) {
            const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            int q = __float2int_rn(v[r] * inv);
            q = max(-7, min(7, q));
            const int qp = __shfl_xor(q, 1);
            if ((lane & 1) == 0)
                data[r * 16 + (lane >> 1)] =
                    static_cast<std::uint8_t>((q & 0xF) | ((qp & 0xF) << 4));
            if (lane == 0)
                reinterpret_cast<std::uint16_t*>(scale_bytes)[head_index * R + r] =
                    f32_to_bf16_rne(amax * (1.0f / 7.0f));
        } else {
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v[r] * inv);
            q = max(-127, min(127, q));
            data[r * 32 + lane] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            if (lane == 0)
                reinterpret_cast<float*>(scale_bytes)[head_index * R + r] =
                    amax * (1.0f / 127.0f);
        }
    }
}

template <int Bits>
__device__ __forceinline__ float ink_rot_load(const std::uint8_t* data,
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

template <int KBits, int VBits>
__launch_bounds__(32) __global__ void kv_finalize_rot_kernel(
    const float* __restrict__ kconv, const float* __restrict__ vconv, int tokens,
    int kv_heads, int head_dim, float qk_clip, float v_eps, std::uint8_t* __restrict__ k_cache,
    std::uint8_t* __restrict__ v_cache, int ring_slots, int pos0,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int R = 4;
    const int task = int(blockIdx.x);
    const int t = task / kv_heads;
    const int kh = task - t * kv_heads;
    if (t >= tokens) return;
    const int lane = int(threadIdx.x);
    const int kv_dim = kv_heads * head_dim;
    const float* kp = kconv + std::int64_t(t) * kv_dim + kh * head_dim;
    const float* vp = vconv + std::int64_t(t) * kv_dim + kh * head_dim;
    float kv[R], vv[R];
    float sk = 0.0f, sv = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        kv[r] = kp[d];
        vv[r] = vp[d];
        sk += kv[r] * kv[r];
        sv += vv[r] * vv[r];
    }
    const float tk = warp_sum_32(sk);
    const float tv = warp_sum_32(sv);
    const float kscale = fminf(1.0f, fmaxf(0.0f, qk_clip / (sqrtf(tk) + 1e-6f)));
    const float vinv = rsqrtf(tv / float(head_dim) + v_eps);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        kv[r] *= kscale;
        vv[r] *= vinv;
    }
    ink_rot_fwht<R>(kv, lane);
    ink_rot_fwht<R>(vv, lane);
    const int slot = (pos0 + t) % ring_slots;
    const std::size_t head_index = std::size_t(slot) * std::size_t(kv_heads) + kh;
    const std::size_t k_data_bytes = ink_rot_data_bytes<R, KBits>(ring_slots, kv_heads);
    const std::size_t v_data_bytes = ink_rot_data_bytes<R, VBits>(ring_slots, kv_heads);
    ink_rot_store<R, KBits>(k_cache, head_index, k_data_bytes, kv, lane);
    ink_rot_store<R, VBits>(v_cache, head_index, v_data_bytes, vv, lane);
}

// KIVI preparation: the same K L2 clip and V RMSNorm as kv_finalize_rot_kernel plus the
// Hadamard rotation, applied in place so the generic KIVI store can consume the rows.
__launch_bounds__(32) __global__ void kv_prepare_kivi_kernel(
    float* __restrict__ k, float* __restrict__ v, int tokens, int kv_heads, int head_dim,
    float qk_clip, float v_eps, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int R = 4;
    const int task = int(blockIdx.x);
    const int t = task / kv_heads;
    const int kh = task - t * kv_heads;
    if (t >= tokens) return;
    const int lane = int(threadIdx.x);
    const int kv_dim = kv_heads * head_dim;
    float* kp = k + std::int64_t(t) * kv_dim + kh * head_dim;
    float* vp = v + std::int64_t(t) * kv_dim + kh * head_dim;
    float kv[R], vv[R];
    float sk = 0.0f, sv = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        kv[r] = kp[d];
        vv[r] = vp[d];
        sk += kv[r] * kv[r];
        sv += vv[r] * vv[r];
    }
    const float tk = warp_sum_32(sk);
    const float tv = warp_sum_32(sv);
    const float kscale = fminf(1.0f, fmaxf(0.0f, qk_clip / (sqrtf(tk) + 1e-6f)));
    const float vinv = rsqrtf(tv / float(head_dim) + v_eps);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        kv[r] *= kscale;
        vv[r] *= vinv;
    }
    ink_rot_fwht<R>(kv, lane);
    ink_rot_fwht<R>(vv, lane);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        kp[d] = kv[r];
        vp[d] = vv[r];
    }
}

template <int KBits, int VBits>
__launch_bounds__(256) __global__ void attention_rot_kernel(
    const float* __restrict__ q, const float* __restrict__ r,
    const float* __restrict__ table, const float* __restrict__ sinks,
    const std::uint8_t* __restrict__ k_cache, const std::uint8_t* __restrict__ v_cache,
    const float* __restrict__ gate, float* __restrict__ out, int tokens, int q_heads,
    int kv_heads, int head_dim, int rel, int extent, int window, int ring_slots, int pos0,
    bool sliding, float scale, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int R = 4;
    constexpr int kDataHead = ink_rot_head_bytes<R, KBits>();
    constexpr int vDataHead = ink_rot_head_bytes<R, VBits>();
    constexpr int kScaleHead = (KBits == 4) ? R * 2 : R * 4;
    constexpr int vScaleHead = (VBits == 4) ? R * 2 : R * 4;
    constexpr bool kKivi = (KBits == 130 && (VBits == 131 || VBits == 132));
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int task = int(blockIdx.x) * 8 + warp;
    const int total = tokens * q_heads;
    if (task >= total) return;
    const int t = task / q_heads;
    const int h = task - t * q_heads;
    const int group = q_heads / kv_heads;
    const int kh = h / group;
    const int p = pos0 + t;
    const std::int64_t qbase = (std::int64_t(t) * q_heads + h) * head_dim;
    float qv[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) qv[rr] = q[qbase + lane + 32 * rr];
    ink_rot_fwht<R>(qv, lane);
    const std::int64_t rbase = (std::int64_t(t) * q_heads + h) * rel;
    const float rreg = lane < rel ? r[rbase + lane] : 0.0f;
    float acc[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) acc[rr] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    const int lo = sliding ? max(0, p - window + 1) : 0;
    const int pos_total = pos0 + tokens;
    const std::size_t elems = std::size_t(kv_heads) * head_dim;
    std::size_t k_pack_off = 0, k_sc_off = 0, v_sc_off = 0;
    if constexpr (kKivi) {
        k_pack_off = kivi::align256(kivi::win_bytes(kv_heads, head_dim));
        k_sc_off =
            kivi::align256(k_pack_off + kivi::pack_bytes(ring_slots, kv_heads, head_dim));
        v_sc_off = kivi::align256(
            k_pack_off + (VBits == 132 ? kivi::v1_pack_bytes(ring_slots, kv_heads, head_dim)
                                      : kivi::pack_bytes(ring_slots, kv_heads, head_dim)));
    }
    const float* k_win = reinterpret_cast<const float*>(k_cache);
    const float* v_win = reinterpret_cast<const float*>(v_cache);
    const std::uint8_t* k_pack = k_cache + k_pack_off;
    const std::uint8_t* v_pack = v_cache + k_pack_off;
    const float* k_sc = reinterpret_cast<const float*>(k_cache + k_sc_off);
    const float* v_sc = reinterpret_cast<const float*>(v_cache + v_sc_off);
    const std::size_t k_data_bytes = ink_rot_data_bytes<R, KBits>(ring_slots, kv_heads);
    const std::size_t v_data_bytes = ink_rot_data_bytes<R, VBits>(ring_slots, kv_heads);
    const std::uint8_t* k_scales_base = k_cache + k_data_bytes;
    const std::uint8_t* v_scales_base = v_cache + v_data_bytes;
    for (int kp = lo; kp <= p; ++kp) {
        const int slot = kp % ring_slots;
        const std::size_t head_index =
            std::size_t(slot) * std::size_t(kv_heads) + std::size_t(kh);
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(kDataHead);
        const std::uint8_t* kscale = k_scales_base + head_index * std::size_t(kScaleHead);
        float dot = 0.0f;
        if constexpr (kKivi) {
            if ((kp | 31) >= pos_total) {
                const float* kw =
                    k_win + std::size_t(kp % kivi::kWindow) * elems + kh * head_dim;
#pragma unroll
                for (int rr = 0; rr < R; ++rr) dot = fmaf(qv[rr], kw[lane + 32 * rr], dot);
            } else {
                const int kgroup = slot / kivi::kGroup;
                const std::uint8_t* kbytes =
                    k_pack + std::size_t(slot) * kv_heads * (head_dim / 4) +
                    kh * (head_dim / 4);
                const float* kscale =
                    k_sc + (std::size_t(kgroup) * kv_heads + kh) * head_dim * 2;
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    const int d = lane + 32 * rr;
                    const unsigned code = (kbytes[d >> 2] >> (2 * (d & 3))) & 3u;
                    dot = fmaf(qv[rr], float(code) * kscale[d * 2] + kscale[d * 2 + 1], dot);
                }
            }
        } else {
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
                dot = fmaf(qv[rr], ink_rot_load<KBits>(kdata, kscale, rr, lane), dot);
        }
        const float dotq = warp_sum_32(dot) * scale;
        const int dist = p - kp;
        float relb = 0.0f;
        if (rel > 0 && dist < extent && lane < rel)
            relb = rreg * table[std::int64_t(dist) * rel + lane];
        relb = warp_sum_32(relb);
        const float s = dotq + relb;
        const std::uint8_t* vdata = v_cache + head_index * std::size_t(vDataHead);
        const std::uint8_t* vscale = v_scales_base + head_index * std::size_t(vScaleHead);
        float vv[R];
        if constexpr (kKivi) {
            if ((kp | 31) >= pos_total) {
                const float* vw =
                    v_win + std::size_t(kp % kivi::kWindow) * elems + kh * head_dim;
#pragma unroll
                for (int rr = 0; rr < R; ++rr) vv[rr] = vw[lane + 32 * rr];
            } else {
                const float* vscale =
                    v_sc + (std::size_t(slot) * kv_heads + kh) * (head_dim / 32) * 2;
                if constexpr (VBits == 132) {
                    const unsigned* vwords = reinterpret_cast<const unsigned*>(
                        v_pack + (std::size_t(slot) * kv_heads + kh) * (head_dim / 8));
#pragma unroll
                    for (int rr = 0; rr < R; ++rr)
                        vv[rr] = float((vwords[rr] >> lane) & 1u) * vscale[rr * 2] +
                                 vscale[rr * 2 + 1];
                } else {
                    const std::uint8_t* vbytes =
                        v_pack + std::size_t(slot) * kv_heads * (head_dim / 4) +
                        kh * (head_dim / 4);
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        const int d = lane + 32 * rr;
                        const unsigned code = (vbytes[d >> 2] >> (2 * (d & 3))) & 3u;
                        vv[rr] = float(code) * vscale[rr * 2] + vscale[rr * 2 + 1];
                    }
                }
            }
        } else {
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
                vv[rr] = ink_rot_load<VBits>(vdata, vscale, rr, lane);
        }
        if (s > m) {
            const float alpha = expf(m - s);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int rr = 0; rr < R; ++rr) acc[rr] = acc[rr] * alpha + vv[rr];
            m = s;
        } else {
            const float w = expf(s - m);
            l += w;
#pragma unroll
            for (int rr = 0; rr < R; ++rr) acc[rr] = fmaf(w, vv[rr], acc[rr]);
        }
    }
    const float sink = sinks[std::int64_t(t) * q_heads + h];
    const float top = fmaxf(m, sink);
    const float w = expf(m - top);
    const float denom = l * w + expf(sink - top);
    const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
#pragma unroll
    for (int rr = 0; rr < R; ++rr) acc[rr] *= w * inv;
    ink_rot_fwht<R>(acc, lane);
    const std::int64_t obase = (std::int64_t(t) * q_heads + h) * head_dim;
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        const int d = lane + 32 * rr;
        float o = acc[rr];
        if (gate != nullptr) o *= sigmoid_f32(gate[obase + d]);
        out[obase + d] = o;
    }
}

// Split-KV decode variant of attention_rot_kernel: the causal span of each (token, head)
// pair is cut into `chunks` contiguous ranges, one CTA per (pair, chunk), and 8 warps
// stride the range into per-warp online-softmax state. The finalize kernel merges
// chunks*8 states and applies the sink, the gate and the inverse FWHT.
template <int KBits, int VBits>
__launch_bounds__(256) __global__ void attention_rot_split_kernel(
    const float* __restrict__ q, const float* __restrict__ r,
    const float* __restrict__ table, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int q_heads, int kv_heads,
    int head_dim, int rel, int extent, int window, int ring_slots, int pos0, bool sliding,
    float scale, int chunks, float* __restrict__ state_m, float* __restrict__ state_l,
    float* __restrict__ state_acc, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int R = 4;
    constexpr int kDataHead = ink_rot_head_bytes<R, KBits>();
    constexpr int vDataHead = ink_rot_head_bytes<R, VBits>();
    constexpr int kScaleHead = (KBits == 4) ? R * 2 : R * 4;
    constexpr int vScaleHead = (VBits == 4) ? R * 2 : R * 4;
    constexpr bool kKivi = (KBits == 130 && (VBits == 131 || VBits == 132));
    const int pair_block = int(blockIdx.x);
    const int pair = pair_block / chunks;
    const int chunk = pair_block - pair * chunks;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int t = pair / q_heads;
    const int h = pair - t * q_heads;
    if (t >= tokens) return;
    const int group = q_heads / kv_heads;
    const int kh = h / group;
    const int p = pos0 + t;
    const std::int64_t qbase = (std::int64_t(t) * q_heads + h) * head_dim;
    float qv[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) qv[rr] = q[qbase + lane + 32 * rr];
    ink_rot_fwht<R>(qv, lane);
    const std::int64_t rbase = (std::int64_t(t) * q_heads + h) * rel;
    const float rreg = lane < rel ? r[rbase + lane] : 0.0f;
    float acc[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) acc[rr] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    const int lo = sliding ? max(0, p - window + 1) : 0;
    const int span = p - lo + 1;
    const int per = ((span + chunks - 1) / chunks + 7) & ~7;
    const int c0 = lo + chunk * per;
    const int c1 = min(p + 1, c0 + per);
    const int pos_total = pos0 + tokens;
    const std::size_t elems = std::size_t(kv_heads) * head_dim;
    std::size_t k_pack_off = 0, k_sc_off = 0, v_sc_off = 0;
    if constexpr (kKivi) {
        k_pack_off = kivi::align256(kivi::win_bytes(kv_heads, head_dim));
        k_sc_off =
            kivi::align256(k_pack_off + kivi::pack_bytes(ring_slots, kv_heads, head_dim));
        v_sc_off = kivi::align256(
            k_pack_off + (VBits == 132 ? kivi::v1_pack_bytes(ring_slots, kv_heads, head_dim)
                                      : kivi::pack_bytes(ring_slots, kv_heads, head_dim)));
    }
    const float* k_win = reinterpret_cast<const float*>(k_cache);
    const float* v_win = reinterpret_cast<const float*>(v_cache);
    const std::uint8_t* k_pack = k_cache + k_pack_off;
    const std::uint8_t* v_pack = v_cache + k_pack_off;
    const float* k_sc = reinterpret_cast<const float*>(k_cache + k_sc_off);
    const float* v_sc = reinterpret_cast<const float*>(v_cache + v_sc_off);
    const std::size_t k_data_bytes = ink_rot_data_bytes<R, KBits>(ring_slots, kv_heads);
    const std::size_t v_data_bytes = ink_rot_data_bytes<R, VBits>(ring_slots, kv_heads);
    const std::uint8_t* k_scales_base = k_cache + k_data_bytes;
    const std::uint8_t* v_scales_base = v_cache + v_data_bytes;
    for (int kp = c0 + warp; kp < c1; kp += 8) {
        const int slot = kp % ring_slots;
        const std::size_t head_index =
            std::size_t(slot) * std::size_t(kv_heads) + std::size_t(kh);
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(kDataHead);
        const std::uint8_t* kscale = k_scales_base + head_index * std::size_t(kScaleHead);
        float dot = 0.0f;
        if constexpr (kKivi) {
            if ((kp | 31) >= pos_total) {
                const float* kw =
                    k_win + std::size_t(kp % kivi::kWindow) * elems + kh * head_dim;
#pragma unroll
                for (int rr = 0; rr < R; ++rr) dot = fmaf(qv[rr], kw[lane + 32 * rr], dot);
            } else {
                const int kgroup = slot / kivi::kGroup;
                const std::uint8_t* kbytes =
                    k_pack + std::size_t(slot) * kv_heads * (head_dim / 4) +
                    kh * (head_dim / 4);
                const float* kscale =
                    k_sc + (std::size_t(kgroup) * kv_heads + kh) * head_dim * 2;
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    const int d = lane + 32 * rr;
                    const unsigned code = (kbytes[d >> 2] >> (2 * (d & 3))) & 3u;
                    dot = fmaf(qv[rr], float(code) * kscale[d * 2] + kscale[d * 2 + 1], dot);
                }
            }
        } else {
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
                dot = fmaf(qv[rr], ink_rot_load<KBits>(kdata, kscale, rr, lane), dot);
        }
        const float dotq = warp_sum_32(dot) * scale;
        const int dist = p - kp;
        float relb = 0.0f;
        if (rel > 0 && dist < extent && lane < rel)
            relb = rreg * table[std::int64_t(dist) * rel + lane];
        relb = warp_sum_32(relb);
        const float s = dotq + relb;
        const std::uint8_t* vdata = v_cache + head_index * std::size_t(vDataHead);
        const std::uint8_t* vscale = v_scales_base + head_index * std::size_t(vScaleHead);
        float vv[R];
        if constexpr (kKivi) {
            if ((kp | 31) >= pos_total) {
                const float* vw =
                    v_win + std::size_t(kp % kivi::kWindow) * elems + kh * head_dim;
#pragma unroll
                for (int rr = 0; rr < R; ++rr) vv[rr] = vw[lane + 32 * rr];
            } else {
                const float* vscale2 =
                    v_sc + (std::size_t(slot) * kv_heads + kh) * (head_dim / 32) * 2;
                if constexpr (VBits == 132) {
                    const unsigned* vwords = reinterpret_cast<const unsigned*>(
                        v_pack + (std::size_t(slot) * kv_heads + kh) * (head_dim / 8));
#pragma unroll
                    for (int rr = 0; rr < R; ++rr)
                        vv[rr] = float((vwords[rr] >> lane) & 1u) * vscale2[rr * 2] +
                                 vscale2[rr * 2 + 1];
                } else {
                    const std::uint8_t* vbytes =
                        v_pack + std::size_t(slot) * kv_heads * (head_dim / 4) +
                        kh * (head_dim / 4);
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        const int d = lane + 32 * rr;
                        const unsigned code = (vbytes[d >> 2] >> (2 * (d & 3))) & 3u;
                        vv[rr] = float(code) * vscale2[rr * 2] + vscale2[rr * 2 + 1];
                    }
                }
            }
        } else {
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
                vv[rr] = ink_rot_load<VBits>(vdata, vscale, rr, lane);
        }
        if (s > m) {
            const float alpha = expf(m - s);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int rr = 0; rr < R; ++rr) acc[rr] = acc[rr] * alpha + vv[rr];
            m = s;
        } else {
            const float w = expf(s - m);
            l += w;
#pragma unroll
            for (int rr = 0; rr < R; ++rr) acc[rr] = fmaf(w, vv[rr], acc[rr]);
        }
    }
    const std::size_t sidx =
        (std::size_t(pair) * std::size_t(chunks) + std::size_t(chunk)) * 8ull +
        std::size_t(warp);
    if (lane == 0) {
        state_m[sidx] = m;
        state_l[sidx] = l;
    }
#pragma unroll
    for (int rr = 0; rr < R; ++rr) state_acc[sidx * (R * 32) + lane + 32 * rr] = acc[rr];
}

template <int KBits, int VBits>
__launch_bounds__(32) __global__ void attention_rot_split_finalize_kernel(
    const float* __restrict__ state_m, const float* __restrict__ state_l,
    const float* __restrict__ state_acc, int tokens, int q_heads, int groups,
    const float* __restrict__ sinks, const float* __restrict__ gate, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int R = 4;
    constexpr int kD = 128;
    const int pair = int(blockIdx.x);
    const int t = pair / q_heads;
    const int h = pair - t * q_heads;
    if (t >= tokens) return;
    const int lane = int(threadIdx.x) & 31;
    const std::size_t base = std::size_t(pair) * std::size_t(groups);
    float gm = -INFINITY;
    for (int g = 0; g < groups; ++g) gm = fmaxf(gm, state_m[base + std::size_t(g)]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) gout[rr] = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const float mg = state_m[base + std::size_t(g)];
        const float s = (mg == -INFINITY) ? 0.0f : expf(mg - gm);
        gl += state_l[base + std::size_t(g)] * s;
        const float* aw = state_acc + (base + std::size_t(g)) * (R * 32);
#pragma unroll
        for (int rr = 0; rr < R; ++rr) gout[rr] += s * aw[lane + 32 * rr];
    }
    const float sink = sinks[std::int64_t(t) * q_heads + h];
    const float top = fmaxf(gm, sink);
    const float w = expf(gm - top);
    const float denom = gl * w + expf(sink - top);
    const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
#pragma unroll
    for (int rr = 0; rr < R; ++rr) gout[rr] *= w * inv;
    ink_rot_fwht<R>(gout, lane);
    const std::int64_t obase = (std::int64_t(t) * q_heads + h) * kD;
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        const int d = lane + 32 * rr;
        float o = gout[rr];
        if (gate != nullptr) o *= sigmoid_f32(gate[obase + d]);
        out[obase + d] = o;
    }
}

// ---- DSpark drafter kernels ----

__launch_bounds__(256) __global__ void ds_mix_kernel(
    DSparkMixArgs a, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float red[8];
    const int t = int(blockIdx.x);
    if (t >= a.tokens) return;
    const int H = a.hidden;
    const int tid = int(threadIdx.x);
    for (int m = 0; m <= a.context_count; ++m) {
        const float* w = a.mix + std::int64_t(m) * a.tap_count;
        float* line = a.out + (std::int64_t(m) * a.tokens + t) * H;
        float ss = 0.0f;
        for (int d = tid; d < H; d += 256) {
            float x = 0.0f;
            for (int j = 0; j < a.tap_count; ++j)
                x += w[j] * a.taps[j][std::int64_t(t) * H + d];
            line[d] = x;
            ss += x * x;
        }
        const float total = block_sum(ss, red, 8);
        const float inv = rsqrtf(total / float(H) + a.eps);
        const float* nw = a.norm[m];
        if (m < a.context_count) {
            for (int d = tid; d < H; d += 256) line[d] = line[d] * inv * nw[d];
        } else {
            const bool ring_row = t >= a.ring_begin;
            float* rr = ring_row
                            ? a.ring + std::int64_t((a.pos0 + t) % a.ring_slots) * H
                            : nullptr;
            for (int d = tid; d < H; d += 256) {
                const float y = line[d] * inv * nw[d];
                line[d] = y;
                if (ring_row) rr[d] = y;
            }
        }
    }
}

__launch_bounds__(128) __global__ void ds_rotate_q_kernel(
    float* __restrict__ q, const float* __restrict__ norm, int rows, int heads, int D,
    int pos0, float eps, float theta, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int task = int(blockIdx.x);
    const int t = task / heads;
    const int h = task - t * heads;
    if (t >= rows) return;
    const int d = int(threadIdx.x);
    __shared__ float red[4];
    __shared__ float y[128];
    const std::int64_t base = (std::int64_t(t) * heads + h) * D;
    const float v = d < D ? q[base + d] : 0.0f;
    const float total = block_sum(v * v, red, 4);
    if (d < D) y[d] = v * rsqrtf(total / float(D) + eps) * norm[d];
    __syncthreads();
    if (d < D) {
        const int half = D / 2;
        const int i = d < half ? d : d - half;
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        double angle = double(pos0 + t) * pow(double(theta), -2.0 * double(i) / double(D));
        angle -= kTwoPi * rint(angle / kTwoPi);
        float sn = 0.0f, cs = 0.0f;
        sincosf(float(angle), &sn, &cs);
        q[base + d] = d < half ? y[d] * cs - y[d + half] * sn
                               : y[d] * cs + y[d - half] * sn;
    }
}

__launch_bounds__(128) __global__ void ds_store_kv_kernel(
    const float* __restrict__ kv, const float* __restrict__ key_norm, int rows, int kv_heads,
    int D, int stride, int pos0, float eps, float theta, int begin, int end,
    std::uint16_t* __restrict__ k_cache, std::uint16_t* __restrict__ v_cache, int slots,
    int ring, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int task = int(blockIdx.x);
    const int t = task / kv_heads;
    const int kvh = task - t * kv_heads;
    if (t >= rows || t < begin || t >= end) return;
    const int d = int(threadIdx.x);
    __shared__ float red[4];
    __shared__ float y[128];
    const float* krow = kv + std::int64_t(t) * stride + kvh * D;
    const float v = d < D ? krow[d] : 0.0f;
    const float total = block_sum(v * v, red, 4);
    if (d < D) y[d] = v * rsqrtf(total / float(D) + eps) * key_norm[d];
    __syncthreads();
    if (d < D) {
        const int half = D / 2;
        const int i = d < half ? d : d - half;
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        const int pos = pos0 + t;
        double angle = double(pos) * pow(double(theta), -2.0 * double(i) / double(D));
        angle -= kTwoPi * rint(angle / kTwoPi);
        float sn = 0.0f, cs = 0.0f;
        sincosf(float(angle), &sn, &cs);
        const float kr = d < half ? y[d] * cs - y[d + half] * sn
                                  : y[d] * cs + y[d - half] * sn;
        const int slot = ring > 0 ? pos % ring : pos;
        const std::int64_t at = (std::int64_t(kvh) * slots + slot) * D + d;
        k_cache[at] = f32_to_fp16_rne(kr);
        const float vv = kv[std::int64_t(t) * stride + (kv_heads + kvh) * D + d];
        v_cache[at] = f32_to_fp16_rne(vv);
    }
}

__launch_bounds__(256) __global__ void ds_joint_input_kernel(
    const float* __restrict__ state, const std::uint16_t* __restrict__ embed,
    const std::int32_t* __restrict__ prev, const float* __restrict__ hidden,
    const float* __restrict__ ctx, int rank, int hidden_size, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int k = 2 * rank + 2 * hidden_size;
    const int pv = *prev;
    for (int i = int(threadIdx.x); i < k; i += 256) {
        float v;
        if (i < rank) {
            v = state[i];
        } else if (i < 2 * rank) {
            v = bf16_to_f32(embed[std::int64_t(pv) * rank + (i - rank)]);
        } else if (i < 2 * rank + hidden_size) {
            v = hidden[i - 2 * rank];
        } else {
            v = ctx[i - 2 * rank - hidden_size];
        }
        out[i] = v;
    }
}

__launch_bounds__(256) __global__ void ds_joint_kernel(
    const float* __restrict__ x, const void* __restrict__ weight, int wtype,
    const float* __restrict__ bias, int rows, int k, float* __restrict__ joint,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float red[8];
    const int o = int(blockIdx.x);
    if (o >= rows) return;
    float acc = 0.0f;
    if (wtype == 30) {
        const auto* w = static_cast<const std::uint16_t*>(weight) + std::int64_t(o) * k;
        for (int i = int(threadIdx.x); i < k; i += 256) acc += bf16_to_f32(w[i]) * x[i];
    } else {
        const auto* w = static_cast<const float*>(weight) + std::int64_t(o) * k;
        for (int i = int(threadIdx.x); i < k; i += 256) acc += w[i] * x[i];
    }
    const float total = block_sum(acc, red, 8);
    if (threadIdx.x == 0) joint[o] = total + bias[o];
}

__launch_bounds__(256) __global__ void ds_markov_step_kernel(
    const float* __restrict__ joint, float* __restrict__ state,
    const std::uint16_t* __restrict__ markov_out, const float* __restrict__ out_bias,
    const std::int32_t* __restrict__ cand_ids, const float* __restrict__ cand_vals,
    std::int32_t* __restrict__ prev, std::int32_t* __restrict__ draft, int rank,
    int candidates, float cap, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float latent[256];
    __shared__ float wbest[8];
    __shared__ int wid[8];
    const int tid = int(threadIdx.x);
    if (tid < rank) latent[tid] = tanhf(joint[2 * rank + tid]);
    __syncthreads();
    float best = -INFINITY;
    int best_id = INT_MAX;
    for (int o = tid; o < candidates; o += 256) {
        const int v = cand_ids[o];
        const std::uint16_t* mrow = markov_out + std::int64_t(v) * rank;
        float dot = 0.0f;
        for (int r = 0; r < rank; ++r) dot += bf16_to_f32(mrow[r]) * latent[r];
        const float logit = cand_vals[o] + out_bias[v] + dot;
        const float sc = cap * tanhf(logit * (1.0f / cap));
        if (sc > best || (sc == best && v < best_id)) {
            best = sc;
            best_id = v;
        }
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best, off);
        const int oid = __shfl_xor(best_id, off);
        if (ov > best || (ov == best && oid < best_id)) {
            best = ov;
            best_id = oid;
        }
    }
    if (lane == 0) {
        wbest[warp] = best;
        wid[warp] = best_id;
    }
    __syncthreads();
    float fb = -INFINITY;
    int fi = INT_MAX;
    for (int w = 0; w < 8; ++w) {
        const float cv = wbest[w];
        const int ci = wid[w];
        if (cv > fb || (cv == fb && ci < fi)) {
            fb = cv;
            fi = ci;
        }
    }
    if (tid == 0) {
        *draft = fi;
        *prev = fi;
    }
    if (tid < rank) {
        const float gate = sigmoid_f32(joint[tid]);
        const float cand = tanhf(joint[rank + tid]);
        state[tid] = cand + gate * (state[tid] - cand);
    }
}

__launch_bounds__(256) __global__ void ds_candidates_kernel(
    const float* __restrict__ base, int rows, int vocab, int count,
    std::int32_t* __restrict__ out_ids, float* __restrict__ out_vals,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ unsigned hist[256];
    __shared__ unsigned s_hb, s_above_hi, s_above_lo, s_ties, s_thresh;
    __shared__ unsigned out_above, out_ties;
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const float* x = base + std::int64_t(row) * vocab;
    auto key_of = [](float v) -> unsigned {
        const unsigned u = __float_as_uint(v);
        return (u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u)) >> 16;
    };
    hist[tid] = 0;
    __syncthreads();
    for (int v = tid; v < vocab; v += 256) atomicAdd(&hist[key_of(x[v]) >> 8], 1u);
    __syncthreads();
    if (tid == 0) {
        unsigned cum = 0;
        int hb = 0;
        for (int b = 255; b >= 0; --b) {
            const unsigned c = hist[b];
            if (cum + c >= unsigned(count)) {
                hb = b;
                break;
            }
            cum += c;
        }
        s_hb = unsigned(hb);
        s_above_hi = cum;
    }
    __syncthreads();
    hist[tid] = 0;
    __syncthreads();
    const unsigned hb = s_hb;
    for (int v = tid; v < vocab; v += 256) {
        const unsigned key = key_of(x[v]);
        if ((key >> 8) == hb) atomicAdd(&hist[key & 255u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        const unsigned need = unsigned(count) - s_above_hi;
        unsigned cum = 0;
        int lb = 0;
        for (int b = 255; b >= 0; --b) {
            const unsigned c = hist[b];
            if (cum + c >= need) {
                lb = b;
                break;
            }
            cum += c;
        }
        s_above_lo = s_above_hi + cum;
        s_ties = unsigned(count) - s_above_lo;
        s_thresh = (hb << 8) | unsigned(lb);
    }
    __syncthreads();
    const unsigned threshold = s_thresh;
    const unsigned above_lo = s_above_lo;
    const unsigned ties_allowed = s_ties;
    if (tid == 0) {
        out_above = 0;
        out_ties = 0;
    }
    __syncthreads();
    float* vals = out_vals + std::int64_t(row) * count;
    std::int32_t* ids = out_ids + std::int64_t(row) * count;
    for (int v = tid; v < vocab; v += 256) {
        const float fv = x[v];
        const unsigned key = key_of(fv);
        if (key > threshold) {
            const unsigned slot = atomicAdd(&out_above, 1u);
            if (slot < unsigned(count)) {
                ids[slot] = v;
                vals[slot] = fv;
            }
        } else if (key == threshold) {
            const unsigned t = atomicAdd(&out_ties, 1u);
            if (t < ties_allowed) {
                const unsigned slot = above_lo + t;
                if (slot < unsigned(count)) {
                    ids[slot] = v;
                    vals[slot] = fv;
                }
            }
        }
    }
}

__launch_bounds__(128) __global__ void ds_attn_split_kernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, float* __restrict__ partial, int rows, int q_heads,
    int kv_heads, int D, int slots, int ring, int pos0, int window, float scale, int splits,
    int chunk, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int task = int(blockIdx.x);
    const int s = task % splits;
    const int rem = task / splits;
    const int kh = rem % kv_heads;
    const int t = rem / kv_heads;
    if (t >= rows) return;
    const int group = q_heads / kv_heads;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    if (warp >= group) return;
    const int h = kh * group + warp;
    const float* qrow = q + (std::int64_t(t) * q_heads + h) * D;
    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = qrow[lane + 32 * j] * scale;
    const int hi = pos0 + rows - 1;
    const int lo = window > 0 ? max(0, hi - window + 1) : 0;
    const int begin = lo + s * chunk;
    const int end = min(hi + 1, begin + chunk);
    float m = -INFINITY, l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const std::int64_t head_base = std::int64_t(kh) * slots * D;
    for (int p = begin; p < end; ++p) {
        const int slot = ring > 0 ? p % ring : p;
        const std::int64_t row_at = head_base + std::int64_t(slot) * D;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j;
            dot += qv[j] * __half2float(k_cache[row_at + idx]);
        }
        dot = warp_sum_32(dot);
        const float m_new = fmaxf(m, dot);
        const float sc = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float pw = expf(dot - m_new);
        l = l * sc + pw;
        m = m_new;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j;
            acc[j] = acc[j] * sc + pw * __half2float(v_cache[row_at + idx]);
        }
    }
    float* dst = partial + (std::int64_t(t * q_heads + h) * splits + s) * (D + 2);
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = acc[j];
    if (lane == 0) {
        dst[D] = m;
        dst[D + 1] = l;
    }
}

__launch_bounds__(128) __global__ void ds_attn_combine_kernel(
    const float* __restrict__ partial, float* __restrict__ out, int rows, int q_heads, int D,
    int splits, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int task = int(blockIdx.x);
    const int t = task / q_heads;
    const int h = task - t * q_heads;
    if (t >= rows) return;
    const int d = int(threadIdx.x);
    if (d >= D) return;
    const int width = D + 2;
    const float* base = partial + std::int64_t(t * q_heads + h) * splits * width;
    float M = -INFINITY;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, base[s * width + D]);
    if (M == -INFINITY) {
        out[(std::int64_t(t) * q_heads + h) * D + d] = 0.0f;
        return;
    }
    float sum = 0.0f, acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float ms = base[s * width + D];
        if (ms == -INFINITY) continue;
        const float w = expf(ms - M);
        sum += base[s * width + D + 1] * w;
        acc += base[s * width + d] * w;
    }
    out[(std::int64_t(t) * q_heads + h) * D + d] = sum > 0.0f ? acc / sum : 0.0f;
}

} // namespace

void rmsnorm_rows_f32(const float* x, const float* w, int rows, int width, float eps,
                      float* out, hipStream_t stream) {
    if (rows <= 0) return;
    const unsigned grid = static_cast<unsigned>(rows);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.rmsnorm_rows", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(rows) * width * 8ull, std::uint64_t(rows) * width * 4ull);
    rmsnorm_rows_kernel<<<grid, 256, 0, stream>>>(x, w, rows, width, eps, out, ts.slot,
                                                  ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void mix_f32(const MixPtrs& states, int n_states, const float* queries, int n_queries,
             int tokens, int hidden, float* out, hipStream_t stream) {
    if (tokens <= 0 || n_queries <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * n_queries);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.mix", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * n_queries * n_states * hidden * 4ull,
        std::uint64_t(tokens) * n_queries * hidden * 4ull);
    mix_kernel<<<grid, 256, 0, stream>>>(states, n_states, queries, n_queries, tokens, hidden,
                                         out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void control_inputs_f32(const float* x, const float* message, float* concat, int tokens,
                        int hidden, float eps, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.control_inputs", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * hidden * 16ull, std::uint64_t(tokens) * hidden * 8ull);
    control_inputs_kernel<<<grid, 256, 0, stream>>>(x, message, concat, tokens, hidden, eps,
                                                    ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void control_apply_f32(const float* x, const float* message, const float* gain,
                       const float* forget, float* out, int n, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.control_apply", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(n) * 16ull, std::uint64_t(n) * 4ull);
    control_apply_kernel<<<blocks, 256, 0, stream>>>(x, message, gain, forget, out, n,
                                                     ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void clip_qr_f32(const float* q_raw, const float* r_raw, const float* q_clip,
                 const float* r_clip, float* q_out, float* r_out, int tokens, int heads,
                 int head_dim, int rel, float qk_clip, float rel_clip, bool log_scale,
                 float alpha, float floor, int pos0, hipStream_t stream) {
    if (tokens <= 0 || heads <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.clip_qr", grid, 1, 1, 128, 1, 1, 0,
        std::uint64_t(tokens) * heads * (head_dim + rel) * 8ull,
        std::uint64_t(tokens) * heads * (head_dim + rel) * 4ull);
    clip_qr_kernel<<<grid, 128, 0, stream>>>(q_raw, r_raw, q_clip, r_clip, q_out, r_out,
                                             tokens, heads, head_dim, rel, qk_clip, rel_clip,
                                             log_scale, alpha, floor, pos0, ts.slot,
                                             ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void shortconv_f32(const float* x, int x_stride, int col_offset, const float* weight,
                   const float* dynamic, int dyn_heads, const float* history,
                   int history_slots, int slot_stride, int site_offset, int tokens,
                   int channels, int pos0, float scale, float* out, int out_stride,
                   hipStream_t stream) {
    if (tokens <= 0 || channels <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * channels;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.shortconv", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 24ull, std::uint64_t(total) * 4ull);
    shortconv_kernel<<<blocks, 256, 0, stream>>>(
        x, x_stride, col_offset, weight, dynamic, dyn_heads, history, history_slots,
        slot_stride, site_offset, tokens, channels, pos0, scale, out, out_stride, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void history_commit_f32(const float* x, int x_stride, int col_offset, int tokens, int channels,
                        int pos0, float* history, int history_slots, int slot_stride,
                        int site_offset, hipStream_t stream) {
    if (tokens <= 0 || channels <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * channels;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.history_commit", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 4ull, std::uint64_t(total) * 4ull);
    history_commit_kernel<<<blocks, 256, 0, stream>>>(
        x, x_stride, col_offset, tokens, channels, pos0, history, history_slots, slot_stride,
        site_offset, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void kv_finalize_f16(const float* kconv, const float* vconv, int tokens, int kv_heads,
                     int head_dim, float qk_clip, float v_eps, std::uint16_t* k_cache,
                     std::uint16_t* v_cache, int ring_slots, int pos0, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * kv_heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.kv_finalize", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * head_dim * 8ull,
        std::uint64_t(tokens) * kv_heads * head_dim * 4ull);
    kv_finalize_f16_kernel<<<grid, 32, 0, stream>>>(
        kconv, vconv, tokens, kv_heads, head_dim, qk_clip, v_eps, k_cache, v_cache,
        ring_slots, pos0, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void attention_f32(const float* q, const float* r, const float* table, const float* sinks,
                   const std::uint16_t* k_cache, const std::uint16_t* v_cache,
                   const float* gate, float* out, int tokens, int q_heads, int kv_heads,
                   int head_dim, int rel, int extent, int window, int ring_slots, int pos0,
                   bool sliding, float scale, hipStream_t stream, float* split_state,
                   int split_chunks) {
    if (tokens <= 0 || q_heads <= 0) return;
    // Split-KV decode (FlashDecoding++), same workspace layout as the ROT path.
    int chunks = 0;
    if (split_state != nullptr && split_chunks > 1 && tokens <= 8) {
        const int span_rows = sliding ? std::min(pos0 + tokens, window) : (pos0 + tokens);
        chunks = std::min(split_chunks, std::max(1, span_rows / 1024));
        if (chunks <= 1) chunks = 0;
    }
    if (chunks > 0) {
        const std::size_t entries =
            std::size_t(tokens) * std::size_t(q_heads) * std::size_t(chunks) * 8ull;
        float* state_m = split_state;
        float* state_l = state_m + entries;
        float* state_acc = state_l + entries;
        const unsigned pairs = static_cast<unsigned>(tokens * q_heads);
        const unsigned grid = pairs * static_cast<unsigned>(chunks);
        {
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "ink.attention_split", grid, 1, 1, 256, 1, 1, 0,
                std::uint64_t(tokens) * q_heads * head_dim * 8ull,
                std::uint64_t(tokens) * q_heads * head_dim * 4ull);
            attention_split_kernel<<<grid, 256, 0, stream>>>(
                q, r, table, k_cache, v_cache, tokens, q_heads, kv_heads, head_dim, rel,
                extent, window, ring_slots, pos0, sliding, scale, chunks, state_m, state_l,
                state_acc, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
            ROCMINFER_HIP_CHECK(hipGetLastError());
        }
        {
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "ink.attention_split_finalize", pairs, 1, 1, 32, 1, 1, 0,
                std::uint64_t(tokens) * q_heads * chunks * 8 * 130ull * 4ull,
                std::uint64_t(tokens) * q_heads * head_dim * 4ull);
            attention_split_finalize_kernel<<<pairs, 32, 0, stream>>>(
                state_m, state_l, state_acc, tokens, q_heads, chunks * 8, head_dim, sinks,
                gate, out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
            ROCMINFER_HIP_CHECK(hipGetLastError());
        }
        return;
    }
    const int warps = tokens * q_heads;
    const unsigned grid = static_cast<unsigned>((warps + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.attention", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * q_heads * head_dim * 8ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    attention_kernel<<<grid, 256, 0, stream>>>(
        q, r, table, sinks, k_cache, v_cache, gate, out, tokens, q_heads, kv_heads, head_dim,
        rel, extent, window, ring_slots, pos0, sliding, scale, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void route_f32(const float* logits, const float* bias, const float* gu_scale,
               const float* down_scale, int tokens, int experts, int top_k, float scale,
               std::int32_t* ids, float* weights, float* pair_scale, hipStream_t stream) {
    if (tokens <= 0) return;
    if (experts > 128 || top_k > 16)
        throw std::invalid_argument("inkling2::route_f32: unsupported expert geometry");
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.route", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * experts * 4ull, std::uint64_t(tokens) * top_k * 12ull);
    route_kernel<<<grid, 32, 0, stream>>>(logits, bias, gu_scale, down_scale, tokens, experts,
                                          top_k, scale, ids, weights, pair_scale, ts.slot,
                                          ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void situ_mul_f32(const float* gu, int pairs, int width, float pair_scale, float gate_cap,
                  float up_cap, float* out, hipStream_t stream) {
    if (pairs <= 0 || width <= 0) return;
    const std::int64_t total = std::int64_t(pairs) * width;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.situ", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
    situ_mul_kernel<<<blocks, 256, 0, stream>>>(gu, pairs, width, pair_scale, gate_cap,
                                                up_cap, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void softcap_f32(float* x, int n, float cap, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.softcap", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 8ull,
        std::uint64_t(n) * 4ull);
    softcap_kernel<<<blocks, 256, 0, stream>>>(x, n, cap, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

namespace {

__launch_bounds__(32) __global__ void nf_matmul_i8_kernel(
    const std::uint32_t* __restrict__ data, const std::uint32_t* __restrict__ table,
    const float* __restrict__ activation_scales, const std::int8_t* __restrict__ activation,
    int n_words, int n_groups, int n_rows, int n_cols, int tokens, int bits, int group,
    float* __restrict__ out, const std::int32_t* __restrict__ row_to_vocab,
    int output_stride, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int row = int(blockIdx.x);
    const int token = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    if (row >= n_rows || token >= tokens) return;

    const std::uint32_t* pair_table = table + (bits == 3 ? 0 : bits == 4 ? 64 : 320);
    const float norm = reinterpret_cast<const float*>(table)[1344 + bits - 3];
    const int row_block = row >> 5;
    const int row_lane = row & 31;
    const int pair_mask = (1 << (2 * bits)) - 1;
    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const std::size_t group_base =
            (std::size_t(row_block) * std::size_t(n_groups) + std::size_t(g)) *
            std::size_t(n_words) * 32u;
        const std::uint32_t* words = data + group_base;
        const float wscale = __half2float(reinterpret_cast<const __half*>(words)[row_lane]);
        const std::int8_t* x = activation + std::size_t(token) * std::size_t(n_cols) +
                               std::size_t(g) * std::size_t(group);
        int isum = 0;
        for (int pair = lane; pair < group / 2; pair += 32) {
            const int i = pair * 2;
            const int pos = i * bits;
            const int word = pos >> 5;
            const int shift = pos & 31;
            std::uint64_t code = words[16 + std::size_t(word) * 32u + row_lane];
            if (shift + 2 * bits > 32)
                code |= std::uint64_t(words[16 + std::size_t(word + 1) * 32u + row_lane])
                        << 32;
            const std::uint32_t pair_code =
                static_cast<std::uint32_t>((code >> shift) & std::uint64_t(pair_mask));
            const std::uint32_t packed = pair_table[pair_code];
            const int w0 = static_cast<std::int8_t>(packed & 0xffu);
            const int w1 = static_cast<std::int8_t>((packed >> 8) & 0xffu);
            isum += w0 * int(x[i]) + w1 * int(x[i + 1]);
        }
        const int isum_total = static_cast<int>(warp_sum_32(static_cast<float>(isum)));
        const std::size_t activation_group =
            std::size_t(g) * std::size_t(group) / 128u;
        acc += float(isum_total) * wscale *
               activation_scales[std::size_t(token) * std::size_t(n_cols / 128) +
                                 activation_group] * norm;
    }
    if (lane == 0) {
        if (row_to_vocab)
            out[std::size_t(token) * std::size_t(output_stride) +
                static_cast<std::size_t>(row_to_vocab[row])] = acc;
        else
            out[std::size_t(token) * std::size_t(n_rows) + std::size_t(row)] = acc;
    }
}

template <int KBits, int VBits>
void launch_kv_finalize_rot(const float* kconv, const float* vconv, int tokens, int kv_heads,
                            int head_dim, float qk_clip, float v_eps,
                            std::uint8_t* k_cache, std::uint8_t* v_cache, int ring_slots,
                            int pos0, hipStream_t stream) {
    const unsigned grid = static_cast<unsigned>(tokens * kv_heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.kv_finalize_rot", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * head_dim * 8ull,
        std::uint64_t(tokens) * kv_heads * head_dim * 9ull / 4ull);
    kv_finalize_rot_kernel<KBits, VBits><<<grid, 32, 0, stream>>>(
        kconv, vconv, tokens, kv_heads, head_dim, qk_clip, v_eps, k_cache, v_cache, ring_slots,
        pos0, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int KBits, int VBits>
void launch_attention_rot_split(const float* q, const float* r, const float* table,
                                const float* sinks, const std::uint8_t* k_cache,
                                const std::uint8_t* v_cache, const float* gate, float* out,
                                int tokens, int q_heads, int kv_heads, int head_dim, int rel,
                                int extent, int window, int ring_slots, int pos0, bool sliding,
                                float scale, float* split_state, int chunks,
                                hipStream_t stream) {
    const std::size_t entries =
        std::size_t(tokens) * std::size_t(q_heads) * std::size_t(chunks) * 8ull;
    float* state_m = split_state;
    float* state_l = state_m + entries;
    float* state_acc = state_l + entries;
    const unsigned pairs = static_cast<unsigned>(tokens * q_heads);
    const unsigned grid = pairs * static_cast<unsigned>(chunks);
    {
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "ink.attention_rot_split", grid, 1, 1, 256, 1, 1, 0,
            std::uint64_t(tokens) * q_heads * head_dim * 8ull,
            std::uint64_t(tokens) * q_heads * head_dim * 4ull);
        attention_rot_split_kernel<KBits, VBits><<<grid, 256, 0, stream>>>(
            q, r, table, k_cache, v_cache, tokens, q_heads, kv_heads, head_dim, rel, extent,
            window, ring_slots, pos0, sliding, scale, chunks, state_m, state_l, state_acc,
            ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    }
    {
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "ink.attention_rot_split_finalize", pairs, 1, 1, 32, 1, 1, 0,
            std::uint64_t(tokens) * q_heads * chunks * 8 * 130ull * 4ull,
            std::uint64_t(tokens) * q_heads * head_dim * 4ull);
        attention_rot_split_finalize_kernel<KBits, VBits><<<pairs, 32, 0, stream>>>(
            state_m, state_l, state_acc, tokens, q_heads, chunks * 8, sinks, gate, out, ts.slot,
            ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    }
}

template <int KBits, int VBits>
void launch_attention_rot(const float* q, const float* r, const float* table,
                          const float* sinks, const std::uint8_t* k_cache,
                          const std::uint8_t* v_cache, const float* gate, float* out,
                          int tokens, int q_heads, int kv_heads, int head_dim, int rel,
                          int extent, int window, int ring_slots, int pos0, bool sliding,
                          float scale, float* split_state, int chunks, hipStream_t stream) {
    if (split_state != nullptr && chunks > 1) {
        launch_attention_rot_split<KBits, VBits>(
            q, r, table, sinks, k_cache, v_cache, gate, out, tokens, q_heads, kv_heads,
            head_dim, rel, extent, window, ring_slots, pos0, sliding, scale, split_state,
            chunks, stream);
        return;
    }
    const int warps = tokens * q_heads;
    const unsigned grid = static_cast<unsigned>((warps + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.attention_rot", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * q_heads * head_dim * 8ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    attention_rot_kernel<KBits, VBits><<<grid, 256, 0, stream>>>(
        q, r, table, sinks, k_cache, v_cache, gate, out, tokens, q_heads, kv_heads, head_dim,
        rel, extent, window, ring_slots, pos0, sliding, scale, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

} // namespace

void nf_matmul_i8(const std::uint32_t* data, const std::uint32_t* table,
                  const float* activation_scales, const std::int8_t* activation,
                  int n_words, int n_groups, int n_rows, int n_cols, int tokens,
                  float* out, hipStream_t stream, const std::int32_t* row_to_vocab,
                  int output_stride) {
    if (tokens <= 0 || n_rows <= 0) return;
    if (data == nullptr || table == nullptr || activation_scales == nullptr ||
        activation == nullptr || out == nullptr)
        throw std::invalid_argument("inkling2::nf_matmul_i8: null argument");
    if (n_rows % 32 != 0 || n_cols <= 0 || n_cols % 128 != 0 || n_groups <= 0 ||
        n_cols % n_groups != 0)
        throw std::invalid_argument("inkling2::nf_matmul_i8: invalid matrix geometry");
    const int group = n_cols / n_groups;
    if ((group != 64 && group != 128) || n_words <= 16 || (n_words - 16) % group != 0)
        throw std::invalid_argument("inkling2::nf_matmul_i8: expected 64/128-column NF groups");
    const int bits = (n_words - 16) / group;
    if (bits < 3 || bits > 5)
        throw std::invalid_argument("inkling2::nf_matmul_i8: supports only 3/4/5-bit NF");
    if (row_to_vocab && output_stride <= 0)
        throw std::invalid_argument("inkling2::nf_matmul_i8: mapped output requires a positive stride");
    const dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(tokens), 1);
    const std::uint64_t in_bytes = std::uint64_t(tokens) * n_cols +
        std::uint64_t(tokens) * (n_cols / 128) * sizeof(float) +
        std::uint64_t(n_rows) * n_groups * n_words * sizeof(std::uint32_t);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.nf_matmul_i8", grid.x, grid.y, 1, 32, 1, 1, 0, in_bytes,
        std::uint64_t(tokens) * n_rows * sizeof(float));
    nf_matmul_i8_kernel<<<grid, 32, 0, stream>>>(
        data, table, activation_scales, activation, n_words, n_groups, n_rows, n_cols,
        tokens, bits, group, out, row_to_vocab, output_stride, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void nf_rotate_quant_f32(const float* x, const float* sign, const float* q,
                         int n_cols, int n_q, int tokens, float* scales,
                         std::int8_t* quantized, hipStream_t stream) {
    if (tokens <= 0) return;
    if (x == nullptr || sign == nullptr || q == nullptr || scales == nullptr ||
        quantized == nullptr)
        throw std::invalid_argument("inkling2::nf_rotate_quant_f32: null argument");
    if (n_cols == 2304 && n_q == 9) {
        launch_nf_rotate<2304, 9>(x, sign, q, tokens, scales, quantized, stream);
        return;
    }
    if (n_cols == 3072 && n_q == 3) {
        launch_nf_rotate<3072, 3>(x, sign, q, tokens, scales, quantized, stream);
        return;
    }
    throw std::invalid_argument("inkling2::nf_rotate_quant_f32: unsupported rotation geometry");
}

void nf_scatter_rows_f32(const float* src, const std::int32_t* row_to_vocab,
                         int tokens, int rows, int vocab, float* dst,
                         hipStream_t stream) {
    if (tokens <= 0 || rows <= 0) return;
    if (!src || !row_to_vocab || !dst || vocab <= 0)
        throw std::invalid_argument("inkling2::nf_scatter_rows_f32: invalid argument");
    const std::int64_t total = std::int64_t(tokens) * rows;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.nf_scatter_rows", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 4ull + std::uint64_t(rows) * 4ull,
        std::uint64_t(total) * 4ull);
    nf_scatter_rows_kernel<<<blocks, 256, 0, stream>>>(
        src, row_to_vocab, tokens, rows, vocab, dst, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void kv_finalize_rot(const float* kconv, const float* vconv, int tokens, int kv_heads,
                     int head_dim, float qk_clip, float v_eps, std::uint8_t* k_cache,
                     std::uint8_t* v_cache, int ring_slots, int pos0, int k_bits, int v_bits,
                     hipStream_t stream) {
    if (tokens <= 0) return;
    if (head_dim != 128)
        throw std::invalid_argument("inkling2::kv_finalize_rot: head_dim must be 128");
    const bool ok = (k_bits == 4 || k_bits == 8) && (v_bits == 4 || v_bits == 8);
    if (!ok)
        throw std::invalid_argument("inkling2::kv_finalize_rot: supports only 4/8-bit K and V");
    if (k_bits == 4 && v_bits == 4)
        launch_kv_finalize_rot<4, 4>(kconv, vconv, tokens, kv_heads, head_dim, qk_clip, v_eps,
                                     k_cache, v_cache, ring_slots, pos0, stream);
    else if (k_bits == 4 && v_bits == 8)
        launch_kv_finalize_rot<4, 8>(kconv, vconv, tokens, kv_heads, head_dim, qk_clip, v_eps,
                                     k_cache, v_cache, ring_slots, pos0, stream);
    else if (k_bits == 8 && v_bits == 4)
        launch_kv_finalize_rot<8, 4>(kconv, vconv, tokens, kv_heads, head_dim, qk_clip, v_eps,
                                     k_cache, v_cache, ring_slots, pos0, stream);
    else
        launch_kv_finalize_rot<8, 8>(kconv, vconv, tokens, kv_heads, head_dim, qk_clip, v_eps,
                                     k_cache, v_cache, ring_slots, pos0, stream);
}

void kv_prepare_kivi(float* k, float* v, int tokens, int kv_heads, int head_dim,
                     float qk_clip, float v_eps, hipStream_t stream) {
    if (tokens <= 0) return;
    if (head_dim != 128)
        throw std::invalid_argument("inkling2::kv_prepare_kivi: head_dim must be 128");
    const unsigned grid = static_cast<unsigned>(tokens * kv_heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.kv_prepare_kivi", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * head_dim * 8ull,
        std::uint64_t(tokens) * kv_heads * head_dim * 8ull);
    kv_prepare_kivi_kernel<<<grid, 32, 0, stream>>>(k, v, tokens, kv_heads, head_dim, qk_clip,
                                                   v_eps, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

// Split-KV decode (FlashDecoding++) is used when split_state is non-null, split_chunks > 1,
// tokens <= 8 and the causal span is at least 1024 rows: the span is cut into up to
// split_chunks ranges merged by a finalize kernel. The workspace holds
// tokens*q_heads*chunks*8 entries of 130 floats (m, l, acc[128]).
void attention_rot_f32(int k_bits, int v_bits, const float* q, const float* r,
                       const float* table, const float* sinks, const std::uint8_t* k_cache,
                       const std::uint8_t* v_cache, const float* gate, float* out, int tokens,
                       int q_heads, int kv_heads, int head_dim, int rel, int extent, int window,
                       int ring_slots, int pos0, bool sliding, float scale,
                       hipStream_t stream, float* split_state, int split_chunks) {
    if (tokens <= 0 || q_heads <= 0) return;
    if (head_dim != 128)
        throw std::invalid_argument("inkling2::attention_rot_f32: head_dim must be 128");
    const bool kivi = (k_bits == 130 && (v_bits == 131 || v_bits == 132));
    const bool ok = (k_bits == 4 || k_bits == 8) && (v_bits == 4 || v_bits == 8);
    if (!ok && !kivi)
        throw std::invalid_argument(
            "inkling2::attention_rot_f32: supports only 4/8-bit K and V (or kivi 130/131, "
            "130/132)");
    // Split-KV decode (FlashDecoding++): only for short token batches at long spans; the
    // workspace must hold tokens*heads*chunks*8 entries of 130 floats.
    int chunks = 0;
    if (split_state != nullptr && split_chunks > 1 && tokens <= 8) {
        const int span_rows = sliding ? std::min(pos0 + tokens, window) : (pos0 + tokens);
        chunks = std::min(split_chunks, std::max(1, span_rows / 1024));
        if (chunks <= 1) chunks = 0;
    }
    if (k_bits == 130 && v_bits == 132)
        launch_attention_rot<130, 132>(q, r, table, sinks, k_cache, v_cache, gate, out, tokens,
                                       q_heads, kv_heads, head_dim, rel, extent, window, ring_slots,
                                       pos0, sliding, scale, split_state, chunks, stream);
    else if (kivi)
        launch_attention_rot<130, 131>(q, r, table, sinks, k_cache, v_cache, gate, out, tokens,
                                       q_heads, kv_heads, head_dim, rel, extent, window, ring_slots,
                                       pos0, sliding, scale, split_state, chunks, stream);
    else if (k_bits == 4 && v_bits == 4)
        launch_attention_rot<4, 4>(q, r, table, sinks, k_cache, v_cache, gate, out, tokens,
                                   q_heads, kv_heads, head_dim, rel, extent, window, ring_slots,
                                   pos0, sliding, scale, split_state, chunks, stream);
    else if (k_bits == 4 && v_bits == 8)
        launch_attention_rot<4, 8>(q, r, table, sinks, k_cache, v_cache, gate, out, tokens,
                                   q_heads, kv_heads, head_dim, rel, extent, window, ring_slots,
                                   pos0, sliding, scale, split_state, chunks, stream);
    else if (k_bits == 8 && v_bits == 4)
        launch_attention_rot<8, 4>(q, r, table, sinks, k_cache, v_cache, gate, out, tokens,
                                   q_heads, kv_heads, head_dim, rel, extent, window, ring_slots,
                                   pos0, sliding, scale, split_state, chunks, stream);
    else
        launch_attention_rot<8, 8>(q, r, table, sinks, k_cache, v_cache, gate, out, tokens,
                                   q_heads, kv_heads, head_dim, rel, extent, window, ring_slots,
                                   pos0, sliding, scale, split_state, chunks, stream);
}

void ds_mix_f32(const DSparkMixArgs& a, hipStream_t stream) {
    if (a.tokens <= 0 || a.hidden <= 0) return;
    if (a.tap_count < 1 || a.tap_count > 8 || a.context_count < 0 || a.context_count > 7)
        throw std::invalid_argument("inkling2::ds_mix_f32: invalid tap/mix count");
    const unsigned grid = static_cast<unsigned>(a.tokens);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.ds_mix", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(a.tokens) * a.tap_count * a.hidden * 4ull,
        std::uint64_t(a.tokens) * (a.context_count + 1) * a.hidden * 4ull);
    ds_mix_kernel<<<grid, 256, 0, stream>>>(a, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void ds_rotate_q_f32(float* q, const float* norm, int rows, int heads, int head_dim, int pos0,
                     float eps, float theta, hipStream_t stream) {
    if (rows <= 0 || heads <= 0) return;
    if (head_dim != 128)
        throw std::invalid_argument("inkling2::ds_rotate_q_f32: head_dim must be 128");
    const unsigned grid = static_cast<unsigned>(rows * heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.ds_rotate_q", grid, 1, 1, 128, 1, 1, 0,
        std::uint64_t(rows) * heads * head_dim * 4ull,
        std::uint64_t(rows) * heads * head_dim * 4ull);
    ds_rotate_q_kernel<<<grid, 128, 0, stream>>>(q, norm, rows, heads, head_dim, pos0, eps,
                                                 theta, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void ds_store_kv_f32(const float* kv, const float* key_norm, int rows, int kv_heads,
                     int head_dim, int stride, int pos0, float eps, float theta, int begin,
                     int end, std::uint16_t* k_cache, std::uint16_t* v_cache, int slots,
                     int ring, hipStream_t stream) {
    if (rows <= 0 || kv_heads <= 0 || begin >= end) return;
    if (head_dim != 128)
        throw std::invalid_argument("inkling2::ds_store_kv_f32: head_dim must be 128");
    const unsigned grid = static_cast<unsigned>(rows * kv_heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.ds_store_kv", grid, 1, 1, 128, 1, 1, 0,
        std::uint64_t(end - begin) * kv_heads * head_dim * 4ull,
        std::uint64_t(end - begin) * 2ull * kv_heads * head_dim * 2ull);
    ds_store_kv_kernel<<<grid, 128, 0, stream>>>(kv, key_norm, rows, kv_heads, head_dim, stride,
                                                 pos0, eps, theta, begin, end, k_cache, v_cache,
                                                 slots, ring, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void ds_joint_input_f32(const float* state, const std::uint16_t* embed, const std::int32_t* prev,
                        const float* hidden, const float* ctx, int rank, int hidden_size,
                        float* out, hipStream_t stream) {
    const int k = 2 * rank + 2 * hidden_size;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.ds_joint_input", 1, 1, 1, 256, 1, 1, 0,
        std::uint64_t(rank * 2 + hidden_size * 2) * 4ull, std::uint64_t(k) * 4ull);
    ds_joint_input_kernel<<<1, 256, 0, stream>>>(state, embed, prev, hidden, ctx, rank,
                                                 hidden_size, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void ds_joint_f32(const float* x, const void* weight, int weight_type, const float* bias,
                  int rows, int k, float* joint, hipStream_t stream) {
    if (rows <= 0 || k <= 0) return;
    if (weight_type != 0 && weight_type != 30)
        throw std::invalid_argument("inkling2::ds_joint_f32: weight must be F32 or BF16");
    const unsigned grid = static_cast<unsigned>(rows);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.ds_joint", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(rows) * k * (weight_type == 30 ? 2ull : 4ull),
        std::uint64_t(rows) * 4ull);
    ds_joint_kernel<<<grid, 256, 0, stream>>>(x, weight, weight_type, bias, rows, k, joint,
                                              ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void ds_markov_step_f32(const float* joint, float* state, const std::uint16_t* markov_out,
                        const float* out_bias, const std::int32_t* candidate_ids,
                        const float* candidate_values, std::int32_t* prev,
                        std::int32_t* draft, int rank, int candidates, float cap,
                        hipStream_t stream) {
    if (rank <= 0 || rank > 256 || candidates <= 0) return;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.ds_markov", 1, 1, 1, 256, 1, 1, 0,
        std::uint64_t(candidates) * (std::uint64_t(rank) * 2ull + 12ull),
        std::uint64_t(rank) * 8ull);
    ds_markov_step_kernel<<<1, 256, 0, stream>>>(joint, state, markov_out, out_bias,
                                                 candidate_ids, candidate_values, prev, draft,
                                                 rank, candidates, cap, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void ds_candidates_f32(const float* base, int rows, int vocab, int count, std::int32_t* ids,
                       float* values, hipStream_t stream) {
    if (rows <= 0 || vocab <= 0 || count <= 0) return;
    if (count > vocab) throw std::invalid_argument("inkling2::ds_candidates_f32: count > vocab");
    const unsigned grid = static_cast<unsigned>(rows);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.ds_candidates", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(rows) * vocab * 8ull, std::uint64_t(rows) * count * 8ull);
    ds_candidates_kernel<<<grid, 256, 0, stream>>>(base, rows, vocab, count, ids, values, ts.slot,
                                                   ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void ds_attention_f32(const float* q, const std::uint16_t* k_cache,
                      const std::uint16_t* v_cache, float* out, float* partial, int max_splits,
                      int rows, int q_heads, int kv_heads, int head_dim, int slots, int ring,
                      int pos0, int window, float scale, hipStream_t stream) {
    if (rows <= 0 || q_heads <= 0 || kv_heads <= 0) return;
    if (head_dim != 128 || partial == nullptr || max_splits < 1)
        throw std::invalid_argument("inkling2::ds_attention_f32: invalid geometry/workspace");
    if (q_heads % kv_heads != 0 || q_heads / kv_heads > 4)
        throw std::invalid_argument("inkling2::ds_attention_f32: unsupported GQA group");
    const int hi = pos0 + rows - 1;
    const int lo = window > 0 ? (hi - window + 1 > 0 ? hi - window + 1 : 0) : 0;
    const int keys = hi + 1 - lo;
    const int splits = std::min(max_splits, std::max(1, (keys + 1023) / 1024));
    const int chunk = (keys + splits - 1) / splits;
    const unsigned grid = static_cast<unsigned>(rows * kv_heads * splits);
    const auto* kc = reinterpret_cast<const __half*>(k_cache);
    const auto* vc = reinterpret_cast<const __half*>(v_cache);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "ink.ds_attn_split", grid, 1, 1, 128, 1, 1, 0,
        std::uint64_t(rows) * keys * (q_heads / kv_heads) * head_dim * 4ull,
        std::uint64_t(rows) * q_heads * splits * (head_dim + 2) * 4ull);
    ds_attn_split_kernel<<<grid, 128, 0, stream>>>(q, kc, vc, partial, rows, q_heads, kv_heads,
                                                   head_dim, slots, ring, pos0, window, scale,
                                                   splits, chunk, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
    const unsigned cgrid = static_cast<unsigned>(rows * q_heads);
    auto ts2 = ::rocminfer::detail::trace_begin_kernel(
        "ink.ds_attn_combine", cgrid, 1, 1, 128, 1, 1, 0,
        std::uint64_t(rows) * q_heads * splits * (head_dim + 2) * 4ull,
        std::uint64_t(rows) * q_heads * head_dim * 4ull);
    ds_attn_combine_kernel<<<cgrid, 128, 0, stream>>>(partial, out, rows, q_heads, head_dim,
                                                      splits, ts2.slot, ts2.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

} // namespace rocminfer::ops::inkling2
