// Hy4-Flash native RDNA2 kernels.
#include "engine/ops/hy4_kernels.h"
#include "engine/ops/device_math.cuh"
#include "engine/ops/ggml_quant.cuh"
#include "engine/core/hip_check.h"
#include "engine/core/trace_device.cuh"
#include "engine/core/trace_slot.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace rocminfer::engine::ops::hy4 {
namespace {
using namespace dev;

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
    total = warp_sums[0];
    __syncthreads();
    return total;
}

__launch_bounds__(256) __global__ void expand_streams_kernel(
    float* __restrict__ h, const float* __restrict__ x, int tokens, int streams, int hidden,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * streams * hidden;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int d = int(i % hidden);
        const std::int64_t ts = i / hidden;
        const int t = int(ts / streams);
        h[i] = x[std::uint64_t(t) * hidden + d];
    }
}

__launch_bounds__(256) __global__ void ihc_gates_kernel(
    const float* __restrict__ mixes, const float* __restrict__ scale,
    const float* __restrict__ base, int tokens, int streams, float hc_eps, float hc_mag,
    float* __restrict__ pre, float* __restrict__ post, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * streams;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int s = int(i % streams);
        const int t = int(i / streams);
        const float* row = mixes + std::uint64_t(t) * (2 * streams);
        pre[i] = sigmoid_f32(row[s] * scale[0] + base[s]) + hc_eps;
        post[i] = hc_mag * sigmoid_f32(row[streams + s] * scale[1] + base[streams + s]) + hc_eps;
    }
}

__launch_bounds__(256) __global__ void ihc_collapse_norm_kernel(
    const float* __restrict__ h, const float* __restrict__ pre,
    const float* __restrict__ weight, int tokens, int streams, int hidden, float eps,
    int normalize, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const int tid = int(threadIdx.x);
    const float* ht = h + std::uint64_t(t) * streams * hidden;
    const float* pt = pre + std::uint64_t(t) * streams;
    float* ot = out + std::uint64_t(t) * hidden;
    float ss = 0.0f;
    for (int d = tid; d < hidden; d += 256) {
        float v = 0.0f;
        for (int s = 0; s < streams; ++s) v = fmaf(pt[s], ht[std::uint64_t(s) * hidden + d], v);
        ot[d] = v;
        ss = fmaf(v, v, ss);
    }
    if (!normalize) return;
    ss = block_sum(ss, warp_sums);
    const float inv = rsqrtf(ss / float(hidden) + eps);
    for (int d = tid; d < hidden; d += 256) ot[d] = ot[d] * inv * weight[d];
}

__launch_bounds__(256) __global__ void ihc_post_kernel(
    float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ post,
    int tokens, int streams, int hidden, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * streams * hidden;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int d = int(i % hidden);
        const std::int64_t ts = i / hidden;
        const int s = int(ts % streams);
        const int t = int(ts / streams);
        h[i] += post[std::uint64_t(t) * streams + s] * y[std::uint64_t(t) * hidden + d];
    }
}

__launch_bounds__(256) __global__ void transpose_heads_kernel(
    const float* __restrict__ in, float* __restrict__ out, int tokens, int heads,
    int in_head_stride, int offset, int width, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * heads * width;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int w = int(i % width);
        const std::int64_t th = i / width;
        const int h = int(th % heads);
        const int t = int(th / heads);
        out[(std::uint64_t(h) * tokens + t) * width + w] =
            in[(std::uint64_t(t) * heads + h) * in_head_stride + offset + w];
    }
}

__launch_bounds__(256) __global__ void copy_head_tail_kernel(
    const float* __restrict__ src, float* __restrict__ dst, int tokens, int heads,
    int src_stride, int dst_stride, int tail_dim, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * heads * tail_dim;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int d = int(i % tail_dim);
        const std::int64_t th = i / tail_dim;
        const int h = int(th % heads);
        const int t = int(th / heads);
        dst[(std::uint64_t(t) * heads + h) * dst_stride + (dst_stride - tail_dim) + d] =
            src[(std::uint64_t(t) * heads + h) * src_stride + (src_stride - tail_dim) + d];
    }
}

__launch_bounds__(256) __global__ void kv_store_bf16_f32_kernel(
    std::uint16_t* __restrict__ cache, const float* __restrict__ kv, int tokens, int pos0,
    int cache_rows, int width, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * width;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int d = int(i % width);
        const int t = int(i / width);
        int pos = pos0 + t;
        if (cache_rows > 0) pos %= cache_rows;
        cache[std::uint64_t(pos) * width + d] = f32_to_bf16_rne(kv[i]);
    }
}

__launch_bounds__(32) __global__ void mla_attention_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ cache, int tokens,
    int pos0, int heads, int qk_dim, int v_dim, const float* __restrict__ sinks,
    float score_scale, int window, int cache_rows, const std::int32_t* __restrict__ picks,
    int n_picks, int kpool, int select_tail, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxQK = 640;
    constexpr int kMaxV = 640;
    const int block = int(blockIdx.x);
    const int t = block / heads;
    const int head = block % heads;
    if (t >= tokens || qk_dim > kMaxQK || v_dim > kMaxV) return;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int dr = (qk_dim + 31) / 32;
    const int vr = (v_dim + 31) / 32;
    const float* qrow = q + (std::uint64_t(t) * heads + head) * qk_dim;
    float qreg[kMaxQK / 32];
#pragma unroll
    for (int r = 0; r < kMaxQK / 32; ++r) {
        const int d = lane + 32 * r;
        qreg[r] = (r < dr && d < qk_dim) ? qrow[d] : 0.0f;
    }
    float acc[kMaxV / 32];
#pragma unroll
    for (int r = 0; r < kMaxV / 32; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

#define HY4_MLA_VISIT(POS)                                                                    \
    do {                                                                                      \
        const int _s = (POS);                                                                 \
        const int _row = (cache_rows > 0) ? (_s % cache_rows) : _s;                           \
        const std::uint16_t* _kr = cache + std::uint64_t(_row) * qk_dim;                      \
        float _dot = 0.0f;                                                                    \
        for (int _r = 0; _r < dr; ++_r) {                                                     \
            const int _d = lane + 32 * _r;                                                    \
            if (_d < qk_dim) _dot = fmaf(qreg[_r], bf16_to_f32(_kr[_d]), _dot);               \
        }                                                                                     \
        _dot = warp_sum_32(_dot) * score_scale;                                               \
        if (m == -INFINITY) {                                                                 \
            m = _dot;                                                                         \
            l = 1.0f;                                                                         \
            for (int _r = 0; _r < vr; ++_r) {                                                 \
                const int _d = lane + 32 * _r;                                                \
                acc[_r] = (_d < v_dim) ? bf16_to_f32(_kr[_d]) : 0.0f;                         \
            }                                                                                 \
        } else if (_dot > m) {                                                                \
            const float _alpha = expf(m - _dot);                                              \
            l = l * _alpha + 1.0f;                                                            \
            for (int _r = 0; _r < vr; ++_r) {                                                 \
                const int _d = lane + 32 * _r;                                                \
                acc[_r] = acc[_r] * _alpha +                                                 \
                          ((_d < v_dim) ? bf16_to_f32(_kr[_d]) : 0.0f);                       \
            }                                                                                 \
            m = _dot;                                                                         \
        } else {                                                                              \
            const float _w = expf(_dot - m);                                                  \
            l += _w;                                                                          \
            for (int _r = 0; _r < vr; ++_r) {                                                 \
                const int _d = lane + 32 * _r;                                                \
                if (_d < v_dim) acc[_r] = fmaf(_w, bf16_to_f32(_kr[_d]), acc[_r]);            \
            }                                                                                 \
        }                                                                                     \
    } while (0)

    if (picks == nullptr) {
        const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
        for (int s = s_begin; s <= qpos; ++s) {
            HY4_MLA_VISIT(s);
        }
    } else if (n_picks > 0) {
        const int grp = qpos / kpool;
        if (grp <= n_picks) {
            for (int s = 0; s <= qpos; ++s) {
                HY4_MLA_VISIT(s);
            }
        } else {
            const std::int32_t* pt = picks + std::uint64_t(t) * n_picks;
            for (int j = 0; j < n_picks; ++j) {
                const int blk = pt[j];
                if (blk < 0 || blk >= grp) continue;
                for (int kk = 0; kk < kpool; ++kk) {
                    HY4_MLA_VISIT(blk * kpool + kk);
                }
            }
            if (select_tail) {
                for (int s = grp * kpool; s <= qpos; ++s) {
                    HY4_MLA_VISIT(s);
                }
            }
        }
    }
#undef HY4_MLA_VISIT

    if (sinks != nullptr) {
        const float sink = sinks[head];
        if (m == -INFINITY) {
            l = 1.0f;
        } else if (sink > m) {
            const float alpha = expf(m - sink);
            l = l * alpha + 1.0f;
            for (int r = 0; r < vr; ++r) acc[r] *= alpha;
            m = sink;
        } else {
            l += expf(sink - m);
        }
    } else if (m == -INFINITY) {
        l = 1.0f;
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    float* orow = out + (std::uint64_t(t) * heads + head) * v_dim;
    for (int r = 0; r < vr; ++r) {
        const int d = lane + 32 * r;
        if (d < v_dim) orow[d] = acc[r] * inv;
    }
}

__launch_bounds__(32) __global__ void mla_attention_staged_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ stage_cache,
    const std::int32_t* __restrict__ stage_picks, int tokens, int pos0, int heads,
    int qk_dim, int v_dim, const float* __restrict__ sinks, float score_scale, int n_picks,
    int kpool, int select_tail, int tail_start, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxQK = 640;
    constexpr int kMaxV = 640;
    const int block = int(blockIdx.x);
    const int t = block / heads;
    const int head = block % heads;
    if (t >= tokens || qk_dim > kMaxQK || v_dim > kMaxV) return;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int dr = (qk_dim + 31) / 32;
    const int vr = (v_dim + 31) / 32;
    const float* qrow = q + (std::uint64_t(t) * heads + head) * qk_dim;
    float qreg[kMaxQK / 32];
#pragma unroll
    for (int r = 0; r < kMaxQK / 32; ++r) {
        const int d = lane + 32 * r;
        qreg[r] = (r < dr && d < qk_dim) ? qrow[d] : 0.0f;
    }
    float acc[kMaxV / 32];
#pragma unroll
    for (int r = 0; r < kMaxV / 32; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

#define HY4_STAGED_VISIT(ROW)                                                                  \
    do {                                                                                      \
        const int _row = (ROW);                                                                \
        const std::uint16_t* _kr = stage_cache + std::uint64_t(_row) * qk_dim;                \
        float _dot = 0.0f;                                                                    \
        for (int _r = 0; _r < dr; ++_r) {                                                     \
            const int _d = lane + 32 * _r;                                                    \
            if (_d < qk_dim) _dot = fmaf(qreg[_r], bf16_to_f32(_kr[_d]), _dot);               \
        }                                                                                     \
        _dot = warp_sum_32(_dot) * score_scale;                                               \
        if (m == -INFINITY) {                                                                 \
            m = _dot;                                                                         \
            l = 1.0f;                                                                         \
            for (int _r = 0; _r < vr; ++_r) {                                                 \
                const int _d = lane + 32 * _r;                                                \
                acc[_r] = (_d < v_dim) ? bf16_to_f32(_kr[_d]) : 0.0f;                         \
            }                                                                                 \
        } else if (_dot > m) {                                                                \
            const float _alpha = expf(m - _dot);                                              \
            l = l * _alpha + 1.0f;                                                            \
            for (int _r = 0; _r < vr; ++_r) {                                                 \
                const int _d = lane + 32 * _r;                                                \
                acc[_r] = acc[_r] * _alpha +                                                 \
                          ((_d < v_dim) ? bf16_to_f32(_kr[_d]) : 0.0f);                       \
            }                                                                                 \
            m = _dot;                                                                         \
        } else {                                                                              \
            const float _w = expf(_dot - m);                                                  \
            l += _w;                                                                          \
            for (int _r = 0; _r < vr; ++_r) {                                                 \
                const int _d = lane + 32 * _r;                                                \
                if (_d < v_dim) acc[_r] = fmaf(_w, bf16_to_f32(_kr[_d]), acc[_r]);            \
            }                                                                                 \
        }                                                                                     \
    } while (0)

    const int grp = qpos / kpool;
    if (grp <= n_picks) {
        for (int s = 0; s <= qpos; ++s) {
            HY4_STAGED_VISIT(s);
        }
    } else {
        const std::int32_t* pt = stage_picks + std::uint64_t(t) * n_picks;
        for (int j = 0; j < n_picks; ++j) {
            const int base = pt[j];
            if (base < 0) continue;
            for (int kk = 0; kk < kpool; ++kk) {
                HY4_STAGED_VISIT(base + kk);
            }
        }
        if (select_tail) {
            const int tail_base = tail_start + t * kpool;
            const int tail_len = qpos - grp * kpool + 1;
            for (int j = 0; j < tail_len; ++j) {
                HY4_STAGED_VISIT(tail_base + j);
            }
        }
    }
#undef HY4_STAGED_VISIT

    if (sinks != nullptr) {
        const float sink = sinks[head];
        if (m == -INFINITY) {
            l = 1.0f;
        } else if (sink > m) {
            const float alpha = expf(m - sink);
            l = l * alpha + 1.0f;
            for (int r = 0; r < vr; ++r) acc[r] *= alpha;
            m = sink;
        } else {
            l += expf(sink - m);
        }
    } else if (m == -INFINITY) {
        l = 1.0f;
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    float* orow = out + (std::uint64_t(t) * heads + head) * v_dim;
    for (int r = 0; r < vr; ++r) {
        const int d = lane + 32 * r;
        if (d < v_dim) orow[d] = acc[r] * inv;
    }
}

__launch_bounds__(256) __global__ void indexer_pool_kernel(
    const float* __restrict__ iv, const float* __restrict__ ig,
    const float* __restrict__ tail_iv, const float* __restrict__ tail_ig,
    const float* __restrict__ ape, const float* __restrict__ comp_norm,
    const float* __restrict__ inv_freq, float* __restrict__ pooled_cache, int pos0, int tokens,
    int kpool, int idx_dim, int rope_dim, int b_first, int n_blocks, float eps,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    __shared__ float raw[512];
    const int blk = b_first + int(blockIdx.x);
    if (blk >= n_blocks + b_first) return;
    if (idx_dim > 512) return;
    const int tid = int(threadIdx.x);
    const int base_pos = blk * kpool;
    for (int d = tid; d < idx_dim; d += 256) {
        float mx = -INFINITY;
        for (int j = 0; j < kpool; ++j) {
            const int p = base_pos + j;
            const float g = ((p >= pos0)
                                 ? ig[std::uint64_t(p - pos0) * idx_dim + d]
                                 : tail_ig[std::uint64_t(p % kpool) * idx_dim + d]) +
                            ape[std::uint64_t(j) * idx_dim + d];
            if (g > mx) mx = g;
        }
        float sum = 0.0f;
        float acc = 0.0f;
        for (int j = 0; j < kpool; ++j) {
            const int p = base_pos + j;
            const float g = ((p >= pos0)
                                 ? ig[std::uint64_t(p - pos0) * idx_dim + d]
                                 : tail_ig[std::uint64_t(p % kpool) * idx_dim + d]) +
                            ape[std::uint64_t(j) * idx_dim + d];
            const float e = expf(g - mx);
            const float v = (p >= pos0)
                                ? iv[std::uint64_t(p - pos0) * idx_dim + d]
                                : tail_iv[std::uint64_t(p % kpool) * idx_dim + d];
            sum += e;
            acc = fmaf(e, v, acc);
        }
        raw[d] = acc / sum;
    }
    __syncthreads();
    float ss = 0.0f;
    for (int d = tid; d < idx_dim; d += 256) ss = fmaf(raw[d], raw[d], ss);
    ss = block_sum(ss, warp_sums);
    const float inv = rsqrtf(ss / float(idx_dim) + eps);
    for (int d = tid; d < idx_dim; d += 256) raw[d] = raw[d] * inv * comp_norm[d];
    __syncthreads();
    float* out = pooled_cache + std::uint64_t(blk) * idx_dim;
    const int rope_start = idx_dim - rope_dim;
    for (int d = tid; d < idx_dim; d += 256) {
        if (rope_dim > 0 && d >= rope_start && ((d - rope_start) & 1) == 0) {
            const int p = (d - rope_start) >> 1;
            const float angle = float(base_pos) * inv_freq[p];
            const float c = cosf(angle);
            const float s = sinf(angle);
            const float a = raw[d];
            const float b = raw[d + 1];
            out[d] = a * c - b * s;
            out[d + 1] = a * s + b * c;
        } else if (!(rope_dim > 0 && d >= rope_start)) {
            out[d] = raw[d];
        }
    }
}

__launch_bounds__(256) __global__ void indexer_tail_write_kernel(
    const float* __restrict__ iv, const float* __restrict__ ig, float* __restrict__ tail_iv,
    float* __restrict__ tail_ig, int pos0, int tokens, int kpool, int idx_dim,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(kpool) * idx_dim;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int d = int(i % idx_dim);
        const int slot = int(i / idx_dim);
        // Each slot is written at most once, with the latest token in this chunk that maps
        // to it; this avoids a write-order race when a chunk spans multiple kpool periods.
        for (int t = tokens - 1; t >= 0; --t) {
            if ((pos0 + t) % kpool != slot) continue;
            const std::int64_t src = std::int64_t(t) * idx_dim + d;
            tail_iv[std::uint64_t(slot) * idx_dim + d] = iv[src];
            tail_ig[std::uint64_t(slot) * idx_dim + d] = ig[src];
            break;
        }
    }
}

__launch_bounds__(256) __global__ void indexer_scores_kernel(
    const float* __restrict__ iq, const float* __restrict__ iweights,
    const float* __restrict__ pooled_cache, float* __restrict__ scores, int tokens, int pos0,
    int kpool, int idx_heads, int idx_dim, int max_blocks, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int t = int(blockIdx.x);
    if (t >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = int(blockIdx.y) * 8 + warp;
    const int grp = (pos0 + t) / kpool;
    if (g >= grp) return;
    const float* pooled = pooled_cache + std::uint64_t(g) * idx_dim;
    const float* iq_t = iq + std::uint64_t(t) * idx_heads * idx_dim;
    const float* iw = iweights + std::uint64_t(t) * idx_heads;
    // Load the pooled row once per warp/lane into registers and reuse it across all indexer
    // heads (the previous loop reread the row once per head; up to 16x extra bandwidth).
    constexpr int kMaxDR = 16; // idx_dim <= 512
    float pbuf[kMaxDR];
    int nd = 0;
    for (int d = lane; d < idx_dim; d += 32) pbuf[nd++] = pooled[d];
    float score = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float* qh = iq_t + std::uint64_t(h) * idx_dim;
        float dot = 0.0f;
        for (int r = 0; r < nd; ++r)
            dot = fmaf(qh[lane + 32 * r], pbuf[r], dot);
        dot = warp_sum_32(dot);
        if (dot > 0.0f) score = fmaf(dot, iw[h], score);
    }
    if (lane == 0) scores[std::uint64_t(t) * max_blocks + g] = score;
}

__device__ __forceinline__ unsigned hy4_float_key(float x) {
    const unsigned u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__launch_bounds__(256) __global__ void indexer_select_kernel(
    const float* __restrict__ scores, std::int32_t* __restrict__ picks, int tokens, int pos0,
    int kpool, int max_blocks, int n_picks, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int t = int(blockIdx.x);
    if (t >= tokens || n_picks <= 0) return;
    const int grp = (pos0 + t) / kpool;
    if (grp <= n_picks) return;
    const int tid = int(threadIdx.x);
    const float* sc = scores + std::uint64_t(t) * max_blocks;
    __shared__ unsigned hist[256];
    __shared__ int s_chosen;
    __shared__ int s_rem;
    __shared__ int s_gt[256];
    __shared__ int s_eq[256];
    __shared__ int s_total_gt;
    unsigned prefix = 0;
    int remaining = n_picks;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        hist[tid] = 0u;
        __syncthreads();
        const unsigned mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int i = tid; i < grp; i += 256) {
            const unsigned key = hy4_float_key(sc[i]);
            if ((key & mask) == (prefix & mask)) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int rem = remaining;
            int chosen = 0;
            for (int k = 255; k >= 0; --k) {
                if (rem > int(hist[k])) {
                    rem -= int(hist[k]);
                } else {
                    chosen = k;
                    break;
                }
            }
            s_chosen = chosen;
            s_rem = rem;
        }
        __syncthreads();
        prefix |= unsigned(s_chosen) << shift;
        remaining = s_rem;
    }
    const unsigned threshold = prefix;
    const int take_ties = remaining;
    const int per = (grp + 255) / 256;
    const int s0 = tid * per;
    const int s1 = std::min(grp, s0 + per);
    int gt = 0;
    int eq = 0;
    for (int i = s0; i < s1; ++i) {
        const unsigned key = hy4_float_key(sc[i]);
        if (key > threshold) ++gt;
        else if (key == threshold) ++eq;
    }
    s_gt[tid] = gt;
    s_eq[tid] = eq;
    __syncthreads();
    if (tid == 0) {
        int pg = 0;
        int pe = 0;
        for (int i = 0; i < 256; ++i) {
            const int g = s_gt[i];
            const int e = s_eq[i];
            s_gt[i] = pg;
            s_eq[i] = pe;
            pg += g;
            pe += e;
        }
        s_total_gt = pg;
    }
    __syncthreads();
    int wg = s_gt[tid];
    int we = s_eq[tid];
    const int total_gt = s_total_gt;
    std::int32_t* dst = picks + std::uint64_t(t) * n_picks;
    for (int i = s0; i < s1; ++i) {
        const unsigned key = hy4_float_key(sc[i]);
        if (key > threshold) {
            if (wg < n_picks) dst[wg] = i;
            ++wg;
        } else if (key == threshold) {
            if (we < take_ties && total_gt + we < n_picks) dst[total_gt + we] = i;
            ++we;
        }
    }
}

__launch_bounds__(32) __global__ void engram_lookup_norm_kernel(
    const float* __restrict__ rows, const float* __restrict__ lookup_norm,
    const float* __restrict__ valid, int tokens, int cols, int head_dim, float eps,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int t = block / cols;
    const int c = block % cols;
    if (t >= tokens || c >= cols) return;
    const int lane = int(threadIdx.x) & 31;
    const float* src = rows + (std::uint64_t(t) * cols + c) * head_dim;
    const float* w = lookup_norm + std::uint64_t(c) * head_dim;
    float* dst = out + (std::uint64_t(t) * cols + c) * head_dim;
    float ss = 0.0f;
    for (int d = lane; d < head_dim; d += 32) ss = fmaf(src[d], src[d], ss);
    ss = warp_sum_32(ss);
    const float inv = rsqrtf(ss / float(head_dim) + eps);
    const float v = valid[std::uint64_t(t) * cols + c];
    for (int d = lane; d < head_dim; d += 32) dst[d] = src[d] * inv * w[d] * v;
}

__launch_bounds__(256) __global__ void engram_apply_kernel(
    float* __restrict__ h, const float* __restrict__ kv, const float* __restrict__ gate_w,
    const float* __restrict__ pre_gamma, const float* __restrict__ hc_scale,
    const float* __restrict__ valid, int tokens, int streams, int hidden, int cols, float eps,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxS = 8;
    __shared__ float warp_sums[8];
    __shared__ float xinv[kMaxS];
    __shared__ float kinv[kMaxS];
    __shared__ float gate_s[kMaxS];
    __shared__ float vinv;
    __shared__ int any_valid;
    const int t = int(blockIdx.x);
    if (t >= tokens || streams > kMaxS) return;
    const int tid = int(threadIdx.x);
    float* ht = h + std::uint64_t(t) * streams * hidden;
    const float* kvt = kv + std::uint64_t(t) * (streams + 1) * hidden;
    for (int s = 0; s < streams; ++s) {
        float sx = 0.0f;
        float sk = 0.0f;
        for (int d = tid; d < hidden; d += 256) {
            const float xv = ht[std::uint64_t(s) * hidden + d];
            const float kvv = kvt[std::uint64_t(s) * hidden + d];
            sx = fmaf(xv, xv, sx);
            sk = fmaf(kvv, kvv, sk);
        }
        sx = block_sum(sx, warp_sums);
        sk = block_sum(sk, warp_sums);
        if (tid == 0) {
            xinv[s] = rsqrtf(sx / float(hidden) + eps);
            kinv[s] = rsqrtf(sk / float(hidden) + eps);
        }
    }
    {
        const float* vrow = kvt + std::uint64_t(streams) * hidden;
        float sv = 0.0f;
        for (int d = tid; d < hidden; d += 256) sv = fmaf(vrow[d], vrow[d], sv);
        sv = block_sum(sv, warp_sums);
        if (tid == 0) vinv = rsqrtf(sv / float(hidden) + eps);
        if (tid == 0) {
            int av = 0;
            for (int c = 0; c < cols; ++c)
                if (valid[std::uint64_t(t) * cols + c] > 0.0f) av = 1;
            any_valid = av;
        }
    }
    __syncthreads();
    const float inv_h = 1.0f / sqrtf(float(hidden));
    for (int s = 0; s < streams; ++s) {
        float dot = 0.0f;
        for (int d = tid; d < hidden; d += 256) {
            const float xr = ht[std::uint64_t(s) * hidden + d] * xinv[s];
            const float kr = kvt[std::uint64_t(s) * hidden + d] * kinv[s];
            dot = fmaf(xr * kr, gate_w[std::uint64_t(s) * hidden + d], dot);
        }
        dot = block_sum(dot, warp_sums) * inv_h;
        if (tid == 0) {
            const float sign = dot < 0.0f ? -1.0f : 1.0f;
            const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            gate_s[s] = sigmoid_f32(sign * mag);
        }
    }
    __syncthreads();
    if (!any_valid) return;
    const float* vrow = kvt + std::uint64_t(streams) * hidden;
    for (int s = 0; s < streams; ++s) {
        const float gs = gate_s[s];
        for (int d = tid; d < hidden; d += 256) {
            const float signal = vrow[d] * vinv * pre_gamma[d];
            const float delta =
                signal * (gs + hc_scale[std::uint64_t(s) * hidden + d]);
            ht[std::uint64_t(s) * hidden + d] += delta;
        }
    }
}

__launch_bounds__(256) __global__ void swiglu_clamped_kernel(
    const float* __restrict__ gate, const float* __restrict__ up, std::int64_t n, float limit,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = n;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const float g = fminf(gate[i], limit);
        const float u = fminf(fmaxf(up[i], -limit), limit);
        out[i] = (g * sigmoid_f32(g)) * u;
    }
}

template <std::uint32_t Type>
__launch_bounds__(256) __global__ void mla_v_batched_kernel(
    const std::uint8_t* __restrict__ wv_b, int tokens, int heads, int v_dim, int kv_rank,
    const float* __restrict__ latent, int out_stride, float* __restrict__ out) {
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int row = int(blockIdx.x) * 8 + warp;
    if (row >= heads * v_dim) return;
    const int head = row / v_dim;
    const int vo = row - head * v_dim;
    const int nblk = kv_rank / 32;
    constexpr int kBB = ggml::BlockBytes<Type>::value;
    const std::uint8_t* wrow = wv_b + std::uint64_t(row) * std::uint64_t(nblk) * kBB;
    float wreg[32];
    for (int b = 0; b < nblk; ++b)
        wreg[b] = ggml::decode32_lane<Type>(wrow + std::uint64_t(b) * kBB, lane);
    for (int t = 0; t < tokens; ++t) {
        const float* lrow =
            latent + (std::uint64_t(t) * heads + head) * std::uint64_t(kv_rank);
        float dot = 0.0f;
        for (int b = 0; b < nblk; ++b)
            dot = fmaf(wreg[b], lrow[b * 32 + lane], dot);
        dot = warp_sum_32(dot);
        if (lane == 0) out[std::uint64_t(t) * out_stride + row] = dot;
    }
}

template <std::uint32_t Type>
bool launch_mla_v_batched(std::uint32_t type, const void* wv_b, int tokens, int heads,
                          int v_dim, int kv_rank, const float* latent, int out_stride,
                          float* out, hipStream_t stream) {
    if (type != Type) return false;
    const std::uint64_t rows = std::uint64_t(heads) * std::uint64_t(v_dim);
    const unsigned grid = static_cast<unsigned>((rows + 7) / 8);
    constexpr int kBB = ggml::BlockBytes<Type>::value;
    const std::uint64_t wbytes = rows * std::uint64_t(kv_rank / 32) * kBB;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_mla_v_batched", grid, 1, 1, 256, 1, 1, 0, wbytes,
        std::uint64_t(tokens) * std::uint64_t(rows) * 4ull);
    mla_v_batched_kernel<Type><<<grid, 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(wv_b), tokens, heads, v_dim, kv_rank, latent,
        out_stride, out);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
    return true;
}

} // namespace

void expand_streams_f32(float* h, const float* x, int tokens, int streams, int hidden,
                        hipStream_t stream) {
    if (tokens <= 0 || streams <= 0 || hidden <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * streams * hidden;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_expand_streams", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * hidden * 4ull, std::uint64_t(total) * 4ull);
    expand_streams_kernel<<<blocks, 256, 0, stream>>>(h, x, tokens, streams, hidden, ts.slot,
                                                      ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void ihc_gates_f32(const float* mixes, const float* scale, const float* base, int tokens,
                   int streams, float hc_eps, float hc_mag, float* pre, float* post,
                   hipStream_t stream) {
    if (tokens <= 0 || streams <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * streams;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_ihc_gates", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (2 * streams) * 4ull + std::uint64_t(2 * streams) * 8ull,
        std::uint64_t(total) * 8ull);
    ihc_gates_kernel<<<blocks, 256, 0, stream>>>(mixes, scale, base, tokens, streams, hc_eps,
                                                 hc_mag, pre, post, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void ihc_collapse_norm_f32(const float* h, const float* pre, const float* weight, int tokens,
                           int streams, int hidden, float eps, int normalize, float* out,
                           hipStream_t stream) {
    if (tokens <= 0 || streams <= 0 || hidden <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_ihc_collapse_norm", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * streams * hidden * 4ull, std::uint64_t(tokens) * hidden * 4ull);
    ihc_collapse_norm_kernel<<<grid, 256, 0, stream>>>(h, pre, weight, tokens, streams, hidden,
                                                       eps, normalize, out, ts.slot,
                                                       ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void ihc_post_f32(float* h, const float* y, const float* post, int tokens, int streams,
                  int hidden, hipStream_t stream) {
    if (tokens <= 0 || streams <= 0 || hidden <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * streams * hidden;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_ihc_post", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 4ull + std::uint64_t(tokens) * (streams + hidden) * 4ull,
        std::uint64_t(total) * 4ull);
    ihc_post_kernel<<<blocks, 256, 0, stream>>>(h, y, post, tokens, streams, hidden, ts.slot,
                                                ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void transpose_heads_f32(const float* in, int tokens, int heads, int in_head_stride, int offset,
                         int width, float* out, hipStream_t stream) {
    if (tokens <= 0 || heads <= 0 || width <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * heads * width;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_transpose_heads", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 4ull, std::uint64_t(total) * 4ull);
    transpose_heads_kernel<<<blocks, 256, 0, stream>>>(in, out, tokens, heads, in_head_stride,
                                                       offset, width, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void copy_head_tail_f32(const float* src, float* dst, int tokens, int heads, int src_stride,
                        int dst_stride, int tail_dim, hipStream_t stream) {
    if (tokens <= 0 || heads <= 0 || tail_dim <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * heads * tail_dim;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_copy_head_tail", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
    copy_head_tail_kernel<<<blocks, 256, 0, stream>>>(src, dst, tokens, heads, src_stride,
                                                      dst_stride, tail_dim, ts.slot,
                                                      ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void kv_store_bf16_f32(std::uint16_t* cache, const float* kv, int tokens, int pos0,
                       int cache_rows, int width, hipStream_t stream) {
    if (tokens <= 0 || width <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * width;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_kv_store_bf16", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 4ull,
        std::uint64_t(total) * 2ull);
    kv_store_bf16_f32_kernel<<<blocks, 256, 0, stream>>>(cache, kv, tokens, pos0, cache_rows,
                                                         width, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void mla_attention_f32(const float* q, const std::uint16_t* cache, int tokens, int pos0,
                       int heads, int qk_dim, int v_dim, const float* sinks, float score_scale,
                       int window, int cache_rows, const std::int32_t* picks, int n_picks,
                       int kpool, int select_tail, float* out, hipStream_t stream) {
    if (tokens <= 0 || heads <= 0) return;
    if (qk_dim > 640 || v_dim > 640)
        throw std::invalid_argument("hy4 mla_attention: qk_dim/v_dim exceeds 640");
    const unsigned grid = static_cast<unsigned>(tokens * heads);
    const std::uint64_t qbytes = std::uint64_t(tokens) * heads * qk_dim * 4ull;
    const std::uint64_t kvbytes = std::uint64_t(tokens) * (pos0 + 1) * qk_dim * 2ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_mla_attention", grid, 1, 1, 32, 1, 1, 0, qbytes + kvbytes,
        std::uint64_t(tokens) * heads * v_dim * 4ull);
    mla_attention_kernel<<<grid, 32, 0, stream>>>(
        q, cache, tokens, pos0, heads, qk_dim, v_dim, sinks, score_scale, window, cache_rows,
        picks, n_picks, kpool, select_tail, out, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void mla_attention_staged_f32(const float* q, const std::uint16_t* stage_cache,
                              const std::int32_t* stage_picks, int tokens, int pos0,
                              int heads, int qk_dim, int v_dim, const float* sinks,
                              float score_scale, int n_picks, int kpool, int select_tail,
                              int tail_start, float* out, hipStream_t stream) {
    if (tokens <= 0 || heads <= 0) return;
    if (qk_dim > 640 || v_dim > 640)
        throw std::invalid_argument("hy4 mla_attention_staged: qk_dim/v_dim exceeds 640");
    const unsigned grid = static_cast<unsigned>(tokens * heads);
    const std::uint64_t qbytes = std::uint64_t(tokens) * heads * qk_dim * 4ull;
    const std::uint64_t kvbytes =
        std::uint64_t(tokens) * static_cast<std::uint64_t>(n_picks * kpool + kpool) *
        qk_dim * 2ull;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_mla_attention_staged", grid, 1, 1, 32, 1, 1, 0, qbytes + kvbytes,
        std::uint64_t(tokens) * heads * v_dim * 4ull);
    mla_attention_staged_kernel<<<grid, 32, 0, stream>>>(
        q, stage_cache, stage_picks, tokens, pos0, heads, qk_dim, v_dim, sinks, score_scale,
        n_picks, kpool, select_tail, tail_start, out, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void indexer_pool_f32(const float* iv, const float* ig, const float* tail_iv,
                      const float* tail_ig, const float* ape, const float* comp_norm,
                      const float* inv_freq, float* pooled_cache, int pos0, int tokens,
                      int kpool, int idx_dim, int rope_dim, int b_first, int n_blocks,
                      float eps, hipStream_t stream) {
    if (n_blocks <= 0 || idx_dim <= 0) return;
    const unsigned grid = static_cast<unsigned>(n_blocks);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_indexer_pool", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(n_blocks) * kpool * idx_dim * 8ull + std::uint64_t(idx_dim) * 4ull,
        std::uint64_t(n_blocks) * idx_dim * 4ull);
    indexer_pool_kernel<<<grid, 256, 0, stream>>>(
        iv, ig, tail_iv, tail_ig, ape, comp_norm, inv_freq, pooled_cache, pos0, tokens, kpool,
        idx_dim, rope_dim, b_first, n_blocks, eps, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void indexer_tail_write_f32(const float* iv, const float* ig, float* tail_iv, float* tail_ig,
                            int pos0, int tokens, int kpool, int idx_dim, hipStream_t stream) {
    if (tokens <= 0 || idx_dim <= 0) return;
    const std::int64_t total = std::int64_t(kpool) * idx_dim;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_indexer_tail_write", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * idx_dim * 8ull, std::uint64_t(total) * 8ull);
    indexer_tail_write_kernel<<<blocks, 256, 0, stream>>>(iv, ig, tail_iv, tail_ig, pos0,
                                                          tokens, kpool, idx_dim, ts.slot,
                                                          ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void indexer_scores_f32(const float* iq, const float* iweights, const float* pooled_cache,
                        float* scores, int tokens, int pos0, int kpool, int idx_heads,
                        int idx_dim, int max_blocks, hipStream_t stream) {
    if (tokens <= 0 || idx_heads <= 0 || idx_dim <= 0 || max_blocks <= 0) return;
    const int max_grp = (pos0 + tokens - 1) / kpool;
    if (max_grp <= 0) return;
    const int gy = (max_grp + 7) / 8;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(gy), 1);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_indexer_scores", grid.x, grid.y, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * idx_heads * idx_dim * 4ull +
            std::uint64_t(max_grp) * idx_dim * 4ull,
        std::uint64_t(tokens) * max_grp * 4ull);
    indexer_scores_kernel<<<grid, 256, 0, stream>>>(iq, iweights, pooled_cache, scores, tokens,
                                                    pos0, kpool, idx_heads, idx_dim,
                                                    max_blocks, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void indexer_select_f32(const float* scores, std::int32_t* picks, int tokens, int pos0,
                        int kpool, int max_blocks, int n_picks, hipStream_t stream) {
    if (tokens <= 0 || n_picks <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_indexer_select", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * max_blocks * 4ull, std::uint64_t(tokens) * n_picks * 4ull);
    indexer_select_kernel<<<grid, 256, 0, stream>>>(scores, picks, tokens, pos0, kpool,
                                                    max_blocks, n_picks, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void engram_lookup_norm_f32(const float* rows, const float* lookup_norm, const float* valid,
                            int tokens, int cols, int head_dim, float eps, float* out,
                            hipStream_t stream) {
    if (tokens <= 0 || cols <= 0 || head_dim <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * cols);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_engram_lookup_norm", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * cols * (head_dim * 8ull + 4ull),
        std::uint64_t(tokens) * cols * head_dim * 4ull);
    engram_lookup_norm_kernel<<<grid, 32, 0, stream>>>(rows, lookup_norm, valid, tokens, cols,
                                                       head_dim, eps, out, ts.slot,
                                                       ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void engram_apply_f32(float* h, const float* kv, const float* gate_w, const float* pre_gamma,
                      const float* hc_scale, const float* valid, int tokens, int streams,
                      int hidden, int cols, float eps, hipStream_t stream) {
    if (tokens <= 0 || streams <= 0 || hidden <= 0 || streams > 8) return;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_engram_apply", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (streams * hidden * 8ull + (streams + 1) * hidden * 4ull),
        std::uint64_t(tokens) * streams * hidden * 4ull);
    engram_apply_kernel<<<grid, 256, 0, stream>>>(h, kv, gate_w, pre_gamma, hc_scale, valid,
                                                  tokens, streams, hidden, cols, eps, ts.slot,
                                                  ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void swiglu_clamped_f32(const float* gate, const float* up, int n, float limit, float* out,
                        hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "hy4_swiglu_clamped", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 8ull,
        std::uint64_t(n) * 4ull);
    swiglu_clamped_kernel<<<blocks, 256, 0, stream>>>(gate, up, n, limit, out, ts.slot,
                                                      ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void mla_v_batched_f32(std::uint32_t type, const void* wv_b, int tokens, int heads, int v_dim,
                       int kv_rank, const float* latent, int out_stride, float* out,
                       hipStream_t stream) {
    if (tokens <= 0 || heads <= 0 || v_dim <= 0 || kv_rank <= 0) return;
    if (kv_rank > 1024 || (kv_rank & 31) != 0)
        throw std::invalid_argument("hy4 mla_v_batched: kv_rank must be a 32-multiple <=1024");
    bool done = launch_mla_v_batched<ggml::kQ8_0>(type, wv_b, tokens, heads, v_dim, kv_rank,
                                                  latent, out_stride, out, stream) ||
                launch_mla_v_batched<ggml::kQ4_0>(type, wv_b, tokens, heads, v_dim, kv_rank,
                                                  latent, out_stride, out, stream) ||
                launch_mla_v_batched<ggml::kQ4_1>(type, wv_b, tokens, heads, v_dim, kv_rank,
                                                  latent, out_stride, out, stream) ||
                launch_mla_v_batched<ggml::kQ5_0>(type, wv_b, tokens, heads, v_dim, kv_rank,
                                                  latent, out_stride, out, stream) ||
                launch_mla_v_batched<ggml::kQ5_1>(type, wv_b, tokens, heads, v_dim, kv_rank,
                                                  latent, out_stride, out, stream) ||
                launch_mla_v_batched<ggml::kIQ4_NL>(type, wv_b, tokens, heads, v_dim, kv_rank,
                                                    latent, out_stride, out, stream) ||
                launch_mla_v_batched<ggml::kMXFP4>(type, wv_b, tokens, heads, v_dim, kv_rank,
                                                   latent, out_stride, out, stream) ||
                launch_mla_v_batched<ggml::kQ4_0_ROCMFP4>(
                    type, wv_b, tokens, heads, v_dim, kv_rank, latent, out_stride, out,
                    stream) ||
                launch_mla_v_batched<ggml::kQ4_0_ROCMFP4_FAST>(
                    type, wv_b, tokens, heads, v_dim, kv_rank, latent, out_stride, out,
                    stream) ||
                launch_mla_v_batched<ggml::kQ6_0_ROCMFPX>(
                    type, wv_b, tokens, heads, v_dim, kv_rank, latent, out_stride, out,
                    stream) ||
                launch_mla_v_batched<ggml::kQ8_0_ROCMFPX>(
                    type, wv_b, tokens, heads, v_dim, kv_rank, latent, out_stride, out,
                    stream) ||
                launch_mla_v_batched<ggml::kQ3_0_ROCMFPX>(
                    type, wv_b, tokens, heads, v_dim, kv_rank, latent, out_stride, out,
                    stream) ||
                launch_mla_v_batched<ggml::kQ2_0_ROCMFPX>(
                    type, wv_b, tokens, heads, v_dim, kv_rank, latent, out_stride, out,
                    stream) ||
                launch_mla_v_batched<ggml::kQ4_0_ROCMI4>(
                    type, wv_b, tokens, heads, v_dim, kv_rank, latent, out_stride, out,
                    stream);
    if (!done)
        throw std::invalid_argument("hy4 mla_v_batched: unsupported weight type " +
                                    std::to_string(type));
}

} // namespace rocminfer::engine::ops::hy4
