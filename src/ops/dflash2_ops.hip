// DFlash2 masked-block drafter native RDNA2 kernels.
#include "ops/dflash2_kernels.h"
#include "ops/device_math.cuh"
#include "core/hip_check.h"
#include "core/trace_device.cuh"
#include "core/trace_slot.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace rocminfer::ops::dflash2 {
namespace {
using namespace dev;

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

__launch_bounds__(256) __global__ void pack_features_kernel(
    const float* __restrict__ taps, int tap_rows_cap, int row0, int rows, int taps_count,
    int hidden, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(rows) * taps_count * hidden;
    for (std::int64_t idx = std::int64_t(blockIdx.x) * 256 + threadIdx.x; idx < total;
         idx += std::int64_t(gridDim.x) * 256) {
        const int h = int(idx % hidden);
        const std::int64_t tmp = idx / hidden;
        const int j = int(tmp % taps_count);
        const int t = int(tmp / taps_count);
        out[idx] = taps[(std::int64_t(j) * tap_rows_cap + (row0 + t)) * hidden + h];
    }
}

__launch_bounds__(256) __global__ void conv2_kernel(
    const float* __restrict__ x, const float* __restrict__ coeff,
    const float* __restrict__ base, int rows, int hidden, int groups, int side,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(rows) * hidden;
    for (std::int64_t idx = std::int64_t(blockIdx.x) * 256 + threadIdx.x; idx < total;
         idx += std::int64_t(gridDim.x) * 256) {
        const int t = int(idx / hidden);
        const int h = int(idx - std::int64_t(t) * hidden);
        const int g = h >> 4;
        const float* xt = x + std::int64_t(t) * hidden;
        const float* ct = coeff + std::int64_t(t) * 4 * groups;
        const int c0 = (side * 2) * groups + g;
        float acc = (base[(side * 2) * hidden + h] + ct[c0]) * xt[h];
        if (t > 0) {
            const float* xp = xt - hidden;
            acc += (base[(side * 2 + 1) * hidden + h] + ct[c0 + groups]) * xp[h];
        }
        if (side == 0)
            out[idx] = acc;
        else
            out[idx] += acc;
    }
}

__launch_bounds__(128) __global__ void store_block_kv_kernel(
    const float* __restrict__ kv, const float* __restrict__ key_norm, int rows, int kv_heads,
    int D, int stride, int rope_pos0, float eps, float theta,
    std::uint16_t* __restrict__ k_cache, std::uint16_t* __restrict__ v_cache,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int task = int(blockIdx.x);
    const int t = task / kv_heads;
    const int kvh = task - t * kv_heads;
    if (t >= rows) return;
    const int d = int(threadIdx.x);
    __shared__ float red[4];
    __shared__ float y[128];
    const float v = d < D ? kv[std::int64_t(t) * stride + kvh * D + d] : 0.0f;
    const float total = block_sum(v * v, red, 4);
    if (d < D) y[d] = v * rsqrtf(total / float(D) + eps) * key_norm[d];
    __syncthreads();
    if (d < D) {
        const int half = D / 2;
        const int i = d < half ? d : d - half;
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        const int pos = rope_pos0 + t;
        double angle = double(pos) * pow(double(theta), -2.0 * double(i) / double(D));
        angle -= kTwoPi * rint(angle / kTwoPi);
        float sn = 0.0f, cs = 0.0f;
        sincosf(float(angle), &sn, &cs);
        const float kr = d < half ? y[d] * cs - y[d + half] * sn
                                  : y[d] * cs + y[d - half] * sn;
        const std::int64_t at = (std::int64_t(kvh) * rows + t) * D + d;
        k_cache[at] = f32_to_fp16_rne(kr);
        const float vv = kv[std::int64_t(t) * stride + (kv_heads + kvh) * D + d];
        v_cache[at] = f32_to_fp16_rne(vv);
    }
}

__launch_bounds__(256) __global__ void attention_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ ctx_k,
    const std::uint16_t* __restrict__ ctx_v, int ctx_slots,
    const std::uint16_t* __restrict__ blk_k, const std::uint16_t* __restrict__ blk_v,
    float* __restrict__ out, int rows, int q_heads, int kv_heads, int D, int frontier,
    int window, float scale, int causal, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int task = int(blockIdx.x);
    const int kvh = task % kv_heads;
    const int t = task / kv_heads;
    if (t >= rows) return;
    const int group = q_heads / kv_heads;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    if (warp >= group) return;
    const int h = kvh * group + warp;
    const float* qrow = q + (std::int64_t(t) * q_heads + h) * D;
    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = qrow[lane + 32 * j] * scale;
    float m = -INFINITY, l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const auto step = [&](const std::uint16_t* krow, const std::uint16_t* vrow) {
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dot += qv[j] * fp16_to_f32(krow[lane + 32 * j]);
        dot = warp_sum_32(dot);
        const float mn = fmaxf(m, dot);
        const float sc = (m == -INFINITY) ? 0.0f : expf(m - mn);
        const float pw = expf(dot - mn);
        l = l * sc + pw;
        m = mn;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[j] = acc[j] * sc + pw * fp16_to_f32(vrow[lane + 32 * j]);
    };
    const int pos = frontier + t;
    int lo = pos - window + 1;
    if (lo < 0) lo = 0;
    const std::int64_t ctx_head = std::int64_t(kvh) * ctx_slots * D;
    for (int p = lo; p < frontier; ++p) {
        const int slot = p % ctx_slots;
        const std::int64_t at = ctx_head + std::int64_t(slot) * D;
        step(ctx_k + at, ctx_v + at);
    }
    const std::int64_t blk_head = std::int64_t(kvh) * rows * D;
    for (int j = 0; j < rows; ++j) {
        // Causal proposal blocks (Qwen4's DFlash2): a block row sees the block rows at or
        // before it. The context term above stays the symmetric window.
        if (causal != 0 && j > t) break;
        const std::int64_t at = blk_head + std::int64_t(j) * D;
        step(blk_k + at, blk_v + at);
    }
    float* orow = out + (std::int64_t(t) * q_heads + h) * D;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) orow[lane + 32 * j] = acc[j] * inv;
}

__device__ __forceinline__ bool better_pair(float v, int id, float bv, int bid) {
    return v > bv || (v == bv && id < bid);
}

__launch_bounds__(256) __global__ void topk_kernel(
    float* __restrict__ logits, int rows, int vocab, int valid, int k,
    std::int32_t* __restrict__ out_ids, float* __restrict__ out_scores,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float wv[8];
    __shared__ int wid[8];
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float* x = logits + std::int64_t(row) * vocab;
    for (int kk = 0; kk < k; ++kk) {
        float best = -INFINITY;
        int best_id = INT_MAX;
        for (int v = tid; v < valid; v += 256) {
            const float val = x[v];
            if (val != val) continue;
            if (better_pair(val, v, best, best_id)) {
                best = val;
                best_id = v;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best, off);
            const int oi = __shfl_xor(best_id, off);
            if (better_pair(ov, oi, best, best_id)) {
                best = ov;
                best_id = oi;
            }
        }
        if (lane == 0) {
            wv[warp] = best;
            wid[warp] = best_id;
        }
        __syncthreads();
        if (tid == 0) {
            float gb = -INFINITY;
            int gi = INT_MAX;
            for (int w = 0; w < 8; ++w)
                if (better_pair(wv[w], wid[w], gb, gi)) {
                    gb = wv[w];
                    gi = wid[w];
                }
            if (gi == INT_MAX) {
                out_ids[std::int64_t(row) * k + kk] = 0;
                out_scores[std::int64_t(row) * k + kk] = -INFINITY;
            } else {
                out_ids[std::int64_t(row) * k + kk] = gi;
                out_scores[std::int64_t(row) * k + kk] = gb;
                x[gi] = -INFINITY;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void k_scale_min6(std::uint32_t w0, std::uint32_t w1,
                                             std::uint32_t w2, int il, int& sc0, int& mn0,
                                             int& sc1, int& mn1) {
    const int sh = (il & 1) * 16;
    const std::uint32_t psc = (w0 >> sh) & 0xFFFFu;
    const std::uint32_t pmn = (w1 >> sh) & 0xFFFFu;
    const std::uint32_t phi = (w2 >> sh) & 0xFFFFu;
    const int b0 = int(psc & 0xFFu), b1 = int(psc >> 8);
    const int m0 = int(pmn & 0xFFu), m1 = int(pmn >> 8);
    const int h0 = int(phi & 0xFFu), h1 = int(phi >> 8);
    const bool hi = il >= 2;
    sc0 = hi ? ((h0 & 15) | ((b0 >> 6) << 4)) : (b0 & 63);
    mn0 = hi ? ((h0 >> 4) | ((m0 >> 6) << 4)) : (m0 & 63);
    sc1 = hi ? ((h1 & 15) | ((b1 >> 6) << 4)) : (b1 & 63);
    mn1 = hi ? ((h1 >> 4) | ((m1 >> 6) << 4)) : (m1 & 63);
}

__device__ __forceinline__ float q4k_row_value(const std::uint8_t* blk, int idx) {
    const std::uint32_t d2w = *reinterpret_cast<const std::uint32_t*>(blk);
    const float dall = fp16_to_f32(std::uint16_t(d2w & 0xFFFFu));
    const float dmin = fp16_to_f32(std::uint16_t(d2w >> 16));
    const std::uint32_t w0 = *reinterpret_cast<const std::uint32_t*>(blk + 4);
    const std::uint32_t w1 = *reinterpret_cast<const std::uint32_t*>(blk + 8);
    const std::uint32_t w2 = *reinterpret_cast<const std::uint32_t*>(blk + 12);
    const int il = idx >> 6;
    int sc0, m0, sc1, m1;
    k_scale_min6(w0, w1, w2, il, sc0, m0, sc1, m1);
    const int off = idx - (il << 6);
    const std::uint8_t* qb = blk + 16 + (il << 5);
    int nib;
    float dscale, dminv;
    if (off < 32) {
        nib = int(qb[off] & 0x0Fu);
        dscale = dall * float(sc0);
        dminv = dmin * float(m0);
    } else {
        nib = int(qb[off - 32] >> 4);
        dscale = dall * float(sc1);
        dminv = dmin * float(m1);
    }
    return dscale * float(nib) - dminv;
}

__device__ __forceinline__ float q2_0_row_value(const std::uint8_t* row, int idx) {
    const int blk_i = idx >> 6;
    const int off = idx & 63;
    const std::uint8_t* blk = row + std::int64_t(blk_i) * 18;
    const float d = fp16_to_f32(std::uint16_t(blk[0]) | (std::uint16_t(blk[1]) << 8));
    const int code = (int(blk[2 + (off >> 2)]) >> (2 * (off & 3))) & 3;
    return float(code - 1) * d;
}

__device__ __forceinline__ float q8_0_row_value(const std::uint8_t* row, int idx) {
    const int blk_i = idx >> 5;
    const int off = idx & 31;
    const std::uint8_t* blk = row + std::int64_t(blk_i) * 34;
    const float d = fp16_to_f32(std::uint16_t(blk[0]) | (std::uint16_t(blk[1]) << 8));
    return d * float(static_cast<std::int8_t>(blk[2 + off]));
}

// BF16 row value: one little-endian bf16 per element (512 B per 256-value row).
__device__ __forceinline__ float bf16_row_value(const std::uint8_t* row, int idx) {
    const std::uint16_t bits = static_cast<std::uint16_t>(row[2 * idx]) |
                                static_cast<std::uint16_t>(static_cast<std::uint16_t>(row[2 * idx + 1]) << 8);
    return bf16_to_f32(bits);
}

// CB: 0 = Q4_K rows (144 B / 256), 1 = Q2_0 rows (72 B / 256), 2 = Q8_0 rows (272 B / 256),
// 3 = BF16 rows (512 B / 256).
template <int CB>
__launch_bounds__(256) __global__ void selector_step_kernel(
    const std::uint8_t* __restrict__ pred_cb, const std::uint8_t* __restrict__ succ_cb,
    const float* __restrict__ g, const std::int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_scores, std::int32_t* __restrict__ prev,
    std::int32_t* __restrict__ draft, int count, float softcap,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float prod[256];
    __shared__ float edges[16];
    __shared__ float red[8];
    const int tid = int(threadIdx.x);
    const int p = *prev;
    constexpr int kRowBytes[4] = {144, 72, 272, 512};
    const int row_bytes = kRowBytes[CB];
    auto row_value = [](const std::uint8_t* base, int idx) {
        if constexpr (CB == 1) return q2_0_row_value(base, idx);
        else if constexpr (CB == 2) return q8_0_row_value(base, idx);
        else if constexpr (CB == 3) return bf16_row_value(base, idx);
        else return q4k_row_value(base, idx);
    };
    const float pv = row_value(pred_cb + std::int64_t(p) * row_bytes, tid);
    prod[tid] = pv * g[tid];
    __syncthreads();
    for (int c = 0; c < count; ++c) {
        const int id = cand_ids[c];
        const float v = row_value(succ_cb + std::int64_t(id) * row_bytes, tid);
        const float total = block_sum(prod[tid] * v, red, 8);
        if (tid == 0) {
            float e = cand_scores[c] + total;
            if (softcap > 0.0f) e = softcap * tanhf(e / softcap);
            edges[c] = e;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float best = edges[0];
        int bc = 0;
        for (int c = 1; c < count; ++c)
            if (edges[c] > best) {
                best = edges[c];
                bc = c;
            }
        const int id = cand_ids[bc];
        *draft = id;
        *prev = id;
    }
}

} // namespace

void pack_features_f32(const float* taps, int tap_rows_cap, int row0, int rows, int taps_count,
                       int hidden, float* out, hipStream_t stream) {
    if (rows <= 0 || taps_count <= 0 || hidden <= 0) return;
    const std::int64_t total = std::int64_t(rows) * taps_count * hidden;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "df2.pack_features", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 4ull, std::uint64_t(total) * 4ull);
    pack_features_kernel<<<blocks, 256, 0, stream>>>(taps, tap_rows_cap, row0, rows, taps_count,
                                                     hidden, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void conv2_f32(const float* x, const float* coeff, const float* base, int rows, int hidden,
               int groups, int side, float* out, hipStream_t stream) {
    if (rows <= 0 || hidden <= 0) return;
    if (side != 0 && side != 1) throw std::invalid_argument("dflash2::conv2_f32: bad side");
    if (hidden != groups * 16)
        throw std::invalid_argument("dflash2::conv2_f32: hidden must be 16 * groups");
    const std::int64_t total = std::int64_t(rows) * hidden;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "df2.conv2", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 16ull, std::uint64_t(total) * 4ull);
    conv2_kernel<<<blocks, 256, 0, stream>>>(x, coeff, base, rows, hidden, groups, side, out,
                                             ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void store_block_kv_f32(const float* kv, const float* key_norm, int rows, int kv_heads,
                        int head_dim, int stride, int rope_pos0, float eps, float theta,
                        std::uint16_t* k_cache, std::uint16_t* v_cache, hipStream_t stream) {
    if (rows <= 0 || kv_heads <= 0) return;
    if (head_dim != 128)
        throw std::invalid_argument("dflash2::store_block_kv_f32: head_dim must be 128");
    const unsigned grid = static_cast<unsigned>(rows * kv_heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "df2.store_block_kv", grid, 1, 1, 128, 1, 1, 0,
        std::uint64_t(rows) * kv_heads * head_dim * 4ull,
        std::uint64_t(rows) * kv_heads * head_dim * 4ull);
    store_block_kv_kernel<<<grid, 128, 0, stream>>>(kv, key_norm, rows, kv_heads, head_dim,
                                                    stride, rope_pos0, eps, theta, k_cache,
                                                    v_cache, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void attention_f32(const float* q, const std::uint16_t* ctx_k, const std::uint16_t* ctx_v,
                   int ctx_slots, const std::uint16_t* blk_k, const std::uint16_t* blk_v,
                   float* out, int rows, int q_heads, int kv_heads, int head_dim, int frontier,
                   int window, float scale, bool causal, hipStream_t stream) {
    if (rows <= 0 || q_heads <= 0 || kv_heads <= 0) return;
    if (head_dim != 128 || q_heads % kv_heads != 0 || q_heads / kv_heads > 8 || window < 1 ||
        ctx_slots < 1)
        throw std::invalid_argument("dflash2::attention_f32: invalid geometry");
    const int group = q_heads / kv_heads;
    const unsigned grid = static_cast<unsigned>(rows * kv_heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "df2.attention", grid, 1, 1, 32 * group, 1, 1, 0,
        std::uint64_t(rows) * q_heads * head_dim * 4ull,
        std::uint64_t(rows) * q_heads * head_dim * 4ull);
    attention_kernel<<<grid, 32 * group, 0, stream>>>(
        q, ctx_k, ctx_v, ctx_slots, blk_k, blk_v, out, rows, q_heads, kv_heads, head_dim,
        frontier, window, scale, causal ? 1 : 0, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void topk_f32(float* logits, int rows, int vocab, int valid, int k, std::int32_t* out_ids,
              float* out_scores, hipStream_t stream) {
    if (rows <= 0 || k <= 0) return;
    if (valid < k || valid > vocab || k > 16)
        throw std::invalid_argument("dflash2::topk_f32: invalid valid/k");
    const unsigned grid = static_cast<unsigned>(rows);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "df2.topk", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(rows) * k * valid * 4ull, std::uint64_t(rows) * k * 8ull);
    topk_kernel<<<grid, 256, 0, stream>>>(logits, rows, vocab, valid, k, out_ids, out_scores,
                                          ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void selector_step_q4k_f32(const std::uint8_t* pred_codebook, const std::uint8_t* succ_codebook,
                           const float* g, const std::int32_t* cand_ids, const float* cand_scores,
                           std::int32_t* prev, std::int32_t* draft, int rank, int count,
                           float softcap, hipStream_t stream) {
    if (rank != 256 || count < 1 || count > 16)
        throw std::invalid_argument("dflash2::selector_step_q4k_f32: rank 256 and 1..16 candidates");
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "df2.selector", 1, 1, 1, 256, 1, 1, 0,
        std::uint64_t(count) * 2ull * 144ull, 8ull);
    selector_step_kernel<0><<<1, 256, 0, stream>>>(pred_codebook, succ_codebook, g, cand_ids,
                                                   cand_scores, prev, draft, count, softcap,
                                                   ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void selector_step_q8_0_f32(const std::uint8_t* pred_codebook, const std::uint8_t* succ_codebook,
                            const float* g, const std::int32_t* cand_ids,
                            const float* cand_scores, std::int32_t* prev, std::int32_t* draft,
                            int rank, int count, float softcap, hipStream_t stream) {
    if (rank != 256 || count < 1 || count > 16)
        throw std::invalid_argument("dflash2::selector_step_q8_0_f32: rank 256 and 1..16 candidates");
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "df2.selector_q8_0", 1, 1, 1, 256, 1, 1, 0,
        std::uint64_t(count) * 2ull * 272ull, 8ull);
    selector_step_kernel<2><<<1, 256, 0, stream>>>(pred_codebook, succ_codebook, g, cand_ids,
                                                   cand_scores, prev, draft, count, softcap,
                                                   ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void selector_step_q2_0_f32(const std::uint8_t* pred_codebook, const std::uint8_t* succ_codebook,
                            const float* g, const std::int32_t* cand_ids,
                            const float* cand_scores, std::int32_t* prev, std::int32_t* draft,
                            int rank, int count, float softcap, hipStream_t stream) {
    if (rank != 256 || count < 1 || count > 16)
        throw std::invalid_argument("dflash2::selector_step_q2_0_f32: rank 256 and 1..16 candidates");
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "df2.selector_q2_0", 1, 1, 1, 256, 1, 1, 0,
        std::uint64_t(count) * 2ull * 72ull, 8ull);
    selector_step_kernel<1><<<1, 256, 0, stream>>>(pred_codebook, succ_codebook, g, cand_ids,
                                                   cand_scores, prev, draft, count, softcap,
                                                   ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void selector_step_bf16_f32(const std::uint8_t* pred_codebook, const std::uint8_t* succ_codebook,
                            const float* g, const std::int32_t* cand_ids,
                            const float* cand_scores, std::int32_t* prev, std::int32_t* draft,
                            int rank, int count, float softcap, hipStream_t stream) {
    if (rank != 256 || count < 1 || count > 16)
        throw std::invalid_argument("dflash2::selector_step_bf16_f32: rank 256 and 1..16 candidates");
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "df2.selector_bf16", 1, 1, 1, 256, 1, 1, 0,
        std::uint64_t(count) * 2ull * 512ull, 8ull);
    selector_step_kernel<3><<<1, 256, 0, stream>>>(pred_codebook, succ_codebook, g, cand_ids,
                                                   cand_scores, prev, draft, count, softcap,
                                                   ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

} // namespace rocminfer::ops::dflash2
