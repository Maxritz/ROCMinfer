#include "engine/ops/kernels.h"
#include "engine/ops/device_math.cuh"
#include "engine/core/hip_check.h"
#include "engine/core/trace_device.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace rocminfer::engine::ops {
namespace {
using namespace dev;

// ---------------------------------------------------------------------------
// A8 opt-in folded PTQ1_0 route (LinearPolicy::AllowA8 only).
//
// Producer: each 32-value normalized rotated slice is quantized to symmetric
// signed int8 codes (clamp [-127,127]) with an FP32 slice scale and exact int32
// code sum. Zero slices emit zero codes/scale/sum. Non-finite or scale-underflow
// slices flag the token for exact FP32 fallback.
//
// Weight Walk yields packed digits {0,1,2} in signed bytes; V_DOT4_I32_I8
// (sdot4) computes sum(digit*code) for four weights per instruction. One integer
// subtract of the slice code sum turns digits 0..2 into trits -1..+1:
//   net = acc_digits - sum_codes
//   contrib = float(net) * scale_f32 * d_f32
// ---------------------------------------------------------------------------

struct Walk {
    std::uint32_t lo;
    std::uint32_t hi;
};

__device__ __forceinline__ Walk walk_start(std::uint32_t word) {
    Walk w;
    w.lo = __builtin_amdgcn_perm(0u, word, 0x04010400u);
    w.hi = __builtin_amdgcn_perm(0u, word, 0x04030402u);
    return w;
}

template <bool Last>
__device__ __forceinline__ std::uint32_t walk_next(Walk& w) {
    const std::uint32_t lo = w.lo * 3u;
    const std::uint32_t hi = w.hi * 3u;
    if constexpr (!Last) {
        w.lo = lo & 0x00ff00ffu;
        w.hi = hi & 0x00ff00ffu;
    }
    return __builtin_amdgcn_perm(hi, lo, 0x07050301u);
}

__device__ __forceinline__ std::uint32_t walk_step(Walk& w) {
    const std::uint32_t lo = w.lo * 3u;
    const std::uint32_t hi = w.hi * 3u;
    w.lo = lo & 0x00ff00ffu;
    w.hi = hi & 0x00ff00ffu;
    return __builtin_amdgcn_perm(hi, lo, 0x07050301u);
}

__device__ __forceinline__ int sdot4(std::uint32_t a, std::uint32_t b, int acc) {
    return __builtin_amdgcn_sdot4(a, b, acc, false);
}

__device__ __forceinline__ void load_words7(const std::uint8_t* p, std::uint32_t (&w)[7]) {
    const unsigned int* wp = reinterpret_cast<const unsigned int*>(p);
#pragma unroll
    for (int i = 0; i < 7; ++i) w[i] = wp[i];
}

template <int NB>
__device__ __forceinline__ bool token_any_flag(const std::int32_t* __restrict__ flags, int token,
                                               int k) {
    int any = 0;
    if constexpr (NB > 0) {
        constexpr int bb = (NB >= 4) ? (NB / 4) : 1;
#pragma unroll
        for (int i = 0; i < bb; ++i) any |= flags[token * bb + i];
    } else {
        const int bb = (k / 512) > 0 ? (k / 512) : 1;
#pragma unroll 1
        for (int i = 0; i < bb; ++i) any |= flags[token * bb + i];
    }
    return any != 0;
}

template <int Mode>
__device__ __forceinline__ void store_a8(float value, std::uint64_t idx, float* out_f32,
                                         std::uint16_t* out_bf16, std::uint16_t* residual) {
    if constexpr (Mode == 0) {
        out_f32[idx] = value;
    } else if constexpr (Mode == 1) {
        out_bf16[idx] = f32_to_bf16_rne(value);
    } else {
        residual[idx] = f32_to_bf16_rne(value + bf16_to_f32(residual[idx]));
    }
}

__device__ __forceinline__ std::uint32_t pow3_u32(int t) {
    return (t == 0) ? 1u : (t == 1) ? 3u : (t == 2) ? 9u : (t == 3) ? 27u : 81u;
}

__device__ __forceinline__ float fallback_block_dot(const std::uint8_t* __restrict__ blk,
                                                    const float* __restrict__ xrow) {
    float acc = 0.0f;
#pragma unroll 1
    for (int j = 0; j < 128; ++j) {
        int t = 0, q = 0;
        if (j < 80) {
            t = j / 16;
            q = blk[j & 15];
        } else if (j < 120) {
            const int jj = j - 80;
            t = jj / 8;
            q = blk[16 + (jj & 7)];
        } else {
            const int jj = j - 120;
            t = jj / 2;
            q = blk[24 + (jj & 1)];
        }
        const std::uint32_t rem = (static_cast<std::uint32_t>(q) * pow3_u32(t)) & 0xffu;
        const int digit = static_cast<int>((rem * 3u) >> 8u);
        acc = fmaf(static_cast<float>(digit) - 1.0f, xrow[j], acc);
    }
    const std::uint16_t db = static_cast<std::uint16_t>(blk[26]) |
                             (static_cast<std::uint16_t>(blk[27]) << 8);
    return acc * fp16_to_f32(db);
}

constexpr int kA8BlockBytes = 144; // 128 int8 + 16 padding (9 uint4, 16-B aligned)

// ---------------------------------------------------------------------------
// Producer: one block per token, 8 warps stride over 32-value slices.
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void a8_prepare_kernel(
    const float* __restrict__ x_f32, int tokens, int k, std::int8_t* __restrict__ codes,
    float* __restrict__ scales, std::int32_t* __restrict__ sums,
    std::int32_t* __restrict__ token_flags, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ int warp_bad[8];
    const int token = static_cast<int>(blockIdx.x);
    if (token >= tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slices = k >> 5;
    const float* row = x_f32 + static_cast<std::uint64_t>(token) * k;
    std::int8_t* crow = codes + static_cast<std::uint64_t>(token) * k;
    float* srow = scales + static_cast<std::uint64_t>(token) * slices;
    std::int32_t* urow = sums + static_cast<std::uint64_t>(token) * slices;
    bool bad_any = false;
    for (int s = warp; s < slices; s += 8) {
        const int idx = (s << 5) + lane;
        const float v = row[idx];
        const std::uint32_t bits = __float_as_uint(v);
        bool bad = ((bits & 0x7f800000u) == 0x7f800000u) ||
                   ((bits & 0x7f800000u) == 0u && (bits & 0x007fffffu) != 0u);
        float amax = fabsf(v);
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
                float f = v / scale;
                int qi = __float2int_rn(f);
                qi = max(-127, min(127, qi));
                qcode = qi;
            }
        }
        int wb = bad ? 1 : 0;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) wb |= __shfl_xor(wb, off, 32);
        if (wb) {
            bad_any = true;
            scale = 0.0f;
            qcode = 0;
        }
        crow[idx] = static_cast<std::int8_t>(qcode);
        int qsum = qcode;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
            qsum += __shfl_xor(qsum, off, 32);
        if (lane == 0) {
            srow[s] = scale;
            urow[s] = qsum;
        }
    }
    if (lane == 0) warp_bad[warp] = bad_any ? 1 : 0;
    __syncthreads();
    if (tid == 0) {
        int any = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) any |= warp_bad[w];
        const int bb = (k / 512) > 0 ? (k / 512) : 1;
        for (int b = 0; b < bb; ++b) token_flags[token * bb + b] = any;
    }
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// Block dot: four 32-value slices; each slice eight 4-trit chunks.
// ---------------------------------------------------------------------------
template <int Cols>
__device__ __forceinline__ void a8_chunk(std::uint32_t digits,
                                         const std::int8_t* __restrict__ xbase,
                                         int token_stride_bytes, int offset,
                                         int (&dot)[Cols]) {
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
        const std::uint32_t xw =
            *reinterpret_cast<const std::uint32_t*>(xbase + c * token_stride_bytes + offset);
        dot[c] = sdot4(digits, xw, dot[c]);
    }
}

template <int Cols>
__device__ __forceinline__ void apply_a8_slice(const float* __restrict__ scbase,
                                               const std::int32_t* __restrict__ sumbase,
                                               int meta_stride, int slice, float d,
                                               int (&dot)[Cols], float (&acc)[Cols]) {
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
        const int net = dot[c] - sumbase[c * meta_stride + slice];
        const float scale = scbase[c * meta_stride + slice];
        const float contrib = static_cast<float>(net) * scale;
        acc[c] = fmaf(contrib, d, acc[c]);
        dot[c] = 0;
    }
}

template <int Cols>
__device__ __forceinline__ void block_a8_cols(const std::uint32_t (&w)[7],
                                              const std::int8_t* __restrict__ xbase,
                                              int token_stride_bytes,
                                              const float* __restrict__ scbase,
                                              const std::int32_t* __restrict__ sumbase,
                                              int meta_stride, float (&acc)[Cols]) {
    int dot[Cols];
#pragma unroll
    for (int c = 0; c < Cols; ++c) dot[c] = 0;
    const float d = fp16_to_f32(static_cast<std::uint16_t>(w[6] >> 16));

    Walk q0 = walk_start(w[0]);
    Walk q1 = walk_start(w[1]);
    Walk q2 = walk_start(w[2]);
    Walk q3 = walk_start(w[3]);
#pragma unroll 1
    for (int t = 0; t < 5; ++t) {
        const std::uint32_t d0 = walk_step(q0);
        const std::uint32_t d1 = walk_step(q1);
        const std::uint32_t d2 = walk_step(q2);
        const std::uint32_t d3 = walk_step(q3);
        const int base = t * 16;
        a8_chunk<Cols>(d0, xbase, token_stride_bytes, base + 0, dot);
        a8_chunk<Cols>(d1, xbase, token_stride_bytes, base + 4, dot);
        a8_chunk<Cols>(d2, xbase, token_stride_bytes, base + 8, dot);
        a8_chunk<Cols>(d3, xbase, token_stride_bytes, base + 12, dot);
        if (t == 1) apply_a8_slice<Cols>(scbase, sumbase, meta_stride, 0, d, dot, acc);
        if (t == 3) apply_a8_slice<Cols>(scbase, sumbase, meta_stride, 1, d, dot, acc);
    }
    Walk qa = walk_start(w[4]);
    Walk qb = walk_start(w[5]);
#pragma unroll 1
    for (int t = 0; t < 5; ++t) {
        const std::uint32_t da = walk_step(qa);
        const std::uint32_t db = walk_step(qb);
        const int base = 80 + t * 8;
        a8_chunk<Cols>(da, xbase, token_stride_bytes, base + 0, dot);
        a8_chunk<Cols>(db, xbase, token_stride_bytes, base + 4, dot);
        if (t == 1) apply_a8_slice<Cols>(scbase, sumbase, meta_stride, 2, d, dot, acc);
    }
    std::uint32_t h = __builtin_amdgcn_perm(0u, w[6], 0x04010400u);
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const std::uint32_t m0 = h * 3u;
        h = m0 & 0x00ff00ffu;
        const std::uint32_t m1 = h * 3u;
        h = m1 & 0x00ff00ffu;
        const std::uint32_t dqh = __builtin_amdgcn_perm(m1, m0, 0x07050301u);
        a8_chunk<Cols>(dqh, xbase, token_stride_bytes, 120 + pair * 4, dot);
    }
    apply_a8_slice<Cols>(scbase, sumbase, meta_stride, 3, d, dot, acc);
}

__device__ __forceinline__ void a8_step1(std::uint32_t digits, const std::int8_t* xbase,
                                          int offset, int& dot) {
    const std::uint32_t xw = *reinterpret_cast<const std::uint32_t*>(xbase + offset);
    dot = sdot4(digits, xw, dot);
}

__device__ __forceinline__ void a8_apply1(const float* scbase, const std::int32_t* sumbase,
                                          int slice, float d, int& dotA, int& dotB, float& acc) {
    const int net = dotA + dotB - sumbase[slice];
    acc = fmaf(static_cast<float>(net) * scbase[slice], d, acc);
    dotA = 0;
    dotB = 0;
}

__device__ __forceinline__ void block_a8_cols1_2chain(const std::uint32_t (&w)[7],
                                                      const std::int8_t* __restrict__ xbase,
                                                      const float* __restrict__ scbase,
                                                      const std::int32_t* __restrict__ sumbase,
                                                      float& acc) {
    int dotA = 0, dotB = 0;
    const float d = fp16_to_f32(static_cast<std::uint16_t>(w[6] >> 16));
    Walk q0 = walk_start(w[0]), q1 = walk_start(w[1]);
    Walk q2 = walk_start(w[2]), q3 = walk_start(w[3]);
#pragma unroll 1
    for (int t = 0; t < 5; ++t) {
        const std::uint32_t d0 = walk_step(q0);
        const std::uint32_t d1 = walk_step(q1);
        const std::uint32_t d2 = walk_step(q2);
        const std::uint32_t d3 = walk_step(q3);
        const int base = t * 16;
        a8_step1(d0, xbase, base + 0, dotA);
        a8_step1(d1, xbase, base + 4, dotB);
        a8_step1(d2, xbase, base + 8, dotA);
        a8_step1(d3, xbase, base + 12, dotB);
        if (t == 1) a8_apply1(scbase, sumbase, 0, d, dotA, dotB, acc);
        if (t == 3) a8_apply1(scbase, sumbase, 1, d, dotA, dotB, acc);
    }
    Walk qa = walk_start(w[4]), qb = walk_start(w[5]);
#pragma unroll 1
    for (int t = 0; t < 5; ++t) {
        const std::uint32_t da = walk_step(qa);
        const std::uint32_t db = walk_step(qb);
        const int base = 80 + t * 8;
        a8_step1(da, xbase, base + 0, dotA);
        a8_step1(db, xbase, base + 4, dotB);
        if (t == 1) a8_apply1(scbase, sumbase, 2, d, dotA, dotB, acc);
    }
    std::uint32_t h = __builtin_amdgcn_perm(0u, w[6], 0x04010400u);
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const std::uint32_t m0 = h * 3u;
        h = m0 & 0x00ff00ffu;
        const std::uint32_t m1 = h * 3u;
        h = m1 & 0x00ff00ffu;
        const std::uint32_t dqh = __builtin_amdgcn_perm(m1, m0, 0x07050301u);
        if (pair == 0) a8_step1(dqh, xbase, 120, dotA);
        else a8_step1(dqh, xbase, 124, dotB);
    }
    a8_apply1(scbase, sumbase, 3, d, dotA, dotB, acc);
}

// ---------------------------------------------------------------------------
// GEMV T=1 A8 kernel.
// ---------------------------------------------------------------------------
template <int Group, int Mode, int NB>
__launch_bounds__(256) __global__ void linear_a8_gemv_kernel(
    const std::uint8_t* __restrict__ weight, int n, int k,
    const std::int8_t* __restrict__ x_i8, const float* __restrict__ scales,
    const std::int32_t* __restrict__ sums, const std::int32_t* __restrict__ token_flags,
    const float* __restrict__ x_f32, float* __restrict__ out_f32,
    std::uint16_t* __restrict__ out_bf16, std::uint16_t* __restrict__ residual,
    int num_row_blocks, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    constexpr int kRowsPerBlock = 256 / Group;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane_in_group = tid % Group;
    const int group_in_block = tid / Group;
    const int nb = (NB > 0) ? NB : (k / 128);
    const int slices = k >> 5;
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(nb) * 28ull;
    const bool fallback = token_any_flag<NB>(token_flags, 0, k);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    std::int8_t* xi_lds = reinterpret_cast<std::int8_t*>(smem_raw);
    const int xi_bytes = nb * kA8BlockBytes;
    float* sc_lds = reinterpret_cast<float*>(smem_raw + ((xi_bytes + 15) & ~15));
    std::int32_t* sm_lds =
        reinterpret_cast<std::int32_t*>(smem_raw + ((xi_bytes + 15) & ~15) + slices * 4);

    if (fallback) {
        for (int tile = static_cast<int>(blockIdx.x); tile < num_row_blocks;
             tile += static_cast<int>(gridDim.x)) {
            int row = tile * kRowsPerBlock + group_in_block;
            const bool valid = row < n;
            if (!valid) row = n - 1;
            const std::uint8_t* wrow = weight + static_cast<std::uint64_t>(row) * row_bytes;
            float total = 0.0f;
#pragma unroll 1
            for (int b = lane_in_group; b < nb; b += Group) {
                total += fallback_block_dot(wrow + static_cast<std::uint64_t>(b) * 28ull,
                                            x_f32 + b * 128);
            }
#pragma unroll
            for (int off = 1; off < Group; off <<= 1)
                total += __shfl_xor(total, off, 32);
            if (lane_in_group == 0 && valid)
                store_a8<Mode>(total, row, out_f32, out_bf16, residual);
        }
        trace_slot_end(trace_slot, trace_block_end);
        return;
    }

    const int total_vec = nb * 8; // 8 uint4 (128 B) per block
    for (int it = 0; it < (total_vec + 255) / 256; ++it) {
        const int idx = tid + it * 256;
        if (idx < total_vec) {
            const int b = idx >> 3;
            const int j = idx & 7;
            reinterpret_cast<uint4*>(xi_lds + b * kA8BlockBytes)[j] =
                reinterpret_cast<const uint4*>(x_i8 + b * 128)[j];
        }
    }
    for (int idx = tid; idx < slices; idx += 256) {
        sc_lds[idx] = scales[idx];
        sm_lds[idx] = sums[idx];
    }
    __syncthreads();

    for (int tile = static_cast<int>(blockIdx.x); tile < num_row_blocks;
         tile += static_cast<int>(gridDim.x)) {
        int row = tile * kRowsPerBlock + group_in_block;
        const bool valid = row < n;
        if (!valid) row = n - 1;
        const std::uint8_t* wrow = weight + static_cast<std::uint64_t>(row) * row_bytes;
        float total = 0.0f;
        const int first_b = lane_in_group;
        if (first_b < nb) {
            std::uint32_t wcur[7];
            load_words7(wrow + static_cast<std::uint64_t>(first_b) * 28ull, wcur);
            for (int b = first_b; b < nb; b += Group) {
                const int bnext = b + Group;
                std::uint32_t wnext[7];
                if (bnext < nb)
                    load_words7(wrow + static_cast<std::uint64_t>(bnext) * 28ull, wnext);
                float blk = 0.0f;
                block_a8_cols1_2chain(wcur, xi_lds + b * kA8BlockBytes, sc_lds + b * 4,
                                      sm_lds + b * 4, blk);
                total += blk;
                if (bnext < nb) {
#pragma unroll
                    for (int i = 0; i < 7; ++i) wcur[i] = wnext[i];
                }
            }
        }
#pragma unroll
        for (int off = 1; off < Group; off <<= 1)
            total += __shfl_xor(total, off, 32);
        if (lane_in_group == 0 && valid)
            store_a8<Mode>(total, row, out_f32, out_bf16, residual);
    }
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// GEMM A8 full Cols-token tiles.
// ---------------------------------------------------------------------------
template <int Group, int Mode, int Cols, int NB>
__launch_bounds__(256) __global__ void linear_a8_gemm_kernel(
    const std::uint8_t* __restrict__ weight, int n, int k,
    const std::int8_t* __restrict__ x_i8, const float* __restrict__ scales,
    const std::int32_t* __restrict__ sums, const std::int32_t* __restrict__ token_flags,
    const float* __restrict__ x_f32, int token_offset, float* __restrict__ out_f32,
    std::uint16_t* __restrict__ out_bf16, std::uint16_t* __restrict__ residual, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    constexpr int kRowsPerBlock = 256 / Group;
    const int token_base = token_offset + static_cast<int>(blockIdx.y) * Cols;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane_in_group = tid % Group;
    const int group_in_block = tid / Group;
    int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + group_in_block;
    const bool valid = row < n;
    if (!valid) row = n - 1;
    const int nb = (NB > 0) ? NB : (k / 128);
    const int slices = k >> 5;
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(nb) * 28ull;
    const std::uint8_t* wrow = weight + static_cast<std::uint64_t>(row) * row_bytes;

    int bad = 0;
#pragma unroll
    for (int c = 0; c < Cols; ++c) bad |= token_any_flag<NB>(token_flags, token_base + c, k);
    if (bad != 0) {
#pragma unroll 1
        for (int c = 0; c < Cols; ++c) {
            float total = 0.0f;
            const float* xrow_base = x_f32 + static_cast<std::uint64_t>(token_base + c) * k;
#pragma unroll 1
            for (int b = lane_in_group; b < nb; b += Group) {
                total += fallback_block_dot(wrow + static_cast<std::uint64_t>(b) * 28ull,
                                            xrow_base + b * 128);
            }
#pragma unroll
            for (int off = 1; off < Group; off <<= 1)
                total += __shfl_xor(total, off, 32);
            if (lane_in_group == 0 && valid) {
                const std::uint64_t idx = static_cast<std::uint64_t>(token_base + c) * n + row;
                store_a8<Mode>(total, idx, out_f32, out_bf16, residual);
            }
        }
        trace_slot_end(trace_slot, trace_block_end);
        return;
    }

    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int xi_bytes = Cols * Group * kA8BlockBytes;
    std::int8_t* xi_lds = reinterpret_cast<std::int8_t*>(smem_raw);
    float* sc_lds = reinterpret_cast<float*>(smem_raw + ((xi_bytes + 15) & ~15));
    std::int32_t* sm_lds = reinterpret_cast<std::int32_t*>(
        smem_raw + ((xi_bytes + 15) & ~15) + static_cast<std::size_t>(Cols) * Group * 4 * sizeof(float));
    float acc[Cols];
#pragma unroll
    for (int c = 0; c < Cols; ++c) acc[c] = 0.0f;

    constexpr int kTotalVec = Cols * Group * 8;
    constexpr int kCopyIters = (kTotalVec + 255) / 256;
    if constexpr (NB > 0 && (Group == 4 || Group == 8)) {
        constexpr int kGroups = NB / Group;
        std::uint32_t wcur[7];
        load_words7(wrow + static_cast<std::uint64_t>(lane_in_group) * 28ull, wcur);
#pragma unroll 1
        for (int g = 0; g < kGroups; ++g) {
            if (g > 0) __syncthreads();
            const int b0 = g * Group;
            uint4 vals[kCopyIters];
#pragma unroll
            for (int it = 0; it < kCopyIters; ++it) {
                const int idx = tid + it * 256;
                if (idx < kTotalVec) {
                    const int c = idx / (Group * 8);
                    const int rem = idx - c * (Group * 8);
                    const int q = rem >> 3;
                    const int j = rem & 7;
                    vals[it] = reinterpret_cast<const uint4*>(
                        x_i8 + static_cast<std::uint64_t>(token_base + c) * k +
                        (b0 + q) * 128)[j];
                }
            }
            if (tid < Cols * Group) {
                const int c = tid / Group;
                const int q = tid - c * Group;
                const int b = b0 + q;
                reinterpret_cast<float4*>(sc_lds)[c * Group + q] =
                    reinterpret_cast<const float4*>(
                        scales + static_cast<std::uint64_t>(token_base + c) * slices)[b];
                reinterpret_cast<int4*>(sm_lds)[c * Group + q] =
                    reinterpret_cast<const int4*>(
                        sums + static_cast<std::uint64_t>(token_base + c) * slices)[b];
            }
#pragma unroll
            for (int it = 0; it < kCopyIters; ++it) {
                const int idx = tid + it * 256;
                if (idx < kTotalVec) {
                    const int c = idx / (Group * 8);
                    const int rem = idx - c * (Group * 8);
                    const int q = rem >> 3;
                    const int j = rem & 7;
                    reinterpret_cast<uint4*>(xi_lds + (c * Group + q) * kA8BlockBytes)[j] =
                        vals[it];
                }
            }
            __syncthreads();
            std::uint32_t wnext[7];
            if (g + 1 < kGroups)
                load_words7(wrow + static_cast<std::uint64_t>((g + 1) * Group + lane_in_group) * 28ull,
                            wnext);
            block_a8_cols<Cols>(wcur, xi_lds + lane_in_group * kA8BlockBytes,
                                 Group * kA8BlockBytes, sc_lds + lane_in_group * 4,
                                 sm_lds + lane_in_group * 4, Group * 4, acc);
            if (g + 1 < kGroups) {
#pragma unroll
                for (int i = 0; i < 7; ++i) wcur[i] = wnext[i];
            }
        }
    }
#pragma unroll
    for (int off = 1; off < Group; off <<= 1) {
#pragma unroll
        for (int c = 0; c < Cols; ++c) acc[c] += __shfl_xor(acc[c], off, 32);
    }
    if (lane_in_group == 0 && valid) {
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            const std::uint64_t idx = static_cast<std::uint64_t>(token_base + c) * n + row;
            store_a8<Mode>(acc[c], idx, out_f32, out_bf16, residual);
        }
    }
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// Fused decode A8 GEMV (T=1, k=2048): two or three weight matrices share one activation
// LDS load and one launch, matching the A16 fused tile mapping and mode conventions.
// ---------------------------------------------------------------------------
template <int Mode0, int Mode1, int Mode2>
__launch_bounds__(256) __global__ void linear_a8_gemv_fused_kernel(
    const std::uint8_t* __restrict__ w0, int n0, const std::uint8_t* __restrict__ w1, int n1,
    const std::uint8_t* __restrict__ w2, int n2, float* __restrict__ o0f,
    std::uint16_t* __restrict__ o0h, float* __restrict__ o1f, std::uint16_t* __restrict__ o1h,
    float* __restrict__ o2f, std::uint16_t* __restrict__ o2h, const std::int8_t* __restrict__ x_i8,
    const float* __restrict__ scales, const std::int32_t* __restrict__ sums,
    const std::int32_t* __restrict__ token_flags, const float* __restrict__ x_f32, int rb0,
    int rb1, int total_rb, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    constexpr int Group = 16;
    constexpr int NB = 16;
    constexpr int kRowsPerBlock = 256 / Group;
    constexpr std::uint64_t kRowBytes = static_cast<std::uint64_t>(NB) * 28ull;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane_in_group = tid & (Group - 1);
    const int group_in_block = tid / Group;
    const bool fallback = token_any_flag<NB>(token_flags, 0, 2048);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    std::int8_t* xi_lds = reinterpret_cast<std::int8_t*>(smem_raw);
    constexpr int kXiBytes = NB * kA8BlockBytes;
    float* sc_lds = reinterpret_cast<float*>(smem_raw + ((kXiBytes + 15) & ~15));
    std::int32_t* sm_lds = reinterpret_cast<std::int32_t*>(
        smem_raw + ((kXiBytes + 15) & ~15) + 64 * 4);

    auto select_tile = [&](int tile, const std::uint8_t*& wm, int& nm, int& lt, int& m) {
        wm = w0;
        nm = n0;
        lt = tile;
        m = 0;
        if (tile >= rb0) {
            if (tile < rb0 + rb1) {
                wm = w1;
                nm = n1;
                lt = tile - rb0;
                m = 1;
            } else {
                wm = w2;
                nm = n2;
                lt = tile - rb0 - rb1;
                m = 2;
            }
        }
    };
    auto store_tile = [&](int m, int row, float total) {
        if (m == 0)
            store_a8<Mode0>(total, row, o0f, o0h, nullptr);
        else if (m == 1)
            store_a8<Mode1>(total, row, o1f, o1h, nullptr);
        else
            store_a8<Mode2>(total, row, o2f, o2h, nullptr);
    };

    if (fallback) {
        for (int tile = static_cast<int>(blockIdx.x); tile < total_rb;
             tile += static_cast<int>(gridDim.x)) {
            const std::uint8_t* wm;
            int nm, lt, m;
            select_tile(tile, wm, nm, lt, m);
            int row = lt * kRowsPerBlock + group_in_block;
            const bool valid = row < nm;
            if (!valid) row = nm - 1;
            const std::uint8_t* wrow = wm + static_cast<std::uint64_t>(row) * kRowBytes;
            float total = 0.0f;
            if (lane_in_group < NB) {
                total = fallback_block_dot(wrow + static_cast<std::uint64_t>(lane_in_group) * 28ull,
                                           x_f32 + lane_in_group * 128);
            }
#pragma unroll
            for (int off = 1; off < Group; off <<= 1) total += __shfl_xor(total, off, 32);
            if (lane_in_group == 0 && valid) store_tile(m, row, total);
        }
        trace_slot_end(trace_slot, trace_block_end);
        return;
    }

    // 128 uint4 blocks = 16*8; first 128 threads copy one each.
    if (tid < NB * 8) {
        const int b = tid >> 3;
        const int j = tid & 7;
        reinterpret_cast<uint4*>(xi_lds + b * kA8BlockBytes)[j] =
            reinterpret_cast<const uint4*>(x_i8 + b * 128)[j];
    }
    if (tid < 64) {
        sc_lds[tid] = scales[tid];
        sm_lds[tid] = sums[tid];
    }
    __syncthreads();

    const std::int8_t* xbase = xi_lds + lane_in_group * kA8BlockBytes;
    const float* scbase = sc_lds + lane_in_group * 4;
    const std::int32_t* sumbase = sm_lds + lane_in_group * 4;

    for (int tile = static_cast<int>(blockIdx.x); tile < total_rb;
         tile += static_cast<int>(gridDim.x)) {
        const std::uint8_t* wm;
        int nm, lt, m;
        select_tile(tile, wm, nm, lt, m);
        int row = lt * kRowsPerBlock + group_in_block;
        const bool valid = row < nm;
        if (!valid) row = nm - 1;
        const std::uint8_t* wrow = wm + static_cast<std::uint64_t>(row) * kRowBytes;
        float total = 0.0f;
        if (lane_in_group < NB) {
            std::uint32_t wcur[7];
            load_words7(wrow + static_cast<std::uint64_t>(lane_in_group) * 28ull, wcur);
            block_a8_cols1_2chain(wcur, xbase, scbase, sumbase, total);
        }
#pragma unroll
        for (int off = 1; off < Group; off <<= 1) total += __shfl_xor(total, off, 32);
        if (lane_in_group == 0 && valid) store_tile(m, row, total);
    }
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------
template <int Group, int Mode, int NB>
void launch_a8_gemv_nb(const std::uint8_t* w, int n, int k, const std::int8_t* x_i8,
                       const float* scales, const std::int32_t* sums,
                       const std::int32_t* token_flags, const float* x_f32, float* out_f32,
                       std::uint16_t* out_bf16, std::uint16_t* residual, hipStream_t stream) {
    constexpr int kRowsPerBlock = 256 / Group;
    const int row_blocks = (n + kRowsPerBlock - 1) / kRowsPerBlock;
    const int nb = (NB > 0) ? NB : (k / 128);
    const int slices = k >> 5;
    const std::size_t xi_bytes = static_cast<std::size_t>(nb) * kA8BlockBytes;
    const std::size_t smem = ((xi_bytes + 15) & ~15) +
                             static_cast<std::size_t>(slices) * 4 * 2;
    if (smem > 65536) throw std::invalid_argument("a8: GEMV shared memory exceeds LDS");
    const int grid_x = std::min(row_blocks, 256);
    static const std::string kname =
        "linear_a8_gemv_kernel<G" + std::to_string(Group) + ",M" + std::to_string(Mode) +
        ",NB" + std::to_string(NB) + ">";
    const std::uint64_t flags = static_cast<std::uint64_t>((k / 512) > 0 ? (k / 512) : 1) * 4ull;
    const std::uint64_t act = static_cast<std::uint64_t>(k) + (k / 32) * 8ull + flags;
    const std::uint64_t outb = static_cast<std::uint64_t>(n) * (Mode == 0 ? 4ull : 2ull);
    const std::uint64_t resread = Mode == 2 ? static_cast<std::uint64_t>(n) * 2ull : 0ull;
    const std::uint64_t rb = static_cast<std::uint64_t>(n) * nb * 28ull + act + resread;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        kname.c_str(), grid_x, 1, 1, 256, 1, 1, static_cast<unsigned>(smem), rb, outb);
    linear_a8_gemv_kernel<Group, Mode, NB><<<grid_x, 256, smem, stream>>>(
        w, n, k, x_i8, scales, sums, token_flags, x_f32, out_f32, out_bf16, residual, row_blocks, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
}

template <int Group, int Mode>
void launch_a8_gemv(const std::uint8_t* w, int n, int k, const std::int8_t* x_i8,
                    const float* scales, const std::int32_t* sums,
                    const std::int32_t* token_flags, const float* x_f32, float* out_f32,
                    std::uint16_t* out_bf16, std::uint16_t* residual, hipStream_t stream) {
    if (k == 2048)
        launch_a8_gemv_nb<Group, Mode, 16>(w, n, k, x_i8, scales, sums, token_flags, x_f32,
                                           out_f32, out_bf16, residual, stream);
    else if (k == 6144)
        launch_a8_gemv_nb<Group, Mode, 48>(w, n, k, x_i8, scales, sums, token_flags, x_f32,
                                           out_f32, out_bf16, residual, stream);
    else
        launch_a8_gemv_nb<Group, Mode, 0>(w, n, k, x_i8, scales, sums, token_flags, x_f32,
                                          out_f32, out_bf16, residual, stream);
}

template <int Group, int Mode, int Cols, int NB>
void launch_a8_gemm_nb(const std::uint8_t* w, int n, int k, const std::int8_t* x_i8,
                       const float* scales, const std::int32_t* sums,
                       const std::int32_t* token_flags, const float* x_f32, int tiles,
                       int token_offset, float* out_f32, std::uint16_t* out_bf16,
                       std::uint16_t* residual, hipStream_t stream) {
    constexpr int kRowsPerBlock = 256 / Group;
    const std::size_t xi_bytes = static_cast<std::size_t>(Cols) * Group * kA8BlockBytes;
    const std::size_t smem = ((xi_bytes + 15) & ~15) +
                             static_cast<std::size_t>(Cols) * Group * 4 * 2 * sizeof(float);
    if (smem > 65536) throw std::invalid_argument("a8: GEMM shared memory exceeds LDS");
    const int nb = (NB > 0) ? NB : (k / 128);
    dim3 grid(static_cast<unsigned>((n + kRowsPerBlock - 1) / kRowsPerBlock),
              static_cast<unsigned>(tiles), 1);
    static const std::string kname =
        "linear_a8_gemm_kernel<G" + std::to_string(Group) + ",M" + std::to_string(Mode) +
        ",C" + std::to_string(Cols) + ",NB" + std::to_string(NB) + ">";
    const std::uint64_t tok = static_cast<std::uint64_t>(tiles) * Cols;
    const std::uint64_t flags = static_cast<std::uint64_t>((k / 512) > 0 ? (k / 512) : 1) * 4ull;
    const std::uint64_t act = tok * (static_cast<std::uint64_t>(k) + (k / 32) * 8ull + flags);
    const std::uint64_t outb = tok * static_cast<std::uint64_t>(n) * (Mode == 0 ? 4ull : 2ull);
    const std::uint64_t resread = Mode == 2 ? tok * static_cast<std::uint64_t>(n) * 2ull : 0ull;
    const std::uint64_t rb = static_cast<std::uint64_t>(n) * nb * 28ull *
                                 static_cast<std::uint64_t>(tiles) +
                             act + resread;
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        kname.c_str(), grid.x, grid.y, grid.z, 256, 1, 1, static_cast<unsigned>(smem), rb, outb);
    linear_a8_gemm_kernel<Group, Mode, Cols, NB><<<grid, 256, smem, stream>>>(
        w, n, k, x_i8, scales, sums, token_flags, x_f32, token_offset, out_f32, out_bf16,
        residual, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
}

template <int Group, int Mode, int Cols>
void launch_a8_gemm(const std::uint8_t* w, int n, int k, const std::int8_t* x_i8,
                    const float* scales, const std::int32_t* sums,
                    const std::int32_t* token_flags, const float* x_f32, int tiles,
                    int token_offset, float* out_f32, std::uint16_t* out_bf16,
                    std::uint16_t* residual, hipStream_t stream) {
    if (k == 2048)
        launch_a8_gemm_nb<Group, Mode, Cols, 16>(w, n, k, x_i8, scales, sums, token_flags, x_f32,
                                                  tiles, token_offset, out_f32, out_bf16, residual,
                                                  stream);
    else if (k == 6144)
        launch_a8_gemm_nb<Group, Mode, Cols, 48>(w, n, k, x_i8, scales, sums, token_flags, x_f32,
                                                  tiles, token_offset, out_f32, out_bf16, residual,
                                                  stream);
    else
        launch_a8_gemm_nb<Group, Mode, Cols, 0>(w, n, k, x_i8, scales, sums, token_flags, x_f32,
                                                 tiles, token_offset, out_f32, out_bf16, residual,
                                                 stream);
}

template <int Group, int Mode, int MaxCols>
void a8_dispatch_impl(const std::uint8_t* w, int n, int k, const std::int8_t* x_i8,
                      const float* scales, const std::int32_t* sums,
                      const std::int32_t* token_flags, const float* x_f32, int tokens,
                      float* out_f32, std::uint16_t* out_bf16, std::uint16_t* residual,
                      hipStream_t stream) {
    int offset = 0;
    if constexpr (MaxCols >= 16) {
        if (tokens - offset >= 16) {
            const int tiles = (tokens - offset) / 16;
            launch_a8_gemm<Group, Mode, 16>(w, n, k, x_i8, scales, sums, token_flags, x_f32,
                                             tiles, offset, out_f32, out_bf16, residual, stream);
            offset += tiles * 16;
        }
    }
    if constexpr (MaxCols >= 8) {
        if (tokens - offset >= 8) {
            const int tiles = (tokens - offset) / 8;
            launch_a8_gemm<Group, Mode, 8>(w, n, k, x_i8, scales, sums, token_flags, x_f32,
                                            tiles, offset, out_f32, out_bf16, residual, stream);
            offset += tiles * 8;
        }
    }
    if constexpr (MaxCols >= 4) {
        if (tokens - offset >= 4) {
            const int tiles = (tokens - offset) / 4;
            launch_a8_gemm<Group, Mode, 4>(w, n, k, x_i8, scales, sums, token_flags, x_f32,
                                            tiles, offset, out_f32, out_bf16, residual, stream);
            offset += tiles * 4;
        }
    }
    if constexpr (MaxCols >= 2) {
        if (tokens - offset >= 2) {
            const int tiles = (tokens - offset) / 2;
            launch_a8_gemm<Group, Mode, 2>(w, n, k, x_i8, scales, sums, token_flags, x_f32,
                                            tiles, offset, out_f32, out_bf16, residual, stream);
            offset += tiles * 2;
        }
    }
    if (tokens - offset > 0) {
        const std::size_t o = static_cast<std::size_t>(offset) * n;
        const std::size_t xo = static_cast<std::size_t>(offset) * k;
        const std::size_t so = static_cast<std::size_t>(offset) * (k >> 5);
        launch_a8_gemv<Group, Mode>(w, n, k, x_i8 + xo, scales + so, sums + so,
                                    token_flags + offset * (k / 512), x_f32 + xo,
                                    out_f32 ? out_f32 + o : nullptr,
                                    out_bf16 ? out_bf16 + o : nullptr,
                                    residual ? residual + o : nullptr, stream);
    }
}

template <int Mode0, int Mode1, int Mode2>
void launch_a8_fused(const std::uint8_t* w0, int n0, const std::uint8_t* w1, int n1,
                     const std::uint8_t* w2, int n2, float* o0f, std::uint16_t* o0h, float* o1f,
                     std::uint16_t* o1h, float* o2f, std::uint16_t* o2h, const std::int8_t* x_i8,
                     const float* scales, const std::int32_t* sums,
                     const std::int32_t* token_flags, const float* x_f32, hipStream_t stream) {
    constexpr std::uint64_t kRowBytes = 16ull * 28ull;
    const int rb0 = n0 / 16;
    const int rb1 = n1 / 16;
    const int rb2 = n2 / 16;
    const int total_rb = rb0 + rb1 + rb2;
    constexpr std::size_t kSmem = ((16 * kA8BlockBytes + 15) & ~15) + 64 * 4 * 2;
    int grid_x = std::min(total_rb, 256);
    static const std::string kname = "linear_a8_gemv_fused_kernel<M" + std::to_string(Mode0) +
                                     ",M" + std::to_string(Mode1) + ",M" +
                                     std::to_string(Mode2) + ">";
    const std::uint64_t wbytes = static_cast<std::uint64_t>(n0 + n1 + n2) * kRowBytes;
    const std::uint64_t act = 2048ull + 64ull * 8ull + 4ull;
    const std::uint64_t outb =
        static_cast<std::uint64_t>(n0) * (Mode0 == 0 ? 4ull : 2ull) +
        static_cast<std::uint64_t>(n1) * (Mode1 == 0 ? 4ull : 2ull) +
        static_cast<std::uint64_t>(n2) * (Mode2 == 0 ? 4ull : 2ull);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        kname.c_str(), grid_x, 1, 1, 256, 1, 1, static_cast<unsigned>(kSmem), wbytes + act, outb);
    linear_a8_gemv_fused_kernel<Mode0, Mode1, Mode2><<<grid_x, 256, kSmem, stream>>>(
        w0, n0, w1, n1, w2, n2, o0f, o0h, o1f, o1h, o2f, o2h, x_i8, scales, sums, token_flags,
        x_f32, rb0, rb1, total_rb, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
}

template <int Mode>
void linear_a8_impl(const void* weight_ptq_dev, int n, int k, const std::int8_t* x_i8,
                    const float* scales, const std::int32_t* sums,
                    const std::int32_t* token_flags, const float* x_f32, int tokens,
                    float* out_f32, std::uint16_t* out_bf16, std::uint16_t* residual,
                    int lanes_per_row, hipStream_t stream) {
    const auto* w = static_cast<const std::uint8_t*>(weight_ptq_dev);
    if (tokens == 1) {
        if (lanes_per_row == 16)
            launch_a8_gemv<16, Mode>(w, n, k, x_i8, scales, sums, token_flags, x_f32, out_f32,
                                     out_bf16, residual, stream);
        else
            launch_a8_gemv<8, Mode>(w, n, k, x_i8, scales, sums, token_flags, x_f32, out_f32,
                                    out_bf16, residual, stream);
        NINFER_HIP_CHECK(hipGetLastError());
        return;
    }
    a8_dispatch_impl<4, Mode, 4>(w, n, k, x_i8, scales, sums, token_flags, x_f32, tokens,
                                  out_f32, out_bf16, residual, stream);
    NINFER_HIP_CHECK(hipGetLastError());
}

} // namespace

void a8_prepare(const float* x_f32, int tokens, int k, std::int8_t* codes, float* scales,
                std::int32_t* sums, std::int32_t* token_flags, hipStream_t stream) {
    if (!x_f32 || !codes || !scales || !sums || !token_flags || tokens <= 0 || k <= 0 ||
        k % 32 != 0)
        throw std::invalid_argument("a8_prepare: invalid geometry");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * k * 4ull;
    const int fb = (k / 512) > 0 ? (k / 512) : 1;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) *
                             (static_cast<std::uint64_t>(k) + (k / 32) * 8ull +
                              static_cast<std::uint64_t>(fb) * 4ull);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "a8_prepare_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0, rb, wb);
    a8_prepare_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        x_f32, tokens, k, codes, scales, sums, token_flags, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void linear_ptq_a8_f32(const void* weight_ptq_dev, int n, int k, const std::int8_t* x_i8,
                       const float* scales, const std::int32_t* sums,
                       const std::int32_t* token_flags, int tokens, const float* x_f32_original,
                       float* out_f32, int lanes_per_row, hipStream_t stream) {
    if (!weight_ptq_dev || !x_i8 || !scales || !sums || !token_flags || !x_f32_original ||
        !out_f32 || n <= 0 || k <= 0 || k % 128 != 0 || tokens <= 0)
        throw std::invalid_argument("linear_ptq_a8_f32: invalid geometry");
    linear_a8_impl<0>(weight_ptq_dev, n, k, x_i8, scales, sums, token_flags, x_f32_original,
                      tokens, out_f32, nullptr, nullptr, lanes_per_row, stream);
}

void linear_ptq_a8_bf16(const void* weight_ptq_dev, int n, int k, const std::int8_t* x_i8,
                        const float* scales, const std::int32_t* sums,
                        const std::int32_t* token_flags, int tokens,
                        const float* x_f32_original, std::uint16_t* out_bf16,
                        int lanes_per_row, hipStream_t stream) {
    if (!weight_ptq_dev || !x_i8 || !scales || !sums || !token_flags || !x_f32_original ||
        !out_bf16 || n <= 0 || k <= 0 || k % 128 != 0 || tokens <= 0)
        throw std::invalid_argument("linear_ptq_a8_bf16: invalid geometry");
    linear_a8_impl<1>(weight_ptq_dev, n, k, x_i8, scales, sums, token_flags, x_f32_original,
                      tokens, nullptr, out_bf16, nullptr, lanes_per_row, stream);
}

void linear_ptq_a8_add_bf16(const void* weight_ptq_dev, int n, int k, const std::int8_t* x_i8,
                            const float* scales, const std::int32_t* sums,
                            const std::int32_t* token_flags, int tokens,
                            const float* x_f32_original, std::uint16_t* residual_bf16,
                            int lanes_per_row, hipStream_t stream) {
    if (!weight_ptq_dev || !x_i8 || !scales || !sums || !token_flags || !x_f32_original ||
        !residual_bf16 || n <= 0 || k <= 0 || k % 128 != 0 || tokens <= 0)
        throw std::invalid_argument("linear_ptq_a8_add_bf16: invalid geometry");
    linear_a8_impl<2>(weight_ptq_dev, n, k, x_i8, scales, sums, token_flags, x_f32_original,
                      tokens, nullptr, nullptr, residual_bf16, lanes_per_row, stream);
}


void linear_ptq_a8_gemv_fused(const void* w0, int n0, float* o0f, std::uint16_t* o0h, int mode0,
                              const void* w1, int n1, float* o1f, std::uint16_t* o1h, int mode1,
                              const void* w2, int n2, float* o2f, std::uint16_t* o2h, int mode2,
                              const std::int8_t* x_i8, const float* scales,
                              const std::int32_t* sums, const std::int32_t* token_flags,
                              int tokens, const float* x_f32_original, int lanes_per_row,
                              hipStream_t stream) {
    if (!w0 || !w1 || !x_i8 || !scales || !sums || !token_flags || !x_f32_original ||
        tokens != 1 || n0 <= 0 || n0 % 16 != 0 || n1 <= 0 || n1 % 16 != 0)
        throw std::invalid_argument("linear_ptq_a8_gemv_fused: invalid geometry");
    if (n2 > 0 && (!w2 || n2 % 16 != 0))
        throw std::invalid_argument("linear_ptq_a8_gemv_fused: invalid third geometry");
    if (lanes_per_row != 16)
        throw std::invalid_argument("linear_ptq_a8_gemv_fused: requires lanes_per_row=16");
    const auto* a = static_cast<const std::uint8_t*>(w0);
    const auto* b = static_cast<const std::uint8_t*>(w1);
    const auto* c = static_cast<const std::uint8_t*>(w2);
    if (n2 == 0) {
        if (mode0 == 0 && mode1 == 0)
            launch_a8_fused<0, 0, 0>(a, n0, b, n1, nullptr, 0, o0f, o0h, o1f, o1h, nullptr,
                                     nullptr, x_i8, scales, sums, token_flags, x_f32_original,
                                     stream);
        else if (mode0 == 0 && mode1 == 1)
            launch_a8_fused<0, 1, 0>(a, n0, b, n1, nullptr, 0, o0f, o0h, o1f, o1h, nullptr,
                                     nullptr, x_i8, scales, sums, token_flags, x_f32_original,
                                     stream);
        else if (mode0 == 1 && mode1 == 1)
            launch_a8_fused<1, 1, 0>(a, n0, b, n1, nullptr, 0, o0f, o0h, o1f, o1h, nullptr,
                                     nullptr, x_i8, scales, sums, token_flags, x_f32_original,
                                     stream);
        else
            throw std::invalid_argument("linear_ptq_a8_gemv_fused: unsupported mode pair");
    } else {
        if (mode0 != 1 || mode1 != 1 || mode2 != 1)
            throw std::invalid_argument("linear_ptq_a8_gemv_fused: third matrix requires BF16");
        launch_a8_fused<1, 1, 1>(a, n0, b, n1, c, n2, o0f, o0h, o1f, o1h, o2f, o2h, x_i8, scales,
                                 sums, token_flags, x_f32_original, stream);
    }
    NINFER_HIP_CHECK(hipGetLastError());
}

} // namespace rocminfer::engine::ops
