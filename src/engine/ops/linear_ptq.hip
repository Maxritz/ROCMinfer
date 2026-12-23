#include "engine/ops/kernels.h"
#include "engine/ops/device_math.cuh"
#include "engine/core/hip_check.h"
#include "engine/core/trace_device.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <stdexcept>

namespace rocminfer::engine::ops {
namespace {
using namespace dev;

// ---------------------------------------------------------------------------
// PTQ1_0 decode: Walk + 81-entry shared float4 LUT.
//
// One 128-value block is 28 bytes = 7 aligned dwords. bytes [0,24) hold 120 base-3
// values (16 bytes for channels [0,80), 8 bytes for [80,120)); low two bytes of
// dword 6 hold channels [120,128); high half of dword 6 is the FP16 block scale.
//
// A Walk keeps four packed bytes as two 16-bit lanes, multiplies by 3 and extracts
// the high byte of each lane, yielding four channel-contiguous digits {0,1,2}:
//   qs[0..15] word g, layer t -> channels 16*t + 4*g .. +3   (t=0..4, g=0..3)
//   qs[16..23] word g, layer t -> channels 80 + 8*t + 4*g .. +3 (t=0..4, g=0..1)
//   qh bytes 24,25 paired layers (0,1) and (2,3) -> channels 120..127
//
// ((digits * 0x0103091B) >> 24) is exact base-3 index d0+3*d1+9*d2+27*d3 in [0,80].
// LUT[index] holds the four signed FP32 trit weights {-1,0,+1}. Channel order stays
// sequential and per-block accumulation order is unchanged, so the A16-exact route
// matches the scalar FP32-FMA kernel bit-for-bit.
// ---------------------------------------------------------------------------

struct Walk {
    std::uint32_t lo;
    std::uint32_t hi;
};

__device__ __forceinline__ Walk walk_start(std::uint32_t word) {
    Walk w;
    w.lo = __builtin_amdgcn_perm(0u, word, 0x04010400u); // bytes [w0,0,w1,0]
    w.hi = __builtin_amdgcn_perm(0u, word, 0x04030402u); // bytes [w2,0,w3,0]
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
    return __builtin_amdgcn_perm(hi, lo, 0x07050301u); // [lo.b1,lo.b3,hi.b1,hi.b3]
}

__device__ __forceinline__ std::uint32_t trit_lut_index(std::uint32_t digits) {
    return (digits * 0x0103091Bu) >> 24u;
}

__device__ __forceinline__ void init_trit_lut(float4* lut) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 81) {
        const int d0 = tid % 3;
        const int d1 = (tid / 3) % 3;
        const int d2 = (tid / 9) % 3;
        const int d3 = (tid / 27) % 3;
        lut[tid] = make_float4(static_cast<float>(d0 - 1), static_cast<float>(d1 - 1),
                               static_cast<float>(d2 - 1), static_cast<float>(d3 - 1));
    }
}

__device__ __forceinline__ float4 lut4(const float4* __restrict__ lut, std::uint32_t digits) {
    return lut[trit_lut_index(digits)];
}

// Padded activation block stride in LDS: a float4 at block q starts at bank
// (4*q + offset) mod 32, so 8 block owners cover all 32 banks and 16 owners take
// the optimal two cycles per 128-bit warp read.
constexpr int kLdsBlockFloats = 132;

template <int Mode>
__device__ __forceinline__ void store_scalar(float value, std::uint64_t idx,
                                             float* out_f32, std::uint16_t* out_bf16,
                                             std::uint16_t* residual) {
    if constexpr (Mode == 0) {
        out_f32[idx] = value;
    } else if constexpr (Mode == 1) {
        out_bf16[idx] = f32_to_bf16_rne(value);
    } else {
        const float old = bf16_to_f32(residual[idx]);
        residual[idx] = f32_to_bf16_rne(value + old);
    }
}

// ---------------------------------------------------------------------------
// Single-token GEMV (T=1): one CTA stages the activation row into padded LDS once,
// then grid-strides over row tiles so the tied head amortizes the copy.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void fma4_lds(float& acc, const float4& wv, const float* xptr) {
    const float4 x = *reinterpret_cast<const float4*>(xptr);
    acc = fmaf(wv.x, x.x, acc);
    acc = fmaf(wv.y, x.y, acc);
    acc = fmaf(wv.z, x.z, acc);
    acc = fmaf(wv.w, x.w, acc);
}

__device__ __forceinline__ float block_dot_a16_lds(const std::uint32_t (&w)[7],
                                                   const float4* __restrict__ lut,
                                                   const float* __restrict__ xb) {
    float acc = 0.0f;
    Walk q0 = walk_start(w[0]);
    Walk q1 = walk_start(w[1]);
    Walk q2 = walk_start(w[2]);
    Walk q3 = walk_start(w[3]);
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const std::uint32_t d0 = (t == 4) ? walk_next<true>(q0) : walk_next<false>(q0);
        const std::uint32_t d1 = (t == 4) ? walk_next<true>(q1) : walk_next<false>(q1);
        const std::uint32_t d2 = (t == 4) ? walk_next<true>(q2) : walk_next<false>(q2);
        const std::uint32_t d3 = (t == 4) ? walk_next<true>(q3) : walk_next<false>(q3);
        const float4 v0 = lut4(lut, d0);
        const float4 v1 = lut4(lut, d1);
        const float4 v2 = lut4(lut, d2);
        const float4 v3 = lut4(lut, d3);
        const int base = t * 16;
        fma4_lds(acc, v0, xb + base + 0);
        fma4_lds(acc, v1, xb + base + 4);
        fma4_lds(acc, v2, xb + base + 8);
        fma4_lds(acc, v3, xb + base + 12);
    }
    Walk q4 = walk_start(w[4]);
    Walk q5 = walk_start(w[5]);
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const std::uint32_t d4 = (t == 4) ? walk_next<true>(q4) : walk_next<false>(q4);
        const std::uint32_t d5 = (t == 4) ? walk_next<true>(q5) : walk_next<false>(q5);
        const float4 v4 = lut4(lut, d4);
        const float4 v5 = lut4(lut, d5);
        const int base = 80 + t * 8;
        fma4_lds(acc, v4, xb + base + 0);
        fma4_lds(acc, v5, xb + base + 4);
    }
    std::uint32_t h = __builtin_amdgcn_perm(0u, w[6], 0x04010400u);
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const std::uint32_t m0 = h * 3u;
        h = m0 & 0x00ff00ffu;
        const std::uint32_t m1 = h * 3u;
        h = m1 & 0x00ff00ffu;
        const std::uint32_t dqh = __builtin_amdgcn_perm(m1, m0, 0x07050301u);
        fma4_lds(acc, lut4(lut, dqh), xb + 120 + pair * 4);
    }
    const float d = fp16_to_f32(static_cast<std::uint16_t>(w[6] >> 16));
    return acc * d;
}

__device__ __forceinline__ void load_words7(const std::uint8_t* p, std::uint32_t (&w)[7]) {
    const unsigned int* wp = reinterpret_cast<const unsigned int*>(p);
#pragma unroll
    for (int i = 0; i < 7; ++i) w[i] = wp[i];
}

// NB = number of 128-value blocks in K (16 for K=2048, 48 for K=6144); NB==0 is
// the runtime fallback for arbitrary K multiples of 128.
template <int Group, int Mode, int NB>
__launch_bounds__(256) __global__ void linear_ptq_gemv_kernel(
    const std::uint8_t* __restrict__ weight, int n, int k, const float* __restrict__ x,
    float* __restrict__ out_f32, std::uint16_t* __restrict__ out_bf16,
    std::uint16_t* __restrict__ residual, int num_row_blocks) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float4* lut = reinterpret_cast<float4*>(smem_raw);
    float* x_lds = reinterpret_cast<float*>(smem_raw + 81 * sizeof(float4));
    init_trit_lut(lut);

    const int tid = static_cast<int>(threadIdx.x);
    const int nb = (NB > 0) ? NB : (k / 128);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (NB > 0) {
        // Each warp copies one 128-float block (32 float4) per pass; batch all loads
        // before the shared stores so the CTA pays one global latency, not NB/8.
        constexpr int kIters = NB / 8;
        uint4 vals[kIters];
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int b = warp + it * 8;
            vals[it] = reinterpret_cast<const uint4*>(x)[b * 32 + lane];
        }
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int b = warp + it * 8;
            reinterpret_cast<uint4*>(x_lds + b * kLdsBlockFloats)[lane] = vals[it];
        }
    } else {
        const int total_vec = nb * 32;
        for (int i = tid; i < total_vec; i += 256) {
            const int b = i >> 5;
            const int j = i & 31;
            reinterpret_cast<uint4*>(x_lds + b * kLdsBlockFloats)[j] =
                reinterpret_cast<const uint4*>(x)[i];
        }
    }
    __syncthreads();

    constexpr int kRowsPerBlock = 256 / Group;
    const int lane_in_group = tid % Group;
    const int group_in_block = tid / Group;
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(nb) * 28ull;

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
                total += block_dot_a16_lds(wcur, lut, x_lds + b * kLdsBlockFloats);
                if (bnext < nb) {
#pragma unroll
                    for (int i = 0; i < 7; ++i) wcur[i] = wnext[i];
                }
            }
        }
#pragma unroll
        for (int off = 1; off < Group; off <<= 1)
            total += __shfl_xor(total, off, 32);
        if (lane_in_group == 0 && valid) store_scalar<Mode>(total, row, out_f32, out_bf16, residual);
    }
}

// ---------------------------------------------------------------------------
// Multi-token GEMM: full Cols-token tiles. Each CTA stages Group activation blocks
// for all Cols tokens into padded LDS and reuses each decoded weight chunk across
// all Cols tokens.
// ---------------------------------------------------------------------------

template <int Cols>
__device__ __forceinline__ void chunk_accumulate_lds(const float4& wv,
                                                     const float* __restrict__ xbase,
                                                     int token_stride_floats, int offset,
                                                     float (&part)[Cols]) {
    float4 xv[Cols];
#pragma unroll
    for (int c = 0; c < Cols; ++c)
        xv[c] = *reinterpret_cast<const float4*>(xbase + c * token_stride_floats + offset);
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
        part[c] = fmaf(wv.x, xv[c].x, part[c]);
        part[c] = fmaf(wv.y, xv[c].y, part[c]);
        part[c] = fmaf(wv.z, xv[c].z, part[c]);
        part[c] = fmaf(wv.w, xv[c].w, part[c]);
    }
}

template <int Cols>
__device__ __forceinline__ void block_accumulate_cols_lds(const std::uint32_t (&w)[7],
                                                          const float4* __restrict__ lut,
                                                          const float* __restrict__ xbase,
                                                          int token_stride_floats,
                                                          float (&acc)[Cols]) {
    float part[Cols];
#pragma unroll
    for (int c = 0; c < Cols; ++c) part[c] = 0.0f;
    Walk q0 = walk_start(w[0]);
    Walk q1 = walk_start(w[1]);
    Walk q2 = walk_start(w[2]);
    Walk q3 = walk_start(w[3]);
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const std::uint32_t d0 = (t == 4) ? walk_next<true>(q0) : walk_next<false>(q0);
        const std::uint32_t d1 = (t == 4) ? walk_next<true>(q1) : walk_next<false>(q1);
        const std::uint32_t d2 = (t == 4) ? walk_next<true>(q2) : walk_next<false>(q2);
        const std::uint32_t d3 = (t == 4) ? walk_next<true>(q3) : walk_next<false>(q3);
        const int base = t * 16;
        chunk_accumulate_lds<Cols>(lut4(lut, d0), xbase, token_stride_floats, base + 0, part);
        chunk_accumulate_lds<Cols>(lut4(lut, d1), xbase, token_stride_floats, base + 4, part);
        chunk_accumulate_lds<Cols>(lut4(lut, d2), xbase, token_stride_floats, base + 8, part);
        chunk_accumulate_lds<Cols>(lut4(lut, d3), xbase, token_stride_floats, base + 12, part);
    }
    Walk q4 = walk_start(w[4]);
    Walk q5 = walk_start(w[5]);
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const std::uint32_t d4 = (t == 4) ? walk_next<true>(q4) : walk_next<false>(q4);
        const std::uint32_t d5 = (t == 4) ? walk_next<true>(q5) : walk_next<false>(q5);
        const int base = 80 + t * 8;
        chunk_accumulate_lds<Cols>(lut4(lut, d4), xbase, token_stride_floats, base + 0, part);
        chunk_accumulate_lds<Cols>(lut4(lut, d5), xbase, token_stride_floats, base + 4, part);
    }
    std::uint32_t h = __builtin_amdgcn_perm(0u, w[6], 0x04010400u);
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const std::uint32_t m0 = h * 3u;
        h = m0 & 0x00ff00ffu;
        const std::uint32_t m1 = h * 3u;
        h = m1 & 0x00ff00ffu;
        const std::uint32_t dqh = __builtin_amdgcn_perm(m1, m0, 0x07050301u);
        chunk_accumulate_lds<Cols>(lut4(lut, dqh), xbase, token_stride_floats, 120 + pair * 4,
                                   part);
    }
    const float d = fp16_to_f32(static_cast<std::uint16_t>(w[6] >> 16));
#pragma unroll
    for (int c = 0; c < Cols; ++c) acc[c] += part[c] * d;
}

// NB compile-time block count for K=2048/6144, Group must be 8 for the batched
// copy mapping; NB==0 is the runtime fallback.
template <int Group, int Mode, int Cols, int NB>
__launch_bounds__(256) __global__ void linear_ptq_gemm_kernel(
    const std::uint8_t* __restrict__ weight, int n, int k, const float* __restrict__ x,
    int token_offset, float* __restrict__ out_f32, std::uint16_t* __restrict__ out_bf16,
    std::uint16_t* __restrict__ residual) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float4* lut = reinterpret_cast<float4*>(smem_raw);
    float* x_lds = reinterpret_cast<float*>(smem_raw + 81 * sizeof(float4));
    init_trit_lut(lut);

    constexpr int kRowsPerBlock = 256 / Group;
    const int token_base = token_offset + static_cast<int>(blockIdx.y) * Cols;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_in_group = tid % Group;
    const int group_in_block = tid / Group;
    int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + group_in_block;
    const bool valid = row < n;
    if (!valid) row = n - 1;
    const int nb_runtime = k / 128;
    const int nb = (NB > 0) ? NB : nb_runtime;
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(nb) * 28ull;
    const std::uint8_t* wrow = weight + static_cast<std::uint64_t>(row) * row_bytes;
    float acc[Cols];
#pragma unroll
    for (int c = 0; c < Cols; ++c) acc[c] = 0.0f;

    if constexpr (NB > 0 && (Group == 4 || Group == 8)) {
        constexpr int kGroups = NB / Group;
        constexpr int kCopyIters = Cols * Group * 32 / 256;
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
                const int c = idx / (Group * 32);
                const int rem = idx - c * (Group * 32);
                const int q = rem >> 5;
                const int j = rem & 31;
                const int b = b0 + q;
                vals[it] = *reinterpret_cast<const uint4*>(
                    x + static_cast<std::uint64_t>(token_base + c) * k + b * 128 + j * 4);
            }
#pragma unroll
            for (int it = 0; it < kCopyIters; ++it) {
                const int idx = tid + it * 256;
                const int c = idx / (Group * 32);
                const int rem = idx - c * (Group * 32);
                const int q = rem >> 5;
                const int j = rem & 31;
                *reinterpret_cast<uint4*>(x_lds + (c * Group + q) * kLdsBlockFloats + j * 4) =
                    vals[it];
            }
            __syncthreads();
            std::uint32_t wnext[7];
            if (g + 1 < kGroups) {
                load_words7(wrow + static_cast<std::uint64_t>((g + 1) * Group + lane_in_group) * 28ull,
                            wnext);
            }
            const float* xbase = x_lds + lane_in_group * kLdsBlockFloats;
            block_accumulate_cols_lds<Cols>(wcur, lut, xbase, Group * kLdsBlockFloats, acc);
            if (g + 1 < kGroups) {
#pragma unroll
                for (int i = 0; i < 7; ++i) wcur[i] = wnext[i];
            }
        }
    } else {
        const int total_vec = Cols * Group * 32;
        for (int g = 0; g * Group < nb; ++g) {
            if (g > 0) __syncthreads();
            const int b0 = g * Group;
            for (int i = tid; i < total_vec; i += 256) {
                const int c = i / (Group * 32);
                const int rem = i - c * (Group * 32);
                const int q = rem >> 5;
                const int j = rem & 31;
                const int b = b0 + q;
                if (b < nb) {
                    reinterpret_cast<uint4*>(x_lds + (c * Group + q) * kLdsBlockFloats)[j] =
                        reinterpret_cast<const uint4*>(
                            x + static_cast<std::uint64_t>(token_base + c) * k + b * 128)[j];
                }
            }
            __syncthreads();
            const int b = b0 + lane_in_group;
            if (b < nb) {
                std::uint32_t w[7];
                load_words7(wrow + static_cast<std::uint64_t>(b) * 28ull, w);
                const float* xbase = x_lds + lane_in_group * kLdsBlockFloats;
                block_accumulate_cols_lds<Cols>(w, lut, xbase, Group * kLdsBlockFloats, acc);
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
            store_scalar<Mode>(acc[c], idx, out_f32, out_bf16, residual);
        }
    }
}

template <int Group, int Mode, int NB>
void launch_gemv_nb(const std::uint8_t* w, int n, int k, const float* x, float* out_f32,
                    std::uint16_t* out_bf16, std::uint16_t* residual, hipStream_t stream) {
    constexpr int kRowsPerBlock = 256 / Group;
    const int row_blocks = (n + kRowsPerBlock - 1) / kRowsPerBlock;
    const int nb = (NB > 0) ? NB : (k / 128);
    const std::size_t smem = 81 * sizeof(float4) +
                             static_cast<std::size_t>(nb) * kLdsBlockFloats * sizeof(float);
    if (smem > 65536) throw std::invalid_argument("linear_ptq: staged activation exceeds LDS");
    const int grid_x = std::min(row_blocks, 256);
    linear_ptq_gemv_kernel<Group, Mode, NB><<<grid_x, 256, smem, stream>>>(
        w, n, k, x, out_f32, out_bf16, residual, row_blocks);
}

template <int Group, int Mode>
void launch_gemv(const std::uint8_t* w, int n, int k, const float* x, float* out_f32,
                 std::uint16_t* out_bf16, std::uint16_t* residual, hipStream_t stream) {
    if (k == 2048) {
        if constexpr (Group == 8 || Group == 16)
            launch_gemv_nb<Group, Mode, 16>(w, n, k, x, out_f32, out_bf16, residual, stream);
    } else if (k == 6144) {
        if constexpr (Group == 8 || Group == 16)
            launch_gemv_nb<Group, Mode, 48>(w, n, k, x, out_f32, out_bf16, residual, stream);
    } else {
        launch_gemv_nb<Group, Mode, 0>(w, n, k, x, out_f32, out_bf16, residual, stream);
    }
}

template <int Group, int Mode, int Cols, int NB>
void launch_gemm_tiles_nb(const std::uint8_t* w, int n, int k, const float* x, int tiles,
                          int token_offset, float* out_f32, std::uint16_t* out_bf16,
                          std::uint16_t* residual, hipStream_t stream) {
    constexpr int kRowsPerBlock = 256 / Group;
    const std::size_t smem = 81 * sizeof(float4) +
                             static_cast<std::size_t>(Cols) * Group * kLdsBlockFloats *
                                 sizeof(float);
    if (smem > 65536) throw std::invalid_argument("linear_ptq: GEMM activation stage exceeds LDS");
    dim3 grid(static_cast<unsigned>((n + kRowsPerBlock - 1) / kRowsPerBlock),
              static_cast<unsigned>(tiles), 1);
    linear_ptq_gemm_kernel<Group, Mode, Cols, NB><<<grid, 256, smem, stream>>>(
        w, n, k, x, token_offset, out_f32, out_bf16, residual);
}

template <int Group, int Mode, int Cols>
void launch_gemm_tiles(const std::uint8_t* w, int n, int k, const float* x, int tiles,
                       int token_offset, float* out_f32, std::uint16_t* out_bf16,
                       std::uint16_t* residual, hipStream_t stream) {
    if (k == 2048)
        launch_gemm_tiles_nb<Group, Mode, Cols, 16>(w, n, k, x, tiles, token_offset, out_f32,
                                                    out_bf16, residual, stream);
    else if (k == 6144)
        launch_gemm_tiles_nb<Group, Mode, Cols, 48>(w, n, k, x, tiles, token_offset, out_f32,
                                                    out_bf16, residual, stream);
    else
        launch_gemm_tiles_nb<Group, Mode, Cols, 0>(w, n, k, x, tiles, token_offset, out_f32,
                                                   out_bf16, residual, stream);
}

template <int Group, int Mode>
void launch_multi_g(const std::uint8_t* w, int n, int k, const float* x_f32, int tokens,
                    float* out_f32, std::uint16_t* out_bf16, std::uint16_t* residual,
                    hipStream_t stream) {
    int offset = 0;
    if (tokens >= 8) {
        const int tiles = tokens / 8;
        launch_gemm_tiles<Group, Mode, 8>(w, n, k, x_f32, tiles, offset, out_f32, out_bf16,
                                          residual, stream);
        offset += tiles * 8;
    }
    int rem = tokens - offset;
    if (rem >= 4) {
        const int tiles = rem / 4;
        launch_gemm_tiles<Group, Mode, 4>(w, n, k, x_f32, tiles, offset, out_f32, out_bf16,
                                          residual, stream);
        offset += tiles * 4;
        rem -= tiles * 4;
    }
    if (rem >= 2) {
        const int tiles = rem / 2;
        launch_gemm_tiles<Group, Mode, 2>(w, n, k, x_f32, tiles, offset, out_f32, out_bf16,
                                          residual, stream);
        offset += tiles * 2;
        rem -= tiles * 2;
    }
    if (rem > 0) {
        const std::size_t out_off = static_cast<std::size_t>(offset) * n;
        launch_gemv<Group, Mode>(w, n, k, x_f32 + static_cast<std::size_t>(offset) * k,
                                 out_f32 ? out_f32 + out_off : nullptr,
                                 out_bf16 ? out_bf16 + out_off : nullptr,
                                 residual ? residual + out_off : nullptr, stream);
    }
    NINFER_HIP_CHECK(hipGetLastError());
}

template <int Group, int Mode>
void launch_multi(const void* weight_ptq_dev, int n, int k, const float* x_f32, int tokens,
                  float* out_f32, std::uint16_t* out_bf16, std::uint16_t* residual,
                  hipStream_t stream) {
    const auto* w = static_cast<const std::uint8_t*>(weight_ptq_dev);
    launch_multi_g<Group, Mode>(w, n, k, x_f32, tokens, out_f32, out_bf16, residual, stream);
}

constexpr int kArgmaxBlocks = 256;
__launch_bounds__(256) __global__ void argmax_partial_kernel(
    const float* __restrict__ logits, int valid_tokens, float* __restrict__ part_val,
    std::int32_t* __restrict__ part_idx, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int chunk = (valid_tokens + kArgmaxBlocks - 1) / kArgmaxBlocks;
    const int start = blk * chunk;
    const int end = min(valid_tokens, start + chunk);
    float best = -INFINITY;
    int best_idx = 0x7fffffff;
    for (int i = start + tid; i < end; i += 256) {
        const float v = logits[i];
        if (v > best || (v == best && i < best_idx)) {
            best = v;
            best_idx = i;
        }
    }
    s_val[tid] = best;
    s_idx[tid] = best_idx;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_val[tid + stride];
            const int oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        part_val[blk] = s_val[0];
        part_idx[blk] = s_idx[0];
    }
    trace_slot_end(trace_slot, trace_block_end);
}

__launch_bounds__(256) __global__ void argmax_final_kernel(
    const float* __restrict__ part_val, const std::int32_t* __restrict__ part_idx,
    std::int32_t* __restrict__ out_token, float* __restrict__ out_value,
    std::int32_t* __restrict__ out_history, int history_slot,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    const int tid = static_cast<int>(threadIdx.x);
    const float v = part_val[tid];
    int idx = part_idx[tid];
    s_val[tid] = v;
    s_idx[tid] = idx;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_val[tid + stride];
            const int oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        *out_token = s_idx[0];
        *out_value = s_val[0];
        if (out_history != nullptr) out_history[history_slot] = s_idx[0];
    }
    trace_slot_end(trace_slot, trace_block_end);
}

} // namespace

void linear_ptq_f32(const void* weight_ptq_dev, int n, int k, const float* x_f32, int tokens,
                    float* out_f32, int lanes_per_row, hipStream_t stream) {
    if (!weight_ptq_dev || !out_f32 || n <= 0 || k <= 0 || k % 128 != 0 || tokens <= 0)
        throw std::invalid_argument("linear_ptq: invalid geometry");
    if (lanes_per_row != 8 && lanes_per_row != 16)
        throw std::invalid_argument("linear_ptq: lanes_per_row must be 8 or 16");
    if (lanes_per_row == 8)
        launch_multi<8, 0>(weight_ptq_dev, n, k, x_f32, tokens, out_f32, nullptr, nullptr, stream);
    else if (tokens == 1)
        launch_gemv<16, 0>(static_cast<const std::uint8_t*>(weight_ptq_dev), n, k, x_f32, out_f32,
                           nullptr, nullptr, stream);
    else
        launch_multi<8, 0>(weight_ptq_dev, n, k, x_f32, tokens, out_f32, nullptr, nullptr, stream);
}

void linear_ptq_bf16(const void* weight_ptq_dev, int n, int k, const float* x_f32, int tokens,
                     std::uint16_t* out_bf16, int lanes_per_row, hipStream_t stream) {
    if (!weight_ptq_dev || !out_bf16 || n <= 0 || k <= 0 || k % 128 != 0 || tokens <= 0)
        throw std::invalid_argument("linear_ptq: invalid geometry");
    if (lanes_per_row != 8 && lanes_per_row != 16)
        throw std::invalid_argument("linear_ptq: lanes_per_row must be 8 or 16");
    if (lanes_per_row == 8)
        launch_multi<8, 1>(weight_ptq_dev, n, k, x_f32, tokens, nullptr, out_bf16, nullptr, stream);
    else if (tokens == 1)
        launch_gemv<16, 1>(static_cast<const std::uint8_t*>(weight_ptq_dev), n, k, x_f32, nullptr,
                           out_bf16, nullptr, stream);
    else
        launch_multi<8, 1>(weight_ptq_dev, n, k, x_f32, tokens, nullptr, out_bf16, nullptr, stream);
}

void linear_ptq_add_bf16(const void* weight_ptq_dev, int n, int k, const float* x_f32,
                         int tokens, std::uint16_t* residual_bf16, int lanes_per_row,
                         hipStream_t stream) {
    if (!weight_ptq_dev || !residual_bf16 || n <= 0 || k <= 0 || k % 128 != 0 || tokens <= 0)
        throw std::invalid_argument("linear_ptq: invalid geometry");
    if (lanes_per_row != 8 && lanes_per_row != 16)
        throw std::invalid_argument("linear_ptq: lanes_per_row must be 8 or 16");
    if (lanes_per_row == 8)
        launch_multi<8, 2>(weight_ptq_dev, n, k, x_f32, tokens, nullptr, nullptr, residual_bf16,
                           stream);
    else if (tokens == 1)
        launch_gemv<16, 2>(static_cast<const std::uint8_t*>(weight_ptq_dev), n, k, x_f32, nullptr,
                           nullptr, residual_bf16, stream);
    else
        launch_multi<8, 2>(weight_ptq_dev, n, k, x_f32, tokens, nullptr, nullptr, residual_bf16,
                           stream);
}

void argmax_logits_f32(const float* logits_f32, int valid_tokens, std::int32_t* out_token,
                       float* out_value, float* scratch_val, std::int32_t* scratch_idx,
                       hipStream_t stream, std::int32_t* out_history, int history_slot) {
    if (!logits_f32 || !out_token || !out_value || !scratch_val || !scratch_idx || valid_tokens <= 0)
        throw std::invalid_argument("argmax_logits: invalid operands");
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "argmax_partial_kernel", kArgmaxBlocks, 1, 1, 256, 1, 1, 0,
        static_cast<std::uint64_t>(valid_tokens) * 4ull,
        static_cast<std::uint64_t>(kArgmaxBlocks) * 8ull);
    argmax_partial_kernel<<<kArgmaxBlocks, 256, 0, stream>>>(
        logits_f32, valid_tokens, scratch_val, scratch_idx, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "argmax_final_kernel", 1, 1, 1, 256, 1, 1, 0,
        static_cast<std::uint64_t>(kArgmaxBlocks) * 8ull, 8ull);
    argmax_final_kernel<<<1, 256, 0, stream>>>(scratch_val, scratch_idx, out_token, out_value,
                                               out_history, history_slot, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

} // namespace rocminfer::engine::ops
