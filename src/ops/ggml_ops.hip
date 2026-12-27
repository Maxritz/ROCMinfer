// Generic GGUF/GGML block-format GPU ops on native wave32 RDNA2.
#include "ops/ggml_kernels.h"
#include "ops/ggml_quant.cuh"
#include "kv/kivi_layout.cuh"
#include "ops/device_math.cuh"
#include "core/hip_check.h"
#include "core/trace_device.cuh"
#include "core/trace_slot.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <hip/hip_runtime.h>

namespace rocminfer::ops::ggml {
namespace {

using namespace dev;

struct IntRows32 {
    int p[32];
};
struct IntRows64 {
    int p[64];
};
struct PageTableRows32 {
    const std::uint64_t* p[32];
};

// Round an FP32 value to the nearest BF16 representable value (ties to even).
__device__ __forceinline__ float bf16_round_rne(float x) {
    return bf16_to_f32(f32_to_bf16_rne(x));
}

// ---------------------------------------------------------------------------
// Quantized/dense matmul, split into two native RDNA2 schedules:
//   * decode matmul (<= 8 tokens): one warp (or four warps split-K for short row counts) per
//     output row; block-32 formats decode one value per lane with coalesced loads, block-256
//     formats decode one superblock per warp.
//   * prefill tile matmul (> 8 tokens): each block stages a 256x32 activation tile in LDS and
//     each warp computes one output row for up to 32 tokens. Every weight value is decoded once
//     and broadcast across token lanes, so a weight row is read once for the whole token tile.
// ---------------------------------------------------------------------------
template <std::uint32_t Type, int NT, int SK>
__launch_bounds__(SK == 1 ? 256 : 128) __global__ void matmul_decode_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int token0, int out_stride, float* __restrict__ out,
    const int* __restrict__ x_row_ids, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr bool kStageX = SK == 1 && IsBlock32<Type>::value;
    __shared__ int s_src[NT];
    __shared__ float s_part[SK > 1 ? SK : 1][NT];
    // Mirror the IQ lookup tables used by this Type into shared memory: divergent
    // __constant__ reads serialize on AMD GPUs.
    constexpr int kTabWords = iq_table_words<Type>();
    __shared__ std::uint32_t s_iq_grid[kTabWords > 0 ? kTabWords : 1];
    __shared__ std::uint8_t s_iq_signs[128];
    __shared__ std::int8_t s_iq4nl[16];
    // With one warp per row (SK=1), eight warps in a block share the same activation rows.
    // Staging a 256-value activation strip in LDS once per block removes the 8x duplicate
    // global/L1 reads of x: 2 x 256 swizzled floats for block-32 formats.
    __shared__ float s_x[kStageX ? 2 * NT * 256 : 1];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < NT) {
        const int dst = token0 + tid;
        s_src[tid] = (dst < tokens) ? (x_row_ids ? x_row_ids[dst] : dst) : -1;
    }
    IqTables iq_tab = iq_tables_global();
    if constexpr (kTabWords > 0 || Type == kIQ4_NL || Type == kIQ4_XS) {
        iq_tab = load_iq_tables<Type>(s_iq_grid, s_iq_signs, s_iq4nl, tid, int(blockDim.x));
    }
    __syncthreads();
    int row = 0;
    int split_id = 0;
    bool row_active = true;
    if constexpr (SK == 1) {
        row = int(blockIdx.x) * 8 + warp;
        row_active = row < rows;
    } else {
        row = int(blockIdx.x);
        split_id = warp;
    }
    const float* xp[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int sr = s_src[t];
        xp[t] = sr >= 0 ? x + std::uint64_t(sr) * k : nullptr;
    }
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    if constexpr (IsRocmBlock32<Type>::value) {
        if (row_active) {
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 5;
            const std::uint8_t* wrow =
                w + std::uint64_t(row) * std::uint64_t(blocks) * kBlockBytes;
            for (int b = split_id; b < blocks; b += SK) {
                const float wv = decode32_lane<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane);
                const int kk = b * 32 + lane;
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
            }
        }
    } else if constexpr (IsBlock32<Type>::value) {
        // Process eight 32-value blocks together: four lanes cover each block (one warp spans
        // 272 contiguous weight bytes), and each lane handles eight weights. This keeps every
        // weight load in one contiguous sector range and loads activations as aligned float4s.
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 5;
        const int block_local = lane >> 2;
        const int sub = lane & 3;
        const int ngroups = (blocks + 7) >> 3;
        if constexpr (SK == 1) {
            const std::uint8_t* wrow =
                row_active ? w + std::uint64_t(row) * blocks * kBlockBytes : nullptr;
            // Swizzle the staged activation strip so each lane's two float4 reads are
            // bank-conflict-free across the warp: first half at [lane*4], second at
            // [128 + lane*4]. `tid` maps k_local = g*256 + tid -> (part, lane, j).
            const int bl_t = tid >> 5;
            const int pos_t = tid & 31;
            int swz = 0;
            if constexpr (Type == kQ8_0) {
                const int sub_t = pos_t >> 3;
                const int j_t = pos_t & 7;
                const int lm = bl_t * 4 + sub_t;
                swz = ((j_t >= 4) ? 128 : 0) + lm * 4 + (j_t & 3);
            } else {
                const int part = pos_t >= 16 ? 1 : 0;
                const int within = part ? (pos_t - 16) : pos_t;
                const int sub_t = within >> 2;
                const int j_t = within & 3;
                const int lm = bl_t * 4 + sub_t;
                swz = part * 128 + lm * 4 + j_t;
            }
            for (int g = 0; g < ngroups; ++g) {
                const int kbase_g = g * 256;
                // The single-token, non-Q8_0 path consumes the swizzled activation tile from
                // s_x, so stage it for NT == 1 as well. Previously only NT > 1 staged it,
                // leaving s_x uninitialized for Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL/MXFP4 when
                // tokens == 1 and rows >= 1024 (matmul_decode_kernel SK=1). Q8_0 reads xp
                // directly when NT == 1, so it skips the staging.
                if constexpr (NT > 1 || Type != kQ8_0) {
                    const int chunk = min(256, k - kbase_g);
                    const int curbuf = (g & 1) * NT * 256;
                    __syncthreads();
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] != nullptr)
                            s_x[curbuf + t * 256 + swz] = (tid < chunk) ? xp[t][kbase_g + tid] : 0.0f;
                    }
                    __syncthreads();
                }
                if (!row_active) continue;
                const int b = g * 8 + block_local;
                if (b >= blocks) continue;
                const std::uint8_t* blk = wrow + std::uint64_t(b) * kBlockBytes;
                if constexpr (Type == kQ8_0) {
                    const float d = detail::half_at(blk);
                    const std::uint8_t* q = blk + 2 + sub * 8;
                    const std::uint32_t qlo = detail::load_bytes<std::uint32_t>(q);
                    const std::uint32_t qhi = detail::load_bytes<std::uint32_t>(q + 4);
                    float w[8];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        w[j] = d * float(int(std::int8_t((qlo >> (8 * j)) & 0xFFu)));
                        w[j + 4] = d * float(int(std::int8_t((qhi >> (8 * j)) & 0xFFu)));
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float* xs;
                        if constexpr (NT > 1) {
                            xs = s_x + ((g & 1) * NT * 256) + t * 256 + lane * 4;
                        } else {
                            xs = xp[t] + b * 32 + sub * 8;
                        }
                        const float4 xa = *reinterpret_cast<const float4*>(xs);
                        const float4 xb = *reinterpret_cast<const float4*>(xs + (NT > 1 ? 128 : 4));
                        const float t0 = fmaf(w[0], xa.x, w[1] * xa.y);
                        const float t1 = fmaf(w[2], xa.z, w[3] * xa.w);
                        const float t2 = fmaf(w[4], xb.x, w[5] * xb.y);
                        const float t3 = fmaf(w[6], xb.z, w[7] * xb.w);
                        acc[t] += (t0 + t1) + (t2 + t3);
                    }
                } else {
                    const float d = (Type == kMXFP4) ? mxfp4_e8m0(blk[0])
                                                     : detail::half_at(blk);
                    constexpr int kQOff = (Type == kQ5_0)   ? 6
                                          : (Type == kQ5_1) ? 8
                                          : (Type == kQ4_1) ? 4
                                          : (Type == kMXFP4) ? 1
                                                             : 2;
                    const std::uint8_t* qp = blk + kQOff + sub * 4;
                    const std::uint32_t qw = detail::load_bytes<std::uint32_t>(qp);
                    float wlo[4], whi[4];
                    if constexpr (Type == kQ4_0) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = d * (float(q & 15) - 8.0f);
                            whi[j] = d * (float(q >> 4) - 8.0f);
                        }
                    } else if constexpr (Type == kQ4_1) {
                        const float m = detail::half_at(blk + 2);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = float(q & 15) * d + m;
                            whi[j] = float(q >> 4) * d + m;
                        }
                    } else if constexpr (Type == kQ5_0) {
                        const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 2);
                        const int jbase = sub * 4;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            const int lo = (q & 15) | (((qh >> (jbase + j)) & 1u) << 4);
                            const int hi = (q >> 4) | (((qh >> (jbase + j + 16)) & 1u) << 4);
                            wlo[j] = d * (float(lo) - 16.0f);
                            whi[j] = d * (float(hi) - 16.0f);
                        }
                    } else if constexpr (Type == kQ5_1) {
                        const float m = detail::half_at(blk + 2);
                        const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 4);
                        const int jbase = sub * 4;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            const int lo = (q & 15) | (((qh >> (jbase + j)) & 1u) << 4);
                            const int hi = (q >> 4) | (((qh >> (jbase + j + 16)) & 1u) << 4);
                            wlo[j] = float(lo) * d + m;
                            whi[j] = float(hi) * d + m;
                        }
                    } else if constexpr (Type == kIQ4_NL) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = d * float(kValuesIq4nl[q & 15]);
                            whi[j] = d * float(kValuesIq4nl[q >> 4]);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = nvfp4_e2m1(q & 15) * d;
                            whi[j] = nvfp4_e2m1(q >> 4) * d;
                        }
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float* xs =
                            s_x + ((g & 1) * NT * 256) + t * 256 + lane * 4;
                        const float4 xl = *reinterpret_cast<const float4*>(xs);
                        const float4 xh = *reinterpret_cast<const float4*>(xs + 128);
                        const float t0 = fmaf(wlo[0], xl.x, whi[0] * xh.x);
                        const float t1 = fmaf(wlo[1], xl.y, whi[1] * xh.y);
                        const float t2 = fmaf(wlo[2], xl.z, whi[2] * xh.z);
                        const float t3 = fmaf(wlo[3], xl.w, whi[3] * xh.w);
                        acc[t] += (t0 + t1) + (t2 + t3);
                    }
                }
            }
        } else {
            const std::uint8_t* wrow =
                w + std::uint64_t(row) * blocks * kBlockBytes;
            for (int g = split_id; g < ngroups; g += SK) {
                const int b = g * 8 + block_local;
                if (b >= blocks) continue;
                const std::uint8_t* blk = wrow + std::uint64_t(b) * kBlockBytes;
                if constexpr (Type == kQ8_0) {
                    const float d = detail::half_at(blk);
                    const std::uint8_t* q = blk + 2 + sub * 8;
                    const std::uint32_t qlo = detail::load_bytes<std::uint32_t>(q);
                    const std::uint32_t qhi = detail::load_bytes<std::uint32_t>(q + 4);
                    float w[8];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        w[j] = d * float(int(std::int8_t((qlo >> (8 * j)) & 0xFFu)));
                        w[j + 4] = d * float(int(std::int8_t((qhi >> (8 * j)) & 0xFFu)));
                    }
                    const int kbase = b * 32 + sub * 8;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float4 xa = *reinterpret_cast<const float4*>(xp[t] + kbase);
                        const float4 xb = *reinterpret_cast<const float4*>(xp[t] + kbase + 4);
                        const float t0 = fmaf(w[0], xa.x, w[1] * xa.y);
                        const float t1 = fmaf(w[2], xa.z, w[3] * xa.w);
                        const float t2 = fmaf(w[4], xb.x, w[5] * xb.y);
                        const float t3 = fmaf(w[6], xb.z, w[7] * xb.w);
                        acc[t] += (t0 + t1) + (t2 + t3);
                    }
                } else {
                    const float d = (Type == kMXFP4) ? mxfp4_e8m0(blk[0])
                                                     : detail::half_at(blk);
                    constexpr int kQOff = (Type == kQ5_0)   ? 6
                                          : (Type == kQ5_1) ? 8
                                          : (Type == kQ4_1) ? 4
                                          : (Type == kMXFP4) ? 1
                                                             : 2;
                    const std::uint8_t* qp = blk + kQOff + sub * 4;
                    const std::uint32_t qw = detail::load_bytes<std::uint32_t>(qp);
                    float wlo[4], whi[4];
                    if constexpr (Type == kQ4_0) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = d * (float(q & 15) - 8.0f);
                            whi[j] = d * (float(q >> 4) - 8.0f);
                        }
                    } else if constexpr (Type == kQ4_1) {
                        const float m = detail::half_at(blk + 2);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = float(q & 15) * d + m;
                            whi[j] = float(q >> 4) * d + m;
                        }
                    } else if constexpr (Type == kQ5_0) {
                        const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 2);
                        const int jbase = sub * 4;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            const int lo = (q & 15) | (((qh >> (jbase + j)) & 1u) << 4);
                            const int hi = (q >> 4) | (((qh >> (jbase + j + 16)) & 1u) << 4);
                            wlo[j] = d * (float(lo) - 16.0f);
                            whi[j] = d * (float(hi) - 16.0f);
                        }
                    } else if constexpr (Type == kQ5_1) {
                        const float m = detail::half_at(blk + 2);
                        const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 4);
                        const int jbase = sub * 4;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            const int lo = (q & 15) | (((qh >> (jbase + j)) & 1u) << 4);
                            const int hi = (q >> 4) | (((qh >> (jbase + j + 16)) & 1u) << 4);
                            wlo[j] = float(lo) * d + m;
                            whi[j] = float(hi) * d + m;
                        }
                    } else if constexpr (Type == kIQ4_NL) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = d * float(kValuesIq4nl[q & 15]);
                            whi[j] = d * float(kValuesIq4nl[q >> 4]);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int q = int((qw >> (8 * j)) & 0xFFu);
                            wlo[j] = nvfp4_e2m1(q & 15) * d;
                            whi[j] = nvfp4_e2m1(q >> 4) * d;
                        }
                    }
                    const int kbase = b * 32 + sub * 4;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float4 xl = *reinterpret_cast<const float4*>(xp[t] + kbase);
                        const float4 xh = *reinterpret_cast<const float4*>(xp[t] + kbase + 16);
                        const float t0 = fmaf(wlo[0], xl.x, whi[0] * xh.x);
                        const float t1 = fmaf(wlo[1], xl.y, whi[1] * xh.y);
                        const float t2 = fmaf(wlo[2], xl.z, whi[2] * xh.z);
                        const float t3 = fmaf(wlo[3], xl.w, whi[3] * xh.w);
                        acc[t] += (t0 + t1) + (t2 + t3);
                    }
                }
            }
        }
    } else if constexpr (IsBlock256<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 8;
        if constexpr (SK == 1) {
            const std::uint8_t* wrow =
                row_active ? w + std::uint64_t(row) * blocks * kBlockBytes : nullptr;
            const auto dot_block = [&](const float (&v)[8], const float* xp, int b,
                                       int t) {
                if (xp == nullptr) return;
                float xv[8];
                load_x8<Type>(xp + b * 256, lane, xv);
                const float s0 = fmaf(v[0], xv[0], v[1] * xv[1]);
                const float s1 = fmaf(v[2], xv[2], v[3] * xv[3]);
                const float s2 = fmaf(v[4], xv[4], v[5] * xv[5]);
                const float s3 = fmaf(v[6], xv[6], v[7] * xv[7]);
                acc[t] += (s0 + s1) + (s2 + s3);
            };
            if constexpr (NT == 1) {
                if (row_active && rows <= 8192 && k <= 4096) {
                    int b = 0;
                    for (; b + 1 < blocks; b += 2) {
                        const std::uint8_t* p0 = wrow + std::uint64_t(b) * kBlockBytes;
                        const std::uint8_t* p1 = p0 + kBlockBytes;
                        float v0[8], v1[8];
                        int i0[8], i1[8];
                        decode256<Type>(p0, lane, v0, i0, iq_tab);
                        decode256<Type>(p1, lane, v1, i1, iq_tab);
                        dot_block(v0, xp[0], b, 0);
                        dot_block(v1, xp[0], b + 1, 0);
                    }
                    if (b < blocks) {
                        float v[8];
                        int idx[8];
                        decode256<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane, v, idx,
                                         iq_tab);
                        dot_block(v, xp[0], b, 0);
                    }
                } else {
                    for (int b = 0; b < blocks; ++b) {
                        if (!row_active) continue;
                        float v[8];
                        int idx[8];
                        decode256<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane, v,
                                         idx, iq_tab);
                        dot_block(v, xp[0], b, 0);
                    }
                }
            } else {
                // Two-block unroll for multi-token batches (speculative verification and
                // dense-chain steps): decode two weight superblocks before the activation
                // dots so the second block's loads overlap the first block's FMAs, while
                // keeping each token's per-block accumulation order bit-identical.
                // Large-K projections are intentionally kept on the one-block path: carrying
                // two decoded superblocks and two activation strips through every lane causes
                // a severe VGPR/occupancy cliff on gfx1031. The two-block form is only useful
                // for the small shapes where the original guard permitted it.
                if (row_active && rows <= 8192 && k <= 4096) {
                    int b = 0;
                    for (; b + 1 < blocks; b += 2) {
                        const std::uint8_t* p0 = wrow + std::uint64_t(b) * kBlockBytes;
                        const std::uint8_t* p1 = p0 + kBlockBytes;
                        float v0[8], v1[8];
                        int i0[8], i1[8];
                        decode256<Type>(p0, lane, v0, i0, iq_tab);
                        decode256<Type>(p1, lane, v1, i1, iq_tab);
                        const int kbase = b * 256;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (xp[t] == nullptr) continue;
                            float xv0[8], xv1[8];
                            load_x8<Type>(xp[t] + kbase, lane, xv0);
                            load_x8<Type>(xp[t] + kbase + 256, lane, xv1);
                            const float s0 = fmaf(v0[0], xv0[0], v0[1] * xv0[1]);
                            const float s1 = fmaf(v0[2], xv0[2], v0[3] * xv0[3]);
                            const float s2 = fmaf(v0[4], xv0[4], v0[5] * xv0[5]);
                            const float s3 = fmaf(v0[6], xv0[6], v0[7] * xv0[7]);
                            acc[t] += (s0 + s1) + (s2 + s3);
                            const float u0 = fmaf(v1[0], xv1[0], v1[1] * xv1[1]);
                            const float u1 = fmaf(v1[2], xv1[2], v1[3] * xv1[3]);
                            const float u2 = fmaf(v1[4], xv1[4], v1[5] * xv1[5]);
                            const float u3 = fmaf(v1[6], xv1[6], v1[7] * xv1[7]);
                            acc[t] += (u0 + u1) + (u2 + u3);
                        }
                    }
                    if (b < blocks) {
                        float v[8];
                        int idx[8];
                        decode256<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane, v, idx,
                                         iq_tab);
                        const int kbase = b * 256;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (xp[t] != nullptr) {
                                float xv[8];
                                load_x8<Type>(xp[t] + kbase, lane, xv);
                                const float s0 = fmaf(v[0], xv[0], v[1] * xv[1]);
                                const float s1 = fmaf(v[2], xv[2], v[3] * xv[3]);
                                const float s2 = fmaf(v[4], xv[4], v[5] * xv[5]);
                                const float s3 = fmaf(v[6], xv[6], v[7] * xv[7]);
                                acc[t] += (s0 + s1) + (s2 + s3);
                            }
                        }
                    }
                } else {
                    for (int b = 0; b < blocks; ++b) {
                        if (!row_active) continue;
                        float v[8];
                        int idx[8];
                        decode256<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane, v, idx,
                                         iq_tab);
                        const int kbase = b * 256;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (xp[t] != nullptr) {
                                float xv[8];
                                load_x8<Type>(xp[t] + kbase, lane, xv);
                                const float s0 = fmaf(v[0], xv[0], v[1] * xv[1]);
                                const float s1 = fmaf(v[2], xv[2], v[3] * xv[3]);
                                const float s2 = fmaf(v[4], xv[4], v[5] * xv[5]);
                                const float s3 = fmaf(v[6], xv[6], v[7] * xv[7]);
                                acc[t] += (s0 + s1) + (s2 + s3);
                            }
                        }
                    }
                }
            }
        } else {
            const std::uint8_t* wrow = w + std::uint64_t(row) * blocks * kBlockBytes;
            for (int b = split_id; b < blocks; b += SK) {
                float v[8];
                int idx[8];
                decode256<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane, v, idx, iq_tab);
                const int kbase = b * 256;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] != nullptr) {
                        float xv[8];
                        load_x8<Type>(xp[t] + kbase, lane, xv);
                        const float s0 = fmaf(v[0], xv[0], v[1] * xv[1]);
                        const float s1 = fmaf(v[2], xv[2], v[3] * xv[3]);
                        const float s2 = fmaf(v[4], xv[4], v[5] * xv[5]);
                        const float s3 = fmaf(v[6], xv[6], v[7] * xv[7]);
                        acc[t] += (s0 + s1) + (s2 + s3);
                    }
                }
            }
        }
    } else if constexpr (Type == kQ2_0 || Type == kPQ2_0 || Type == kPTQ1_0 ||
                         Type == kIQ2_XXS_128 || Type == kIQ2_XS_128) {
        constexpr int kBlockElems = Type == kQ2_0 ? 64 : 128;
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        if (row_active) {
            const int blocks = k / kBlockElems;
            const std::uint8_t* wrow =
                w + std::uint64_t(row) * std::uint64_t(blocks) * kBlockBytes;
            for (int b = split_id; b < blocks; b += SK) {
                const std::uint8_t* blk = wrow + std::uint64_t(b) * kBlockBytes;
#pragma unroll
                for (int j = lane; j < kBlockElems; j += 32) {
                    const float wv = decode_value_small<Type>(blk, j);
                    const int kk = b * kBlockElems + j;
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
                }
            }
        }
    } else if constexpr (IsNvfp4<Type>::value) {
        if (row_active) {
            const int blocks = k >> 6;
            const std::uint8_t* wrow = w + std::uint64_t(row) * blocks * 36;
            for (int b = split_id; b < blocks; b += SK) {
                const std::uint8_t* blk = wrow + std::uint64_t(b) * 36;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int pos = half * 32 + lane;
                    const int sub = pos >> 4;
                    const int j = pos & 15;
                    const float d = nvfp4_ue4m3(blk[sub]);
                    const std::uint8_t q = blk[4 + sub * 8 + (j & 7)];
                    const int code = (j < 8) ? (q & 15) : (q >> 4);
                    const float wv = nvfp4_e2m1(code) * d;
                    const int kk = b * 64 + pos;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
                    }
                }
            }
        }
    } else {
        if (row_active) {
            const std::uint8_t* wrow = w;
            if constexpr (Type == kF32) {
                const float* wr =
                    reinterpret_cast<const float*>(wrow + std::uint64_t(row) * k * 4);
                for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                    const float wv = wr[kk];
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
                }
            } else if constexpr (Type == kF16) {
                wrow += std::uint64_t(row) * k * 2;
                for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                    const std::uint16_t bits = detail::load_bytes<std::uint16_t>(wrow + 2 * kk);
                    const float wv = fp16_to_f32(bits);
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
                }
            } else {
                wrow += std::uint64_t(row) * k * 2;
                for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                    const std::uint16_t bits = detail::load_bytes<std::uint16_t>(wrow + 2 * kk);
                    const float wv = bf16_to_f32(bits);
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
                }
            }
        }
    }

    if constexpr (SK == 1) {
        if (row_active) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                const float sum = warp_sum_32(acc[t]);
                if (lane == 0) out[std::uint64_t(token0 + t) * out_stride + row] = sum;
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float sum = warp_sum_32(acc[t]);
            if (lane == 0) s_part[warp][t] = sum;
        }
        __syncthreads();
        if (tid < NT && s_src[tid] >= 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < SK; ++w) sum += s_part[w][tid];
            out[std::uint64_t(token0 + tid) * out_stride + row] = sum;
        }
    }
}

// Multi-row (RW output rows per warp) K-quant single-token decode: each activation
// superblock is loaded once and reused across the RW weight rows, keeping the per-row
// decode, FMA and reduction order of matmul_decode_kernel bit-identical.
template <std::uint32_t Type, int RW>
__launch_bounds__(256) __global__ void matmul_decode_multirow_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int out_stride, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    static_assert(Type == kQ5_K || Type == kQ6_K, "matmul_decode_multirow_kernel type");
    constexpr int kBlockBytes = BlockBytes<Type>::value;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks = k >> 8;
    const int row_base = (int(blockIdx.x) * 8 + warp) * RW;
    if (row_base >= rows) return;
    const std::uint8_t* wrows[RW];
    bool row_ok[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        row_ok[r] = row_base + r < rows;
        const int rr = row_ok[r] ? row_base + r : row_base;
        wrows[r] = w + std::uint64_t(rr) * blocks * kBlockBytes;
    }
    float acc[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) acc[r] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        float xv[8];
        load_x8<Type>(x + b * 256, lane, xv);
        float v[RW][8];
        int idx[RW][8];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (row_ok[r])
                decode256<Type>(wrows[r] + std::uint64_t(b) * kBlockBytes, lane, v[r],
                                idx[r]);
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (!row_ok[r]) continue;
            const float s0 = fmaf(v[r][0], xv[0], v[r][1] * xv[1]);
            const float s1 = fmaf(v[r][2], xv[2], v[r][3] * xv[3]);
            const float s2 = fmaf(v[r][4], xv[4], v[r][5] * xv[5]);
            const float s3 = fmaf(v[r][6], xv[6], v[r][7] * xv[7]);
            acc[r] += (s0 + s1) + (s2 + s3);
        }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const float sum = warp_sum_32(acc[r]);
        if (row_ok[r] && lane == 0) out[row_base + r] = sum;
    }
}

/**
 * @brief Multi-row, multi-token block-256 decode kernel.
 *
 * Each warp computes `RW` consecutive output rows for up to `NT` tokens. Every weight
 * superblock is decoded once and reused across the whole token batch (unlike running one
 * token at a time) and each staged activation strip is loaded once and shared across the
 * `RW` rows. Per-row/per-block accumulation order is identical to `matmul_decode_kernel`,
 * so the output is bit-identical to the per-row decode with the same token width.
 *
 * The IQ lookup tables used by `Type` are mirrored into shared memory once per block
 * (same layout as `matmul_decode_kernel`).
 *
 * @param w        Weight rows, contiguous block-256 layout.
 * @param rows     Number of output rows (rows may not be a multiple of 8*RW).
 * @param k        Inner dimension, a multiple of 256.
 * @param x        Activation rows [tokens][k] F32.
 * @param tokens   Total activation rows.
 * @param token0   First token index covered by this launch.
 * @param out_stride Output row stride.
 * @param out      Output [tokens][out_stride] F32.
 * @param x_row_ids Optional token remap table (nullptr = identity).
 */
template <std::uint32_t Type, int RW, int NT>
__launch_bounds__(256) __global__ void matmul_decode_multirow_nt_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int token0, int out_stride, float* __restrict__ out,
    const int* __restrict__ x_row_ids, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    static_assert(IsBlock256<Type>::value, "matmul_decode_multirow_nt_kernel block256");
    constexpr int kBlockBytes = BlockBytes<Type>::value;
    constexpr int kTabWords = iq_table_words<Type>();
    __shared__ int s_src[NT];
    __shared__ std::uint32_t s_iq_grid[kTabWords > 0 ? kTabWords : 1];
    __shared__ std::uint8_t s_iq_signs[128];
    __shared__ std::int8_t s_iq4nl[16];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < NT) {
        const int dst = token0 + tid;
        s_src[tid] = (dst < tokens) ? (x_row_ids ? x_row_ids[dst] : dst) : -1;
    }
    IqTables iq_tab = iq_tables_global();
    if constexpr (kTabWords > 0 || Type == kIQ4_NL || Type == kIQ4_XS) {
        iq_tab = load_iq_tables<Type>(s_iq_grid, s_iq_signs, s_iq4nl, tid, 256);
    }
    __syncthreads();
    const int blocks = k >> 8;
    const int row_base = (int(blockIdx.x) * 8 + warp) * RW;
    if (row_base >= rows) return;
    const float* xp[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int sr = s_src[t];
        xp[t] = sr >= 0 ? x + std::uint64_t(sr) * k : nullptr;
    }
    const std::uint8_t* wrows[RW];
    bool row_ok[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        row_ok[r] = row_base + r < rows;
        const int rr = row_ok[r] ? row_base + r : row_base;
        wrows[r] = w + std::uint64_t(rr) * blocks * kBlockBytes;
    }
    float acc[RW][NT];
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    int b = 0;
    for (; b + 1 < blocks; b += 2) {
        float v0[RW][8], v1[RW][8];
        int idx[RW][8];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (!row_ok[r]) continue;
            decode256<Type>(wrows[r] + std::uint64_t(b) * kBlockBytes, lane, v0[r], idx[r],
                             iq_tab);
            decode256<Type>(wrows[r] + std::uint64_t(b + 1) * kBlockBytes, lane, v1[r], idx[r],
                             iq_tab);
        }
        const int kbase = b * 256;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (xp[t] == nullptr) continue;
            float xv0[8], xv1[8];
            load_x8<Type>(xp[t] + kbase, lane, xv0);
            load_x8<Type>(xp[t] + kbase + 256, lane, xv1);
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                if (!row_ok[r]) continue;
                const float s0 = fmaf(v0[r][0], xv0[0], v0[r][1] * xv0[1]);
                const float s1 = fmaf(v0[r][2], xv0[2], v0[r][3] * xv0[3]);
                const float s2 = fmaf(v0[r][4], xv0[4], v0[r][5] * xv0[5]);
                const float s3 = fmaf(v0[r][6], xv0[6], v0[r][7] * xv0[7]);
                acc[r][t] += (s0 + s1) + (s2 + s3);
                const float u0 = fmaf(v1[r][0], xv1[0], v1[r][1] * xv1[1]);
                const float u1 = fmaf(v1[r][2], xv1[2], v1[r][3] * xv1[3]);
                const float u2 = fmaf(v1[r][4], xv1[4], v1[r][5] * xv1[5]);
                const float u3 = fmaf(v1[r][6], xv1[6], v1[r][7] * xv1[7]);
                acc[r][t] += (u0 + u1) + (u2 + u3);
            }
        }
    }
    if (b < blocks) {
        float v[RW][8];
        int idx[RW][8];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (!row_ok[r]) continue;
            decode256<Type>(wrows[r] + std::uint64_t(b) * kBlockBytes, lane, v[r], idx[r],
                             iq_tab);
        }
        const int kbase = b * 256;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (xp[t] == nullptr) continue;
            float xv[8];
            load_x8<Type>(xp[t] + kbase, lane, xv);
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                if (!row_ok[r]) continue;
                const float s0 = fmaf(v[r][0], xv[0], v[r][1] * xv[1]);
                const float s1 = fmaf(v[r][2], xv[2], v[r][3] * xv[3]);
                const float s2 = fmaf(v[r][4], xv[4], v[r][5] * xv[5]);
                const float s3 = fmaf(v[r][6], xv[6], v[r][7] * xv[7]);
                acc[r][t] += (s0 + s1) + (s2 + s3);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (s_src[t] < 0) continue;
            const float sum = warp_sum_32(acc[r][t]);
            if (row_ok[r] && lane == 0)
                out[std::uint64_t(token0 + t) * out_stride + row_base + r] = sum;
        }
    }
}

// Decode eight values for one sub-block (four lanes per 32-value block) matching the manual
// block-32 path of matmul_decode_kernel. Q8_0 values are contiguous eight; other formats split
// into four low-nibble values at x offset 0 and four high-nibble values at x offset 16.
template <std::uint32_t Type>
__device__ __forceinline__ void decode32_sub8(const std::uint8_t* blk, int sub, float (&w)[8]) {
    if constexpr (Type == kQ8_0) {
        const float d = detail::half_at(blk);
        const std::uint8_t* q = blk + 2 + sub * 8;
        const std::uint32_t qlo = detail::load_bytes<std::uint32_t>(q);
        const std::uint32_t qhi = detail::load_bytes<std::uint32_t>(q + 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j] = d * float(int(std::int8_t((qlo >> (8 * j)) & 0xFFu)));
            w[j + 4] = d * float(int(std::int8_t((qhi >> (8 * j)) & 0xFFu)));
        }
    } else {
        const float d = (Type == kMXFP4) ? mxfp4_e8m0(blk[0])
                                         : detail::half_at(blk);
        constexpr int kQOff = (Type == kQ5_0) ? 6 : ((Type == kQ5_1) ? 8 : ((Type == kQ4_1) ? 4 : ((Type == kMXFP4) ? 1 : 2)));
        const std::uint8_t* qp = blk + kQOff + sub * 4;
        const std::uint32_t qw = detail::load_bytes<std::uint32_t>(qp);
        if constexpr (Type == kQ4_0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = int((qw >> (8 * j)) & 0xFFu);
                w[j] = d * (float(q & 15) - 8.0f);
                w[j + 4] = d * (float(q >> 4) - 8.0f);
            }
        } else if constexpr (Type == kQ4_1) {
            const float m = detail::half_at(blk + 2);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = int((qw >> (8 * j)) & 0xFFu);
                w[j] = float(q & 15) * d + m;
                w[j + 4] = float(q >> 4) * d + m;
            }
        } else if constexpr (Type == kQ5_1) {
            const float m = detail::half_at(blk + 2);
            const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 4);
            const int jbase = sub * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = int((qw >> (8 * j)) & 0xFFu);
                const int lo = (q & 15) | (((qh >> (jbase + j)) & 1u) << 4);
                const int hi = (q >> 4) | (((qh >> (jbase + j + 16)) & 1u) << 4);
                w[j] = float(lo) * d + m;
                w[j + 4] = float(hi) * d + m;
            }
        } else if constexpr (Type == kQ5_0) {
            const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 2);
            const int jbase = sub * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = int((qw >> (8 * j)) & 0xFFu);
                const int lo = (q & 15) | (((qh >> (jbase + j)) & 1u) << 4);
                const int hi = (q >> 4) | (((qh >> (jbase + j + 16)) & 1u) << 4);
                w[j] = d * (float(lo) - 16.0f);
                w[j + 4] = d * (float(hi) - 16.0f);
            }
        } else if constexpr (Type == kIQ4_NL) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = int((qw >> (8 * j)) & 0xFFu);
                w[j] = d * float(kValuesIq4nl[q & 15]);
                w[j + 4] = d * float(kValuesIq4nl[q >> 4]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = int((qw >> (8 * j)) & 0xFFu);
                w[j] = nvfp4_e2m1(q & 15) * d;
                w[j + 4] = nvfp4_e2m1(q >> 4) * d;
            }
        }
    }
}

// Fused routed-expert gate+up+SiLU: decodes both weight rows per output row, loads each
// activation x once per token and stores silu(gate)*up. Same warp/reduction order as
// matmul_decode_kernel, so results are bitwise identical to gate GEMM + up GEMM + silu_mul.
template <std::uint32_t Type, int NT, int SK, bool GeGLU = false, int RPW = 1>
__launch_bounds__(SK == 1 ? 256 : 128) __global__ void fused_gate_up_silu_kernel(
    const std::uint8_t* __restrict__ wg, const std::uint8_t* __restrict__ wu, int rows, int k,
    const float* __restrict__ x, int tokens, int token0, int out_stride, float* __restrict__ out,
    const int* __restrict__ x_row_ids, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ int s_src[NT];
    __shared__ float s_g[SK > 1 ? SK : 1][NT];
    __shared__ float s_u[SK > 1 ? SK : 1][NT];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < NT) {
        const int dst = token0 + tid;
        s_src[tid] = (dst < tokens) ? (x_row_ids ? x_row_ids[dst] : dst) : -1;
    }
    __syncthreads();
    int row = 0;
    int split_id = 0;
    bool row_active = true;
    if constexpr (SK == 1) {
        row = int(blockIdx.x) * 8 + warp;
        row_active = row < rows;
        if (!row_active) row = 0;
    } else {
        row = int(blockIdx.x);
        split_id = warp;
    }
    const float* xp[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int sr = s_src[t];
        xp[t] = sr >= 0 ? x + std::uint64_t(sr) * k : nullptr;
    }
    float ag[NT];
    float au[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        ag[t] = 0.0f;
        au[t] = 0.0f;
    }

    if constexpr (RPW == 2) {
        static_assert(SK == 1 && NT == 1 && IsBlock256<Type>::value,
                      "fused_gate_up_silu_kernel RPW=2: SK1 NT1 block256");
        if (xp[0] == nullptr) return;
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 8;
        const int row0 = (int(blockIdx.x) * 8 + warp) * 2;
        if (row0 >= rows) return;
        const bool row1_ok = row0 + 1 < rows;
        const std::uint8_t* g0 = wg + std::uint64_t(row0) * blocks * kBlockBytes;
        const std::uint8_t* u0 = wu + std::uint64_t(row0) * blocks * kBlockBytes;
        const std::uint8_t* g1 =
            row1_ok ? g0 + std::uint64_t(blocks) * kBlockBytes : g0;
        const std::uint8_t* u1 =
            row1_ok ? u0 + std::uint64_t(blocks) * kBlockBytes : u0;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            float xv[8];
            load_x8<Type>(xp[0] + b * 256, lane, xv);
            float vg[8], vu[8];
            int idx[8];
            decode256<Type>(g0 + std::uint64_t(b) * kBlockBytes, lane, vg, idx);
            decode256<Type>(u0 + std::uint64_t(b) * kBlockBytes, lane, vu, idx);
            const float sg0 = fmaf(vg[0], xv[0], vg[1] * xv[1]);
            const float sg1 = fmaf(vg[2], xv[2], vg[3] * xv[3]);
            const float sg2 = fmaf(vg[4], xv[4], vg[5] * xv[5]);
            const float sg3 = fmaf(vg[6], xv[6], vg[7] * xv[7]);
            ag0 += (sg0 + sg1) + (sg2 + sg3);
            const float su0 = fmaf(vu[0], xv[0], vu[1] * xv[1]);
            const float su1 = fmaf(vu[2], xv[2], vu[3] * xv[3]);
            const float su2 = fmaf(vu[4], xv[4], vu[5] * xv[5]);
            const float su3 = fmaf(vu[6], xv[6], vu[7] * xv[7]);
            au0 += (su0 + su1) + (su2 + su3);
            if (row1_ok) {
                decode256<Type>(g1 + std::uint64_t(b) * kBlockBytes, lane, vg, idx);
                decode256<Type>(u1 + std::uint64_t(b) * kBlockBytes, lane, vu, idx);
                const float tg0 = fmaf(vg[0], xv[0], vg[1] * xv[1]);
                const float tg1 = fmaf(vg[2], xv[2], vg[3] * xv[3]);
                const float tg2 = fmaf(vg[4], xv[4], vg[5] * xv[5]);
                const float tg3 = fmaf(vg[6], xv[6], vg[7] * xv[7]);
                ag1 += (tg0 + tg1) + (tg2 + tg3);
                const float tu0 = fmaf(vu[0], xv[0], vu[1] * xv[1]);
                const float tu1 = fmaf(vu[2], xv[2], vu[3] * xv[3]);
                const float tu2 = fmaf(vu[4], xv[4], vu[5] * xv[5]);
                const float tu3 = fmaf(vu[6], xv[6], vu[7] * xv[7]);
                au1 += (tu0 + tu1) + (tu2 + tu3);
            }
        }
        const auto act_value = [](float sg) {
            if constexpr (GeGLU) {
                const float g3 = sg * sg * sg;
                const float inner = 0.7978845608028654f * (sg + 0.044715f * g3);
                return 0.5f * sg * (1.0f + tanhf(inner));
            } else {
                return silu_f32(sg);
            }
        };
        const float sg0 = warp_sum_32(ag0);
        const float su0 = warp_sum_32(au0);
        if (lane == 0)
            out[std::uint64_t(token0) * out_stride + row0] = act_value(sg0) * su0;
        if (row1_ok) {
            const float sg1 = warp_sum_32(ag1);
            const float su1 = warp_sum_32(au1);
            if (lane == 0)
                out[std::uint64_t(token0) * out_stride + row0 + 1] =
                    act_value(sg1) * su1;
        }
        return;
    }

    if constexpr (IsBlock32<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 5;
        const std::uint8_t* wgr = wg + std::uint64_t(row) * blocks * kBlockBytes;
        const std::uint8_t* wur = wu + std::uint64_t(row) * blocks * kBlockBytes;
        const int block_local = lane >> 2;
        const int sub = lane & 3;
        const int ngroups = (blocks + 7) >> 3;
        for (int g = split_id; g < ngroups; g += SK) {
            const int b = g * 8 + block_local;
            if (b >= blocks) continue;
            float vg[8];
            float vu[8];
            decode32_sub8<Type>(wgr + std::uint64_t(b) * kBlockBytes, sub, vg);
            decode32_sub8<Type>(wur + std::uint64_t(b) * kBlockBytes, sub, vu);
            if constexpr (Type == kQ8_0) {
                const int kbase = b * 32 + sub * 8;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    const float4 xa = *reinterpret_cast<const float4*>(xp[t] + kbase);
                    const float4 xb = *reinterpret_cast<const float4*>(xp[t] + kbase + 4);
                    const float tg0 = fmaf(vg[0], xa.x, vg[1] * xa.y);
                    const float tg1 = fmaf(vg[2], xa.z, vg[3] * xa.w);
                    const float tg2 = fmaf(vg[4], xb.x, vg[5] * xb.y);
                    const float tg3 = fmaf(vg[6], xb.z, vg[7] * xb.w);
                    ag[t] += (tg0 + tg1) + (tg2 + tg3);
                    const float tu0 = fmaf(vu[0], xa.x, vu[1] * xa.y);
                    const float tu1 = fmaf(vu[2], xa.z, vu[3] * xa.w);
                    const float tu2 = fmaf(vu[4], xb.x, vu[5] * xb.y);
                    const float tu3 = fmaf(vu[6], xb.z, vu[7] * xb.w);
                    au[t] += (tu0 + tu1) + (tu2 + tu3);
                }
            } else {
                const int kbase = b * 32 + sub * 4;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    const float4 xl = *reinterpret_cast<const float4*>(xp[t] + kbase);
                    const float4 xh = *reinterpret_cast<const float4*>(xp[t] + kbase + 16);
                    const float tg0 = fmaf(vg[0], xl.x, vg[4] * xh.x);
                    const float tg1 = fmaf(vg[1], xl.y, vg[5] * xh.y);
                    const float tg2 = fmaf(vg[2], xl.z, vg[6] * xh.z);
                    const float tg3 = fmaf(vg[3], xl.w, vg[7] * xh.w);
                    ag[t] += (tg0 + tg1) + (tg2 + tg3);
                    const float tu0 = fmaf(vu[0], xl.x, vu[4] * xh.x);
                    const float tu1 = fmaf(vu[1], xl.y, vu[5] * xh.y);
                    const float tu2 = fmaf(vu[2], xl.z, vu[6] * xh.z);
                    const float tu3 = fmaf(vu[3], xl.w, vu[7] * xh.w);
                    au[t] += (tu0 + tu1) + (tu2 + tu3);
                }
            }
        }
    } else if constexpr (IsBlock256<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 8;
        const std::uint8_t* wgr =
            row_active ? wg + std::uint64_t(row) * blocks * kBlockBytes : nullptr;
        const std::uint8_t* wur =
            row_active ? wu + std::uint64_t(row) * blocks * kBlockBytes : nullptr;
        for (int b = split_id; b < blocks; b += SK) {
            if (!row_active) continue;
            const int kbase = b * 256;
            float vg[8], vu[8];
            int idxg[8], idxu[8];
            decode256<Type>(wgr + std::uint64_t(b) * kBlockBytes, lane, vg, idxg);
            decode256<Type>(wur + std::uint64_t(b) * kBlockBytes, lane, vu, idxu);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                float xv[8];
                load_x8<Type>(xp[t] + kbase, lane, xv);
                float sg0 = fmaf(vg[0], xv[0], vg[1] * xv[1]);
                float sg1 = fmaf(vg[2], xv[2], vg[3] * xv[3]);
                float sg2 = fmaf(vg[4], xv[4], vg[5] * xv[5]);
                float sg3 = fmaf(vg[6], xv[6], vg[7] * xv[7]);
                ag[t] += (sg0 + sg1) + (sg2 + sg3);
                float su0 = fmaf(vu[0], xv[0], vu[1] * xv[1]);
                float su1 = fmaf(vu[2], xv[2], vu[3] * xv[3]);
                float su2 = fmaf(vu[4], xv[4], vu[5] * xv[5]);
                float su3 = fmaf(vu[6], xv[6], vu[7] * xv[7]);
                au[t] += (su0 + su1) + (su2 + su3);
            }
        }
    } else {
        const std::uint8_t* wgr = nullptr;
        const std::uint8_t* wur = nullptr;
        if constexpr (Type == kF32) {
            wgr = wg + std::uint64_t(row) * k * 4;
            wur = wu + std::uint64_t(row) * k * 4;
            const float* fg = reinterpret_cast<const float*>(wgr);
            const float* fu = reinterpret_cast<const float*>(wur);
            for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                const float gv = fg[kk], uv = fu[kk];
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) {
                        ag[t] = fmaf(gv, xp[t][kk], ag[t]);
                        au[t] = fmaf(uv, xp[t][kk], au[t]);
                    }
            }
        } else if constexpr (Type == kF16) {
            wgr = wg + std::uint64_t(row) * k * 2;
            wur = wu + std::uint64_t(row) * k * 2;
            for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                const float gv = fp16_to_f32(detail::load_bytes<std::uint16_t>(wgr + 2 * kk));
                const float uv = fp16_to_f32(detail::load_bytes<std::uint16_t>(wur + 2 * kk));
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) {
                        ag[t] = fmaf(gv, xp[t][kk], ag[t]);
                        au[t] = fmaf(uv, xp[t][kk], au[t]);
                    }
            }
        } else {
            wgr = wg + std::uint64_t(row) * k * 2;
            wur = wu + std::uint64_t(row) * k * 2;
            for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                const float gv = bf16_to_f32(detail::load_bytes<std::uint16_t>(wgr + 2 * kk));
                const float uv = bf16_to_f32(detail::load_bytes<std::uint16_t>(wur + 2 * kk));
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) {
                        ag[t] = fmaf(gv, xp[t][kk], ag[t]);
                        au[t] = fmaf(uv, xp[t][kk], au[t]);
                    }
            }
        }
    }

    if constexpr (SK == 1) {
        if (row_active) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                const float sg = warp_sum_32(ag[t]);
                const float su = warp_sum_32(au[t]);
                if (lane == 0) {
                    float act;
                    if constexpr (GeGLU) {
                        const float g3 = sg * sg * sg;
                        const float inner = 0.7978845608028654f * (sg + 0.044715f * g3);
                        act = 0.5f * sg * (1.0f + tanhf(inner));
                    } else {
                        act = silu_f32(sg);
                    }
                    out[std::uint64_t(token0 + t) * out_stride + row] = act * su;
                }
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float sg = warp_sum_32(ag[t]);
            const float su = warp_sum_32(au[t]);
            if (lane == 0) {
                s_g[warp][t] = sg;
                s_u[warp][t] = su;
            }
        }
        __syncthreads();
        if (tid < NT && s_src[tid] >= 0) {
            float sg = 0.0f, su = 0.0f;
#pragma unroll
            for (int w = 0; w < SK; ++w) {
                sg += s_g[w][tid];
                su += s_u[w][tid];
            }
            float act;
            if constexpr (GeGLU) {
                const float g3 = sg * sg * sg;
                const float inner = 0.7978845608028654f * (sg + 0.044715f * g3);
                act = 0.5f * sg * (1.0f + tanhf(inner));
            } else {
                act = silu_f32(sg);
            }
            out[std::uint64_t(token0 + tid) * out_stride + row] = act * su;
        }
    }
}

// Fused routed-expert down projection + weighted scatter-add into ffn_out.
template <std::uint32_t Type, int NT, int SK>
__launch_bounds__(SK == 1 ? 256 : 128) __global__ void fused_down_scatter_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int token0, int out_stride, float* __restrict__ out,
    const std::int32_t* __restrict__ token_ids, const float* __restrict__ weights,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ int s_valid[NT];
    __shared__ float s_part[SK > 1 ? SK : 1][NT];
    __shared__ float s_x[(SK == 1 && IsBlock256<Type>::value) ? NT * 256 : 1];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < NT) s_valid[tid] = (token0 + tid < tokens) ? 1 : 0;
    __syncthreads();
    int row = 0;
    int split_id = 0;
    bool row_active = true;
    if constexpr (SK == 1) {
        row = int(blockIdx.x) * 8 + warp;
        row_active = row < rows;
        if (!row_active) row = 0;
    } else {
        row = int(blockIdx.x);
        split_id = warp;
    }
    const float* xp[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        xp[t] = s_valid[t] ? x + std::uint64_t(token0 + t) * k : nullptr;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    if constexpr (IsBlock32<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 5;
        const std::uint8_t* wrow = w + std::uint64_t(row) * blocks * kBlockBytes;
        const int block_local = lane >> 2;
        const int sub = lane & 3;
        const int ngroups = (blocks + 7) >> 3;
        for (int g = split_id; g < ngroups; g += SK) {
            const int b = g * 8 + block_local;
            if (b >= blocks) continue;
            float vw[8];
            decode32_sub8<Type>(wrow + std::uint64_t(b) * kBlockBytes, sub, vw);
            if constexpr (Type == kQ8_0) {
                const int kbase = b * 32 + sub * 8;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    const float4 xa = *reinterpret_cast<const float4*>(xp[t] + kbase);
                    const float4 xb = *reinterpret_cast<const float4*>(xp[t] + kbase + 4);
                    const float s0 = fmaf(vw[0], xa.x, vw[1] * xa.y);
                    const float s1 = fmaf(vw[2], xa.z, vw[3] * xa.w);
                    const float s2 = fmaf(vw[4], xb.x, vw[5] * xb.y);
                    const float s3 = fmaf(vw[6], xb.z, vw[7] * xb.w);
                    acc[t] += (s0 + s1) + (s2 + s3);
                }
            } else {
                const int kbase = b * 32 + sub * 4;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    const float4 xl = *reinterpret_cast<const float4*>(xp[t] + kbase);
                    const float4 xh = *reinterpret_cast<const float4*>(xp[t] + kbase + 16);
                    const float s0 = fmaf(vw[0], xl.x, vw[4] * xh.x);
                    const float s1 = fmaf(vw[1], xl.y, vw[5] * xh.y);
                    const float s2 = fmaf(vw[2], xl.z, vw[6] * xh.z);
                    const float s3 = fmaf(vw[3], xl.w, vw[7] * xh.w);
                    acc[t] += (s0 + s1) + (s2 + s3);
                }
            }
        }
    } else if constexpr (IsBlock256<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 8;
        const std::uint8_t* wrow =
            row_active ? w + std::uint64_t(row) * blocks * kBlockBytes : nullptr;
        for (int b = split_id; b < blocks; b += SK) {
            const int kbase = b * 256;
            if constexpr (SK == 1) {
                __syncthreads();
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) s_x[t * 256 + tid] = xp[t][kbase + tid];
                __syncthreads();
            }
            if (!row_active) continue;
            float vw[8];
            int idx[8];
            decode256<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane, vw, idx);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                float xv[8];
                if constexpr (SK == 1)
                    load_x8<Type>(s_x + t * 256, lane, xv);
                else
                    load_x8<Type>(xp[t] + kbase, lane, xv);
                float s0 = fmaf(vw[0], xv[0], vw[1] * xv[1]);
                float s1 = fmaf(vw[2], xv[2], vw[3] * xv[3]);
                float s2 = fmaf(vw[4], xv[4], vw[5] * xv[5]);
                float s3 = fmaf(vw[6], xv[6], vw[7] * xv[7]);
                acc[t] += (s0 + s1) + (s2 + s3);
            }
        }
    } else {
        if constexpr (Type == kF32) {
            const float* wr = reinterpret_cast<const float*>(w + std::uint64_t(row) * k * 4);
            for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                const float wv = wr[kk];
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
            }
        } else if constexpr (Type == kF16) {
            const std::uint8_t* wr = w + std::uint64_t(row) * k * 2;
            for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                const float wv = fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * kk));
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
            }
        } else {
            const std::uint8_t* wr = w + std::uint64_t(row) * k * 2;
            for (int kk = split_id * 32 + lane; kk < k; kk += SK * 32) {
                const float wv = bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * kk));
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
            }
        }
    }

    if constexpr (SK == 1) {
        if (row_active) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                const float sum = warp_sum_32(acc[t]);
                if (lane == 0) {
                    const int token = token_ids ? token_ids[token0 + t] : (token0 + t);
                    out[std::uint64_t(token) * out_stride + row] += weights[token0 + t] * sum;
                }
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float sum = warp_sum_32(acc[t]);
            if (lane == 0) s_part[warp][t] = sum;
        }
        __syncthreads();
        if (tid < NT && s_valid[tid]) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < SK; ++w) sum += s_part[w][tid];
            const int token = token_ids ? token_ids[token0 + tid] : (token0 + tid);
            out[std::uint64_t(token) * out_stride + row] += weights[token0 + tid] * sum;
        }
    }
}

// One block computes 8 rows x 32 tokens. The 32-token activation tile for a K strip is loaded
// into LDS once and shared by all eight row warps. Four independent accumulators per token lane
// break the FP32 FMA dependency chain.
template <std::uint32_t Type>
__launch_bounds__(256) __global__ void matmul_tile_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int KS = IsNvfp4<Type>::value ? 256 : 128;
    __shared__ float sx[KS * 33];
    __shared__ float sw[IsBlock256<Type>::value ? 8 * 128 : 1];
    __shared__ int s_src[32];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int token0 = int(blockIdx.y) * 32;
    if (tid < 32) {
        const int dst = token0 + tid;
        s_src[tid] = (dst < tokens) ? (x_row_ids ? x_row_ids[dst] : dst) : -1;
    }
    __syncthreads();
    const int row = int(blockIdx.x) * 8 + warp;
    const bool row_active = row < rows;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    auto load_x = [&](int k0, int chunk) {
        // Each warp loads four of the 32 token rows with coalesced 32-lane global loads and
        // writes the transposed tile to LDS with a 33-float row stride (conflict free).
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ti = warp * 4 + i;
            const int sr = s_src[ti];
            if (sr >= 0) {
                const float* xrow = x + std::uint64_t(sr) * k + k0;
                for (int off = lane; off < chunk; off += 32)
                    sx[off * 33 + ti] = xrow[off];
            }
        }
    };

    if constexpr (IsBlock32<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 5;
        const std::uint8_t* wrow =
            row_active ? w + std::uint64_t(row) * blocks * kBlockBytes : nullptr;
        for (int k0 = 0; k0 < k; k0 += KS) {
            const int chunk = std::min(KS, k - k0);
            __syncthreads();
            load_x(k0, chunk);
            __syncthreads();
            if (!row_active) continue;
            const int nsub = (chunk + 31) >> 5;
            const int b0 = k0 >> 5;
            for (int sb = 0; sb < nsub; ++sb) {
                const float wv =
                    decode32_lane<Type>(wrow + std::uint64_t(b0 + sb) * kBlockBytes, lane);
                const int base = sb * 32;
#pragma unroll
                for (int j = 0; j < 32; j += 4) {
                    const float w0 = __shfl(wv, j + 0);
                    const float w1 = __shfl(wv, j + 1);
                    const float w2 = __shfl(wv, j + 2);
                    const float w3 = __shfl(wv, j + 3);
                    a0 = fmaf(w0, sx[(base + j + 0) * 33 + lane], a0);
                    a1 = fmaf(w1, sx[(base + j + 1) * 33 + lane], a1);
                    a2 = fmaf(w2, sx[(base + j + 2) * 33 + lane], a2);
                    a3 = fmaf(w3, sx[(base + j + 3) * 33 + lane], a3);
                }
            }
        }
    } else if constexpr (IsBlock256<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = k >> 8;
        const std::uint8_t* wrow =
            row_active ? w + std::uint64_t(row) * blocks * kBlockBytes : nullptr;
        for (int k0 = 0; k0 < k; k0 += 128) {
            const int chunk = std::min(128, k - k0);
            __syncthreads();
            load_x(k0, chunk);
            __syncthreads();
            if (row_active) {
                const int b = k0 >> 8;
                const int half = (k0 >> 7) & 1;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(b) * kBlockBytes, half, lane, v, idx);
                float* swr = sw + warp * 128;
#pragma unroll
                for (int j = 0; j < 4; ++j) swr[idx[j]] = v[j];
            }
            __syncthreads();
            if (!row_active) continue;
            const float* swr = sw + warp * 128;
#pragma unroll 4
            for (int kk = 0; kk < chunk; kk += 4) {
                const float w0 = swr[kk + 0], w1 = swr[kk + 1];
                const float w2 = swr[kk + 2], w3 = swr[kk + 3];
                a0 = fmaf(w0, sx[(kk + 0) * 33 + lane], a0);
                a1 = fmaf(w1, sx[(kk + 1) * 33 + lane], a1);
                a2 = fmaf(w2, sx[(kk + 2) * 33 + lane], a2);
                a3 = fmaf(w3, sx[(kk + 3) * 33 + lane], a3);
            }
        }
    } else if constexpr (IsNvfp4<Type>::value) {
        const int blocks = k >> 6;
        const std::uint8_t* wrow = row_active ? w + std::uint64_t(row) * blocks * 36 : nullptr;
        for (int k0 = 0; k0 < k; k0 += KS) {
            const int chunk = std::min(KS, k - k0);
            __syncthreads();
            load_x(k0, chunk);
            __syncthreads();
            if (!row_active) continue;
            const int b0 = k0 >> 6;
            const int nblk = chunk >> 6;
            for (int sb = 0; sb < nblk; ++sb) {
                const std::uint8_t* blk = wrow + std::uint64_t(b0 + sb) * 36;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int pos = half * 32 + lane;
                    const int sub = pos >> 4;
                    const int jj = pos & 15;
                    const float d = nvfp4_ue4m3(blk[sub]);
                    const std::uint8_t q = blk[4 + sub * 8 + (jj & 7)];
                    const int code = (jj < 8) ? (q & 15) : (q >> 4);
                    const float wv = nvfp4_e2m1(code) * d;
                    const int base = sb * 64 + half * 32;
#pragma unroll
                    for (int j = 0; j < 32; j += 4) {
                        const float w0 = __shfl(wv, j + 0);
                        const float w1 = __shfl(wv, j + 1);
                        const float w2 = __shfl(wv, j + 2);
                        const float w3 = __shfl(wv, j + 3);
                        a0 = fmaf(w0, sx[(base + j + 0) * 33 + lane], a0);
                        a1 = fmaf(w1, sx[(base + j + 1) * 33 + lane], a1);
                        a2 = fmaf(w2, sx[(base + j + 2) * 33 + lane], a2);
                        a3 = fmaf(w3, sx[(base + j + 3) * 33 + lane], a3);
                    }
                }
            }
        }
    } else {
        const std::uint8_t* wrow = nullptr;
        if (row_active) {
            if constexpr (Type == kF32)
                wrow = w + std::uint64_t(row) * k * 4;
            else
                wrow = w + std::uint64_t(row) * k * 2;
        }
        for (int k0 = 0; k0 < k; k0 += KS) {
            const int chunk = std::min(KS, k - k0);
            __syncthreads();
            load_x(k0, chunk);
            __syncthreads();
            if (!row_active) continue;
            if constexpr (Type == kF32) {
                const float* wr = reinterpret_cast<const float*>(wrow) + k0;
                for (int kk = 0; kk < chunk; kk += 4) {
                    const float w0 = wr[kk + 0], w1 = wr[kk + 1];
                    const float w2 = wr[kk + 2], w3 = wr[kk + 3];
                    a0 = fmaf(w0, sx[(kk + 0) * 33 + lane], a0);
                    a1 = fmaf(w1, sx[(kk + 1) * 33 + lane], a1);
                    a2 = fmaf(w2, sx[(kk + 2) * 33 + lane], a2);
                    a3 = fmaf(w3, sx[(kk + 3) * 33 + lane], a3);
                }
            } else if constexpr (Type == kF16) {
                for (int kk = 0; kk < chunk; kk += 4) {
                    const float w0 = fp16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 0)));
                    const float w1 = fp16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 1)));
                    const float w2 = fp16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 2)));
                    const float w3 = fp16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 3)));
                    a0 = fmaf(w0, sx[(kk + 0) * 33 + lane], a0);
                    a1 = fmaf(w1, sx[(kk + 1) * 33 + lane], a1);
                    a2 = fmaf(w2, sx[(kk + 2) * 33 + lane], a2);
                    a3 = fmaf(w3, sx[(kk + 3) * 33 + lane], a3);
                }
            } else {
                for (int kk = 0; kk < chunk; kk += 4) {
                    const float w0 = bf16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 0)));
                    const float w1 = bf16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 1)));
                    const float w2 = bf16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 2)));
                    const float w3 = bf16_to_f32(detail::load_bytes<std::uint16_t>(wrow + 2 * (k0 + kk + 3)));
                    a0 = fmaf(w0, sx[(kk + 0) * 33 + lane], a0);
                    a1 = fmaf(w1, sx[(kk + 1) * 33 + lane], a1);
                    a2 = fmaf(w2, sx[(kk + 2) * 33 + lane], a2);
                    a3 = fmaf(w3, sx[(kk + 3) * 33 + lane], a3);
                }
            }
        }
    }
    const float acc = (a0 + a1) + (a2 + a3);
    if (row_active && s_src[lane] >= 0)
        out[std::uint64_t(token0 + lane) * out_stride + row] = acc;
}

// ---------------------------------------------------------------------------
// Multi-token prefill GEMM: one block computes a 32-row x 32-token output tile.
// Each k strip decodes the weight tile once into LDS (32 x 128 floats, reused by
// all 32 tokens) and stages the activation tile (32 x 128 floats), then threads
// (16 row groups x 16 token groups) accumulate 2 rows x 2 tokens from float4 LDS
// loads. This removes the per-4-token (dense) and per-8-token (Block32) weight
// re-reads from the legacy decode/tile paths and keeps arithmetic in the same
// A16 FP32 dequantized-weight product family.
// ---------------------------------------------------------------------------
template <std::uint32_t Type> struct Tile2Supported {
    static constexpr bool value =
        IsBlock32<Type>::value || IsBlock256<Type>::value || IsDense<Type>::value;
};

constexpr int kT2BM = 64;
constexpr int kT2BN = 32;

template <std::uint32_t Type>
constexpr int tile2_bk() {
    return IsBlock32<Type>::value ? 64 : 128;
}

template <std::uint32_t Type, int TOKS>
__launch_bounds__(256) __global__ void matmul_tile2_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    static_assert(TOKS == 16 || TOKS == 32, "matmul_tile2_kernel supports 16 or 32 tokens");
    constexpr int kBK = tile2_bk<Type>();
    constexpr int kStride = kBK + 4; // float4-aligned rows, bank-spread
    extern __shared__ __align__(16) unsigned char t2_smem[];
    float* sw = reinterpret_cast<float*>(t2_smem);
    float* sx = sw + kT2BM * kStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kT2BM;
    const int token_base = int(blockIdx.y) * TOKS;
    const int tr = tid >> 4; // 0..15 -> rows 4*tr .. 4*tr+3
    const int tt = tid & 15; // 0..15 -> tokens tt (and tt+16 when TOKS == 32)
    const int rbase = tr * 4;
    const int t0 = tt;
    const int t1 = tt + 16;

    float acc[4][2];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        acc[ri][0] = 0.0f;
        acc[ri][1] = 0.0f;
    }

#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += kBK) {
        if (k0 > 0) __syncthreads();

        // Decode this warp's 8 weight rows (BM=64, 8 warps) into sw.
#pragma unroll 1
        for (int ri = 0; ri < 8; ++ri) {
            const int rr = warp * 8 + ri;
            const int grow = row_base + rr;
            float* dst = sw + rr * kStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = lane; j < kBK; j += 32) dst[j] = 0.0f;
                continue;
            }
            if constexpr (IsBlock32<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                const int b0 = k0 >> 5;
#pragma unroll
                for (int b = 0; b < kBK / 32; ++b)
                    dst[b * 32 + lane] =
                        decode32_lane<Type>(wrow + std::uint64_t(b0 + b) * kBlockBytes, lane);
            } else if constexpr (IsBlock256<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 8;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(k0 >> 8) * kBlockBytes, (k0 >> 7) & 1,
                                lane, v, idx);
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[idx[j]] = v[j];
            } else if constexpr (Type == kF32) {
                const float* wr =
                    reinterpret_cast<const float*>(w + std::uint64_t(grow) * k * 4ull) + k0;
#pragma unroll
                for (int j = 0; j < kBK / 32; ++j) dst[lane + 32 * j] = wr[lane + 32 * j];
            } else if constexpr (Type == kF16) {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
#pragma unroll
                for (int j = 0; j < kBK / 32; ++j)
                    dst[lane + 32 * j] =
                        fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * (lane + 32 * j)));
            } else {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
#pragma unroll
                for (int j = 0; j < kBK / 32; ++j)
                    dst[lane + 32 * j] =
                        bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * (lane + 32 * j)));
            }
        }

        // Stage activation rows [token_base, token_base+TOKS) x [k0, k0+kBK) into sx.
        {
            constexpr int kVecPerTok = kBK / 4;
            constexpr int kXVec = TOKS * kVecPerTok;
            constexpr int kXIters = (kXVec + 255) / 256;
#pragma unroll
            for (int it = 0; it < kXIters; ++it) {
                const int idx = tid + it * 256;
                if (idx < kXVec) {
                    const int ld_tok = idx / kVecPerTok;
                    const int ld_j = idx - ld_tok * kVecPerTok;
                    const int gt = token_base + ld_tok;
                    int src = -1;
                    if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (src >= 0) {
                        const float* xp =
                            x + std::uint64_t(src) * k + k0 + ld_j * 4;
                        val = *reinterpret_cast<const float4*>(xp);
                    }
                    *reinterpret_cast<float4*>(sx + ld_tok * kStride + ld_j * 4) = val;
                }
            }
        }
        __syncthreads();

#pragma unroll 2
        for (int kk = 0; kk < kBK; kk += 4) {
            float4 wv[4];
            float4 x0 = *reinterpret_cast<const float4*>(sx + t0 * kStride + kk);
            float4 x1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (TOKS == 32)
                x1 = *reinterpret_cast<const float4*>(sx + t1 * kStride + kk);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
                wv[ri] = *reinterpret_cast<const float4*>(sw + (rbase + ri) * kStride + kk);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                acc[ri][0] = fmaf(wv[ri].x, x0.x, acc[ri][0]);
                if constexpr (TOKS == 32) acc[ri][1] = fmaf(wv[ri].x, x1.x, acc[ri][1]);
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                acc[ri][0] = fmaf(wv[ri].y, x0.y, acc[ri][0]);
                if constexpr (TOKS == 32) acc[ri][1] = fmaf(wv[ri].y, x1.y, acc[ri][1]);
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                acc[ri][0] = fmaf(wv[ri].z, x0.z, acc[ri][0]);
                if constexpr (TOKS == 32) acc[ri][1] = fmaf(wv[ri].z, x1.z, acc[ri][1]);
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                acc[ri][0] = fmaf(wv[ri].w, x0.w, acc[ri][0]);
                if constexpr (TOKS == 32) acc[ri][1] = fmaf(wv[ri].w, x1.w, acc[ri][1]);
            }
        }
    }

    const int gt0 = token_base + t0;
    const int gt1 = token_base + t1;
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int gr = row_base + rbase + ri;
        if (gr < rows) {
            if (gt0 < tokens) out[std::uint64_t(gt0) * out_stride + gr] = acc[ri][0];
            if constexpr (TOKS == 32)
                if (gt1 < tokens) out[std::uint64_t(gt1) * out_stride + gr] = acc[ri][1];
        }
    }
}

// 64-row x 64-token register-tiled GEMM (4x4 output tile per thread, 256 threads).
// LDS traffic per FMA is 1.33x lower than the 2x2 tile and the 64-token width
// amortizes weight decode over twice as many tokens. Block32 and dense only;
// BK=64 keeps the shared-memory tile at 34.8 KiB so multiple blocks fit per WGP.
template <std::uint32_t Type>
__launch_bounds__(256) __global__ void matmul_tile4_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kBM = 64, kBN = 64, kBK = 64, kStride = kBK + 4;
    extern __shared__ __align__(16) unsigned char t4_smem[];
    float* sw = reinterpret_cast<float*>(t4_smem);
    float* sx = sw + kBM * kStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kBM;
    const int token_base = int(blockIdx.y) * kBN;
    const int tr = tid >> 4;  // 0..15 -> rows 4*tr .. 4*tr+3
    const int tt = tid & 15;  // 0..15 -> tokens tt + {0,16,32,48}
    const int rbase = tr * 4;

    float acc[4][4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) acc[ri][ti] = 0.0f;

#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += kBK) {
        if (k0 > 0) __syncthreads();
        // Each of the 8 warps decodes 8 weight rows into sw.
#pragma unroll 1
        for (int ri = 0; ri < 8; ++ri) {
            const int rr = warp * 8 + ri;
            const int grow = row_base + rr;
            float* dst = sw + rr * kStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = lane; j < kBK; j += 32) dst[j] = 0.0f;
                continue;
            }
            if constexpr (IsBlock32<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                const int b0 = k0 >> 5;
#pragma unroll
                for (int b = 0; b < 2; ++b)
                    dst[b * 32 + lane] =
                        decode32_lane<Type>(wrow + std::uint64_t(b0 + b) * kBlockBytes, lane);
            } else if constexpr (Type == kF32) {
                const float* wr =
                    reinterpret_cast<const float*>(w + std::uint64_t(grow) * k * 4ull) + k0;
#pragma unroll
                for (int j = 0; j < 2; ++j) dst[lane + 32 * j] = wr[lane + 32 * j];
            } else if constexpr (Type == kF16) {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    dst[lane + 32 * j] =
                        fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * (lane + 32 * j)));
            } else {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    dst[lane + 32 * j] =
                        bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * (lane + 32 * j)));
            }
        }
        // Stage activation rows [token_base, token_base+64) x [k0, k0+64) into sx.
        {
            constexpr int kVecPerTok = kBK / 4; // 16
            constexpr int kXVec = kBN * kVecPerTok; // 1024 float4
            constexpr int kXIters = kXVec / 256;    // 4
#pragma unroll
            for (int it = 0; it < kXIters; ++it) {
                const int idx = tid + it * 256;
                const int ld_tok = idx / kVecPerTok;
                const int ld_j = idx - ld_tok * kVecPerTok;
                const int gt = token_base + ld_tok;
                int src = -1;
                if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (src >= 0) {
                    const float* xp = x + std::uint64_t(src) * k + k0 + ld_j * 4;
                    val = *reinterpret_cast<const float4*>(xp);
                }
                *reinterpret_cast<float4*>(sx + ld_tok * kStride + ld_j * 4) = val;
            }
        }
        __syncthreads();

#pragma unroll 2
        for (int kk = 0; kk < kBK; kk += 4) {
            float4 wv[4], xv[4];
#pragma unroll
            for (int ti = 0; ti < 4; ++ti)
                xv[ti] = *reinterpret_cast<const float4*>(sx + (tt + ti * 16) * kStride + kk);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
                wv[ri] = *reinterpret_cast<const float4*>(sw + (rbase + ri) * kStride + kk);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].x, xv[ti].x, acc[ri][ti]);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].y, xv[ti].y, acc[ri][ti]);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].z, xv[ti].z, acc[ri][ti]);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].w, xv[ti].w, acc[ri][ti]);
        }
    }

#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int gt = token_base + tt + ti * 16;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int gr = row_base + rbase + ri;
            if (gr < rows) out[std::uint64_t(gt) * out_stride + gr] = acc[ri][ti];
        }
    }
}

// 64-row x 64-token 8x8 register-tiled GEMM (64 threads, 18.4 KiB LDS for Block32/dense,
// 51.2 KiB for Block256). Each thread owns 8 rows x 8 tokens, so 256 FMAs are issued per
// 16 float4 LDS loads (1.0 B/FMA); Block256 decodes a 128-k superblock half once into the
// weight strip and consumes it in two 64-k activation sub-strips.
template <std::uint32_t Type>
__launch_bounds__(64) __global__ void matmul_tile8_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kBM = 64, kBN = 64;
    constexpr bool kBlk256 = IsBlock256<Type>::value;
    constexpr int kBK = kBlk256 ? 128 : 32;
    constexpr int kSubK = kBlk256 ? 64 : 32;
    constexpr int kSwStride = kBlk256 ? 132 : 36;
    constexpr int kSxStride = kBlk256 ? 68 : 36;
    extern __shared__ __align__(16) unsigned char t8_smem[];
    float* sw = reinterpret_cast<float*>(t8_smem);
    float* sx = sw + kBM * kSwStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kBM;
    const int token_base = int(blockIdx.y) * kBN;
    const int rg = tid >> 3;  // 0..7 -> rows rg + 8*ri
    const int tg = tid & 7;   // 0..7 -> tokens tg + 8*ti

    float acc[8][8];
#pragma unroll
    for (int ri = 0; ri < 8; ++ri)
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) acc[ri][ti] = 0.0f;

#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += kBK) {
        if (k0 > 0) __syncthreads();
        // Two warps decode 64 rows into sw (all 32 lanes cooperate on each row).
#pragma unroll 1
        for (int rri = 0; rri < 32; ++rri) {
            const int rr = warp * 32 + rri;
            const int grow = row_base + rr;
            float* dst = sw + rr * kSwStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = 0; j < (kBlk256 ? 4 : 1); ++j)
                    dst[lane + (kBlk256 ? 32 * j : 0)] = 0.0f;
            } else if constexpr (IsBlock32<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                dst[lane] = decode32_lane<Type>(wrow + std::uint64_t(k0 >> 5) * kBlockBytes, lane);
            } else if constexpr (IsBlock256<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 8;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(k0 >> 8) * kBlockBytes, (k0 >> 7) & 1,
                                lane, v, idx);
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[idx[j]] = v[j];
            } else if constexpr (Type == kF32) {
                const float* wr =
                    reinterpret_cast<const float*>(w + std::uint64_t(grow) * k * 4ull) + k0;
                dst[lane] = wr[lane];
            } else if constexpr (Type == kF16) {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
                dst[lane] = fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * lane));
            } else {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
                dst[lane] = bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * lane));
            }
        }

        constexpr int kSubCount = kBlk256 ? 2 : 1;
#pragma unroll
        for (int sub = 0; sub < kSubCount; ++sub) {
            if (sub > 0) __syncthreads();
            const int ksub = k0 + sub * kSubK;
            // Stage 64 tokens x kSubK into sx.
            {
                constexpr int kVecPerTok = kSubK / 4;
                constexpr int kXIters = (kBN * kVecPerTok) / 64;
#pragma unroll
                for (int it = 0; it < kXIters; ++it) {
                    const int idx = tid + it * 64;
                    const int ld_tok = idx / kVecPerTok;
                    const int ld_j = idx - ld_tok * kVecPerTok;
                    const int gt = token_base + ld_tok;
                    int src = -1;
                    if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (src >= 0) {
                        const float* xp = x + std::uint64_t(src) * k + ksub + ld_j * 4;
                        val = *reinterpret_cast<const float4*>(xp);
                    }
                    *reinterpret_cast<float4*>(sx + ld_tok * kSxStride + ld_j * 4) = val;
                }
            }
            __syncthreads();
            const int sw_base = sub * 64;
#pragma unroll 1
            for (int kk = 0; kk < kSubK; kk += 4) {
                float4 wv[8], xv[8];
#pragma unroll
                for (int ti = 0; ti < 8; ++ti)
                    xv[ti] = *reinterpret_cast<const float4*>(sx + (tg + ti * 8) * kSxStride + kk);
#pragma unroll
                for (int ri = 0; ri < 8; ++ri)
                    wv[ri] = *reinterpret_cast<const float4*>(sw + (rg + ri * 8) * kSwStride + sw_base + kk);
#pragma unroll
                for (int ri = 0; ri < 8; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].x, xv[ti].x, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 8; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].y, xv[ti].y, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 8; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].z, xv[ti].z, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 8; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].w, xv[ti].w, acc[ri][ti]);
            }
        }
    }

#pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        const int gt = token_base + tg + ti * 8;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const int gr = row_base + rg + ri * 8;
            if (gr < rows) out[std::uint64_t(gt) * out_stride + gr] = acc[ri][ti];
        }
    }
}

template <std::uint32_t Type>
void launch_matmul_tile8(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                         int out_stride, float* out, hipStream_t stream,
                         const int* x_row_ids, std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    const unsigned gy = static_cast<unsigned>((tokens + 63) / 64);
    constexpr std::size_t t8_smem = IsBlock256<Type>::value
        ? std::size_t(64 * 132 + 64 * 68) * sizeof(float)
        : std::size_t(64 * 36 + 64 * 36) * sizeof(float);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_tile8_kernel", gx, gy, 1, 64, 1, 1, static_cast<unsigned>(t8_smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile8_kernel<Type><<<dim3(gx, gy, 1), 64, t8_smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}

// 64-row x 64-token 4x8 register-tiled GEMM (128 threads: 16 row groups x 8 token groups).
// Same 64x64 output tile and LDS budget as tile8, but twice the warps per block, which
// roughly doubles prefill throughput on gfx1031 while keeping LDS loads bank-conflict free.
template <std::uint32_t Type>
__launch_bounds__(128) __global__ void matmul_tile8_128_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kBM = 64, kBN = 64;
    constexpr bool kBlk256 = IsBlock256<Type>::value;
    constexpr int kBK = kBlk256 ? 128 : 32;
    constexpr int kSubK = kBlk256 ? 64 : 32;
    constexpr int kSwStride = kBlk256 ? 132 : 36;
    constexpr int kSxStride = kBlk256 ? 68 : 36;
    extern __shared__ __align__(16) unsigned char t8n_smem[];
    float* sw = reinterpret_cast<float*>(t8n_smem);
    float* sx = sw + kBM * kSwStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kBM;
    const int token_base = int(blockIdx.y) * kBN;
    const int tr = tid >> 3; // 0..15 -> rows tr + 16*ri
    const int tt = tid & 7;  // 0..7  -> tokens tt + 8*ti
    float acc[4][8];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) acc[ri][ti] = 0.0f;
#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += kBK) {
        if (k0 > 0) __syncthreads();
#pragma unroll
        for (int rri = 0; rri < 16; ++rri) {
            const int rr = warp * 16 + rri;
            const int grow = row_base + rr;
            float* dst = sw + rr * kSwStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = 0; j < (kBlk256 ? 4 : 1); ++j)
                    dst[lane + (kBlk256 ? 32 * j : 0)] = 0.0f;
            } else if constexpr (IsBlock32<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                dst[lane] = decode32_lane<Type>(wrow + std::uint64_t(k0 >> 5) * kBlockBytes, lane);
            } else if constexpr (IsBlock256<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 8;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(k0 >> 8) * kBlockBytes, (k0 >> 7) & 1,
                                lane, v, idx);
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[idx[j]] = v[j];
            } else if constexpr (Type == kF32) {
                const float* wr =
                    reinterpret_cast<const float*>(w + std::uint64_t(grow) * k * 4ull) + k0;
                dst[lane] = wr[lane];
            } else if constexpr (Type == kF16) {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
                dst[lane] = fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * lane));
            } else {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
                dst[lane] = bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * lane));
            }
        }
        constexpr int kSubCount = kBlk256 ? 2 : 1;
#pragma unroll
        for (int sub = 0; sub < kSubCount; ++sub) {
            if (sub > 0) __syncthreads();
            const int ksub = k0 + sub * kSubK;
            {
                constexpr int kVecPerTok = kSubK / 4;
                constexpr int kXIters = (kBN * kVecPerTok) / 128;
#pragma unroll
                for (int it = 0; it < kXIters; ++it) {
                    const int idx = tid + it * 128;
                    const int ld_tok = idx / kVecPerTok;
                    const int ld_j = idx - ld_tok * kVecPerTok;
                    const int gt = token_base + ld_tok;
                    int src = -1;
                    if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (src >= 0) {
                        const float* xp = x + std::uint64_t(src) * k + ksub + ld_j * 4;
                        val = *reinterpret_cast<const float4*>(xp);
                    }
                    *reinterpret_cast<float4*>(sx + ld_tok * kSxStride + ld_j * 4) = val;
                }
            }
            __syncthreads();
            const int sw_base = sub * 64;
#pragma unroll 1
            for (int kk = 0; kk < kSubK; kk += 4) {
                float4 wv[4], xv[8];
#pragma unroll
                for (int ti = 0; ti < 8; ++ti)
                    xv[ti] = *reinterpret_cast<const float4*>(sx + (tt + ti * 8) * kSxStride + kk);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
                    wv[ri] = *reinterpret_cast<const float4*>(sw + (tr + ri * 16) * kSwStride +
                                                              sw_base + kk);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].x, xv[ti].x, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].y, xv[ti].y, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].z, xv[ti].z, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].w, xv[ti].w, acc[ri][ti]);
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        const int gt = token_base + tt + ti * 8;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int gr = row_base + tr + ri * 16;
            if (gr < rows) out[std::uint64_t(gt) * out_stride + gr] = acc[ri][ti];
        }
    }
}

template <std::uint32_t Type>
void launch_matmul_tile8_128(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                             int out_stride, float* out, hipStream_t stream,
                             const int* x_row_ids, std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    const unsigned gy = static_cast<unsigned>((tokens + 63) / 64);
    constexpr std::size_t smem = IsBlock256<Type>::value
        ? std::size_t(64 * 132 + 64 * 68) * sizeof(float)
        : std::size_t(64 * 36 + 64 * 36) * sizeof(float);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_tile8_128_kernel", gx, gy, 1, 128, 1, 1, static_cast<unsigned>(smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile8_128_kernel<Type><<<dim3(gx, gy, 1), 128, smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}

// 32-row x 128-token 4x4 register-tiled GEMM (256 threads: 8 row groups x 32 token groups).
// Wider token tile halves repeated weight decode for large prefill chunks; block-256 LDS is
// 50.5 KiB, block-32/dense LDS is 22.5 KiB.
template <std::uint32_t Type>
__launch_bounds__(256) __global__ void matmul_tile32x128_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kBM = 32, kBN = 128;
    constexpr bool kBlk256 = IsBlock256<Type>::value;
    constexpr int kBK = kBlk256 ? 128 : 32;
    constexpr int kSubK = kBlk256 ? 64 : 32;
    constexpr int kSwStride = kBlk256 ? 132 : 36;
    constexpr int kSxStride = kBlk256 ? 68 : 36;
    extern __shared__ __align__(16) unsigned char t32x128_smem[];
    float* sw = reinterpret_cast<float*>(t32x128_smem);
    float* sx = sw + kBM * kSwStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kBM;
    const int token_base = int(blockIdx.y) * kBN;
    const int rg = (warp & 1) * 4 + (lane >> 3); // 0..7 -> rows rg + 8*ri
    const int tg = (warp >> 1) * 8 + (lane & 7); // 0..31 -> tokens tg + 32*ti
    float acc[4][4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) acc[ri][ti] = 0.0f;
#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += kBK) {
        if (k0 > 0) __syncthreads();
#pragma unroll
        for (int rri = 0; rri < 4; ++rri) {
            const int rr = warp * 4 + rri;
            const int grow = row_base + rr;
            float* dst = sw + rr * kSwStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = 0; j < (kBlk256 ? 4 : 1); ++j)
                    dst[lane + (kBlk256 ? 32 * j : 0)] = 0.0f;
            } else if constexpr (IsBlock32<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                dst[lane] = decode32_lane<Type>(wrow + std::uint64_t(k0 >> 5) * kBlockBytes, lane);
            } else if constexpr (IsBlock256<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 8;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(k0 >> 8) * kBlockBytes, (k0 >> 7) & 1,
                                lane, v, idx);
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[idx[j]] = v[j];
            } else if constexpr (Type == kF32) {
                const float* wr =
                    reinterpret_cast<const float*>(w + std::uint64_t(grow) * k * 4ull) + k0;
                dst[lane] = wr[lane];
            } else if constexpr (Type == kF16) {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
                dst[lane] = fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * lane));
            } else {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
                dst[lane] = bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * lane));
            }
        }
        constexpr int kSubCount = kBlk256 ? 2 : 1;
#pragma unroll
        for (int sub = 0; sub < kSubCount; ++sub) {
            if (sub > 0) __syncthreads();
            const int ksub = k0 + sub * kSubK;
            {
                constexpr int kVecPerTok = kSubK / 4;
                constexpr int kXIters = (kBN * kVecPerTok) / 256;
#pragma unroll
                for (int it = 0; it < kXIters; ++it) {
                    const int idx = tid + it * 256;
                    const int ld_tok = idx / kVecPerTok;
                    const int ld_j = idx - ld_tok * kVecPerTok;
                    const int gt = token_base + ld_tok;
                    int src = -1;
                    if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (src >= 0) {
                        const float* xp = x + std::uint64_t(src) * k + ksub + ld_j * 4;
                        val = *reinterpret_cast<const float4*>(xp);
                    }
                    *reinterpret_cast<float4*>(sx + ld_tok * kSxStride + ld_j * 4) = val;
                }
            }
            __syncthreads();
            const int sw_base = sub * 64;
#pragma unroll 1
            for (int kk = 0; kk < kSubK; kk += 4) {
                float4 wv[4], xv[4];
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    xv[ti] = *reinterpret_cast<const float4*>(sx + (tg + ti * 32) * kSxStride + kk);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
                    wv[ri] = *reinterpret_cast<const float4*>(sw + (rg + ri * 8) * kSwStride +
                                                              sw_base + kk);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 4; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].x, xv[ti].x, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 4; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].y, xv[ti].y, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 4; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].z, xv[ti].z, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 4; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].w, xv[ti].w, acc[ri][ti]);
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int gt = token_base + tg + ti * 32;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int gr = row_base + rg + ri * 8;
            if (gr < rows) out[std::uint64_t(gt) * out_stride + gr] = acc[ri][ti];
        }
    }
}

template <std::uint32_t Type>
void launch_matmul_tile32x128(const std::uint8_t* wb, int rows, int k, const float* x,
                              int tokens, int out_stride, float* out, hipStream_t stream,
                              const int* x_row_ids, std::uint64_t wbytes,
                              std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + 31) / 32);
    const unsigned gy = static_cast<unsigned>((tokens + 127) / 128);
    constexpr std::size_t smem = IsBlock256<Type>::value
        ? std::size_t(32 * 132 + 128 * 68) * sizeof(float)
        : std::size_t(32 * 36 + 128 * 36) * sizeof(float);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_tile32x128_kernel", gx, gy, 1, 256, 1, 1, static_cast<unsigned>(smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile32x128_kernel<Type><<<dim3(gx, gy, 1), 256, smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}

// 64-row x 128-token 4x8 register-tiled GEMM for block-256 formats (256 threads, 51 KiB LDS).
// The 128-token weight reuse and 4x8 register tile reduce LDS traffic per FMA while the
// 32-k activation strips keep shared memory inside the 64 KiB block limit.
template <std::uint32_t Type>
__launch_bounds__(256) __global__ void matmul_tile64x128_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kBM = 64, kBN = 128, kBK = 128;
    constexpr int kSwStride = 132, kSxStride = 36;
    extern __shared__ __align__(16) unsigned char t64x128_smem[];
    float* sw = reinterpret_cast<float*>(t64x128_smem);
    float* sx = sw + kBM * kSwStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kBM;
    const int token_base = int(blockIdx.y) * kBN;
    const int rg = (warp >> 1) * 4 + (lane >> 3); // 0..15 -> rows rg + 16*ri
    const int tg = (warp & 1) * 8 + (lane & 7);   // 0..15 -> tokens tg + 16*ti
    float acc[4][8];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) acc[ri][ti] = 0.0f;
#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += kBK) {
        if (k0 > 0) __syncthreads();
#pragma unroll
        for (int rri = 0; rri < 8; ++rri) {
            const int rr = warp * 8 + rri;
            const int grow = row_base + rr;
            float* dst = sw + rr * kSwStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = 0.0f;
            } else {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 8;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(k0 >> 8) * kBlockBytes, (k0 >> 7) & 1,
                                lane, v, idx);
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[idx[j]] = v[j];
            }
        }
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            if (sub > 0) __syncthreads();
            const int ksub = k0 + sub * 32;
            {
                constexpr int kVecPerTok = 8;
                constexpr int kXIters = (kBN * kVecPerTok) / 256;
#pragma unroll
                for (int it = 0; it < kXIters; ++it) {
                    const int idx = tid + it * 256;
                    const int ld_tok = idx / kVecPerTok;
                    const int ld_j = idx - ld_tok * kVecPerTok;
                    const int gt = token_base + ld_tok;
                    int src = -1;
                    if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (src >= 0) {
                        const float* xp = x + std::uint64_t(src) * k + ksub + ld_j * 4;
                        val = *reinterpret_cast<const float4*>(xp);
                    }
                    *reinterpret_cast<float4*>(sx + ld_tok * kSxStride + ld_j * 4) = val;
                }
            }
            __syncthreads();
            const int sw_base = sub * 32;
#pragma unroll 1
            for (int kk = 0; kk < 32; kk += 4) {
                float4 wv[4], xv[8];
#pragma unroll
                for (int ti = 0; ti < 8; ++ti)
                    xv[ti] = *reinterpret_cast<const float4*>(sx + (tg + ti * 16) * kSxStride + kk);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
                    wv[ri] = *reinterpret_cast<const float4*>(sw + (rg + ri * 16) * kSwStride +
                                                              sw_base + kk);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].x, xv[ti].x, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].y, xv[ti].y, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].z, xv[ti].z, acc[ri][ti]);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti)
                        acc[ri][ti] = fmaf(wv[ri].w, xv[ti].w, acc[ri][ti]);
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        const int gt = token_base + tg + ti * 16;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int gr = row_base + rg + ri * 16;
            if (gr < rows) out[std::uint64_t(gt) * out_stride + gr] = acc[ri][ti];
        }
    }
}

template <std::uint32_t Type>
void launch_matmul_tile64x128(const std::uint8_t* wb, int rows, int k, const float* x,
                              int tokens, int out_stride, float* out, hipStream_t stream,
                              const int* x_row_ids, std::uint64_t wbytes,
                              std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    const unsigned gy = static_cast<unsigned>((tokens + 127) / 128);
    constexpr std::size_t smem = std::size_t(64 * 132 + 128 * 36) * sizeof(float);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_tile64x128_kernel", gx, gy, 1, 256, 1, 1, static_cast<unsigned>(smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile64x128_kernel<Type><<<dim3(gx, gy, 1), 256, smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}

/**
 * @brief FP16-operand / FP32-accumulate variant of the 64-row prefill GEMM.
 *
 * RDNA2 executes `V_DOT2_F32_F16` (`__builtin_amdgcn_fdot2`) at 2.06x the FP32 FMA rate while
 * still accumulating in FP32. Decoded weights and staged activations are stored in shared
 * memory as FP16, which also halves LDS traffic and cuts the shared-memory footprint from
 * 52 KiB to 26 KiB per block. Each thread owns a 4-row x 8-token register tile and issues one
 * dot2 per (row, token) pair.
 *
 * `TOKS` is the token tile width (16, 32, 64 or 128), `TPT` is the number of tokens per
 * thread (1, 2, 4 or 8) and `RG` is the number of row groups per block (16 or 32). The block
 * has `RG * (TOKS / TPT)` threads covering `RG` row groups x `TOKS/TPT` token groups; each
 * thread owns `64 / RG` rows x `TPT` tokens. Larger `RG` trades per-thread accumulator reuse
 * for more warps per block (more parallel weight decode and latency hiding), which matters for
 * short prompts and small verification batches where there are few row blocks.
 * Only the operand precision changes (weights were already low-bit quantized; activations are
 * rounded to FP16), the accumulation stays FP32.
 */
template <std::uint32_t Type, int TOKS, int TPT, int RG = 16, int BM = 64>
__launch_bounds__(RG * (TOKS / TPT)) __global__ void matmul_tile64x128_f16_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    static_assert(TOKS == 16 || TOKS == 32 || TOKS == 64 || TOKS == 128, "TOKS");
    static_assert(TPT == 1 || TPT == 2 || TPT == 4 || TPT == 8, "TPT");
    static_assert(RG == 16 || RG == 32, "RG");
    static_assert(BM == 16 || BM == 64 || BM == 128, "BM");
    static_assert(BM % RG == 0, "BM/RG");
    constexpr int kBM = BM;
    constexpr int kBN = TOKS;
    constexpr int kBK = 128;
    constexpr int kSwStride = RG == 32 ? 134 : 132, kSxStride = 36;
    constexpr int kThreads = RG * (TOKS / TPT);
    constexpr int kWarps = kThreads / 32;
    constexpr int kTG = TOKS / TPT; // token groups
    constexpr int kRI = kBM / RG;   // rows per thread
    constexpr int kRShift = RG == 32 ? 5 : 4;
    constexpr int kTabWords = iq_table_words<Type>();
    __shared__ std::uint32_t s_iq_grid[kTabWords > 0 ? kTabWords : 1];
    __shared__ std::uint8_t s_iq_signs[128];
    __shared__ std::int8_t s_iq4nl[16];
    extern __shared__ __align__(16) unsigned char t64x128_smem[];
    __half* sw = reinterpret_cast<__half*>(t64x128_smem);
    __half* sx = sw + kBM * kSwStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kBM;
    const int token_base = int(blockIdx.y) * kBN;
    const int rg = tid & (RG - 1); // 0..RG-1 -> rows rg + RG*ri
    const int tg = tid >> kRShift;  // 0..kTG-1 -> tokens tg + kTG*ti
    IqTables iq_tab = iq_tables_global();
    if constexpr (kTabWords > 0 || Type == kIQ4_NL || Type == kIQ4_XS) {
        iq_tab = load_iq_tables<Type>(s_iq_grid, s_iq_signs, s_iq4nl, tid, kThreads);
    }
    float acc[kRI][TPT];
#pragma unroll
    for (int ri = 0; ri < kRI; ++ri)
#pragma unroll
        for (int ti = 0; ti < TPT; ++ti) acc[ri][ti] = 0.0f;
#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += kBK) {
        __syncthreads();
        for (int rr = warp; rr < kBM; rr += kWarps) {
            const int grow = row_base + rr;
            __half* dst = sw + rr * kSwStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = lane; j < kBK; j += 32) dst[j] = __float2half_rn(0.0f);
            } else if constexpr (IsDense<Type>::value) {
                // Dense F32/F16/BF16 weights: k must be a multiple of 128; k0 is the element
                // offset of this 128-wide strip and each lane converts 4 consecutive values.
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(k) * BlockBytes<Type>::value;
                const int base = k0 + 4 * lane;
                if constexpr (Type == kF32) {
                    const float4 q =
                        *reinterpret_cast<const float4*>(wrow + std::uint64_t(base) * 4);
                    dst[4 * lane + 0] = __float2half_rn(q.x);
                    dst[4 * lane + 1] = __float2half_rn(q.y);
                    dst[4 * lane + 2] = __float2half_rn(q.z);
                    dst[4 * lane + 3] = __float2half_rn(q.w);
                } else if constexpr (Type == kF16) {
                    const __half* q = reinterpret_cast<const __half*>(wrow) + base;
                    dst[4 * lane + 0] = q[0];
                    dst[4 * lane + 1] = q[1];
                    dst[4 * lane + 2] = q[2];
                    dst[4 * lane + 3] = q[3];
                } else {
                    const std::uint16_t* q =
                        reinterpret_cast<const std::uint16_t*>(wrow) + base;
                    dst[4 * lane + 0] = __float2half_rn(bf16_to_f32(q[0]));
                    dst[4 * lane + 1] = __float2half_rn(bf16_to_f32(q[1]));
                    dst[4 * lane + 2] = __float2half_rn(bf16_to_f32(q[2]));
                    dst[4 * lane + 3] = __float2half_rn(bf16_to_f32(q[3]));
                }
            } else if constexpr (IsBlock32<Type>::value) {
                // Block-32 formats use 17 B/32-value blocks (MXFP4) and are staged 128
                // K-elements at a time here: four 32-value blocks per lane.
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                const int b0 = k0 >> 5;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    dst[j * 32 + lane] = __float2half_rn(
                        decode32_lane<Type>(wrow + std::uint64_t(b0 + j) * kBlockBytes,
                                              lane));
            } else {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 8;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(k0 >> 8) * kBlockBytes, (k0 >> 7) & 1,
                                 lane, v, idx, iq_tab);
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[idx[j]] = __float2half_rn(v[j]);
            }
        }
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            if (sub > 0) __syncthreads();
            const int ksub = k0 + sub * 32;
            {
                constexpr int kVecPerTok = 8;
                constexpr int kXVec = kBN * kVecPerTok;
                constexpr int kXIters = (kXVec + kThreads - 1) / kThreads;
#pragma unroll
                for (int it = 0; it < kXIters; ++it) {
                    const int idx = tid + it * kThreads;
                    if (idx >= kXVec) break;
                    const int ld_tok = idx / kVecPerTok;
                    const int ld_j = idx - ld_tok * kVecPerTok;
                    const int gt = token_base + ld_tok;
                    int src = -1;
                    if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (src >= 0) {
                        const float* xp = x + std::uint64_t(src) * k + ksub + ld_j * 4;
                        val = *reinterpret_cast<const float4*>(xp);
                    }
                    __half* d = sx + ld_tok * kSxStride + ld_j * 4;
                    d[0] = __float2half_rn(val.x);
                    d[1] = __float2half_rn(val.y);
                    d[2] = __float2half_rn(val.z);
                    d[3] = __float2half_rn(val.w);
                }
            }
            __syncthreads();
            const int sw_base = sub * 32;
#pragma unroll 1
            for (int kk = 0; kk < 32; kk += 2) {
                __half2 wv[kRI], xv[TPT];
#pragma unroll
                for (int ti = 0; ti < TPT; ++ti)
                    xv[ti] = *reinterpret_cast<const __half2*>(
                        sx + (tg + ti * kTG) * kSxStride + kk);
#pragma unroll
                for (int ri = 0; ri < kRI; ++ri)
                    wv[ri] = *reinterpret_cast<const __half2*>(
                        sw + (rg + ri * RG) * kSwStride + sw_base + kk);
#pragma unroll
                for (int ri = 0; ri < kRI; ++ri)
#pragma unroll
                    for (int ti = 0; ti < TPT; ++ti)
                        acc[ri][ti] =
                            __builtin_amdgcn_fdot2(wv[ri], xv[ti], acc[ri][ti], false);
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < TPT; ++ti) {
        const int gt = token_base + tg + ti * kTG;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < kRI; ++ri) {
            const int gr = row_base + rg + ri * RG;
            if (gr < rows) out[std::uint64_t(gt) * out_stride + gr] = acc[ri][ti];
        }
    }
}

template <std::uint32_t Type>
void launch_matmul_tile64x128_f16(const std::uint8_t* wb, int rows, int k, const float* x,
                                   int tokens, int out_stride, float* out, hipStream_t stream,
                                   const int* x_row_ids, std::uint64_t wbytes,
                                   std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + (IsBlock32<Type>::value ? 15 : 63)) /
                                               (IsBlock32<Type>::value ? 16 : 64));
    auto go = [&](auto toks_tag, auto tpt_tag, auto rg_tag) {
        constexpr int TOKS = decltype(toks_tag)::value;
        constexpr int TPT = decltype(tpt_tag)::value;
        constexpr int RG = IsBlock32<Type>::value ?
            16 : decltype(rg_tag)::value;
        // Block-32 types use a 16-row tile: for a 512-row projection the 64-row
        // tile only created 8 workgroups on a 40-CU gfx1031 (20% occupancy), while
        // the 16-row tile keeps the same 256-thread mapping with 32 workgroups and
        // lower register pressure. Larger types keep the 64-row tile.
        constexpr int BM = IsBlock32<Type>::value ? 16 : 64;
        constexpr int kThreads = RG * (TOKS / TPT);
        const unsigned gy = static_cast<unsigned>((tokens + TOKS - 1) / TOKS);
        constexpr int kSwStride = RG == 32 ? 134 : 132;
        constexpr std::size_t smem =
            std::size_t(BM * kSwStride + TOKS * 36) * sizeof(__half);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            Type == kMXFP4 ? "matmul_mxfp4_prefill_kernel"
                            : (RG == 32 ? "matmul_tile64x128_f16_kernel_rg32"
                                         : "matmul_tile64x128_f16_kernel"),
            gx, gy, 1, kThreads, 1, 1,
            static_cast<unsigned>(smem), wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
        matmul_tile64x128_f16_kernel<Type, TOKS, TPT, RG, BM><<<dim3(gx, gy, 1), kThreads,
                                                                 smem, stream>>>(
            wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
    };
    const char* toks_env = std::getenv("ROCMINFER_RDNA2_F16_TOKS");
    const char* tpt_env = std::getenv("ROCMINFER_RDNA2_F16_TPT");
    const int want_toks = toks_env ? std::atoi(toks_env) : 0;
    const int want_tpt = tpt_env ? std::atoi(tpt_env) : 0;
    const char* rg_env = std::getenv("ROCMINFER_RDNA2_F16_RG");
    const int want_rg = rg_env ? std::atoi(rg_env) : 0;
    // RG32 was tested as a Muse/IQ latency-hiding hypothesis, but the controlled gfx1031
    // A/B regressed Muse short prefill (34.7 -> 41.4 tok/s when forced back to RG16) without
    // improving decode. Keep the lower-register RG16 mapping as the production default and
    // retain RG32 only as an explicit diagnostic override. Both preserve GGUF bytes and the
    // FP32 accumulation contract.
    const bool wide_rows = want_rg == 32;
    auto rg16 = std::integral_constant<int, 16>{};
    auto rg32 = std::integral_constant<int, 32>{};
    auto dispatch = [&](auto rg_tag) {
        int ntoks = want_toks;
        if (ntoks != 16 && ntoks != 32 && ntoks != 64 && ntoks != 128)
            ntoks = tokens <= 16 ? 16 : tokens <= 32 ? 32 : tokens <= 64 ? 64 : 128;
        int ntpt = want_tpt;
        if (ntpt <= 0) ntpt = ntoks <= 16 ? 1 : (ntoks <= 32 ? 2 : (ntoks <= 64 ? 4 : 8));
        if (ntoks == 16) {
            if (ntpt == 8) go(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{}, rg_tag);
            else if (ntpt == 4) go(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, rg_tag);
            else if (ntpt == 2) go(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{}, rg_tag);
            else go(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{}, rg_tag);
        } else if (ntoks == 32) {
            if (ntpt == 8) go(std::integral_constant<int, 32>{}, std::integral_constant<int, 8>{}, rg_tag);
            else if (ntpt == 4) go(std::integral_constant<int, 32>{}, std::integral_constant<int, 4>{}, rg_tag);
            else go(std::integral_constant<int, 32>{}, std::integral_constant<int, 2>{}, rg_tag);
        } else if (ntoks == 64) {
            if (ntpt == 4) go(std::integral_constant<int, 64>{}, std::integral_constant<int, 4>{}, rg_tag);
            else go(std::integral_constant<int, 64>{}, std::integral_constant<int, 8>{}, rg_tag);
        } else {
            go(std::integral_constant<int, 128>{}, std::integral_constant<int, 8>{}, rg_tag);
        }
    };
    if (wide_rows) dispatch(rg32);
    else dispatch(rg16);
}

/**
 * @brief Betelgeuse-style 128-row x 64-token IQ GEMM.
 *
 * Muse's 256-value IQ superblocks make row reconstruction a material part of
 * prefill cost. This route gives one workgroup 128 output rows and 64 tokens,
 * so each decoded half-superblock is consumed by a larger output tile. It
 * retains the same FP16 operand / FP32 accumulation contract as the existing
 * tile and is restricted to the explicit Muse dispatch below.
 */
template <std::uint32_t Type>
void launch_matmul_muse_128x64(const std::uint8_t* wb, int rows, int k, const float* x,
                               int tokens, int out_stride, float* out, hipStream_t stream,
                               const int* x_row_ids, std::uint64_t wbytes,
                               std::uint64_t out_bytes) {
    constexpr int TOKS = 64, TPT = 8, RG = 32, BM = 128;
    constexpr int kThreads = RG * (TOKS / TPT);
    const unsigned gx = static_cast<unsigned>((rows + BM - 1) / BM);
    const unsigned gy = static_cast<unsigned>((tokens + TOKS - 1) / TOKS);
    constexpr int kSwStride = 134;
    constexpr std::size_t smem = std::size_t(BM * kSwStride + TOKS * 36) * sizeof(__half);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_muse_128x64_f16_kernel", gx, gy, 1, kThreads, 1, 1,
        static_cast<unsigned>(smem), wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile64x128_f16_kernel<Type, TOKS, TPT, RG, BM><<<dim3(gx, gy, 1), kThreads, smem,
                                                               stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}

// Small-row projection (rows <= 8, dense F32/F16/BF16): two warps per block, each warp
// holds four tokens and shares each weight load across the four token accumulators.
template <std::uint32_t Type>
__launch_bounds__(64) __global__ void matmul_smallrow_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tbase = int(blockIdx.x) * 8 + warp * 4;
    const float* xp[4];
    bool active[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int gt = tbase + t;
        bool ok = gt < tokens;
        int src = gt;
        if (ok && x_row_ids) src = x_row_ids[gt];
        ok = ok && src >= 0 && src < tokens;
        active[t] = ok;
        xp[t] = ok ? x + std::uint64_t(src) * k : nullptr;
    }
    float acc[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[r][t] = 0.0f;
    if constexpr (Type == kF32) {
        const float* wf = reinterpret_cast<const float*>(w);
        const int kvec = k & ~3;
        for (int base = lane * 4; base < kvec; base += 128) {
            float4 xv[4];
#pragma unroll
            for (int t = 0; t < 4; ++t)
                xv[t] = active[t] ? *reinterpret_cast<const float4*>(xp[t] + base)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r >= rows) continue;
                const float4 wv = *reinterpret_cast<const float4*>(
                    wf + std::uint64_t(r) * k + base);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    acc[r][t] = fmaf(wv.x, xv[t].x, acc[r][t]);
                    acc[r][t] = fmaf(wv.y, xv[t].y, acc[r][t]);
                    acc[r][t] = fmaf(wv.z, xv[t].z, acc[r][t]);
                    acc[r][t] = fmaf(wv.w, xv[t].w, acc[r][t]);
                }
            }
        }
        for (int kk = kvec + lane; kk < k; kk += 32) {
            float xv[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) xv[t] = active[t] ? xp[t][kk] : 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r >= rows) continue;
                const float wv = wf[std::uint64_t(r) * k + kk];
#pragma unroll
                for (int t = 0; t < 4; ++t) acc[r][t] = fmaf(wv, xv[t], acc[r][t]);
            }
        }
    } else {
        for (int kk = lane; kk < k; kk += 32) {
            float xv[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) xv[t] = active[t] ? xp[t][kk] : 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r >= rows) continue;
                float wv;
                if constexpr (Type == kF16) {
                    const std::uint8_t* wr = w + (std::uint64_t(r) * k + kk) * 2;
                    wv = fp16_to_f32(detail::load_bytes<std::uint16_t>(wr));
                } else {
                    const std::uint8_t* wr = w + (std::uint64_t(r) * k + kk) * 2;
                    wv = bf16_to_f32(detail::load_bytes<std::uint16_t>(wr));
                }
#pragma unroll
                for (int t = 0; t < 4; ++t) acc[r][t] = fmaf(wv, xv[t], acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r >= rows) continue;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (!active[t]) continue;
            const float s = warp_sum_32(acc[r][t]);
            if (lane == 0) out[std::uint64_t(tbase + t) * out_stride + r] = s;
        }
    }
}

template <std::uint32_t Type>
void launch_matmul_smallrow(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                            int out_stride, float* out, hipStream_t stream,
                            const int* x_row_ids, std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((tokens + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_smallrow_kernel", gx, 1, 1, 64, 1, 1, 0,
        wbytes * std::uint64_t((tokens + 3) / 4) + std::uint64_t(tokens) * k * 4ull, out_bytes);
    matmul_smallrow_kernel<Type><<<dim3(gx, 1, 1), 64, 0, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}

// Vectorized F32 decode GEMV for small output-row counts (rows <= 512, one token). One block
// per row with float4 weight/activation loads; replaces the scalar split-K decode kernel whose
// tiny grids (4 blocks for the 4x10240 hyper-connection down projections) were latency-bound.
__global__ __launch_bounds__(256) void matmul_f32_rowblock_kernel(
    const float* __restrict__ w, int rows, int k, const float* __restrict__ x,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* wr = w + std::uint64_t(row) * k;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if ((k & 3) == 0) {
        const int kvec = k >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = tid; i < kvec; i += int(blockDim.x)) {
            const float4 wv = w4[i];
            const float4 xv = x4[i];
            a0 = fmaf(wv.x, xv.x, a0);
            a1 = fmaf(wv.y, xv.y, a1);
            a2 = fmaf(wv.z, xv.z, a2);
            a3 = fmaf(wv.w, xv.w, a3);
        }
    } else {
        for (int i = tid; i < k; i += int(blockDim.x)) {
            const float wv = wr[i];
            const float xv = x[i];
            a0 = fmaf(wv, xv, a0);
        }
    }
    float s = warp_sum_32((a0 + a1) + (a2 + a3));
    __shared__ float sh[32];
    if ((tid & 31) == 0) sh[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        const int nw = int(blockDim.x) >> 5;
        for (int i = 0; i < nw; ++i) t += sh[i];
        out[row] = t;
    }
}

// Direct block-32 Q5_1 decode GEMV for short K (<= 512, one token): one warp per row, full
// eight-block groups decode four lanes per block, and the remaining blocks are paired so two
// blocks share a warp with sixteen lanes each instead of leaving most lanes idle.
__global__ __launch_bounds__(256) void matmul_q51_short_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = int(blockIdx.x) * 8 + warp;
    if (row >= rows) return;
    const int blocks = k >> 5;
    const std::uint8_t* wrow = w + std::uint64_t(row) * blocks * 24ull;
    float acc = 0.0f;
    const int full_groups = blocks >> 3;
    const int block_local = lane >> 2;
    const int sub = lane & 3;
    for (int g = 0; g < full_groups; ++g) {
        const int b = g * 8 + block_local;
        const std::uint8_t* blk = wrow + std::uint64_t(b) * 24ull;
        const float d = detail::half_at(blk);
        const float m = detail::half_at(blk + 2);
        const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 4);
        const std::uint32_t qw = detail::load_bytes<std::uint32_t>(blk + 8 + sub * 4);
        const int jbase = sub * 4;
        float wlo[4], whi[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = int((qw >> (8 * j)) & 0xFFu);
            const int lo = (q & 15) | (((qh >> (jbase + j)) & 1u) << 4);
            const int hi = (q >> 4) | (((qh >> (jbase + j + 16)) & 1u) << 4);
            wlo[j] = float(lo) * d + m;
            whi[j] = float(hi) * d + m;
        }
        const int base = b * 32 + sub * 4;
        const float4 xl = *reinterpret_cast<const float4*>(x + base);
        const float4 xh = *reinterpret_cast<const float4*>(x + base + 16);
        const float t0 = fmaf(wlo[0], xl.x, whi[0] * xh.x);
        const float t1 = fmaf(wlo[1], xl.y, whi[1] * xh.y);
        const float t2 = fmaf(wlo[2], xl.z, whi[2] * xh.z);
        const float t3 = fmaf(wlo[3], xl.w, whi[3] * xh.w);
        acc += (t0 + t1) + (t2 + t3);
    }
    const int rem = blocks - full_groups * 8;
    for (int pair = 0; pair * 2 < rem; ++pair) {
        const int half = lane >> 4;
        const int L = lane & 15;
        const int blk_in_rem = pair * 2 + half;
        if (blk_in_rem >= rem) continue;
        const int b = full_groups * 8 + blk_in_rem;
        const std::uint8_t* blk = wrow + std::uint64_t(b) * 24ull;
        const float d = detail::half_at(blk);
        const float m = detail::half_at(blk + 2);
        const std::uint32_t qh = detail::load_bytes<std::uint32_t>(blk + 4);
        const std::uint8_t qsb = blk[8 + L];
        const int lo = int(qsb & 15) | (int((qh >> L) & 1u) << 4);
        const int hi = int(qsb >> 4) | (int((qh >> (L + 16)) & 1u) << 4);
        const int base = b * 32 + L;
        acc += fmaf(float(lo) * d + m, x[base], (float(hi) * d + m) * x[base + 16]);
    }
    acc = warp_sum_32(acc);
    if (lane == 0) out[row] = acc;
}

void launch_matmul_f32_rowblock(const std::uint8_t* wb, int rows, int k, const float* x,
                                float* out, hipStream_t stream, std::uint64_t wbytes,
                                std::uint64_t out_bytes, unsigned block) {
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_f32_rowblock_kernel", static_cast<unsigned>(rows), 1, 1, block, 1, 1, 0,
        wbytes + std::uint64_t(k) * 4ull, out_bytes);
    matmul_f32_rowblock_kernel<<<dim3(static_cast<unsigned>(rows), 1, 1), block, 0, stream>>>(
        reinterpret_cast<const float*>(wb), rows, k, x, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}

void launch_matmul_q51_short(const std::uint8_t* wb, int rows, int k, const float* x,
                             float* out, hipStream_t stream, std::uint64_t wbytes,
                             std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_q51_short_kernel", gx, 1, 1, 256, 1, 1, 0,
        wbytes + std::uint64_t(k) * 4ull, out_bytes);
    matmul_q51_short_kernel<<<dim3(gx, 1, 1), 256, 0, stream>>>(
        wb, rows, k, x, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}

// 64-row x 32-token 4x4 register-tiled GEMM (128 threads: 16 row groups x 8 token groups).
// Lower thread count and footprint than tile8 give much better WGP occupancy on small row
// counts (expert matrices, hyper-connection projections); rows are strided by 16 and tokens
// by 8 to keep the float4 LDS bank groups conflict-free inside each warp.
template <std::uint32_t Type>
__launch_bounds__(128) __global__ void matmul_tile4s_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end,
    int split_ksteps, float* __restrict__ partials) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr bool kBlk256 = IsBlock256<Type>::value;
    constexpr int kBM = 64, kBN = 32;
    constexpr int kBK = kBlk256 ? 128 : 64;
    constexpr int kStride = kBK + 4;
    extern __shared__ __align__(16) unsigned char t4s_smem[];
    float* sw = reinterpret_cast<float*>(t4s_smem);
    float* sx = sw + kBM * kStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kBM;
    const int token_base = int(blockIdx.y) * kBN;
    const int tr = tid >> 3;  // 0..15 -> rows tr + 16*ri
    const int tt = tid & 7;   // 0..7  -> tokens tt + 8*ti

    float acc[4][4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) acc[ri][ti] = 0.0f;

    // Split-K: block z owns one contiguous K slice; split_ksteps == 0 keeps the whole row.
    const int k_begin = split_ksteps > 0 ? int(blockIdx.z) * split_ksteps * kBK : 0;
    const int k_slice_end = k_begin + split_ksteps * kBK;
    const int k_end = split_ksteps > 0 ? (k_slice_end < k ? k_slice_end : k) : k;

#pragma unroll 1
    for (int k0 = k_begin; k0 < k_end; k0 += kBK) {
        if (k0 > k_begin) __syncthreads();
        // Four warps decode 16 rows each into sw.
        if constexpr (Type == kF32) {
            float4 wt[8];
            const int chunk = lane & 15;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int rr = warp * 16 + (j >> 1) * 2 + ((j & 1)) * 0;
                const int row2 = warp * 16 + j * 2 + (lane >> 4);
                const int grow = row_base + row2;
                if (grow < rows) {
                    const float* p = reinterpret_cast<const float*>(w) +
                                     std::uint64_t(grow) * k + k0 + chunk * 4;
                    wt[j] = *reinterpret_cast<const float4*>(p);
                } else {
                    wt[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                (void)rr;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row2 = warp * 16 + j * 2 + (lane >> 4);
                *reinterpret_cast<float4*>(sw + row2 * kStride + chunk * 4) = wt[j];
            }
        } else {
#pragma unroll 1
        for (int ri = 0; ri < 16; ++ri) {
            const int rr = warp * 16 + ri;
            const int grow = row_base + rr;
            float* dst = sw + rr * kStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = lane; j < kBK; j += 32) dst[j] = 0.0f;
                continue;
            }
            if constexpr (IsBlock32<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                const int b0 = k0 >> 5;
#pragma unroll
                for (int b = 0; b < kBK / 32; ++b)
                    dst[b * 32 + lane] =
                        decode32_lane<Type>(wrow + std::uint64_t(b0 + b) * kBlockBytes, lane);
            } else if constexpr (IsBlock256<Type>::value) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 8;
                const std::uint8_t* wrow =
                    w + std::uint64_t(grow) * std::uint64_t(blocks) * kBlockBytes;
                float v[4];
                int idx[4];
                decode128<Type>(wrow + std::uint64_t(k0 >> 8) * kBlockBytes, (k0 >> 7) & 1,
                                lane, v, idx);
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[idx[j]] = v[j];
            } else if constexpr (Type == kF32) {
                const float* wr =
                    reinterpret_cast<const float*>(w + std::uint64_t(grow) * k * 4ull) + k0;
#pragma unroll
                for (int j = 0; j < kBK / 32; ++j) dst[lane + 32 * j] = wr[lane + 32 * j];
            } else if constexpr (Type == kF16) {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
#pragma unroll
                for (int j = 0; j < kBK / 32; ++j)
                    dst[lane + 32 * j] =
                        fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * (lane + 32 * j)));
            } else {
                const std::uint8_t* wr = w + std::uint64_t(grow) * k * 2ull + 2ull * k0;
#pragma unroll
                for (int j = 0; j < kBK / 32; ++j)
                    dst[lane + 32 * j] =
                        bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * (lane + 32 * j)));
            }
        }
        }
        // Stage 32 tokens x kBK into sx.
        {
            constexpr int kVecPerTok = kBK / 4;
            constexpr int kXVec = kBN * kVecPerTok;
            constexpr int kXIters = kXVec / 128;
            float4 xt[kXIters];
#pragma unroll
            for (int it = 0; it < kXIters; ++it) {
                const int idx = tid + it * 128;
                const int ld_tok = idx / kVecPerTok;
                const int ld_j = idx - ld_tok * kVecPerTok;
                const int gt = token_base + ld_tok;
                int src = -1;
                if (gt < tokens) src = x_row_ids ? x_row_ids[gt] : gt;
                xt[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (src >= 0) {
                    const float* xp = x + std::uint64_t(src) * k + k0 + ld_j * 4;
                    xt[it] = *reinterpret_cast<const float4*>(xp);
                }
            }
#pragma unroll
            for (int it = 0; it < kXIters; ++it) {
                const int idx = tid + it * 128;
                const int ld_tok = idx / kVecPerTok;
                const int ld_j = idx - ld_tok * kVecPerTok;
                *reinterpret_cast<float4*>(sx + ld_tok * kStride + ld_j * 4) = xt[it];
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int kk = 0; kk < kBK; kk += 4) {
            float4 wv[4], xv[4];
#pragma unroll
            for (int ti = 0; ti < 4; ++ti)
                xv[ti] = *reinterpret_cast<const float4*>(sx + (tt + 8 * ti) * kStride + kk);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
                wv[ri] = *reinterpret_cast<const float4*>(sw + (tr + 16 * ri) * kStride + kk);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].x, xv[ti].x, acc[ri][ti]);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].y, xv[ti].y, acc[ri][ti]);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].z, xv[ti].z, acc[ri][ti]);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    acc[ri][ti] = fmaf(wv[ri].w, xv[ti].w, acc[ri][ti]);
        }
    }

    if (partials != nullptr) {
        float* pb = partials + ((std::uint64_t(blockIdx.z) * gridDim.y + blockIdx.y) *
                                    gridDim.x +
                                blockIdx.x) *
                                    2048ull;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti)
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
                pb[(tt + 8 * ti) * 64 + (tr + 16 * ri)] = acc[ri][ti];
        return;
    }
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int gt = token_base + tt + 8 * ti;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int gr = row_base + tr + 16 * ri;
            if (gr < rows) out[std::uint64_t(gt) * out_stride + gr] = acc[ri][ti];
        }
    }
}

// Deterministic split-K reduction for matmul_tile4s: partials[z][y][x][tok 32][row 64]
// summed in ascending z order into out, so the result never depends on block scheduling.
__launch_bounds__(128) __global__ void matmul_splitk_reduce_kernel(
    const float* __restrict__ partials, int splits, int rows, int tokens, int out_stride,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = int(threadIdx.x);
    const int tr = tid >> 3;
    const int tt = tid & 7;
    const int row_base = int(blockIdx.x) * 64;
    const int token_base = int(blockIdx.y) * 32;
    const float* pbase = partials +
                        (std::uint64_t(blockIdx.y) * gridDim.x + blockIdx.x) * 2048ull;
    const std::uint64_t zstride = std::uint64_t(gridDim.x) * gridDim.y * 2048ull;
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int gt = token_base + tt + 8 * ti;
        if (gt >= tokens) continue;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int gr = row_base + tr + 16 * ri;
            if (gr >= rows) continue;
            float sum = 0.0f;
            for (int z = 0; z < splits; ++z)
                sum += pbase[std::uint64_t(z) * zstride + (tt + 8 * ti) * 64 + (tr + 16 * ri)];
            out[std::uint64_t(gt) * out_stride + gr] = sum;
        }
    }
}

template <std::uint32_t Type>
void launch_matmul_tile4s(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                          int out_stride, float* out, hipStream_t stream,
                          const int* x_row_ids, std::uint64_t wbytes, std::uint64_t out_bytes,
                          float* splitk_scratch = nullptr,
                          std::uint64_t splitk_floats = 0) {
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    const unsigned gy = static_cast<unsigned>((tokens + 31) / 32);
    constexpr std::size_t stride = (IsBlock256<Type>::value ? 128 : 64) + 4;
    constexpr std::size_t t4s_smem = std::size_t(64 + 32) * stride * sizeof(float);
    constexpr int kBK = IsBlock256<Type>::value ? 128 : 64;
    // Split-K fills the card when the row/token grid alone leaves most CUs idle
    // (skinny weight matrices at short token counts). The reduction order is fixed.
    unsigned split = 1;
    if (splitk_scratch != nullptr && k >= 1024) {
        const unsigned blocks = gx * gy;
        if (blocks < 40) {
            split = blocks * 8 <= 40 ? 8 : blocks * 4 <= 40 ? 4 : blocks * 2 <= 40 ? 2 : 1;
            const int ksteps = (k + kBK - 1) / kBK;
            while (split > 1 && ksteps < int(split) * 2) split >>= 1;
            if (splitk_floats < std::uint64_t(split) * blocks * 2048ull) split = 1;
        }
    }
    const int ksteps = (k + kBK - 1) / kBK;
    const int split_ksteps =
        split > 1 ? (ksteps + int(split) - 1) / int(split) : 0;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_tile4s_kernel", gx, gy, split, 128, 1, 1, static_cast<unsigned>(t4s_smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile4s_kernel<Type><<<dim3(gx, gy, split), 128, t4s_smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end,
        split_ksteps, split > 1 ? splitk_scratch : nullptr);
    ::rocminfer::detail::trace_end_kernel();
    if (split > 1) {
        auto ts2 = ::rocminfer::detail::trace_begin_kernel(
            "matmul_splitk_reduce_kernel", gx, gy, 1, 128, 1, 1, 0,
            std::uint64_t(split) * gx * gy * 2048ull * 4ull, out_bytes);
        matmul_splitk_reduce_kernel<<<dim3(gx, gy, 1), 128, 0, stream>>>(
            splitk_scratch, int(split), rows, tokens, out_stride, out, ts2.slot, ts2.block_end);
        ::rocminfer::detail::trace_end_kernel();
    }
}

template <std::uint32_t Type>
void launch_matmul_tile2(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                         int out_stride, float* out, hipStream_t stream,
                         const int* x_row_ids, std::uint64_t wbytes, std::uint64_t out_bytes) {
    constexpr int kStride = tile2_bk<Type>() + 4;
    constexpr std::size_t t2_smem =
        std::size_t(kT2BM + kT2BN) * kStride * sizeof(float);
    if (tokens <= 16) {
        constexpr int TOKS = 16;
        const unsigned gx = static_cast<unsigned>((rows + kT2BM - 1) / kT2BM);
        const unsigned gy = static_cast<unsigned>((tokens + TOKS - 1) / TOKS);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "matmul_tile2_kernel", gx, gy, 1, 256, 1, 1, static_cast<unsigned>(t2_smem),
            wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
        matmul_tile2_kernel<Type, TOKS><<<dim3(gx, gy, 1), 256, t2_smem, stream>>>(
            wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        return;
    }
    constexpr int TOKS = 32;
    const unsigned gx = static_cast<unsigned>((rows + kT2BM - 1) / kT2BM);
    const unsigned gy = static_cast<unsigned>((tokens + TOKS - 1) / TOKS);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_tile2_kernel", gx, gy, 1, 256, 1, 1, static_cast<unsigned>(t2_smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile2_kernel<Type, TOKS><<<dim3(gx, gy, 1), 256, t2_smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}

template <std::uint32_t Type, int RW>
void launch_matmul_decode_multirow(const std::uint8_t* wb, int rows, int k, const float* x,
                                   int out_stride, float* out, hipStream_t stream,
                                   std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned grid = static_cast<unsigned>((rows + 8 * RW - 1) / (8 * RW));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_decode_multirow_kernel", grid, 1, 1, 256, 1, 1, 0,
        wbytes + std::uint64_t(k) * 4ull, out_bytes);
    matmul_decode_multirow_kernel<Type, RW><<<grid, 256, 0, stream>>>(
        wb, rows, k, x, out_stride, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <std::uint32_t Type, int NT, int SK>
void launch_matmul_decode(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                          int token0, int out_stride, float* out, hipStream_t stream,
                          const int* x_row_ids, std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned grid = SK == 1 ? static_cast<unsigned>((rows + 7) / 8)
                                   : static_cast<unsigned>(rows);
    const unsigned block = SK == 1 ? 256u : 128u;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_decode_kernel", grid, 1, 1, block, 1, 1, 0, wbytes + std::uint64_t(k) * 4ull,
        out_bytes);
    matmul_decode_kernel<Type, NT, SK><<<grid, block, 0, stream>>>(
        wb, rows, k, x, tokens, token0, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}

/**
 * @brief Quant types eligible for the multi-row/multi-token block-256 decode kernel.
 *
 * Restricted to the low-bit IQ/K types whose per-weight decode cost dominates their
 * effective bandwidth; Q4_K/Q5_K/Q6_K keep their tuned decode paths.
 */
template <std::uint32_t Type> struct MultirowNTType { static constexpr bool value = false; };
template <> struct MultirowNTType<kIQ2_XXS> { static constexpr bool value = true; };
template <> struct MultirowNTType<kIQ2_XS> { static constexpr bool value = true; };
template <> struct MultirowNTType<kIQ1_S> { static constexpr bool value = true; };
template <> struct MultirowNTType<kIQ2_S> { static constexpr bool value = true; };
template <> struct MultirowNTType<kIQ3_S> { static constexpr bool value = true; };
template <> struct MultirowNTType<kIQ3_XXS> { static constexpr bool value = true; };
template <> struct MultirowNTType<kIQ4_XS> { static constexpr bool value = true; };
template <> struct MultirowNTType<kQ2_K> { static constexpr bool value = true; };
template <> struct MultirowNTType<kQ3_K> { static constexpr bool value = true; };

/**
 * @brief Launch the multi-row/multi-token block-256 decode kernel.
 *
 * @param wb        Weight base pointer.
 * @param rows      Number of output rows.
 * @param k         Inner dimension.
 * @param x         Activation rows.
 * @param tokens    Total activation rows.
 * @param token0    First token index for this launch.
 * @param out_stride Output row stride.
 * @param out       Output buffer.
 * @param stream    HIP stream.
 * @param x_row_ids Optional token remap table.
 * @param wbytes    Weight bytes for tracing.
 * @param out_bytes Output bytes for tracing.
 */
template <std::uint32_t Type, int RW, int NT>
void launch_matmul_decode_multirow_nt(const std::uint8_t* wb, int rows, int k, const float* x,
                                        int tokens, int token0, int out_stride, float* out,
                                        hipStream_t stream, const int* x_row_ids,
                                        std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned grid = static_cast<unsigned>((rows + 8 * RW - 1) / (8 * RW));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_decode_multirow_nt_kernel", grid, 1, 1, 256, 1, 1, 0,
        wbytes + std::uint64_t(k) * 4ull, out_bytes);
    matmul_decode_multirow_nt_kernel<Type, RW, NT><<<grid, 256, 0, stream>>>(
        wb, rows, k, x, tokens, token0, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <std::uint32_t Type>
void launch_matmul_tile(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                        int out_stride, float* out, hipStream_t stream, const int* x_row_ids,
                        std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + 7) / 8);
    const unsigned gy = static_cast<unsigned>((tokens + 31) / 32);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_tile_kernel", gx, gy, 1, 256, 1, 1, 0, wbytes * gy + std::uint64_t(k) * 4ull,
        out_bytes);
    matmul_tile_kernel<Type><<<dim3(gx, gy, 1), 256, 0, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}

template <std::uint32_t Type>
void launch_matmul_type(const void* w, int rows, int k, const float* x, int tokens,
                        int out_stride, float* out, hipStream_t stream,
                        const int* x_row_ids, float* splitk_scratch = nullptr,
                        std::uint64_t splitk_floats = 0) {
    const auto* wb = static_cast<const std::uint8_t*>(w);
    std::uint64_t row_bytes = 0;
    if constexpr (IsBlock256<Type>::value)
        row_bytes = std::uint64_t(k / 256) * BlockBytes<Type>::value;
    else if constexpr (IsBlock32<Type>::value)
        row_bytes = std::uint64_t(k / 32) * BlockBytes<Type>::value;
    else if constexpr (IsBlock64<Type>::value)
        row_bytes = std::uint64_t(k / 64) * BlockBytes<Type>::value;
    else if constexpr (IsBlock128<Type>::value)
        row_bytes = std::uint64_t(k / 128) * BlockBytes<Type>::value;
    else if constexpr (IsNvfp4<Type>::value)
        row_bytes = std::uint64_t(k / 64) * 36;
    else
        row_bytes = std::uint64_t(k) * BlockBytes<Type>::value;
    const std::uint64_t wbytes = std::uint64_t(rows) * row_bytes;
    const std::uint64_t out_bytes = std::uint64_t(tokens) * std::uint64_t(rows) * 4ull;
    if constexpr (IsBlock256<Type>::value && MultirowNTType<Type>::value) {
        if (tokens >= 1 && tokens <= 8 && x_row_ids == nullptr && (k & 255) == 0 &&
            rows >= 16 && std::getenv("ROCMINFER_RDNA2_NO_MULTIROW_NT") == nullptr) {
            int t0 = 0;
            while (t0 < tokens) {
                const int rem = tokens - t0;
                const int nt = rem <= 1 ? 1 : rem <= 2 ? 2 : rem <= 4 ? 4 : rem <= 6 ? 6 : 8;
                switch (nt) {
                case 8: launch_matmul_decode_multirow_nt<Type, 2, 8>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 6: launch_matmul_decode_multirow_nt<Type, 2, 6>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 4: launch_matmul_decode_multirow_nt<Type, 2, 4>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 2: launch_matmul_decode_multirow_nt<Type, 2, 2>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                default: launch_matmul_decode_multirow_nt<Type, 2, 1>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                }
                t0 += nt;
            }
            return;
        }
    }
    if constexpr (Type == kQ5_K || Type == kQ6_K) {
        if (tokens == 1 && x_row_ids == nullptr && (k & 255) == 0) {
            if constexpr (Type == kQ5_K) {
                if (k == 2816 && rows == 4096) {
                    launch_matmul_decode_multirow<Type, 2>(wb, rows, k, x, out_stride,
                                                           out, stream, wbytes, out_bytes);
                    return;
                }
                if (k == 2816 && rows >= 16384) {
                    launch_matmul_decode_multirow<Type, 3>(wb, rows, k, x, out_stride,
                                                           out, stream, wbytes, out_bytes);
                    return;
                }
            } else if constexpr (Type == kQ6_K) {
                if (k == 2816 && rows == 2048) {
                    launch_matmul_decode_multirow<Type, 2>(wb, rows, k, x, out_stride,
                                                           out, stream, wbytes, out_bytes);
                    return;
                }
                if (k == 8192 && rows == 2816) {
                    launch_matmul_decode_multirow<Type, 3>(wb, rows, k, x, out_stride,
                                                           out, stream, wbytes, out_bytes);
                    return;
                }
            }
        }
    }
    // NOTE (measured negative, 2026-12-26): extending matmul_decode_multirow_kernel to Q4_K
    // single-token decode made qwen35 dense slower (decode 48.8 -> 43.8 tok/s, prefill 142.3 ->
    // 142.2, identical output ids). Q4_K's decode bottleneck is not row reuse, so the multirow
    // path stays restricted to Q5_K/Q6_K.
    auto launch_decode_range = [&](int start, int end) {
        int t0 = start;
        while (t0 < end && t0 < tokens) {
            const int rem = std::min(tokens, end) - t0;
            // Round the chunk up to the next kernel width: inactive lanes are masked out
            // inside the kernel, so a 3/5/6/7-token batch still runs one weight pass instead
            // of splitting into multiple passes that each re-read the whole matrix.
            const int nt = rem <= 1 ? 1 : rem <= 2 ? 2 : rem <= 4 ? 4
                          : rem <= 6 ? 6 : 8;
            const bool split = rows < 1024;
            if (split) {
                switch (nt) {
                case 8: launch_matmul_decode<Type, 8, 4>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 6: launch_matmul_decode<Type, 6, 4>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 4: launch_matmul_decode<Type, 4, 4>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 2: launch_matmul_decode<Type, 2, 4>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                default: launch_matmul_decode<Type, 1, 4>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                }
            } else {
                switch (nt) {
                case 8: launch_matmul_decode<Type, 8, 1>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 6: launch_matmul_decode<Type, 6, 1>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 4: launch_matmul_decode<Type, 4, 1>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                case 2: launch_matmul_decode<Type, 2, 1>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                default: launch_matmul_decode<Type, 1, 1>(wb, rows, k, x, tokens, t0, out_stride, out, stream, x_row_ids, wbytes, out_bytes); break;
                }
            }
            t0 += nt;
        }
    };
    // Shape-aware small-M guard: on gfx1031 the tiled prefill kernels lose to the
    // multi-token decode range when the prompt is short or the row count is small,
    // because their workgroup grid under-fills the 40 CUs. Measured in
    // build/rocminfer_bench_matmul_dispatch.exe (rows 512/4096, k=2048):
    //   MXFP4 M=12 rows=512: decode 0.021 ms vs tile4s 0.168 ms
    //   MXFP4 M=12 rows=4096: decode 0.118 ms vs tile4s 0.238 ms
    //   Q8_0  M=12 rows=512: decode 0.019 ms vs tile4s 0.110 ms
    //   Q4_K  M=12 rows=512: decode 0.019 ms vs f16 tile 0.087 ms
    //   MXFP4 M=28 rows=512: decode 0.045 ms vs f16 tile 0.075 ms
    //   MXFP4 M=64 rows=4096: f16 tile 0.258 ms vs decode 0.563 ms
    // Decode wins for M <= 16 everywhere and for M <= 32 with rows <= 1024. Dense
    // types keep their own route. PREFILL_TILE and MXFP4_PREFILL=1 remain explicit
    // overrides for controlled experiments.
    if constexpr (Tile2Supported<Type>::value && !IsDense<Type>::value) {
        const char* shape_mode = std::getenv("ROCMINFER_RDNA2_PREFILL_TILE");
        bool forced_f16 = false;
        if constexpr (Type == kMXFP4) {
            const char* e = std::getenv("ROCMINFER_RDNA2_MXFP4_PREFILL");
            forced_f16 = e != nullptr && std::strcmp(e, "1") == 0;
        }
        if (shape_mode == nullptr && !forced_f16 &&
            (tokens <= 16 || (tokens <= 32 && rows <= 1024))) {
            launch_decode_range(0, tokens);
            return;
        }
    }
    if constexpr (Type == kF32) {
        if (tokens == 1 && x_row_ids == nullptr && rows <= 512) {
            const unsigned block = rows <= 128 ? 256u : 128u;
            launch_matmul_f32_rowblock(wb, rows, k, x, out, stream, wbytes, out_bytes, block);
            ROCMINFER_HIP_CHECK(hipGetLastError());
            return;
        }
    }
    if constexpr (Type == kQ5_1) {
        if (tokens == 1 && x_row_ids == nullptr && (k & 31) == 0 && k <= 512) {
            launch_matmul_q51_short(wb, rows, k, x, out, stream, wbytes, out_bytes);
            ROCMINFER_HIP_CHECK(hipGetLastError());
            return;
        }
    }
    if constexpr (IsDense<Type>::value) {
        if (rows <= 8 && tokens > 8) {
            launch_matmul_smallrow<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                         x_row_ids, wbytes, out_bytes);
            return;
        }
        // Dense F32/F16/BF16 prefill: use the 128-wide FP16-operand V_DOT2_F32_F16 tile
        // (same kernel as block-256 prefill). k must be a multiple of 128.
        if (tokens > 8 && (k & 127) == 0 &&
            std::getenv("ROCMINFER_RDNA2_NO_F16_DOT2") == nullptr) {
            launch_matmul_tile64x128_f16<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                stream, x_row_ids, wbytes, out_bytes);
            return;
        }
    }
    if constexpr (Tile2Supported<Type>::value) {
        if constexpr (IsBlock32<Type>::value) {
            // Block-32 dispatch is explicit here because Tile2Supported includes IsBlock32;
            // this is the only block-32 route. matmul_tile4s uses kBK=64 for block-32 types
            // and has no K tail, so K % 64 != 0 (e.g. k=96) must use the decode range.
            if (tokens <= 8 || x_row_ids != nullptr || (k & 63) != 0) {
                launch_decode_range(0, tokens);
            } else {
                const char* tile_mode = std::getenv("ROCMINFER_RDNA2_PREFILL_TILE");
                const bool force_decode =
                    tile_mode != nullptr && std::strcmp(tile_mode, "decode") == 0;
                const bool force_tile4s =
                    tile_mode != nullptr && std::strcmp(tile_mode, "tile4s") == 0;
                const bool force_f16_tile =
                    tile_mode != nullptr &&
                    (std::strcmp(tile_mode, "64x128") == 0 ||
                     std::strcmp(tile_mode, "mxfp4") == 0);
                if (force_decode) {
                    launch_decode_range(0, tokens);
                } else {
                    bool use_f16_tile = false;
                    if ((k & 127) == 0 &&
                        std::getenv("ROCMINFER_RDNA2_NO_F16_DOT2") == nullptr) {
                        if (force_f16_tile) {
                            use_f16_tile = true;
                        } else {
                            // Shape-aware default for every block-32 format: the tiled prefill
                            // tile wins once M >= 17 (small-M decode is handled by the shared
                            // guard above), and on small-N prompts at larger M. MXFP4_PREFILL=0
                            // disables this tile; PREFILL_TILE forces a specific route.
                            const char* mxfp4_env =
                                std::getenv("ROCMINFER_RDNA2_MXFP4_PREFILL");
                            bool default_select = true;
                            if constexpr (Type == kMXFP4) {
                                if (mxfp4_env != nullptr &&
                                    std::strcmp(mxfp4_env, "0") == 0) {
                                    default_select = false;
                                } else if (mxfp4_env != nullptr &&
                                           std::strcmp(mxfp4_env, "1") == 0) {
                                    default_select = true;
                                }
                            }
                            (void)mxfp4_env;
                            use_f16_tile = !force_tile4s && default_select;
                        }
                    }
                    if (use_f16_tile) {
                        // MXFP4 multi-token prefill candidate: 64-row x TOKS-token
                        // FP16-operand / FP32-accumulate tile with native block-32 E8M0
                        // decoding into LDS, reusing decoded weights across all tokens.
                        launch_matmul_tile64x128_f16<Type>(wb, rows, k, x, tokens, out_stride,
                                                            out, stream, nullptr, wbytes,
                                                            out_bytes);
                    } else {
                        launch_matmul_tile4s<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                   stream, nullptr, wbytes, out_bytes,
                                                   splitk_scratch, splitk_floats);
                    }
                }
            }
        } else {
        // Prefill dispatch: block-256 formats with wide prompts use the 32x128 tile (halves
        // repeated weight decode), medium/wide prompts use the 128-thread 64x64 tile, and
        // narrow prompts / short tails use the 32-token tile or the lane=K decode kernel.
        constexpr int kAlign = IsBlock256<Type>::value ? 256 : 32;
        const unsigned blocks8 =
            static_cast<unsigned>((rows + 63) / 64) * static_cast<unsigned>((tokens + 63) / 64);
        if constexpr (IsBlock256<Type>::value) {
            // The Muse-specific 128x64 GEMM is opt-in while its resource profile is being
            // established. It is only useful once the token tile is substantially populated;
            // short prompts retain the tuned 16/32-token routes below.
            if constexpr (Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ3_XXS ||
                          Type == kIQ1_S || Type == kIQ3_S || Type == kIQ2_S ||
                          Type == kIQ4_XS || Type == kIQ1_M) {
                if (tokens >= 64 && std::getenv("ROCMINFER_RDNA2_MUSE_GEMM_128X64") != nullptr) {
                    launch_matmul_muse_128x64<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                    stream, x_row_ids, wbytes, out_bytes);
                    return;
                }
            }
            // Diagnostic/per-family tuning override for block-256 prefill kernel selection.
            // Only affects prefill batches (tokens >= 9); output must remain identical.
            const char* tile_mode = std::getenv("ROCMINFER_RDNA2_PREFILL_TILE");
            if (tile_mode != nullptr && tokens >= 9) {
                if (std::strcmp(tile_mode, "decode") == 0) {
                    launch_decode_range(0, tokens);
                    return;
                }
                if (std::strcmp(tile_mode, "32x128") == 0) {
                    launch_matmul_tile32x128<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                    stream, x_row_ids, wbytes, out_bytes);
                    return;
                }
                if (std::strcmp(tile_mode, "8_128") == 0) {
                    launch_matmul_tile8_128<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                   stream, x_row_ids, wbytes, out_bytes);
                    return;
                }
                if (std::strcmp(tile_mode, "64x128") == 0) {
                    if (std::getenv("ROCMINFER_RDNA2_NO_F16_DOT2") == nullptr)
                        launch_matmul_tile64x128_f16<Type>(wb, rows, k, x, tokens, out_stride,
                                                            out, stream, x_row_ids, wbytes,
                                                            out_bytes);
                    else
                        launch_matmul_tile64x128<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                        stream, x_row_ids, wbytes, out_bytes);
                    return;
                }
                if (std::strcmp(tile_mode, "tile2") == 0) {
                    launch_matmul_tile2<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                               x_row_ids, wbytes, out_bytes);
                    return;
                }
                if (std::strcmp(tile_mode, "tile4s") == 0) {
                    launch_matmul_tile4s<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                                x_row_ids, wbytes, out_bytes, splitk_scratch,
                                                splitk_floats);
                    return;
                }
            }
        }
        if (tokens <= 8 || (k & (kAlign - 1)) != 0) {
            launch_decode_range(0, tokens);
        } else if (IsBlock256<Type>::value &&
                   std::getenv("ROCMINFER_RDNA2_NO_F16_DOT2") == nullptr) {
            // FP16-operand V_DOT2_F32_F16 tile for every block-256 prefill shape; TOKS is
            // chosen from the prompt length (16/32/64/128 tokens).
            if constexpr (IsBlock256<Type>::value)
                launch_matmul_tile64x128_f16<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                     stream, x_row_ids, wbytes, out_bytes);
        } else if (IsBlock256<Type>::value && tokens >= 128) {
            if constexpr (IsBlock256<Type>::value) {
                const unsigned blocks64 =
                    static_cast<unsigned>((rows + 63) / 64) *
                    static_cast<unsigned>((tokens + 127) / 128);
                if (blocks64 >= 40) {
                    if (std::getenv("ROCMINFER_RDNA2_NO_F16_DOT2") == nullptr)
                        launch_matmul_tile64x128_f16<Type>(wb, rows, k, x, tokens, out_stride,
                                                            out, stream, x_row_ids, wbytes,
                                                            out_bytes);
                    else
                        launch_matmul_tile64x128<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                        stream, x_row_ids, wbytes, out_bytes);
                } else
                    launch_matmul_tile32x128<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                    stream, x_row_ids, wbytes, out_bytes);
            }
        } else if (IsBlock256<Type>::value && tokens >= 56 && rows < 2048) {
            if constexpr (IsBlock256<Type>::value)
                launch_matmul_tile32x128<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                               x_row_ids, wbytes, out_bytes);
        } else if (tokens >= 33 &&
                   (rows >= 2048 || (tokens >= 64 && blocks8 >= 24))) {
            launch_matmul_tile8_128<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                          x_row_ids, wbytes, out_bytes);
        } else if (IsBlock256<Type>::value && tokens >= 9 && tokens <= 32 &&
                   std::getenv("ROCMINFER_RDNA2_NO_TILE2_PREFILL") == nullptr) {
            // Short-prompt (9..32 token) block-256 prefill: tile2 passed the CPU oracle for
            // Q4_K/Q5_K/Q6_K (tests/ops/test_matmul_oracles.cpp) and measured 116.4 ->
            // 141.2 tok/s on Qwen3.5-9B p28 with identical greedy IDs.
            // Set ROCMINFER_RDNA2_NO_TILE2_PREFILL=1 to force the previous tile4s route.
            launch_matmul_tile2<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                      x_row_ids, wbytes, out_bytes);
        } else {
            // matmul_tile4s uses kBK=64 for dense/block-32 types and has no K tail.
            if ((k & 63) != 0) {
                launch_decode_range(0, tokens);
            } else {
                const int full = tokens / 32;
                const int rem = tokens - full * 32;
                if (rem >= 25) {
                    launch_matmul_tile4s<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                               x_row_ids, wbytes, out_bytes, splitk_scratch,
                                               splitk_floats);
                } else {
                    if (full > 0) {
                        const int tn = full * 32;
                        launch_matmul_tile4s<Type>(wb, rows, k, x, tn, out_stride, out, stream,
                                                   x_row_ids, wbytes, out_bytes, splitk_scratch,
                                                   splitk_floats);
                    }
                    if (rem > 0) launch_decode_range(full * 32, tokens);
                }
            }
        }
        }  // !IsBlock32 (block-256 / dense chain)
    } else if constexpr (IsBlock64<Type>::value || IsBlock128<Type>::value) {
        launch_decode_range(0, tokens);
    } else if (tokens <= 8) {
        launch_decode_range(0, tokens);
    } else if (x_row_ids == nullptr) {
        // Tile kernel always evaluates a 32-lane token group. Use it for full 32-token groups;
        // tails use the lane=K decode kernels (one padded pass per <=8-token chunk).
        int t0 = 0;
        while (tokens - t0 >= 32) {
            launch_matmul_tile<Type>(wb, rows, k, x + std::uint64_t(t0) * k, 32, out_stride,
                                     out + std::uint64_t(t0) * out_stride, stream, nullptr,
                                     wbytes, std::uint64_t(32) * rows * 4ull);
            t0 += 32;
        }
        const int rem = tokens - t0;
        if (rem > 0 && rem <= 24) {
            const int saved_tokens = tokens;
            int t = t0;
            while (t < saved_tokens) {
                const int left = saved_tokens - t;
                const int nt = left <= 1 ? 1 : left <= 2 ? 2 : left <= 4 ? 4
                               : left <= 6 ? 6 : 8;
                const bool split = rows < 1024;
                if (split) {
                    switch (nt) {
                    case 8: launch_matmul_decode<Type, 8, 4>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    case 6: launch_matmul_decode<Type, 6, 4>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    case 4: launch_matmul_decode<Type, 4, 4>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    case 2: launch_matmul_decode<Type, 2, 4>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    default: launch_matmul_decode<Type, 1, 4>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    }
                } else {
                    switch (nt) {
                    case 8: launch_matmul_decode<Type, 8, 1>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    case 6: launch_matmul_decode<Type, 6, 1>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    case 4: launch_matmul_decode<Type, 4, 1>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    case 2: launch_matmul_decode<Type, 2, 1>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    default: launch_matmul_decode<Type, 1, 1>(wb, rows, k, x, saved_tokens, t, out_stride, out, stream, nullptr, wbytes, out_bytes); break;
                    }
                }
                t += nt;
            }
        } else if (rem > 0) {
            launch_matmul_tile<Type>(wb, rows, k, x + std::uint64_t(t0) * k, rem, out_stride,
                                     out + std::uint64_t(t0) * out_stride, stream, nullptr,
                                     wbytes, std::uint64_t(rem) * rows * 4ull);
        }
    } else {
        launch_matmul_tile<Type>(wb, rows, k, x, tokens, out_stride, out, stream, x_row_ids,
                                 wbytes, out_bytes);
    }
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <std::uint32_t Type, int NT, int SK, bool GeGLU = false, int RPW = 1>
void launch_fused_gate_up_silu(const std::uint8_t* wg, const std::uint8_t* wu, int rows, int k,
                               const float* x, int tokens, int token0, int out_stride, float* out,
                               const int* x_row_ids, hipStream_t stream, std::uint64_t wbytes,
                               std::uint64_t out_bytes) {
    const unsigned grid = SK == 1 ? static_cast<unsigned>((rows + 8 * RPW - 1) / (8 * RPW))
                                  : static_cast<unsigned>(rows);
    const unsigned block = SK == 1 ? 256u : 128u;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        GeGLU ? "fused_gate_up_geglu_kernel" : "fused_gate_up_silu_kernel", grid, 1, 1, block,
        1, 1, 0, 2 * wbytes + std::uint64_t(tokens) * k * 4ull, out_bytes);
    fused_gate_up_silu_kernel<Type, NT, SK, GeGLU, RPW><<<grid, block, 0, stream>>>(
        wg, wu, rows, k, x, tokens, token0, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}

template <std::uint32_t Type, bool GeGLU = false>
void launch_fused_gate_up_silu_type(const void* wg, const void* wu, int rows, int k,
                                    const float* x, int tokens, int out_stride, float* out,
                                    const int* x_row_ids, hipStream_t stream) {
    const auto* g = static_cast<const std::uint8_t*>(wg);
    const auto* u = static_cast<const std::uint8_t*>(wu);
    std::uint64_t row_bytes = 0;
    if constexpr (IsBlock256<Type>::value)
        row_bytes = std::uint64_t(k / 256) * BlockBytes<Type>::value;
    else if constexpr (IsBlock32<Type>::value)
        row_bytes = std::uint64_t(k / 32) * BlockBytes<Type>::value;
    else
        row_bytes = std::uint64_t(k) * BlockBytes<Type>::value;
    const std::uint64_t wbytes = std::uint64_t(rows) * row_bytes;
    const std::uint64_t out_bytes = std::uint64_t(tokens) * std::uint64_t(rows) * 4ull;
    int t0 = 0;
    while (t0 < tokens) {
        const int rem = tokens - t0;
        int nt = 1;
        if (rem >= 8) nt = 8;
        else if (rem >= 4) nt = 4;
        else if (rem >= 2) nt = 2;
        const bool split = rows < 1024;
        if (split) {
            switch (nt) {
            case 8: launch_fused_gate_up_silu<Type, 8, 4, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            case 4: launch_fused_gate_up_silu<Type, 4, 4, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            case 2: launch_fused_gate_up_silu<Type, 2, 4, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            default: launch_fused_gate_up_silu<Type, 1, 4, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            }
        } else {
            switch (nt) {
            case 8: launch_fused_gate_up_silu<Type, 8, 1, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            case 4: launch_fused_gate_up_silu<Type, 4, 1, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            case 2: launch_fused_gate_up_silu<Type, 2, 1, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            default: launch_fused_gate_up_silu<Type, 1, 1, GeGLU>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            }
        }
        t0 += nt;
    }
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <std::uint32_t Type, int NT, int SK>
void launch_fused_down_scatter(const std::uint8_t* w, int rows, int k, const float* x, int tokens,
                               int token0, int out_stride, float* out,
                               const std::int32_t* token_ids, const float* weights,
                               hipStream_t stream, std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned grid = SK == 1 ? static_cast<unsigned>((rows + 7) / 8)
                                  : static_cast<unsigned>(rows);
    const unsigned block = SK == 1 ? 256u : 128u;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "fused_down_scatter_kernel", grid, 1, 1, block, 1, 1, 0,
        wbytes + std::uint64_t(tokens) * k * 4ull, out_bytes);
    fused_down_scatter_kernel<Type, NT, SK><<<grid, block, 0, stream>>>(
        w, rows, k, x, tokens, token0, out_stride, out, token_ids, weights, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
}

template <std::uint32_t Type>
void launch_fused_down_scatter_type(const void* w_dev, int rows, int k, const float* x,
                                    int tokens, int out_stride, float* out,
                                    const std::int32_t* token_ids, const float* weights,
                                    hipStream_t stream) {
    const auto* w = static_cast<const std::uint8_t*>(w_dev);
    std::uint64_t row_bytes = 0;
    if constexpr (IsBlock256<Type>::value)
        row_bytes = std::uint64_t(k / 256) * BlockBytes<Type>::value;
    else if constexpr (IsBlock32<Type>::value)
        row_bytes = std::uint64_t(k / 32) * BlockBytes<Type>::value;
    else
        row_bytes = std::uint64_t(k) * BlockBytes<Type>::value;
    const std::uint64_t wbytes = std::uint64_t(rows) * row_bytes;
    // fused_down_scatter writes FP32 output.
    const std::uint64_t out_bytes = std::uint64_t(tokens) * std::uint64_t(rows) * 4ull;
    int t0 = 0;
    while (t0 < tokens) {
        const int rem = tokens - t0;
        int nt = 1;
        if (rem >= 8) nt = 8;
        else if (rem >= 4) nt = 4;
        else if (rem >= 2) nt = 2;
        const bool split = rows < 1024;
        if (split) {
            switch (nt) {
            case 8: launch_fused_down_scatter<Type, 8, 4>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            case 4: launch_fused_down_scatter<Type, 4, 4>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            case 2: launch_fused_down_scatter<Type, 2, 4>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            default: launch_fused_down_scatter<Type, 1, 4>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            }
        } else {
            switch (nt) {
            case 8: launch_fused_down_scatter<Type, 8, 1>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            case 4: launch_fused_down_scatter<Type, 4, 1>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            case 2: launch_fused_down_scatter<Type, 2, 1>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            default: launch_fused_down_scatter<Type, 1, 1>(w, rows, k, x, tokens, t0, out_stride, out, token_ids, weights, stream, wbytes, out_bytes); break;
            }
        }
        t0 += nt;
    }
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int NT>
__launch_bounds__(128) __global__ void mla_v_q4k_batched_kernel(
    const std::uint8_t* __restrict__ kv_b, int heads, int vdim, int kv_rank, int tokens,
    int token0, const float* __restrict__ latent, float* __restrict__ out, int out_stride,
    int head_rows, int row_offset, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float s_part[4][NT];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = int(blockIdx.x);
    const int head = int(blockIdx.y);
    if (row >= vdim || head >= heads) return;
    const int blocks = kv_rank >> 8;
    const std::uint8_t* wrow =
        kv_b + std::uint64_t(head * head_rows + row_offset + row) *
                   (std::uint64_t(blocks) * 144ull);
    const float* xbase = latent + (std::uint64_t(head) * tokens + token0) * kv_rank;
    bool active[NT];
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        active[t] = token0 + t < tokens;
        acc[t] = 0.0f;
    }
    for (int b = warp; b < blocks; b += 4) {
        float v[8];
        int idx[8];
        decode256<kQ4_K>(wrow + std::uint64_t(b) * 144ull, lane, v, idx);
        const int kbase = b * 256;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (!active[t]) continue;
            float xv[8];
            load_x8<kQ4_K>(xbase + std::uint64_t(t) * kv_rank + kbase, lane, xv);
            const float s0 = fmaf(v[0], xv[0], v[1] * xv[1]);
            const float s1 = fmaf(v[2], xv[2], v[3] * xv[3]);
            const float s2 = fmaf(v[4], xv[4], v[5] * xv[5]);
            const float s3 = fmaf(v[6], xv[6], v[7] * xv[7]);
            acc[t] += (s0 + s1) + (s2 + s3);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float sum = warp_sum_32(acc[t]);
        if (lane == 0) s_part[warp][t] = sum;
    }
    __syncthreads();
    if (tid < NT && active[tid]) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) sum += s_part[w][tid];
        out[std::uint64_t(token0 + tid) * out_stride + head * vdim + row] = sum;
    }
}

// ---------------------------------------------------------------------------
// Row dequantization (embeddings / PLE / small tensors)
// ---------------------------------------------------------------------------
template <std::uint32_t Type>
__launch_bounds__(256) __global__ void dequant_rows_kernel(const std::uint8_t* __restrict__ src,
                                                           int rows, int row_elems,
                                                           float* __restrict__ out,
                                                           TraceSlot* __restrict__ trace_slot,
                                                           unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (IsBlock256<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 8;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(row) * row_elems;
        for (int b = warp; b < blocks; b += 8) {
            float v[8];
            int idx[8];
            decode256<Type>(srow + b * kBlockBytes, lane, v, idx);
#pragma unroll
            for (int j = 0; j < 8; ++j) orow[b * 256 + idx[j]] = v[j];
        }
    } else if constexpr (IsBlock64<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 6;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(row) * row_elems;
        for (int b = tid; b < blocks; b += 256) {
            const std::uint8_t* blk = srow + b * kBlockBytes;
#pragma unroll
            for (int j = 0; j < 64; ++j)
                orow[b * 64 + j] = decode_value_small<Type>(blk, j);
        }
    } else if constexpr (IsBlock128<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 7;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(row) * row_elems;
        for (int b = tid; b < blocks; b += 256) {
            const std::uint8_t* blk = srow + b * kBlockBytes;
#pragma unroll
            for (int j = 0; j < 128; ++j)
                orow[b * 128 + j] = decode_value_small<Type>(blk, j);
        }
    } else if constexpr (IsBlock32<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 5;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(row) * row_elems;
        for (int base = warp * 32; base < blocks; base += 8 * 32) {
            const int bi = base + lane;
            if (bi < blocks) {
                float v[32];
                decode32<Type>(srow + bi * kBlockBytes, v);
#pragma unroll
                for (int j = 0; j < 32; ++j) orow[bi * 32 + j] = v[j];
            }
        }
    } else if constexpr (IsNvfp4<Type>::value) {
        const int halves = row_elems >> 5;
        const std::uint8_t* srow = src + std::uint64_t(row) * (row_elems >> 6) * 36;
        float* orow = out + std::uint64_t(row) * row_elems;
        for (int bi = tid; bi < halves; bi += 256) {
            float v[32];
            decode_nvfp4_half(srow + std::uint64_t(bi >> 1) * 36, bi & 1, v);
#pragma unroll
            for (int j = 0; j < 32; ++j) orow[bi * 32 + j] = v[j];
        }
    } else {
        const std::uint8_t* srow = src + std::uint64_t(row) * row_elems * BlockBytes<Type>::value;
        float* orow = out + std::uint64_t(row) * row_elems;
        if constexpr (Type == kF32) {
            const float* f = reinterpret_cast<const float*>(srow);
            for (int i = tid; i < row_elems; i += 256) orow[i] = f[i];
        } else if constexpr (Type == kF16) {
            for (int i = tid; i < row_elems; i += 256)
                orow[i] = fp16_to_f32(detail::load_bytes<std::uint16_t>(srow + 2 * i));
        } else {
            for (int i = tid; i < row_elems; i += 256)
                orow[i] = bf16_to_f32(detail::load_bytes<std::uint16_t>(srow + 2 * i));
        }
    }
}

// Copy one row of a device tensor selected by a device-resident row id (used by the
// device-chained Gemma 4 decode path so the next token stays on the device between syncs).
__launch_bounds__(256) __global__ void copy_row_by_id_kernel(
    const std::uint8_t* __restrict__ src, const int* __restrict__ row_id_dev, int rows_total,
    std::uint64_t row_bytes, std::uint8_t* __restrict__ dst,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    int row = *row_id_dev;
    if (row < 0 || row >= rows_total) row = 0;
    const std::uint8_t* s = src + std::uint64_t(row) * row_bytes;
    const int tid = int(threadIdx.x);
    for (std::uint64_t i = tid; i < row_bytes; i += 256) dst[i] = s[i];
}

template <std::uint32_t Type>
__launch_bounds__(256) __global__ void gather_dequant_rows_kernel(
    const std::uint8_t* __restrict__ src, const int* __restrict__ row_ids,
    int rows_total, int count, int row_elems,
    float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int out_row = int(blockIdx.x);
    if (out_row >= count) return;
    int row = row_ids[out_row];
    if (row < 0 || row >= rows_total) row = 0;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (IsBlock256<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 8;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(out_row) * row_elems;
        for (int b = warp; b < blocks; b += 8) {
            float v[8]; int idx[8];
            decode256<Type>(srow + b * kBlockBytes, lane, v, idx);
#pragma unroll
            for (int j = 0; j < 8; ++j) orow[b * 256 + idx[j]] = v[j];
        }
    } else if constexpr (IsBlock64<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 6;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(out_row) * row_elems;
        for (int b = tid; b < blocks; b += 256) {
            const std::uint8_t* blk = srow + b * kBlockBytes;
#pragma unroll
            for (int j = 0; j < 64; ++j) orow[b * 64 + j] = decode_value_small<Type>(blk, j);
        }
    } else if constexpr (IsBlock128<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 7;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(out_row) * row_elems;
        for (int b = tid; b < blocks; b += 256) {
            const std::uint8_t* blk = srow + b * kBlockBytes;
#pragma unroll
            for (int j = 0; j < 128; ++j) orow[b * 128 + j] = decode_value_small<Type>(blk, j);
        }
    } else if constexpr (IsBlock32<Type>::value) {
        constexpr int kBlockBytes = BlockBytes<Type>::value;
        const int blocks = row_elems >> 5;
        const std::uint8_t* srow = src + std::uint64_t(row) * blocks * kBlockBytes;
        float* orow = out + std::uint64_t(out_row) * row_elems;
        for (int base = warp * 32; base < blocks; base += 8 * 32) {
            const int bi = base + lane;
            if (bi < blocks) {
                float v[32]; decode32<Type>(srow + bi * kBlockBytes, v);
#pragma unroll
                for (int j = 0; j < 32; ++j) orow[bi * 32 + j] = v[j];
            }
        }
    } else if constexpr (IsNvfp4<Type>::value) {
        const int halves = row_elems >> 5;
        const std::uint8_t* srow = src + std::uint64_t(row) * (row_elems >> 6) * 36;
        float* orow = out + std::uint64_t(out_row) * row_elems;
        for (int bi = tid; bi < halves; bi += 256) {
            float v[32]; decode_nvfp4_half(srow + std::uint64_t(bi >> 1) * 36, bi & 1, v);
#pragma unroll
            for (int j = 0; j < 32; ++j) orow[bi * 32 + j] = v[j];
        }
    } else {
        const std::uint8_t* srow = src + std::uint64_t(row) * row_elems * BlockBytes<Type>::value;
        float* orow = out + std::uint64_t(out_row) * row_elems;
        if constexpr (Type == kF32) {
            const float* f = reinterpret_cast<const float*>(srow);
            for (int i = tid; i < row_elems; i += 256) orow[i] = f[i];
        } else if constexpr (Type == kF16) {
            for (int i = tid; i < row_elems; i += 256)
                orow[i] = fp16_to_f32(detail::load_bytes<std::uint16_t>(srow + 2 * i));
        } else {
            for (int i = tid; i < row_elems; i += 256)
                orow[i] = bf16_to_f32(detail::load_bytes<std::uint16_t>(srow + 2 * i));
        }
    }
}

template <std::uint32_t Type>
inline std::uint64_t traced_stored_row_bytes(int elems) {
    if constexpr (IsBlock256<Type>::value)
        return std::uint64_t(elems >> 8) * BlockBytes<Type>::value;
    else if constexpr (IsBlock32<Type>::value)
        return std::uint64_t(elems >> 5) * BlockBytes<Type>::value;
    else if constexpr (IsBlock64<Type>::value)
        return std::uint64_t(elems >> 6) * BlockBytes<Type>::value;
    else if constexpr (IsBlock128<Type>::value)
        return std::uint64_t(elems >> 7) * BlockBytes<Type>::value;
    else if constexpr (IsNvfp4<Type>::value)
        return std::uint64_t(elems >> 6) * 36ull;
    else
        return std::uint64_t(elems) * BlockBytes<Type>::value;
}

template <std::uint32_t Type>
void launch_gather_dequant_rows(const void* src, const int* row_ids_dev, int rows_total, int count, int row_elems, float* out,
                         hipStream_t stream) {
    if (count <= 0) return;
    const unsigned grid = static_cast<unsigned>(count);
    const std::uint64_t wrow = traced_stored_row_bytes<Type>(row_elems);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "gather_dequant_rows_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(count) * wrow,
        std::uint64_t(count) * std::uint64_t(row_elems) * 4ull);
    gather_dequant_rows_kernel<Type><<<grid, 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(src), row_ids_dev, rows_total, count, row_elems, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <std::uint32_t Type>
void launch_dequant_rows(const void* src, int rows, int row_elems, float* out,
                         hipStream_t stream) {
    if (rows <= 0) return;
    const unsigned grid = static_cast<unsigned>(rows);
    const std::uint64_t wrow = traced_stored_row_bytes<Type>(row_elems);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "dequant_rows_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(rows) * wrow,
        std::uint64_t(rows) * std::uint64_t(row_elems) * 4ull);
    dequant_rows_kernel<Type><<<grid, 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(src), rows, row_elems, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void rmsnorm_kernel(const float* __restrict__ x,
                                                      const float* __restrict__ weight,
                                                      float eps, int tokens, int width,
                                                      float* __restrict__ out, int row_stride,
                                                      TraceSlot* __restrict__ trace_slot,
                                                      unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float sum = 0.0f;
    for (int i = tid; i < width; i += 256) {
        const float v = x[base + i];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float s = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(s);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    for (int i = tid; i < width; i += 256) out[base + i] = x[base + i] * inv * weight[i];
}

template <int ITERS>
__launch_bounds__(256) __global__ void rmsnorm_kernel_fixed(
    const float* __restrict__ x, const float* __restrict__ weight, float eps, int tokens,
    int width, float* __restrict__ out, int row_stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float vals[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) vals[j] = x[base + tid + 256 * j];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(vals[j], vals[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float s = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(s);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        out[base + i] = vals[j] * inv * weight[i];
    }
}

template <int R>
__launch_bounds__(32) __global__ void rmsnorm_heads_kernel_fixed(
    float* __restrict__ x, const float* __restrict__ weight, float eps, int tokens,
    int heads, int head_dim, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int token = block / heads;
    const int head = block % heads;
    if (token >= tokens) return;
    const int lane = int(threadIdx.x);
    float* ptr = x + (std::uint64_t(token) * heads + head) * head_dim;
    float vals[R];
#pragma unroll
    for (int r = 0; r < R; ++r) vals[r] = ptr[lane + 32 * r];
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) sum = fmaf(vals[r], vals[r], sum);
    sum = warp_sum_32(sum);
    const float inv = 1.0f / sqrtf(sum / float(head_dim) + eps);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        ptr[d] = vals[r] * inv * weight[d];
    }
}

template <int R>
__launch_bounds__(32) __global__ void rmsnorm_qkv_heads_kernel_fixed(
    float* __restrict__ q, float* __restrict__ k, float* __restrict__ v,
    const float* __restrict__ q_weight, const float* __restrict__ k_weight, float eps,
    int tokens, int q_heads, int kv_heads, int head_dim, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int total_heads = q_heads + 2 * kv_heads;
    const int token = block / total_heads;
    const int hh = block - token * total_heads;
    if (token >= tokens) return;
    float* ptr = nullptr;
    const float* weight = nullptr;
    if (hh < q_heads) {
        ptr = q + (std::uint64_t(token) * q_heads + hh) * head_dim;
        weight = q_weight;
    } else if (hh < q_heads + kv_heads) {
        const int h = hh - q_heads;
        ptr = k + (std::uint64_t(token) * kv_heads + h) * head_dim;
        weight = k_weight;
    } else {
        const int h = hh - q_heads - kv_heads;
        ptr = v + (std::uint64_t(token) * kv_heads + h) * head_dim;
    }
    const int lane = int(threadIdx.x);
    float vals[R];
#pragma unroll
    for (int r = 0; r < R; ++r) vals[r] = ptr[lane + 32 * r];
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) sum = fmaf(vals[r], vals[r], sum);
    sum = warp_sum_32(sum);
    const float inv = 1.0f / sqrtf(sum / float(head_dim) + eps);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        ptr[d] = weight != nullptr ? vals[r] * inv * weight[d] : vals[r] * inv;
    }
}

template <int ITERS>
__launch_bounds__(256) __global__ void gemma4_post_norms_kernel_fixed(
    const float* __restrict__ x0, const float* __restrict__ w0,
    const float* __restrict__ x1, const float* __restrict__ w1,
    const float* __restrict__ wpost, float eps, float layer_scale, int tokens, int width,
    float* __restrict__ residual, const float* __restrict__ next_weight,
    float* __restrict__ next_norm, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * width;
    float v0[ITERS];
    float v1[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) v0[j] = x0[base + tid + 256 * j];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(v0[j], v0[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv0 = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        v0[j] = v0[j] * inv0 * w0[i];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < ITERS; ++j) v1[j] = x1[base + tid + 256 * j];
    sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(v1[j], v1[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv1 = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        v1[j] = v1[j] * inv1 * w1[i];
        v0[j] = v0[j] + v1[j];
        sum = fmaf(v0[j], v0[j], sum);
    }
    sum = warp_sum_32(sum);
    __syncthreads();
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv2 = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    const bool do_next = next_weight != nullptr && next_norm != nullptr;
    float sum2 = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        const float proj = v0[j] * inv2 * wpost[i];
        const float yv = (residual[base + i] + proj) * layer_scale;
        residual[base + i] = yv;
        if (do_next) {
            v0[j] = yv;
            sum2 = fmaf(yv, yv, sum2);
        }
    }
    if (do_next) {
        sum2 = warp_sum_32(sum2);
        __syncthreads();
        if (lane == 0) warp_sums[warp] = sum2;
        __syncthreads();
        if (warp == 0) {
            const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
            const float total = warp_sum_32(sv);
            if (lane == 0) warp_sums[0] = total;
        }
        __syncthreads();
        const float inv3 = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
        for (int j = 0; j < ITERS; ++j) {
            const int i = tid + 256 * j;
            next_norm[base + i] = v0[j] * inv3 * next_weight[i];
        }
    }
}

// Fused MoE pre-norm (RMSNorm over 256*ITERS) + int8 per-32 quantization of the normed
// row. Each warp owns one 32-value quantization block per ITERS iteration (lane l holds
// element warp*32 + l), so the max/sum warp reductions give the same codes and scales as
// rmsnorm_quantize_kernel_fixed + quantize_x_i8_kernel.
template <int ITERS>
__launch_bounds__(256) __global__ void rmsnorm_quantize_kernel_fixed(
    const float* __restrict__ x, const float* __restrict__ weight, float eps, int tokens,
    int width, float* __restrict__ norm_out, std::int8_t* __restrict__ xq,
    float* __restrict__ sx, std::int32_t* __restrict__ sumq,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * width;
    float vals[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) vals[j] = x[base + tid + 256 * j];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(vals[j], vals[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    // Quantize in the same 8-lane / 4-value-per-lane grouping as quantize_x_i8_kernel:
    // each group owns one 32-value block, so its 5-step shuffle reductions are efficient
    // and produce identical codes, scales and sums.
    const int blocks_per_row = width >> 5;
    const int block_local = tid >> 3; // 0..31 blocks per pass
    const int lane8 = tid & 7;        // four consecutive values per lane
    for (int b = block_local; b < blocks_per_row; b += 32) {
        const int i0 = b * 32 + lane8 * 4;
        const int idx = int(base) + i0;
        const float v0 = x[idx + 0] * inv * weight[i0 + 0];
        const float v1 = x[idx + 1] * inv * weight[i0 + 1];
        const float v2 = x[idx + 2] * inv * weight[i0 + 2];
        const float v3 = x[idx + 3] * inv * weight[i0 + 3];
        norm_out[idx + 0] = v0;
        norm_out[idx + 1] = v1;
        norm_out[idx + 2] = v2;
        norm_out[idx + 3] = v3;
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float invq = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int q0 = __float2int_rn(v0 * invq);
        int q1 = __float2int_rn(v1 * invq);
        int q2 = __float2int_rn(v2 * invq);
        int q3 = __float2int_rn(v3 * invq);
        q0 = max(-127, min(127, q0));
        q1 = max(-127, min(127, q1));
        q2 = max(-127, min(127, q2));
        q3 = max(-127, min(127, q3));
        xq[idx + 0] = static_cast<std::int8_t>(q0);
        xq[idx + 1] = static_cast<std::int8_t>(q1);
        xq[idx + 2] = static_cast<std::int8_t>(q2);
        xq[idx + 3] = static_cast<std::int8_t>(q3);
        int qsum = q0 + q1 + q2 + q3;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) qsum += __shfl_xor(qsum, off, 32);
        if (lane8 == 0) {
            const std::uint64_t meta = std::uint64_t(token) * blocks_per_row + b;
            sx[meta] = amax * (1.0f / 127.0f);
            sumq[meta] = qsum;
        }
    }
}

// Fused attention residual + FFN pre-norm: x += rmsnorm(proj, post_w), then
// norm_out = rmsnorm(x, ffn_w) with the same per-element FP32 order as the two ops.
template <int ITERS>
__launch_bounds__(256) __global__ void rmsnorm_add_then_norm_kernel_fixed(
    const float* __restrict__ proj, const float* __restrict__ post_w, float eps,
    float* __restrict__ x, const float* __restrict__ ffn_w,
    float* __restrict__ norm_out, int tokens, int width,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * width;
    float vals[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) vals[j] = proj[base + tid + 256 * j];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(vals[j], vals[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv1 = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        const float y = x[base + i] + vals[j] * inv1 * post_w[i];
        vals[j] = y;
        x[base + i] = y;
        sum = fmaf(y, y, sum);
    }
    sum = warp_sum_32(sum);
    __syncthreads();
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv2 = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        norm_out[base + i] = vals[j] * inv2 * ffn_w[i];
    }
}

template <int D>
__launch_bounds__(256) __global__ void gemma4_qkv_norm_rope_kernel(
    float* __restrict__ q, float* __restrict__ k, float* __restrict__ v,
    const float* __restrict__ q_weight, const float* __restrict__ k_weight,
    const float* __restrict__ inv_freq, float eps, int tokens, int pos0, int q_heads,
    int kv_heads, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int R = D / 32;
    constexpr int kHalf = D / 2;
    constexpr int kPairs = R / 2;
    __shared__ float s_cos[kHalf];
    __shared__ float s_sin[kHalf];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    if (tid < kHalf) {
        const float angle = float(pos0 + token) * inv_freq[tid];
        s_cos[tid] = cosf(angle);
        s_sin[tid] = sinf(angle);
    }
    __syncthreads();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_heads = q_heads + kv_heads + kv_heads;
    for (int h = warp; h < total_heads; h += 8) {
        float* ptr = nullptr;
        const float* weight = nullptr;
        bool rotate = false;
        if (h < q_heads) {
            ptr = q + (std::uint64_t(token) * q_heads + h) * D;
            weight = q_weight;
            rotate = true;
        } else if (h < q_heads + kv_heads) {
            const int kh = h - q_heads;
            ptr = k + (std::uint64_t(token) * kv_heads + kh) * D;
            weight = k_weight;
            rotate = true;
        } else {
            const int vh = h - q_heads - kv_heads;
            ptr = v + (std::uint64_t(token) * kv_heads + vh) * D;
        }
        float vals[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vals[r] = ptr[lane + 32 * r];
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) sum = fmaf(vals[r], vals[r], sum);
        sum = warp_sum_32(sum);
        const float inv = 1.0f / sqrtf(sum / float(D) + eps);
        if (weight != nullptr) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int d = lane + 32 * r;
                vals[r] = vals[r] * inv * weight[d];
            }
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r) vals[r] = vals[r] * inv;
        }
        if (rotate) {
#pragma unroll
            for (int r = 0; r < kPairs; ++r) {
                const int p = lane + 32 * r;
                const float c = s_cos[p];
                const float sn = s_sin[p];
                const float x0 = vals[r];
                const float x1 = vals[r + kPairs];
                vals[r] = x0 * c - x1 * sn;
                vals[r + kPairs] = x0 * sn + x1 * c;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) ptr[lane + 32 * r] = vals[r];
    }
}

template <int D>
__launch_bounds__(128) __global__ void attention_gqa_kernel_fixed(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end,
    const int* __restrict__ pos_dev = nullptr, bool non_causal = false) {
    (void)max_context;
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    if (pos_dev) pos0 = *(const volatile int*)pos_dev;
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

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int attend_end = non_causal ? (pos0 + tokens - 1) : qpos;
    for (int s = s_begin + warp; s <= attend_end; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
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
    const int valid_warps = min(kMaxWarps, attend_end - s_begin + 1);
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

// Multi-CTA split-KV decode for the BF16 cache: same span partition and state merge as the
// ROT split, finalized without the Hadamard un-rotation.
template <int D>
__launch_bounds__(128) __global__ void attention_gqa_bf16_split_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int chunks, int cache_rows, float* __restrict__ state_m,
    float* __restrict__ state_l, float* __restrict__ state_acc, float score_scale, int window,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end,
    bool non_causal = false) {
    (void)max_context;
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int R = D / 32;
    const int block = int(blockIdx.x);
    const int pair = block / chunks;
    const int chunk = block - pair * chunks;
    const int t = pair / q_heads;
    const int qh = pair - t * q_heads;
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

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int attend_end = non_causal ? (pos0 + tokens - 1) : qpos;
    const int span = attend_end - s_begin + 1;
    const int per = ((span + chunks - 1) / chunks + 3) & ~3;
    const int lo = s_begin + chunk * per;
    const int hi = min(attend_end + 1, lo + per);
    for (int s = lo + warp; s < hi; s += 4) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::uint16_t* krow = k_cache + (std::uint64_t(row) * kv_heads + kvh) * D;
        float kv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) kv[r] = bf16_to_f32(krow[lane + 32 * r]);
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) dot = fmaf(qreg[r], kv[r], dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        const std::uint16_t* vrow = v_cache + (std::uint64_t(row) * kv_heads + kvh) * D;
        float vv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vv[r] = bf16_to_f32(vrow[lane + 32 * r]);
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
    const std::size_t sidx = (std::uint64_t(pair) * chunks + chunk) * 4 + warp;
    if (lane == 0) {
        state_m[sidx] = m;
        state_l[sidx] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) state_acc[sidx * D + lane + 32 * r] = acc[r];
}

// Defined with the ROT split below; the BF16 split merges through the same kernel without
// the Hadamard un-rotation.
template <int R, bool Rotate>
__global__ void attention_gqa_rot_split_finalize_kernel(
    const float* state_m, const float* state_l, const float* state_acc, int tokens,
    int q_heads, int groups, float* out, TraceSlot* trace_slot,
    unsigned int* trace_block_end);

template <int D>
void launch_attention_gqa_bf16_split(const float* q, const std::uint16_t* k_cache,
                                    const std::uint16_t* v_cache, int tokens, int pos0,
                                    int max_context, int q_heads, int kv_heads, float* out,
                                    float score_scale, int window, int cache_rows,
                                    int chunks, float* state, hipStream_t stream,
                                    bool non_causal = false) {
    const int blocks = tokens * q_heads * chunks;
    const std::size_t state_n = std::size_t(tokens) * q_heads * chunks * 4;
    float* state_m = state;
    float* state_l = state_m + state_n;
    float* state_acc = state_l + state_n;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_bf16_split_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1, 0,
        std::uint64_t(tokens) * q_heads * D * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * D * 4ull,
        state_n * std::size_t(D + 2) * 4ull);
    attention_gqa_bf16_split_kernel<D><<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, chunks,
        cache_rows, state_m, state_l, state_acc, score_scale, window, ts.slot, ts.block_end,
        non_causal);
    ::rocminfer::detail::trace_end_kernel();
    const unsigned fgrid = static_cast<unsigned>(tokens * q_heads);
    auto ft = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_rot_split_finalize_kernel", fgrid, 1, 1, 32, 1, 1, 0,
        state_n * std::size_t(D + 2) * 4ull,
        std::uint64_t(tokens) * q_heads * D * 4ull);
    attention_gqa_rot_split_finalize_kernel<D / 32, false><<<fgrid, 32, 0, stream>>>(
        state_m, state_l, state_acc, tokens, q_heads, chunks * 4, out, ft.slot, ft.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int ITERS>
__launch_bounds__(256) __global__ void rmsnorm_scale_cols_kernel_fixed(
    const float* __restrict__ x, const float* __restrict__ weight,
    const float* __restrict__ col_scale, float scalar, float eps, int tokens, int width,
    float* __restrict__ out, int row_stride, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float vals[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) vals[j] = x[base + tid + 256 * j];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(vals[j], vals[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        out[base + i] = ((vals[j] * inv * weight[i]) * col_scale[i]) * scalar;
    }
}

__launch_bounds__(256) __global__ void rmsnorm_scale_cols_kernel_generic(
    const float* __restrict__ x, const float* __restrict__ weight,
    const float* __restrict__ col_scale, float scalar, float eps, int tokens, int width,
    float* __restrict__ out, int row_stride, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float sum = 0.0f;
    for (int i = tid; i < width; i += 256) {
        const float v = x[base + i];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    for (int i = tid; i < width; i += 256)
        out[base + i] = ((x[base + i] * inv * weight[i]) * col_scale[i]) * scalar;
}

template <int ITERS>
__launch_bounds__(256) __global__ void rmsnorm_add_kernel_fixed(
    const float* __restrict__ x, const float* __restrict__ weight, float eps,
    float* __restrict__ residual, int tokens, int width, int row_stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float vals[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) vals[j] = x[base + tid + 256 * j];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(vals[j], vals[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        residual[base + i] += vals[j] * inv * weight[i];
    }
}

__launch_bounds__(256) __global__ void rmsnorm_add_kernel_generic(
    const float* __restrict__ x, const float* __restrict__ weight, float eps,
    float* __restrict__ residual, int tokens, int width, int row_stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float sum = 0.0f;
    for (int i = tid; i < width; i += 256) {
        const float v = x[base + i];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    for (int i = tid; i < width; i += 256)
        residual[base + i] += x[base + i] * inv * weight[i];
}

template <int ITERS>
__launch_bounds__(256) __global__ void add_rmsnorm_kernel_fixed(
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ weight, float eps, int tokens, int width,
    float* __restrict__ out, int row_stride, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float vals[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = base + tid + 256 * j;
        vals[j] = a[i] + b[i];
    }
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(vals[j], vals[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        out[base + i] = vals[j] * inv * weight[i];
    }
}

__launch_bounds__(256) __global__ void add_rmsnorm_kernel_generic(
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ weight, float eps, int tokens, int width,
    float* __restrict__ out, int row_stride, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float sum = 0.0f;
    for (int i = tid; i < width; i += 256) {
        const float v = a[base + i] + b[base + i];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    for (int i = tid; i < width; i += 256)
        out[base + i] = (a[base + i] + b[base + i]) * inv * weight[i];
}

template <int ITERS>
__launch_bounds__(256) __global__ void rmsnorm_pair_kernel_fixed(
    const float* __restrict__ x0, const float* __restrict__ w0, float* __restrict__ out0,
    const float* __restrict__ x1, const float* __restrict__ w1, float* __restrict__ out1,
    float eps, int tokens, int width, int row_stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const bool second = blockIdx.y != 0;
    const float* x = second ? x1 : x0;
    const float* weight = second ? w1 : w0;
    float* out = second ? out1 : out0;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float vals[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) vals[j] = x[base + tid + 256 * j];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) sum = fmaf(vals[j], vals[j], sum);
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        const int i = tid + 256 * j;
        out[base + i] = vals[j] * inv * weight[i];
    }
}

__launch_bounds__(256) __global__ void rmsnorm_pair_kernel_generic(
    const float* __restrict__ x0, const float* __restrict__ w0, float* __restrict__ out0,
    const float* __restrict__ x1, const float* __restrict__ w1, float* __restrict__ out1,
    float eps, int tokens, int width, int row_stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const bool second = blockIdx.y != 0;
    const float* x = second ? x1 : x0;
    const float* weight = second ? w1 : w0;
    float* out = second ? out1 : out0;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = std::uint64_t(token) * row_stride;
    float sum = 0.0f;
    for (int i = tid; i < width; i += 256) {
        const float v = x[base + i];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    for (int i = tid; i < width; i += 256) out[base + i] = x[base + i] * inv * weight[i];
}

__launch_bounds__(256) __global__ void add_scale_inplace_kernel(
    float* __restrict__ x, const float* __restrict__ src, std::int64_t n, float s,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) x[i] = (x[i] + src[i]) * s;
}

__launch_bounds__(256) __global__ void rope_qk_kernel(
    float* __restrict__ q, float* __restrict__ k, int q_heads, int kv_heads, int tokens,
    int pos0, int head_dim, const float* __restrict__ inv_freq, float rope_scale,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float s_cos[256];
    __shared__ float s_sin[256];
    const int token = int(blockIdx.x);
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = head_dim >> 1;
    if (tid < half) {
        const float angle = float(pos0 + token) * inv_freq[tid];
        s_cos[tid] = cosf(angle) * rope_scale;
        s_sin[tid] = sinf(angle) * rope_scale;
    }
    __syncthreads();
    const int total_heads = q_heads + kv_heads;
    for (int h = warp; h < total_heads; h += 8) {
        float* base = (h < q_heads)
                          ? q + (std::uint64_t(token) * q_heads + h) * head_dim
                          : k + (std::uint64_t(token) * kv_heads + (h - q_heads)) * head_dim;
        for (int p = lane; p < half; p += 32) {
            const float c = s_cos[p];
            const float sn = s_sin[p];
            const float x0 = base[p];
            const float x1 = base[p + half];
            base[p] = x0 * c - x1 * sn;
            base[p + half] = x0 * sn + x1 * c;
        }
    }
}

__device__ __forceinline__ float dflash_sanitize(float v) {
    if (!isfinite(v)) return v != v ? 0.0f : (v > 0.0f ? 65504.0f : -65504.0f);
    return v;
}

// DFlash encoder feature preparation: aux-major captured target hidden states -> sanitized
// per-aux RMSNorm (no weight inside norm) * aux_norm, written token-major [tokens][aux*width].
__launch_bounds__(256) __global__ void rmsnorm_aux_pack_kernel(
    const float* __restrict__ features, const float* __restrict__ aux_weights, float eps,
    int tokens, int row_stride_rows, int aux_count, int width, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ float warp_sums[8];
    const int block = int(blockIdx.x);
    const int token = block / aux_count;
    const int aux = block % aux_count;
    if (token >= tokens) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* src = features + (std::uint64_t(aux) * row_stride_rows + token) * width;
    const float* weight = aux_weights + std::uint64_t(aux) * width;
    float* dst = out + (std::uint64_t(token) * aux_count + aux) * width;
    float sum = 0.0f;
    for (int i = tid; i < width; i += 256) {
        const float v = dflash_sanitize(src[i]);
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float s = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_sum_32(s);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(width) + eps);
    for (int i = tid; i < width; i += 256)
        dst[i] = dflash_sanitize(src[i]) * inv * weight[i];
}

__launch_bounds__(256) __global__ void copy_f32_kernel(const float* __restrict__ src,
                                                       float* __restrict__ dst, int n,
                                                       TraceSlot* __restrict__ trace_slot,
                                                       unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < n) dst[i] = src[i];
}

__launch_bounds__(32) __global__ void rmsnorm_heads_kernel(float* __restrict__ x,
                                                           const float* __restrict__ weight,
                                                           float eps, int tokens, int heads,
                                                           int head_dim,
                                                           TraceSlot* __restrict__ trace_slot,
                                                           unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int token = block / heads;
    const int head = block % heads;
    if (token >= tokens) return;
    const int lane = int(threadIdx.x);
    float* ptr = x + (std::uint64_t(token) * heads + head) * head_dim;
    float sum = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        const float v = ptr[d];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    const float inv = 1.0f / sqrtf(sum / float(head_dim) + eps);
    for (int d = lane; d < head_dim; d += 32)
        ptr[d] = weight != nullptr ? ptr[d] * inv * weight[d] : ptr[d] * inv;
}

// ---------------------------------------------------------------------------
// Elementwise ops
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void add_inplace_kernel(float* __restrict__ dst,
                                                          const float* __restrict__ src,
                                                          std::int64_t n,
                                                          TraceSlot* __restrict__ trace_slot,
                                                          unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__launch_bounds__(256) __global__ void silu_mul_kernel(const float* __restrict__ gate,
                                                       const float* __restrict__ up,
                                                       std::int64_t n,
                                                       float* __restrict__ out,
                                                       float gate_clamp, float up_clamp,
                                                       TraceSlot* __restrict__ trace_slot,
                                                       unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float u = up[i];
    if (gate_clamp > 0.0f) g = fminf(g, gate_clamp);
    if (up_clamp > 0.0f) u = fmaxf(-up_clamp, fminf(up_clamp, u));
    out[i] = silu_f32(g) * u;
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void gelu_tanh_mul_kernel(const float* __restrict__ gate,
                                                            const float* __restrict__ up,
                                                            std::int64_t n,
                                                            float* __restrict__ out,
                                                            TraceSlot* __restrict__ trace_slot,
                                                            unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float u = up[i];
    const float g3 = g * g * g;
    const float inner = 0.7978845608028654f * (g + 0.044715f * g3);
    out[i] = 0.5f * g * (1.0f + tanhf(inner)) * u;
}

__launch_bounds__(256) __global__ void scale_inplace_kernel(float* __restrict__ x,
                                                            std::int64_t n, float s,
                                                            TraceSlot* __restrict__ trace_slot,
                                                            unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) x[i] *= s;
}

__launch_bounds__(256) __global__ void scale_cols_kernel(float* __restrict__ x,
                                                         const float* __restrict__ scale,
                                                         int rows, int width,
                                                         TraceSlot* __restrict__ trace_slot,
                                                         unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    const std::int64_t total = std::int64_t(rows) * width;
    if (i < total) x[i] *= scale[i % width];
}

__launch_bounds__(256) __global__ void softcap_kernel(float* __restrict__ x, std::int64_t n,
                                                      float cap,
                                                      TraceSlot* __restrict__ trace_slot,
                                                      unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

__launch_bounds__(256) __global__ void relu2_mul_kernel(const float* __restrict__ gate,
                                                         const float* __restrict__ up, int n,
                                                         float* __restrict__ out,
                                                         TraceSlot* __restrict__ trace_slot,
                                                         unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n) return;
    const float g = fmaxf(gate[i], 0.0f);
    out[i] = g * g * up[i];
}

__launch_bounds__(32) __global__ void rope_kernel(float* __restrict__ x,
                                                  const int* __restrict__ positions, int pos0,
                                                  int tokens, int heads, int head_dim,
                                                  int rope_start, int rope_dim,
                                                  const float* __restrict__ inv_freq,
                                                  bool interleaved, int token_stride,
                                                  int head_stride, float rope_scale,
                                                  TraceSlot* __restrict__ trace_slot,
                                                  unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int token = block / heads;
    const int head = block % heads;
    if (token >= tokens) return;
    const int lane = int(threadIdx.x);
    const int half = rope_dim >> 1;
    const int pos = positions ? positions[token] : (pos0 + token);
    float* base = x + std::uint64_t(token) * token_stride +
                  std::uint64_t(head) * head_stride + rope_start;
    for (int p = lane; p < half; p += 32) {
        const float angle = float(pos) * inv_freq[p];
        const float c = cosf(angle) * rope_scale;
        const float s = sinf(angle) * rope_scale;
        const int i0 = interleaved ? 2 * p : p;
        const int i1 = interleaved ? 2 * p + 1 : p + half;
        const float x0 = base[i0];
        const float x1 = base[i1];
        base[i0] = x0 * c - x1 * s;
        base[i1] = x0 * s + x1 * c;
    }
}

__launch_bounds__(32) __global__ void rope_pos_dev_kernel(float* __restrict__ x,
                                                          const int* __restrict__ pos_dev,
                                                          int tokens, int heads, int head_dim,
                                                          int rope_start, int rope_dim,
                                                          const float* __restrict__ inv_freq,
                                                          bool interleaved, int token_stride,
                                                          int head_stride, float rope_scale,
                                                          TraceSlot* __restrict__ trace_slot,
                                                          unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int pos0 = pos_dev ? *(const volatile int*)pos_dev : 0;
    const int block = int(blockIdx.x);
    const int token = block / heads;
    const int head = block % heads;
    if (token >= tokens) return;
    const int lane = int(threadIdx.x);
    const int half = rope_dim >> 1;
    const int pos = pos0 + token;
    float* base = x + std::uint64_t(token) * token_stride +
                  std::uint64_t(head) * head_stride + rope_start;
    for (int p = lane; p < half; p += 32) {
        const float angle = float(pos) * inv_freq[p];
        const float c = cosf(angle) * rope_scale;
        const float s = sinf(angle) * rope_scale;
        const int i0 = interleaved ? 2 * p : p;
        const int i1 = interleaved ? 2 * p + 1 : p + half;
        const float x0 = base[i0];
        const float x1 = base[i1];
        base[i0] = x0 * c - x1 * s;
        base[i1] = x0 * s + x1 * c;
    }
}

__launch_bounds__(32) __global__ void rope_rows_kernel(
    float* __restrict__ x, IntRows64 positions, int tokens, int heads, int head_dim,
    int rope_start, int rope_dim, const float* __restrict__ inv_freq, bool interleaved,
    int token_stride, int head_stride, float rope_scale, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int token = block / heads;
    const int head = block % heads;
    if (token >= tokens) return;
    const int lane = int(threadIdx.x);
    const int half = rope_dim >> 1;
    const int pos = positions.p[token];
    float* base = x + std::uint64_t(token) * token_stride +
                  std::uint64_t(head) * head_stride + rope_start;
    for (int p = lane; p < half; p += 32) {
        const float angle = float(pos) * inv_freq[p];
        const float c = cosf(angle) * rope_scale;
        const float s = sinf(angle) * rope_scale;
        const int i0 = interleaved ? 2 * p : p;
        const int i1 = interleaved ? 2 * p + 1 : p + half;
        const float x0 = base[i0];
        const float x1 = base[i1];
        base[i0] = x0 * c - x1 * s;
        base[i1] = x0 * s + x1 * c;
    }
}

// ---------------------------------------------------------------------------
// KV cache store + GQA causal attention
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void kv_store_kernel(std::uint16_t* __restrict__ k_cache,
                                                       std::uint16_t* __restrict__ v_cache,
                                                       const float* __restrict__ k,
                                                       const float* __restrict__ v, int tokens,
                                                       int pos0, int kv_heads, int head_dim,
                                                       int max_context, int cache_rows,
                                                       TraceSlot* __restrict__ trace_slot,
                                                       unsigned int* __restrict__ trace_block_end,
                                                       const int* __restrict__ pos_dev = nullptr) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    if (pos_dev) pos0 = *(const volatile int*)pos_dev;
    const std::int64_t total = std::int64_t(tokens) * kv_heads * head_dim;
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int d = int(i % head_dim);
    const int h = int((i / head_dim) % kv_heads);
    const int t = int(i / (std::int64_t(kv_heads) * head_dim));
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const std::uint64_t src = std::uint64_t(t) * kv_heads * head_dim +
                              std::uint64_t(h) * head_dim + d;
    const std::uint64_t dst = (std::uint64_t(row) * kv_heads + h) * head_dim + d;
    k_cache[dst] = f32_to_bf16_rne(k[src]);
    v_cache[dst] = f32_to_bf16_rne(v[src]);
}

// One block (128 threads = 4 warps) per (token, query head). Warps split the key range and
// merge online-softmax partials in shared memory.
__launch_bounds__(32) __global__ void attention_gqa_sink_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int q_heads,
    int kv_heads, int head_dim, const float* __restrict__ sinks, float* __restrict__ out,
    float score_scale, int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxD = 512;
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens || head_dim > kMaxD) return;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int group = q_heads / kv_heads;
    const int kvh = qh / group;
    const float* qrow = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
    const int dr = (head_dim + 31) / 32;
    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin; s <= qpos; ++s) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::uint16_t* krow =
            k_cache + (std::uint64_t(row) * kv_heads + kvh) * head_dim;
        const std::uint16_t* vrow =
            v_cache + (std::uint64_t(row) * kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (int r = 0; r < dr; ++r) {
            const int d = lane + 32 * r;
            if (d < head_dim) dot = fmaf(qrow[d], bf16_to_f32(krow[d]), dot);
        }
        dot = warp_sum_32(dot);
        const float sc = dot * score_scale;
        if (m == -INFINITY) {
            m = sc;
            l = 1.0f;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                acc[r] = d < head_dim ? bf16_to_f32(vrow[d]) : 0.0f;
            }
        } else if (sc > m) {
            const float alpha = expf(m - sc);
            l = l * alpha + 1.0f;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                acc[r] = acc[r] * alpha + (d < head_dim ? bf16_to_f32(vrow[d]) : 0.0f);
            }
            m = sc;
        } else {
            const float w = expf(sc - m);
            l += w;
            for (int r = 0; r < dr; ++r) {
                const int d = lane + 32 * r;
                if (d < head_dim) acc[r] = fmaf(w, bf16_to_f32(vrow[d]), acc[r]);
            }
        }
    }
    const float sink = sinks ? sinks[qh] : -INFINITY;
    if (m == -INFINITY) {
        l = 1.0f;
    } else if (sink > m) {
        const float alpha = expf(m - sink);
        l = l * alpha + 1.0f;
        for (int r = 0; r < dr; ++r) acc[r] *= alpha;
    } else {
        l += expf(sink - m);
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    float* orow = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        if (d < head_dim) orow[d] = acc[r] * inv;
    }
}

__launch_bounds__(128) __global__ void attention_gqa_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int head_dim, float* __restrict__ out, float score_scale,
    int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end,
    const int* __restrict__ pos_dev = nullptr, bool non_causal = false) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    if (pos_dev) pos0 = *(const volatile int*)pos_dev;
    constexpr int kMaxD = 512;
    constexpr int kMaxWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem; // [kMaxWarps][kMaxD]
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

    float qreg[kMaxD / 32];
    const int dr = (head_dim + 31) / 32;
    for (int r = 0; r < dr; ++r) {
        const int d = lane + 32 * r;
        qreg[r] = (d < head_dim) ? qvec[d] : 0.0f;
    }

    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int attend_end = non_causal ? (pos0 + tokens - 1) : qpos;
    for (int s = s_begin + warp; s <= attend_end; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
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
                if (d < head_dim) acc[r] = acc[r] * alpha + bf16_to_f32(vrow[d]);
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
    // Store partials: lanes cover dims lane + 32*r.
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
    const int valid_warps = min(kMaxWarps, attend_end - s_begin + 1);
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

// Head-grouped dense GQA attention: one block per (token, kv_head), one warp per query head
// in that KV group, staging a batch of K/V positions in shared memory once for all heads.
// Cuts KV cache reads by q_heads/kv_heads (8-12x on Qwen4/Qwen3.8) for prefill.
__launch_bounds__(1024) __global__ void attention_gqa_grouped_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int head_dim, float* __restrict__ out, float score_scale,
    int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end, bool non_causal) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxC = 2;
    constexpr int kBatch = 16;
    extern __shared__ __align__(16) float smem[];
    const int task = int(blockIdx.x);
    const int t = task / kv_heads;
    const int kvh = task - t * kv_heads;
    if (t >= tokens || head_dim > 256) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_per_kv = q_heads / kv_heads;
    if (warp >= q_per_kv) return;
    const int qh = kvh * q_per_kv + warp;
    const int qpos = pos0 + t;
    const int chunks = (head_dim + 127) / 128;
    float4 qreg[kMaxC];
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) qreg[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float* qrow = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) {
        const int d = c * 128 + lane * 4;
        if (c < chunks && d + 3 < head_dim) qreg[c] = *reinterpret_cast<const float4*>(qrow + d);
    }
    float4 acc[kMaxC];
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) acc[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m = -INFINITY;
    float l = 0.0f;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int attend_end = non_causal ? (pos0 + tokens - 1) : qpos;
    const int elems = 2 * head_dim;
    for (int s0 = s_begin; s0 <= attend_end; s0 += kBatch) {
        __syncthreads();
        const int nb = min(kBatch, attend_end - s0 + 1);
        for (int pp = 0; pp < nb; ++pp) {
            const int s = s0 + pp;
            const int row = (cache_rows > 0) ? (s % cache_rows) : s;
            const bool ok = s >= 0 && s < max_context && row >= 0 && row < max_context;
            const std::uint64_t rowoff =
                ok ? (std::uint64_t(row) * kv_heads + kvh) * head_dim : 0;
            for (int e = tid; e < elems; e += int(blockDim.x)) {
                const int side = (e >= head_dim) ? 1 : 0;
                const int d = e - side * head_dim;
                float val = 0.0f;
                if (ok) {
                    const std::uint16_t* cache = (side == 0) ? k_cache : v_cache;
                    val = bf16_to_f32(cache[rowoff + d]);
                }
                smem[(pp * 2 + side) * head_dim + d] = val;
            }
        }
        __syncthreads();
        for (int pp = 0; pp < nb; ++pp) {
            const float* kp = smem + (pp * 2) * head_dim;
            const float* vp = smem + (pp * 2 + 1) * head_dim;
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
            dot = warp_sum_32(dot);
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

// Tile-queries GQA attention: one workgroup serves a tile of up to 8 query
// (token, query-head) pairs of one KV head and stages each K/V batch in shared memory once,
// cutting cache traffic by the tile size and keeping all warps active for small q_per_kv
// (Gemma 4: q_per_kv 2 on sliding layers, 8 on full layers with head_dim 512).
__launch_bounds__(256) __global__ void attention_gqa_tile_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int head_dim, float* __restrict__ out, float score_scale,
    int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end, bool non_causal = false) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxC = 4;
    const int q_per_kv = q_heads / kv_heads;
    const int bq = 1;
    const int tile = int(blockIdx.x) / kv_heads;
    const int kvh = int(blockIdx.x) - tile * kv_heads;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_tok = warp / q_per_kv;
    const int qh_local = warp - warp_tok * q_per_kv;
    const int t = tile * bq + warp_tok;
    const bool t_active =
        warp < bq * q_per_kv && warp_tok < bq && t < tokens;
    const int qh = kvh * q_per_kv + qh_local;
    const int qpos = pos0 + t;
    const int chunks = (head_dim + 127) / 128;
    extern __shared__ __align__(16) float smem[];
    const int kBatch = 8;
    float4 qreg[kMaxC];
    float4 acc[kMaxC];
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) {
        qreg[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (t_active) {
        const float* qrow = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
#pragma unroll
        for (int c = 0; c < kMaxC; ++c) {
            const int d = c * 128 + lane * 4;
            if (c < chunks && d + 3 < head_dim)
                qreg[c] = *reinterpret_cast<const float4*>(qrow + d);
        }
    }
    float m = -INFINITY;
    float l = 0.0f;
    const int t_first = tile * bq;
    const int t_last = min(tokens, t_first + bq) - 1;
    if (t_last < t_first) return;
    const int qpos_max = pos0 + t_last;
    const int qpos_min = pos0 + t_first;
    const int min_begin =
        (window > 0 && qpos_min - window + 1 > 0) ? (qpos_min - window + 1) : 0;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int attend_end = non_causal ? (pos0 + tokens - 1) : qpos_max;
    const int elems = 2 * head_dim;
    for (int s0 = min_begin; s0 <= attend_end; s0 += kBatch) {
        __syncthreads();
        const int nb = min(kBatch, attend_end - s0 + 1);
        for (int pp = 0; pp < nb; ++pp) {
            const int s = s0 + pp;
            const int row = (cache_rows > 0) ? (s % cache_rows) : s;
            const bool ok = s >= 0 && s < max_context && row >= 0 && row < max_context;
            const std::uint64_t rowoff =
                ok ? (std::uint64_t(row) * kv_heads + kvh) * head_dim : 0;
            for (int e = tid; e < elems; e += int(blockDim.x)) {
                const int side = (e >= head_dim) ? 1 : 0;
                const int d = e - side * head_dim;
                float val = 0.0f;
                if (ok) {
                    const std::uint16_t* cache = (side == 0) ? k_cache : v_cache;
                    val = bf16_to_f32(cache[rowoff + d]);
                }
                smem[(pp * 2 + side) * head_dim + d] = val;
            }
        }
        __syncthreads();
        if (t_active) {
            for (int pp = 0; pp < nb; ++pp) {
                const int s = s0 + pp;
                if (s < s_begin || s > attend_end) continue;
                const float* kp = smem + (pp * 2) * head_dim;
                const float* vp = smem + (pp * 2 + 1) * head_dim;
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
                dot = warp_sum_32(dot);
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
    }
    if (!t_active) return;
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

// Flash-style query-tiled GQA prefill: one workgroup serves bq = (8 * NQ) / q_per_kv query
// tokens x q_per_kv heads of one KV head, with 8 warps each holding NQ query vectors
// in registers and streaming K/V blocks staged once in shared memory (BF16) for all warps.
// Cuts K/V traffic by bq versus per-token attention and keeps all 8 warps active for
// q_per_kv = 1 .. 8 * NQ (up to 32 for D <= 256, 16 for D = 512), covering Qwen4's
// 24Q/2KV = 12 (bq = 2) as well as Gemma 4, Flint and Qwen3-MoE. When q_per_kv does not
// divide 8 * NQ, trailing warps have tloc >= bq and are masked by qv_ok.
template <int D>
__device__ __forceinline__ void prefill_load_bf16_vec(const std::uint16_t* __restrict__ ptr,
                                                      float* __restrict__ dst) {
    constexpr int kChunk = D / 32;
    if constexpr (kChunk == 4) {
        const uint2 v = *reinterpret_cast<const uint2*>(ptr);
        dst[0] = __uint_as_float(v.x << 16);
        dst[1] = __uint_as_float(v.x & 0xFFFF0000u);
        dst[2] = __uint_as_float(v.y << 16);
        dst[3] = __uint_as_float(v.y & 0xFFFF0000u);
    } else if constexpr (kChunk == 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(ptr);
        dst[0] = __uint_as_float(v.x << 16);
        dst[1] = __uint_as_float(v.x & 0xFFFF0000u);
        dst[2] = __uint_as_float(v.y << 16);
        dst[3] = __uint_as_float(v.y & 0xFFFF0000u);
        dst[4] = __uint_as_float(v.z << 16);
        dst[5] = __uint_as_float(v.z & 0xFFFF0000u);
        dst[6] = __uint_as_float(v.w << 16);
        dst[7] = __uint_as_float(v.w & 0xFFFF0000u);
    } else {
        const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
        const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
        dst[0] = __uint_as_float(v0.x << 16);
        dst[1] = __uint_as_float(v0.x & 0xFFFF0000u);
        dst[2] = __uint_as_float(v0.y << 16);
        dst[3] = __uint_as_float(v0.y & 0xFFFF0000u);
        dst[4] = __uint_as_float(v0.z << 16);
        dst[5] = __uint_as_float(v0.z & 0xFFFF0000u);
        dst[6] = __uint_as_float(v0.w << 16);
        dst[7] = __uint_as_float(v0.w & 0xFFFF0000u);
        dst[8] = __uint_as_float(v1.x << 16);
        dst[9] = __uint_as_float(v1.x & 0xFFFF0000u);
        dst[10] = __uint_as_float(v1.y << 16);
        dst[11] = __uint_as_float(v1.y & 0xFFFF0000u);
        dst[12] = __uint_as_float(v1.z << 16);
        dst[13] = __uint_as_float(v1.z & 0xFFFF0000u);
        dst[14] = __uint_as_float(v1.w << 16);
        dst[15] = __uint_as_float(v1.w & 0xFFFF0000u);
    }
}

__device__ __forceinline__ float prefill_fast_exp(float x) {
    return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
}

template <int D, int NQ = 2>
__launch_bounds__(256) __global__ void attention_gqa_prefill_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end, bool non_causal) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kChunk = D / 32;
    constexpr int BK = 4096 / D; // K + V = 2 * BK * D * 2 bytes = 16 KiB
    constexpr int kVecsPerRow = D / 8;
    constexpr int kChunksPerSide = BK * kVecsPerRow;
    extern __shared__ __align__(16) std::uint16_t skv[];
    const int q_per_kv = q_heads / kv_heads;
    const int bq = (8 * NQ) / q_per_kv;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kvh = int(blockIdx.y);
    const int t0 = int(blockIdx.x) * bq;
    if (t0 >= tokens) return;
    const int t_end = min(tokens, t0 + bq);
    const int qpos_tile_max = pos0 + t_end - 1;
    const int qpos_tile_min = pos0 + t0;
    // Non-causal attention must see the whole prompt, not just the last query
    // in this query tile: a query tile before the final one has qpos_tile_max
    // smaller than pos0 + tokens - 1.
    const int attend_max = non_causal ? (pos0 + tokens - 1) : qpos_tile_max;
    const int min_begin =
        (window > 0 && qpos_tile_min - window + 1 > 0) ? (qpos_tile_min - window + 1) : 0;

    bool qv_ok[NQ];
    int qv_t[NQ];
    int qv_h[NQ];
    int qv_pos[NQ];
    int qv_sbegin[NQ];
    float qreg[NQ][kChunk];
    float acc[NQ][kChunk];
    float m[NQ];
    float l[NQ];
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
        const int widx = warp * NQ + i;
        const int tloc = widx / q_per_kv;
        const int qhl = widx - tloc * q_per_kv;
        const int t = t0 + tloc;
        qv_t[i] = t;
        qv_h[i] = kvh * q_per_kv + qhl;
        qv_pos[i] = pos0 + t;
        // When q_per_kv does not divide 8 * NQ, trailing warps would map past this tile's
        // bq query rows; mask them so they neither read nor write another tile's rows.
        qv_ok[i] = tloc < bq && t < tokens;
        qv_sbegin[i] =
            (window > 0 && qv_pos[i] - window + 1 > 0) ? (qv_pos[i] - window + 1) : 0;
        m[i] = -INFINITY;
        l[i] = 0.0f;
#pragma unroll
        for (int r = 0; r < kChunk; ++r) {
            qreg[i][r] = 0.0f;
            acc[i][r] = 0.0f;
        }
        if (qv_ok[i]) {
            const float* qrow =
                q + (std::uint64_t(t) * q_heads + qv_h[i]) * D + lane * kChunk;
#pragma unroll
            for (int r4 = 0; r4 < kChunk; r4 += 4) {
                const float4 v = *reinterpret_cast<const float4*>(qrow + r4);
                qreg[i][r4 + 0] = v.x;
                qreg[i][r4 + 1] = v.y;
                qreg[i][r4 + 2] = v.z;
                qreg[i][r4 + 3] = v.w;
            }
        }
    }

    for (int s0 = min_begin; s0 <= attend_max; s0 += BK) {
        __syncthreads();
        const int nb = min(BK, attend_max - s0 + 1);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 256;
            const int side = idx / kChunksPerSide;
            const int rem = idx - side * kChunksPerSide;
            const int p = rem / kVecsPerRow;
            const int col = (rem - p * kVecsPerRow) * 8;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            const int s = s0 + p;
            if (p < nb && s >= 0 && s < max_context) {
                const int row = (cache_rows > 0) ? (s % cache_rows) : s;
                if (row >= 0 && row < max_context) {
                    const std::uint16_t* cache = (side == 0) ? k_cache : v_cache;
                    const std::uint16_t* src =
                        cache + (std::uint64_t(row) * kv_heads + kvh) * D + col;
                    val = *reinterpret_cast<const uint4*>(src);
                }
            }
            *reinterpret_cast<uint4*>(skv + (side * BK + p) * D + col) = val;
        }
        __syncthreads();
        for (int p = 0; p < nb; ++p) {
            const int s = s0 + p;
            const std::uint16_t* kp = skv + p * D + lane * kChunk;
            const std::uint16_t* vp = skv + (BK + p) * D + lane * kChunk;
            bool act[NQ];
            bool any = false;
#pragma unroll
            for (int i = 0; i < NQ; ++i) {
                const int attend_hi = non_causal ? attend_max : qv_pos[i];
                act[i] = qv_ok[i] && s <= attend_hi && s >= qv_sbegin[i];
                any = any || act[i];
            }
            if (!any) continue;
            float kf[kChunk];
            float vf[kChunk];
            prefill_load_bf16_vec<D>(kp, kf);
            prefill_load_bf16_vec<D>(vp, vf);
#pragma unroll
            for (int i = 0; i < NQ; ++i) {
                if (!act[i]) continue;
                float dot = 0.0f;
#pragma unroll
                for (int r = 0; r < kChunk; ++r) dot = fmaf(qreg[i][r], kf[r], dot);
                dot = warp_sum_32(dot);
                const float scaled = dot * score_scale;
                if (scaled > m[i]) {
                    const float alpha = prefill_fast_exp(m[i] - scaled);
                    l[i] = l[i] * alpha + 1.0f;
#pragma unroll
                    for (int r = 0; r < kChunk; ++r) acc[i][r] = fmaf(acc[i][r], alpha, vf[r]);
                    m[i] = scaled;
                } else {
                    const float w = prefill_fast_exp(scaled - m[i]);
                    l[i] += w;
#pragma unroll
                    for (int r = 0; r < kChunk; ++r) acc[i][r] = fmaf(w, vf[r], acc[i][r]);
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < NQ; ++i) {
        if (!qv_ok[i]) continue;
        const float inv = l[i] > 0.0f ? 1.0f / l[i] : 0.0f;
        float* orow = out + (std::uint64_t(qv_t[i]) * q_heads + qv_h[i]) * D + lane * kChunk;
#pragma unroll
        for (int r4 = 0; r4 < kChunk; r4 += 4) {
            float4 v;
            v.x = acc[i][r4 + 0] * inv;
            v.y = acc[i][r4 + 1] * inv;
            v.z = acc[i][r4 + 2] * inv;
            v.w = acc[i][r4 + 3] * inv;
            *reinterpret_cast<float4*>(orow + r4) = v;
        }
    }
}

__launch_bounds__(256) __global__ void add_bias_rows_kernel(float* __restrict__ x,
                                                            const float* __restrict__ bias,
                                                            int tokens, int width,
                                                            TraceSlot* __restrict__ trace_slot,
                                                            unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * width;
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int col = int(i % width);
    x[i] += bias[col];
}

// Opt-in quantized KV cache: symmetric per-(token, kv_head) int8 K/V plus one FP32 scale
// each. Data lives in the first cache_rows*kv_heads*head_dim bytes of the existing cache
// buffers and scales in the aligned tail; the BF16 cache allocation is larger than this.
__launch_bounds__(256) __global__ void kv_store_int8_kernel(
    std::uint8_t* __restrict__ k_cache, std::uint8_t* __restrict__ v_cache,
    const float* __restrict__ k, const float* __restrict__ v, int tokens, int pos0,
    int kv_heads, int head_dim, int max_context, int cache_rows,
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
    const std::uint64_t src_base =
        (std::uint64_t(t) * kv_heads + h) * std::uint64_t(head_dim);
    const std::uint64_t dst_base =
        (std::uint64_t(row) * kv_heads + h) * std::uint64_t(head_dim);
    const std::uint64_t data_bytes =
        (std::uint64_t(cache_rows > 0 ? cache_rows : max_context) *
             std::uint64_t(kv_heads) * std::uint64_t(head_dim) + 3ull) &
        ~3ull;
    auto* ks = reinterpret_cast<float*>(k_cache + data_bytes);
    auto* vs = reinterpret_cast<float*>(v_cache + data_bytes);
    auto quant = [&](const float* src, std::uint8_t* dst, float* scales) {
        float amax = 0.0f;
        for (int d = lane; d < head_dim; d += 32)
            amax = fmaxf(amax, fabsf(src[src_base + d]));
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            int qi = __float2int_rn(src[src_base + d] * inv);
            qi = max(-127, min(127, qi));
            dst[dst_base + d] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qi));
        }
        if (lane == 0) scales[std::uint64_t(row) * kv_heads + h] = amax * (1.0f / 127.0f);
    };
    quant(k, k_cache, ks);
    quant(v, v_cache, vs);
}

__launch_bounds__(128) __global__ void attention_gqa_int8_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int head_dim, float* __restrict__ out, float score_scale,
    int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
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
    const std::uint64_t data_bytes =
        (std::uint64_t(cache_rows > 0 ? cache_rows : max_context) *
             std::uint64_t(kv_heads) * std::uint64_t(head_dim) + 3ull) &
        ~3ull;
    const float* ks = reinterpret_cast<const float*>(k_cache + data_bytes);
    const float* vs = reinterpret_cast<const float*>(v_cache + data_bytes);
    float qreg[kMaxD / 32];
    const int dr = head_dim / 32;
    for (int r = 0; r < dr; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::uint64_t kvrow = (std::uint64_t(row) * kv_heads + kvh);
        const std::int8_t* krow =
            reinterpret_cast<const std::int8_t*>(k_cache) + kvrow * head_dim;
        float dot = 0.0f;
        for (int r = 0; r < dr; ++r)
            dot = fmaf(qreg[r], float(krow[lane + 32 * r]), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale * ks[kvrow];
        const std::int8_t* vrow =
            reinterpret_cast<const std::int8_t*>(v_cache) + kvrow * head_dim;
        const float vscale = vs[kvrow];
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < dr; ++r)
                acc[r] = acc[r] * alpha + float(vrow[lane + 32 * r]) * vscale;
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < dr; ++r)
                acc[r] = fmaf(w * vscale, float(vrow[lane + 32 * r]), acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < dr; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[kMaxD / 32];
    for (int r = 0; r < dr; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
        for (int r = 0; r < dr; ++r) gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
    for (int r = 0; r < dr; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

/**
 * @brief Grouped GQA attention for INT8 KV caches.
 *
 * One workgroup per (token, KV head); each warp owns one query head of that KV group.
 * K/V rows and their per-(row, kv_head) scales are staged once into shared memory in
 * batches of kBatch and reused by every warp, cutting K/V global traffic by q_per_kv.
 * head_dim = 32 * R, R in {1, 2, 4, 8, 16}. Requires q_per_kv in [1, 32].
 */
template <int R>
__launch_bounds__(1024) __global__ void attention_gqa_int8_grouped_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kD = R * 32;
    constexpr int kBatch = 16;
    __shared__ std::int8_t sk[kBatch * kD];
    __shared__ std::int8_t sv[kBatch * kD];
    __shared__ float sks[kBatch];
    __shared__ float svs[kBatch];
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
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::uint64_t data_bytes =
        (std::uint64_t(rows) * std::uint64_t(kv_heads) * std::uint64_t(kD) + 3ull) & ~3ull;
    const float* ks = reinterpret_cast<const float*>(k_cache + data_bytes);
    const float* vs = reinterpret_cast<const float*>(v_cache + data_bytes);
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
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s0 = s_begin; s0 <= qpos; s0 += kBatch) {
        __syncthreads();
        const int nb = min(kBatch, qpos - s0 + 1);
        const int elems = nb * kD;
        for (int idx = tid; idx < elems; idx += int(blockDim.x)) {
            const int p = idx / kD;
            const int d = idx - p * kD;
            const int s = s0 + p;
            const int row = (cache_rows > 0) ? (s % cache_rows) : s;
            const std::size_t kvrow =
                std::size_t(row) * std::size_t(kv_heads) + std::size_t(kvh);
            sk[idx] = reinterpret_cast<const std::int8_t*>(k_cache)[kvrow * kD + d];
            sv[idx] = reinterpret_cast<const std::int8_t*>(v_cache)[kvrow * kD + d];
        }
        if (tid < nb) {
            const int s = s0 + tid;
            const int row = (cache_rows > 0) ? (s % cache_rows) : s;
            const std::size_t kvrow =
                std::size_t(row) * std::size_t(kv_heads) + std::size_t(kvh);
            sks[tid] = ks[kvrow];
            svs[tid] = vs[kvrow];
        }
        __syncthreads();
        if (active) {
            for (int p = 0; p < nb; ++p) {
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

template <int R>
void launch_attention_gqa_int8_grouped(const float* q, const std::uint8_t* k_cache,
                                       const std::uint8_t* v_cache, int tokens, int pos0,
                                       int max_context, int q_heads, int kv_heads,
                                       float* out, float score_scale, int window,
                                       int cache_rows, hipStream_t stream) {
    const int q_per_kv = q_heads / kv_heads;
    const unsigned blocks = static_cast<unsigned>(tokens * kv_heads);
    const unsigned threads = static_cast<unsigned>(q_per_kv * 32);
    const int smem = 2 * 16 * (R * 32) + 2 * 16 * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_int8_grouped_kernel", blocks, 1, 1, threads, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * (R * 32) * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                (R * 32ull + 8ull),
        std::uint64_t(tokens) * q_heads * (R * 32) * 4ull);
    attention_gqa_int8_grouped_kernel<R><<<blocks, threads, 0, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out, score_scale,
        window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

// ---------------------------------------------------------------------------
// ROT KV cache: per-(token, head) normalized FWHT (orthogonal rotation), then symmetric
// signed quantization with one scale per 32-element block. Bits=4 stores [-7,7] nibbles
// with a BF16 scale (18 bytes/block); Bits=8 stores [-127,127] int8 with an FP32 scale
// (36 bytes/block). K and V may use different bit widths (hybrid). Lane l owns element
// index l + 32*r for head_dim = 32*R (R in {1,2,4,8,16}), so r indexes both the 32-value
// block and the per-block scale. Both K and V are stored rotated; Q is rotated on load and
// the accumulated V output is inverse-rotated once per query head (the normalized Sylvester
// FWHT is self-inverse). Layout in k_cache/v_cache:
//   data:   [rows][kv_heads][R * (Bits/2) bytes]  (4-bit: low nibble even element)
//   scales: [rows][kv_heads][R 16-bit]            at align4(data)
// where rows = cache_rows > 0 ? cache_rows : max_context.
// ---------------------------------------------------------------------------
template <int R>
__device__ __forceinline__ void rot_fwht(float (&v)[R], int lane) {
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

// ---------------------------------------------------------------------------
// NVFP4 KV codec (upstream-compatible after normalized H_D rotation): every 16-value group is
// E2M1(code) * UE4M3(scale); scale = E4M3FN RNE/SATFINITE(clamp(amax/6, 2^-9, 448)), zero
// group -> scale 0 and codes 0, codes = E2M1 RNE/SATFINITE(x / decoded_scale). Layout per
// buffer: data [rows][kv_heads][R*16 bytes] (low nibble = even feature), scales
// [rows][kv_heads][2*R bytes] at align4(data). Optional FlagRot (K only): high bit of scale
// byte 2*r selects normalized H32 on piece r vs identity; high bit of scale byte 2*R-1
// selects whole-head H_D (piece flag bits are cleared).
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned nvfp4_e4m3_encode_positive(float mag) {
    if (mag >= 448.0f) return 0x7Eu;
    if (mag < 0.015625f) { // 2^-6: subnormal E4M3 range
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

__device__ __forceinline__ unsigned nvfp4_e2m1_encode(float x) {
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

__device__ __forceinline__ float nvfp4_scale_from_absmax(float amax, unsigned& scale_code) {
    if (amax == 0.0f) {
        scale_code = 0;
        return 0.0f;
    }
    const float bounded = fminf(448.0f, fmaxf(0.001953125f, amax / 6.0f));
    scale_code = nvfp4_e4m3_encode_positive(bounded);
    return nvfp4_ue4m3(scale_code);
}

__device__ __forceinline__ std::size_t nvfp4_data_bytes(int rows, int kv_heads, int r_count) {
    return (std::size_t(rows) * std::size_t(kv_heads) * std::size_t(r_count) * 16u + 3u) &
           ~std::size_t(3u);
}

__device__ __forceinline__ float nvfp4_group16_amax(float v) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    return amax;
}

__device__ __forceinline__ void nvfp4_quantize_lane(float x, unsigned& code, unsigned& sc_code,
                                                    float& deq) {
    const float amax = nvfp4_group16_amax(x);
    const float sc = nvfp4_scale_from_absmax(amax, sc_code);
    if (sc_code == 0u) {
        code = 0;
        deq = 0.0f;
    } else {
        code = nvfp4_e2m1_encode(x / sc);
        deq = nvfp4_e2m1(code) * sc;
    }
}

__device__ __forceinline__ float nvfp4_kv_value(const std::uint8_t* data,
                                                const std::uint8_t* scales, int r, int lane) {
    const std::uint8_t byte = data[r * 16 + (lane >> 1)];
    const unsigned nib = (lane & 1) ? (unsigned(byte) >> 4) : (unsigned(byte) & 0xFu);
    const unsigned raw = scales[2 * r + (lane >> 4)];
    const unsigned sc = raw & 0x7Fu;
    if (sc == 0u) return 0.0f;
    return nvfp4_e2m1(nib) * nvfp4_ue4m3(sc);
}

template <int R>
__device__ __forceinline__ void nvfp4_store_fixed(std::uint8_t* cache, std::size_t head_index,
                                                  std::size_t data_bytes, float (&v)[R],
                                                  int lane) {
    std::uint8_t* data = cache + head_index * std::size_t(R * 16);
    std::uint8_t* scales = cache + data_bytes + head_index * std::size_t(R * 2);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float amax = nvfp4_group16_amax(v[r]);
        unsigned sc_code = 0;
        const float sc = nvfp4_scale_from_absmax(amax, sc_code);
        unsigned code = 0;
        if (sc_code != 0u) code = nvfp4_e2m1_encode(v[r] / sc);
        const unsigned peer = __shfl_xor(code, 1);
        if ((lane & 1) == 0)
            data[r * 16 + (lane >> 1)] =
                static_cast<std::uint8_t>((code & 0xF) | ((peer & 0xF) << 4));
        if ((lane & 15) == 0) scales[2 * r + (lane >> 4)] = static_cast<std::uint8_t>(sc_code);
    }
}

template <int R>
__device__ __forceinline__ void nvfp4_store_flagrot_write(
    std::uint8_t* cache, std::size_t head_index, std::size_t data_bytes, int lane,
    bool use_whole, const unsigned (&sel_code)[R], const unsigned (&sel_sc)[R],
    const bool (&sel_h32)[R], const unsigned (&whole_code)[R],
    const unsigned (&whole_sc)[R]) {
    std::uint8_t* data = cache + head_index * std::size_t(R * 16);
    std::uint8_t* scales = cache + data_bytes + head_index * std::size_t(R * 2);
#pragma unroll
    for (int r = 0; r < R; ++r) {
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
            if (r == R - 1 && use_whole) b1 |= 0x80u;
            scales[2 * r] = static_cast<std::uint8_t>(b0);
            scales[2 * r + 1] = static_cast<std::uint8_t>(b1);
        }
    }
}

template <int R>
__device__ __forceinline__ void nvfp4_store_flagrot_mse(std::uint8_t* cache,
                                                        std::size_t head_index,
                                                        std::size_t data_bytes,
                                                        float (&v)[R], int lane) {
    unsigned sel_code[R];
    unsigned sel_sc[R];
    bool sel_h32[R];
    float piece_err = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        unsigned id_code, id_sc;
        float id_deq;
        nvfp4_quantize_lane(v[r], id_code, id_sc, id_deq);
        const float id_err = warp_sum_32((v[r] - id_deq) * (v[r] - id_deq));
        float hv[1] = {v[r]};
        rot_fwht<1>(hv, lane);
        unsigned h_code, h_sc;
        float h_deq;
        nvfp4_quantize_lane(hv[0], h_code, h_sc, h_deq);
        const float h_err = warp_sum_32((hv[0] - h_deq) * (hv[0] - h_deq));
        const bool use_h32 = h_err < id_err;
        sel_h32[r] = use_h32;
        sel_code[r] = use_h32 ? h_code : id_code;
        sel_sc[r] = use_h32 ? h_sc : id_sc;
        piece_err += use_h32 ? h_err : id_err;
    }
    float hvR[R];
#pragma unroll
    for (int r = 0; r < R; ++r) hvR[r] = v[r];
    rot_fwht<R>(hvR, lane);
    unsigned whole_code[R];
    unsigned whole_sc[R];
    float whole_err = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float deq;
        nvfp4_quantize_lane(hvR[r], whole_code[r], whole_sc[r], deq);
        whole_err += warp_sum_32((hvR[r] - deq) * (hvR[r] - deq));
    }
    const bool use_whole = whole_err < piece_err;
    nvfp4_store_flagrot_write<R>(cache, head_index, data_bytes, lane, use_whole,
                                 sel_code, sel_sc, sel_h32, whole_code, whole_sc);
}

// Query-moment weighted FlagRot: for each candidate T in {I, H32} per 32-piece and
// T = H_D for the whole head, choose the transform minimizing
//   sum_g ( (T q_g) . (T k - Q(T k)) )^2 = e_T^T (sum_g q_T,g q_T,g^T) e_T,
// using the G = q_heads/kv_heads query vectors of the same token. Falls back to
// unweighted MSE selection when q is absent.
template <int R>
__device__ __forceinline__ void nvfp4_store_flagrot_qw(std::uint8_t* cache,
                                                       std::size_t head_index,
                                                       std::size_t data_bytes,
                                                       float (&v)[R], int lane,
                                                       const float* q_base, int g_count) {
    constexpr int kD = 32 * R;
    unsigned sel_code[R];
    unsigned sel_sc[R];
    bool sel_h32[R];
    float piece_err = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        unsigned id_code, id_sc;
        float id_deq;
        nvfp4_quantize_lane(v[r], id_code, id_sc, id_deq);
        const float id_e = v[r] - id_deq;
        float hv[1] = {v[r]};
        rot_fwht<1>(hv, lane);
        unsigned h_code, h_sc;
        float h_deq;
        nvfp4_quantize_lane(hv[0], h_code, h_sc, h_deq);
        const float h_e = hv[0] - h_deq;
        float id_err = 0.0f;
        float h_err = 0.0f;
        for (int g = 0; g < g_count; ++g) {
            const float qp = q_base[g * kD + 32 * r + lane];
            const float id_dot = warp_sum_32(id_e * qp);
            id_err = fmaf(id_dot, id_dot, id_err);
            float qh[1] = {qp};
            rot_fwht<1>(qh, lane);
            const float h_dot = warp_sum_32(h_e * qh[0]);
            h_err = fmaf(h_dot, h_dot, h_err);
        }
        const bool use_h32 = h_err < id_err;
        sel_h32[r] = use_h32;
        sel_code[r] = use_h32 ? h_code : id_code;
        sel_sc[r] = use_h32 ? h_sc : id_sc;
        piece_err += use_h32 ? h_err : id_err;
    }
    float hvR[R];
#pragma unroll
    for (int r = 0; r < R; ++r) hvR[r] = v[r];
    rot_fwht<R>(hvR, lane);
    unsigned whole_code[R];
    unsigned whole_sc[R];
    float whole_e[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float deq;
        nvfp4_quantize_lane(hvR[r], whole_code[r], whole_sc[r], deq);
        whole_e[r] = hvR[r] - deq;
    }
    float whole_err = 0.0f;
    for (int g = 0; g < g_count; ++g) {
        float qw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) qw[r] = q_base[g * kD + 32 * r + lane];
        rot_fwht<R>(qw, lane);
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) dot = fmaf(whole_e[r], qw[r], dot);
        const float wg = warp_sum_32(dot);
        whole_err = fmaf(wg, wg, whole_err);
    }
    const bool use_whole = whole_err < piece_err;
    nvfp4_store_flagrot_write<R>(cache, head_index, data_bytes, lane, use_whole,
                                 sel_code, sel_sc, sel_h32, whole_code, whole_sc);
}

// FlagMode: 0 = fixed H_D NVFP4, 1 = FlagRot MSE selection, 2 = FlagRot query-moment
// selection (bits 96).
template <int R, int FlagMode>
__launch_bounds__(256) __global__ void kv_store_nvfp4_kernel(
    std::uint8_t* __restrict__ k_cache, std::uint8_t* __restrict__ v_cache,
    const float* __restrict__ k, const float* __restrict__ v, int tokens, int pos0,
    int kv_heads, int max_context, int cache_rows, const float* __restrict__ q,
    int q_heads, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * kv_heads;
    if (warp_global >= total) return;
    const int t = warp_global / kv_heads;
    const int h = warp_global - t * kv_heads;
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const std::size_t k_data_bytes = nvfp4_data_bytes(rows, kv_heads, R);
    const std::size_t v_data_bytes = nvfp4_data_bytes(rows, kv_heads, R);
    const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + h;
    const std::uint64_t src = (std::uint64_t(t) * kv_heads + h) * std::size_t(R * 32);
    float kr[R];
    float vr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        kr[r] = k[src + std::size_t(d)];
        vr[r] = v[src + std::size_t(d)];
    }
    if constexpr (FlagMode == 2) {
        const int g_count = (q_heads > 0 && kv_heads > 0 && (q_heads % kv_heads) == 0)
                                ? (q_heads / kv_heads)
                                : 0;
        if (q != nullptr && g_count > 0) {
            const float* q_base =
                q + (std::uint64_t(t) * q_heads + std::uint64_t(h) * g_count) *
                        std::size_t(R * 32);
            nvfp4_store_flagrot_qw<R>(k_cache, head_index, k_data_bytes, kr, lane, q_base,
                                      g_count);
        } else {
            nvfp4_store_flagrot_mse<R>(k_cache, head_index, k_data_bytes, kr, lane);
        }
    } else if constexpr (FlagMode == 1) {
        nvfp4_store_flagrot_mse<R>(k_cache, head_index, k_data_bytes, kr, lane);
    } else {
        rot_fwht<R>(kr, lane);
        nvfp4_store_fixed<R>(k_cache, head_index, k_data_bytes, kr, lane);
    }
    rot_fwht<R>(vr, lane);
    nvfp4_store_fixed<R>(v_cache, head_index, v_data_bytes, vr, lane);
}

template <int R, bool FlagRotK>
__launch_bounds__(128) __global__ void attention_gqa_nvfp4_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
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
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::size_t data_bytes = nvfp4_data_bytes(rows, kv_heads, R);
    const auto* kscales_base = k_cache + data_bytes;
    const auto* vscales_base = v_cache + data_bytes;

    float q_plain[R];
    float q_whole[R];
    float q_h32[R];
#pragma unroll
    for (int r = 0; r < R; ++r) q_plain[r] = qvec[lane + 32 * r];
#pragma unroll
    for (int r = 0; r < R; ++r) q_whole[r] = q_plain[r];
    rot_fwht<R>(q_whole, lane);
    if constexpr (FlagRotK) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float hv[1] = {q_plain[r]};
            rot_fwht<1>(hv, lane);
            q_h32[r] = hv[0];
        }
    }
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + kvh;
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(R * 16);
        const std::uint8_t* kscale = kscales_base + head_index * std::size_t(R * 2);
        bool whole_flag = false;
        if constexpr (FlagRotK) whole_flag = (kscale[2 * R - 1] & 0x80u) != 0;
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float kv = nvfp4_kv_value(kdata, kscale, r, lane);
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
        for (int r = 0; r < R; ++r) vv[r] = nvfp4_kv_value(vdata, vscale, r, lane);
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
    rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

template <int R, int Bits>
__device__ __forceinline__ constexpr int rot_data_head_bytes() {
    return R * (Bits * 4);
}

template <int R, int Bits>
__device__ __forceinline__ std::size_t rot_data_bytes(int rows, int kv_heads) {
    return (std::size_t(rows) * std::size_t(kv_heads) *
                std::size_t(rot_data_head_bytes<R, Bits>()) +
            3u) &
           ~std::size_t(3u);
}

template <int R, int Bits>
__device__ __forceinline__ void rot_store_head(std::uint8_t* cache, std::size_t head_index,
                                               std::size_t data_bytes, float (&v)[R],
                                               int lane) {
    std::uint8_t* data = cache + head_index * std::size_t(rot_data_head_bytes<R, Bits>());
    std::uint8_t* scale_bytes = cache + data_bytes;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float amax = fabsf(v[r]);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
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
                reinterpret_cast<std::uint16_t*>(scale_bytes)[head_index * R + r] =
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
__device__ __forceinline__ float rot_load_value(const std::uint8_t* data,
                                                const std::uint8_t* scales, int r, int lane) {
    if constexpr (Bits == 2) {
        const std::uint8_t byte = data[r * 8 + (lane >> 2)];
        const int code = (byte >> ((lane & 3) * 2)) & 3;
        const float sc =
            bf16_to_f32(reinterpret_cast<const std::uint16_t*>(scales)[r]);
        return (static_cast<float>(code) - 1.5f) * sc;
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
__launch_bounds__(256) __global__ void kv_store_rot_kernel(
    std::uint8_t* __restrict__ k_cache, std::uint8_t* __restrict__ v_cache,
    const float* __restrict__ k, const float* __restrict__ v, int tokens, int pos0,
    int kv_heads, int max_context, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * kv_heads;
    if (warp_global >= total) return;
    const int t = warp_global / kv_heads;
    const int h = warp_global - t * kv_heads;
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const std::size_t k_data_bytes = rot_data_bytes<R, KBits>(rows, kv_heads);
    const std::size_t v_data_bytes = rot_data_bytes<R, VBits>(rows, kv_heads);
    const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + h;
    const std::uint64_t src = (std::uint64_t(t) * kv_heads + h) * std::size_t(R * 32);
    float kr[R];
    float vr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        kr[r] = k[src + std::size_t(d)];
        vr[r] = v[src + std::size_t(d)];
    }
    rot_fwht<R>(kr, lane);
    rot_fwht<R>(vr, lane);
    rot_store_head<R, KBits>(k_cache, head_index, k_data_bytes, kr, lane);
    rot_store_head<R, VBits>(v_cache, head_index, v_data_bytes, vr, lane);
}

template <int R, int KBits, int VBits>
__launch_bounds__(128) __global__ void attention_gqa_rot_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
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
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::size_t k_data_bytes = rot_data_bytes<R, KBits>(rows, kv_heads);
    const std::size_t v_data_bytes = rot_data_bytes<R, VBits>(rows, kv_heads);
    const auto* kscales_base = k_cache + k_data_bytes;
    const auto* vscales_base = v_cache + v_data_bytes;
    constexpr int k_data_head = rot_data_head_bytes<R, KBits>();
    constexpr int v_data_head = rot_data_head_bytes<R, VBits>();
    constexpr int k_scale_head = (KBits == 4 || KBits == 2) ? R * 2 : R * 4;
    constexpr int v_scale_head = (VBits == 4 || VBits == 2) ? R * 2 : R * 4;

    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    rot_fwht<R>(qreg, lane);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + kvh;
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(k_data_head);
        const std::uint8_t* kscale = kscales_base + head_index * std::size_t(k_scale_head);
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r)
            dot = fmaf(qreg[r], rot_load_value<KBits>(kdata, kscale, r, lane), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        const std::uint8_t* vdata = v_cache + head_index * std::size_t(v_data_head);
        const std::uint8_t* vscale = vscales_base + head_index * std::size_t(v_scale_head);
        float vv[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            vv[r] = rot_load_value<VBits>(vdata, vscale, r, lane);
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
    rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

// Multi-CTA split-KV decode: the causal span of each (token, q_head) pair is partitioned
// into `chunks` contiguous ranges, each CTA accumulating one range's online-softmax state
// (per warp). attention_gqa_rot_split_finalize_kernel merges the states. Used when a long
// span would otherwise leave the GPU idle with one CTA per (token, head).
template <int R, int KBits, int VBits>
__launch_bounds__(128) __global__ void attention_gqa_rot_split_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int chunks, int cache_rows, float* __restrict__ state_m,
    float* __restrict__ state_l, float* __restrict__ state_acc, float score_scale, int window,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxWarps = 4;
    const int block = int(blockIdx.x);
    const int pair = block / chunks;
    const int chunk = block - pair * chunks;
    const int t = pair / q_heads;
    const int qh = pair - t * q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::size_t k_data_bytes = rot_data_bytes<R, KBits>(rows, kv_heads);
    const std::size_t v_data_bytes = rot_data_bytes<R, VBits>(rows, kv_heads);
    const auto* kscales_base = k_cache + k_data_bytes;
    const auto* vscales_base = v_cache + v_data_bytes;
    constexpr int k_data_head = rot_data_head_bytes<R, KBits>();
    constexpr int v_data_head = rot_data_head_bytes<R, VBits>();
    constexpr int k_scale_head = (KBits == 4 || KBits == 2) ? R * 2 : R * 4;
    constexpr int v_scale_head = (VBits == 4 || VBits == 2) ? R * 2 : R * 4;

    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    rot_fwht<R>(qreg, lane);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int span = qpos - s_begin + 1;
    const int per = ((span + chunks - 1) / chunks + 3) & ~3;
    const int lo = s_begin + chunk * per;
    const int hi = min(qpos + 1, lo + per);
    for (int s = lo + warp; s < hi; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + kvh;
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(k_data_head);
        const std::uint8_t* kscale = kscales_base + head_index * std::size_t(k_scale_head);
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r)
            dot = fmaf(qreg[r], rot_load_value<KBits>(kdata, kscale, r, lane), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        const std::uint8_t* vdata = v_cache + head_index * std::size_t(v_data_head);
        const std::uint8_t* vscale = vscales_base + head_index * std::size_t(v_scale_head);
        float vv[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            vv[r] = rot_load_value<VBits>(vdata, vscale, r, lane);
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
    const std::size_t sidx = (std::uint64_t(pair) * chunks + chunk) * 4 + warp;
    if (lane == 0) {
        state_m[sidx] = m;
        state_l[sidx] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) state_acc[sidx * kD + lane + 32 * r] = acc[r];
}

template <int R, bool Rotate>
__launch_bounds__(32) __global__ void attention_gqa_rot_split_finalize_kernel(
    const float* __restrict__ state_m, const float* __restrict__ state_l,
    const float* __restrict__ state_acc, int tokens, int q_heads, int groups,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int lane = int(threadIdx.x) & 31;
    constexpr int kD = R * 32;
    const std::size_t base = (std::uint64_t(t) * q_heads + qh) * groups;
    float gm = -INFINITY;
    for (int g = 0; g < groups; ++g) gm = fmaxf(gm, state_m[base + g]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const float mg = state_m[base + g];
        const float scale = (mg == -INFINITY) ? 0.0f : expf(mg - gm);
        gl += state_l[base + g] * scale;
        const float* aw = state_acc + (base + g) * kD;
#pragma unroll
        for (int r = 0; r < R; ++r) gout[r] += scale * aw[lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    if constexpr (Rotate) rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

// Host-streamed ROT KV attention: accumulate one history chunk [chunk_pos0, chunk_pos0 +
// chunk_rows) held in a staging cache of `stage_rows` rows into per-(token, q_head, warp)
// online-softmax state, then finalize all chunks into the output. Used by the host-backed KV
// path: history rows live in host RAM and are copied into the staging cache chunk by chunk.
// Chunk boundaries on multiples of 4 preserve the flat kernel's row-to-warp assignment.
template <int R, int KBits, int VBits>
__launch_bounds__(128) __global__ void attention_gqa_rot_stream_chunk_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_stage,
    const std::uint8_t* __restrict__ v_stage, int stage_rows, int tokens, int q_pos0,
    int chunk_pos0, int chunk_rows, int q_heads, int kv_heads, float score_scale,
    float* __restrict__ state_m, float* __restrict__ state_l,
    float* __restrict__ state_acc, int reset, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = q_pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    constexpr int k_data_head = rot_data_head_bytes<R, KBits>();
    constexpr int v_data_head = rot_data_head_bytes<R, VBits>();
    constexpr int k_scale_head = (KBits == 4 || KBits == 2) ? R * 2 : R * 4;
    constexpr int v_scale_head = (VBits == 4 || VBits == 2) ? R * 2 : R * 4;
    constexpr bool kKivi = (KBits == 130 && (VBits == 131 || VBits == 132));

    // KIVI staging is a mini ring of stage_rows rows: the FP32 window keeps its
    // position-indexed ring (32 rows, copied whole per chunk), the chunk's packed rows sit
    // at local index pos - chunk_pos0, and chunk_pos0 is 32-aligned so groups never straddle.
    const int pos_total = q_pos0 + tokens;
    const std::size_t elems = std::size_t(kv_heads) * kD;
    std::size_t k_pack_off = 0, k_sc_off = 0, v_sc_off = 0;
    if constexpr (kKivi) {
        k_pack_off = kivi::align256(kivi::win_bytes(kv_heads, kD));
        k_sc_off = kivi::align256(k_pack_off + kivi::pack_bytes(stage_rows, kv_heads, kD));
        v_sc_off = kivi::align256(
            k_pack_off + (VBits == 132 ? kivi::v1_pack_bytes(stage_rows, kv_heads, kD)
                                      : kivi::pack_bytes(stage_rows, kv_heads, kD)));
    }
    const float* k_win = reinterpret_cast<const float*>(k_stage);
    const float* v_win = reinterpret_cast<const float*>(v_stage);
    const std::uint8_t* k_pack = k_stage + k_pack_off;
    const std::uint8_t* v_pack = v_stage + k_pack_off;
    const float* k_sc = reinterpret_cast<const float*>(k_stage + k_sc_off);
    const float* v_sc = reinterpret_cast<const float*>(v_stage + v_sc_off);

    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    if constexpr (!kKivi) rot_fwht<R>(qreg, lane);

    const std::size_t sidx = (std::uint64_t(t) * q_heads + qh) * 4 + warp;
    const std::size_t abase = sidx * kD;
    float m;
    float l;
    float acc[R];
    if (reset) {
        m = -INFINITY;
        l = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    } else {
        m = state_m[sidx];
        l = state_l[sidx];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = state_acc[abase + lane + 32 * r];
    }
    for (int r = warp; r < chunk_rows; r += 4) {
        const int spos = chunk_pos0 + r;
        if (spos > qpos) break;
        const std::size_t head_index = std::size_t(r) * std::size_t(kv_heads) + kvh;
        float dot = 0.0f;
        if constexpr (kKivi) {
            if ((spos + kivi::kWindow) > pos_total) {
                const float* kw = k_win + std::size_t(spos % kivi::kWindow) * elems +
                                  std::size_t(kvh) * kD;
#pragma unroll
                for (int rr = 0; rr < R; ++rr) dot = fmaf(qreg[rr], kw[lane + 32 * rr], dot);
            } else {
                const int lrow = spos % stage_rows;
                const int kgroup = lrow / kivi::kGroup;
                const std::uint8_t* kbytes =
                    k_pack + std::size_t(lrow) * kv_heads * (kD / 4) +
                    std::size_t(kvh) * (kD / 4);
                const float* kscale2 =
                    k_sc + (std::size_t(kgroup) * kv_heads + kvh) * kD * 2;
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    const int d = lane + 32 * rr;
                    const unsigned code = (kbytes[d >> 2] >> (2 * (d & 3))) & 3u;
                    dot = fmaf(qreg[rr], float(code) * kscale2[d * 2] + kscale2[d * 2 + 1],
                               dot);
                }
            }
        } else {
            const std::uint8_t* kdata = k_stage + head_index * std::size_t(k_data_head);
            const std::uint8_t* kscale =
                k_stage + rot_data_bytes<R, KBits>(stage_rows, kv_heads) +
                head_index * std::size_t(k_scale_head);
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
                dot = fmaf(qreg[rr], rot_load_value<KBits>(kdata, kscale, rr, lane), dot);
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        float vv[R];
        if constexpr (kKivi) {
            if ((spos + kivi::kWindow) > pos_total) {
                const float* vw = v_win + std::size_t(spos % kivi::kWindow) * elems +
                                  std::size_t(kvh) * kD;
#pragma unroll
                for (int rr = 0; rr < R; ++rr) vv[rr] = vw[lane + 32 * rr];
            } else {
                const int lrow = spos % stage_rows;
                const float* vscale2 =
                    v_sc + (std::size_t(lrow) * kv_heads + kvh) * (kD / 32) * 2;
                if constexpr (VBits == 132) {
                    const unsigned* vwords = reinterpret_cast<const unsigned*>(
                        v_pack + (std::size_t(lrow) * kv_heads + kvh) * (kD / 8));
#pragma unroll
                    for (int rr = 0; rr < R; ++rr)
                        vv[rr] = float((vwords[rr] >> lane) & 1u) * vscale2[rr * 2] +
                                 vscale2[rr * 2 + 1];
                } else {
                    const std::uint8_t* vbytes =
                        v_pack + std::size_t(lrow) * kv_heads * (kD / 4) + kvh * (kD / 4);
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        const int d = lane + 32 * rr;
                        const unsigned code = (vbytes[d >> 2] >> (2 * (d & 3))) & 3u;
                        vv[rr] = float(code) * vscale2[rr * 2] + vscale2[rr * 2 + 1];
                    }
                }
            }
        } else {
            const std::uint8_t* vdata = v_stage + head_index * std::size_t(v_data_head);
            const std::uint8_t* vscale =
                v_stage + rot_data_bytes<R, VBits>(stage_rows, kv_heads) +
                head_index * std::size_t(v_scale_head);
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
                vv[rr] = rot_load_value<VBits>(vdata, vscale, rr, lane);
        }
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int rr = 0; rr < R; ++rr) acc[rr] = acc[rr] * alpha + vv[rr];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int rr = 0; rr < R; ++rr) acc[rr] = fmaf(w, vv[rr], acc[rr]);
        }
    }
    if (lane == 0) {
        state_m[sidx] = m;
        state_l[sidx] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) state_acc[abase + lane + 32 * r] = acc[r];
}

template <int R>
__launch_bounds__(32) __global__ void attention_gqa_rot_stream_finalize_kernel(
    const float* __restrict__ state_m, const float* __restrict__ state_l,
    const float* __restrict__ state_acc, int tokens, int q_heads, float* __restrict__ out,
    bool rotate, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int lane = int(threadIdx.x) & 31;
    constexpr int kD = R * 32;
    const std::size_t base = (std::uint64_t(t) * q_heads + qh) * 4;
    float gm = -INFINITY;
    for (int w = 0; w < 4; ++w) gm = fmaxf(gm, state_m[base + w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < 4; ++w) {
        const float mw = state_m[base + w];
        const float scale = (mw == -INFINITY) ? 0.0f : expf(mw - gm);
        gl += state_l[base + w] * scale;
        const float* aw = state_acc + (base + w) * kD;
#pragma unroll
        for (int r = 0; r < R; ++r) gout[r] += scale * aw[lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    if (rotate) rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

// BF16 host-staged GQA attention: identical per-warp online-softmax accumulation to
// attention_gqa_kernel over a chunk of BF16 K/V rows staged in a device buffer, so a
// host-backed BF16 cache reproduces the flat cache output in bounded VRAM.
template <int R>
__launch_bounds__(128) __global__ void attention_gqa_bf16_stream_chunk_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_stage,
    const std::uint16_t* __restrict__ v_stage, int tokens, int q_pos0, int chunk_pos0,
    int chunk_rows, int q_heads, int kv_heads, float score_scale,
    float* __restrict__ state_m, float* __restrict__ state_l,
    float* __restrict__ state_acc, int reset, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = q_pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    const std::size_t sidx = (std::uint64_t(t) * q_heads + qh) * 4 + warp;
    const std::size_t abase = sidx * kD;
    float m;
    float l;
    float acc[R];
    if (reset) {
        m = -INFINITY;
        l = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    } else {
        m = state_m[sidx];
        l = state_l[sidx];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = state_acc[abase + lane + 32 * r];
    }
    for (int r = warp; r < chunk_rows; r += 4) {
        const int spos = chunk_pos0 + r;
        if (spos > qpos) break;
        const std::size_t row = (std::size_t(r) * std::size_t(kv_heads) + std::size_t(kvh)) *
                                std::size_t(kD);
        const std::uint16_t* krow = k_stage + row;
        const std::uint16_t* vrow = v_stage + row;
        float dot = 0.0f;
#pragma unroll
        for (int rr = 0; rr < R; ++rr)
            dot = fmaf(qreg[rr], bf16_to_f32(krow[lane + 32 * rr]), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
                acc[rr] = acc[rr] * alpha + bf16_to_f32(vrow[lane + 32 * rr]);
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
                acc[rr] = fmaf(w, bf16_to_f32(vrow[lane + 32 * rr]), acc[rr]);
        }
    }
    if (lane == 0) {
        state_m[sidx] = m;
        state_l[sidx] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) state_acc[abase + lane + 32 * r] = acc[r];
}

template <int R>
__launch_bounds__(32) __global__ void attention_gqa_bf16_stream_finalize_kernel(
    const float* __restrict__ state_m, const float* __restrict__ state_l,
    const float* __restrict__ state_acc, int tokens, int q_heads, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int t = block / q_heads;
    const int qh = block % q_heads;
    if (t >= tokens) return;
    const int lane = int(threadIdx.x) & 31;
    constexpr int kD = R * 32;
    const std::size_t base = (std::uint64_t(t) * q_heads + qh) * 4;
    float gm = -INFINITY;
    for (int w = 0; w < 4; ++w) gm = fmaxf(gm, state_m[base + w]);
    float gl = 0.0f;
    float gout[R];
#pragma unroll
    for (int r = 0; r < R; ++r) gout[r] = 0.0f;
    for (int w = 0; w < 4; ++w) {
        const float mw = state_m[base + w];
        const float scale = (mw == -INFINITY) ? 0.0f : expf(mw - gm);
        gl += state_l[base + w] * scale;
        const float* aw = state_acc + (base + w) * kD;
#pragma unroll
        for (int r = 0; r < R; ++r) gout[r] += scale * aw[lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

// 4 KiB paged BF16 KV cache (shared page pool): each page holds `tpp` tokens, each token
// occupying [K row (kv_heads*head_dim bf16)][V row] contiguously.
__launch_bounds__(256) __global__ void kv_store_paged_kernel(
    const std::uint64_t* __restrict__ page_table, const float* __restrict__ k,
    const float* __restrict__ v, int tokens, int pos0, int kv_heads, int head_dim, int tpp,
    int max_context, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * kv_heads * head_dim;
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int d = int(i % head_dim);
    const int h = int((i / head_dim) % kv_heads);
    const int t = int(i / (std::int64_t(kv_heads) * head_dim));
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int page = pos / tpp;
    const int slot = pos - page * tpp;
    // Segment table: one pointer per 16-page (64 KiB) slab; page offset inside the slab.
    const std::uint64_t seg = page_table[page >> 4];
    if (seg == 0) return;
    const std::uint64_t base = seg + std::uint64_t(page & 15) * 4096ull;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim) * 2;
    const std::size_t slot_off = static_cast<std::size_t>(slot) * 2 * row_bytes;
    auto* kdst = reinterpret_cast<std::uint16_t*>(
        static_cast<std::uint8_t*>(reinterpret_cast<void*>(base)) + slot_off);
    auto* vdst = reinterpret_cast<std::uint16_t*>(
        static_cast<std::uint8_t*>(reinterpret_cast<void*>(base)) + slot_off + row_bytes);
    const std::uint64_t src = (std::uint64_t(t) * kv_heads + h) * head_dim + d;
    const std::uint64_t dst = std::uint64_t(h) * head_dim + d;
    kdst[dst] = f32_to_bf16_rne(k[src]);
    vdst[dst] = f32_to_bf16_rne(v[src]);
}

__launch_bounds__(128) __global__ void attention_gqa_paged_kernel(
    const float* __restrict__ q, const std::uint64_t* __restrict__ page_table, int tokens,
    int pos0, int q_heads, int kv_heads, int head_dim, int tpp, float* __restrict__ out,
    float score_scale, int window, TraceSlot* __restrict__ trace_slot,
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
    float qreg[kMaxD / 32];
    const int dr = head_dim / 32;
    for (int r = 0; r < dr; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim) * 2;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int page = s / tpp;
        const int slot = s - page * tpp;
        const std::uint64_t seg = page_table[page >> 4];
        const std::uint64_t base = seg + std::uint64_t(page & 15) * 4096ull;
        const std::size_t slot_off = static_cast<std::size_t>(slot) * 2 * row_bytes;
        const auto* kbase = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(reinterpret_cast<const void*>(base)) +
            slot_off) +
            std::size_t(kvh) * head_dim;
        const auto* vbase = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(reinterpret_cast<const void*>(base)) +
            slot_off + row_bytes) +
            std::size_t(kvh) * head_dim;
        float dot = 0.0f;
        for (int r = 0; r < dr; ++r)
            dot = fmaf(qreg[r], bf16_to_f32(kbase[lane + 32 * r]), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < dr; ++r)
                acc[r] = acc[r] * alpha + bf16_to_f32(vbase[lane + 32 * r]);
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < dr; ++r)
                acc[r] = fmaf(w, bf16_to_f32(vbase[lane + 32 * r]), acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < dr; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[kMaxD / 32];
    for (int r = 0; r < dr; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
        for (int r = 0; r < dr; ++r) gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
    for (int r = 0; r < dr; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

// ---------------------------------------------------------------------------
// SAW-INT4: block-diagonal Hadamard rotation (block size 128) + token-wise
// per-(token, kv_head) asymmetric unsigned 4-bit quantization with one FP32 scale and zero per
// head. Layout per buffer: codes [rows][kv_heads][R*16 bytes] (same nibble layout as ROT4),
// tail [rows][kv_heads][2 FP32: scale, zero] at align4(data). head_dim 128/256/512.
// ---------------------------------------------------------------------------
template <int R>
__device__ __forceinline__ void saw_rotate(float (&v)[R], int lane) {
#pragma unroll
    for (int base = 0; base < R; base += 4) {
        float sub[4] = {v[base], v[base + 1], v[base + 2], v[base + 3]};
        rot_fwht<4>(sub, lane);
        v[base] = sub[0];
        v[base + 1] = sub[1];
        v[base + 2] = sub[2];
        v[base + 3] = sub[3];
    }
}

__device__ __forceinline__ std::size_t saw_data_bytes(int rows, int kv_heads, int r_count) {
    return (std::size_t(rows) * std::size_t(kv_heads) * std::size_t(r_count) * 16u + 3u) &
           ~std::size_t(3u);
}

template <int R>
__device__ __forceinline__ void saw_quantize_store(std::uint8_t* cache, std::size_t head_index,
                                                   std::size_t data_bytes, float (&v)[R],
                                                   int lane) {
    float minv = INFINITY;
    float maxv = -INFINITY;
#pragma unroll
    for (int r = 0; r < R; ++r) {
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
    std::uint8_t* data = cache + head_index * std::size_t(R * 16);
    auto* tail = reinterpret_cast<float*>(cache + data_bytes) + head_index * 2u;
#pragma unroll
    for (int r = 0; r < R; ++r) {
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

__device__ __forceinline__ float saw_decode(const std::uint8_t* data, int r, int lane,
                                            float scale, float zero) {
    const std::uint8_t byte = data[r * 16 + (lane >> 1)];
    const unsigned nib = (lane & 1) ? (unsigned(byte) >> 4) : (unsigned(byte) & 0xFu);
    return fmaf(float(nib), scale, zero);
}

template <int R>
__launch_bounds__(256) __global__ void kv_store_saw_kernel(
    std::uint8_t* __restrict__ k_cache, std::uint8_t* __restrict__ v_cache,
    const float* __restrict__ k, const float* __restrict__ v, int tokens, int pos0,
    int kv_heads, int max_context, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * kv_heads;
    if (warp_global >= total) return;
    const int t = warp_global / kv_heads;
    const int h = warp_global - t * kv_heads;
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const std::size_t data_bytes = saw_data_bytes(rows, kv_heads, R);
    const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + h;
    const std::uint64_t src = (std::uint64_t(t) * kv_heads + h) * std::size_t(R * 32);
    float kr[R];
    float vr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        kr[r] = k[src + std::size_t(d)];
        vr[r] = v[src + std::size_t(d)];
    }
    saw_rotate<R>(kr, lane);
    saw_rotate<R>(vr, lane);
    saw_quantize_store<R>(k_cache, head_index, data_bytes, kr, lane);
    saw_quantize_store<R>(v_cache, head_index, data_bytes, vr, lane);
}

template <int R>
__launch_bounds__(128) __global__ void attention_gqa_saw_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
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
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::size_t data_bytes = saw_data_bytes(rows, kv_heads, R);
    const auto* ktails_base = reinterpret_cast<const float*>(k_cache + data_bytes);
    const auto* vtails_base = reinterpret_cast<const float*>(v_cache + data_bytes);
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    saw_rotate<R>(qreg, lane);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + kvh;
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(R * 16);
        const float* ktail = ktails_base + head_index * 2u;
        const float ks = ktail[0];
        const float kz = ktail[1];
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r)
            dot = fmaf(qreg[r], saw_decode(kdata, r, lane, ks, kz), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        const std::uint8_t* vdata = v_cache + head_index * std::size_t(R * 16);
        const float* vtail = vtails_base + head_index * 2u;
        const float vs = vtail[0];
        const float vz = vtail[1];
        float vv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vv[r] = saw_decode(vdata, r, lane, vs, vz);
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
    saw_rotate<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

// ---------------------------------------------------------------------------
// TurboQuant QJL residual correction on K (opt-in): base K is fixed-H_D NVFP4; residual
// r = k_rot - dequant(nvfp4) is sketched with orthonormal S = H_D * diag(sign_hash(d, kv_head)):
// sign(S r) as R uint32 lane masks (one 32-value piece per word) + ||r|| FP32. Query computes
// S q_rot once per head; estimator is
//   <q_rot,k_rot> ~= <q_rot,k_mse> + sqrt(pi/(2D)) ||r|| <S q_rot, sign(S r)>.
// Layout after NVFP4 data+scales: signs [rows][kv_heads][R uint32], norms [rows][kv_heads] f32.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float qjl_sign(int d, int h) {
    unsigned x = (static_cast<unsigned>(d) + 1u) * 0x9E3779B1u ^
                 (static_cast<unsigned>(h) + 1u) * 0x85EBCA6Bu;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return (x & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ std::size_t qjl_signs_off(int rows, int kv_heads, int r_count) {
    const std::size_t scales = std::size_t(rows) * std::size_t(kv_heads) *
                               std::size_t(r_count) * 2u;
    return (nvfp4_data_bytes(rows, kv_heads, r_count) + scales + 3u) & ~std::size_t(3u);
}

__device__ __forceinline__ std::size_t qjl_norms_off(int rows, int kv_heads, int r_count) {
    const std::size_t signs = std::size_t(rows) * std::size_t(kv_heads) *
                              std::size_t(r_count) * 4u;
    return (qjl_signs_off(rows, kv_heads, r_count) + signs + 3u) & ~std::size_t(3u);
}

template <int R>
__device__ __forceinline__ void nvfp4_qjl_store_k(std::uint8_t* cache, std::size_t head_index,
                                                  int kv_heads, int rows, int h, float (&v)[R],
                                                  int lane) {
    const std::size_t data_bytes = nvfp4_data_bytes(rows, kv_heads, R);
    const std::size_t signs_off = qjl_signs_off(rows, kv_heads, R);
    const std::size_t norms_off = qjl_norms_off(rows, kv_heads, R);
    std::uint8_t* data = cache + head_index * std::size_t(R * 16);
    std::uint8_t* scales = cache + data_bytes + head_index * std::size_t(R * 2);
    float residual[R];
    float norm2 = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float amax = nvfp4_group16_amax(v[r]);
        unsigned sc_code = 0;
        const float sc = nvfp4_scale_from_absmax(amax, sc_code);
        unsigned code = 0;
        if (sc_code != 0u) code = nvfp4_e2m1_encode(v[r] / sc);
        const unsigned peer = __shfl_xor(code, 1);
        if ((lane & 1) == 0)
            data[r * 16 + (lane >> 1)] =
                static_cast<std::uint8_t>((code & 0xF) | ((peer & 0xF) << 4));
        if ((lane & 15) == 0) scales[2 * r + (lane >> 4)] = static_cast<std::uint8_t>(sc_code);
        float dq = 0.0f;
        if (sc_code != 0u) dq = nvfp4_e2m1(code) * sc;
        residual[r] = v[r] - dq;
        norm2 = fmaf(residual[r], residual[r], norm2);
    }
    const float norm = sqrtf(warp_sum_32(norm2));
#pragma unroll
    for (int r = 0; r < R; ++r) residual[r] *= qjl_sign(lane + 32 * r, h);
    rot_fwht<R>(residual, lane);
    auto* sign_words =
        reinterpret_cast<std::uint32_t*>(cache + signs_off) + head_index * std::size_t(R);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const unsigned bit = (residual[r] >= 0.0f) ? 1u : 0u;
        unsigned mask = 0;
        for (int src = 0; src < 32; ++src)
            mask |= (__shfl(bit, src, 32) ? (1u << src) : 0u);
        if (lane == 0) sign_words[r] = mask;
    }
    if (lane == 0) reinterpret_cast<float*>(cache + norms_off)[head_index] = norm;
}

template <int R>
__launch_bounds__(256) __global__ void kv_store_nvfp4_qjl_kernel(
    std::uint8_t* __restrict__ k_cache, std::uint8_t* __restrict__ v_cache,
    const float* __restrict__ k, const float* __restrict__ v, int tokens, int pos0,
    int kv_heads, int max_context, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * kv_heads;
    if (warp_global >= total) return;
    const int t = warp_global / kv_heads;
    const int h = warp_global - t * kv_heads;
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const std::size_t k_data_bytes = nvfp4_data_bytes(rows, kv_heads, R);
    const std::size_t v_data_bytes = nvfp4_data_bytes(rows, kv_heads, R);
    const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + h;
    const std::uint64_t src = (std::uint64_t(t) * kv_heads + h) * std::size_t(R * 32);
    float kr[R];
    float vr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        kr[r] = k[src + std::size_t(d)];
        vr[r] = v[src + std::size_t(d)];
    }
    rot_fwht<R>(kr, lane);
    nvfp4_qjl_store_k<R>(k_cache, head_index, kv_heads, rows, h, kr, lane);
    rot_fwht<R>(vr, lane);
    nvfp4_store_fixed<R>(v_cache, head_index, v_data_bytes, vr, lane);
}

template <int R>
__launch_bounds__(128) __global__ void attention_gqa_nvfp4_qjl_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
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
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const std::size_t data_bytes = nvfp4_data_bytes(rows, kv_heads, R);
    const std::size_t signs_off = qjl_signs_off(rows, kv_heads, R);
    const std::size_t norms_off = qjl_norms_off(rows, kv_heads, R);
    const std::uint8_t* kscales_base = k_cache + data_bytes;
    const std::uint8_t* vscales_base = v_cache + data_bytes;
    const auto* ksigns_base = reinterpret_cast<const std::uint32_t*>(k_cache + signs_off);
    const auto* knorms_base = reinterpret_cast<const float*>(k_cache + norms_off);
    float q_whole[R];
    float q_sq[R];
#pragma unroll
    for (int r = 0; r < R; ++r) q_whole[r] = qvec[lane + 32 * r];
    rot_fwht<R>(q_whole, lane);
#pragma unroll
    for (int r = 0; r < R; ++r) q_sq[r] = q_whole[r] * qjl_sign(lane + 32 * r, kvh);
    rot_fwht<R>(q_sq, lane);
    const float qjl_factor = 1.2533141373155f * rsqrtf(float(32 * R));
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
        const std::size_t head_index = std::size_t(row) * std::size_t(kv_heads) + kvh;
        const std::uint8_t* kdata = k_cache + head_index * std::size_t(R * 16);
        const std::uint8_t* kscale = kscales_base + head_index * std::size_t(R * 2);
        const std::uint32_t* sign_words = ksigns_base + head_index * std::size_t(R);
        float base_dot = 0.0f;
        float corr_dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            base_dot = fmaf(q_whole[r], nvfp4_kv_value(kdata, kscale, r, lane), base_dot);
            const float sgn = ((sign_words[r] >> lane) & 1u) ? 1.0f : -1.0f;
            corr_dot = fmaf(q_sq[r], sgn, corr_dot);
        }
        base_dot = warp_sum_32(base_dot);
        corr_dot = warp_sum_32(corr_dot);
        const float norm = knorms_base[head_index];
        const float dot = base_dot + qjl_factor * norm * corr_dot;
        const float scaled = dot * score_scale;
        const std::uint8_t* vdata = v_cache + head_index * std::size_t(R * 16);
        const std::uint8_t* vscale = vscales_base + head_index * std::size_t(R * 2);
        float vv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vv[r] = nvfp4_kv_value(vdata, vscale, r, lane);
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
    rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

// ---------------------------------------------------------------------------
// KVLinC 2-bit KV cache (bits 128/128): raw keys quantized channel-wise (groups of 128
// tokens per channel, asymmetric 2-bit with FP16 scale/zero), values Hadamard-rotated then
// quantized token-wise (groups of 128 channels per (token, kv_head), asymmetric 2-bit with
// FP16 scale/zero). The current incomplete 128-token group lives in an FP16 residual tail
// (K plain, V rotated) and is converted to quantized storage when the group completes; the
// tail is the most-recent full-precision group (KIVI/KVLinC residual behavior).
// Layout per buffer (rows = flat max_context):
//   data  [rows][kv_heads][2*R uint32]       (2-bit codes, 16 values/word)
//   scales at align4(data)                   (K: [ng][kv_heads][D] half pairs;
//                                             V: [rows][kv_heads][D/128] half pairs)
//   tail  at align4(scales_off + max(K,V scale bytes)) = FP16 [128][kv_heads][D]
// Both K and V buffers use the same allocation size (max of the K/V scale sections).
// ---------------------------------------------------------------------------
constexpr int kKvLinCTokenGroup = 128;

__device__ __forceinline__ std::size_t kvlinc_data_bytes(int rows, int h, int d) {
    return std::size_t(rows) * std::size_t(h) * std::size_t(d / 4);
}

__device__ __forceinline__ std::size_t kvlinc_k_scale_bytes(int rows, int h, int d) {
    const int ng = (rows + kKvLinCTokenGroup - 1) / kKvLinCTokenGroup;
    return std::size_t(ng) * std::size_t(h) * std::size_t(d) * 4u;
}

__device__ __forceinline__ std::size_t kvlinc_v_scale_bytes(int rows, int h, int d) {
    return std::size_t(rows) * std::size_t(h) * std::size_t(d / 128) * 4u;
}

__device__ __forceinline__ std::size_t kvlinc_scales_off(int rows, int h, int d) {
    return (kvlinc_data_bytes(rows, h, d) + 3u) & ~std::size_t(3u);
}

__device__ __forceinline__ std::size_t kvlinc_tail_off(int rows, int h, int d) {
    const std::size_t ks = kvlinc_k_scale_bytes(rows, h, d);
    const std::size_t vs = kvlinc_v_scale_bytes(rows, h, d);
    const std::size_t sm = ks > vs ? ks : vs;
    return (kvlinc_scales_off(rows, h, d) + sm + 3u) & ~std::size_t(3u);
}

__device__ __forceinline__ std::size_t kvlinc_total_bytes(int rows, int h, int d) {
    return kvlinc_tail_off(rows, h, d) +
           std::size_t(kKvLinCTokenGroup) * std::size_t(h) * std::size_t(d) * 2u;
}

__device__ __forceinline__ void kvlinc_pack_word(std::uint32_t* dst, int base_index, int r,
                                                 int lane, int q) {
    std::uint32_t part = (static_cast<std::uint32_t>(q) & 3u) << (2 * (lane & 15));
    part |= __shfl_xor(part, 8, 32);
    part |= __shfl_xor(part, 4, 32);
    part |= __shfl_xor(part, 2, 32);
    part |= __shfl_xor(part, 1, 32);
    if (lane == 0) dst[base_index + 2 * r] = part;
    if (lane == 16) dst[base_index + 2 * r + 1] = part;
}

template <int R>
__launch_bounds__(256) __global__ void kv_store_kvlinc_kernel(
    std::uint8_t* __restrict__ k_cache, std::uint8_t* __restrict__ v_cache,
    const float* __restrict__ k, const float* __restrict__ v, int tokens, int pos0,
    int kv_heads, int rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int H = kv_heads;
    constexpr int D = 32 * R;
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = tokens * H;
    if (warp_global >= total) return;
    const int t = warp_global / H;
    const int h = warp_global - t * H;
    const int pos = pos0 + t;
    if (pos < 0 || pos >= rows) return;
    const std::size_t tail_off = kvlinc_tail_off(rows, H, D);
    auto* ktail = reinterpret_cast<std::uint16_t*>(k_cache + tail_off);
    auto* vtail = reinterpret_cast<std::uint16_t*>(v_cache + tail_off);
    const std::uint64_t src = (std::uint64_t(t) * H + h) * D;
    float kv[R];
    float vv[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        kv[r] = k[src + std::size_t(d)];
        vv[r] = v[src + std::size_t(d)];
    }
    rot_fwht<R>(vv, lane);
    const int slot = pos % kKvLinCTokenGroup;
    const std::uint64_t dst = (std::uint64_t(slot) * H + h) * D;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        ktail[dst + std::size_t(d)] = f32_to_fp16_rne(kv[r]);
        vtail[dst + std::size_t(d)] = f32_to_fp16_rne(vv[r]);
    }
}

template <int R, bool Qjl>
__launch_bounds__(256) __global__ void kv_finalize_kvlinc_k_kernel(
    std::uint8_t* __restrict__ k_cache, int group, int kv_heads, int rows,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int H = kv_heads;
    constexpr int D = 32 * R;
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (warp_global >= H) return;
    const int h = warp_global;
    const int words = 2 * R;
    auto* kdata = reinterpret_cast<std::uint32_t*>(k_cache);
    auto* kscales = reinterpret_cast<std::uint16_t*>(k_cache + kvlinc_scales_off(rows, H, D));
    const auto* ktail =
        reinterpret_cast<const std::uint16_t*>(k_cache + kvlinc_tail_off(rows, H, D));
    const int base_pos = group * kKvLinCTokenGroup;
    float sdec[R];
    float zdec[R];
    float inv[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        float lo = INFINITY;
        float hi = -INFINITY;
        for (int slot = 0; slot < kKvLinCTokenGroup; ++slot) {
            const float x =
                fp16_to_f32(ktail[(std::size_t(slot) * H + h) * D + std::size_t(d)]);
            lo = fminf(lo, x);
            hi = fmaxf(hi, x);
        }
        const float span = hi - lo;
        const float scale = span > 0.0f ? span * (1.0f / 3.0f) : 0.0f;
        const std::uint16_t s16 = f32_to_fp16_rne(scale);
        const std::uint16_t z16 = f32_to_fp16_rne(lo);
        const std::size_t sidx =
            ((std::size_t(group) * H + h) * D + std::size_t(d)) * 2u;
        kscales[sidx] = s16;
        kscales[sidx + 1] = z16;
        sdec[r] = fp16_to_f32(s16);
        zdec[r] = fp16_to_f32(z16);
        inv[r] = sdec[r] > 0.0f ? 1.0f / sdec[r] : 0.0f;
    }
    std::size_t sketch_off = 0;
    std::uint32_t* sign_out = nullptr;
    float* norm_out = nullptr;
    if constexpr (Qjl) {
        sketch_off = kvlinc_total_bytes(rows, H, D);
        sign_out = reinterpret_cast<std::uint32_t*>(k_cache + sketch_off);
        norm_out = reinterpret_cast<float*>(k_cache + sketch_off +
                                            std::size_t(rows) * H * R * 4u);
    }
    for (int slot = 0; slot < kKvLinCTokenGroup; ++slot) {
        const std::size_t head_index = std::size_t(base_pos + slot) * H + h;
        float x[R];
        float resid[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            x[r] = fp16_to_f32(ktail[(std::size_t(slot) * H + h) * D +
                                     std::size_t(32 * r + lane)]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int q = __float2int_rn((x[r] - zdec[r]) * inv[r]);
            q = max(0, min(3, q));
            kvlinc_pack_word(kdata, int(head_index * words), r, lane, q);
            resid[r] = x[r] - (float(q) * sdec[r] + zdec[r]);
        }
        if constexpr (Qjl) {
            float norm2 = 0.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) norm2 = fmaf(resid[r], resid[r], norm2);
            const float norm = sqrtf(warp_sum_32(norm2));
#pragma unroll
            for (int r = 0; r < R; ++r) resid[r] *= qjl_sign(32 * r + lane, h);
            rot_fwht<R>(resid, lane);
            std::uint32_t* sw = sign_out + head_index * R;
#pragma unroll
            for (int r = 0; r < R; ++r) {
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

template <int R>
__launch_bounds__(256) __global__ void kv_finalize_kvlinc_v_kernel(
    std::uint8_t* __restrict__ v_cache, int group, int kv_heads, int rows,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int H = kv_heads;
    constexpr int D = 32 * R;
    constexpr int kNCG = R / 4;
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int total = kKvLinCTokenGroup * H;
    if (warp_global >= total) return;
    const int slot = warp_global / H;
    const int h = warp_global - slot * H;
    const int pos = group * kKvLinCTokenGroup + slot;
    if (pos >= rows) return;
    const int words = 2 * R;
    auto* vdata = reinterpret_cast<std::uint32_t*>(v_cache);
    auto* vscales = reinterpret_cast<std::uint16_t*>(v_cache + kvlinc_scales_off(rows, H, D));
    const auto* vtail =
        reinterpret_cast<const std::uint16_t*>(v_cache + kvlinc_tail_off(rows, H, D));
    float vv[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
        vv[r] = fp16_to_f32(vtail[(std::size_t(slot) * H + h) * D +
                                 std::size_t(32 * r + lane)]);
#pragma unroll
    for (int cg = 0; cg < kNCG; ++cg) {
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
        const float scale = span > 0.0f ? span * (1.0f / 3.0f) : 0.0f;
        const std::uint16_t s16 = f32_to_fp16_rne(scale);
        const std::uint16_t z16 = f32_to_fp16_rne(lo);
        const std::size_t sidx =
            ((std::size_t(pos) * H + h) * kNCG + std::size_t(cg)) * 2u;
        if (lane == 0) {
            vscales[sidx] = s16;
            vscales[sidx + 1] = z16;
        }
        const float sdec = fp16_to_f32(s16);
        const float zdec = fp16_to_f32(z16);
        const float inv = sdec > 0.0f ? 1.0f / sdec : 0.0f;
        const int base = int((std::size_t(pos) * H + h) * words);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = 4 * cg + k;
            int q = __float2int_rn((vv[r] - zdec) * inv);
            q = max(0, min(3, q));
            kvlinc_pack_word(vdata, base, r, lane, q);
        }
    }
}

template <int R, bool Qjl>
__launch_bounds__(128) __global__ void attention_gqa_kvlinc_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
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
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int H = kv_heads;
    constexpr int D = 32 * R;
    constexpr int kNCG = R / 4;
    const int gsize = q_heads / kv_heads;
    const int kvh = qh / gsize;
    const int rows = max_context;
    const int words = 2 * R;
    const int completed = ((pos0 + tokens) / kKvLinCTokenGroup) * kKvLinCTokenGroup;
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * D;
    const std::size_t scales_off = kvlinc_scales_off(rows, H, D);
    const std::size_t tail_off = kvlinc_tail_off(rows, H, D);
    const auto* kdata = reinterpret_cast<const std::uint32_t*>(k_cache);
    const auto* vdata = reinterpret_cast<const std::uint32_t*>(v_cache);
    const auto* kscales = reinterpret_cast<const std::uint16_t*>(k_cache + scales_off);
    const auto* vscales = reinterpret_cast<const std::uint16_t*>(v_cache + scales_off);
    const auto* ktail = reinterpret_cast<const std::uint16_t*>(k_cache + tail_off);
    const auto* vtail = reinterpret_cast<const std::uint16_t*>(v_cache + tail_off);
    const auto* signs_base = reinterpret_cast<const std::uint32_t*>(
        k_cache + kvlinc_total_bytes(rows, H, D));
    const auto* norms_base = reinterpret_cast<const float*>(
        k_cache + kvlinc_total_bytes(rows, H, D) + std::size_t(rows) * H * R * 4u);

    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    float qsq[R];
    if constexpr (Qjl) {
#pragma unroll
        for (int r = 0; r < R; ++r) qsq[r] = qreg[r] * qjl_sign(32 * r + lane, kvh);
        rot_fwht<R>(qsq, lane);
    }
    const float qjl_factor = 1.2533141373155f * rsqrtf(float(32 * R));
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    float kscale[R];
    float kzero[R];
    int cached_group = -1;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        float dot = 0.0f;
        float corr = 0.0f;
        const bool quant = s < completed;
        if (quant) {
            const int g = s >> 7;
            if (g != cached_group) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const std::size_t sidx =
                        (((std::size_t(g) * H + kvh) * D + std::size_t(32 * r + lane)) * 2u);
                    kscale[r] = fp16_to_f32(kscales[sidx]);
                    kzero[r] = fp16_to_f32(kscales[sidx + 1]);
                }
                cached_group = g;
            }
            const std::uint32_t* kw =
                kdata + (std::size_t(s) * H + kvh) * std::size_t(words);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const std::uint32_t word = kw[2 * r + (lane >> 4)];
                const unsigned qc = (word >> (2 * (lane & 15))) & 3u;
                dot = fmaf(qreg[r], float(qc) * kscale[r] + kzero[r], dot);
            }
            if constexpr (Qjl) {
                const std::uint32_t* sw = signs_base + (std::size_t(s) * H + kvh) * R;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float sgn = ((sw[r] >> lane) & 1u) ? 1.0f : -1.0f;
                    corr = fmaf(qsq[r], sgn, corr);
                }
            }
        } else {
            const int slot = s % kKvLinCTokenGroup;
            const std::uint16_t* kt = ktail + (std::size_t(slot) * H + kvh) * D;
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
        dot = dot_sum * score_scale;

        float vv[R];
        if (s < completed) {
            const std::uint32_t* vw =
                vdata + (std::size_t(s) * H + kvh) * std::size_t(words);
            float vs[kNCG];
            float vz[kNCG];
#pragma unroll
            for (int cg = 0; cg < kNCG; ++cg) {
                const std::size_t sidx =
                    ((std::size_t(s) * H + kvh) * kNCG + std::size_t(cg)) * 2u;
                vs[cg] = fp16_to_f32(vscales[sidx]);
                vz[cg] = fp16_to_f32(vscales[sidx + 1]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const std::uint32_t word = vw[2 * r + (lane >> 4)];
                const unsigned qc = (word >> (2 * (lane & 15))) & 3u;
                const int cg = r >> 2;
                vv[r] = float(qc) * vs[cg] + vz[cg];
            }
        } else {
            const int slot = s % kKvLinCTokenGroup;
            const std::uint16_t* vt = vtail + (std::size_t(slot) * H + kvh) * D;
#pragma unroll
            for (int r = 0; r < R; ++r) vv[r] = fp16_to_f32(vt[32 * r + lane]);
        }
        if (dot > m) {
            const float alpha = expf(m - dot);
            l = l * alpha + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = acc[r] * alpha + vv[r];
            m = dot;
        } else {
            const float w = expf(dot - m);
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
    rot_fwht<R>(gout, lane);
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * D;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

// Per-page 4 KiB paged BF16 KV for the host-backed LRU pool: page_table[logical_page] holds
// the device address of a 4 KiB page directly (0 when nonresident; callers ensure residency).
__launch_bounds__(256) __global__ void kv_store_paged_page_kernel(
    const std::uint64_t* __restrict__ page_table, const float* __restrict__ k,
    const float* __restrict__ v, int tokens, int pos0, int kv_heads, int head_dim, int tpp,
    int max_context, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * kv_heads * head_dim;
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int d = int(i % head_dim);
    const int h = int((i / head_dim) % kv_heads);
    const int t = int(i / (std::int64_t(kv_heads) * head_dim));
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const int page = row / tpp;
    const int slot = row - page * tpp;
    const std::uint64_t base = page_table[page];
    if (base == 0) return;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim) * 2;
    const std::size_t slot_off = static_cast<std::size_t>(slot) * 2 * row_bytes;
    auto* kdst = reinterpret_cast<std::uint16_t*>(
        static_cast<std::uint8_t*>(reinterpret_cast<void*>(base)) + slot_off);
    auto* vdst = reinterpret_cast<std::uint16_t*>(
        static_cast<std::uint8_t*>(reinterpret_cast<void*>(base)) + slot_off + row_bytes);
    const std::uint64_t src = (std::uint64_t(t) * kv_heads + h) * head_dim + d;
    const std::uint64_t dst = std::uint64_t(h) * head_dim + d;
    kdst[dst] = f32_to_bf16_rne(k[src]);
    vdst[dst] = f32_to_bf16_rne(v[src]);
}

__launch_bounds__(128) __global__ void attention_gqa_paged_page_kernel(
    const float* __restrict__ q, const std::uint64_t* __restrict__ page_table, int tokens,
    int pos0, int q_heads, int kv_heads, int head_dim, int tpp, float* __restrict__ out,
    float score_scale, int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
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
    float qreg[kMaxD / 32];
    const int dr = head_dim / 32;
    for (int r = 0; r < dr; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim) * 2;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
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
        for (int r = 0; r < dr; ++r)
            dot = fmaf(qreg[r], bf16_to_f32(kbase[lane + 32 * r]), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < dr; ++r)
                acc[r] = acc[r] * alpha + bf16_to_f32(vbase[lane + 32 * r]);
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < dr; ++r)
                acc[r] = fmaf(w, bf16_to_f32(vbase[lane + 32 * r]), acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < dr; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[kMaxD / 32];
    for (int r = 0; r < dr; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
        for (int r = 0; r < dr; ++r) gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
    for (int r = 0; r < dr; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

__launch_bounds__(256) __global__ void kv_store_paged_rows_kernel(
    PageTableRows32 tables, IntRows32 positions, const float* __restrict__ k,
    const float* __restrict__ v, int rows, int kv_heads, int head_dim, int tpp,
    int max_context, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(rows) * kv_heads * head_dim;
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int d = int(i % head_dim);
    const int h = int((i / head_dim) % kv_heads);
    const int t = int(i / (std::int64_t(kv_heads) * head_dim));
    const int pos = positions.p[t];
    if (pos < 0 || pos >= max_context) return;
    const int row = (cache_rows > 0) ? (pos % cache_rows) : pos;
    const int page = row / tpp;
    const int slot = row - page * tpp;
    const std::uint64_t base = tables.p[t][page];
    if (base == 0) return;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim) * 2;
    const std::size_t slot_off = static_cast<std::size_t>(slot) * 2 * row_bytes;
    auto* kdst = reinterpret_cast<std::uint16_t*>(
        static_cast<std::uint8_t*>(reinterpret_cast<void*>(base)) + slot_off);
    auto* vdst = reinterpret_cast<std::uint16_t*>(
        static_cast<std::uint8_t*>(reinterpret_cast<void*>(base)) + slot_off + row_bytes);
    const std::uint64_t src = (std::uint64_t(t) * kv_heads + h) * head_dim + d;
    const std::uint64_t dst = std::uint64_t(h) * head_dim + d;
    kdst[dst] = f32_to_bf16_rne(k[src]);
    vdst[dst] = f32_to_bf16_rne(v[src]);
}

__launch_bounds__(128) __global__ void attention_gqa_paged_rows_kernel(
    const float* __restrict__ q, PageTableRows32 tables, IntRows32 positions, int rows,
    int q_heads, int kv_heads, int head_dim, int tpp, float* __restrict__ out,
    float score_scale, int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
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
    if (t >= rows || head_dim > kMaxD) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = positions.p[t];
    const std::uint64_t* page_table = tables.p[t];
    const int kvh = qh / (q_heads / kv_heads);
    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * head_dim;
    float qreg[kMaxD / 32];
    const int dr = head_dim / 32;
    for (int r = 0; r < dr; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[kMaxD / 32];
    for (int r = 0; r < dr; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim) * 2;
    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % cache_rows) : s;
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
        for (int r = 0; r < dr; ++r)
            dot = fmaf(qreg[r], bf16_to_f32(kbase[lane + 32 * r]), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < dr; ++r)
                acc[r] = acc[r] * alpha + bf16_to_f32(vbase[lane + 32 * r]);
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < dr; ++r)
                acc[r] = fmaf(w, bf16_to_f32(vbase[lane + 32 * r]), acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < dr; ++r) part_out[warp * kMaxD + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[kMaxD / 32];
    for (int r = 0; r < dr; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
        for (int r = 0; r < dr; ++r) gout[r] += scale * part_out[w * kMaxD + lane + 32 * r];
    }
    const float inv = (gl > 0.0f) ? 1.0f / gl : 0.0f;
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * head_dim;
    for (int r = 0; r < dr; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

__launch_bounds__(128) __global__ void attn_gate_softplus_mul_kernel(
    float* __restrict__ out, const float* __restrict__ gate, int tokens, int heads,
    int head_dim, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int t = block / heads;
    const int h = block % heads;
    if (t >= tokens) return;
    const float g = gate[std::uint64_t(t) * heads + h];
    const float sp = g > 20.0f ? g : log1pf(expf(g));
    float* p = out + (std::uint64_t(t) * heads + h) * head_dim;
    for (int d = int(threadIdx.x); d < head_dim; d += 128) p[d] *= sp;
}

__launch_bounds__(128) __global__ void attn_gate_sigmoid_head_mul_kernel(
    float* __restrict__ out, const float* __restrict__ gate, int tokens, int heads,
    int head_dim, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int t = block / heads;
    const int h = block % heads;
    if (t >= tokens) return;
    const float g = gate[std::uint64_t(t) * heads + h];
    const float sg = 1.0f / (1.0f + expf(-g));
    float* p = out + (std::uint64_t(t) * heads + h) * head_dim;
    for (int d = int(threadIdx.x); d < head_dim; d += 128) p[d] *= sg;
}

__launch_bounds__(256) __global__ void attn_gate_sigmoid_mul_kernel(
    float* __restrict__ out, const float* __restrict__ gate, int n,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n) return;
    out[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

// ---------------------------------------------------------------------------
// MoE routing and scatter/gather
// ---------------------------------------------------------------------------
template <int kMaxLocal>
__launch_bounds__(256) __global__ void route_topk_kernel(const float* __restrict__ logits,
                                                         int tokens, int n_experts, int top_k,
                                                         bool normalize,
                                                         std::int32_t* __restrict__ out_ids,
                                                         float* __restrict__ out_weights,
                                                         TraceSlot* __restrict__ trace_slot,
                                                         unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int token = int(blockIdx.x) * 8 + warp;
    if (token >= tokens) return;
    const float* row = logits + std::uint64_t(token) * n_experts;
    // Keep every per-lane slot in a register with compile-time indices and track the used
    // slots in a bitmask. The previous dynamic local arrays spilled to scratch memory and made
    // this one-block routing kernel take ~25-30 us per token; static-unrolled registers are a
    // few microseconds while preserving the exact softmax/top-k arithmetic.
    float vals[kMaxLocal];
    unsigned valid_mask = 0;
    float local_max = -INFINITY;
#pragma unroll
    for (int j = 0; j < kMaxLocal; ++j) {
        const int e = lane + 32 * j;
        if (e < n_experts) {
            const float v = row[e];
            vals[j] = v;
            valid_mask |= (1u << j);
            local_max = fmaxf(local_max, v);
        } else {
            vals[j] = -INFINITY;
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    float local_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxLocal; ++j) {
        if (valid_mask & (1u << j)) {
            vals[j] = expf(vals[j] - local_max);
            local_sum += vals[j];
        }
    }
    float sum = local_sum;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum += __shfl_xor(sum, off, 32);
    const float norm = 1.0f / sum;
#pragma unroll
    for (int j = 0; j < kMaxLocal; ++j) {
        if (valid_mask & (1u << j)) vals[j] *= norm;
    }

    float selected_sum = 0.0f;
    unsigned used_mask = 0;
    for (int k = 0; k < top_k; ++k) {
        float best = -INFINITY;
        int best_local = -1;
#pragma unroll
        for (int j = 0; j < kMaxLocal; ++j) {
            if ((valid_mask & (1u << j)) && !(used_mask & (1u << j)) && vals[j] > best) {
                best = vals[j];
                best_local = j;
            }
        }
        float wbest = best;
        int wexpert = (best_local >= 0) ? (lane + 32 * best_local) : 0x7fffffff;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float pv = __shfl_xor(wbest, off, 32);
            const int pi = __shfl_xor(wexpert, off, 32);
            if (pv > wbest || (pv == wbest && pi < wexpert)) {
                wbest = pv;
                wexpert = pi;
            }
        }
        if (lane == 0) {
            out_ids[std::uint64_t(token) * top_k + k] = wexpert;
            out_weights[std::uint64_t(token) * top_k + k] = wbest;
            selected_sum += wbest;
        }
        if (wexpert >= 0 && (wexpert & 31) == lane)
            used_mask |= (1u << (wexpert >> 5));
    }
    if (normalize && lane == 0 && selected_sum != 0.0f) {
        const float inv = 1.0f / selected_sum;
        float* w = out_weights + std::uint64_t(token) * top_k;
        for (int k = 0; k < top_k; ++k) w[k] *= inv;
    }
}

// Laguna sigmoid router with auxiliary-loss-free selection bias. Selection ranks
// sigmoid(logit) + bias; emitted weights are the unbiased sigmoid scores of the selected
// experts, optionally renormalized to sum 1 and scaled by routed_scaling_factor.
__launch_bounds__(256) __global__ void route_sigmoid_topk_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias, int tokens,
    int n_experts, int top_k, bool normalize, float scale,
    std::int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxLocal = 16;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int token = int(blockIdx.x) * 8 + warp;
    if (token >= tokens) return;
    const float* row = logits + std::uint64_t(token) * n_experts;
    float score[kMaxLocal];
    float sel[kMaxLocal];
    unsigned valid_mask = 0;
#pragma unroll
    for (int j = 0; j < kMaxLocal; ++j) {
        const int e = lane + 32 * j;
        if (e < n_experts) {
            const float s = sigmoid_f32(row[e]);
            score[j] = s;
            sel[j] = s + bias[e];
            valid_mask |= (1u << j);
        } else {
            score[j] = 0.0f;
            sel[j] = -INFINITY;
        }
    }
    float selected_sum = 0.0f;
    unsigned used_mask = 0;
    for (int k = 0; k < top_k; ++k) {
        float best = -INFINITY;
        int best_local = -1;
#pragma unroll
        for (int j = 0; j < kMaxLocal; ++j) {
            if ((valid_mask & (1u << j)) && !(used_mask & (1u << j)) && sel[j] > best) {
                best = sel[j];
                best_local = j;
            }
        }
        float wbest = best;
        float wscore = best_local >= 0 ? score[best_local] : 0.0f;
        int wexpert = best_local >= 0 ? (lane + 32 * best_local) : 0x7fffffff;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float pv = __shfl_xor(wbest, off, 32);
            const float ps = __shfl_xor(wscore, off, 32);
            const int pi = __shfl_xor(wexpert, off, 32);
            if (pv > wbest || (pv == wbest && pi < wexpert)) {
                wbest = pv;
                wscore = ps;
                wexpert = pi;
            }
        }
        if (lane == 0) {
            out_ids[std::uint64_t(token) * top_k + k] = wexpert;
            out_weights[std::uint64_t(token) * top_k + k] = wscore;
            selected_sum += wscore;
        }
        if (wexpert >= 0 && wexpert < n_experts && (wexpert & 31) == lane)
            used_mask |= (1u << (wexpert >> 5));
    }
    if (lane == 0) {
        float* w = out_weights + std::uint64_t(token) * top_k;
        if (normalize && selected_sum != 0.0f) {
            const float denom = fmaxf(selected_sum, 6.103515625e-5f);
            const float factor = scale / denom;
            for (int k = 0; k < top_k; ++k) w[k] *= factor;
        } else if (scale != 1.0f) {
            for (int k = 0; k < top_k; ++k) w[k] *= scale;
        }
    }
}

__launch_bounds__(256) __global__ void route_normalize_kernel(float* weights, int tokens,
                                                              int top_k,
                                                              TraceSlot* __restrict__ trace_slot,
                                                              unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int token = int(blockIdx.x) * 256 + threadIdx.x;
    if (token >= tokens) return;
    float* w = weights + std::uint64_t(token) * top_k;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) sum += w[k];
    if (sum != 0.0f) {
        const float inv = 1.0f / sum;
        for (int k = 0; k < top_k; ++k) w[k] *= inv;
    }
}

__launch_bounds__(256) __global__ void moe_scatter_add_kernel(float* __restrict__ dst,
                                                              const float* __restrict__ src,
                                                              const std::int32_t* __restrict__ ids,
                                                              const float* __restrict__ weights,
                                                              int count, int width,
                                                              TraceSlot* __restrict__ trace_slot,
                                                              unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(count) * width;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int row = int(i / width);
        const int col = int(i % width);
        const int token = ids[row];
        dst[std::uint64_t(token) * width + col] += weights[row] * src[i];
    }
}

__launch_bounds__(256) __global__ void gather_rows_kernel(const float* __restrict__ src,
                                                          const std::int32_t* __restrict__ ids,
                                                          int count, int width,
                                                          float* __restrict__ dst,
                                                          TraceSlot* __restrict__ trace_slot,
                                                          unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(count) * width;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int row = int(i / width);
        const int col = int(i % width);
        dst[i] = src[std::uint64_t(ids[row]) * width + col];
    }
}

__launch_bounds__(256) __global__ void row_store_bf16_kernel(std::uint16_t* __restrict__ dst,
                                                              const float* __restrict__ src,
                                                              int tokens, int pos0, int width,
                                                              int max_context,
                                                              TraceSlot* __restrict__ trace_slot,
                                                              unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * width;
    const std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= total) return;
    const int col = int(i % width);
    const int t = int(i / width);
    const int pos = pos0 + t;
    if (pos < 0 || pos >= max_context) return;
    dst[std::uint64_t(pos) * width + col] = f32_to_bf16_rne(src[i]);
}

/**
 * @brief Batched MLA K absorption: q_cat[t, h, 0..kv_rank) = W_k(h) * q_nope[t, h].
 *
 * `attn_kv_b` is Q4_K with 512 input columns (288 bytes/row) and 256 rows per head (first 128
 * rows are k_nope, next 128 v). `q_proj` is laid out as [T, q_row_stride] with each head's
 * q_nope at `h * head_dim_q` and q_pe at `h * head_dim_q + nope_dim`; the rotary tail is
 * copied into q_cat[t, h, kv_rank..kv_rank+rope_dim).
 *
 * The original kernel launched one block per (token, head) and re-decoded the same
 * `nope_dim x 288` weight block for every token. This version processes up to `NT`
 * consecutive tokens per block: each decoded weight value is multiplied by `NT` query rows,
 * so weight reads/decodes drop by up to `NT`x. One block has 8 warps; warp `w` accumulates
 * the partial dot over output rows `i = w, w + 8, ...` for every token, then the per-token
 * partials are reduced across the 8 warps.
 *
 * @tparam NT Maximum tokens per block (1, 4 or 8).
 */
template <int NT>
__launch_bounds__(256) __global__ void mla_absorb_q4k_kernel(
    const std::uint8_t* __restrict__ kv_b, int tokens, int heads, int nope_dim, int kv_rank,
    int rope_dim, const float* __restrict__ q_proj, int q_row_stride, int head_dim_q,
    float* __restrict__ q_cat, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    extern __shared__ float smem[];
    // smem layout: [8 warps][512] partials, then [NT][256] staged q_nope.
    constexpr int kWarps = 8;
    constexpr int kMaxKv = 512;
    constexpr int kMaxNope = 256;
    float* partial = smem;
    float* qn = smem + kWarps * kMaxKv;
    const int t0 = int(blockIdx.x) * NT;
    const int h = int(blockIdx.y);
    if (t0 >= tokens || h >= heads) return;
    const int nt = min(NT, tokens - t0);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qk_width = kv_rank + rope_dim;
    const int row_base = h * 256;
    for (int j = tid; j < nt * nope_dim; j += 256) {
        const int ti = j / nope_dim;
        const int d = j - ti * nope_dim;
        qn[ti * kMaxNope + d] =
            q_proj[std::uint64_t(t0 + ti) * q_row_stride +
                    std::uint64_t(h) * head_dim_q + d];
    }
    if (tid < nt * rope_dim) {
        const int ti = tid / rope_dim;
        const int d = tid - ti * rope_dim;
        float* qrow = q_cat + (std::uint64_t(t0 + ti) * heads + h) * qk_width;
        qrow[kv_rank + d] =
            q_proj[std::uint64_t(t0 + ti) * q_row_stride +
                    std::uint64_t(h) * head_dim_q + nope_dim + d];
    }
    __syncthreads();
    constexpr int kRowBytes = 288; // 512 values as two Q4_K blocks
    float acc0[NT][8];
    float acc1[NT][8];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc0[ti][j] = 0.0f;
            acc1[ti][j] = 0.0f;
        }
    }
    int idx0[8], idx1[8];
    for (int i = warp; i < nope_dim; i += kWarps) {
        const std::uint8_t* row = kv_b + std::uint64_t(row_base + i) * kRowBytes;
        float v0[8], v1[8];
        decode256<kQ4_K>(row, lane, v0, idx0);
        decode256<kQ4_K>(row + 144, lane, v1, idx1);
#pragma unroll
        for (int ti = 0; ti < NT; ++ti) {
            if (ti >= nt) break;
            const float qv = qn[ti * kMaxNope + i];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc0[ti][j] = fmaf(qv, v0[j], acc0[ti][j]);
                acc1[ti][j] = fmaf(qv, v1[j], acc1[ti][j]);
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        if (ti >= nt) break;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            partial[warp * kMaxKv + idx0[j]] = acc0[ti][j];
            partial[warp * kMaxKv + 256 + idx1[j]] = acc1[ti][j];
        }
        __syncthreads();
        float* qrow = q_cat + (std::uint64_t(t0 + ti) * heads + h) * qk_width;
        for (int j = tid; j < kv_rank; j += 256) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) sum += partial[w * kMaxKv + j];
            qrow[j] = sum;
        }
    }
}

// Split MLA K absorption for block-32 weights laid out [nope_dim, kv_rank, heads]:
// q_cat[t,h,0..kv_rank) = W_k[h] * q_nope[t,h], plus the rotated q_pe tail copy.
template <std::uint32_t Type>
__launch_bounds__(256) __global__ void mla_absorb_block32_kernel(
    const std::uint8_t* __restrict__ wk_b, int tokens, int heads, int nope_dim, int kv_rank,
    int rope_dim, const float* __restrict__ q_proj, int q_row_stride, int head_dim_q,
    float* __restrict__ q_cat, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    extern __shared__ float qn[];
    const int t = int(blockIdx.x);
    const int h = int(blockIdx.y);
    if (t >= tokens || h >= heads) return;
    const int tid = int(threadIdx.x);
    const int qk_width = kv_rank + rope_dim;
    const float* qbase =
        q_proj + std::uint64_t(t) * q_row_stride + std::uint64_t(h) * head_dim_q;
    for (int i = tid; i < nope_dim; i += 256) qn[i] = qbase[i];
    float* qrow = q_cat + (std::uint64_t(t) * heads + h) * qk_width;
    if (tid < rope_dim) qrow[kv_rank + tid] = qbase[nope_dim + tid];
    __syncthreads();
    constexpr int kBB = BlockBytes<Type>::value;
    const int blocks = nope_dim >> 5;
    const std::uint64_t row_bytes = std::uint64_t(blocks) * kBB;
    const std::uint8_t* wh =
        wk_b + std::uint64_t(h) * std::uint64_t(kv_rank) * row_bytes;
    for (int o = tid; o < kv_rank; o += 256) {
        const std::uint8_t* row = wh + std::uint64_t(o) * row_bytes;
        float acc = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            float v[32];
            decode32<Type>(row + b * kBB, v);
#pragma unroll
            for (int j = 0; j < 32; ++j) acc = fmaf(v[j], qn[b * 32 + j], acc);
        }
        qrow[o] = acc;
    }
}

// DeepSeek-V2 MLA attention: q_cat [T, heads, qk_dim], BF16 cache [max_context, qk_dim] with
// the first v_dim values serving as the shared value latent. Output latent [heads, T, v_dim].
__launch_bounds__(128) __global__ void mla_attention_kernel(
    const float* __restrict__ q_cat, const std::uint16_t* __restrict__ k_cache, int tokens,
    int pos0, int max_context, int heads, int qk_dim, int v_dim, float score_scale,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxQK = 576;
    constexpr int kMaxV = 512;
    constexpr int kWarps = 4;
    extern __shared__ float smem[];
    float* part_out = smem; // [4][512]
    float* part_m = smem + kWarps * kMaxV;
    float* part_l = part_m + kWarps;
    const int block = int(blockIdx.x);
    const int t = block / heads;
    const int h = block % heads;
    if (t >= tokens || qk_dim > kMaxQK || v_dim > kMaxV) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const float* qrow = q_cat + (std::uint64_t(t) * heads + h) * qk_dim;
    const int qk_per_lane = qk_dim / 32;
    const int v_per_lane = v_dim / 32;
    float qreg[kMaxQK / 32];
    for (int r = 0; r < qk_per_lane; ++r) qreg[r] = qrow[lane + 32 * r];
    float acc[kMaxV / 32];
    for (int r = 0; r < v_per_lane; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (int s = warp; s <= qpos; s += kWarps) {
        const std::uint16_t* krow = k_cache + std::uint64_t(s) * qk_dim;
        float dot = 0.0f;
        for (int r = 0; r < qk_per_lane; ++r)
            dot = fmaf(qreg[r], bf16_to_f32(krow[lane + 32 * r]), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < v_per_lane; ++r)
                acc[r] = acc[r] * alpha + bf16_to_f32(krow[lane + 32 * r]);
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < v_per_lane; ++r)
                acc[r] = fmaf(w, bf16_to_f32(krow[lane + 32 * r]), acc[r]);
        }
    }
    if (lane == 0) {
        part_m[warp] = m;
        part_l[warp] = l;
    }
    for (int r = 0; r < v_per_lane; ++r) part_out[warp * kMaxV + lane + 32 * r] = acc[r];
    __syncthreads();
    if (warp != 0) return;
    const int valid_warps = min(kWarps, qpos + 1);
    float gm = -INFINITY;
    for (int w = 0; w < valid_warps; ++w) gm = fmaxf(gm, part_m[w]);
    float gl = 0.0f;
    float gout[kMaxV / 32];
    for (int r = 0; r < v_per_lane; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid_warps; ++w) {
        const float scale = (part_m[w] == -INFINITY) ? 0.0f : expf(part_m[w] - gm);
        gl += part_l[w] * scale;
        for (int r = 0; r < v_per_lane; ++r)
            gout[r] += scale * part_out[w * kMaxV + lane + 32 * r];
    }
    const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
    float* orow = out + (std::uint64_t(h) * tokens + t) * v_dim;
    for (int r = 0; r < v_per_lane; ++r) orow[lane + 32 * r] = gout[r] * inv;
}

/**
 * @brief Head-shared MLA attention: one workgroup covers `HPB` query heads for one token.
 *
 * The standard MLA latent KV row is [kv_rank + rope_dim] and is shared by every query head,
 * but the original kernel launched one block per (token, head), so every head re-read the same
 * BF16 KV rows from global memory. Here warp `w` owns query head `h0 + w`, while the whole
 * workgroup cooperatively stages each KV row once into a double-buffered shared-memory row.
 * One `__syncthreads()` per position is sufficient with double buffering: iteration `s` stages
 * parity `s & 1` while the previous parity may still be read, and the barrier guarantees all
 * warps finished the older parity before it is reused two iterations later.
 *
 * `HPB` warps = `HPB` heads per block; inactive warps when `heads` is not a multiple of `HPB`
 * still participate in staging/barriers and only skip the math and output write.
 */
template <int HPB>
__launch_bounds__(32 * HPB) __global__ void mla_attention_shared_kernel(
    const float* __restrict__ q_cat, const std::uint16_t* __restrict__ k_cache, int tokens,
    int pos0, int max_context, int heads, int qk_dim, int v_dim, float score_scale,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxQK = 576;
    constexpr int kMaxV = 512;
    extern __shared__ float smem[]; // [2][kMaxQK] double-buffered KV row
    const int block = int(blockIdx.x);
    const int groups = (heads + HPB - 1) / HPB;
    const int t = block / groups;
    const int h0 = (block % groups) * HPB;
    if (t >= tokens || qk_dim > kMaxQK || v_dim > kMaxV) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = h0 + warp;
    const bool active = h < heads;
    const int qpos = pos0 + t;
    const int nthreads = 32 * HPB;
    const int qk_per_lane = qk_dim / 32;
    const int v_per_lane = v_dim / 32;
    float qreg[kMaxQK / 32];
    if (active) {
        const float* qrow = q_cat + (std::uint64_t(t) * heads + h) * qk_dim;
        for (int r = 0; r < qk_per_lane; ++r) qreg[r] = qrow[lane + 32 * r];
    }
    float acc[kMaxV / 32];
    for (int r = 0; r < v_per_lane; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (int s = 0; s <= qpos; ++s) {
        float* srow = smem + (s & 1) * kMaxQK;
        const std::uint16_t* krow = k_cache + std::uint64_t(s) * qk_dim;
        for (int i = tid; i < qk_dim; i += nthreads)
            srow[i] = bf16_to_f32(krow[i]);
        __syncthreads();
        if (!active) continue;
        float dot = 0.0f;
        for (int r = 0; r < qk_per_lane; ++r)
            dot = fmaf(qreg[r], srow[lane + 32 * r], dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < v_per_lane; ++r)
                acc[r] = acc[r] * alpha + srow[lane + 32 * r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < v_per_lane; ++r)
                acc[r] = fmaf(w, srow[lane + 32 * r], acc[r]);
        }
    }
    if (!active) return;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    float* orow = out + (std::uint64_t(h) * tokens + t) * v_dim;
    for (int r = 0; r < v_per_lane; ++r) orow[lane + 32 * r] = acc[r] * inv;
}

/**
 * @brief Head-shared MLA decode attention with position-split warps and optional KV split.
 *
 * The prefill head-shared kernel gives every warp all positions and relies on prompt
 * length for parallelism. Decode has one token, so dropping from `heads * 4` warps to
 * `heads` warps would starve the GPU. This kernel keeps the original four position streams
 * per head: warp `h_local * 4 + pg` owns head `h0 + h_local` and positions
 * `pg, pg + 4, ...`. In each iteration the whole workgroup stages the four positions
 * `4*it + 0..3` once into a double-buffered shared tile, so `HPB` heads share every KV load.
 * The per-warp online-softmax order and the four-way merge match `mla_attention_kernel`
 * exactly, so the output is bit-identical for the non-split case.
 *
 * With `chunks > 1`, `blockIdx.x` enumerates `(token, head group, chunk)` and each block
 * processes a contiguous slice of the 4-position iterations. The per-head partial state
 * `(max, sum, unnormalized accumulator)` is written to `state` and combined by
 * `mla_attention_decode_merge_kernel`. This is the split-KV pattern that raises the decode
 * grid from `tokens * groups` blocks (4 for DeepSeek-V2-Lite) to `tokens * groups * chunks`.
 *
 * @param chunks Number of KV position chunks per (token, head group); 1 writes `out` directly.
 * @param state  Partial-state buffer `[tokens][groups][chunks][HPB][2 + v_dim]`, only read
 *               when `chunks > 1`.
 */
template <int HPB>
__launch_bounds__(32 * HPB * 4) __global__ void mla_attention_decode_shared_kernel(
    const float* __restrict__ q_cat, const std::uint16_t* __restrict__ k_cache, int tokens,
    int pos0, int max_context, int heads, int qk_dim, int v_dim, float score_scale,
    int chunks, float* __restrict__ state, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxQK = 576;
    constexpr int kMaxV = 512;
    constexpr int kPosWarps = 4;
    constexpr int kWarps = HPB * kPosWarps;
    extern __shared__ float smem[]; // [2][4][kMaxQK] staging, then partials
    float* stage = smem;
    float* part_m = stage + 2 * kPosWarps * kMaxQK;
    float* part_l = part_m + HPB * kPosWarps;
    float* part_out = part_l + HPB * kPosWarps;
    const int block = int(blockIdx.x);
    const int chunk = block % chunks;
    const int tg = block / chunks;
    const int groups = (heads + HPB - 1) / HPB;
    const int t = tg / groups;
    const int h0 = (tg % groups) * HPB;
    if (t >= tokens || qk_dim > kMaxQK || v_dim > kMaxV) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h_local = warp >> 2;
    const int pg = warp & 3;
    const int h = h0 + h_local;
    const bool active = h < heads;
    const int qpos = pos0 + t;
    const int nthreads = 32 * kWarps;
    const int qk_per_lane = qk_dim / 32;
    const int v_per_lane = v_dim / 32;
    float qreg[kMaxQK / 32];
    if (active) {
        const float* qrow = q_cat + (std::uint64_t(t) * heads + h) * qk_dim;
        for (int r = 0; r < qk_per_lane; ++r) qreg[r] = qrow[lane + 32 * r];
    }
    float acc[kMaxV / 32];
    for (int r = 0; r < v_per_lane; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const int iters = (qpos + kPosWarps) / kPosWarps;
    const int it_begin = (iters * chunk) / chunks;
    const int it_end = (iters * (chunk + 1)) / chunks;
    for (int it = it_begin; it < it_end; ++it) {
        const int base = it * kPosWarps;
        float* sbuf = stage + (it & 1) * kPosWarps * kMaxQK;
#pragma unroll
        for (int pp = 0; pp < kPosWarps; ++pp) {
            const int s = base + pp;
            if (s > qpos) break;
            const std::uint16_t* krow = k_cache + std::uint64_t(s) * qk_dim;
            float* dst = sbuf + pp * kMaxQK;
            for (int i = tid; i < qk_dim; i += nthreads)
                dst[i] = bf16_to_f32(krow[i]);
        }
        __syncthreads();
        if (!active) continue;
        const int s = base + pg;
        if (s > qpos) continue;
        const float* srow = sbuf + pg * kMaxQK;
        float dot = 0.0f;
        for (int r = 0; r < qk_per_lane; ++r)
            dot = fmaf(qreg[r], srow[lane + 32 * r], dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        if (scaled > m) {
            const float alpha = expf(m - scaled);
            l = l * alpha + 1.0f;
            for (int r = 0; r < v_per_lane; ++r)
                acc[r] = acc[r] * alpha + srow[lane + 32 * r];
            m = scaled;
        } else {
            const float w = expf(scaled - m);
            l += w;
            for (int r = 0; r < v_per_lane; ++r)
                acc[r] = fmaf(w, srow[lane + 32 * r], acc[r]);
        }
    }
    if (active) {
        const int slot = h_local * kPosWarps + pg;
        if (lane == 0) {
            part_m[slot] = m;
            part_l[slot] = l;
        }
        float* dst = part_out + slot * kMaxV;
        for (int r = 0; r < v_per_lane; ++r) dst[lane + 32 * r] = acc[r];
    }
    __syncthreads();
    if (!active || pg != 0) return;
    const int slot0 = h_local * kPosWarps;
    const int valid = kPosWarps;
    float gm = -INFINITY;
    for (int w = 0; w < valid; ++w) gm = fmaxf(gm, part_m[slot0 + w]);
    float gl = 0.0f;
    float gout[kMaxV / 32];
    for (int r = 0; r < v_per_lane; ++r) gout[r] = 0.0f;
    for (int w = 0; w < valid; ++w) {
        const float scale =
            (part_m[slot0 + w] == -INFINITY) ? 0.0f : expf(part_m[slot0 + w] - gm);
        gl += part_l[slot0 + w] * scale;
        const float* src = part_out + (slot0 + w) * kMaxV;
        for (int r = 0; r < v_per_lane; ++r) gout[r] += scale * src[lane + 32 * r];
    }
    if (chunks > 1) {
        const int group = h0 / HPB;
        const std::size_t base =
            std::size_t(((t * groups + group) * chunks + chunk) * HPB + h_local) *
            std::size_t(2 + v_dim);
        if (lane == 0) {
            state[base] = gm;
            state[base + 1] = gl;
        }
        for (int r = 0; r < v_per_lane; ++r)
            state[base + 2 + lane + 32 * r] = gout[r];
        return;
    }
    const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
    float* orow = out + (std::uint64_t(h) * tokens + t) * v_dim;
    for (int r = 0; r < v_per_lane; ++r) orow[lane + 32 * r] = gout[r] * inv;
}

/**
 * @brief Deterministic merge for split-KV head-shared MLA decode attention.
 *
 * Combines the partial states written by `mla_attention_decode_shared_kernel` in chunk order
 * `0..chunks-1` using the same online-softmax recurrence, then normalizes and writes the
 * latent output. One warp per `(token, head)`; each lane owns `v_dim / 32` latent channels.
 *
 * @param state Partial-state buffer `[tokens][groups][chunks][hpb][2 + v_dim]`.
 */
__launch_bounds__(32) __global__ void mla_attention_decode_merge_kernel(
    const float* __restrict__ state, int tokens, int groups, int chunks, int heads, int hpb,
    int v_dim, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxV = 512;
    const int block = int(blockIdx.x);
    const int t = block / heads;
    const int h = block % heads;
    if (t >= tokens || h >= heads) return;
    const int lane = int(threadIdx.x) & 31;
    const int v_per_lane = v_dim / 32;
    const int group = h / hpb;
    const int h_local = h % hpb;
    const std::size_t stride = std::size_t(2 + v_dim);
    float gm = -INFINITY;
    float gl = 0.0f;
    float gout[kMaxV / 32];
    for (int r = 0; r < v_per_lane; ++r) gout[r] = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const std::size_t base =
            std::size_t(((t * groups + group) * chunks + c) * hpb + h_local) * stride;
        const float cm = state[base];
        const float cl = state[base + 1];
        if (!(cl > 0.0f)) continue;
        if (cm > gm) {
            const float alpha = (gm == -INFINITY) ? 0.0f : expf(gm - cm);
            gl *= alpha;
            for (int r = 0; r < v_per_lane; ++r) gout[r] *= alpha;
            gm = cm;
        }
        const float w = expf(cm - gm);
        gl += cl * w;
        for (int r = 0; r < v_per_lane; ++r)
            gout[r] += w * state[base + 2 + lane + 32 * r];
    }
    const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
    float* orow = out + (std::uint64_t(h) * tokens + t) * v_dim;
    for (int r = 0; r < v_per_lane; ++r) orow[lane + 32 * r] = gout[r] * inv;
}

// One 1024-thread block per row with vectorized float4 scanning; warp reduction then a
// 32-entry shared reduction. Ties keep the lowest column index, matching the host
// left-to-right strict-greater scan. The 1024 threads and 4x unrolled loads keep a
// 248K-entry single-row argmax latency-bound far less than the old 256-thread scalar scan.
__launch_bounds__(1024) __global__ void argmax_rows_kernel(const float* __restrict__ logits,
                                                           int rows, int vocab, int valid,
                                                           std::int32_t* __restrict__ out,
                                                           float* __restrict__ prob_out,
                                                           TraceSlot* __restrict__ trace_slot,
                                                           unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int row = int(blockIdx.x);
    if (row >= rows || valid <= 0) return;
    const float* p = logits + std::uint64_t(row) * vocab;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nthreads = int(blockDim.x);
    float bv = -INFINITY;
    int bi = 0;
    if ((vocab & 3) == 0) {
        const float4* p4 = reinterpret_cast<const float4*>(p);
        const int lim = valid & ~3;
        for (int v = tid * 4; v < lim; v += nthreads * 4) {
            const float4 x = p4[v >> 2];
            if (x.x > bv || (x.x == bv && v < bi)) { bv = x.x; bi = v; }
            if (x.y > bv || (x.y == bv && v + 1 < bi)) { bv = x.y; bi = v + 1; }
            if (x.z > bv || (x.z == bv && v + 2 < bi)) { bv = x.z; bi = v + 2; }
            if (x.w > bv || (x.w == bv && v + 3 < bi)) { bv = x.w; bi = v + 3; }
        }
        for (int v = lim + tid; v < valid; v += nthreads) {
            const float x = p[v];
            if (x > bv || (x == bv && v < bi)) { bv = x; bi = v; }
        }
    } else {
        for (int v = tid; v < valid; v += nthreads) {
            const float x = p[v];
            if (x > bv || (x == bv && v < bi)) { bv = x; bi = v; }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32);
        const int oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float top_v;
    __shared__ float sw[32];
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float fv = sv[lane];
        int fi = si[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(fv, off, 32);
            const int oi = __shfl_xor(fi, off, 32);
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        if (lane == 0) {
            out[row] = fi;
            top_v = fv;
        }
    }
    if (prob_out == nullptr) return;
    __syncthreads();
    const float tv = top_v;
    float sum = 0.0f;
    for (int v = tid; v < valid; v += nthreads) sum += expf(p[v] - tv);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0) sw[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float fs = sw[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) fs += __shfl_xor(fs, off, 32);
        if (lane == 0) prob_out[row] = fs > 0.0f ? 1.0f / fs : 0.0f;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Host entry points
// ---------------------------------------------------------------------------
void matmul_f32(std::uint32_t type, const void* w_dev, int rows, int k, const float* x,
                int tokens, int out_stride, float* out, hipStream_t stream,
                const int* x_row_ids, float* splitk_scratch, std::uint64_t splitk_floats) {
    if (rows <= 0 || tokens <= 0) return;
    switch (type) {
    case kF32: launch_matmul_type<kF32>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kF16: launch_matmul_type<kF16>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kBF16: launch_matmul_type<kBF16>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ4_0: launch_matmul_type<kQ4_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ4_1: launch_matmul_type<kQ4_1>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ5_0: launch_matmul_type<kQ5_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ5_1: launch_matmul_type<kQ5_1>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ8_0: launch_matmul_type<kQ8_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ4_NL: launch_matmul_type<kIQ4_NL>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ2_K: launch_matmul_type<kQ2_K>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ3_K: launch_matmul_type<kQ3_K>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ4_K: launch_matmul_type<kQ4_K>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ4_K_NATIVE: launch_matmul_type<kQ4_K_NATIVE>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ5_K: launch_matmul_type<kQ5_K>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ6_K: launch_matmul_type<kQ6_K>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ2_XXS: launch_matmul_type<kIQ2_XXS>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ2_XS: launch_matmul_type<kIQ2_XS>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ3_XXS: launch_matmul_type<kIQ3_XXS>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ1_S: launch_matmul_type<kIQ1_S>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ3_S: launch_matmul_type<kIQ3_S>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ2_S: launch_matmul_type<kIQ2_S>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ4_XS: launch_matmul_type<kIQ4_XS>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ1_M: launch_matmul_type<kIQ1_M>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kTQ1_0: launch_matmul_type<kTQ1_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kTQ2_0: launch_matmul_type<kTQ2_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ2_0: launch_matmul_type<kQ2_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kPQ2_0: launch_matmul_type<kPQ2_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kPTQ1_0: launch_matmul_type<kPTQ1_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ2_XXS_128: launch_matmul_type<kIQ2_XXS_128>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kIQ2_XS_128: launch_matmul_type<kIQ2_XS_128>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ4_0_ROCMFP4: launch_matmul_type<kQ4_0_ROCMFP4>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ4_0_ROCMFP4_FAST: launch_matmul_type<kQ4_0_ROCMFP4_FAST>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ6_0_ROCMFPX: launch_matmul_type<kQ6_0_ROCMFPX>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ8_0_ROCMFPX: launch_matmul_type<kQ8_0_ROCMFPX>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ3_0_ROCMFPX: launch_matmul_type<kQ3_0_ROCMFPX>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ2_0_ROCMFPX: launch_matmul_type<kQ2_0_ROCMFPX>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kQ4_0_ROCMI4: launch_matmul_type<kQ4_0_ROCMI4>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kMXFP4: launch_matmul_type<kMXFP4>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    case kNVFP4: launch_matmul_type<kNVFP4>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids, splitk_scratch, splitk_floats); break;
    default:
        throw std::invalid_argument("ggml::matmul_f32: unsupported tensor type " +
                                    std::to_string(type));
    }
}

bool fused_moe_supported(std::uint32_t type) {
    switch (type) {
    case kF32: case kF16: case kBF16:
    case kQ4_0: case kQ4_1: case kQ5_0: case kQ5_1: case kQ8_0: case kIQ4_NL: case kMXFP4:
    case kQ2_K: case kQ3_K: case kQ4_K: case kQ4_K_NATIVE: case kQ5_K: case kQ6_K:
    case kIQ2_XXS: case kIQ2_XS: case kIQ3_XXS: case kIQ1_S:
    case kIQ3_S: case kIQ2_S: case kIQ4_XS: case kIQ1_M:
    case kTQ1_0: case kTQ2_0:
        return true;
    default:
        return false;
    }
}

bool grouped_moe_supported(std::uint32_t type) {
    return fused_moe_supported(type) || type == kQ2_0 || type == kNVFP4;
}

bool fused_moe_gate_up_silu_f32(std::uint32_t type, const void* gate_w, const void* up_w,
                                int rows, int k, const float* x, int tokens, int out_stride,
                                float* out, const int* x_row_ids, hipStream_t stream) {
    if (rows <= 0 || tokens <= 0 || tokens > 8) return false;
    switch (type) {
    case kF32: launch_fused_gate_up_silu_type<kF32>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kF16: launch_fused_gate_up_silu_type<kF16>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kBF16: launch_fused_gate_up_silu_type<kBF16>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_0: launch_fused_gate_up_silu_type<kQ4_0>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_1: launch_fused_gate_up_silu_type<kQ4_1>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ5_1: launch_fused_gate_up_silu_type<kQ5_1>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ5_0: launch_fused_gate_up_silu_type<kQ5_0>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ8_0: launch_fused_gate_up_silu_type<kQ8_0>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ4_NL: launch_fused_gate_up_silu_type<kIQ4_NL>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kMXFP4: launch_fused_gate_up_silu_type<kMXFP4>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ2_K: launch_fused_gate_up_silu_type<kQ2_K>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ3_K: launch_fused_gate_up_silu_type<kQ3_K>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_K: launch_fused_gate_up_silu_type<kQ4_K>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_K_NATIVE: launch_fused_gate_up_silu_type<kQ4_K_NATIVE>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ5_K: launch_fused_gate_up_silu_type<kQ5_K>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ6_K: launch_fused_gate_up_silu_type<kQ6_K>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ2_XXS: launch_fused_gate_up_silu_type<kIQ2_XXS>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ2_XS: launch_fused_gate_up_silu_type<kIQ2_XS>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ3_XXS: launch_fused_gate_up_silu_type<kIQ3_XXS>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ1_S: launch_fused_gate_up_silu_type<kIQ1_S>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ3_S: launch_fused_gate_up_silu_type<kIQ3_S>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ2_S: launch_fused_gate_up_silu_type<kIQ2_S>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ4_XS: launch_fused_gate_up_silu_type<kIQ4_XS>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ1_M: launch_fused_gate_up_silu_type<kIQ1_M>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kTQ1_0: launch_fused_gate_up_silu_type<kTQ1_0>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kTQ2_0: launch_fused_gate_up_silu_type<kTQ2_0>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    default: return false;
    }
}

bool fused_moe_gate_up_geglu_f32(std::uint32_t type, const void* gate_w, const void* up_w,
                                 int rows, int k, const float* x, int tokens, int out_stride,
                                 float* out, const int* x_row_ids, hipStream_t stream) {
    if (rows <= 0 || tokens <= 0 || tokens > 8) return false;
    switch (type) {
    case kF32: launch_fused_gate_up_silu_type<kF32, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kF16: launch_fused_gate_up_silu_type<kF16, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kBF16: launch_fused_gate_up_silu_type<kBF16, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_0: launch_fused_gate_up_silu_type<kQ4_0, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_1: launch_fused_gate_up_silu_type<kQ4_1, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ5_1: launch_fused_gate_up_silu_type<kQ5_1, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ5_0: launch_fused_gate_up_silu_type<kQ5_0, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ8_0: launch_fused_gate_up_silu_type<kQ8_0, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ4_NL: launch_fused_gate_up_silu_type<kIQ4_NL, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kMXFP4: launch_fused_gate_up_silu_type<kMXFP4, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ2_K: launch_fused_gate_up_silu_type<kQ2_K, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ3_K: launch_fused_gate_up_silu_type<kQ3_K, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_K: launch_fused_gate_up_silu_type<kQ4_K, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ4_K_NATIVE: launch_fused_gate_up_silu_type<kQ4_K_NATIVE, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ5_K: launch_fused_gate_up_silu_type<kQ5_K, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kQ6_K: launch_fused_gate_up_silu_type<kQ6_K, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ2_XXS: launch_fused_gate_up_silu_type<kIQ2_XXS, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ2_XS: launch_fused_gate_up_silu_type<kIQ2_XS, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ3_XXS: launch_fused_gate_up_silu_type<kIQ3_XXS, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ1_S: launch_fused_gate_up_silu_type<kIQ1_S, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ3_S: launch_fused_gate_up_silu_type<kIQ3_S, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ2_S: launch_fused_gate_up_silu_type<kIQ2_S, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ4_XS: launch_fused_gate_up_silu_type<kIQ4_XS, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kIQ1_M: launch_fused_gate_up_silu_type<kIQ1_M, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kTQ1_0: launch_fused_gate_up_silu_type<kTQ1_0, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    case kTQ2_0: launch_fused_gate_up_silu_type<kTQ2_0, true>(gate_w, up_w, rows, k, x, tokens, out_stride, out, x_row_ids, stream); return true;
    default: return false;
    }
}

bool fused_moe_down_scatter_f32(std::uint32_t type, const void* w, int rows, int k,
                                const float* x, int tokens, int out_stride, float* out,
                                const std::int32_t* token_ids, const float* weights,
                                hipStream_t stream) {
    if (rows <= 0 || tokens <= 0 || tokens > 8) return false;
    switch (type) {
    case kF32: launch_fused_down_scatter_type<kF32>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kF16: launch_fused_down_scatter_type<kF16>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kBF16: launch_fused_down_scatter_type<kBF16>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ4_0: launch_fused_down_scatter_type<kQ4_0>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ4_1: launch_fused_down_scatter_type<kQ4_1>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ5_1: launch_fused_down_scatter_type<kQ5_1>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ5_0: launch_fused_down_scatter_type<kQ5_0>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ8_0: launch_fused_down_scatter_type<kQ8_0>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ4_NL: launch_fused_down_scatter_type<kIQ4_NL>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kMXFP4: launch_fused_down_scatter_type<kMXFP4>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ2_K: launch_fused_down_scatter_type<kQ2_K>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ3_K: launch_fused_down_scatter_type<kQ3_K>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ4_K: launch_fused_down_scatter_type<kQ4_K>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ4_K_NATIVE: launch_fused_down_scatter_type<kQ4_K_NATIVE>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ5_K: launch_fused_down_scatter_type<kQ5_K>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kQ6_K: launch_fused_down_scatter_type<kQ6_K>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ2_XXS: launch_fused_down_scatter_type<kIQ2_XXS>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ2_XS: launch_fused_down_scatter_type<kIQ2_XS>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ3_XXS: launch_fused_down_scatter_type<kIQ3_XXS>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ1_S: launch_fused_down_scatter_type<kIQ1_S>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ3_S: launch_fused_down_scatter_type<kIQ3_S>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ2_S: launch_fused_down_scatter_type<kIQ2_S>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ4_XS: launch_fused_down_scatter_type<kIQ4_XS>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kIQ1_M: launch_fused_down_scatter_type<kIQ1_M>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kTQ1_0: launch_fused_down_scatter_type<kTQ1_0>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    case kTQ2_0: launch_fused_down_scatter_type<kTQ2_0>(w, rows, k, x, tokens, out_stride, out, token_ids, weights, stream); return true;
    default: return false;
    }
}

// ---------------------------------------------------------------------------
// Int8 activation quantization + RDNA2 dot products for GGML block formats.
// Activations are quantized per 32-value block: x_i ~= sx * xq_i. Weight
// codes stay in their stored nibble/byte layout and feed V_DOT4_I32_I8.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int i8_sdot4(std::uint32_t a, std::uint32_t b, int acc) {
    return __builtin_amdgcn_sdot4(a, b, acc, false);
}

__launch_bounds__(256) __global__ void quantize_x_i8_kernel(
    const float* __restrict__ x, int rows, int k, std::int8_t* __restrict__ xq,
    float* __restrict__ sx, std::int32_t* __restrict__ sumq,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = int(threadIdx.x);
    const int sub = tid >> 3;       // 0..31 blocks per 256-thread block
    const int lane8 = tid & 7;      // 4 floats per lane -> 32-value block
    const int blocks_per_row = k >> 5;
    const int total = rows * blocks_per_row;
    const int block_idx = int(blockIdx.x) * 32 + sub;
    if (block_idx >= total) return;
    const int row = block_idx / blocks_per_row;
    const int blk = block_idx - row * blocks_per_row;
    const float* xp = x + std::uint64_t(row) * k + blk * 32 + lane8 * 4;
    const float4 v = *reinterpret_cast<const float4*>(xp);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1)
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
    const std::uint32_t packed =
        (std::uint32_t(static_cast<std::uint8_t>(static_cast<std::int8_t>(q0)))) |
        (std::uint32_t(static_cast<std::uint8_t>(static_cast<std::int8_t>(q1))) << 8) |
        (std::uint32_t(static_cast<std::uint8_t>(static_cast<std::int8_t>(q2))) << 16) |
        (std::uint32_t(static_cast<std::uint8_t>(static_cast<std::int8_t>(q3))) << 24);
    *reinterpret_cast<std::uint32_t*>(
        xq + std::uint64_t(row) * k + blk * 32 + lane8 * 4) = packed;
    int sum = q0 + q1 + q2 + q3;
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane8 == 0) {
        sx[block_idx] = amax * (1.0f / 127.0f);
        sumq[block_idx] = sum;
    }
}

// Per-lane partial float accumulation for one warp row across NROW weight rows
// and NT token rows. Each lane owns a deterministic slice of every block.
__device__ __forceinline__ std::uint32_t iq4nl_lookup4(std::uint32_t nibs) {
    // Map four 4-bit nibbles (one per byte, low 4 bits) to their IQ4_NL int8 table
    // values packed in byte order, using two register byte-permutes instead of an
    // LDS lookup table (no bank conflicts, no per-block table staging).
    constexpr std::uint32_t t03 = 0xBFAD9881u;   // values 0..3
    constexpr std::uint32_t t47 = 0xF6EADDCFu;   // values 4..7
    constexpr std::uint32_t t811 = 0x26190D01u;  // values 8..11
    constexpr std::uint32_t t1215 = 0x71594535u; // values 12..15
    const std::uint32_t sel = nibs & 0x07070707u;
    const std::uint32_t lo = __builtin_amdgcn_perm(t47, t03, sel);
    const std::uint32_t hi = __builtin_amdgcn_perm(t1215, t811, sel);
    const std::uint32_t mask = ((nibs & 0x08080808u) >> 3) * 0xFFu;
    return lo ^ ((lo ^ hi) & mask);
}


// Expand a 4-bit sign mask to four 0xFF/0x00 bytes (bit j -> byte j).
__device__ __forceinline__ std::uint32_t iq_sign_mask4(unsigned nib) {
    return (((nib & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
}

// Apply a packed byte sign mask to small positive grid bytes, producing signed int8 lanes.
// Every IQ grid byte is >= 1, so (byte ^ 0xFF) + 1 never carries between lanes.
__device__ __forceinline__ std::uint32_t iq_signed_grid4(std::uint32_t bytes,
                                                           std::uint32_t mask) {
    return (bytes ^ mask) + (mask & 0x01010101u);
}

template <std::uint32_t Type, int NT, int NROW, bool X2 = false>
__device__ __forceinline__ void dot4_rows_partial(
    const std::uint8_t* const (&wrow)[NROW], int k, int lane,
    const std::int8_t* const (&xq)[NT], const float* const (&sx)[NT],
    const std::int32_t* const (&sumq)[NT], const std::int8_t* const (&xq2)[NT],
    const float* const (&sx2)[NT], const std::int32_t* const (&sumq2)[NT],
    float (&out)[NROW][NT], const std::uint64_t* __restrict__ iq2_grid,
    const std::uint8_t* __restrict__ iq2_signs,
    const std::uint64_t* __restrict__ iq2_masks) {
#pragma unroll
    for (int r = 0; r < NROW; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) out[r][t] = 0.0f;

    if constexpr (Type == kQ8_0) {
        const int blocks = k >> 5;
        const int ngroups = (blocks + 7) >> 3;
        const int block_local = lane >> 2;
        const int sub = lane & 3;
        for (int g = 0; g < ngroups; ++g) {
            const int b = g * 8 + block_local;
            if (b >= blocks) continue;
            std::uint32_t wc0[NROW], wc1[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 34;
                dw[r] = detail::half_at(blk);
                wc0[r] = detail::load_bytes<std::uint32_t>(blk + 2 + sub * 8);
                wc1[r] = detail::load_bytes<std::uint32_t>(blk + 6 + sub * 8);
            }
            const int off = b * 32 + sub * 8;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::uint32_t x0 =
                    detail::load_bytes<std::uint32_t>(reinterpret_cast<const std::uint8_t*>(xq[t]) + off);
                const std::uint32_t x1 =
                    detail::load_bytes<std::uint32_t>(reinterpret_cast<const std::uint8_t*>(xq[t]) + off + 4);
                const float xscale = sx[t][b];
                std::uint32_t x0b = 0, x1b = 0;
                float xscale2 = 0.0f;
                if constexpr (X2) {
                    x0b = detail::load_bytes<std::uint32_t>(
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + off);
                    x1b = detail::load_bytes<std::uint32_t>(
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + off + 4);
                    xscale2 = sx2[t][b];
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(wc0[r], x0, 0);
                    dp = i8_sdot4(wc1[r], x1, dp);
                    float c = dw[r] * xscale * float(dp);
                    if constexpr (X2) {
                        int dp2 = i8_sdot4(wc0[r], x0b, 0);
                        dp2 = i8_sdot4(wc1[r], x1b, dp2);
                        c += dw[r] * xscale2 * float(dp2);
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kIQ4_NL) {
        // Each lane owns the eight values encoded by four consecutive qs bytes: four low
        // nibbles (block positions 4*sub..+3) and the four matching high nibbles (+16).
        // A 256-entry byte->(low,high) table and two byte permutes replace eight scalar
        // byte-table lookups and bit packing per row.
        const int blocks = k >> 5;
        const int ngroups = (blocks + 7) >> 3;
        const int block_local = lane >> 2;
        const int sub = lane & 3;
        for (int g = 0; g < ngroups; ++g) {
            const int b = g * 8 + block_local;
            if (b >= blocks) continue;
            std::uint32_t cwlo[NROW], cwhi[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 18;
                dw[r] = detail::half_at(blk);
                const std::uint32_t qw =
                    detail::load_bytes<std::uint32_t>(blk + 2 + 4 * sub);
                cwlo[r] = iq4nl_lookup4(qw & 0x0F0F0F0Fu);
                cwhi[r] = iq4nl_lookup4((qw >> 4) & 0x0F0F0F0Fu);
            }
            const int kbase = b * 32 + sub * 4;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::uint8_t* xp =
                    reinterpret_cast<const std::uint8_t*>(xq[t]) + kbase;
                const std::uint32_t xlo = detail::load_bytes<std::uint32_t>(xp);
                const std::uint32_t xhi = detail::load_bytes<std::uint32_t>(xp + 16);
                const float xscale0 = sx[t][b];
                std::uint32_t xlob = 0, xhib = 0;
                float xscale1 = 0.0f;
                if constexpr (X2) {
                    const std::uint8_t* xp2 =
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + kbase;
                    xlob = detail::load_bytes<std::uint32_t>(xp2);
                    xhib = detail::load_bytes<std::uint32_t>(xp2 + 16);
                    xscale1 = sx2[t][b];
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(cwlo[r], xlo, 0);
                    dp = i8_sdot4(cwhi[r], xhi, dp);
                    float c = dw[r] * xscale0 * float(dp);
                    if constexpr (X2) {
                        int dp2 = i8_sdot4(cwlo[r], xlob, 0);
                        dp2 = i8_sdot4(cwhi[r], xhib, dp2);
                        c += dw[r] * xscale1 * float(dp2);
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kQ4_K) {
        const int blocks = k >> 8;
        const int il = lane >> 3;
        const int ir = lane & 7;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t lo[NROW], hi[NROW];
            float d1[NROW], m1[NROW], d2[NROW], m2[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 144;
                const float dall = detail::half_at(blk);
                const float dmin = detail::half_at(blk + 2);
                int sc0, mn0, sc1, mn1;
                detail::scale_min_k4(blk + 4, 2 * il, sc0, mn0);
                detail::scale_min_k4(blk + 4, 2 * il + 1, sc1, mn1);
                d1[r] = dall * float(sc0);
                m1[r] = dmin * float(mn0);
                d2[r] = dall * float(sc1);
                m2[r] = dmin * float(mn1);
                const std::uint32_t q4 = detail::load_bytes<std::uint32_t>(
                    blk + 16 + 32 * il + 4 * ir);
                lo[r] = q4 & 0x0F0F0F0Fu;
                hi[r] = (q4 >> 4) & 0x0F0F0F0Fu;
            }
            const int xb0 = b * 8 + 2 * il;
            const int xb1 = xb0 + 1;
            const int xpos0 = 64 * il + 4 * ir;
            const int xpos1 = xpos0 + 32;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::int8_t* xrow = xq[t] + b * 256;
                const std::uint32_t xlo =
                    detail::load_bytes<std::uint32_t>(reinterpret_cast<const std::uint8_t*>(xrow) + xpos0);
                const std::uint32_t xhi =
                    detail::load_bytes<std::uint32_t>(reinterpret_cast<const std::uint8_t*>(xrow) + xpos1);
                const float s0 = sx[t][xb0];
                const float s1 = sx[t][xb1];
                float s0b = 0.0f, s1b = 0.0f;
                float sum0b = 0.0f, sum1b = 0.0f;
                std::uint32_t xlob = 0, xhib = 0;
                if constexpr (X2) {
                    const std::int8_t* xrow2 = xq2[t] + b * 256;
                    xlob = detail::load_bytes<std::uint32_t>(
                        reinterpret_cast<const std::uint8_t*>(xrow2) + xpos0);
                    xhib = detail::load_bytes<std::uint32_t>(
                        reinterpret_cast<const std::uint8_t*>(xrow2) + xpos1);
                    s0b = sx2[t][xb0];
                    s1b = sx2[t][xb1];
                    sum0b = float(sumq2[t][xb0]);
                    sum1b = float(sumq2[t][xb1]);
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    const int d0 = i8_sdot4(lo[r], xlo, 0);
                    const int d1v = i8_sdot4(hi[r], xhi, 0);
                    float c = d1[r] * s0 * float(d0) + d2[r] * s1 * float(d1v);
                    if (ir == 0) c -= m1[r] * s0 * float(sumq[t][xb0]) +
                                      m2[r] * s1 * float(sumq[t][xb1]);
                    if constexpr (X2) {
                        const int d0b = i8_sdot4(lo[r], xlob, 0);
                        const int d1b = i8_sdot4(hi[r], xhib, 0);
                        float c2 = d1[r] * s0b * float(d0b) + d2[r] * s1b * float(d1b);
                        if (ir == 0) c2 -= m1[r] * s0b * sum0b + m2[r] * s1b * sum1b;
                        c += c2;
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kQ4_K_NATIVE) {
        // Prepacked Q4_K: scales/mins already unpacked to u8, codes unchanged.
        const int blocks = k >> 8;
        const int il = lane >> 3;
        const int ir = lane & 7;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t lo[NROW], hi[NROW];
            float d1[NROW], m1[NROW], d2[NROW], m2[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 148;
                const float dall = detail::half_at(blk);
                const float dmin = detail::half_at(blk + 2);
                d1[r] = dall * float(blk[4 + 2 * il]);
                m1[r] = dmin * float(blk[12 + 2 * il]);
                d2[r] = dall * float(blk[5 + 2 * il]);
                m2[r] = dmin * float(blk[13 + 2 * il]);
                const std::uint32_t q4 = detail::load_bytes<std::uint32_t>(
                    blk + 20 + 32 * il + 4 * ir);
                lo[r] = q4 & 0x0F0F0F0Fu;
                hi[r] = (q4 >> 4) & 0x0F0F0F0Fu;
            }
            const int xb0 = b * 8 + 2 * il;
            const int xb1 = xb0 + 1;
            const int xpos0 = 64 * il + 4 * ir;
            const int xpos1 = xpos0 + 32;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::int8_t* xrow = xq[t] + b * 256;
                const std::uint32_t xlo = detail::load_bytes<std::uint32_t>(
                    reinterpret_cast<const std::uint8_t*>(xrow) + xpos0);
                const std::uint32_t xhi = detail::load_bytes<std::uint32_t>(
                    reinterpret_cast<const std::uint8_t*>(xrow) + xpos1);
                const float s0 = sx[t][xb0];
                const float s1 = sx[t][xb1];
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    const int d0 = i8_sdot4(lo[r], xlo, 0);
                    const int d1v = i8_sdot4(hi[r], xhi, 0);
                    float c = d1[r] * s0 * float(d0) + d2[r] * s1 * float(d1v);
                    if (ir == 0) c -= m1[r] * s0 * float(sumq[t][xb0]) +
                                      m2[r] * s1 * float(sumq[t][xb1]);
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kQ5_K) {
        const int blocks = k >> 8;
        const int il = lane >> 3;
        const int ir = lane & 7;
        const int bit0 = 2 * il;
        const int bit1 = 2 * il + 1;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t lo[NROW], hi[NROW];
            float d1[NROW], m1[NROW], d2[NROW], m2[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 176;
                const float dall = detail::half_at(blk);
                const float dmin = detail::half_at(blk + 2);
                int sc0, mn0, sc1, mn1;
                detail::scale_min_k4(blk + 4, 2 * il, sc0, mn0);
                detail::scale_min_k4(blk + 4, 2 * il + 1, sc1, mn1);
                d1[r] = dall * float(sc0);
                m1[r] = dmin * float(mn0);
                d2[r] = dall * float(sc1);
                m2[r] = dmin * float(mn1);
                const std::uint32_t q4 = detail::load_bytes<std::uint32_t>(
                    blk + 48 + 32 * il + 4 * ir);
                const std::uint32_t qh4 =
                    detail::load_bytes<std::uint32_t>(blk + 16 + 4 * ir);
                std::uint32_t hb0 = qh4 & (0x01010101u << bit0);
                hb0 = (bit0 <= 4) ? (hb0 << (4 - bit0)) : (hb0 >> (bit0 - 4));
                std::uint32_t hb1 = qh4 & (0x01010101u << bit1);
                hb1 = (bit1 <= 4) ? (hb1 << (4 - bit1)) : (hb1 >> (bit1 - 4));
                lo[r] = (q4 & 0x0F0F0F0Fu) | hb0;
                hi[r] = ((q4 >> 4) & 0x0F0F0F0Fu) | hb1;
            }
            const int xb0 = b * 8 + 2 * il;
            const int xb1 = xb0 + 1;
            const int xpos0 = 64 * il + 4 * ir;
            const int xpos1 = xpos0 + 32;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::int8_t* xrow = xq[t] + b * 256;
                const std::uint32_t xlo =
                    detail::load_bytes<std::uint32_t>(reinterpret_cast<const std::uint8_t*>(xrow) + xpos0);
                const std::uint32_t xhi =
                    detail::load_bytes<std::uint32_t>(reinterpret_cast<const std::uint8_t*>(xrow) + xpos1);
                const float s0 = sx[t][xb0];
                const float s1 = sx[t][xb1];
                const float sum0 = float(sumq[t][xb0]);
                const float sum1 = float(sumq[t][xb1]);
                float s0b = 0.0f, s1b = 0.0f, sum0b = 0.0f, sum1b = 0.0f;
                std::uint32_t xlob = 0, xhib = 0;
                if constexpr (X2) {
                    const std::int8_t* xrow2 = xq2[t] + b * 256;
                    xlob = detail::load_bytes<std::uint32_t>(
                        reinterpret_cast<const std::uint8_t*>(xrow2) + xpos0);
                    xhib = detail::load_bytes<std::uint32_t>(
                        reinterpret_cast<const std::uint8_t*>(xrow2) + xpos1);
                    s0b = sx2[t][xb0];
                    s1b = sx2[t][xb1];
                    sum0b = float(sumq2[t][xb0]);
                    sum1b = float(sumq2[t][xb1]);
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    const int d0 = i8_sdot4(lo[r], xlo, 0);
                    const int d1v = i8_sdot4(hi[r], xhi, 0);
                    float c = d1[r] * s0 * float(d0) + d2[r] * s1 * float(d1v);
                    if (ir == 0) c -= m1[r] * s0 * sum0 + m2[r] * s1 * sum1;
                    if constexpr (X2) {
                        const int d0b = i8_sdot4(lo[r], xlob, 0);
                        const int d1b = i8_sdot4(hi[r], xhib, 0);
                        float c2 = d1[r] * s0b * float(d0b) + d2[r] * s1b * float(d1b);
                        if (ir == 0) c2 -= m1[r] * s0b * sum0b + m2[r] * s1b * sum1b;
                        c += c2;
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kQ6_K) {
        const int blocks = k >> 8;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int c = lane + pass * 32;
            const int g = c >> 2;
            const int kk = c & 3;
            const int ip = g >> 3;
            const int h = g & 7;
            const int ql_off = 64 * ip + ((h & 2) ? 32 : 0) + (h & 1) * 16 + 4 * kk;
            const int qh_off = 32 * ip + (h & 1) * 16 + 4 * kk;
            const int shift = (h >= 4 ? 4 : 0) + ((h & 2) ? 2 : 0);
            const bool high_nibble = (h >= 4);
            const int xb_rel = c >> 3;
            const int xpos = c * 4;
            for (int b = 0; b < blocks; ++b) {
                std::uint32_t codes[NROW];
                float sw[NROW];
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 210;
                    const std::uint32_t qlb =
                        detail::load_bytes<std::uint32_t>(blk + ql_off);
                    const std::uint32_t nib =
                        high_nibble ? ((qlb >> 4) & 0x0F0F0F0Fu)
                                    : (qlb & 0x0F0F0F0Fu);
                    const std::uint32_t qhb =
                        detail::load_bytes<std::uint32_t>(blk + 128 + qh_off);
                    const std::uint32_t hb =
                        ((qhb >> shift) & 0x03030303u) << 4;
                    // Convert the unsigned 6-bit code q (0..63) to signed q-32 (-32..31)
                    // bytewise: XOR maps q<->-q range into 0..63; sign-extending bit5 turns
                    // codes >=32 into negative int8 values for V_DOT4_I32_I8.
                    std::uint32_t sgn = (nib | hb) ^ 0x20202020u;
                    sgn |= ((sgn & 0x20202020u) << 2) | ((sgn & 0x20202020u) << 1);
                    codes[r] = sgn;
                    const std::int8_t* sc =
                        reinterpret_cast<const std::int8_t*>(blk + 192);
                    sw[r] = detail::half_at(blk + 208) * float(sc[g]);
                }
                const int xb = b * 8 + xb_rel;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xq[t] == nullptr) continue;
                    const std::uint32_t x4 = detail::load_bytes<std::uint32_t>(
                        reinterpret_cast<const std::uint8_t*>(xq[t]) + b * 256 + xpos);
                    const float xscale = sx[t][xb];
                    std::uint32_t x4b = 0;
                    float xscale2 = 0.0f;
                    if constexpr (X2) {
                        x4b = detail::load_bytes<std::uint32_t>(
                            reinterpret_cast<const std::uint8_t*>(xq2[t]) + b * 256 + xpos);
                        xscale2 = sx2[t][xb];
                    }
#pragma unroll
                    for (int r = 0; r < NROW; ++r) {
                        const int dp = i8_sdot4(codes[r], x4, 0);
                        float v = sw[r] * xscale * float(dp);
                        if constexpr (X2) {
                            const int dp2 = i8_sdot4(codes[r], x4b, 0);
                            v += sw[r] * xscale2 * float(dp2);
                        }
                        out[r][t] += v;
                    }
                }
            }
        }
    } else if constexpr (Type == kIQ3_XXS) {
        // Each lane owns one 8-value group (0..3) of one 32-value slice (0..7):
        // two 4-value grid entries decoded through kIq3xxsGrid with the slice's
        // sign byte; the shared slice scale is d*(0.5+aux>>28)*0.5.
        const int blocks = k >> 8;
        const int group = lane >> 3;   // 8-value group within the 32-value slice
        const int slice = lane & 7;    // 32-value slice == activation block
        const int kbase_in_block = 32 * slice + 8 * group;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t code_lo[NROW], code_hi[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 98;
                const float d0 = detail::half_at(blk);
                const std::uint32_t aux =
                    detail::load_bytes<std::uint32_t>(blk + 66 + 4 * slice);
                const std::uint32_t signs = iq2_signs[(aux >> (7 * group)) & 127u];
                const auto* grid32 = reinterpret_cast<const std::uint32_t*>(iq2_grid);
                const std::uint32_t grid0 =
                    grid32[blk[2 + 8 * slice + 2 * group]];
                const std::uint32_t grid1 =
                    grid32[blk[3 + 8 * slice + 2 * group]];
                dw[r] = d0 * (0.5f + float(aux >> 28)) * 0.5f;
                auto decode4 = [](std::uint32_t grid, std::uint32_t nib) {
                    const std::uint32_t mask =
                        ((nib * 0x00204081u) & 0x01010101u) * 0xFFu;
                    return (grid ^ mask) + (mask & 0x01010101u);
                };
                code_lo[r] = decode4(grid0, signs & 0xFu);
                code_hi[r] = decode4(grid1, (signs >> 4) & 0xFu);
            }
            const int xpos = b * 256 + kbase_in_block;
            const int xb = b * 8 + slice;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::uint8_t* xp = reinterpret_cast<const std::uint8_t*>(xq[t]) + xpos;
                const std::uint32_t x0 = detail::load_bytes<std::uint32_t>(xp);
                const std::uint32_t x1 = detail::load_bytes<std::uint32_t>(xp + 4);
                const float xscale = sx[t][xb];
                std::uint32_t x0b = 0, x1b = 0;
                float xscale2 = 0.0f;
                if constexpr (X2) {
                    const std::uint8_t* xp2 =
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + xpos;
                    x0b = detail::load_bytes<std::uint32_t>(xp2);
                    x1b = detail::load_bytes<std::uint32_t>(xp2 + 4);
                    xscale2 = sx2[t][xb];
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(code_lo[r], x0, 0);
                    dp = i8_sdot4(code_hi[r], x1, dp);
                    float c = dw[r] * xscale * float(dp);
                    if constexpr (X2) {
                        int dp2 = i8_sdot4(code_lo[r], x0b, 0);
                        dp2 = i8_sdot4(code_hi[r], x1b, dp2);
                        c += dw[r] * xscale2 * float(dp2);
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kIQ2_XXS) {
        // IQ2_XXS grid codes are Â±{8,25,43} (exact int8 values) scaled by one FP32 group
        // scale d = d0*(0.5+scale4)*0.25 per 32-value block. Unpack each lane's 8 codes to
        // two int8x4 words, then dot with the quantized activation block through sdot4.
        const int blocks = k >> 8;
        const int part = lane >> 3;  // 8-value sub-block within a 32-value group
        const int ib = lane & 7;     // 32-value group within the 256-value superblock
        const int kbase_in_block = 32 * ib + 8 * part;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t code_lo[NROW], code_hi[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 66;
                const float d0 = detail::half_at(blk);
                const std::uint8_t* q2 = blk + 2 + 8 * ib;
                const std::uint32_t aux32 = detail::load_bytes<std::uint32_t>(q2 + 4);
                dw[r] = d0 * (0.5f + float(aux32 >> 28)) * 0.25f;
                const std::uint64_t grid = iq2_grid[q2[part]];
                const std::uint32_t signs =
                    iq2_signs[(aux32 >> (7 * part)) & 127u];
                auto signed_bytes = [](std::uint32_t bytes, std::uint32_t nibble) {
                    std::uint32_t mask =
                        ((nibble * 0x00204081u) & 0x01010101u) * 0xFFu;
                    // Every grid byte is in {8,25,43}, so (~g + 1) per byte never carries
                    // into the neighbouring byte.
                    return (bytes ^ mask) + (mask & 0x01010101u);
                };
                code_lo[r] = signed_bytes(static_cast<std::uint32_t>(grid), signs & 0xFu);
                code_hi[r] = signed_bytes(static_cast<std::uint32_t>(grid >> 32),
                                          (signs >> 4) & 0xFu);
            }
            const int xpos = b * 256 + kbase_in_block;
            const int xb = b * 8 + ib;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const auto* xbptr =
                    reinterpret_cast<const std::uint8_t*>(xq[t]) + xpos;
                const std::uint32_t x0 = detail::load_bytes<std::uint32_t>(xbptr);
                const std::uint32_t x1 = detail::load_bytes<std::uint32_t>(xbptr + 4);
                const float xscale = sx[t][xb];
                std::uint32_t x0b = 0, x1b = 0;
                float xscale2 = 0.0f;
                if constexpr (X2) {
                    const auto* xbptr2 =
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + xpos;
                    x0b = detail::load_bytes<std::uint32_t>(xbptr2);
                    x1b = detail::load_bytes<std::uint32_t>(xbptr2 + 4);
                    xscale2 = sx2[t][xb];
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(code_lo[r], x0, 0);
                    dp = i8_sdot4(code_hi[r], x1, dp);
                    float v = dw[r] * xscale * float(dp);
                    if constexpr (X2) {
                        int dp2 = i8_sdot4(code_lo[r], x0b, 0);
                        dp2 = i8_sdot4(code_hi[r], x1b, dp2);
                        v += dw[r] * xscale2 * float(dp2);
                    }
                    out[r][t] += v;
                }
            }
        }
    } else if constexpr (Type == kIQ2_XS) {
        const int blocks = k >> 8;
        const int part = lane >> 3;
        const int ib = lane & 7;
        const int kbase_in_block = 32 * ib + 8 * part;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t code_lo[NROW], code_hi[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 74;
                const float d0 = detail::half_at(blk);
                const std::uint16_t q2 = detail::load_bytes<std::uint16_t>(
                    blk + 2 + 8 * ib + 2 * part);
                const std::uint8_t sc = blk[66 + ib];
                dw[r] = d0 * (0.5f + float((sc >> (4 * (part >> 1))) & 0xFu));
                const std::uint64_t grid = iq2_grid[q2 & 511u];
                const std::uint64_t mask = iq2_masks[q2 >> 9];
                const std::uint32_t glo = static_cast<std::uint32_t>(grid);
                const std::uint32_t ghi = static_cast<std::uint32_t>(grid >> 32);
                const std::uint32_t mlo = static_cast<std::uint32_t>(mask);
                const std::uint32_t mhi = static_cast<std::uint32_t>(mask >> 32);
                code_lo[r] = (glo ^ mlo) + (mlo & 0x01010101u);
                code_hi[r] = (ghi ^ mhi) + (mhi & 0x01010101u);
            }
            const int xpos = b * 256 + kbase_in_block;
            const int xb = b * 8 + ib;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const std::uint8_t* xp =
                    reinterpret_cast<const std::uint8_t*>(xq[t]) + xpos;
                const std::uint64_t xw = *reinterpret_cast<const std::uint64_t*>(xp);
                const std::uint32_t x0 = static_cast<std::uint32_t>(xw);
                const std::uint32_t x1 = static_cast<std::uint32_t>(xw >> 32);
                const float xscale0 = sx[t][xb] * 0.25f;
                std::uint32_t x0b = 0, x1b = 0;
                float xscale1 = 0.0f;
                if constexpr (X2) {
                    const std::uint8_t* xp2 =
                        reinterpret_cast<const std::uint8_t*>(xq2[t]) + xpos;
                    const std::uint64_t xw2 = *reinterpret_cast<const std::uint64_t*>(xp2);
                    x0b = static_cast<std::uint32_t>(xw2);
                    x1b = static_cast<std::uint32_t>(xw2 >> 32);
                    xscale1 = sx2[t][xb] * 0.25f;
                }
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(code_lo[r], x0, 0);
                    dp = i8_sdot4(code_hi[r], x1, dp);
                    float c = dw[r] * xscale0 * float(dp);
                    if constexpr (X2) {
                        int dp2 = i8_sdot4(code_lo[r], x0b, 0);
                        dp2 = i8_sdot4(code_hi[r], x1b, dp2);
                        c += dw[r] * xscale1 * float(dp2);
                    }
                    out[r][t] += c;
                }
            }
        }
    } else if constexpr (Type == kIQ3_S) {
        const int blocks = k >> 8;
        const int s = lane >> 2;
        const int sub = lane & 3;
        const int xpos_in_block = 8 * lane;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t code_lo[NROW], code_hi[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 110;
                const int qh = blk[66 + s];
                const int g0 = 2 * sub;
                const int n0 = blk[2 + 8 * s + g0] | (((qh >> g0) & 1) << 8);
                const int n1 = blk[2 + 8 * s + g0 + 1] | (((qh >> (g0 + 1)) & 1) << 8);
                const std::uint32_t grid0 = reinterpret_cast<const std::uint32_t*>(iq2_grid)[n0];
                const std::uint32_t grid1 = reinterpret_cast<const std::uint32_t*>(iq2_grid)[n1];
                const unsigned sign_byte = blk[74 + 4 * s + sub];
                dw[r] = detail::half_at(blk) *
                         float(1 + 2 * ((blk[106 + (s >> 1)] >> (4 * (s & 1))) & 15));
                code_lo[r] = iq_signed_grid4(grid0, iq_sign_mask4(sign_byte & 0xFu));
                code_hi[r] = iq_signed_grid4(grid1, iq_sign_mask4(sign_byte >> 4));
            }
            const int xpos = b * 256 + xpos_in_block;
            const int xb = b * 8 + s;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const auto* xp =
                    reinterpret_cast<const std::uint8_t*>(xq[t]) + xpos;
                const std::uint32_t x0 = detail::load_bytes<std::uint32_t>(xp);
                const std::uint32_t x1 = detail::load_bytes<std::uint32_t>(xp + 4);
                const float xscale = sx[t][xb];
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(code_lo[r], x0, 0);
                    dp = i8_sdot4(code_hi[r], x1, dp);
                    out[r][t] += dw[r] * xscale * float(dp);
                }
            }
        }
    } else if constexpr (Type == kIQ2_S) {
        const int blocks = k >> 8;
        const int s = lane >> 2;
        const int lb = lane & 3;
        const int xpos_in_block = 8 * lane;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t code_lo[NROW], code_hi[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 82;
                const int qh = blk[66 + s];
                const int gi = blk[2 + 4 * s + lb] | ((qh << (8 - 2 * lb)) & 0x300);
                const std::uint64_t grid = iq2_grid[gi];
                const unsigned sign_byte = blk[34 + 4 * s + lb];
                const unsigned sc = blk[74 + s];
                dw[r] = detail::half_at(blk) *
                         (0.5f + float(lb < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
                code_lo[r] = iq_signed_grid4(static_cast<std::uint32_t>(grid),
                                              iq_sign_mask4(sign_byte & 0xFu));
                code_hi[r] = iq_signed_grid4(static_cast<std::uint32_t>(grid >> 32),
                                              iq_sign_mask4(sign_byte >> 4));
            }
            const int xpos = b * 256 + xpos_in_block;
            const int xb = b * 8 + s;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const auto* xp =
                    reinterpret_cast<const std::uint8_t*>(xq[t]) + xpos;
                const std::uint32_t x0 = detail::load_bytes<std::uint32_t>(xp);
                const std::uint32_t x1 = detail::load_bytes<std::uint32_t>(xp + 4);
                const float xscale = sx[t][xb];
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(code_lo[r], x0, 0);
                    dp = i8_sdot4(code_hi[r], x1, dp);
                    out[r][t] += dw[r] * xscale * float(dp);
                }
            }
        }
    } else if constexpr (Type == kIQ4_XS) {
        const int blocks = k >> 8;
        const int s = lane >> 2;
        const int lb = lane & 3;
        const int xpos_in_block = 8 * lane;
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t code_lo[NROW], code_hi[NROW];
            float dw[NROW];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const std::uint8_t* blk = wrow[r] + std::uint64_t(b) * 136;
                const unsigned sh = detail::load_bytes<std::uint16_t>(blk + 2);
                const unsigned ls =
                    ((unsigned(blk[4 + (s >> 1)]) >> (4 * (s & 1))) & 15u) |
                    (((sh >> (2 * s)) & 3u) << 4);
                dw[r] = detail::half_at(blk) * float(int(ls) - 32);
                const std::uint8_t* qp = blk + 8 + 16 * s + 8 * (lb & 1);
                std::uint32_t w0 = detail::load_bytes<std::uint32_t>(qp);
                std::uint32_t w1 = detail::load_bytes<std::uint32_t>(qp + 4);
                if (lb >= 2) {
                    w0 = (w0 >> 4) & 0x0F0F0F0Fu;
                    w1 = (w1 >> 4) & 0x0F0F0F0Fu;
                } else {
                    w0 &= 0x0F0F0F0Fu;
                    w1 &= 0x0F0F0F0Fu;
                }
                code_lo[r] = iq4nl_lookup4(w0);
                code_hi[r] = iq4nl_lookup4(w1);
            }
            const int xpos = b * 256 + xpos_in_block;
            const int xb = b * 8 + s;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xq[t] == nullptr) continue;
                const auto* xp =
                    reinterpret_cast<const std::uint8_t*>(xq[t]) + xpos;
                const std::uint32_t x0 = detail::load_bytes<std::uint32_t>(xp);
                const std::uint32_t x1 = detail::load_bytes<std::uint32_t>(xp + 4);
                const float xscale = sx[t][xb];
#pragma unroll
                for (int r = 0; r < NROW; ++r) {
                    int dp = i8_sdot4(code_lo[r], x0, 0);
                    dp = i8_sdot4(code_hi[r], x1, dp);
                    out[r][t] += dw[r] * xscale * float(dp);
                }
            }
        }
    }
}

template <std::uint32_t Type, int NT, bool X2 = false, bool GeGLU = false, int RPW = 2>
__launch_bounds__(256) __global__ void grouped_gate_up_silu_i8_kernel(
    const std::uint8_t* const* __restrict__ wg_ptrs,
    const std::uint8_t* const* __restrict__ wu_ptrs,
    const int* __restrict__ counts, const int* __restrict__ slot_offsets, int n_experts,
    int rows, int k, const std::int8_t* __restrict__ xq, const float* __restrict__ sx,
    const std::int32_t* __restrict__ sumq, const std::int8_t* __restrict__ xq2,
    const float* __restrict__ sx2, const std::int32_t* __restrict__ sumq2, int x_tokens,
    const int* __restrict__ x_row_ids, int out_stride, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int expert = int(blockIdx.y);
    if (expert >= n_experts) return;
    const int count = counts[expert];
    if (count <= 0) return;
    const int route_base = slot_offsets[expert];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // RPW output rows (gate+up each) per warp: one x load feeds 2*RPW weight rows.
    const int row0 = (int(blockIdx.x) * 8 + warp) * RPW;
    bool row_ok[RPW];
    const std::uint8_t* wg = wg_ptrs[expert];
    const std::uint8_t* wu = wu_ptrs[expert];
    constexpr int kBlockElems = IsBlock32<Type>::value ? 32 : 256;
    const std::uint64_t row_bytes =
        std::uint64_t(k / kBlockElems) * BlockBytes<Type>::value;
    const std::uint8_t* wrows[2 * RPW];
#pragma unroll
    for (int rp = 0; rp < RPW; ++rp) {
        row_ok[rp] = row0 + rp < rows;
        const int rr = row_ok[rp] ? row0 + rp : rows - 1;
        wrows[2 * rp] = wg + std::uint64_t(rr) * row_bytes;
        wrows[2 * rp + 1] = wu + std::uint64_t(rr) * row_bytes;
    }
    // IQ2_XXS grid/sign tables are read with per-lane indices. Mirror the small read-only
    // tables into shared memory once per workgroup instead of issuing divergent constant-cache
    // reads in every row/token superblock (UnhobbleX-style per-worker shadow of read-only state).
    constexpr int kGridN =
        Type == kIQ2_XS ? 512 : ((Type == kIQ2_XXS || Type == kIQ3_XXS) ? 256 : 1);
    constexpr int kSignN =
        (Type == kIQ2_XS || Type == kIQ2_XXS || Type == kIQ3_XXS) ? 128 : 1;
    __shared__ std::uint64_t s_iq2_grid[kGridN];
    __shared__ std::uint8_t s_iq2_signs[kSignN];
    __shared__ std::uint64_t s_iq2_masks[Type == kIQ2_XS ? 128 : 1];
    if constexpr (Type == kIQ2_XXS) {
        s_iq2_grid[tid] = kIq2xxsGrid[tid];
        if (tid < 128) s_iq2_signs[tid] = kSignsIq2xs[tid];
    } else if constexpr (Type == kIQ2_XS) {
        for (int i = tid; i < 512; i += 256) s_iq2_grid[i] = kIq2xsGrid[i];
        if (tid < 128) {
            const std::uint32_t signs = kSignsIq2xs[tid];
            const std::uint32_t mlo =
                (((signs & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
            const std::uint32_t mhi =
                ((((signs >> 4) & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
            s_iq2_masks[tid] = std::uint64_t(mlo) | (std::uint64_t(mhi) << 32);
        }
    } else if constexpr (Type == kIQ3_XXS) {
        if (tid < 256)
            reinterpret_cast<std::uint32_t*>(s_iq2_grid)[tid] = kIq3xxsGrid[tid];
        if (tid < 128) s_iq2_signs[tid] = kSignsIq2xs[tid];
    }
    if constexpr (Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ3_XXS ||
                  Type == kIQ4_NL)
        __syncthreads();
    const int sb_per_row = k >> 5;
    for (int t0 = 0; t0 < count; t0 += NT) {
        const std::int8_t* xqt[NT];
        const float* sxt[NT];
        const std::int32_t* sqt[NT];
        const std::int8_t* xqt2[NT];
        const float* sxt2[NT];
        const std::int32_t* sqt2[NT];
        int out_route[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int local = t0 + t;
            if (local < count) {
                const int route = route_base + local;
                out_route[t] = route;
                int tok = x_row_ids ? x_row_ids[route] : 0;
                if (tok < 0 || tok >= x_tokens) tok = 0;
                xqt[t] = xq + std::uint64_t(tok) * k;
                sxt[t] = sx + std::uint64_t(tok) * sb_per_row;
                sqt[t] = sumq + std::uint64_t(tok) * sb_per_row;
                xqt2[t] = X2 ? (xq2 + std::uint64_t(tok) * k) : nullptr;
                sxt2[t] = X2 ? (sx2 + std::uint64_t(tok) * sb_per_row) : nullptr;
                sqt2[t] = X2 ? (sumq2 + std::uint64_t(tok) * sb_per_row) : nullptr;
            } else {
                out_route[t] = 0;
                xqt[t] = nullptr;
                sxt[t] = nullptr;
                sqt[t] = nullptr;
                xqt2[t] = nullptr;
                sxt2[t] = nullptr;
                sqt2[t] = nullptr;
            }
        }
        float acc[2 * RPW][NT];
        dot4_rows_partial<Type, NT, 2 * RPW, X2>(wrows, k, lane, xqt, sxt, sqt, xqt2,
                                                 sxt2, sqt2, acc, s_iq2_grid, s_iq2_signs,
                                                 s_iq2_masks);
#pragma unroll
        for (int rp = 0; rp < RPW; ++rp) {
            if (!row_ok[rp]) continue;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xqt[t] == nullptr) continue;
                const float sg = warp_sum_32(acc[2 * rp][t]);
                const float su = warp_sum_32(acc[2 * rp + 1][t]);
                if (lane == 0) {
                    float actv;
                    if constexpr (GeGLU) {
                        const float g3 = sg * sg * sg;
                        const float inner = 0.7978845608028654f * (sg + 0.044715f * g3);
                        actv = 0.5f * sg * (1.0f + tanhf(inner));
                    } else {
                        actv = silu_f32(sg);
                    }
                    out[std::uint64_t(out_route[t]) * out_stride + row0 + rp] = actv * su;
                }
            }
        }
    }
}

template <std::uint32_t Type, int NT, bool X2 = false>
__launch_bounds__(256) __global__ void grouped_down_i8_kernel(
    const std::uint8_t* const* __restrict__ w_ptrs, const int* __restrict__ counts,
    const int* __restrict__ slot_offsets, int n_experts, int rows, int k,
    const std::int8_t* __restrict__ xq, const float* __restrict__ sx,
    const std::int32_t* __restrict__ sumq, const std::int8_t* __restrict__ xq2,
    const float* __restrict__ sx2, const std::int32_t* __restrict__ sumq2,
    float* __restrict__ out, int out_stride, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int expert = int(blockIdx.y);
    if (expert >= n_experts) return;
    const int count = counts[expert];
    if (count <= 0) return;
    const int route_base = slot_offsets[expert];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int NROW = 4;
    const int row0 = (int(blockIdx.x) * 8 + warp) * NROW;
    const std::uint8_t* w = w_ptrs[expert];
    constexpr int kBlockElems = IsBlock32<Type>::value ? 32 : 256;
    const std::uint64_t row_bytes =
        std::uint64_t(k / kBlockElems) * BlockBytes<Type>::value;
    bool row_ok[NROW];
    const std::uint8_t* wrows[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        row_ok[r] = row0 + r < rows;
        const int rr = row_ok[r] ? row0 + r : rows - 1;
        wrows[r] = w + std::uint64_t(rr) * row_bytes;
    }
    constexpr int kGridN =
        Type == kIQ2_XS ? 512 : ((Type == kIQ2_XXS || Type == kIQ3_XXS) ? 256 : 1);
    constexpr int kSignN =
        (Type == kIQ2_XS || Type == kIQ2_XXS || Type == kIQ3_XXS) ? 128 : 1;
    __shared__ std::uint64_t s_iq2_grid[kGridN];
    __shared__ std::uint8_t s_iq2_signs[kSignN];
    __shared__ std::uint64_t s_iq2_masks[Type == kIQ2_XS ? 128 : 1];
    if constexpr (Type == kIQ2_XXS) {
        s_iq2_grid[tid] = kIq2xxsGrid[tid];
        if (tid < 128) s_iq2_signs[tid] = kSignsIq2xs[tid];
    } else if constexpr (Type == kIQ2_XS) {
        for (int i = tid; i < 512; i += 256) s_iq2_grid[i] = kIq2xsGrid[i];
        if (tid < 128) {
            const std::uint32_t signs = kSignsIq2xs[tid];
            const std::uint32_t mlo =
                (((signs & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
            const std::uint32_t mhi =
                ((((signs >> 4) & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
            s_iq2_masks[tid] = std::uint64_t(mlo) | (std::uint64_t(mhi) << 32);
        }
    } else if constexpr (Type == kIQ3_XXS) {
        if (tid < 256)
            reinterpret_cast<std::uint32_t*>(s_iq2_grid)[tid] = kIq3xxsGrid[tid];
        if (tid < 128) s_iq2_signs[tid] = kSignsIq2xs[tid];
    }
    if constexpr (Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ3_XXS ||
                  Type == kIQ4_NL)
        __syncthreads();
    const int sb_per_row = k >> 5;
    for (int t0 = 0; t0 < count; t0 += NT) {
        const std::int8_t* xqt[NT];
        const float* sxt[NT];
        const std::int32_t* sqt[NT];
        const std::int8_t* xqt2[NT];
        const float* sxt2[NT];
        const std::int32_t* sqt2[NT];
        int out_route[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int local = t0 + t;
            if (local < count) {
                const int route = route_base + local;
                out_route[t] = route;
                xqt[t] = xq + std::uint64_t(route) * k;
                sxt[t] = sx + std::uint64_t(route) * sb_per_row;
                sqt[t] = sumq + std::uint64_t(route) * sb_per_row;
                xqt2[t] = X2 ? (xq2 + std::uint64_t(route) * k) : nullptr;
                sxt2[t] = X2 ? (sx2 + std::uint64_t(route) * sb_per_row) : nullptr;
                sqt2[t] = X2 ? (sumq2 + std::uint64_t(route) * sb_per_row) : nullptr;
            } else {
                out_route[t] = 0;
                xqt[t] = nullptr;
                sxt[t] = nullptr;
                sqt[t] = nullptr;
                xqt2[t] = nullptr;
                sxt2[t] = nullptr;
                sqt2[t] = nullptr;
            }
        }
        float acc[NROW][NT];
        dot4_rows_partial<Type, NT, NROW, X2>(wrows, k, lane, xqt, sxt, sqt, xqt2, sxt2,
                                              sqt2, acc, s_iq2_grid, s_iq2_signs, s_iq2_masks);
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
            if (!row_ok[r]) continue;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xqt[t] == nullptr) continue;
                const float sum = warp_sum_32(acc[r][t]);
                if (lane == 0)
                    out[std::uint64_t(out_route[t]) * out_stride + row0 + r] = sum;
            }
        }
    }
}

// Expert-grouped, LDS-tiled i8 MoE prefill kernels. Each workgroup decodes a 256-wide K
// slice of one expert's gate/up (or down) rows into int8 codes + FP32 scales once and reuses
// it across up to NT routes of that expert. Warps own contiguous route subsets so warps past
// the expert's active route count skip the dot loop while still participating in the shared
// staging barriers. IQ2_XS codes use the stored 9-bit grid / 7-bit sign fields via the same
// signed-byte formula as dot4_rows_partial; IQ4_NL nibbles use the stored 16-entry code table.
__device__ __forceinline__ std::uint32_t iq2xs_signed_bytes(std::uint32_t bytes,
                                                             std::uint32_t nibble) {
    const std::uint32_t mask = ((nibble * 0x00204081u) & 0x01010101u) * 0xFFu;
    return (bytes ^ mask) + (mask & 0x01010101u);
}

template <std::uint32_t Type, int NT, bool LoopTiles, bool GeGLU = true>
__launch_bounds__(256) __global__ void grouped_gate_up_geglu_i8_tiled_kernel(
    const std::uint8_t* const* __restrict__ wg_ptrs,
    const std::uint8_t* const* __restrict__ wu_ptrs,
    const int* __restrict__ counts, const int* __restrict__ slot_offsets, int n_experts,
    int rows, int k, const std::int8_t* __restrict__ xq, const float* __restrict__ sx,
    int x_tokens, const int* __restrict__ x_row_ids, int out_stride, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    static_assert(Type == kIQ2_XS || Type == kIQ3_XXS,
                  "grouped gate/up tiled kernel: IQ2_XS or IQ3_XXS");
    static_assert(NT == 16 || NT == 32 || NT == 48 || NT == 64,
                  "grouped gate/up tiled kernel: NT 16, 32, 48 or 64");
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int RT = 16;          // row pairs (gate row + matching up row) per block
    constexpr int RPW = NT / 8;     // routes owned by each of the 8 warps (2 or 4)
    constexpr int NJ = RPW / 2;     // route columns computed per thread (1 or 2)
    constexpr int kRowStride = 272; // 256 int8 codes + 16 B pad (bank-conflict-free rows)
    constexpr int kScaleStride = 17;
    const int expert = int(blockIdx.y);
    if (expert >= n_experts) return;
    const int count = counts[expert];
    if (count <= 0 || int(blockIdx.z) * NT >= count) return;
    const int route_base = slot_offsets[expert];
    const int row_base = int(blockIdx.x) * RT;
    if (row_base >= rows) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pair = lane & 15; // row pair in tile
    const int half = lane >> 4; // route offset within a pair of routes
    const int warp_route0 = warp * RPW;
    __shared__ __align__(16) std::int8_t sw[2 * RT * kRowStride];
    __shared__ __align__(16) float sws[2 * RT * kScaleStride];
    __shared__ __align__(16) std::int8_t sxq[NT * kRowStride];
    __shared__ __align__(16) float sxs[NT * 9];
    __shared__ __align__(16) std::uint64_t s_grid[Type == kIQ2_XS ? 512 : 1];
    __shared__ __align__(16) std::uint32_t s_grid3[Type == kIQ3_XXS ? 256 : 1];
    __shared__ __align__(16) std::uint8_t s_signs[Type == kIQ3_XXS ? 128 : 1];
    __shared__ int s_xtok[NT];
    if constexpr (Type == kIQ2_XS) {
        for (int i = tid; i < 512; i += 256) s_grid[i] = kIq2xsGrid[i];
    } else {
        for (int i = tid; i < 256; i += 256) s_grid3[i] = kIq3xxsGrid[i];
        if (tid < 128) s_signs[tid] = kSignsIq2xs[tid];
    }
    __syncthreads();

    const std::uint8_t* wg = wg_ptrs[expert];
    const std::uint8_t* wu = wu_ptrs[expert];
    const int nblocks = k >> 8;
    const std::uint64_t row_bytes =
        std::uint64_t(nblocks) * (Type == kIQ3_XXS ? 98ull : 74ull);
    const int rp = row_base + pair;
    const bool rp_ok = rp < rows;
    int route_tile = int(blockIdx.z) * NT;
    for (;;) {
        const int rem_routes = count - route_tile;
        if (tid < NT) {
            int xt = 0;
            const int local = route_tile + tid;
            if (local < count) {
                const int route = route_base + local;
                xt = x_row_ids ? x_row_ids[route] : 0;
                if (xt < 0 || xt >= x_tokens) xt = 0;
            }
            s_xtok[tid] = xt;
        }
        float ag[NJ];
        float au[NJ];
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            ag[j] = 0.0f;
            au[j] = 0.0f;
        }
        __syncthreads();
        for (int kb = 0; kb < nblocks; ++kb) {
        constexpr int kChunks = NT * 16;
        constexpr int kChunkIters = (kChunks + 255) / 256;
        uint4 xv[kChunkIters];
#pragma unroll
        for (int it = 0; it < kChunkIters; ++it) {
            const int idx = tid + it * 256;
            if (idx < kChunks) {
                const int sr = idx >> 4;
                const int chunk = idx & 15;
                const int local = route_tile + sr;
                if (local < count) {
                    xv[it] = *reinterpret_cast<const uint4*>(
                        xq + std::uint64_t(s_xtok[sr]) * k + kb * 256 + chunk * 16);
                } else {
                    xv[it] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
#pragma unroll
        for (int it = 0; it < kChunkIters; ++it) {
            const int idx = tid + it * 256;
            if (idx < kChunks) {
                const int sr = idx >> 4;
                const int chunk = idx & 15;
                *reinterpret_cast<uint4*>(sxq + sr * kRowStride + chunk * 16) = xv[it];
            }
        }
        constexpr int kScales = NT * 8;
        constexpr int kScaleIters = (kScales + 255) / 256;
        float scv[kScaleIters];
#pragma unroll
        for (int it = 0; it < kScaleIters; ++it) {
            const int idx = tid + it * 256;
            float sc = 0.0f;
            if (idx < kScales) {
                const int sr = idx >> 3;
                if (route_tile + sr < count)
                    sc = sx[std::uint64_t(s_xtok[sr]) * nblocks * 8 + kb * 8 + (idx & 7)];
            }
            scv[it] = sc;
        }
#pragma unroll
        for (int it = 0; it < kScaleIters; ++it) {
            const int idx = tid + it * 256;
            if (idx < kScales) sxs[(idx >> 3) * 9 + (idx & 7)] = scv[it];
        }
        if constexpr (Type == kIQ2_XS) {
            std::uint16_t q2v[4];
            float d0v[4];
            std::uint8_t scbv[4];
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int row_local = warp * 4 + ri;
                const bool is_up = row_local >= RT;
                const int rpair = is_up ? row_local - RT : row_local;
                int gr = row_base + rpair;
                if (gr >= rows) gr = rows - 1;
                const std::uint8_t* blk =
                    (is_up ? wu : wg) + std::uint64_t(gr) * row_bytes +
                    std::uint64_t(kb) * 74ull;
                q2v[ri] = detail::load_bytes<std::uint16_t>(blk + 2 + 2 * lane);
                d0v[ri] = detail::half_at(blk);
                scbv[ri] = (lane < 16) ? blk[66 + (lane >> 1)] : std::uint8_t(0);
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const std::uint16_t q2 = q2v[ri];
                const std::uint32_t idx = q2 >> 9;
                const std::uint32_t signs =
                    idx | (static_cast<std::uint32_t>(__builtin_parity(idx)) << 7);
                const std::uint64_t grid = s_grid[q2 & 511u];
                const std::uint32_t lo =
                    iq2xs_signed_bytes(static_cast<std::uint32_t>(grid), signs & 0xFu);
                const std::uint32_t hi =
                    iq2xs_signed_bytes(static_cast<std::uint32_t>(grid >> 32),
                                       (signs >> 4) & 0xFu);
                const int row_local = warp * 4 + ri;
                std::int8_t* dst = sw + row_local * kRowStride + lane * 8;
                *reinterpret_cast<std::uint32_t*>(dst) = lo;
                *reinterpret_cast<std::uint32_t*>(dst + 4) = hi;
                if (lane < 16) {
                    const std::uint32_t nib = (scbv[ri] >> (4 * (lane & 1))) & 0xFu;
                    sws[row_local * kScaleStride + lane] =
                        d0v[ri] * (0.5f + float(nib)) * 0.25f;
                }
            }
        } else {
            const int slice = lane >> 2;
            const int group = lane & 3;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int row_local = warp * 4 + ri;
                const bool is_up = row_local >= RT;
                const int rpair = is_up ? row_local - RT : row_local;
                int gr = row_base + rpair;
                if (gr >= rows) gr = rows - 1;
                const std::uint8_t* blk =
                    (is_up ? wu : wg) + std::uint64_t(gr) * row_bytes +
                    std::uint64_t(kb) * 98ull;
                const float d0 = detail::half_at(blk);
                const std::uint32_t aux =
                    detail::load_bytes<std::uint32_t>(blk + 66 + 4 * slice);
                const std::uint32_t grid0 = s_grid3[blk[2 + 8 * slice + 2 * group]];
                const std::uint32_t grid1 = s_grid3[blk[3 + 8 * slice + 2 * group]];
                const std::uint32_t signs = s_signs[(aux >> (7 * group)) & 127u];
                auto decode4 = [](std::uint32_t grid, std::uint32_t nib) {
                    const std::uint32_t mask =
                        ((nib * 0x00204081u) & 0x01010101u) * 0xFFu;
                    return (grid ^ mask) + (mask & 0x01010101u);
                };
                const std::uint32_t lo = decode4(grid0, signs & 0xFu);
                const std::uint32_t hi = decode4(grid1, (signs >> 4) & 0xFu);
                std::int8_t* dst = sw + row_local * kRowStride + lane * 8;
                *reinterpret_cast<std::uint32_t*>(dst) = lo;
                *reinterpret_cast<std::uint32_t*>(dst + 4) = hi;
                if (group == 0) {
                    sws[row_local * kScaleStride + 2 * slice] =
                        d0 * (0.5f + float(aux >> 28)) * 0.5f;
                }
            }
        }
        __syncthreads();
        if (warp_route0 < rem_routes) {
            if constexpr (Type == kIQ2_XS) {
                for (int s = 0; s < 8; ++s) {
                    float tg[NJ];
                    float tu[NJ];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        tg[j] = 0.0f;
                        tu[j] = 0.0f;
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int off = s * 32 + h * 16;
                        const int sidx = 2 * s + h;
                        const uint4 wgv =
                            *reinterpret_cast<const uint4*>(sw + pair * kRowStride + off);
                        const uint4 wuv = *reinterpret_cast<const uint4*>(
                            sw + (RT + pair) * kRowStride + off);
                        const float wsg = sws[pair * kScaleStride + sidx];
                        const float wsu = sws[(RT + pair) * kScaleStride + sidx];
#pragma unroll
                        for (int j = 0; j < NJ; ++j) {
                            const int rloc = warp_route0 + 2 * j + half;
                            const uint4 xv =
                                *reinterpret_cast<const uint4*>(sxq + rloc * kRowStride + off);
                            int dg = 0;
                            int du = 0;
                            dg = i8_sdot4(wgv.x, xv.x, dg);
                            dg = i8_sdot4(wgv.y, xv.y, dg);
                            dg = i8_sdot4(wgv.z, xv.z, dg);
                            dg = i8_sdot4(wgv.w, xv.w, dg);
                            du = i8_sdot4(wuv.x, xv.x, du);
                            du = i8_sdot4(wuv.y, xv.y, du);
                            du = i8_sdot4(wuv.z, xv.z, du);
                            du = i8_sdot4(wuv.w, xv.w, du);
                            tg[j] = fmaf(wsg, float(dg), tg[j]);
                            tu[j] = fmaf(wsu, float(du), tu[j]);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const int rloc = warp_route0 + 2 * j + half;
                        const float xs = sxs[rloc * 9 + s];
                        ag[j] = fmaf(xs, tg[j], ag[j]);
                        au[j] = fmaf(xs, tu[j], au[j]);
                    }
                }
            } else {
                for (int s = 0; s < 8; ++s) {
                    int ig[NJ];
                    int iu[NJ];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        ig[j] = 0;
                        iu[j] = 0;
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int off = s * 32 + h * 16;
                        const uint4 wgv =
                            *reinterpret_cast<const uint4*>(sw + pair * kRowStride + off);
                        const uint4 wuv = *reinterpret_cast<const uint4*>(
                            sw + (RT + pair) * kRowStride + off);
#pragma unroll
                        for (int j = 0; j < NJ; ++j) {
                            const int rloc = warp_route0 + 2 * j + half;
                            const uint4 xv =
                                *reinterpret_cast<const uint4*>(sxq + rloc * kRowStride + off);
                            int dg = 0;
                            int du = 0;
                            dg = i8_sdot4(wgv.x, xv.x, dg);
                            dg = i8_sdot4(wgv.y, xv.y, dg);
                            dg = i8_sdot4(wgv.z, xv.z, dg);
                            dg = i8_sdot4(wgv.w, xv.w, dg);
                            du = i8_sdot4(wuv.x, xv.x, du);
                            du = i8_sdot4(wuv.y, xv.y, du);
                            du = i8_sdot4(wuv.z, xv.z, du);
                            du = i8_sdot4(wuv.w, xv.w, du);
                            ig[j] += dg;
                            iu[j] += du;
                        }
                    }
                    const float wsg = sws[pair * kScaleStride + 2 * s];
                    const float wsu = sws[(RT + pair) * kScaleStride + 2 * s];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const int rloc = warp_route0 + 2 * j + half;
                        const float xs = sxs[rloc * 9 + s];
                        ag[j] = fmaf(wsg * xs, float(ig[j]), ag[j]);
                        au[j] = fmaf(wsu * xs, float(iu[j]), au[j]);
                    }
                }
            }
        }
        __syncthreads();
        }
        if (rp_ok) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (warp_route0 + 2 * j >= rem_routes) continue;
                const int rloc = warp_route0 + 2 * j + half;
                if (route_tile + rloc >= count) continue;
                const int route = route_base + route_tile + rloc;
                const float g = ag[j];
                const float u = au[j];
                float actv;
                if constexpr (GeGLU) {
                    const float g3 = g * g * g;
                    const float inner = 0.7978845608028654f * (g + 0.044715f * g3);
                    actv = 0.5f * g * (1.0f + tanhf(inner));
                } else {
                    actv = silu_f32(g);
                }
                out[std::uint64_t(route) * out_stride + rp] = actv * u;
            }
        }
        if constexpr (!LoopTiles) break;
        route_tile += int(gridDim.z) * NT;
        if (route_tile >= count) break;
    }
}

template <std::uint32_t Type, int NT, bool LoopTiles>
__launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6, 8)))
__global__ void grouped_down_i8_tiled_kernel(
    const std::uint8_t* const* __restrict__ w_ptrs, const int* __restrict__ counts,
    const int* __restrict__ slot_offsets, int n_experts, int rows, int k,
    const std::int8_t* __restrict__ xq, const float* __restrict__ sx,
    int max_count, float* __restrict__ out, int out_stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    static_assert(Type == kIQ4_NL, "grouped down tiled kernel: IQ4_NL only");
    static_assert(NT == 16 || NT == 32 || NT == 48 || NT == 64,
                  "grouped down tiled kernel: NT 16, 32, 48 or 64");
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int RT = 64;
    constexpr int RPW = NT / 8;
    constexpr int NJ = RPW / 2;
    constexpr int kRowStride = 272;
    constexpr int kScaleStride = 9;
    const int expert = int(blockIdx.y);
    if (expert >= n_experts) return;
    const int count = counts[expert];
    if (count <= 0 || int(blockIdx.z) * NT >= count) return;
    const int route_base = slot_offsets[expert];
    const int row_base = int(blockIdx.x) * RT;
    if (row_base >= rows) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pair = lane & 15;
    const int half = lane >> 4;
    const int warp_route0 = warp * RPW;
    __shared__ __align__(16) std::int8_t sw[RT * kRowStride];
    __shared__ __align__(16) float sws[RT * kScaleStride];
    __shared__ __align__(16) std::int8_t sxq[NT * kRowStride];
    __shared__ __align__(16) float sxs[NT * 9];


    const std::uint8_t* w = w_ptrs[expert];
    const int sb_per_row = k >> 5;
    const std::uint64_t row_bytes = std::uint64_t(sb_per_row) * 18ull;
    const int nkblocks = (k + 255) >> 8;
    int route_tile = int(blockIdx.z) * NT;
    for (;;) {
        const int rem_routes = count - route_tile;
        float acc[4][NJ];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j) acc[i][j] = 0.0f;
        for (int kb = 0; kb < nkblocks; ++kb) {
        const int k0 = kb * 256;
        const int blocks32 = min(8, (k - k0) >> 5);
        const int rem_bytes = min(256, k - k0);
        constexpr int kChunks = NT * 16;
        constexpr int kChunkIters = (kChunks + 255) / 256;
        uint4 xv[kChunkIters];
#pragma unroll
        for (int it = 0; it < kChunkIters; ++it) {
            const int idx = tid + it * 256;
            if (idx < kChunks) {
                const int sr = idx >> 4;
                const int chunk = idx & 15;
                const int local = route_tile + sr;
                if (local < count && chunk * 16 < rem_bytes) {
                    xv[it] = *reinterpret_cast<const uint4*>(
                        xq + std::uint64_t(route_base + local) * k + k0 + chunk * 16);
                } else {
                    xv[it] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
#pragma unroll
        for (int it = 0; it < kChunkIters; ++it) {
            const int idx = tid + it * 256;
            if (idx < kChunks) {
                const int sr = idx >> 4;
                const int chunk = idx & 15;
                *reinterpret_cast<uint4*>(sxq + sr * kRowStride + chunk * 16) = xv[it];
            }
        }
        constexpr int kScales = NT * 8;
        constexpr int kScaleIters = (kScales + 255) / 256;
        float scv[kScaleIters];
#pragma unroll
        for (int it = 0; it < kScaleIters; ++it) {
            const int idx = tid + it * 256;
            float sc = 0.0f;
            if (idx < kScales) {
                const int sr = idx >> 3;
                const int ss = idx & 7;
                if (route_tile + sr < count && ss < blocks32)
                    sc = sx[std::uint64_t(route_base + route_tile + sr) * sb_per_row +
                            kb * 8 + ss];
            }
            scv[it] = sc;
        }
#pragma unroll
        for (int it = 0; it < kScaleIters; ++it) {
            const int idx = tid + it * 256;
            if (idx < kScales) sxs[(idx >> 3) * 9 + (idx & 7)] = scv[it];
        }
        const int b = lane >> 2;
        const int sub = lane & 3;
        std::uint32_t q4v[8];
        float d0v[8];
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const int row_local = warp * 8 + ri;
            int gr = row_base + row_local;
            if (gr >= rows) gr = rows - 1;
            q4v[ri] = 0u;
            d0v[ri] = 0.0f;
            if (b < blocks32) {
                const std::uint8_t* blk = w + std::uint64_t(gr) * row_bytes +
                                          std::uint64_t(kb * 8 + b) * 18ull;
                const std::uint32_t qlo =
                    detail::load_bytes<std::uint16_t>(blk + 2 + sub * 4);
                const std::uint32_t qhi =
                    detail::load_bytes<std::uint16_t>(blk + 4 + sub * 4);
                q4v[ri] = qlo | (qhi << 16);
                if (sub == 0) d0v[ri] = detail::half_at(blk);
            }
        }
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            if (b >= blocks32) continue;
            const int row_local = warp * 8 + ri;
            if (sub == 0) sws[row_local * kScaleStride + b] = d0v[ri];
            const std::uint32_t q4 = q4v[ri];
            const std::uint32_t lo = iq4nl_lookup4(q4 & 0x0F0F0F0Fu);
            const std::uint32_t hi = iq4nl_lookup4((q4 >> 4) & 0x0F0F0F0Fu);
            const int dst_off = row_local * kRowStride + b * 32 + sub * 4;
            *reinterpret_cast<std::uint32_t*>(sw + dst_off) = lo;
            *reinterpret_cast<std::uint32_t*>(sw + dst_off + 16) = hi;
        }
        __syncthreads();
        if (warp_route0 < rem_routes) {
            for (int s = 0; s < blocks32; ++s) {
                const int off = s * 32;
                uint4 x0[NJ];
                uint4 x1[NJ];
                float xs[NJ];
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int rloc = warp_route0 + 2 * j + half;
                    x0[j] = *reinterpret_cast<const uint4*>(sxq + rloc * kRowStride + off);
                    x1[j] = *reinterpret_cast<const uint4*>(sxq + rloc * kRowStride + off + 16);
                    xs[j] = sxs[rloc * 9 + s];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int rloc = pair + 16 * i;
                    const uint4 w0 =
                        *reinterpret_cast<const uint4*>(sw + rloc * kRowStride + off);
                    const uint4 w1 =
                        *reinterpret_cast<const uint4*>(sw + rloc * kRowStride + off + 16);
                    const float ws = sws[rloc * kScaleStride + s];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        int d = 0;
                        d = i8_sdot4(w0.x, x0[j].x, d);
                        d = i8_sdot4(w0.y, x0[j].y, d);
                        d = i8_sdot4(w0.z, x0[j].z, d);
                        d = i8_sdot4(w0.w, x0[j].w, d);
                        d = i8_sdot4(w1.x, x1[j].x, d);
                        d = i8_sdot4(w1.y, x1[j].y, d);
                        d = i8_sdot4(w1.z, x1[j].z, d);
                        d = i8_sdot4(w1.w, x1[j].w, d);
                        acc[i][j] = fmaf(ws * xs[j], float(d), acc[i][j]);
                    }
                }
            }
        }
        __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            if (warp_route0 + 2 * j >= rem_routes) continue;
            const int rloc_r = warp_route0 + 2 * j + half;
            if (route_tile + rloc_r >= count) continue;
            const int route = route_base + route_tile + rloc_r;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int grow = row_base + pair + 16 * i;
                if (grow >= rows) continue;
                out[std::uint64_t(route) * out_stride + grow] = acc[i][j];
            }
        }
        if constexpr (!LoopTiles) break;
        route_tile += int(gridDim.z) * NT;
        if (route_tile >= count) break;
    }
}

// Group T*topk route entries by expert on device: counts, prefix offsets, grouped slot
// token ids and per-route slot permutation, grouped weights, and per-expert weight pointers.
// One workgroup keeps the 512-entry shared histogram/prefix/scatter tables in LDS.
__launch_bounds__(256) __global__ void moe_group_routes_kernel(
    const int* __restrict__ route_ids, const float* __restrict__ route_w,
    const float* __restrict__ expert_scale, float weight_scale,
    const std::uint64_t* __restrict__ slot_table, std::uint64_t off_gate,
    std::uint64_t off_up, std::uint64_t off_down, int experts, int jobs, int topk,
    std::uint64_t* __restrict__ wg, std::uint64_t* __restrict__ wu,
    std::uint64_t* __restrict__ wd, float* __restrict__ grouped_w,
    int* __restrict__ grouped_token, int* __restrict__ token_routes,
    int* __restrict__ counts, int* __restrict__ offsets,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_cur[512];
    const int tid = int(threadIdx.x);
    for (int i = tid; i < experts; i += 256) s_cnt[i] = 0;
    __syncthreads();
    for (int j = tid; j < jobs; j += 256) {
        const int e = route_ids[j];
        if (e >= 0 && e < experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int run = 0;
        for (int e = 0; e < experts; ++e) {
            s_off[e] = run;
            s_cur[e] = run;
            run += s_cnt[e];
        }
    }
    __syncthreads();
    for (int i = tid; i < experts; i += 256) {
        counts[i] = s_cnt[i];
        offsets[i] = s_off[i];
        const std::uint64_t base = slot_table[i];
        wg[i] = base + off_gate;
        wu[i] = base + off_up;
        wd[i] = base + off_down;
    }
    for (int j = tid; j < jobs; j += 256) {
        int e = route_ids[j];
        if (e < 0) e = 0;
        if (e >= experts) e = experts - 1;
        const int slot = atomicAdd(&s_cur[e], 1);
        token_routes[j] = slot;
        grouped_token[slot] = j / topk;
        const float es = expert_scale ? expert_scale[e] : 1.0f;
        grouped_w[slot] = route_w[j] * es * weight_scale;
    }
}

__launch_bounds__(256) __global__ void moe_group_routes_window_kernel(
    const int* __restrict__ route_ids, const float* __restrict__ route_w,
    const std::uint8_t* __restrict__ active, int experts, int jobs, int topk,
    const std::uint64_t* __restrict__ slot_table, std::uint64_t off_gate,
    std::uint64_t off_up, std::uint64_t off_down, std::uint64_t* __restrict__ wg,
    std::uint64_t* __restrict__ wu, std::uint64_t* __restrict__ wd,
    float* __restrict__ grouped_w, int* __restrict__ grouped_token,
    int* __restrict__ token_routes, int* __restrict__ counts, int* __restrict__ offsets,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int s_cur[512];
    const int tid = int(threadIdx.x);
    for (int i = tid; i < experts; i += 256) s_cnt[i] = 0;
    for (int j = tid; j < jobs; j += 256) token_routes[j] = -1;
    __syncthreads();
    for (int j = tid; j < jobs; j += 256) {
        const int e = route_ids[j];
        if (e >= 0 && e < experts && active[e]) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int run = 0;
        for (int e = 0; e < experts; ++e) {
            s_off[e] = run;
            s_cur[e] = run;
            run += s_cnt[e];
        }
    }
    __syncthreads();
    for (int i = tid; i < experts; i += 256) {
        counts[i] = s_cnt[i];
        offsets[i] = s_off[i];
        const std::uint64_t base = active[i] ? slot_table[i] : 0ull;
        wg[i] = base + off_gate;
        wu[i] = base + off_up;
        wd[i] = base + off_down;
    }
    for (int j = tid; j < jobs; j += 256) {
        const int e = route_ids[j];
        if (e < 0 || e >= experts || !active[e]) continue;
        const int slot = atomicAdd(&s_cur[e], 1);
        token_routes[j] = slot;
        grouped_token[slot] = j / topk;
        grouped_w[slot] = route_w[j];
    }
}

void moe_group_routes_f32(
    const int* route_ids, const float* route_w, const float* expert_scale, float weight_scale,
    const std::uint64_t* slot_table, std::uint64_t off_gate, std::uint64_t off_up,
    std::uint64_t off_down, int experts, int jobs, int topk, std::uint64_t* wg,
    std::uint64_t* wu, std::uint64_t* wd, float* grouped_w, int* grouped_token,
    int* token_routes, int* counts, int* offsets, hipStream_t stream) {
    if (experts <= 0 || experts > 512 || jobs <= 0 || topk <= 0) return;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "moe_group_routes_kernel", 1, 1, 1, 256, 1, 1, 0,
        std::uint64_t(jobs) * 12ull + std::uint64_t(experts) * 32ull,
        std::uint64_t(jobs) * 20ull + std::uint64_t(experts) * 40ull);
    moe_group_routes_kernel<<<1, 256, 0, stream>>>(
        route_ids, route_w, expert_scale, weight_scale, slot_table, off_gate, off_up, off_down,
        experts, jobs, topk, wg, wu, wd, grouped_w, grouped_token, token_routes, counts, offsets,
        ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void moe_group_routes_window_f32(
    const int* route_ids, const float* route_w, const std::uint8_t* active, int experts,
    int jobs, int topk, const std::uint64_t* slot_table, std::uint64_t off_gate,
    std::uint64_t off_up, std::uint64_t off_down, std::uint64_t* wg, std::uint64_t* wu,
    std::uint64_t* wd, float* grouped_w, int* grouped_token, int* token_routes,
    int* counts, int* offsets, hipStream_t stream) {
    if (experts <= 0 || experts > 512 || jobs <= 0 || topk <= 0) return;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "moe_group_routes_window_kernel", 1, 1, 1, 256, 1, 1, 0,
        std::uint64_t(jobs) * 16ull + std::uint64_t(experts) * 32ull,
        std::uint64_t(jobs) * 20ull + std::uint64_t(experts) * 40ull);
    moe_group_routes_window_kernel<<<1, 256, 0, stream>>>(
        route_ids, route_w, active, experts, jobs, topk, slot_table, off_gate, off_up, off_down,
        wg, wu, wd, grouped_w, grouped_token, token_routes, counts, offsets, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

__launch_bounds__(64) __global__ void moe_build_device_jobs_kernel(
    const int* __restrict__ route_ids, const float* __restrict__ route_w,
    const std::uint64_t* __restrict__ slot_table, std::uint64_t off_gate,
    std::uint64_t off_up, std::uint64_t off_down, float weight_scale,
    const float* __restrict__ expert_scale, int jobs, int topk,
    std::uint64_t* __restrict__ wg, std::uint64_t* __restrict__ wu,
    std::uint64_t* __restrict__ wd, float* __restrict__ weighted_w, int* __restrict__ counts,
    int* __restrict__ offsets, int* __restrict__ token_routes, int* __restrict__ row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int j = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (j >= jobs) return;
    const int e = route_ids[j];
    const std::uint64_t base = slot_table[e];
    wg[j] = base + off_gate;
    wu[j] = base + off_up;
    wd[j] = base + off_down;
    weighted_w[j] = route_w[j] * (expert_scale ? expert_scale[e] : weight_scale);
    counts[j] = 1;
    offsets[j] = j;
    token_routes[j] = j;
    row_ids[j] = j / topk;
}

void moe_build_device_jobs_f32(const int* route_ids, const float* route_w,
                               const std::uint64_t* slot_table, std::uint64_t off_gate,
                               std::uint64_t off_up, std::uint64_t off_down,
                               float weight_scale, const float* expert_scale, int jobs, int topk,
                               std::uint64_t* wg, std::uint64_t* wu, std::uint64_t* wd,
                               float* weighted_w, int* counts, int* offsets, int* token_routes,
                               int* row_ids, hipStream_t stream) {
    if (jobs <= 0) return;
    const unsigned blocks = static_cast<unsigned>((jobs + 31) / 32);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "moe_build_device_jobs_kernel", blocks, 1, 1, 32, 1, 1, 0,
        std::uint64_t(jobs) * 12ull, std::uint64_t(jobs) * 36ull);
    moe_build_device_jobs_kernel<<<blocks, 32, 0, stream>>>(
        route_ids, route_w, slot_table, off_gate, off_up, off_down, weight_scale,
        expert_scale, jobs, topk, wg, wu, wd, weighted_w, counts, offsets, token_routes,
        row_ids, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

// ---------------------------------------------------------------------------
// Grouped MoE experts: one launch covers all active experts in a batch. Each
// blockIdx.y is one expert from the device pointer table; route slots are
// expert-major with counts/slot_offsets supplied on device. Down writes raw
// per-route partials and a deterministic reduce kernel combines them in
// ascending expert order, so no per-expert launch or FP32 atomic is needed.
// ---------------------------------------------------------------------------
template <std::uint32_t Type, int NT, bool Clamped = false>
__launch_bounds__(256) __global__ void grouped_gate_up_silu_kernel(
    const std::uint8_t* const* __restrict__ wg_ptrs,
    const std::uint8_t* const* __restrict__ wu_ptrs,
    const int* __restrict__ counts, const int* __restrict__ slot_offsets, int n_experts,
    int rows, int k, const float* __restrict__ x, int x_tokens,
    const int* __restrict__ x_row_ids, int out_stride, float* __restrict__ out,
    float swiglu_limit, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int expert = int(blockIdx.y);
    if (expert >= n_experts) return;
    const int count = counts[expert];
    if (count <= 0) return;
    const int route_base = slot_offsets[expert];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int row = int(blockIdx.x) * 8 + warp;
    const bool row_active = row < rows;
    if (!row_active) row = 0;
    const std::uint8_t* wg = wg_ptrs[expert];
    const std::uint8_t* wu = wu_ptrs[expert];
    __shared__ float s_x[IsBlock256<Type>::value ? NT * 288 : 1];

    for (int t0 = 0; t0 < count; t0 += NT) {
        const float* xp[NT];
        int out_route[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int local = t0 + t;
            if (local < count) {
                const int route = route_base + local;
                out_route[t] = route;
                int tok = x_row_ids ? x_row_ids[route] : 0;
                if (tok < 0 || tok >= x_tokens) tok = 0;
                xp[t] = x + std::uint64_t(tok) * k;
            } else {
                out_route[t] = 0;
                xp[t] = nullptr;
            }
        }
        float ag[NT], au[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            ag[t] = 0.0f;
            au[t] = 0.0f;
        }

        if constexpr (IsBlock32<Type>::value) {
            if (row_active) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wgr = wg + std::uint64_t(row) * blocks * kBlockBytes;
                const std::uint8_t* wur = wu + std::uint64_t(row) * blocks * kBlockBytes;
                const int block_local = lane >> 2;
                const int sub = lane & 3;
                const int ngroups = (blocks + 7) >> 3;
                for (int g = 0; g < ngroups; ++g) {
                    const int b = g * 8 + block_local;
                    if (b >= blocks) continue;
                    float vg[8], vu[8];
                    decode32_sub8<Type>(wgr + std::uint64_t(b) * kBlockBytes, sub, vg);
                    decode32_sub8<Type>(wur + std::uint64_t(b) * kBlockBytes, sub, vu);
                    if constexpr (Type == kQ8_0) {
                        const int kbase = b * 32 + sub * 8;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (xp[t] == nullptr) continue;
                            const float4 xa = *reinterpret_cast<const float4*>(xp[t] + kbase);
                            const float4 xb = *reinterpret_cast<const float4*>(xp[t] + kbase + 4);
                            ag[t] = fmaf(vg[0], xa.x, ag[t]);
                            ag[t] = fmaf(vg[1], xa.y, ag[t]);
                            ag[t] = fmaf(vg[2], xa.z, ag[t]);
                            ag[t] = fmaf(vg[3], xa.w, ag[t]);
                            ag[t] = fmaf(vg[4], xb.x, ag[t]);
                            ag[t] = fmaf(vg[5], xb.y, ag[t]);
                            ag[t] = fmaf(vg[6], xb.z, ag[t]);
                            ag[t] = fmaf(vg[7], xb.w, ag[t]);
                            au[t] = fmaf(vu[0], xa.x, au[t]);
                            au[t] = fmaf(vu[1], xa.y, au[t]);
                            au[t] = fmaf(vu[2], xa.z, au[t]);
                            au[t] = fmaf(vu[3], xa.w, au[t]);
                            au[t] = fmaf(vu[4], xb.x, au[t]);
                            au[t] = fmaf(vu[5], xb.y, au[t]);
                            au[t] = fmaf(vu[6], xb.z, au[t]);
                            au[t] = fmaf(vu[7], xb.w, au[t]);
                        }
                    } else {
                        const int kbase = b * 32 + sub * 4;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (xp[t] == nullptr) continue;
                            const float4 xl = *reinterpret_cast<const float4*>(xp[t] + kbase);
                            const float4 xh = *reinterpret_cast<const float4*>(xp[t] + kbase + 16);
                            ag[t] = fmaf(vg[0], xl.x, ag[t]);
                            ag[t] = fmaf(vg[1], xl.y, ag[t]);
                            ag[t] = fmaf(vg[2], xl.z, ag[t]);
                            ag[t] = fmaf(vg[3], xl.w, ag[t]);
                            ag[t] = fmaf(vg[4], xh.x, ag[t]);
                            ag[t] = fmaf(vg[5], xh.y, ag[t]);
                            ag[t] = fmaf(vg[6], xh.z, ag[t]);
                            ag[t] = fmaf(vg[7], xh.w, ag[t]);
                            au[t] = fmaf(vu[0], xl.x, au[t]);
                            au[t] = fmaf(vu[1], xl.y, au[t]);
                            au[t] = fmaf(vu[2], xl.z, au[t]);
                            au[t] = fmaf(vu[3], xl.w, au[t]);
                            au[t] = fmaf(vu[4], xh.x, au[t]);
                            au[t] = fmaf(vu[5], xh.y, au[t]);
                            au[t] = fmaf(vu[6], xh.z, au[t]);
                            au[t] = fmaf(vu[7], xh.w, au[t]);
                        }
                    }
                }
            }
        } else if constexpr (IsBlock256<Type>::value) {
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 8;
            const std::uint8_t* wgr = wg + std::uint64_t(row) * blocks * kBlockBytes;
            const std::uint8_t* wur = wu + std::uint64_t(row) * blocks * kBlockBytes;
            for (int b = 0; b < blocks; ++b) {
                const int kbase = b * 256;
                float xv_direct[8];
                if constexpr (NT == 1) {
                    if (row_active && xp[0] != nullptr)
                        load_x8<Type>(xp[0] + kbase, lane, xv_direct);
                } else {
                    __syncthreads();
                    const int sw = (tid >> 5) * 36 + (tid & 31);
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (xp[t] != nullptr) s_x[t * 288 + sw] = xp[t][kbase + tid];
                    __syncthreads();
                }
                if (!row_active) continue;
                float vg[8], vu[8];
                int idxg[8], idxu[8];
                decode256<Type>(wgr + std::uint64_t(b) * kBlockBytes, lane, vg, idxg);
                decode256<Type>(wur + std::uint64_t(b) * kBlockBytes, lane, vu, idxu);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    float xv[8];
                    if constexpr (NT == 1) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) xv[j] = xv_direct[j];
                    } else {
                        load_x8_padded<Type>(s_x + t * 288, lane, xv);
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) ag[t] = fmaf(vg[j], xv[j], ag[t]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) au[t] = fmaf(vu[j], xv[j], au[t]);
                }
            }
        } else {
            if (row_active) {
                const std::uint8_t* wgr = nullptr;
                const std::uint8_t* wur = nullptr;
                if constexpr (Type == kF32) {
                    wgr = wg + std::uint64_t(row) * k * 4;
                    wur = wu + std::uint64_t(row) * k * 4;
                    const float* fg = reinterpret_cast<const float*>(wgr);
                    const float* fu = reinterpret_cast<const float*>(wur);
                    for (int kk = lane; kk < k; kk += 32) {
                        const float gv = fg[kk], uv = fu[kk];
#pragma unroll
                        for (int t = 0; t < NT; ++t)
                            if (xp[t] != nullptr) {
                                ag[t] = fmaf(gv, xp[t][kk], ag[t]);
                                au[t] = fmaf(uv, xp[t][kk], au[t]);
                            }
                    }
                } else if constexpr (Type == kF16) {
                    wgr = wg + std::uint64_t(row) * k * 2;
                    wur = wu + std::uint64_t(row) * k * 2;
                    for (int kk = lane; kk < k; kk += 32) {
                        const float gv = fp16_to_f32(detail::load_bytes<std::uint16_t>(wgr + 2 * kk));
                        const float uv = fp16_to_f32(detail::load_bytes<std::uint16_t>(wur + 2 * kk));
#pragma unroll
                        for (int t = 0; t < NT; ++t)
                            if (xp[t] != nullptr) {
                                ag[t] = fmaf(gv, xp[t][kk], ag[t]);
                                au[t] = fmaf(uv, xp[t][kk], au[t]);
                            }
                    }
                } else {
                    wgr = wg + std::uint64_t(row) * k * 2;
                    wur = wu + std::uint64_t(row) * k * 2;
                    for (int kk = lane; kk < k; kk += 32) {
                        const float gv = bf16_to_f32(detail::load_bytes<std::uint16_t>(wgr + 2 * kk));
                        const float uv = bf16_to_f32(detail::load_bytes<std::uint16_t>(wur + 2 * kk));
#pragma unroll
                        for (int t = 0; t < NT; ++t)
                            if (xp[t] != nullptr) {
                                ag[t] = fmaf(gv, xp[t][kk], ag[t]);
                                au[t] = fmaf(uv, xp[t][kk], au[t]);
                            }
                    }
                }
            }
        }

        if (row_active) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                const float sg = warp_sum_32(ag[t]);
                const float su = warp_sum_32(au[t]);
                if (lane == 0) {
                    float value;
                    if constexpr (Clamped) {
                        // DeepSeek-V4.1 expert activation: BF16-rounded gate/up, clamped
                        // gate/up and BF16-rounded product before the down projection.
                        const float g = bf16_round_rne(sg);
                        const float u = bf16_round_rne(su);
                        const float y = silu_f32(fminf(g, swiglu_limit)) *
                                        fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                        value = bf16_round_rne(y);
                    } else {
                        value = silu_f32(sg) * su;
                    }
                    out[std::uint64_t(out_route[t]) * out_stride + row] = value;
                }
            }
        }
    }
}

__launch_bounds__(256) __global__ void grouped_moe_reduce_kernel(
    const float* __restrict__ partial, const float* __restrict__ weights,
    const int* __restrict__ token_routes, int tokens, int top_k, int width,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int col = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int token = int(blockIdx.y);
    if (token >= tokens || col >= width) return;
    float acc = 0.0f;
    const int* routes = token_routes + std::uint64_t(token) * top_k;
    for (int j = 0; j < top_k; ++j) {
        const int slot = routes[j];
        if (slot < 0) continue; // route served by the CPU expert share
        acc = fmaf(weights[slot], partial[std::uint64_t(slot) * width + col], acc);
    }
    out[std::uint64_t(token) * width + col] = acc;
}

// Two-row-per-warp grouped gate+up+SiLU: reuses each activation load across two output rows
// and both projections; Block256 paths stage activations in a bank-conflict-free padded LDS
// layout (32-value blocks padded to 36 floats).
template <std::uint32_t Type, int NT, int Act, int Planes = 2>
__launch_bounds__(256) __global__ void grouped_gate_up_r2_kernel(
    const std::uint8_t* const* __restrict__ wg_ptrs,
    const std::uint8_t* const* __restrict__ wu_ptrs,
    const int* __restrict__ counts, const int* __restrict__ slot_offsets, int n_experts,
    int rows, int k, const float* __restrict__ x, int x_tokens,
    const int* __restrict__ x_row_ids, int out_stride, float* __restrict__ out,
    float swiglu_limit, const float* __restrict__ pair_scale, float gate_cap, float up_cap,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int expert = int(blockIdx.y);
    if (expert >= n_experts) return;
    const int count = counts[expert];
    if (count <= 0) return;
    const int route_base = slot_offsets[expert];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = int(blockIdx.x) * 16 + warp;
    const int row1 = row0 + 8;
    const bool active0 = row0 < rows;
    const bool active1 = row1 < rows;
    const bool any_row = active0 || active1;
    const int r0s = active0 ? row0 : 0;
    const int r1s = active1 ? row1 : 0;
    const std::uint8_t* wg = wg_ptrs[expert];
    const std::uint8_t* wu = (Planes == 2) ? wu_ptrs[expert] : nullptr;
    __shared__ __align__(16) __half
        s_xh[(IsBlock256<Type>::value || IsBlock32<Type>::value) ? NT * 288 : 1];

    for (int t0 = 0; t0 < count; t0 += NT) {
        const float* xp[NT];
        int out_route[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int local = t0 + t;
            if (local < count) {
                const int route = route_base + local;
                out_route[t] = route;
                int tok = x_row_ids ? x_row_ids[route] : 0;
                if (tok < 0 || tok >= x_tokens) tok = 0;
                xp[t] = x + std::uint64_t(tok) * k;
            } else {
                out_route[t] = 0;
                xp[t] = nullptr;
            }
        }
        float ag0[NT], au0[NT], ag1[NT], au1[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            ag0[t] = 0.0f; au0[t] = 0.0f; ag1[t] = 0.0f; au1[t] = 0.0f;
        }

        if constexpr (IsBlock64<Type>::value) {
            if (any_row) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 6;
                const std::uint8_t* wg0 = wg + std::uint64_t(r0s) * blocks * kBlockBytes;
                const std::uint8_t* wu0 =
                    (Planes == 2) ? wu + std::uint64_t(r0s) * blocks * kBlockBytes : nullptr;
                const std::uint8_t* wg1 = wg + std::uint64_t(r1s) * blocks * kBlockBytes;
                const std::uint8_t* wu1 =
                    (Planes == 2) ? wu + std::uint64_t(r1s) * blocks * kBlockBytes : nullptr;
                const int j0 = lane * 2;
                for (int b = 0; b < blocks; ++b) {
                    const std::uint8_t* bg0 = wg0 + std::uint64_t(b) * kBlockBytes;
                    const std::uint8_t* bu0 =
                        (Planes == 2) ? wu0 + std::uint64_t(b) * kBlockBytes : nullptr;
                    const std::uint8_t* bg1 = wg1 + std::uint64_t(b) * kBlockBytes;
                    const std::uint8_t* bu1 =
                        (Planes == 2) ? wu1 + std::uint64_t(b) * kBlockBytes : nullptr;
                    const float vg00 = decode_value_small<Type>(bg0, j0);
                    const float vg01 = decode_value_small<Type>(bg0, j0 + 1);
                    const float vu00 = (Planes == 2) ? decode_value_small<Type>(bu0, j0) : 0.0f;
                    const float vu01 =
                        (Planes == 2) ? decode_value_small<Type>(bu0, j0 + 1) : 0.0f;
                    const float vg10 = decode_value_small<Type>(bg1, j0);
                    const float vg11 = decode_value_small<Type>(bg1, j0 + 1);
                    const float vu10 = (Planes == 2) ? decode_value_small<Type>(bu1, j0) : 0.0f;
                    const float vu11 =
                        (Planes == 2) ? decode_value_small<Type>(bu1, j0 + 1) : 0.0f;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float x0 = xp[t][b * 64 + j0];
                        const float x1 = xp[t][b * 64 + j0 + 1];
                        ag0[t] = fmaf(vg00, x0, ag0[t]);
                        ag0[t] = fmaf(vg01, x1, ag0[t]);
                        if constexpr (Planes == 2) {
                            au0[t] = fmaf(vu00, x0, au0[t]);
                            au0[t] = fmaf(vu01, x1, au0[t]);
                        }
                        ag1[t] = fmaf(vg10, x0, ag1[t]);
                        ag1[t] = fmaf(vg11, x1, ag1[t]);
                        if constexpr (Planes == 2) {
                            au1[t] = fmaf(vu10, x0, au1[t]);
                            au1[t] = fmaf(vu11, x1, au1[t]);
                        }
                    }
                }
            }
        } else if constexpr (IsNvfp4<Type>::value) {
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 6;
            const std::uint8_t* wg0 = wg + std::uint64_t(r0s) * blocks * kBlockBytes;
            const std::uint8_t* wu0 =
                (Planes == 2) ? wu + std::uint64_t(r0s) * blocks * kBlockBytes : nullptr;
            const std::uint8_t* wg1 = wg + std::uint64_t(r1s) * blocks * kBlockBytes;
            const std::uint8_t* wu1 =
                (Planes == 2) ? wu + std::uint64_t(r1s) * blocks * kBlockBytes : nullptr;
            const int ja = lane;
            const int jb = lane + 32;
            for (int b = 0; b < blocks; ++b) {
                const std::uint8_t* bg0 = wg0 + std::uint64_t(b) * kBlockBytes;
                const std::uint8_t* bu0 =
                    (Planes == 2) ? wu0 + std::uint64_t(b) * kBlockBytes : nullptr;
                const std::uint8_t* bg1 = wg1 + std::uint64_t(b) * kBlockBytes;
                const std::uint8_t* bu1 =
                    (Planes == 2) ? wu1 + std::uint64_t(b) * kBlockBytes : nullptr;
                const float vg00 = decode_nvfp4_value(bg0, ja);
                const float vg01 = decode_nvfp4_value(bg0, jb);
                const float vu00 = (Planes == 2) ? decode_nvfp4_value(bu0, ja) : 0.0f;
                const float vu01 = (Planes == 2) ? decode_nvfp4_value(bu0, jb) : 0.0f;
                const float vg10 = decode_nvfp4_value(bg1, ja);
                const float vg11 = decode_nvfp4_value(bg1, jb);
                const float vu10 = (Planes == 2) ? decode_nvfp4_value(bu1, ja) : 0.0f;
                const float vu11 = (Planes == 2) ? decode_nvfp4_value(bu1, jb) : 0.0f;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    const float xa = xp[t][b * 64 + ja];
                    const float xb = xp[t][b * 64 + jb];
                    ag0[t] = fmaf(vg00, xa, ag0[t]);
                    ag0[t] = fmaf(vg01, xb, ag0[t]);
                    if constexpr (Planes == 2) {
                        au0[t] = fmaf(vu00, xa, au0[t]);
                        au0[t] = fmaf(vu01, xb, au0[t]);
                    }
                    ag1[t] = fmaf(vg10, xa, ag1[t]);
                    ag1[t] = fmaf(vg11, xb, ag1[t]);
                    if constexpr (Planes == 2) {
                        au1[t] = fmaf(vu10, xa, au1[t]);
                        au1[t] = fmaf(vu11, xb, au1[t]);
                    }
                }
            }
        } else if constexpr (IsBlock32<Type>::value) {
            // Block-32 (MXFP4/Q8_0/Q4/Q5) grouped gate+up:
            //  - stage each 256-K activation group for all routes in padded LDS
            //    (8 blocks x 36 half) once per workgroup, then reuse it across
            //    all 8 warps;
            //  - decode the current 32-value weight block for each of the four
            //    rows owned by this warp, pair the values, and accumulate with
            //    FP16-operand V_DOT2_F32_F16 (same numeric contract as the
            //    block-256 path).
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 5;
            const std::uint8_t* wg0 = wg + std::uint64_t(r0s) * blocks * kBlockBytes;
            const std::uint8_t* wu0 =
                (Planes == 2) ? wu + std::uint64_t(r0s) * blocks * kBlockBytes : nullptr;
            const std::uint8_t* wg1 = wg + std::uint64_t(r1s) * blocks * kBlockBytes;
            const std::uint8_t* wu1 =
                (Planes == 2) ? wu + std::uint64_t(r1s) * blocks * kBlockBytes : nullptr;
            const int block_local = lane >> 2;
            const int sub = lane & 3;
            const int ngroups = (blocks + 7) >> 3;
            const int sw = (tid >> 5) * 36 + (tid & 31);
            for (int g = 0; g < ngroups; ++g) {
                __syncthreads();
                const int kbase_g = g * 256;
                const int valid = min(8, blocks - g * 8) * 32;
                if (tid < valid) {
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] != nullptr)
                            s_xh[t * 288 + sw] = __float2half_rn(xp[t][kbase_g + tid]);
                    }
                }
                __syncthreads();
                if (!any_row) continue;
                const int b = g * 8 + block_local;
                if (b >= blocks) continue;
                float vg0[8], vu0[8], vg1[8], vu1[8];
                decode32_sub8<Type>(wg0 + std::uint64_t(b) * kBlockBytes, sub, vg0);
                if constexpr (Planes == 2)
                    decode32_sub8<Type>(wu0 + std::uint64_t(b) * kBlockBytes, sub, vu0);
                decode32_sub8<Type>(wg1 + std::uint64_t(b) * kBlockBytes, sub, vg1);
                if constexpr (Planes == 2)
                    decode32_sub8<Type>(wu1 + std::uint64_t(b) * kBlockBytes, sub, vu1);
                __half2 hg0[4], hu0[4], hg1[4], hu1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hg0[j] = __floats2half2_rn(vg0[2 * j], vg0[2 * j + 1]);
                    hg1[j] = __floats2half2_rn(vg1[2 * j], vg1[2 * j + 1]);
                    if constexpr (Planes == 2) {
                        hu0[j] = __floats2half2_rn(vu0[2 * j], vu0[2 * j + 1]);
                        hu1[j] = __floats2half2_rn(vu1[2 * j], vu1[2 * j + 1]);
                    }
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    __half2 xv[4];
                    if constexpr (Type == kQ8_0) {
                        const __half* xp0 =
                            s_xh + t * 288 + block_local * 36 + sub * 8;
                        xv[0] = *reinterpret_cast<const __half2*>(xp0 + 0);
                        xv[1] = *reinterpret_cast<const __half2*>(xp0 + 2);
                        xv[2] = *reinterpret_cast<const __half2*>(xp0 + 4);
                        xv[3] = *reinterpret_cast<const __half2*>(xp0 + 6);
                    } else {
                        // Low nibble owns K positions 0..15 of the block, high nibble 16..31.
                        const __half* xl =
                            s_xh + t * 288 + block_local * 36 + sub * 4;
                        xv[0] = *reinterpret_cast<const __half2*>(xl + 0);
                        xv[1] = *reinterpret_cast<const __half2*>(xl + 2);
                        xv[2] = *reinterpret_cast<const __half2*>(xl + 16);
                        xv[3] = *reinterpret_cast<const __half2*>(xl + 18);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        ag0[t] = __builtin_amdgcn_fdot2(hg0[j], xv[j], ag0[t], false);
                        if constexpr (Planes == 2)
                            au0[t] = __builtin_amdgcn_fdot2(hu0[j], xv[j], au0[t], false);
                        ag1[t] = __builtin_amdgcn_fdot2(hg1[j], xv[j], ag1[t], false);
                        if constexpr (Planes == 2)
                            au1[t] = __builtin_amdgcn_fdot2(hu1[j], xv[j], au1[t], false);
                    }
                }
            }
        } else if constexpr (IsBlock256<Type>::value) {
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 8;
            const std::uint8_t* wg0 = wg + std::uint64_t(r0s) * blocks * kBlockBytes;
            const std::uint8_t* wu0 =
                (Planes == 2) ? wu + std::uint64_t(r0s) * blocks * kBlockBytes : nullptr;
            const std::uint8_t* wg1 = wg + std::uint64_t(r1s) * blocks * kBlockBytes;
            const std::uint8_t* wu1 =
                (Planes == 2) ? wu + std::uint64_t(r1s) * blocks * kBlockBytes : nullptr;
            for (int b = 0; b < blocks; ++b) {
                const int kbase = b * 256;
                __half2 xv_direct[4];
                if constexpr (NT == 1) {
                    if (any_row && xp[0] != nullptr) {
                        float xv[8];
                        load_x8<Type>(xp[0] + kbase, lane, xv);
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            xv_direct[j] = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
                    }
                } else {
                    __syncthreads();
                    const int sw = (tid >> 5) * 36 + (tid & 31);
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (xp[t] != nullptr)
                            s_xh[t * 288 + sw] = __float2half_rn(xp[t][kbase + tid]);
                    __syncthreads();
                }
                if (!any_row) continue;
                float vg0[8], vu0[8], vg1[8], vu1[8];
                int ig0[8], iu0[8], ig1[8], iu1[8];
                decode256<Type>(wg0 + std::uint64_t(b) * kBlockBytes, lane, vg0, ig0);
                if constexpr (Planes == 2) {
                    decode256<Type>(wu0 + std::uint64_t(b) * kBlockBytes, lane, vu0, iu0);
                }
                decode256<Type>(wg1 + std::uint64_t(b) * kBlockBytes, lane, vg1, ig1);
                if constexpr (Planes == 2) {
                    decode256<Type>(wu1 + std::uint64_t(b) * kBlockBytes, lane, vu1, iu1);
                }
                // Pair decoded weights for V_DOT2_F32_F16 (two FP16 products into FP32 acc).
                __half2 hg0[4], hu0[4], hg1[4], hu1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hg0[j] = __floats2half2_rn(vg0[2 * j], vg0[2 * j + 1]);
                    hg1[j] = __floats2half2_rn(vg1[2 * j], vg1[2 * j + 1]);
                    if constexpr (Planes == 2) {
                        hu0[j] = __floats2half2_rn(vu0[2 * j], vu0[2 * j + 1]);
                        hu1[j] = __floats2half2_rn(vu1[2 * j], vu1[2 * j + 1]);
                    }
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    __half2 xv[4];
                    if constexpr (NT == 1) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) xv[j] = xv_direct[j];
                    } else {
                        load_x8_h_padded<Type>(s_xh + t * 288, lane, xv);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        ag0[t] = __builtin_amdgcn_fdot2(hg0[j], xv[j], ag0[t], false);
                        if constexpr (Planes == 2)
                            au0[t] = __builtin_amdgcn_fdot2(hu0[j], xv[j], au0[t], false);
                        ag1[t] = __builtin_amdgcn_fdot2(hg1[j], xv[j], ag1[t], false);
                        if constexpr (Planes == 2)
                            au1[t] = __builtin_amdgcn_fdot2(hu1[j], xv[j], au1[t], false);
                    }
                }
            }
        } else {
            if (any_row) {
                for (int kk = lane; kk < k; kk += 32) {
                    float xv = 0.0f;
                    if (xp[0] != nullptr && NT == 1) xv = xp[0][kk];
                    float g0, u0, g1, u1;
                    if constexpr (Type == kF32) {
                        const float* wf = reinterpret_cast<const float*>(wg);
                        const float* uf =
                            (Planes == 2) ? reinterpret_cast<const float*>(wu) : nullptr;
                        g0 = wf[std::uint64_t(r0s) * k + kk];
                        u0 = (Planes == 2) ? uf[std::uint64_t(r0s) * k + kk] : 0.0f;
                        g1 = wf[std::uint64_t(r1s) * k + kk];
                        u1 = (Planes == 2) ? uf[std::uint64_t(r1s) * k + kk] : 0.0f;
                    } else if constexpr (Type == kF16) {
                        const std::uint8_t* g0p = wg + std::uint64_t(r0s) * k * 2 + 2 * kk;
                        const std::uint8_t* u0p =
                            (Planes == 2) ? wu + std::uint64_t(r0s) * k * 2 + 2 * kk : nullptr;
                        const std::uint8_t* g1p = wg + std::uint64_t(r1s) * k * 2 + 2 * kk;
                        const std::uint8_t* u1p =
                            (Planes == 2) ? wu + std::uint64_t(r1s) * k * 2 + 2 * kk : nullptr;
                        g0 = fp16_to_f32(detail::load_bytes<std::uint16_t>(g0p));
                        u0 = (Planes == 2)
                                 ? fp16_to_f32(detail::load_bytes<std::uint16_t>(u0p))
                                 : 0.0f;
                        g1 = fp16_to_f32(detail::load_bytes<std::uint16_t>(g1p));
                        u1 = (Planes == 2)
                                 ? fp16_to_f32(detail::load_bytes<std::uint16_t>(u1p))
                                 : 0.0f;
                    } else {
                        const std::uint8_t* g0p = wg + std::uint64_t(r0s) * k * 2 + 2 * kk;
                        const std::uint8_t* u0p =
                            (Planes == 2) ? wu + std::uint64_t(r0s) * k * 2 + 2 * kk : nullptr;
                        const std::uint8_t* g1p = wg + std::uint64_t(r1s) * k * 2 + 2 * kk;
                        const std::uint8_t* u1p =
                            (Planes == 2) ? wu + std::uint64_t(r1s) * k * 2 + 2 * kk : nullptr;
                        g0 = bf16_to_f32(detail::load_bytes<std::uint16_t>(g0p));
                        u0 = (Planes == 2)
                                 ? bf16_to_f32(detail::load_bytes<std::uint16_t>(u0p))
                                 : 0.0f;
                        g1 = bf16_to_f32(detail::load_bytes<std::uint16_t>(g1p));
                        u1 = (Planes == 2)
                                 ? bf16_to_f32(detail::load_bytes<std::uint16_t>(u1p))
                                 : 0.0f;
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float xv2 = xp[t][kk];
                        ag0[t] = fmaf(g0, xv2, ag0[t]);
                        if constexpr (Planes == 2) au0[t] = fmaf(u0, xv2, au0[t]);
                        ag1[t] = fmaf(g1, xv2, ag1[t]);
                        if constexpr (Planes == 2) au1[t] = fmaf(u1, xv2, au1[t]);
                    }
                }
            }
        }

        if (any_row) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                const float sg0 = warp_sum_32(ag0[t]);
                const float su0 = (Planes == 2) ? warp_sum_32(au0[t]) : 0.0f;
                const float sg1 = warp_sum_32(ag1[t]);
                const float su1 = (Planes == 2) ? warp_sum_32(au1[t]) : 0.0f;
                if (lane == 0) {
                    auto act = [&](float sg, float su) {
                        if constexpr (Planes == 1) {
                            // Single-plane mode: write the raw projection. The caller fuses the
                            // activation across the two planes (silu_mul / gelu_tanh_mul).
                            (void)su;
                            return sg;
                        } else if constexpr (Act == 1) {
                            const float g = bf16_round_rne(sg);
                            const float u = bf16_round_rne(su);
                            const float y = silu_f32(fminf(g, swiglu_limit)) *
                                            fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                            return bf16_round_rne(y);
                        } else if constexpr (Act == 2) {
                            const float g3 = sg * sg * sg;
                            const float inner = 0.7978845608028654f * (sg + 0.044715f * g3);
                            return 0.5f * sg * (1.0f + tanhf(inner)) * su;
                        } else if constexpr (Act == 3) {
                            // Inkling2 capped SwiGLU ("situ") with the expert's pair scale,
                            // matching the host loop's situ_mul(gate_cap, up_cap, pair scale).
                            // blockIdx.y is the expert ordinal for grouped launches and the job
                            // index for ungrouped launches; callers pass a buffer indexed by
                            // that same ordinal (expert-indexed scales for grouped, route-indexed
                            // for ungrouped). Never index by route_base: that is a grouped-route
                            // position, not an expert id (see FULL_CODE_REVIEW C1 / O-02).
                            const float ps = pair_scale ? pair_scale[expert] : 1.0f;
                            const float g = sg * ps;
                            const float u = su * ps;
                            const float gate =
                                gate_cap * tanhf(g / gate_cap) * (1.0f / (1.0f + expf(-g)));
                            return gate * (up_cap * tanhf(u / up_cap));
                        } else {
                            return silu_f32(sg) * su;
                        }
                    };
                    if (active0)
                        out[std::uint64_t(out_route[t]) * out_stride + row0] =
                            act(sg0, su0);
                    if (active1)
                        out[std::uint64_t(out_route[t]) * out_stride + row1] =
                            act(sg1, su1);
                }
            }
        }
    }
}

template <std::uint32_t Type, int NT>
__launch_bounds__(256) __global__ void grouped_down_r2_kernel(
    const std::uint8_t* const* __restrict__ w_ptrs, const int* __restrict__ counts,
    const int* __restrict__ slot_offsets, int n_experts, int rows, int k,
    const float* __restrict__ x, int x_stride, float* __restrict__ out, int out_stride,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int expert = int(blockIdx.y);
    if (expert >= n_experts) return;
    const int count = counts[expert];
    if (count <= 0) return;
    const int route_base = slot_offsets[expert];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = int(blockIdx.x) * 16 + warp;
    const int row1 = row0 + 8;
    const bool active0 = row0 < rows;
    const bool active1 = row1 < rows;
    const bool any_row = active0 || active1;
    const int r0s = active0 ? row0 : 0;
    const int r1s = active1 ? row1 : 0;
    const std::uint8_t* w = w_ptrs[expert];
    __shared__ __align__(16) __half
        s_xh[(IsBlock256<Type>::value || IsBlock32<Type>::value) ? NT * 288 : 1];

    for (int t0 = 0; t0 < count; t0 += NT) {
        const float* xp[NT];
        int out_route[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int local = t0 + t;
            if (local < count) {
                const int route = route_base + local;
                out_route[t] = route;
                xp[t] = x + std::uint64_t(route) * x_stride;
            } else {
                out_route[t] = 0;
                xp[t] = nullptr;
            }
        }
        float acc0[NT], acc1[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

        if constexpr (IsBlock64<Type>::value) {
            if (any_row) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 6;
                const std::uint8_t* wrow0 = w + std::uint64_t(r0s) * blocks * kBlockBytes;
                const std::uint8_t* wrow1 = w + std::uint64_t(r1s) * blocks * kBlockBytes;
                const int j0 = lane * 2;
                for (int b = 0; b < blocks; ++b) {
                    const int kbase = b * 64;
                    const std::uint8_t* blk0 = wrow0 + std::uint64_t(b) * kBlockBytes;
                    const std::uint8_t* blk1 = wrow1 + std::uint64_t(b) * kBlockBytes;
                    const float w00 = decode_value_small<Type>(blk0, j0);
                    const float w01 = decode_value_small<Type>(blk0, j0 + 1);
                    const float w10 = decode_value_small<Type>(blk1, j0);
                    const float w11 = decode_value_small<Type>(blk1, j0 + 1);
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float x0 = xp[t][kbase + j0];
                        const float x1 = xp[t][kbase + j0 + 1];
                        acc0[t] = fmaf(w00, x0, acc0[t]);
                        acc0[t] = fmaf(w01, x1, acc0[t]);
                        acc1[t] = fmaf(w10, x0, acc1[t]);
                        acc1[t] = fmaf(w11, x1, acc1[t]);
                    }
                }
            }
        } else if constexpr (IsNvfp4<Type>::value) {
            if (any_row) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 6;
                const std::uint8_t* wrow0 = w + std::uint64_t(r0s) * blocks * kBlockBytes;
                const std::uint8_t* wrow1 = w + std::uint64_t(r1s) * blocks * kBlockBytes;
                const int ja = lane;
                const int jb = lane + 32;
                for (int b = 0; b < blocks; ++b) {
                    const int kbase = b * 64;
                    const std::uint8_t* blk0 = wrow0 + std::uint64_t(b) * kBlockBytes;
                    const std::uint8_t* blk1 = wrow1 + std::uint64_t(b) * kBlockBytes;
                    const float w00 = decode_nvfp4_value(blk0, ja);
                    const float w01 = decode_nvfp4_value(blk0, jb);
                    const float w10 = decode_nvfp4_value(blk1, ja);
                    const float w11 = decode_nvfp4_value(blk1, jb);
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float xa = xp[t][kbase + ja];
                        const float xb = xp[t][kbase + jb];
                        acc0[t] = fmaf(w00, xa, acc0[t]);
                        acc0[t] = fmaf(w01, xb, acc0[t]);
                        acc1[t] = fmaf(w10, xa, acc1[t]);
                        acc1[t] = fmaf(w11, xb, acc1[t]);
                    }
                }
            }
        } else if constexpr (IsBlock32<Type>::value) {
            // Block-32 grouped down: stage each 256-K activation group for all routes
            // in padded LDS, then accumulate with FP16-operand V_DOT2_F32_F16.
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 5;
            const std::uint8_t* wrow0 = w + std::uint64_t(r0s) * blocks * kBlockBytes;
            const std::uint8_t* wrow1 = w + std::uint64_t(r1s) * blocks * kBlockBytes;
            const int block_local = lane >> 2;
            const int sub = lane & 3;
            const int ngroups = (blocks + 7) >> 3;
            const int sw = (tid >> 5) * 36 + (tid & 31);
            for (int g = 0; g < ngroups; ++g) {
                __syncthreads();
                const int kbase_g = g * 256;
                const int valid = min(8, blocks - g * 8) * 32;
                if (tid < valid) {
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] != nullptr)
                            s_xh[t * 288 + sw] = __float2half_rn(xp[t][kbase_g + tid]);
                    }
                }
                __syncthreads();
                if (!any_row) continue;
                const int b = g * 8 + block_local;
                if (b >= blocks) continue;
                float vw0[8], vw1[8];
                decode32_sub8<Type>(wrow0 + std::uint64_t(b) * kBlockBytes, sub, vw0);
                decode32_sub8<Type>(wrow1 + std::uint64_t(b) * kBlockBytes, sub, vw1);
                __half2 hw0[4], hw1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hw0[j] = __floats2half2_rn(vw0[2 * j], vw0[2 * j + 1]);
                    hw1[j] = __floats2half2_rn(vw1[2 * j], vw1[2 * j + 1]);
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    __half2 xv[4];
                    if constexpr (Type == kQ8_0) {
                        const __half* xp0 =
                            s_xh + t * 288 + block_local * 36 + sub * 8;
                        xv[0] = *reinterpret_cast<const __half2*>(xp0 + 0);
                        xv[1] = *reinterpret_cast<const __half2*>(xp0 + 2);
                        xv[2] = *reinterpret_cast<const __half2*>(xp0 + 4);
                        xv[3] = *reinterpret_cast<const __half2*>(xp0 + 6);
                    } else {
                        const __half* xl =
                            s_xh + t * 288 + block_local * 36 + sub * 4;
                        xv[0] = *reinterpret_cast<const __half2*>(xl + 0);
                        xv[1] = *reinterpret_cast<const __half2*>(xl + 2);
                        xv[2] = *reinterpret_cast<const __half2*>(xl + 16);
                        xv[3] = *reinterpret_cast<const __half2*>(xl + 18);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc0[t] = __builtin_amdgcn_fdot2(hw0[j], xv[j], acc0[t], false);
                        acc1[t] = __builtin_amdgcn_fdot2(hw1[j], xv[j], acc1[t], false);
                    }
                }
            }
        } else if constexpr (IsBlock256<Type>::value) {
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 8;
            const std::uint8_t* wrow0 = w + std::uint64_t(r0s) * blocks * kBlockBytes;
            const std::uint8_t* wrow1 = w + std::uint64_t(r1s) * blocks * kBlockBytes;
            for (int b = 0; b < blocks; ++b) {
                const int kbase = b * 256;
                __half2 xv_direct[4];
                if constexpr (NT == 1) {
                    if (any_row && xp[0] != nullptr) {
                        float xv[8];
                        load_x8<Type>(xp[0] + kbase, lane, xv);
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            xv_direct[j] = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
                    }
                } else {
                    __syncthreads();
                    const int sw = (tid >> 5) * 36 + (tid & 31);
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (xp[t] != nullptr)
                            s_xh[t * 288 + sw] = __float2half_rn(xp[t][kbase + tid]);
                    __syncthreads();
                }
                if (!any_row) continue;
                float vw0[8], vw1[8];
                int idx0[8], idx1[8];
                decode256<Type>(wrow0 + std::uint64_t(b) * kBlockBytes, lane, vw0, idx0);
                decode256<Type>(wrow1 + std::uint64_t(b) * kBlockBytes, lane, vw1, idx1);
                __half2 hw0[4], hw1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hw0[j] = __floats2half2_rn(vw0[2 * j], vw0[2 * j + 1]);
                    hw1[j] = __floats2half2_rn(vw1[2 * j], vw1[2 * j + 1]);
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] == nullptr) continue;
                    __half2 xv[4];
                    if constexpr (NT == 1) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) xv[j] = xv_direct[j];
                    } else {
                        load_x8_h_padded<Type>(s_xh + t * 288, lane, xv);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc0[t] = __builtin_amdgcn_fdot2(hw0[j], xv[j], acc0[t], false);
                        acc1[t] = __builtin_amdgcn_fdot2(hw1[j], xv[j], acc1[t], false);
                    }
                }
            }
        } else {
            if (any_row) {
                for (int kk = lane; kk < k; kk += 32) {
                    float w0, w1;
                    if constexpr (Type == kF32) {
                        const float* wf = reinterpret_cast<const float*>(w);
                        w0 = wf[std::uint64_t(r0s) * k + kk];
                        w1 = wf[std::uint64_t(r1s) * k + kk];
                    } else if constexpr (Type == kF16) {
                        const std::uint8_t* wr = w + std::uint64_t(r0s) * k * 2;
                        const std::uint8_t* wr1 = w + std::uint64_t(r1s) * k * 2;
                        w0 = fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * kk));
                        w1 = fp16_to_f32(detail::load_bytes<std::uint16_t>(wr1 + 2 * kk));
                    } else {
                        const std::uint8_t* wr = w + std::uint64_t(r0s) * k * 2;
                        const std::uint8_t* wr1 = w + std::uint64_t(r1s) * k * 2;
                        w0 = bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * kk));
                        w1 = bf16_to_f32(detail::load_bytes<std::uint16_t>(wr1 + 2 * kk));
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float xv = xp[t][kk];
                        acc0[t] = fmaf(w0, xv, acc0[t]);
                        acc1[t] = fmaf(w1, xv, acc1[t]);
                    }
                }
            }
        }

        if (any_row) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                if (active0) {
                    const float sum = warp_sum_32(acc0[t]);
                    if (lane == 0) out[std::uint64_t(out_route[t]) * out_stride + row0] = sum;
                }
                if (active1) {
                    const float sum = warp_sum_32(acc1[t]);
                    if (lane == 0) out[std::uint64_t(out_route[t]) * out_stride + row1] = sum;
                }
            }
        }
    }
}


template <std::uint32_t Type>
std::uint64_t grouped_row_bytes(int k) {
    if constexpr (IsBlock256<Type>::value)
        return std::uint64_t(k >> 8) * BlockBytes<Type>::value;
    else if constexpr (IsBlock32<Type>::value)
        return std::uint64_t(k >> 5) * BlockBytes<Type>::value;
    else if constexpr (IsBlock64<Type>::value)
        return std::uint64_t(k >> 6) * BlockBytes<Type>::value;
    else if constexpr (IsBlock128<Type>::value)
        return std::uint64_t(k >> 7) * BlockBytes<Type>::value;
    else if constexpr (IsNvfp4<Type>::value)
        return std::uint64_t(k >> 6) * 36;
    else
        return std::uint64_t(k) * BlockBytes<Type>::value;
}

template <std::uint32_t Type, int Act, int Planes = 2>
void launch_grouped_gate_up_impl(const std::uint8_t* const* wg, const std::uint8_t* const* wu,
                                 const int* counts, const int* offsets, int n_experts, int rows,
                                 int k, const float* x, int x_tokens, int max_count,
                                 const int* x_row_ids, int out_stride, float* out,
                                 float swiglu_limit, const float* pair_scale, float gate_cap,
                                 float up_cap, hipStream_t stream) {
    const unsigned gx = static_cast<unsigned>((rows + 15) / 16);
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const std::uint64_t wbytes =
        std::uint64_t(2) * std::uint64_t(n_experts) * std::uint64_t(rows) * grouped_row_bytes<Type>(k);
    const char* kernel_name = Act == 1   ? "grouped_moe_gate_up_clamped_r2_kernel"
                              : Act == 2 ? "grouped_moe_gate_up_geglu_r2_kernel"
                              : Act == 3 ? "grouped_moe_gate_up_situ_r2_kernel"
                                         : "grouped_moe_gate_up_silu_r2_kernel";
    auto launch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            kernel_name, gx, gy, 1, 256, 1, 1,
            static_cast<unsigned>((IsBlock256<Type>::value || IsBlock32<Type>::value)
                                       ? NT * 288 * sizeof(__half)
                                       : sizeof(__half)),
            wbytes + std::uint64_t(x_tokens) * k * 4ull,
            std::uint64_t(x_tokens) * rows * 4ull);
        grouped_gate_up_r2_kernel<Type, NT, Act, Planes><<<dim3(gx, gy, 1), 256, 0, stream>>>(
            wg, wu, counts, offsets, n_experts, rows, k, x, x_tokens, x_row_ids, out_stride,
            out, swiglu_limit, pair_scale, gate_cap, up_cap, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
    };
    const char* nt_env = std::getenv("ROCMINFER_RDNA2_MOE_NT");
    const int force_nt = nt_env ? std::atoi(nt_env) : 0;
    if (max_count <= 1)
        launch(std::integral_constant<int, 1>{});
    else if (max_count <= 2)
        launch(std::integral_constant<int, 2>{});
    else if (max_count <= 4)
        launch(std::integral_constant<int, 4>{});
    else if (force_nt >= 32)
        launch(std::integral_constant<int, 32>{});
    else if (force_nt >= 16)
        launch(std::integral_constant<int, 16>{});
    else
        launch(std::integral_constant<int, 8>{});
}

template <std::uint32_t Type>
void launch_grouped_gate_up(const std::uint8_t* const* wg, const std::uint8_t* const* wu,
                            const int* counts, const int* offsets, int n_experts, int rows,
                            int k, const float* x, int x_tokens, int max_count,
                            const int* x_row_ids, int out_stride, float* out,
                            hipStream_t stream) {
    launch_grouped_gate_up_impl<Type, 0>(wg, wu, counts, offsets, n_experts, rows, k, x,
                                         x_tokens, max_count, x_row_ids, out_stride, out,
                                         0.0f, stream);
}

template <std::uint32_t Type>
void launch_grouped_gate_up_clamped(const std::uint8_t* const* wg,
                                    const std::uint8_t* const* wu, const int* counts,
                                    const int* offsets, int n_experts, int rows, int k,
                                    const float* x, int x_tokens, int max_count,
                                    const int* x_row_ids, int out_stride, float* out,
                                    float swiglu_limit, hipStream_t stream) {
    launch_grouped_gate_up_impl<Type, 1>(wg, wu, counts, offsets, n_experts, rows, k, x,
                                         x_tokens, max_count, x_row_ids, out_stride, out,
                                         swiglu_limit, stream);
}

template <std::uint32_t Type>
void launch_grouped_gate_up_geglu(const std::uint8_t* const* wg, const std::uint8_t* const* wu,
                                  const int* counts, const int* offsets, int n_experts, int rows,
                                  int k, const float* x, int x_tokens, int max_count,
                                  const int* x_row_ids, int out_stride, float* out,
                                  hipStream_t stream) {
    launch_grouped_gate_up_impl<Type, 2>(wg, wu, counts, offsets, n_experts, rows, k, x,
                                         x_tokens, max_count, x_row_ids, out_stride, out,
                                         0.0f, stream);
}

template <std::uint32_t Type>
void launch_grouped_down(const std::uint8_t* const* w, const int* counts, const int* offsets,
                         int n_experts, int rows, int k, const float* x, int x_stride,
                         float* out, int out_stride, int max_count, hipStream_t stream) {
    const unsigned gx = static_cast<unsigned>((rows + 15) / 16);
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const std::uint64_t wbytes =
        std::uint64_t(n_experts) * std::uint64_t(rows) * grouped_row_bytes<Type>(k);
    auto launch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "grouped_moe_down_r2_kernel", gx, gy, 1, 256, 1, 1,
            static_cast<unsigned>((IsBlock256<Type>::value || IsBlock32<Type>::value)
                                       ? NT * 288 * sizeof(__half)
                                       : sizeof(__half)),
            wbytes, std::uint64_t(max_count) * rows * 4ull);
        grouped_down_r2_kernel<Type, NT><<<dim3(gx, gy, 1), 256, 0, stream>>>(
            w, counts, offsets, n_experts, rows, k, x, x_stride, out, out_stride, ts.slot,
            ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
    };
    const char* nt_env = std::getenv("ROCMINFER_RDNA2_MOE_NT");
    const int force_nt = nt_env ? std::atoi(nt_env) : 0;
    if (max_count <= 1)
        launch(std::integral_constant<int, 1>{});
    else if (max_count <= 2)
        launch(std::integral_constant<int, 2>{});
    else if (max_count <= 4)
        launch(std::integral_constant<int, 4>{});
    else if (force_nt >= 32)
        launch(std::integral_constant<int, 32>{});
    else if (force_nt >= 16)
        launch(std::integral_constant<int, 16>{});
    else if (max_count <= 8)
        launch(std::integral_constant<int, 8>{});
    else if constexpr (IsBlock64<Type>::value || IsNvfp4<Type>::value)
        launch(std::integral_constant<int, 16>{});
    else
        launch(std::integral_constant<int, 8>{});
}

template <int Act, int Planes = 2>
bool grouped_moe_gate_up_impl_f32(std::uint32_t type, const void* const* gate_ptrs,
                                  const void* const* up_ptrs, const int* counts,
                                  const int* slot_offsets, int n_experts, int rows, int k,
                                  const float* x, int x_tokens, int max_count,
                                  const int* x_row_ids, int out_stride, float* out,
                                  float swiglu_limit, const float* pair_scale, float gate_cap,
                                  float up_cap, hipStream_t stream) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || x_tokens <= 0 || max_count <= 0) return false;
    const auto* wg = reinterpret_cast<const std::uint8_t* const*>(gate_ptrs);
    const auto* wu = reinterpret_cast<const std::uint8_t* const*>(up_ptrs);
    auto run = [&](auto type_tag) {
        constexpr std::uint32_t Type = decltype(type_tag)::value;
        launch_grouped_gate_up_impl<Type, Act, Planes>(wg, wu, counts, slot_offsets, n_experts,
                                                        rows, k, x, x_tokens, max_count,
                                                        x_row_ids, out_stride, out,
                                                        swiglu_limit, pair_scale, gate_cap,
                                                        up_cap, stream);
    };
    switch (type) {
    case kF32: run(std::integral_constant<std::uint32_t, kF32>{}); return true;
    case kF16: run(std::integral_constant<std::uint32_t, kF16>{}); return true;
    case kBF16: run(std::integral_constant<std::uint32_t, kBF16>{}); return true;
    case kQ4_0: run(std::integral_constant<std::uint32_t, kQ4_0>{}); return true;
    case kQ4_1: run(std::integral_constant<std::uint32_t, kQ4_1>{}); return true;
    case kQ5_0: run(std::integral_constant<std::uint32_t, kQ5_0>{}); return true;
    case kQ5_1: run(std::integral_constant<std::uint32_t, kQ5_1>{}); return true;
    case kQ8_0: run(std::integral_constant<std::uint32_t, kQ8_0>{}); return true;
    case kIQ4_NL: run(std::integral_constant<std::uint32_t, kIQ4_NL>{}); return true;
    case kMXFP4: run(std::integral_constant<std::uint32_t, kMXFP4>{}); return true;
    case kQ2_0: run(std::integral_constant<std::uint32_t, kQ2_0>{}); return true;
    case kNVFP4: run(std::integral_constant<std::uint32_t, kNVFP4>{}); return true;
    case kQ2_K: run(std::integral_constant<std::uint32_t, kQ2_K>{}); return true;
    case kQ3_K: run(std::integral_constant<std::uint32_t, kQ3_K>{}); return true;
    case kQ4_K: run(std::integral_constant<std::uint32_t, kQ4_K>{}); return true;
    case kQ4_K_NATIVE: run(std::integral_constant<std::uint32_t, kQ4_K_NATIVE>{}); return true;
    case kQ5_K: run(std::integral_constant<std::uint32_t, kQ5_K>{}); return true;
    case kQ6_K: run(std::integral_constant<std::uint32_t, kQ6_K>{}); return true;
    case kIQ2_XXS: run(std::integral_constant<std::uint32_t, kIQ2_XXS>{}); return true;
    case kIQ2_XS: run(std::integral_constant<std::uint32_t, kIQ2_XS>{}); return true;
    case kIQ3_XXS: run(std::integral_constant<std::uint32_t, kIQ3_XXS>{}); return true;
    case kIQ1_S: run(std::integral_constant<std::uint32_t, kIQ1_S>{}); return true;
    case kIQ3_S: run(std::integral_constant<std::uint32_t, kIQ3_S>{}); return true;
    case kIQ2_S: run(std::integral_constant<std::uint32_t, kIQ2_S>{}); return true;
    case kIQ4_XS: run(std::integral_constant<std::uint32_t, kIQ4_XS>{}); return true;
    case kIQ1_M: run(std::integral_constant<std::uint32_t, kIQ1_M>{}); return true;
    case kTQ1_0: run(std::integral_constant<std::uint32_t, kTQ1_0>{}); return true;
    case kTQ2_0: run(std::integral_constant<std::uint32_t, kTQ2_0>{}); return true;
    default: return false;
    }
}

bool grouped_moe_gate_up_silu_f32(std::uint32_t type, const void* const* gate_ptrs,
                                  const void* const* up_ptrs, const int* counts,
                                  const int* slot_offsets, int n_experts, int rows, int k,
                                  const float* x, int x_tokens, int max_count,
                                  const int* x_row_ids, int out_stride, float* out,
                                  hipStream_t stream) {
    // Split variant (opt-in, ROCMINFER_RDNA2_MOE_SPLIT_GATE_UP=1): run the single-plane form of
    // this kernel twice and fuse silu*mul. Motivation: the merged kernel decodes both planes per
    // block and is the lowest-bandwidth kernel in every MoE family measured (184-222 GB/s) while
    // the down kernel on the same layers reaches 254-333 GB/s.
    //
    // Buffer sizing (this was the bug in the first attempt, which produced corrupt tokens): the
    // kernel writes to `out + route * out_stride + row`, where `route` runs over the *route*
    // space (slot_offsets[e] + counts[e], i.e. up to T*topk), NOT over x_tokens. Sizing the
    // scratch by x_tokens * out_stride under-allocates by the top-k factor in decode and writes
    // out of bounds.
    if (std::getenv("ROCMINFER_RDNA2_MOE_SPLIT_GATE_UP") != nullptr) {
        // `counts` and `slot_offsets` are DEVICE pointers (this is the fused-launch API); the
        // first version of this path dereferenced counts[] on the host, which crashed. Only the
        // host-known bound is available here: routes <= x_tokens * max_count? No - be exact:
        // the caller's `out` is sized by the caller for the whole route space, so the scratch
        // must match the same bound. `max_count` is the max routes per expert and n_experts is
        // the batch size, so n_experts * max_count is a conservative upper bound on routes.
        const std::size_t max_routes = std::size_t(n_experts) * std::size_t(max_count);
        const std::size_t elems = max_routes * std::size_t(out_stride);
        static float* up_dev = nullptr;
        static std::size_t up_cap = 0;
        if (up_cap < elems) {
            if (up_dev != nullptr) (void)hipFree(up_dev);
            if (hipMalloc(reinterpret_cast<void**>(&up_dev), elems * sizeof(float)) !=
                hipSuccess) {
                up_dev = nullptr;
                up_cap = 0;
                return false;
            }
            up_cap = elems;
        }
        const bool ok_g = grouped_moe_gate_up_impl_f32<0, 1>(
            type, gate_ptrs, up_ptrs, counts, slot_offsets, n_experts, rows, k, x, x_tokens,
            max_count, x_row_ids, out_stride, out, 0.0f, nullptr, 0.0f, 0.0f, stream);
        if (!ok_g) return false;
        const bool ok_u = grouped_moe_gate_up_impl_f32<0, 1>(
            type, up_ptrs, up_ptrs, counts, slot_offsets, n_experts, rows, k, x, x_tokens,
            max_count, x_row_ids, out_stride, up_dev, 0.0f, nullptr, 0.0f, 0.0f, stream);
        if (!ok_u) return false;
        silu_mul_f32(out, up_dev, static_cast<int>(elems), out, stream);
        return true;
    }
    return grouped_moe_gate_up_impl_f32<0>(type, gate_ptrs, up_ptrs, counts, slot_offsets,
                                            n_experts, rows, k, x, x_tokens, max_count,
                                            x_row_ids, out_stride, out, 0.0f, nullptr, 0.0f,
                                            0.0f, stream);
}

bool grouped_moe_gate_up_geglu_f32(std::uint32_t type, const void* const* gate_ptrs,
                                   const void* const* up_ptrs, const int* counts,
                                   const int* slot_offsets, int n_experts, int rows, int k,
                                   const float* x, int x_tokens, int max_count,
                                   const int* x_row_ids, int out_stride, float* out,
                                   hipStream_t stream) {
    return grouped_moe_gate_up_impl_f32<2>(type, gate_ptrs, up_ptrs, counts, slot_offsets,
                                            n_experts, rows, k, x, x_tokens, max_count,
                                            x_row_ids, out_stride, out, 0.0f, nullptr, 0.0f,
                                            0.0f, stream);
}

bool grouped_moe_gate_up_clamped_f32(std::uint32_t type, const void* const* gate_ptrs,
                                     const void* const* up_ptrs, const int* counts,
                                     const int* slot_offsets, int n_experts, int rows, int k,
                                     const float* x, int x_tokens, int max_count,
                                     const int* x_row_ids, int out_stride, float* out,
                                     float swiglu_limit, hipStream_t stream) {
    return grouped_moe_gate_up_impl_f32<1>(type, gate_ptrs, up_ptrs, counts, slot_offsets,
                                            n_experts, rows, k, x, x_tokens, max_count,
                                            x_row_ids, out_stride, out, swiglu_limit, nullptr,
                                            0.0f, 0.0f, stream);
}

// Inkling2 capped SwiGLU ("situ"): out = cap(gate)*sigmoid(gate) * cap(up), gate/up scaled
// by the expert's pair scale. `pair_scale` is indexed by blockIdx.y (expert id for grouped
// launches, job index for ungrouped launches), matching grouped_gate_up_r2_kernel.
bool grouped_moe_gate_up_situ_f32(std::uint32_t type, const void* const* gate_ptrs,
                                  const void* const* up_ptrs, const int* counts,
                                  const int* slot_offsets, int n_experts, int rows, int k,
                                  const float* x, int x_tokens, int max_count,
                                  const int* x_row_ids, int out_stride, float* out,
                                  const float* pair_scale, float gate_cap, float up_cap,
                                  hipStream_t stream) {
    return grouped_moe_gate_up_impl_f32<3>(type, gate_ptrs, up_ptrs, counts, slot_offsets,
                                            n_experts, rows, k, x, x_tokens, max_count,
                                            x_row_ids, out_stride, out, 0.0f, pair_scale,
                                            gate_cap, up_cap, stream);
}

bool grouped_moe_down_f32(std::uint32_t type, const void* const* w_ptrs, const int* counts,
                          const int* slot_offsets, int n_experts, int rows, int k,
                          const float* x, int x_stride, float* out, int out_stride,
                          int max_count, hipStream_t stream) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || max_count <= 0) return false;
    const auto* w = reinterpret_cast<const std::uint8_t* const*>(w_ptrs);
    switch (type) {
    case kF32: launch_grouped_down<kF32>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kF16: launch_grouped_down<kF16>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kBF16: launch_grouped_down<kBF16>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ4_0: launch_grouped_down<kQ4_0>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ4_1: launch_grouped_down<kQ4_1>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ5_1: launch_grouped_down<kQ5_1>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ5_0: launch_grouped_down<kQ5_0>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ8_0: launch_grouped_down<kQ8_0>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ4_NL: launch_grouped_down<kIQ4_NL>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kMXFP4: launch_grouped_down<kMXFP4>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ2_0: launch_grouped_down<kQ2_0>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kNVFP4: launch_grouped_down<kNVFP4>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ2_K: launch_grouped_down<kQ2_K>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ3_K: launch_grouped_down<kQ3_K>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ4_K: launch_grouped_down<kQ4_K>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ4_K_NATIVE: launch_grouped_down<kQ4_K_NATIVE>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ5_K: launch_grouped_down<kQ5_K>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ6_K: launch_grouped_down<kQ6_K>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ2_XXS: launch_grouped_down<kIQ2_XXS>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ2_XS: launch_grouped_down<kIQ2_XS>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ3_XXS: launch_grouped_down<kIQ3_XXS>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ1_S: launch_grouped_down<kIQ1_S>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ3_S: launch_grouped_down<kIQ3_S>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ2_S: launch_grouped_down<kIQ2_S>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ4_XS: launch_grouped_down<kIQ4_XS>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kIQ1_M: launch_grouped_down<kIQ1_M>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kTQ1_0: launch_grouped_down<kTQ1_0>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kTQ2_0: launch_grouped_down<kTQ2_0>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    default: return false;
    }
}

void grouped_moe_reduce_f32(const float* partial, const float* weights,
                            const int* token_routes, int tokens, int top_k, int width,
                            float* out, hipStream_t stream) {
    if (tokens <= 0 || top_k <= 0 || width <= 0) return;
    const unsigned gx = static_cast<unsigned>((width + 255) / 256);
    const unsigned gy = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "grouped_moe_reduce_kernel", gx, gy, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * top_k * width * 4ull,
        std::uint64_t(tokens) * width * 4ull);
    grouped_moe_reduce_kernel<<<dim3(gx, gy, 1), 256, 0, stream>>>(
        partial, weights, token_routes, tokens, top_k, width, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

__global__ void grouped_moe_reduce_add_window_kernel(
    const float* __restrict__ partial, const float* __restrict__ weights,
    const int* __restrict__ token_routes, int tokens, int top_k, int width,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int col = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int token = int(blockIdx.y);
    if (token >= tokens || col >= width) return;
    float acc = 0.0f;
    const int* routes = token_routes + std::uint64_t(token) * top_k;
    for (int j = 0; j < top_k; ++j) {
        const int slot = routes[j];
        if (slot >= 0)
            acc = fmaf(weights[slot], partial[std::uint64_t(slot) * width + col], acc);
    }
    out[std::uint64_t(token) * width + col] += acc;
}

void grouped_moe_reduce_add_window_f32(const float* partial, const float* weights,
                                       const int* token_routes, int tokens, int top_k,
                                       int width, float* out, hipStream_t stream) {
    if (tokens <= 0 || top_k <= 0 || width <= 0) return;
    const unsigned gx = static_cast<unsigned>((width + 255) / 256);
    const unsigned gy = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "grouped_moe_reduce_add_window_kernel", gx, gy, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * top_k * width * 4ull,
        std::uint64_t(tokens) * width * 4ull);
    grouped_moe_reduce_add_window_kernel<<<dim3(gx, gy, 1), 256, 0, stream>>>(
        partial, weights, token_routes, tokens, top_k, width, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void quantize_x_i8_f32(const float* x, int rows, int k, std::int8_t* xq, float* sx,
                       std::int32_t* sumq, hipStream_t stream) {
    if (rows <= 0 || k <= 0) return;
    const int blocks_per_row = k >> 5;
    const int total = rows * blocks_per_row;
    const unsigned grid = static_cast<unsigned>((total + 31) / 32);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "quantize_x_i8_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(rows) * k * 4ull,
        std::uint64_t(rows) * k + std::uint64_t(total) * 8ull);
    quantize_x_i8_kernel<<<grid, 256, 0, stream>>>(x, rows, k, xq, sx, sumq, ts.slot,
                                                    ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

// Convert stored Q4_K superblocks into the native layout: d/dmin halves, the eight
// 6-bit scales and mins pre-unpacked to u8, and the 128 code bytes unchanged.
void q4k_native_convert(const std::uint8_t* src, std::uint64_t blocks, std::uint8_t* dst) {
    for (std::uint64_t b = 0; b < blocks; ++b) {
        const std::uint8_t* s = src + b * 144;
        std::uint8_t* o = dst + b * 148;
        o[0] = s[0];
        o[1] = s[1];
        o[2] = s[2];
        o[3] = s[3];
        for (int j = 0; j < 8; ++j) {
            int sc, mn;
            if (j < 4) {
                sc = s[4 + j] & 63;
                mn = s[8 + j] & 63;
            } else {
                sc = (s[8 + j] & 0xF) | ((s[j] >> 6) << 4);
                mn = (s[8 + j] >> 4) | ((s[4 + j] >> 6) << 4);
            }
            o[4 + j] = static_cast<std::uint8_t>(sc);
            o[12 + j] = static_cast<std::uint8_t>(mn);
        }
        std::memcpy(o + 20, s + 16, 128);
    }
}

template <int NT, int NROW>
__launch_bounds__(256) __global__ void matmul_q8_0_i8_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k,
    const std::int8_t* __restrict__ xq, const float* __restrict__ sx, int tokens,
    int out_stride, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // blockIdx.x is the token group so all token groups of one row block are scheduled as
    // consecutive blocks and reuse the same weight tile through L1/L2 instead of re-reading
    // the matrix from DRAM once per group.
    const int row0 = (int(blockIdx.y) * 8 + warp) * NROW;
    const int token0 = int(blockIdx.x) * NT;
    if (row0 >= rows || token0 >= tokens) return;
    const int blocks = k >> 5;
    const int block_local = lane >> 2;
    const int sub = lane & 3;
    float acc[NROW][NT];
#pragma unroll
    for (int r = 0; r < NROW; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    bool row_ok[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) row_ok[r] = row0 + r < rows;
    for (int b0 = 0; b0 < blocks; b0 += 8) {
        const int b = b0 + block_local;
        if (b >= blocks) continue;
        std::uint64_t qw[NROW];
        float dw[NROW];
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
            if (!row_ok[r]) {
                qw[r] = 0;
                dw[r] = 0.0f;
                continue;
            }
            const std::uint8_t* blk =
                w + (std::uint64_t(row0 + r) * blocks + b) * 34;
            dw[r] = detail::half_at(blk);
            qw[r] = detail::load_bytes<std::uint64_t>(blk + 2 + sub * 8);
        }
        const int kpos = b * 32 + sub * 8;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tok = token0 + t;
            if (tok >= tokens) continue;
            const auto* xp = reinterpret_cast<const std::uint8_t*>(xq) +
                             std::uint64_t(tok) * k + kpos;
            const std::uint64_t xw = detail::load_bytes<std::uint64_t>(xp);
            const std::uint32_t x0 = static_cast<std::uint32_t>(xw);
            const std::uint32_t x1 = static_cast<std::uint32_t>(xw >> 32);
            const float xscale = sx[std::uint64_t(tok) * blocks + b];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                if (!row_ok[r]) continue;
                const std::uint32_t q0 = static_cast<std::uint32_t>(qw[r]);
                const std::uint32_t q1 = static_cast<std::uint32_t>(qw[r] >> 32);
                int dp = i8_sdot4(q0, x0, 0);
                dp = i8_sdot4(q1, x1, dp);
                acc[r][t] = fmaf(dw[r] * xscale, float(dp), acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        if (!row_ok[r]) continue;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tok = token0 + t;
            if (tok >= tokens) continue;
            const float sum = warp_sum_32(acc[r][t]);
            if (lane == 0) out[std::uint64_t(tok) * out_stride + row0 + r] = sum;
        }
    }
}

// Fused T=1 Q8_0 A8 GEMV: quantize the activation vector once per workgroup into LDS using
// the same per-32-block rounding as quantize_x_i8_f32, then reuse it across the four weight
// rows each warp owns. Removes a separate quantize launch per linear for single-token decode.
__launch_bounds__(256) __global__ void matmul_q8_0_i8_fused_t1_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    extern __shared__ std::uint8_t sh[];
    const int blocks = k >> 5;
    std::int8_t* sxq = reinterpret_cast<std::int8_t*>(sh);
    float* ssx = reinterpret_cast<float*>(sh + ((k + 7) & ~7));
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int b = warp; b < blocks; b += 8) {
        const float v = x[b * 32 + lane];
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int qi = __float2int_rn(v * inv);
        qi = max(-127, min(127, qi));
        sxq[b * 32 + lane] = static_cast<std::int8_t>(qi);
        if (lane == 0) ssx[b] = amax * (1.0f / 127.0f);
    }
    __syncthreads();
    constexpr int NROW = 4;
    const int row0 = (int(blockIdx.x) * 8 + warp) * NROW;
    if (row0 >= rows) return;
    const int block_local = lane >> 2;
    const int sub = lane & 3;
    float acc[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) acc[r] = 0.0f;
    bool row_ok[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) row_ok[r] = row0 + r < rows;
    for (int b0 = 0; b0 < blocks; b0 += 8) {
        const int b = b0 + block_local;
        if (b >= blocks) continue;
        std::uint64_t qw[NROW];
        float dw[NROW];
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
            if (!row_ok[r]) {
                qw[r] = 0;
                dw[r] = 0.0f;
                continue;
            }
            const std::uint8_t* blk =
                w + (std::uint64_t(row0 + r) * blocks + b) * 34;
            dw[r] = detail::half_at(blk);
            qw[r] = detail::load_bytes<std::uint64_t>(blk + 2 + sub * 8);
        }
        const std::uint64_t xw =
            *reinterpret_cast<const std::uint64_t*>(sxq + b * 32 + sub * 8);
        const std::uint32_t x0 = static_cast<std::uint32_t>(xw);
        const std::uint32_t x1 = static_cast<std::uint32_t>(xw >> 32);
        const float xscale = ssx[b];
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
            if (!row_ok[r]) continue;
            const std::uint32_t q0 = static_cast<std::uint32_t>(qw[r]);
            const std::uint32_t q1 = static_cast<std::uint32_t>(qw[r] >> 32);
            int dp = i8_sdot4(q0, x0, 0);
            dp = i8_sdot4(q1, x1, dp);
            acc[r] = fmaf(dw[r] * xscale, float(dp), acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        if (!row_ok[r]) continue;
        const float sum = warp_sum_32(acc[r]);
        if (lane == 0) out[row0 + r] = sum;
    }
}

// Two-term int8 activation decomposition: x ~= s0*q0 + s1*q1 per 32-value block (q1
// captures the residual of the first rounding), giving near-int16 activation precision while
// keeping V_DOT4_I32_I8 weight reads unchanged.
__launch_bounds__(256) __global__ void quantize_x_i8_x2_kernel(
    const float* __restrict__ x, int rows, int k, std::int8_t* __restrict__ xq0,
    std::int8_t* __restrict__ xq1, float* __restrict__ sx0, float* __restrict__ sx1,
    std::int32_t* __restrict__ sumq0, std::int32_t* __restrict__ sumq1,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int lane = int(threadIdx.x) & 31;
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int blocks_per_row = k >> 5;
    const int total = rows * blocks_per_row;
    if (warp_global >= total) return;
    const int row = warp_global / blocks_per_row;
    const int blk = warp_global - row * blocks_per_row;
    const float* xp = x + std::uint64_t(row) * k + blk * 32;
    const float v = xp[lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float s0 = amax * (1.0f / 127.0f);
    const float inv0 = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q0 = __float2int_rn(v * inv0);
    q0 = max(-127, min(127, q0));
    const float r = v - float(q0) * s0;
    float amax1 = fabsf(r);
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        amax1 = fmaxf(amax1, __shfl_xor(amax1, off, 32));
    const float s1 = amax1 * (1.0f / 127.0f);
    const float inv1 = amax1 > 0.0f ? (127.0f / amax1) : 0.0f;
    int q1 = __float2int_rn(r * inv1);
    q1 = max(-127, min(127, q1));
    const std::uint64_t idx = std::uint64_t(row) * k + blk * 32 + lane;
    xq0[idx] = static_cast<std::int8_t>(q0);
    xq1[idx] = static_cast<std::int8_t>(q1);
    int sum0 = q0, sum1 = q1;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        sum0 += __shfl_xor(sum0, off, 32);
        sum1 += __shfl_xor(sum1, off, 32);
    }
    if (lane == 0) {
        sx0[warp_global] = s0;
        sx1[warp_global] = s1;
        sumq0[warp_global] = sum0;
        sumq1[warp_global] = sum1;
    }
}

void quantize_x_i8_x2_f32(const float* x, int rows, int k, std::int8_t* xq0,
                          std::int8_t* xq1, float* sx0, float* sx1, std::int32_t* sumq0,
                          std::int32_t* sumq1, hipStream_t stream) {
    if (rows <= 0 || k <= 0) return;
    const int blocks_per_row = k >> 5;
    const int total = rows * blocks_per_row;
    const unsigned grid = static_cast<unsigned>((total + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "quantize_x_i8_x2_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(rows) * k * 4ull,
        std::uint64_t(rows) * k * 2ull + std::uint64_t(total) * 16ull);
    quantize_x_i8_x2_kernel<<<grid, 256, 0, stream>>>(
        x, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int NT, int NROW>
__launch_bounds__(256) __global__ void matmul_q8_0_i8_x2_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const std::int8_t* __restrict__ xq0,
    const std::int8_t* __restrict__ xq1, const float* __restrict__ sx0,
    const float* __restrict__ sx1, int tokens, int out_stride, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (int(blockIdx.y) * 8 + warp) * NROW;
    const int token0 = int(blockIdx.x) * NT;
    if (row0 >= rows || token0 >= tokens) return;
    const int blocks = k >> 5;
    const int block_local = lane >> 2;
    const int sub = lane & 3;
    float acc[NROW][NT];
#pragma unroll
    for (int r = 0; r < NROW; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    bool row_ok[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) row_ok[r] = row0 + r < rows;
    for (int b0 = 0; b0 < blocks; b0 += 8) {
        const int b = b0 + block_local;
        if (b >= blocks) continue;
        std::uint64_t qw[NROW];
        float dw[NROW];
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
            if (!row_ok[r]) {
                qw[r] = 0;
                dw[r] = 0.0f;
                continue;
            }
            const std::uint8_t* blk = w + (std::uint64_t(row0 + r) * blocks + b) * 34;
            dw[r] = detail::half_at(blk);
            qw[r] = detail::load_bytes<std::uint64_t>(blk + 2 + sub * 8);
        }
        const int kpos = b * 32 + sub * 8;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tok = token0 + t;
            if (tok >= tokens) continue;
            const std::uint64_t off = std::uint64_t(tok) * k + kpos;
            const std::uint64_t w0 = detail::load_bytes<std::uint64_t>(
                reinterpret_cast<const std::uint8_t*>(xq0) + off);
            const std::uint64_t w1 = detail::load_bytes<std::uint64_t>(
                reinterpret_cast<const std::uint8_t*>(xq1) + off);
            const std::uint32_t x00 = static_cast<std::uint32_t>(w0);
            const std::uint32_t x01 = static_cast<std::uint32_t>(w0 >> 32);
            const std::uint32_t x10 = static_cast<std::uint32_t>(w1);
            const std::uint32_t x11 = static_cast<std::uint32_t>(w1 >> 32);
            const float xs0 = sx0[std::uint64_t(tok) * blocks + b];
            const float xs1 = sx1[std::uint64_t(tok) * blocks + b];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                if (!row_ok[r]) continue;
                const std::uint32_t q0 = static_cast<std::uint32_t>(qw[r]);
                const std::uint32_t q1 = static_cast<std::uint32_t>(qw[r] >> 32);
                int dp0 = i8_sdot4(q0, x00, 0);
                dp0 = i8_sdot4(q1, x01, dp0);
                int dp1 = i8_sdot4(q0, x10, 0);
                dp1 = i8_sdot4(q1, x11, dp1);
                const float c = fmaf(dw[r] * xs1, float(dp1), dw[r] * xs0 * float(dp0));
                acc[r][t] += c;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        if (!row_ok[r]) continue;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tok = token0 + t;
            if (tok >= tokens) continue;
            const float sum = warp_sum_32(acc[r][t]);
            if (lane == 0) out[std::uint64_t(tok) * out_stride + row0 + r] = sum;
        }
    }
}

void matmul_q8_0_i8_x2_f32(const void* w_dev, int rows, int k, const std::int8_t* xq0,
                           const std::int8_t* xq1, const float* sx0, const float* sx1,
                           int tokens, int out_stride, float* out, hipStream_t stream) {
    if (rows <= 0 || k <= 0 || tokens <= 0 || (k & 31) != 0) return;
    const auto* w = static_cast<const std::uint8_t*>(w_dev);
    const std::uint64_t wbytes = std::uint64_t(rows) * std::uint64_t(k >> 5) * 34ull;
    const int nt = tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4
                  : tokens <= 8 ? 8 : 16;
    const unsigned token_blocks = static_cast<unsigned>((tokens + nt - 1) / nt);
    const int nrow = nt <= 4 ? 4 : 2;
    const unsigned row_blocks = static_cast<unsigned>((rows + 8 * nrow - 1) / (8 * nrow));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_q8_0_i8_x2_kernel", token_blocks, row_blocks, 1, 256, 1, 1, 0,
        wbytes * std::uint64_t(token_blocks),
        std::uint64_t(tokens) * std::uint64_t(rows) * 4ull);
    const dim3 grid(token_blocks, row_blocks, 1);
    switch (nt) {
    case 16:
        matmul_q8_0_i8_x2_kernel<16, 2><<<grid, 256, 0, stream>>>(
            w, rows, k, xq0, xq1, sx0, sx1, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    case 8:
        matmul_q8_0_i8_x2_kernel<8, 2><<<grid, 256, 0, stream>>>(
            w, rows, k, xq0, xq1, sx0, sx1, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    case 4:
        matmul_q8_0_i8_x2_kernel<4, 4><<<grid, 256, 0, stream>>>(
            w, rows, k, xq0, xq1, sx0, sx1, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    case 2:
        matmul_q8_0_i8_x2_kernel<2, 4><<<grid, 256, 0, stream>>>(
            w, rows, k, xq0, xq1, sx0, sx1, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    default:
        matmul_q8_0_i8_x2_kernel<1, 4><<<grid, 256, 0, stream>>>(
            w, rows, k, xq0, xq1, sx0, sx1, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void matmul_q8_0_i8_fused_t1_f32(const void* w_dev, int rows, int k, const float* x,
                                 float* out, hipStream_t stream) {
    if (rows <= 0 || k <= 0 || (k & 31) != 0) return;
    const auto* w = static_cast<const std::uint8_t*>(w_dev);
    const int blocks = k >> 5;
    const unsigned row_blocks = static_cast<unsigned>((rows + 31) / 32);
    const std::size_t smem = static_cast<std::size_t>((k + 7) & ~7) +
                             static_cast<std::size_t>(blocks) * 4;
    const std::uint64_t wbytes = std::uint64_t(rows) * std::uint64_t(blocks) * 34ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_q8_0_i8_fused_t1_kernel", row_blocks, 1, 1, 256, 1, 1,
        static_cast<unsigned>(smem), wbytes + std::uint64_t(k) * 4ull,
        std::uint64_t(rows) * 4ull);
    matmul_q8_0_i8_fused_t1_kernel<<<row_blocks, 256, smem, stream>>>(
        w, rows, k, x, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

// RDNA2 MMQ: 32 tokens x 32 rows per block. lane=token, warp=4 rows.
// Activations staged in LDS with coalesced global loads (8 threads/token contiguous).
// Weight bytes reused across 32 token lanes. Q8_0 only.
__launch_bounds__(256) __global__ void matmul_q8_0_i8_mmq_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k,
    const std::int8_t* __restrict__ xq, const float* __restrict__ sx,
    int tokens, int out_stride, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ uint32_t s_xq[8][33];   // [dword][token] padded
    __shared__ float    s_sx[32];       // [token]

    const int tid  = threadIdx.x;
    const int lane = tid & 31;          // token
    const int warp = tid >> 5;          // 0..7
    const int row0 = (int(blockIdx.y) * 8 + warp) * 4;
    const int tok_base = int(blockIdx.x) * 32;
    const int tok  = tok_base + lane;
    const bool tok_ok = tok < tokens;
    const int blocks = k >> 5;

    // load mapping: 8 threads per token, contiguous 4-byte chunks
    const int load_tok = tid >> 3;      // 0..31
    const int load_dw  = tid & 7;       // 0..7
    const int gtok = tok_base + load_tok;
    const bool gtok_ok = gtok < tokens;

    float acc0=0.f, acc1=0.f, acc2=0.f, acc3=0.f;

    for (int b = 0; b < blocks; ++b) {
        // Coalesced load: 8 contiguous dwords per token.
        uint32_t xv = 0;
        if (gtok_ok) {
            const std::uint8_t* xp = reinterpret_cast<const std::uint8_t*>(xq) + (size_t)gtok * k + b * 32 + load_dw * 4;
            xv = *reinterpret_cast<const uint32_t*>(xp);
        }
        s_xq[load_dw][load_tok] = xv;
        if (tid < 32) {
            s_sx[tid] = (tok_base + tid < tokens) ? sx[(size_t)(tok_base + tid) * blocks + b] : 0.0f;
        }
        __syncthreads();

        const uint32_t xw0 = s_xq[0][lane];
        const uint32_t xw1 = s_xq[1][lane];
        const uint32_t xw2 = s_xq[2][lane];
        const uint32_t xw3 = s_xq[3][lane];
        const uint32_t xw4 = s_xq[4][lane];
        const uint32_t xw5 = s_xq[5][lane];
        const uint32_t xw6 = s_xq[6][lane];
        const uint32_t xw7 = s_xq[7][lane];
        const float xsc = s_sx[lane];

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int row = row0 + rr;
            if (row >= rows) continue;
            const std::uint8_t* blk = w + ((size_t)row * blocks + b) * 34;
            const float d = detail::half_at(blk);
            const std::uint8_t* qs = blk + 2;
            int dp = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 0),  (int)xw0, 0);
            dp     = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 4),  (int)xw1, dp);
            dp     = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 8),  (int)xw2, dp);
            dp     = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 12), (int)xw3, dp);
            dp     = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 16), (int)xw4, dp);
            dp     = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 20), (int)xw5, dp);
            dp     = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 24), (int)xw6, dp);
            dp     = i8_sdot4((int)*reinterpret_cast<const uint32_t*>(qs + 28), (int)xw7, dp);
            float &acc = (rr==0?acc0: rr==1?acc1: rr==2?acc2:acc3);
            acc = fmaf(d * xsc, (float)dp, acc);
        }
        __syncthreads();
    }

    if (!tok_ok) return;
    const int out_base = tok * out_stride;
    if (row0 + 0 < rows) out[out_base + row0 + 0] = acc0;
    if (row0 + 1 < rows) out[out_base + row0 + 1] = acc1;
    if (row0 + 2 < rows) out[out_base + row0 + 2] = acc2;
    if (row0 + 3 < rows) out[out_base + row0 + 3] = acc3;
}


int q8_0_prepack_qs_stride(int k) { return (k >> 5) * 32 + 32; }
int q8_0_prepack_d_stride(int k) { return (k >> 5) + 1; }

void prepack_q8_0_cpu(const void* src, int rows, int k,
                      std::uint8_t* dst_qs, float* dst_d) {
    const int blocks = k >> 5;
    const int qs_stride = blocks * 32 + 32;
    const int d_stride = blocks + 1;
    const auto* w = static_cast<const std::uint8_t*>(src);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            const std::uint8_t* blk = w + (std::uint64_t(r) * blocks + b) * 34;
            std::uint16_t dval;
            std::memcpy(&dval, blk, sizeof(dval));
            const std::uint32_t sign = (std::uint32_t)(dval & 0x8000u) << 16;
            const std::uint32_t exp = (dval >> 10) & 0x1Fu;
            const std::uint32_t man = dval & 0x3FFu;
            std::uint32_t bits;
            if (exp == 0) {
                if (man == 0) bits = sign;
                else {
                    int e = -14; std::uint32_t m = man;
                    while ((m & 0x400u) == 0) { m <<= 1; --e; }
                    m &= 0x3FFu;
                    bits = sign | ((std::uint32_t)(e + 127) << 23) | (m << 13);
                }
            } else if (exp == 31) {
                bits = sign | 0x7F800000u | (man << 13);
            } else {
                bits = sign | ((exp + 112u) << 23) | (man << 13);
            }
            union { std::uint32_t u; float f; } dconv; dconv.u = bits;
            dst_d[std::uint64_t(r) * d_stride + b] = dconv.f;
            std::memcpy(dst_qs + std::uint64_t(r) * qs_stride + std::uint64_t(b) * 32, blk + 2, 32);
        }
    }
}

__launch_bounds__(256) __global__ void prepack_q8_0_kernel(
    const std::uint8_t* __restrict__ src, int rows, int k,
    std::uint8_t* __restrict__ dst_qs, float* __restrict__ dst_d) {
    const int blocks = k >> 5;
    const int qs_stride = blocks * 32 + 32;
    const int d_stride = blocks + 1;
    const std::uint64_t total = std::uint64_t(rows) * std::uint64_t(blocks);
    for (std::uint64_t idx = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += std::uint64_t(gridDim.x) * blockDim.x) {
        const std::uint64_t r = idx / static_cast<std::uint64_t>(blocks);
        const int b = static_cast<int>(idx - r * static_cast<std::uint64_t>(blocks));
        const std::uint8_t* blk = src + idx * 34ull;
        const std::uint16_t dval = *reinterpret_cast<const std::uint16_t*>(blk);
        const std::uint32_t sign = (std::uint32_t)(dval & 0x8000u) << 16;
        const std::uint32_t exp = (dval >> 10) & 0x1Fu;
        const std::uint32_t man = dval & 0x3FFu;
        std::uint32_t bits;
        if (exp == 0) {
            if (man == 0) bits = sign;
            else {
                int e = -14; std::uint32_t m = man;
                while ((m & 0x400u) == 0) { m <<= 1; --e; }
                m &= 0x3FFu;
                bits = sign | ((std::uint32_t)(e + 127) << 23) | (m << 13);
            }
        } else if (exp == 31) {
            bits = sign | 0x7F800000u | (man << 13);
        } else {
            bits = sign | ((exp + 112u) << 23) | (man << 13);
        }
        union { std::uint32_t u; float f; } dconv; dconv.u = bits;
        dst_d[r * static_cast<std::uint64_t>(d_stride) + b] = dconv.f;
        const std::uint32_t* qsrc = reinterpret_cast<const std::uint32_t*>(blk + 2);
        std::uint32_t* qdst = reinterpret_cast<std::uint32_t*>(
            dst_qs + r * static_cast<std::uint64_t>(qs_stride) + std::uint64_t(b) * 32);
        for (int i = 0; i < 8; ++i) qdst[i] = qsrc[i];
    }
}

void prepack_q8_0_gpu(const void* src_dev, int rows, int k, void* dst_qs_dev,
                      void* dst_d_dev, hipStream_t stream) {
    if (rows <= 0 || k <= 0 || (k & 31) != 0) return;
    const std::uint64_t total = std::uint64_t(rows) * std::uint64_t(k >> 5);
    const unsigned threads = 256;
    const unsigned blocks = static_cast<unsigned>((total + threads - 1) / threads);
    prepack_q8_0_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const std::uint8_t*>(src_dev), rows, k,
        static_cast<std::uint8_t*>(dst_qs_dev), static_cast<float*>(dst_d_dev));
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int NT, int NROW>
__launch_bounds__(256) __global__ void matmul_q8_0_i8_prepacked_dense_kernel(
    const std::uint8_t* __restrict__ qs, const float* __restrict__ d,
    int rows, int k, const std::int8_t* __restrict__ xq, const float* __restrict__ sx,
    int tokens, int out_stride, float* __restrict__ out,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (int(blockIdx.y) * 8 + warp) * NROW;
    const int token0 = int(blockIdx.x) * NT;
    if (token0 >= tokens) return;
    const int blocks = k >> 5;
    const int ngroups = (blocks + 7) >> 3;
    const int block_local = lane >> 2;
    const int sub = lane & 3;
    const int qs_stride = blocks * 32 + 32;
    const int d_stride = blocks + 1;
    const std::uint8_t* wq[NROW];
    const float* wd[NROW];
    bool row_ok[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        row_ok[r] = row0 + r < rows;
        const int rr = row_ok[r] ? row0 + r : (rows - 1);
        wq[r] = qs + std::uint64_t(rr) * qs_stride;
        wd[r] = d + std::uint64_t(rr) * d_stride;
    }
    const std::int8_t* xt[NT];
    const float* xst[NT];
    bool tok_ok[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int tok = token0 + t;
        tok_ok[t] = tok < tokens;
        xt[t] = tok_ok[t] ? (xq + std::uint64_t(tok) * k) : nullptr;
        xst[t] = tok_ok[t] ? (sx + std::uint64_t(tok) * blocks) : nullptr;
    }
    float acc[NROW][NT];
#pragma unroll
    for (int r = 0; r < NROW; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    for (int g = 0; g < ngroups; ++g) {
        const int b = g * 8 + block_local;
        if (b >= blocks) continue;
        const std::uint64_t woff = std::uint64_t(g) * 256ull + std::uint64_t(lane) * 8ull;
        std::uint32_t wc0[NROW], wc1[NROW];
        float dw[NROW];
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
            const std::uint64_t w01 = detail::load_bytes<std::uint64_t>(wq[r] + woff);
            wc0[r] = static_cast<std::uint32_t>(w01);
            wc1[r] = static_cast<std::uint32_t>(w01 >> 32);
            dw[r] = wd[r][b];
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (!tok_ok[t]) continue;
            const std::uint64_t x01 =
                detail::load_bytes<std::uint64_t>(reinterpret_cast<const std::uint8_t*>(xt[t]) + woff);
            const std::uint32_t x0 = static_cast<std::uint32_t>(x01);
            const std::uint32_t x1 = static_cast<std::uint32_t>(x01 >> 32);
            const float xs = xst[t][b];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                int dp = i8_sdot4(wc0[r], x0, 0);
                dp = i8_sdot4(wc1[r], x1, dp);
                acc[r][t] = fmaf(dw[r] * xs, float(dp), acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        if (!row_ok[r]) continue;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (!tok_ok[t]) continue;
            const float sum = warp_sum_32(acc[r][t]);
            if (lane == 0)
                out[std::uint64_t(token0 + t) * out_stride + row0 + r] = sum;
        }
    }
}

void matmul_q8_0_i8_prepacked_dense_f32(const void* qs_dev, const void* d_dev, int rows, int k,
                                        const std::int8_t* xq, const float* sx, int tokens,
                                        int out_stride, float* out, hipStream_t stream) {
    if (rows <= 0 || k <= 0 || tokens <= 0 || (k & 31) != 0) return;
    const unsigned tx = static_cast<unsigned>((tokens + 3) / 4);
    const unsigned ry = static_cast<unsigned>((rows + 31) / 32);
    const std::uint64_t wbytes = std::uint64_t(rows) * std::uint64_t(k >> 5) * 34ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_q8_0_i8_prepacked_dense_kernel", tx, ry, 1, 256, 1, 1, 0,
        wbytes * std::uint64_t(tx),
        std::uint64_t(tokens) * std::uint64_t(rows) * 4ull);
    matmul_q8_0_i8_prepacked_dense_kernel<4, 4><<<dim3(tx, ry, 1), 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(qs_dev), static_cast<const float*>(d_dev),
        rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void matmul_q8_0_i8_f32(const void* w_dev, int rows, int k, const std::int8_t* xq,
                        const float* sx, int tokens, int out_stride, float* out,
                        hipStream_t stream) {
    if (rows <= 0 || k <= 0 || tokens <= 0 || (k & 31) != 0) return;
    const auto* w = static_cast<const std::uint8_t*>(w_dev);
    const std::uint64_t wbytes = std::uint64_t(rows) * std::uint64_t(k >> 5) * 34ull;
    // MMQ kernel (experimental, opt-in). Slower than simple kernel on measured prefill (21.7ms vs 13.2ms).
    // Kept for correctness/parity experiments; do NOT make default.
    if (const char* mmq = std::getenv("ROCMINFER_RDNA2_Q8_MMQ")) {
        if (std::strcmp(mmq, "1") == 0) {
            const unsigned tx = static_cast<unsigned>((tokens + 31) / 32);
            const unsigned ry = static_cast<unsigned>((rows + 31) / 32);
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "matmul_q8_0_i8_mmq_kernel", tx, ry, 1, 256, 1, 1, 0,
                wbytes * std::uint64_t(tx),
                std::uint64_t(tokens) * std::uint64_t(rows) * 4ull);
            matmul_q8_0_i8_mmq_kernel<<<dim3(tx, ry, 1), 256, 0, stream>>>(
                w, rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
            ROCMINFER_HIP_CHECK(hipGetLastError());
            return;
        }
    }

    // Prefill: prefer larger NT to read weights once. NT=32 keeps acc[2][32]=64 regs.
    const int nt = tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4
                  : tokens <= 8 ? 8 : tokens <= 16 ? 16 : 32;
    const unsigned token_blocks = static_cast<unsigned>((tokens + nt - 1) / nt);
    const int nrow = nt >= 32 ? 2 : (nt <= 4 ? 4 : 2);
    const unsigned row_blocks = static_cast<unsigned>((rows + 8 * nrow - 1) / (8 * nrow));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_q8_0_i8_kernel", token_blocks, row_blocks, 1, 256, 1, 1, 0,
        wbytes * std::uint64_t(token_blocks),
        std::uint64_t(tokens) * std::uint64_t(rows) * 4ull);
    const dim3 grid(token_blocks, row_blocks, 1);
    switch (nt) {
    case 32:
        matmul_q8_0_i8_kernel<32, 2><<<grid, 256, 0, stream>>>(
            w, rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    case 16:
        matmul_q8_0_i8_kernel<16, 2><<<grid, 256, 0, stream>>>(
            w, rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    case 8:
        matmul_q8_0_i8_kernel<8, 2><<<grid, 256, 0, stream>>>(
            w, rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    case 4:
        matmul_q8_0_i8_kernel<4, 4><<<grid, 256, 0, stream>>>(
            w, rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    case 2:
        matmul_q8_0_i8_kernel<2, 4><<<grid, 256, 0, stream>>>(
            w, rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    default:
        matmul_q8_0_i8_kernel<1, 4><<<grid, 256, 0, stream>>>(
            w, rows, k, xq, sx, tokens, out_stride, out, ts.slot, ts.block_end);
        break;
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

// Dense prefill GEMM using int8 dot4 on stored quantized weight blocks (opt-in DOT4 A8).
// One warp computes NROW weight rows x NT token rows through dot4_rows_partial.
template <std::uint32_t Type, int NT, int NROW, bool X2>
__launch_bounds__(256) __global__ void matmul_dense_i8_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const std::int8_t* __restrict__ xq0,
    const std::int8_t* __restrict__ xq1, const float* __restrict__ sx0,
    const float* __restrict__ sx1, const std::int32_t* __restrict__ sumq0,
    const std::int32_t* __restrict__ sumq1, int tokens, int out_stride,
    float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (int(blockIdx.y) * 8 + warp) * NROW;
    const int token0 = int(blockIdx.x) * NT;
    if (token0 >= tokens) return;
    constexpr int kBlockElems = IsBlock32<Type>::value ? 32 : 256;
    const std::uint64_t row_bytes =
        std::uint64_t(k / kBlockElems) * BlockBytes<Type>::value;
    const std::uint8_t* wrows[NROW];
    bool row_ok[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        row_ok[r] = row0 + r < rows;
        const int rr = row_ok[r] ? row0 + r : (rows - 1);
        wrows[r] = w + std::uint64_t(rr) * row_bytes;
    }
    const int sb_per_row = k >> 5;
    const std::int8_t* xqt[NT];
    const float* sxt[NT];
    const std::int32_t* sqt[NT];
    const std::int8_t* xqt2[NT];
    const float* sxt2[NT];
    const std::int32_t* sqt2[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int tok = token0 + t;
        if (tok < tokens) {
            xqt[t] = xq0 + std::uint64_t(tok) * k;
            sxt[t] = sx0 + std::uint64_t(tok) * sb_per_row;
            sqt[t] = sumq0 + std::uint64_t(tok) * sb_per_row;
            xqt2[t] = X2 ? (xq1 + std::uint64_t(tok) * k) : nullptr;
            sxt2[t] = X2 ? (sx1 + std::uint64_t(tok) * sb_per_row) : nullptr;
            sqt2[t] = X2 ? (sumq1 + std::uint64_t(tok) * sb_per_row) : nullptr;
        } else {
            xqt[t] = nullptr;
            sxt[t] = nullptr;
            sqt[t] = nullptr;
            xqt2[t] = nullptr;
            sxt2[t] = nullptr;
            sqt2[t] = nullptr;
        }
    }
    constexpr int kGridN =
        Type == kIQ2_S ? 1024
                        : (Type == kIQ2_XS || Type == kIQ3_S
                               ? 512
                               : ((Type == kIQ2_XXS || Type == kIQ3_XXS) ? 256 : 1));
    constexpr int kSignN =
        (Type == kIQ2_XS || Type == kIQ2_XXS || Type == kIQ3_XXS) ? 128 : 1;
    __shared__ std::uint64_t s_iq2_grid[kGridN];
    __shared__ std::uint8_t s_iq2_signs[kSignN];
    __shared__ std::uint64_t s_iq2_masks[Type == kIQ2_XS ? 128 : 1];
    if constexpr (Type == kIQ2_XXS) {
        s_iq2_grid[tid] = kIq2xxsGrid[tid];
        if (tid < 128) s_iq2_signs[tid] = kSignsIq2xs[tid];
    } else if constexpr (Type == kIQ2_S) {
        for (int i = tid; i < 1024; i += 256) s_iq2_grid[i] = kIq2sGrid[i];
    } else if constexpr (Type == kIQ3_S) {
        for (int i = tid; i < 512; i += 256)
            reinterpret_cast<std::uint32_t*>(s_iq2_grid)[i] = kIq3sGrid[i];
    } else if constexpr (Type == kIQ2_XS) {
        for (int i = tid; i < 512; i += 256) s_iq2_grid[i] = kIq2xsGrid[i];
        if (tid < 128) {
            const std::uint32_t signs = kSignsIq2xs[tid];
            const std::uint32_t mlo =
                (((signs & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
            const std::uint32_t mhi =
                ((((signs >> 4) & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
            s_iq2_masks[tid] = std::uint64_t(mlo) | (std::uint64_t(mhi) << 32);
        }
    } else if constexpr (Type == kIQ3_XXS) {
        if (tid < 256)
            reinterpret_cast<std::uint32_t*>(s_iq2_grid)[tid] = kIq3xxsGrid[tid];
        if (tid < 128) s_iq2_signs[tid] = kSignsIq2xs[tid];
    }
    if constexpr (Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ3_XXS ||
                  Type == kIQ3_S || Type == kIQ2_S || Type == kIQ4_NL)
        __syncthreads();
    float acc[NROW][NT];
    dot4_rows_partial<Type, NT, NROW, X2>(wrows, k, lane, xqt, sxt, sqt, xqt2, sxt2, sqt2, acc,
                                          s_iq2_grid, s_iq2_signs, s_iq2_masks);
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
        if (!row_ok[r]) continue;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (xqt[t] == nullptr) continue;
            const float sum = warp_sum_32(acc[r][t]);
            if (lane == 0)
                out[std::uint64_t(token0 + t) * out_stride + row0 + r] = sum;
        }
    }
}

template <std::uint32_t Type>
__launch_bounds__(256) __global__ void matmul_i8_tiled_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const std::int8_t* __restrict__ xq,
    const float* __restrict__ sx, const std::int32_t* __restrict__ sumq, int tokens,
    int out_stride, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    static_assert(Type == kQ4_K || Type == kQ5_K || Type == kQ6_K || Type == kQ8_0,
                  "matmul_i8_tiled_kernel type");
    constexpr int kRowStride = 272;
    constexpr int kTokStride = 272;
    __shared__ __align__(16) std::int8_t sw[64 * kRowStride];
    __shared__ __align__(16) std::int8_t sxp[32 * kTokStride];
    __shared__ float sws[64 * (Type == kQ6_K ? 16 : 8)];
    __shared__ float swm[Type == kQ5_K || Type == kQ4_K ? 64 * 8 : 1];
    __shared__ float sxs[32 * 8];
    __shared__ std::int32_t ssum[Type == kQ5_K || Type == kQ4_K ? 32 * 8 : 1];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tr = tid >> 4;
    const int tt = tid & 15;
    const int row_base = int(blockIdx.y) * 64;
    const int token_base = int(blockIdx.x) * 32;
    int rloc[4];
    int tloc[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) rloc[i] = tr + 16 * i;
#pragma unroll
    for (int i = 0; i < 2; ++i) tloc[i] = tt + 16 * i;
    const int blocks512 = k >> 5;
    const int blocks256 = k >> 8;
    const std::uint64_t w_row_bytes =
        Type == kQ8_0 ? std::uint64_t(k >> 5) * 34ull
                       : std::uint64_t(k >> 8) *
                             (Type == kQ6_K ? 210ull : (Type == kQ4_K ? 144ull : 176ull));
    float accf[4][2];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) accf[ri][ti] = 0.0f;
    for (int k0 = 0; k0 < k; k0 += 256) {
        if (k0 > 0) __syncthreads();
        const int rem = min(256, k - k0);
        // Stage 64 weight rows for this 256-wide K block.
        for (int rr = warp; rr < 64; rr += 8) {
            const int grow = row_base + rr;
            std::int8_t* dst = sw + rr * kRowStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    *reinterpret_cast<std::uint32_t*>(dst + 32 * j) = 0u;
                }
                continue;
            }
            const std::uint8_t* wrow = w + std::uint64_t(grow) * w_row_bytes;
            if constexpr (Type == kQ4_K) {
                const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 144;
                const int il = lane >> 3;
                const int ir = lane & 7;
                const std::uint32_t q4 =
                    detail::load_bytes<std::uint32_t>(blk + 16 + 32 * il + 4 * ir);
                const int xpos0 = 64 * il + 4 * ir;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0) = q4 & 0x0F0F0F0Fu;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0 + 32) =
                    (q4 >> 4) & 0x0F0F0F0Fu;
                if (ir == 0) {
                    const float dall = detail::half_at(blk);
                    const float dmin = detail::half_at(blk + 2);
                    int sc0, mn0, sc1, mn1;
                    detail::scale_min_k4(blk + 4, 2 * il, sc0, mn0);
                    detail::scale_min_k4(blk + 4, 2 * il + 1, sc1, mn1);
                    sws[rr * 8 + 2 * il] = dall * float(sc0);
                    swm[rr * 8 + 2 * il] = dmin * float(mn0);
                    sws[rr * 8 + 2 * il + 1] = dall * float(sc1);
                    swm[rr * 8 + 2 * il + 1] = dmin * float(mn1);
                }
            } else if constexpr (Type == kQ5_K) {
                const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 176;
                const int il = lane >> 3;
                const int ir = lane & 7;
                const std::uint32_t q4 =
                    detail::load_bytes<std::uint32_t>(blk + 48 + 32 * il + 4 * ir);
                const std::uint32_t qh4 =
                    detail::load_bytes<std::uint32_t>(blk + 16 + 4 * ir);
                const int bit0 = 2 * il;
                const int bit1 = 2 * il + 1;
                std::uint32_t hb0 = qh4 & (0x01010101u << bit0);
                hb0 = (bit0 <= 4) ? (hb0 << (4 - bit0)) : (hb0 >> (bit0 - 4));
                std::uint32_t hb1 = qh4 & (0x01010101u << bit1);
                hb1 = (bit1 <= 4) ? (hb1 << (4 - bit1)) : (hb1 >> (bit1 - 4));
                const std::uint32_t lo = (q4 & 0x0F0F0F0Fu) | hb0;
                const std::uint32_t hi = ((q4 >> 4) & 0x0F0F0F0Fu) | hb1;
                const int xpos0 = 64 * il + 4 * ir;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0) = lo;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0 + 32) = hi;
                if (ir == 0) {
                    const float dall = detail::half_at(blk);
                    const float dmin = detail::half_at(blk + 2);
                    int sc0, mn0, sc1, mn1;
                    detail::scale_min_k4(blk + 4, 2 * il, sc0, mn0);
                    detail::scale_min_k4(blk + 4, 2 * il + 1, sc1, mn1);
                    sws[rr * 8 + 2 * il] = dall * float(sc0);
                    swm[rr * 8 + 2 * il] = dmin * float(mn0);
                    sws[rr * 8 + 2 * il + 1] = dall * float(sc1);
                    swm[rr * 8 + 2 * il + 1] = dmin * float(mn1);
                }
            } else if constexpr (Type == kQ6_K) {
                const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 210;
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int c = lane + pass * 32;
                    const int g = c >> 2;
                    const int kk = c & 3;
                    const int ip = g >> 3;
                    const int h = g & 7;
                    const int ql_off =
                        64 * ip + ((h & 2) ? 32 : 0) + (h & 1) * 16 + 4 * kk;
                    const int qh_off = 32 * ip + (h & 1) * 16 + 4 * kk;
                    const int shift = (h >= 4 ? 4 : 0) + ((h & 2) ? 2 : 0);
                    const std::uint32_t qlb =
                        detail::load_bytes<std::uint32_t>(blk + ql_off);
                    const std::uint32_t nib =
                        (h >= 4) ? ((qlb >> 4) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu);
                    const std::uint32_t qhb =
                        detail::load_bytes<std::uint32_t>(blk + 128 + qh_off);
                    const std::uint32_t hb = ((qhb >> shift) & 0x03030303u) << 4;
                    std::uint32_t sgn = (nib | hb) ^ 0x20202020u;
                    sgn |= ((sgn & 0x20202020u) << 2) | ((sgn & 0x20202020u) << 1);
                    *reinterpret_cast<std::uint32_t*>(dst + c * 4) = sgn;
                    if (kk == 0) {
                        const std::int8_t* sc =
                            reinterpret_cast<const std::int8_t*>(blk + 192);
                        sws[rr * 16 + g] = detail::half_at(blk + 208) * float(sc[g]);
                    }
                }
            } else { // kQ8_0
                const int b = lane >> 2;
                const int sub = lane & 3;
                const std::size_t block_byte = std::size_t((k0 >> 5) + b) * 34u;
                if (b * 32 < rem) {
                    const std::uint8_t* src = wrow + block_byte;
                    if (sub == 0) sws[rr * 8 + b] = detail::half_at(src);
                    std::uint64_t val =
                        detail::load_bytes<std::uint64_t>(src + 2 + sub * 8);
                    *reinterpret_cast<std::uint64_t*>(dst + b * 32 + sub * 8) = val;
                } else {
                    *reinterpret_cast<std::uint64_t*>(dst + b * 32 + sub * 8) = 0ull;
                }
            }
        }
        // Stage 32 token rows of int8 activation + per-32-block scale/sum.
        for (int i = tid; i < 32 * 64; i += 256) {
            const int tok = i >> 6;
            const int wd = i & 63;
            const int gt = token_base + tok;
            std::uint32_t val = 0;
            if (gt < tokens && wd * 4 < rem) {
                val = detail::load_bytes<std::uint32_t>(
                    reinterpret_cast<const std::uint8_t*>(xq) +
                    std::uint64_t(gt) * std::size_t(k) + k0 + wd * 4);
            }
            *reinterpret_cast<std::uint32_t*>(sxp + tok * kTokStride + wd * 4) = val;
        }
        for (int i = tid; i < 32 * 8; i += 256) {
            const int tok = i >> 3;
            const int s = i & 7;
            const int gt = token_base + tok;
            const int gb = (k0 >> 5) + s;
            float sv = 0.0f;
            std::int32_t qv = 0;
            if (gt < tokens && gb < blocks512) {
                sv = sx[std::uint64_t(gt) * blocks512 + gb];
                if constexpr (Type == kQ5_K || Type == kQ4_K)
                    qv = sumq[std::uint64_t(gt) * blocks512 + gb];
            }
            sxs[tok * 8 + s] = sv;
            if constexpr (Type == kQ5_K || Type == kQ4_K) ssum[tok * 8 + s] = qv;
        }
        __syncthreads();
        if constexpr (Type == kQ5_K || Type == kQ4_K || Type == kQ8_0) {
            for (int s = 0; s < 8 && s * 32 < rem; ++s) {
                const int sbase = s * 32;
                int dot[4][2];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) dot[ri][ti] = 0;
                uint4 wv[4][2];
                uint4 xv[2][2];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const std::int8_t* p = sw + rloc[ri] * kRowStride + sbase;
                    wv[ri][0] = *reinterpret_cast<const uint4*>(p);
                    wv[ri][1] = *reinterpret_cast<const uint4*>(p + 16);
                }
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
                    const std::int8_t* p = sxp + tloc[ti] * kTokStride + sbase;
                    xv[ti][0] = *reinterpret_cast<const uint4*>(p);
                    xv[ti][1] = *reinterpret_cast<const uint4*>(p + 16);
                }
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        int dp = dot[ri][ti];
                        dp = i8_sdot4(wv[ri][0].x, xv[ti][0].x, dp);
                        dp = i8_sdot4(wv[ri][0].y, xv[ti][0].y, dp);
                        dp = i8_sdot4(wv[ri][0].z, xv[ti][0].z, dp);
                        dp = i8_sdot4(wv[ri][0].w, xv[ti][0].w, dp);
                        dp = i8_sdot4(wv[ri][1].x, xv[ti][1].x, dp);
                        dp = i8_sdot4(wv[ri][1].y, xv[ti][1].y, dp);
                        dp = i8_sdot4(wv[ri][1].z, xv[ti][1].z, dp);
                        dp = i8_sdot4(wv[ri][1].w, xv[ti][1].w, dp);
                        dot[ri][ti] = dp;
                    }
                }
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const float ws = sws[rloc[ri] * (Type == kQ6_K ? 16 : 8) + s];
                    const float wm =
                        (Type == kQ5_K || Type == kQ4_K) ? swm[rloc[ri] * 8 + s] : 0.0f;
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) {
                        const float xs = sxs[tloc[ti] * 8 + s];
                        float c = ws * xs * float(dot[ri][ti]);
                        if constexpr (Type == kQ5_K || Type == kQ4_K)
                            c -= wm * xs * float(ssum[tloc[ti] * 8 + s]);
                        accf[ri][ti] += c;
                    }
                }
            }
        } else if constexpr (Type == kQ6_K) {
            for (int g16 = 0; g16 < 16; ++g16) {
                const int sbase = g16 * 16;
                int dot[4][2];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) dot[ri][ti] = 0;
                uint4 wv[4];
                uint4 xv[2];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
                    wv[ri] = *reinterpret_cast<const uint4*>(sw + rloc[ri] * kRowStride +
                                                             sbase);
#pragma unroll
                for (int ti = 0; ti < 2; ++ti)
                    xv[ti] = *reinterpret_cast<const uint4*>(sxp + tloc[ti] * kTokStride +
                                                             sbase);
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        int dp = 0;
                        dp = i8_sdot4(wv[ri].x, xv[ti].x, dp);
                        dp = i8_sdot4(wv[ri].y, xv[ti].y, dp);
                        dp = i8_sdot4(wv[ri].z, xv[ti].z, dp);
                        dp = i8_sdot4(wv[ri].w, xv[ti].w, dp);
                        dot[ri][ti] = dp;
                    }
                }
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const float ws = sws[rloc[ri] * 16 + g16];
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) {
                        const float xs = sxs[tloc[ti] * 8 + (g16 >> 1)];
                        accf[ri][ti] += ws * xs * float(dot[ri][ti]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int grow = row_base + rloc[ri];
        if (grow >= rows) continue;
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            const int gt = token_base + tloc[ti];
            if (gt >= tokens) continue;
            out[std::uint64_t(gt) * out_stride + grow] = accf[ri][ti];
        }
    }
}

// Dense prefill i8 GEMM with a 32-row x 32-token tile and four outputs per thread
// (2 rows x 2 tokens). Weight staging halves to 8 KiB (32 rows x 256 int8, no row
// padding needed because every winner is loaded broadcast or in 8-lane phases), total
// LDS ~20-21 KiB => three workgroups per CU (75% occupancy) versus two for the 64-row
// tile. Decoding/scaling semantics match matmul_i8_tiled_kernel.
template <std::uint32_t Type>
__launch_bounds__(256) __global__ void matmul_i8_tiled32_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const std::int8_t* __restrict__ xq,
    const float* __restrict__ sx, const std::int32_t* __restrict__ sumq, int tokens,
    int out_stride, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    static_assert(Type == kQ5_K || Type == kQ6_K || Type == kQ8_0,
                  "matmul_i8_tiled32_kernel type");
    constexpr int kRowStride = 256;
    constexpr int kTokStride = 272;
    __shared__ __align__(16) std::int8_t sw[32 * kRowStride];
    __shared__ __align__(16) std::int8_t sxp[32 * kTokStride];
    __shared__ float sws[32 * (Type == kQ6_K ? 16 : 8)];
    __shared__ float swm[Type == kQ5_K ? 32 * 8 : 1];
    __shared__ float sxs[32 * 8];
    __shared__ std::int32_t ssum[Type == kQ5_K ? 32 * 8 : 1];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tr = tid >> 4;
    const int tt = tid & 15;
    const int row_base = int(blockIdx.y) * 32;
    const int token_base = int(blockIdx.x) * 32;
    const int rloc[2] = {tr, tr + 16};
    const int tloc[2] = {tt, tt + 16};
    const int blocks512 = k >> 5;
    const std::uint64_t w_row_bytes =
        Type == kQ8_0 ? std::uint64_t(k >> 5) * 34ull
                      : std::uint64_t(k >> 8) * (Type == kQ6_K ? 210ull : 176ull);
    float accf[2][2];
#pragma unroll
    for (int ri = 0; ri < 2; ++ri)
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) accf[ri][ti] = 0.0f;
    for (int k0 = 0; k0 < k; k0 += 256) {
        if (k0 > 0) __syncthreads();
        const int rem = min(256, k - k0);
        for (int rr = warp; rr < 32; rr += 8) {
            const int grow = row_base + rr;
            std::int8_t* dst = sw + rr * kRowStride;
            if (grow >= rows) {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    *reinterpret_cast<std::uint32_t*>(dst + 32 * j) = 0u;
                continue;
            }
            const std::uint8_t* wrow = w + std::uint64_t(grow) * w_row_bytes;
            if constexpr (Type == kQ5_K) {
                const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 176;
                const int il = lane >> 3;
                const int ir = lane & 7;
                const std::uint32_t q4 =
                    detail::load_bytes<std::uint32_t>(blk + 48 + 32 * il + 4 * ir);
                const std::uint32_t qh4 =
                    detail::load_bytes<std::uint32_t>(blk + 16 + 4 * ir);
                const int bit0 = 2 * il;
                const int bit1 = 2 * il + 1;
                std::uint32_t hb0 = qh4 & (0x01010101u << bit0);
                hb0 = (bit0 <= 4) ? (hb0 << (4 - bit0)) : (hb0 >> (bit0 - 4));
                std::uint32_t hb1 = qh4 & (0x01010101u << bit1);
                hb1 = (bit1 <= 4) ? (hb1 << (4 - bit1)) : (hb1 >> (bit1 - 4));
                const std::uint32_t lo = (q4 & 0x0F0F0F0Fu) | hb0;
                const std::uint32_t hi = ((q4 >> 4) & 0x0F0F0F0Fu) | hb1;
                const int xpos0 = 64 * il + 4 * ir;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0) = lo;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0 + 32) = hi;
                if (ir == 0) {
                    const float dall = detail::half_at(blk);
                    const float dmin = detail::half_at(blk + 2);
                    const std::uint32_t w0 = detail::load_bytes<std::uint32_t>(blk + 4);
                    const std::uint32_t w1 = detail::load_bytes<std::uint32_t>(blk + 8);
                    const std::uint32_t w2 = detail::load_bytes<std::uint32_t>(blk + 12);
                    int sc0, mn0, sc1, mn1;
                    detail::k_scale_min6(w0, w1, w2, il, sc0, mn0, sc1, mn1);
                    sws[rr * 8 + 2 * il] = dall * float(sc0);
                    swm[rr * 8 + 2 * il] = dmin * float(mn0);
                    sws[rr * 8 + 2 * il + 1] = dall * float(sc1);
                    swm[rr * 8 + 2 * il + 1] = dmin * float(mn1);
                }
            } else if constexpr (Type == kQ6_K) {
                const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 210;
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int c = lane + pass * 32;
                    const int g = c >> 2;
                    const int kk = c & 3;
                    const int ip = g >> 3;
                    const int h = g & 7;
                    const int ql_off =
                        64 * ip + ((h & 2) ? 32 : 0) + (h & 1) * 16 + 4 * kk;
                    const int qh_off = 32 * ip + (h & 1) * 16 + 4 * kk;
                    const int shift = (h >= 4 ? 4 : 0) + ((h & 2) ? 2 : 0);
                    const std::uint32_t qlb =
                        detail::load_bytes<std::uint32_t>(blk + ql_off);
                    const std::uint32_t nib =
                        (h >= 4) ? ((qlb >> 4) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu);
                    const std::uint32_t qhb =
                        detail::load_bytes<std::uint32_t>(blk + 128 + qh_off);
                    const std::uint32_t hb = ((qhb >> shift) & 0x03030303u) << 4;
                    std::uint32_t sgn = (nib | hb) ^ 0x20202020u;
                    sgn |= ((sgn & 0x20202020u) << 2) | ((sgn & 0x20202020u) << 1);
                    *reinterpret_cast<std::uint32_t*>(dst + c * 4) = sgn;
                    if (kk == 0) {
                        const std::int8_t* sc =
                            reinterpret_cast<const std::int8_t*>(blk + 192);
                        sws[rr * 16 + g] = detail::half_at(blk + 208) * float(sc[g]);
                    }
                }
            } else { // kQ8_0
                const int b = lane >> 2;
                const int sub = lane & 3;
                if (b * 32 < rem) {
                    const std::uint8_t* src =
                        wrow + std::size_t((k0 >> 5) + b) * 34u;
                    if (sub == 0) sws[rr * 8 + b] = detail::half_at(src);
                    const std::uint64_t val =
                        detail::load_bytes<std::uint64_t>(src + 2 + sub * 8);
                    *reinterpret_cast<std::uint64_t*>(dst + b * 32 + sub * 8) = val;
                } else {
                    *reinterpret_cast<std::uint64_t*>(dst + b * 32 + sub * 8) = 0ull;
                }
            }
        }
        for (int i = tid; i < 32 * 64; i += 256) {
            const int tok = i >> 6;
            const int wd = i & 63;
            const int gt = token_base + tok;
            std::uint32_t val = 0;
            if (gt < tokens && wd * 4 < rem) {
                val = detail::load_bytes<std::uint32_t>(
                    reinterpret_cast<const std::uint8_t*>(xq) +
                    std::uint64_t(gt) * std::size_t(k) + k0 + wd * 4);
            }
            *reinterpret_cast<std::uint32_t*>(sxp + tok * kTokStride + wd * 4) = val;
        }
        for (int i = tid; i < 32 * 8; i += 256) {
            const int tok = i >> 3;
            const int s = i & 7;
            const int gt = token_base + tok;
            const int gb = (k0 >> 5) + s;
            float sv = 0.0f;
            std::int32_t qv = 0;
            if (gt < tokens && gb < blocks512) {
                sv = sx[std::uint64_t(gt) * blocks512 + gb];
                if constexpr (Type == kQ5_K)
                    qv = sumq[std::uint64_t(gt) * blocks512 + gb];
            }
            sxs[tok * 8 + s] = sv;
            if constexpr (Type == kQ5_K) ssum[tok * 8 + s] = qv;
        }
        __syncthreads();
        if constexpr (Type == kQ5_K || Type == kQ8_0) {
            for (int s = 0; s < 8 && s * 32 < rem; ++s) {
                const int sbase = s * 32;
                int dot[2][2];
#pragma unroll
                for (int ri = 0; ri < 2; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) dot[ri][ti] = 0;
                uint4 wv[2][2];
                uint4 xv[2][2];
#pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    const std::int8_t* p = sw + rloc[ri] * kRowStride + sbase;
                    wv[ri][0] = *reinterpret_cast<const uint4*>(p);
                    wv[ri][1] = *reinterpret_cast<const uint4*>(p + 16);
                }
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
                    const std::int8_t* p = sxp + tloc[ti] * kTokStride + sbase;
                    xv[ti][0] = *reinterpret_cast<const uint4*>(p);
                    xv[ti][1] = *reinterpret_cast<const uint4*>(p + 16);
                }
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
                    for (int ri = 0; ri < 2; ++ri) {
                        int dp = dot[ri][ti];
                        dp = i8_sdot4(wv[ri][0].x, xv[ti][0].x, dp);
                        dp = i8_sdot4(wv[ri][0].y, xv[ti][0].y, dp);
                        dp = i8_sdot4(wv[ri][0].z, xv[ti][0].z, dp);
                        dp = i8_sdot4(wv[ri][0].w, xv[ti][0].w, dp);
                        dp = i8_sdot4(wv[ri][1].x, xv[ti][1].x, dp);
                        dp = i8_sdot4(wv[ri][1].y, xv[ti][1].y, dp);
                        dp = i8_sdot4(wv[ri][1].z, xv[ti][1].z, dp);
                        dp = i8_sdot4(wv[ri][1].w, xv[ti][1].w, dp);
                        dot[ri][ti] = dp;
                    }
                }
#pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    const float ws = sws[rloc[ri] * 8 + s];
                    const float wm = (Type == kQ5_K) ? swm[rloc[ri] * 8 + s] : 0.0f;
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) {
                        const float xs = sxs[tloc[ti] * 8 + s];
                        float c = ws * xs * float(dot[ri][ti]);
                        if constexpr (Type == kQ5_K)
                            c -= wm * xs * float(ssum[tloc[ti] * 8 + s]);
                        accf[ri][ti] += c;
                    }
                }
            }
        } else if constexpr (Type == kQ6_K) {
            for (int g16 = 0; g16 < 16; ++g16) {
                const int sbase = g16 * 16;
                int dot[2][2];
#pragma unroll
                for (int ri = 0; ri < 2; ++ri)
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) dot[ri][ti] = 0;
                uint4 wv[2];
                uint4 xv[2];
#pragma unroll
                for (int ri = 0; ri < 2; ++ri)
                    wv[ri] = *reinterpret_cast<const uint4*>(sw + rloc[ri] * kRowStride +
                                                             sbase);
#pragma unroll
                for (int ti = 0; ti < 2; ++ti)
                    xv[ti] = *reinterpret_cast<const uint4*>(sxp + tloc[ti] * kTokStride +
                                                             sbase);
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
                    for (int ri = 0; ri < 2; ++ri) {
                        int dp = 0;
                        dp = i8_sdot4(wv[ri].x, xv[ti].x, dp);
                        dp = i8_sdot4(wv[ri].y, xv[ti].y, dp);
                        dp = i8_sdot4(wv[ri].z, xv[ti].z, dp);
                        dp = i8_sdot4(wv[ri].w, xv[ti].w, dp);
                        dot[ri][ti] = dp;
                    }
                }
#pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    const float ws = sws[rloc[ri] * 16 + g16];
#pragma unroll
                    for (int ti = 0; ti < 2; ++ti) {
                        const float xs = sxs[tloc[ti] * 8 + (g16 >> 1)];
                        accf[ri][ti] += ws * xs * float(dot[ri][ti]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        const int grow = row_base + rloc[ri];
        if (grow >= rows) continue;
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            const int gt = token_base + tloc[ti];
            if (gt >= tokens) continue;
            out[std::uint64_t(gt) * out_stride + grow] = accf[ri][ti];
        }
    }
}

/**
 * @brief Type traits for the A8 64x128 tiled prefill kernel (`matmul_i8_tiled64_kernel`).
 *
 * `A8Tiled64Type`: GGUF types staged into int8 by the kernel.
 * `A8Group16`: 16 groups of 16 values per 256-value tile (per-16 scales); false = 8 groups
 *   of 32 values (per-32 scales).
 * `A8HasMin`: affine form `w = scale * code - min`; needs activation sums for the min term.
 * `A8HostSum`: the min term uses the host-computed per-32 activation sums `sumq`.
 */
template <std::uint32_t Type> struct A8Tiled64Type {
    static constexpr bool value =
        Type == kQ4_0 || Type == kQ4_1 || Type == kQ5_0 || Type == kQ5_1 ||
        Type == kQ8_0 || Type == kIQ4_NL || Type == kMXFP4 ||
        Type == kQ2_K || Type == kQ3_K || Type == kQ4_K || Type == kQ5_K ||
        Type == kQ6_K ||
        Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ3_XXS || Type == kIQ3_S ||
        Type == kIQ2_S || Type == kIQ4_XS || Type == kIQ1_S || Type == kIQ1_M ||
        Type == kTQ1_0 || Type == kTQ2_0 || Type == kQ2_0 || Type == kPQ2_0 ||
        Type == kPTQ1_0 || Type == kNVFP4 || Type == kIQ2_XXS_128 || Type == kIQ2_XS_128 ||
        Type == kQ4_0_ROCMFP4 || Type == kQ4_0_ROCMFP4_FAST || Type == kQ4_0_ROCMI4 ||
        Type == kQ6_0_ROCMFPX || Type == kQ8_0_ROCMFPX || Type == kQ3_0_ROCMFPX ||
        Type == kQ2_0_ROCMFPX;
};
template <std::uint32_t Type> struct A8Group16 {
    static constexpr bool value =
        Type == kQ2_K || Type == kQ3_K || Type == kQ6_K ||
        Type == kIQ2_XXS || Type == kIQ2_XS || Type == kIQ3_XXS || Type == kIQ3_S ||
        Type == kIQ2_S || Type == kIQ4_XS || Type == kIQ1_M ||
        Type == kTQ1_0 || Type == kTQ2_0 || Type == kQ2_0 || Type == kPQ2_0 ||
        Type == kPTQ1_0 || Type == kNVFP4 || Type == kIQ2_XXS_128 || Type == kIQ2_XS_128 ||
        Type == kQ4_0_ROCMFP4 || Type == kQ6_0_ROCMFPX || Type == kQ3_0_ROCMFPX ||
        Type == kQ2_0_ROCMFPX;
};
template <std::uint32_t Type> struct A8HasMin {
    static constexpr bool value =
        Type == kQ4_K || Type == kQ5_K || Type == kQ2_K ||
        Type == kQ4_1 || Type == kQ5_1 || Type == kIQ1_S;
};
template <std::uint32_t Type> struct A8HostSum {
    static constexpr bool value =
        Type == kQ4_K || Type == kQ5_K ||
        Type == kQ4_1 || Type == kQ5_1 || Type == kIQ1_S;
};

/// @brief Pack one signed int8 code into byte `t` of a little-endian 64-bit code word.
__device__ __forceinline__ std::uint64_t a8_pack_code(std::uint64_t acc, int t, int code) {
    return acc | (std::uint64_t(static_cast<std::uint8_t>(static_cast<std::int8_t>(code)))
                   << (8 * t));
}

/// @brief Map a 4-bit FP4 (E2M1) code to twice its value as a signed integer in [-12, 12].
__device__ __forceinline__ int a8_e2m1_code2(unsigned nib) {
    const unsigned e = (nib >> 1) & 3u;
    const unsigned m = nib & 1u;
    const int mag = (e == 0u ? 0 : (1 << e)) +
                     int(m) * (e == 0u ? 1 : int(1u << (e - 1u)));
    return (nib & 8u) ? -mag : mag;
}

/**
 * @brief Stage the int8 weight tile and scale/min tiles for one 256-wide K block.
 *
 * Covers every A8 tiled64 type except the original Q4_K/Q5_K/Q6_K/Q8_0 staging (which stays
 * inline in the kernel). Lane l owns the eight consecutive values [8*l, 8*l+8) (or the IQ2/IQ1
 * 32*ib + 8*il ordering) and writes them as signed int8 codes to the logical-K position in
 * `sw[rr*272]`. Scales are written to the kernel's permuted `[group][row]` layout
 * (`perm = ((rr & 15) << 2) | (rr >> 4)`). IQ grid/sign tables come from `tab`, which the
 * kernel mirrors into shared memory where the LDS budget allows.
 *
 * @param w           Base pointer of the weight matrix.
 * @param w_row_bytes Bytes per logical row for this type and k.
 * @param rows        Logical row count of the matrix.
 * @param row_base    First row of this 64-row block.
 * @param warp        Warp index within the block.
 * @param lane        Lane index within the warp.
 * @param kRowsPerWarp Rows staged per warp (4 for TOKS=128, 8 for TOKS=64).
 * @param k0          First K index of the current 256-wide block.
 * @param sw          Shared int8 tile (64 x 272).
 * @param sws         Shared scale tile ([8 or 16] x 64).
 * @param swm         Shared min tile ([8 or 16] x 64) or nullptr-equivalent when unused.
 * @param tab         IQ lookup tables (shared copies where mirrored).
 */
template <std::uint32_t Type>
__device__ __forceinline__ void stage_i8_tiled64_extra(
    const std::uint8_t* __restrict__ w, std::uint64_t w_row_bytes, int rows, int row_base,
    int warp, int lane, int kRowsPerWarp, int k0, std::int8_t* sw, float* sws, float* swm,
    const IqTables& tab) {
    constexpr int kRows = 64;
    constexpr int kRowStride = 272;
    static_assert(A8Tiled64Type<Type>::value && Type != kQ4_K && Type != kQ5_K &&
                  Type != kQ6_K && Type != kQ8_0, "stage_i8_tiled64_extra type");
    for (int j = 0; j < kRowsPerWarp; ++j) {
        const int rr = warp * kRowsPerWarp + j;
        const int grow = row_base + rr;
        const int perm = ((rr & 15) << 2) | (rr >> 4);
        std::int8_t* dst = sw + rr * kRowStride;
        if (grow >= rows) {
#pragma unroll
            for (int t = 0; t < 16; ++t)
                *reinterpret_cast<uint4*>(dst + 16 * t) = make_uint4(0u, 0u, 0u, 0u);
            continue;
        }
        const std::uint8_t* wrow = w + std::uint64_t(grow) * w_row_bytes;
        const int s = lane >> 2;
        const int q = lane & 3;
        const int v0 = 8 * q;
        const int il = lane >> 3;
        const int ib = lane & 7;
        if constexpr (Type == kQ4_0 || Type == kQ4_1 || Type == kQ5_0 || Type == kQ5_1) {
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 5) + s) * BlockBytes<Type>::value;
            const bool hi = v0 >= 16;
            std::uint64_t codes = 0;
            if constexpr (Type == kQ4_0 || Type == kQ4_1) {
                const std::uint8_t* qs = blk + (Type == kQ4_0 ? 2 : 4);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int nib = hi ? (int(qs[(v0 & 15) + t]) >> 4)
                                        : (int(qs[v0 + t]) & 15);
                    const int code = (Type == kQ4_0) ? (nib - 8) : nib;
                    codes = a8_pack_code(codes, t, code);
                }
            } else {
                const std::uint32_t qh =
                    detail::load_bytes<std::uint32_t>(blk + (Type == kQ5_0 ? 2 : 4));
                const std::uint8_t* qs = blk + (Type == kQ5_0 ? 6 : 8);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int pos = v0 + t;
                    const int nib = hi ? (int(qs[(v0 & 15) + t]) >> 4)
                                        : (int(qs[v0 + t]) & 15);
                    const int qv = nib | (int((qh >> pos) & 1u) << 4);
                    const int code = (Type == kQ5_0) ? (qv - 16) : qv;
                    codes = a8_pack_code(codes, t, code);
                }
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (q == 0) {
                const float d = detail::half_at(blk);
                sws[s * kRows + perm] = d;
                if constexpr (Type == kQ4_1 || Type == kQ5_1) {
                    swm[s * kRows + perm] = -detail::half_at(blk + 2);
                }
            }
        } else if constexpr (Type == kQ4_0_ROCMFP4 || Type == kQ4_0_ROCMFP4_FAST ||
                             Type == kQ4_0_ROCMI4) {
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 5) + s) * BlockBytes<Type>::value;
            const bool hi = v0 >= 16;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const unsigned byte = hi ? blk[(v0 & 15) + t] : blk[v0 + t];
                const unsigned nib = hi ? (byte >> 4) : (byte & 15u);
                const int code = (Type == kQ4_0_ROCMI4) ? rocmi4_nibble_signed(nib)
                                                         : rocmfp4_decode_code(nib);
                codes = a8_pack_code(codes, t, code);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if constexpr (Type == kQ4_0_ROCMFP4) {
                if ((lane & 1) == 0)
                    sws[(lane >> 1) * kRows + perm] =
                        rocmfpx_scale_half_f32(blk[16 + ((lane >> 1) & 1)]);
            } else if (q == 0) {
                sws[s * kRows + perm] = rocmfpx_scale_half_f32(blk[16]);
            }
        } else if constexpr (Type == kQ8_0_ROCMFPX) {
            const std::uint8_t* blk = wrow + std::uint64_t((k0 >> 5) + s) * 33;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t)
                codes = a8_pack_code(codes, t, int(static_cast<std::int8_t>(blk[v0 + t])));
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (q == 0)
                sws[s * kRows + perm] = rocmfpx_scale_half_f32(blk[32]);
        } else if constexpr (Type == kQ2_0_ROCMFPX) {
            const std::uint8_t* blk = wrow + std::uint64_t((k0 >> 5) + s) * 10;
            const int half = q >> 1;
            const int j0 = 8 * (q & 1);
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jj = j0 + t;
                const unsigned byte = blk[half * 4 + (jj >> 2)];
                const int code = rocmfpx_fp2_code((byte >> (2 * (jj & 3))) & 3u);
                codes = a8_pack_code(codes, t, code);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 1) == 0)
                sws[(lane >> 1) * kRows + perm] =
                    rocmfpx_scale_half_f32(blk[8 + half]);
        } else if constexpr (Type == kQ3_0_ROCMFPX) {
            const std::uint8_t* blk = wrow + std::uint64_t((k0 >> 5) + s) * 14;
            const std::uint8_t* g = blk + q * 3;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                unsigned c = 0;
                if (t == 0) c = g[0] & 7u;
                else if (t == 1) c = (g[0] >> 3) & 7u;
                else if (t == 2) c = ((g[0] >> 6) & 3u) | ((g[1] & 1u) << 2);
                else if (t == 3) c = (g[1] >> 1) & 7u;
                else if (t == 4) c = (g[1] >> 4) & 7u;
                else if (t == 5) c = ((g[1] >> 7) & 1u) | ((g[2] & 3u) << 1);
                else if (t == 6) c = (g[2] >> 2) & 7u;
                else c = (g[2] >> 5) & 7u;
                codes = a8_pack_code(codes, t, rocmfpx_fp3_code(c));
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 1) == 0)
                sws[(lane >> 1) * kRows + perm] =
                    rocmfpx_scale_half_f32(blk[12 + (q >> 1)]);
        } else if constexpr (Type == kQ6_0_ROCMFPX) {
            const std::uint8_t* blk = wrow + std::uint64_t((k0 >> 5) + s) * 26;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jv = 8 * q + t;
                const int grp = jv >> 2;
                const int ln = jv & 3;
                const std::uint8_t* g = blk + grp * 3;
                unsigned c = 0;
                if (ln == 0) c = g[0] & 63u;
                else if (ln == 1) c = ((g[0] >> 6) & 3u) | ((g[1] & 15u) << 2);
                else if (ln == 2) c = ((g[1] >> 4) & 15u) | ((g[2] & 3u) << 4);
                else c = (g[2] >> 2) & 63u;
                codes = a8_pack_code(codes, t, rocmfpx_fp6_code(c));
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 1) == 0)
                sws[(lane >> 1) * kRows + perm] =
                    rocmfpx_scale_half_f32(blk[24 + (q >> 1)]);
        } else if constexpr (Type == kIQ4_NL) {
            const std::uint8_t* blk = wrow + std::uint64_t((k0 >> 5) + s) * 18;
            const std::uint8_t* qs = blk + 2;
            const bool hi = v0 >= 16;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int nib = hi ? (int(qs[(v0 & 15) + t]) >> 4)
                                    : (int(qs[v0 + t]) & 15);
                codes = a8_pack_code(codes, t, int(tab.iq4nl[nib]));
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (q == 0) sws[s * kRows + perm] = detail::half_at(blk);
        } else if constexpr (Type == kMXFP4) {
            const std::uint8_t* blk = wrow + std::uint64_t((k0 >> 5) + s) * 17;
            const std::uint8_t* qs = blk + 1;
            const bool hi = v0 >= 16;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int nib = hi ? (int(qs[(v0 & 15) + t]) >> 4)
                                    : (int(qs[v0 + t]) & 15);
                codes = a8_pack_code(codes, t, a8_e2m1_code2(unsigned(nib)));
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (q == 0)
                sws[s * kRows + perm] = mxfp4_e8m0(blk[0]) * 0.5f;
        } else if constexpr (Type == kIQ1_S) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 50;
            const std::uint16_t qh = detail::load_bytes<std::uint16_t>(blk + 34 + 2 * s);
            const std::uint32_t idx =
                std::uint32_t(blk[2 + 4 * s + q]) |
                (std::uint32_t((qh >> (3 * q)) & 7u) << 8);
            const std::uint32_t grid = tab.iq1s_grid[idx];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int code = (t < 4) ? int((grid >> (8 * t)) & 0x0Fu)
                                          : int((grid >> (8 * (t - 4) + 4)) & 0x0Fu);
                codes = a8_pack_code(codes, t, code);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (q == 0) {
                const float factor =
                    detail::half_at(blk) * float(2 * ((qh >> 12) & 7u) + 1u);
                const float delta = (qh & 0x8000u) ? -1.125f : -0.875f;
                sws[s * kRows + perm] = factor;
                swm[s * kRows + perm] = -factor * delta;
            }
        } else if constexpr (Type == kIQ4_XS) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 136;
            const unsigned sh = detail::load_bytes<std::uint16_t>(blk + 2);
            const unsigned ls =
                ((unsigned(blk[4 + (s >> 1)]) >> (4 * (s & 1))) & 15u) |
                (((sh >> (2 * s)) & 3u) << 4);
            const float d = detail::half_at(blk) * float(int(ls) - 32);
            const std::uint8_t* qp = blk + 8 + 16 * s + 8 * (q & 1);
            const bool hi = q >= 2;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int nib = hi ? int(qp[t] >> 4) : int(qp[t] & 15u);
                codes = a8_pack_code(codes, t, int(tab.iq4nl[nib]));
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (q == 0) {
                sws[(2 * s) * kRows + perm] = d;
                sws[(2 * s + 1) * kRows + perm] = d;
            }
        } else if constexpr (Type == kIQ3_XXS) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 98;
            const std::uint32_t aux = detail::load_bytes<std::uint32_t>(blk + 66 + 4 * s);
            const std::uint32_t signs = tab.signs[(aux >> (7 * q)) & 127u];
            const float d = detail::half_at(blk) * (0.5f + float(aux >> 28)) * 0.5f;
            std::uint64_t codes = 0;
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const std::uint32_t grid =
                    tab.iq3xxs_grid[blk[2 + 8 * s + 2 * q + g]];
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int gv = int((grid >> (8 * jj)) & 0xFFu);
                    const bool neg = ((signs >> (4 * g + jj)) & 1u) != 0u;
                    codes = a8_pack_code(codes, 4 * g + jj, neg ? -gv : gv);
                }
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (q == 0) {
                sws[(2 * s) * kRows + perm] = d;
                sws[(2 * s + 1) * kRows + perm] = d;
            }
        } else if constexpr (Type == kIQ3_S) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 110;
            const int qh = blk[66 + s];
            const int g0 = 2 * q;
            const int n0 = blk[2 + 8 * s + g0] | (((qh >> g0) & 1) << 8);
            const int n1 = blk[2 + 8 * s + g0 + 1] | (((qh >> (g0 + 1)) & 1) << 8);
            const std::uint32_t grid0 = tab.iq3s_grid[n0];
            const std::uint32_t grid1 = tab.iq3s_grid[n1];
            const unsigned sign_byte = blk[74 + 4 * s + q];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int gv0 = int((grid0 >> (8 * t)) & 0xFFu);
                const int gv1 = int((grid1 >> (8 * t)) & 0xFFu);
                codes = a8_pack_code(codes, t,
                                      ((sign_byte >> t) & 1u) ? -gv0 : gv0);
                codes = a8_pack_code(codes, t + 4,
                                      ((sign_byte >> (t + 4)) & 1u) ? -gv1 : gv1);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (q == 0) {
                const int sc = (int(blk[106 + (s >> 1)]) >> (4 * (s & 1))) & 15;
                const float d = detail::half_at(blk) * float(1 + 2 * sc);
                sws[(2 * s) * kRows + perm] = d;
                sws[(2 * s + 1) * kRows + perm] = d;
            }
        } else if constexpr (Type == kIQ2_S) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 82;
            const unsigned qh = blk[66 + s];
            const int gi = blk[2 + 4 * s + q] | ((qh << (8 - 2 * q)) & 0x300);
            const std::uint64_t grid = tab.iq2s_grid[gi];
            const unsigned sign_byte = blk[34 + 4 * s + q];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int gv = int((grid >> (8 * t)) & 0xFFu);
                codes = a8_pack_code(codes, t,
                                      ((sign_byte >> t) & 1u) ? -gv : gv);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((q & 1) == 0) {
                const unsigned sc = blk[74 + s];
                const float d =
                    detail::half_at(blk) *
                    (0.5f + float(q < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
                sws[(2 * s + (q >> 1)) * kRows + perm] = d;
            }
        } else if constexpr (Type == kIQ2_XXS) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 66;
            const std::uint8_t* q2 = blk + 2 + 8 * ib;
            const std::uint32_t aux32 = detail::load_bytes<std::uint32_t>(q2 + 4);
            const std::uint32_t signs = tab.signs[(aux32 >> (7 * il)) & 127u];
            const std::uint64_t grid = tab.iq2xxs_grid[q2[il]];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int gv = int((grid >> (8 * t)) & 0xFFu);
                codes = a8_pack_code(codes, t, ((signs >> t) & 1u) ? -gv : gv);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 32 * ib + 8 * il) = codes;
            if (il == 0) {
                const float d =
                    detail::half_at(blk) * (0.5f + float(aux32 >> 28)) * 0.25f;
                sws[(2 * ib) * kRows + perm] = d;
                sws[(2 * ib + 1) * kRows + perm] = d;
            }
        } else if constexpr (Type == kIQ2_XS) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 74;
            const std::uint16_t q2 =
                detail::load_bytes<std::uint16_t>(blk + 2 + 8 * ib + 2 * il);
            const std::uint32_t signs = tab.signs[q2 >> 9];
            const std::uint64_t grid = tab.iq2xs_grid[q2 & 511u];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int gv = int((grid >> (8 * t)) & 0xFFu);
                codes = a8_pack_code(codes, t, ((signs >> t) & 1u) ? -gv : gv);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 32 * ib + 8 * il) = codes;
            if ((il & 1) == 0) {
                const std::uint8_t sc = blk[66 + ib];
                const float d =
                    detail::half_at(blk) *
                    (0.5f + float((sc >> (4 * (il >> 1))) & 0xF)) * 0.25f;
                sws[(2 * ib + (il >> 1)) * kRows + perm] = d;
            }
        } else if constexpr (Type == kQ3_K) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 110;
            const int h = s >> 2;
            const int jj = s & 3;
            const std::uint8_t* lop = blk + 32 + 32 * h + 8 * q;
            const std::uint8_t* hip = blk + 8 * q;
            const int sh = 4 * h + jj;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int low = (int(lop[t]) >> (2 * jj)) & 3;
                const int high = (int(hip[t]) >> sh) & 1;
                codes = a8_pack_code(codes, t, low + 4 * high - 4);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 1) == 0) {
                const int kk = ((lane >> 1) & 7) | ((lane >> 4) << 3);
                const int sc =
                    int(((blk[96 + (kk & 7)] >> (4 * (kk >> 3))) & 15u) |
                        (((blk[104 + (kk & 3)] >> (2 * (kk >> 2))) & 3u) << 4)) - 32;
                sws[kk * kRows + perm] = detail::half_at(blk + 108) * float(sc);
            }
        } else if constexpr (Type == kQ2_K) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 84;
            const int h = s >> 2;
            const int jj = s & 3;
            const std::uint8_t* cp = blk + 16 + 32 * h + 8 * q;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int code = (int(cp[t]) >> (2 * jj)) & 3;
                codes = a8_pack_code(codes, t, code);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 1) == 0) {
                const int g = lane >> 1;
                const unsigned sc = blk[g];
                sws[g * kRows + perm] = detail::half_at(blk + 80) * float(sc & 15u);
                swm[g * kRows + perm] = detail::half_at(blk + 82) * float(sc >> 4);
            }
        } else if constexpr (Type == kIQ1_M) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 56;
            const std::uint8_t* qs = blk;
            const std::uint8_t* qh = blk + 32;
            const std::uint8_t* sbytes = blk + 48;
            const std::uint16_t sc0 = detail::load_bytes<std::uint16_t>(sbytes + 0);
            const std::uint16_t sc1 = detail::load_bytes<std::uint16_t>(sbytes + 2);
            const std::uint16_t sc2 = detail::load_bytes<std::uint16_t>(sbytes + 4);
            const std::uint16_t sc3 = detail::load_bytes<std::uint16_t>(sbytes + 6);
            const std::uint16_t sc[4] = {sc0, sc1, sc2, sc3};
            const std::uint16_t scale_bits =
                std::uint16_t((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                               ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            const float scale_f16 = detail::half_at(
                reinterpret_cast<const std::uint8_t*>(&scale_bits));
            const int ib16 = 2 * ib + (il >> 1);
            const float d =
                scale_f16 * float(2 * ((sc[ib16 >> 2] >> (3 * (ib16 & 3))) & 7) + 1);
            const std::uint8_t qhb = qh[2 * ib + (il >> 1)];
            const int shift = 4 * (il & 1);
            const int off = (qhb & (0x08u << shift)) ? -9 : -7;
            const std::uint32_t grid_index =
                std::uint32_t(qs[4 * ib + il]) | (std::uint32_t((qhb >> shift) & 7) << 8);
            const std::uint32_t grid = tab.iq1s_grid[grid_index];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int q0 = int((grid >> (8 * t)) & 0x0Fu);
                const int q1 = int((grid >> (8 * t + 4)) & 0x0Fu);
                codes = a8_pack_code(codes, t, 8 * q0 + off);
                codes = a8_pack_code(codes, t + 4, 8 * q1 + off);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 32 * ib + 8 * il) = codes;
            if ((il & 1) == 0)
                sws[(2 * ib + (il >> 1)) * kRows + perm] = d * 0.125f;
        } else if constexpr (Type == kTQ1_0) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 54;
            static constexpr int kPow3[5] = {1, 3, 9, 27, 81};
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jv = 8 * lane + t;
                int n = 0, byte = 0;
                if (jv < 160) {
                    n = jv / 32;
                    byte = blk[jv - n * 32];
                } else if (jv < 240) {
                    const int jj = jv - 160;
                    n = jj / 16;
                    byte = blk[32 + jj - n * 16];
                } else {
                    const int jj = jv - 240;
                    n = jj / 4;
                    byte = blk[48 + (jj & 3)];
                }
                const std::uint8_t qv = static_cast<std::uint8_t>(byte * kPow3[n]);
                const int xi = (int(qv) * 3) >> 8;
                codes = a8_pack_code(codes, t, xi - 1);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (lane < 16) sws[lane * kRows + perm] = detail::half_at(blk + 52);
        } else if constexpr (Type == kTQ2_0) {
            const std::uint8_t* blk = wrow + std::uint64_t(k0 >> 8) * 66;
            const int chunk = (8 * lane) >> 7;
            const int sh = 2 * (((8 * lane) & 127) >> 5);
            const int m0 = (8 * lane) & 31;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int code = int((blk[chunk * 32 + m0 + t] >> sh) & 3u) - 1;
                codes = a8_pack_code(codes, t, code);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if (lane < 16) sws[lane * kRows + perm] = detail::half_at(blk + 64);
        } else if constexpr (Type == kQ2_0) {
            const int b = lane >> 3;
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 6) + b) * 18;
            const std::uint8_t* qs = blk + 2;
            const int j0 = 8 * (lane & 7);
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jj = j0 + t;
                const int code = (int(qs[jj >> 2]) >> (2 * (jj & 3))) & 3;
                codes = a8_pack_code(codes, t, code - 1);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 7) == 0) {
                const float d = detail::half_at(blk);
                for (int g = 0; g < 4; ++g) sws[(4 * b + g) * kRows + perm] = d;
            }
        } else if constexpr (Type == kPQ2_0) {
            const int b = lane >> 4;
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 7) + b) * 34;
            const std::uint8_t* qs = blk + 2;
            const int j0 = 8 * (lane & 15);
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jj = j0 + t;
                const int code = (int(qs[jj >> 2]) >> (2 * (jj & 3))) & 3;
                codes = a8_pack_code(codes, t, code - 1);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 15) == 0) {
                const float d = detail::half_at(blk);
                for (int g = 0; g < 8; ++g) sws[(8 * b + g) * kRows + perm] = d;
            }
        } else if constexpr (Type == kPTQ1_0) {
            const int b = lane >> 4;
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 7) + b) * 28;
            static constexpr int kPow3[5] = {1, 3, 9, 27, 81};
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jv = 8 * (lane & 15) + t;
                unsigned qv = 0;
                int n = 0;
                if (jv < 80) {
                    n = jv / 16;
                    qv = blk[jv - n * 16];
                } else if (jv < 120) {
                    const int jj = jv - 80;
                    n = jj / 8;
                    qv = blk[16 + jj - n * 8];
                } else {
                    const int jj = jv - 120;
                    n = jj / 2;
                    qv = blk[24 + (jj & 1)];
                }
                const unsigned rem = (qv * unsigned(kPow3[n])) & 0xFFu;
                const int digit = int((rem * 3u) >> 8);
                codes = a8_pack_code(codes, t, digit - 1);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 15) == 0) {
                const float d = detail::half_at(blk + 26);
                for (int g = 0; g < 8; ++g) sws[(8 * b + g) * kRows + perm] = d;
            }
        } else if constexpr (Type == kNVFP4) {
            const int b = lane >> 3;
            const int sub = (lane >> 1) & 3;
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 6) + b) * 36;
            const int j16 = (lane & 1) * 8;
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jj = j16 + t;
                const unsigned byte = blk[4 + sub * 8 + (jj & 7)];
                const unsigned nib = (jj < 8) ? (byte & 15u) : (byte >> 4);
                codes = a8_pack_code(codes, t, a8_e2m1_code2(nib));
            }
            *reinterpret_cast<std::uint64_t*>(dst + 8 * lane) = codes;
            if ((lane & 1) == 0)
                sws[(lane >> 1) * kRows + perm] = nvfp4_ue4m3(blk[sub]) * 0.5f;
        } else if constexpr (Type == kIQ2_XXS_128) {
            const int b = lane >> 4;
            const int lb = lane & 15;
            const int sub = lb >> 2;
            const int l = lb & 3;
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 7) + b) * 34;
            const std::uint8_t* q2 = blk + 2 + 8 * sub;
            const std::uint32_t q2_lo = detail::load_bytes<std::uint32_t>(q2);
            const std::uint32_t q2_hi = detail::load_bytes<std::uint32_t>(q2 + 4);
            const std::uint32_t signs = tab.signs[(q2_hi >> (7 * l)) & 127u];
            const std::uint64_t grid = tab.iq2xxs_grid[(q2_lo >> (8 * l)) & 0xFFu];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int gv = int((grid >> (8 * t)) & 0xFFu);
                codes = a8_pack_code(codes, t, ((signs >> t) & 1u) ? -gv : gv);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 128 * b + 32 * sub + 8 * l) = codes;
            if (l == 0) {
                const float d =
                    detail::half_at(blk) * 0.25f * (0.5f + float(q2_hi >> 28));
                sws[(8 * b + 2 * sub) * kRows + perm] = d;
                sws[(8 * b + 2 * sub + 1) * kRows + perm] = d;
            }
        } else if constexpr (Type == kIQ2_XS_128) {
            const int b = lane >> 4;
            const int lb = lane & 15;
            const int sub = lb >> 1;
            const int kbit = lb & 1;
            const std::uint8_t* blk =
                wrow + std::uint64_t((k0 >> 7) + b) * 38;
            const std::uint16_t q2 =
                detail::load_bytes<std::uint16_t>(blk + 2 + 2 * (2 * sub + kbit));
            const std::uint32_t signs = tab.signs[q2 >> 9];
            const std::uint64_t grid = tab.iq2xs_grid[q2 & 511u];
            std::uint64_t codes = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int gv = int((grid >> (8 * t)) & 0xFFu);
                codes = a8_pack_code(codes, t, ((signs >> t) & 1u) ? -gv : gv);
            }
            *reinterpret_cast<std::uint64_t*>(dst + 128 * b + 16 * sub + 8 * kbit) = codes;
            if (kbit == 0) {
                const int lsc =
                    (int(blk[34 + (sub >> 1)]) >> (4 * (sub & 1))) & 15;
                const float d = detail::half_at(blk) * 0.25f * (0.5f + float(lsc));
                sws[(8 * b + sub) * kRows + perm] = d;
            }
        } else {
            static_assert(Type == 0xFFFFFFFFu,
                          "stage_i8_tiled64_extra: unsupported type");
        }
    }
}

// Dense prefill i8 GEMM: 64 rows x 64 tokens per block (256 threads, 4 rows x 4 tokens
// per thread). Rows and tokens owned by a thread are strided by 16 so each LDS b128 access
// sees the minimum bank spread, while the per-32 (Q5_K) or per-16 (Q6_K) scales are stored
// in a matching permuted [s][64] layout and loaded as one float4 per row/token group.
// Weight blocks are preloaded for all 8 rows per warp before decode to hide global latency.
template <std::uint32_t Type, int TOKS>
__launch_bounds__(16 * (TOKS / 4)) __attribute__((amdgpu_waves_per_eu(6, 8)))
__global__ void matmul_i8_tiled64_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const std::int8_t* __restrict__ xq,
    const float* __restrict__ sx, const std::int32_t* __restrict__ sumq, int tokens,
    int out_stride, float* __restrict__ out, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    static_assert(A8Tiled64Type<Type>::value, "matmul_i8_tiled64_kernel type");
    constexpr int kRowStride = 272;
    constexpr int kRows = 64;
    constexpr int kToks = TOKS;
    constexpr int kThreads = 16 * (TOKS / 4);
    constexpr int kNT = TOKS / 4;
    constexpr int kRowsPerWarp = kRows / (kThreads / 32);
    constexpr int kGroups = A8Group16<Type>::value ? 16 : 8;
    constexpr int kTabWords = iq_table_words<Type>();
    // IQ2_S (8 KiB), IQ1_S and IQ1_M (8 KiB) tables plus the 128-token tile exceed the 64 KiB
    // workgroup LDS limit on gfx1031; those three types read the global constant tables.
    constexpr bool kMirrorIq =
        Type != kIQ2_S && Type != kIQ1_S && Type != kIQ1_M;
    constexpr int kTabGridWords = (kMirrorIq && kTabWords > 0) ? kTabWords : 1;
    __shared__ std::uint32_t s_iq_grid[kTabGridWords];
    __shared__ std::uint8_t s_iq_signs[kMirrorIq && kTabWords > 0 ? 128 : 1];
    __shared__ std::int8_t s_iq4nl[kMirrorIq && (Type == kIQ4_NL || Type == kIQ4_XS) ? 16 : 1];
    __shared__ __align__(16) std::int8_t sw[kRows * kRowStride];
    __shared__ __align__(16) std::int8_t sxp[kToks * kRowStride];
    __shared__ __align__(16) float sws[kGroups * kRows];
    __shared__ __align__(16) float swm[A8HasMin<Type>::value ? kGroups * kRows : 1];
    __shared__ __align__(16) float sxs[8 * kToks];
    __shared__ __align__(16) std::int32_t ssum[A8HostSum<Type>::value ? 8 * kToks : 1];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int il = lane >> 3;
    const int ir = lane & 7;
    const int tr = (warp & 7) * 2 + (lane >> 4);
    const int tt = (warp >> 3) * 16 + (lane & 15);
    const int row_base = int(blockIdx.y) * kRows;
    const int token_base = int(blockIdx.x) * kToks;
    const int blocks512 = k >> 5;
    std::uint64_t w_row_bytes = 0;
    if constexpr (IsBlock256<Type>::value)
        w_row_bytes = std::uint64_t(k >> 8) * BlockBytes<Type>::value;
    else if constexpr (IsBlock32<Type>::value)
        w_row_bytes = std::uint64_t(k >> 5) * BlockBytes<Type>::value;
    else if constexpr (IsBlock64<Type>::value)
        w_row_bytes = std::uint64_t(k >> 6) * BlockBytes<Type>::value;
    else if constexpr (IsBlock128<Type>::value)
        w_row_bytes = std::uint64_t(k >> 7) * BlockBytes<Type>::value;
    else if constexpr (IsNvfp4<Type>::value)
        w_row_bytes = std::uint64_t(k >> 6) * 36;
    else
        w_row_bytes = std::uint64_t(k) * BlockBytes<Type>::value;
    IqTables iq_tab = iq_tables_global();
    if constexpr (kMirrorIq &&
                  (kTabWords > 0 || Type == kIQ4_NL || Type == kIQ4_XS)) {
        iq_tab = load_iq_tables<Type>(s_iq_grid, s_iq_signs, s_iq4nl, tid, kThreads);
        // The shared table copies must be visible before the first K-block staging reads
        // them; the k0 loop only synchronizes before compute, not before staging.
        __syncthreads();
    }
    const int bit0 = 2 * il, bit1 = 2 * il + 1;
    const std::uint32_t mask0 = 0x01010101u << bit0;
    const std::uint32_t mask1 = 0x01010101u << bit1;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < k; k0 += 256) {
        const int rem = min(256, k - k0);
        if (k0 > 0) __syncthreads();
        // Weight staging: warp owns rows warp*8 + 0..7.
        if constexpr (Type == kQ4_K) {
            uint4 head[kRowsPerWarp];
            std::uint32_t q4v[kRowsPerWarp];
            const bool full = row_base + kRows <= rows;
#pragma unroll
            for (int j = 0; j < kRowsPerWarp; ++j) {
                const int grow = row_base + warp * kRowsPerWarp + j;
                if (full || grow < rows) {
                    const std::uint8_t* blk = w + std::uint64_t(grow) * w_row_bytes +
                                              std::uint64_t(k0 >> 8) * 144;
                    head[j] = *reinterpret_cast<const uint4*>(blk);
                    q4v[j] = detail::load_bytes<std::uint32_t>(blk + 16 + 32 * il + 4 * ir);
                } else {
                    head[j] = make_uint4(0u, 0u, 0u, 0u);
                    q4v[j] = 0u;
                }
            }
#pragma unroll
            for (int j = 0; j < kRowsPerWarp; ++j) {
                const int rr = warp * kRowsPerWarp + j;
                std::int8_t* dst = sw + rr * kRowStride;
                const int xpos0 = 64 * il + 4 * ir;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0) = q4v[j] & 0x0F0F0F0Fu;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0 + 32) =
                    (q4v[j] >> 4) & 0x0F0F0F0Fu;
                if (ir == 0) {
                    const float dall = dev::fp16_to_f32(static_cast<std::uint16_t>(head[j].x));
                    const float dmin = dev::fp16_to_f32(static_cast<std::uint16_t>(head[j].x >> 16));
                    int sc0, mn0, sc1, mn1;
                    detail::k_scale_min6(head[j].y, head[j].z, head[j].w, il, sc0, mn0, sc1,
                                         mn1);
                    const int perm = ((rr & 15) << 2) | (rr >> 4);
                    sws[(2 * il) * kRows + perm] = dall * float(sc0);
                    swm[(2 * il) * kRows + perm] = dmin * float(mn0);
                    sws[(2 * il + 1) * kRows + perm] = dall * float(sc1);
                    swm[(2 * il + 1) * kRows + perm] = dmin * float(mn1);
                }
            }
        } else if constexpr (Type == kQ5_K) {
            uint4 head[kRowsPerWarp];
            std::uint32_t q4v[kRowsPerWarp], qh4v[kRowsPerWarp];
            if (row_base + kRows <= rows) {
#pragma unroll
                for (int j = 0; j < kRowsPerWarp; ++j) {
                    const int grow = row_base + warp * kRowsPerWarp + j;
                    const std::uint8_t* blk = w + std::uint64_t(grow) * w_row_bytes +
                                              std::uint64_t(k0 >> 8) * 176;
                    head[j] = *reinterpret_cast<const uint4*>(blk);
                    q4v[j] = detail::load_bytes<std::uint32_t>(blk + 48 + 32 * il + 4 * ir);
                    qh4v[j] = detail::load_bytes<std::uint32_t>(blk + 16 + 4 * ir);
                }
            } else {
#pragma unroll
                for (int j = 0; j < kRowsPerWarp; ++j) {
                    const int grow = row_base + warp * kRowsPerWarp + j;
                    if (grow < rows) {
                        const std::uint8_t* blk = w + std::uint64_t(grow) * w_row_bytes +
                                                  std::uint64_t(k0 >> 8) * 176;
                        head[j] = *reinterpret_cast<const uint4*>(blk);
                        q4v[j] = detail::load_bytes<std::uint32_t>(blk + 48 + 32 * il + 4 * ir);
                        qh4v[j] = detail::load_bytes<std::uint32_t>(blk + 16 + 4 * ir);
                    } else {
                        head[j] = make_uint4(0u, 0u, 0u, 0u);
                        q4v[j] = 0u;
                        qh4v[j] = 0u;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < kRowsPerWarp; ++j) {
                const int rr = warp * kRowsPerWarp + j;
                std::int8_t* dst = sw + rr * kRowStride;
                std::uint32_t hb0 = qh4v[j] & mask0;
                hb0 = (bit0 <= 4) ? (hb0 << (4 - bit0)) : (hb0 >> (bit0 - 4));
                std::uint32_t hb1 = qh4v[j] & mask1;
                hb1 = (bit1 <= 4) ? (hb1 << (4 - bit1)) : (hb1 >> (bit1 - 4));
                const std::uint32_t lo = (q4v[j] & 0x0F0F0F0Fu) | hb0;
                const std::uint32_t hi = ((q4v[j] >> 4) & 0x0F0F0F0Fu) | hb1;
                const int xpos0 = 64 * il + 4 * ir;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0) = lo;
                *reinterpret_cast<std::uint32_t*>(dst + xpos0 + 32) = hi;
                if (ir == 0) {
                    const float dall =
                        dev::fp16_to_f32(static_cast<std::uint16_t>(head[j].x));
                    const float dmin =
                        dev::fp16_to_f32(static_cast<std::uint16_t>(head[j].x >> 16));
                    int sc0, mn0, sc1, mn1;
                    detail::k_scale_min6(head[j].y, head[j].z, head[j].w, il, sc0, mn0, sc1,
                                         mn1);
                    const int perm = ((rr & 15) << 2) | (rr >> 4);
                    sws[(2 * il) * kRows + perm] = dall * float(sc0);
                    swm[(2 * il) * kRows + perm] = dmin * float(mn0);
                    sws[(2 * il + 1) * kRows + perm] = dall * float(sc1);
                    swm[(2 * il + 1) * kRows + perm] = dmin * float(mn1);
                }
            }
        } else if constexpr (Type == kQ6_K) {
            const int c0 = lane;
            const int c1 = lane + 32;
            const int g0 = c0 >> 2, g1 = c1 >> 2;
            const int kk = lane & 3;
            const int ip0 = g0 >> 3, h0 = g0 & 7;
            const int ip1 = g1 >> 3, h1 = g1 & 7;
            const int ql0 = 64 * ip0 + ((h0 & 2) ? 32 : 0) + (h0 & 1) * 16 + 4 * kk;
            const int qh0 = 32 * ip0 + (h0 & 1) * 16 + 4 * kk;
            const int sh0 = (h0 >= 4 ? 4 : 0) + ((h0 & 2) ? 2 : 0);
            const int ql1 = 64 * ip1 + ((h1 & 2) ? 32 : 0) + (h1 & 1) * 16 + 4 * kk;
            const int qh1 = 32 * ip1 + (h1 & 1) * 16 + 4 * kk;
            const int sh1 = (h1 >= 4 ? 4 : 0) + ((h1 & 2) ? 2 : 0);
            std::uint32_t ql0v[kRowsPerWarp], qh0v[kRowsPerWarp], ql1v[kRowsPerWarp], qh1v[kRowsPerWarp];
            float d0v[kRowsPerWarp];
            std::int8_t sc0v[kRowsPerWarp], sc1v[kRowsPerWarp];
            const bool full = row_base + kRows <= rows;
#pragma unroll
            for (int j = 0; j < kRowsPerWarp; ++j) {
                const int grow = row_base + warp * kRowsPerWarp + j;
                ql0v[j] = qh0v[j] = ql1v[j] = qh1v[j] = 0u;
                d0v[j] = 0.0f;
                sc0v[j] = sc1v[j] = 0;
                if (full || grow < rows) {
                    const std::uint8_t* blk = w + std::uint64_t(grow) * w_row_bytes +
                                              std::uint64_t(k0 >> 8) * 210;
                    ql0v[j] = detail::load_bytes<std::uint32_t>(blk + ql0);
                    qh0v[j] = detail::load_bytes<std::uint32_t>(blk + 128 + qh0);
                    ql1v[j] = detail::load_bytes<std::uint32_t>(blk + ql1);
                    qh1v[j] = detail::load_bytes<std::uint32_t>(blk + 128 + qh1);
                    d0v[j] = detail::half_at(blk + 208);
                    sc0v[j] = static_cast<std::int8_t>(blk[192 + g0]);
                    sc1v[j] = static_cast<std::int8_t>(blk[192 + g1]);
                }
            }
#pragma unroll
            for (int j = 0; j < kRowsPerWarp; ++j) {
                const int rr = warp * kRowsPerWarp + j;
                std::int8_t* dst = sw + rr * kRowStride;
                {
                    const std::uint32_t nib = (h0 >= 4) ? ((ql0v[j] >> 4) & 0x0F0F0F0Fu)
                                                        : (ql0v[j] & 0x0F0F0F0Fu);
                    const std::uint32_t hb = ((qh0v[j] >> sh0) & 0x03030303u) << 4;
                    std::uint32_t sgn = (nib | hb) ^ 0x20202020u;
                    sgn |= ((sgn & 0x20202020u) << 2) | ((sgn & 0x20202020u) << 1);
                    *reinterpret_cast<std::uint32_t*>(dst + c0 * 4) = sgn;
                }
                {
                    const std::uint32_t nib = (h1 >= 4) ? ((ql1v[j] >> 4) & 0x0F0F0F0Fu)
                                                        : (ql1v[j] & 0x0F0F0F0Fu);
                    const std::uint32_t hb = ((qh1v[j] >> sh1) & 0x03030303u) << 4;
                    std::uint32_t sgn = (nib | hb) ^ 0x20202020u;
                    sgn |= ((sgn & 0x20202020u) << 2) | ((sgn & 0x20202020u) << 1);
                    *reinterpret_cast<std::uint32_t*>(dst + c1 * 4) = sgn;
                }
                if (kk == 0) {
                    const int perm = ((rr & 15) << 2) | (rr >> 4);
                    sws[g0 * kRows + perm] = d0v[j] * float(sc0v[j]);
                    sws[g1 * kRows + perm] = d0v[j] * float(sc1v[j]);
                }
            }
        } else if constexpr (Type == kQ8_0) {
            const int bslot = lane >> 2;
            const int sub = lane & 3;
            const bool b_ok = bslot * 32 < rem;
            std::uint64_t qv[kRowsPerWarp];
            float d0v[kRowsPerWarp];
#pragma unroll
            for (int j = 0; j < kRowsPerWarp; ++j) {
                const int grow = row_base + warp * kRowsPerWarp + j;
                qv[j] = 0ull;
                d0v[j] = 0.0f;
                if (b_ok && grow < rows) {
                    const std::uint8_t* src = w + std::uint64_t(grow) * w_row_bytes +
                                              std::uint64_t((k0 >> 5) + bslot) * 34ull;
                    qv[j] = detail::load_bytes<std::uint64_t>(src + 2 + sub * 8);
                    if (sub == 0) d0v[j] = detail::half_at(src);
                }
            }
#pragma unroll
            for (int j = 0; j < kRowsPerWarp; ++j) {
                const int rr = warp * kRowsPerWarp + j;
                if (b_ok) {
                    *reinterpret_cast<std::uint64_t*>(sw + rr * kRowStride + bslot * 32 +
                                                      sub * 8) = qv[j];
                    if (sub == 0) {
                        const int perm = ((rr & 15) << 2) | (rr >> 4);
                        sws[bslot * kRows + perm] = d0v[j];
                    }
                }
            }
        } else {
            stage_i8_tiled64_extra<Type>(w, w_row_bytes, rows, row_base, warp, lane,
                                          kRowsPerWarp, k0, sw, sws, swm, iq_tab);
        }
        // Activation staging: 64 tokens x 16 chunks of 16 bytes, 4 chunks per thread.
        {
            uint4 xv[4];
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int c = tid + it * kThreads;
                const int tok = c >> 4;
                const int chunk = c & 15;
                const int gt = token_base + tok;
                if (gt < tokens && chunk * 16 < rem) {
                    xv[it] = *reinterpret_cast<const uint4*>(
                        reinterpret_cast<const std::uint8_t*>(xq) +
                        std::uint64_t(gt) * std::size_t(k) + k0 + chunk * 16);
                } else {
                    xv[it] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int c = tid + it * kThreads;
                const int tok = c >> 4;
                const int chunk = c & 15;
                *reinterpret_cast<uint4*>(sxp + tok * kRowStride + chunk * 16) = xv[it];
            }
            float sv[2];
            std::int32_t qv[2];
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * kThreads;
                const int tok = idx >> 3;
                const int s = idx & 7;
                const int gt = token_base + tok;
                const int gb = (k0 >> 5) + s;
                float sc = 0.0f;
                std::int32_t qsc = 0;
                if (gt < tokens && gb < blocks512) {
                    const std::size_t o = std::uint64_t(gt) * blocks512 + gb;
                    sc = sx[o];
                    if constexpr (A8HostSum<Type>::value) qsc = sumq[o];
                }
                sv[it] = sc;
                qv[it] = qsc;
            }
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * kThreads;
                const int tok = idx >> 3;
                const int s = idx & 7;
                const int tperm = ((tok & (kNT - 1)) << 2) | (tok / kNT);
                sxs[s * kToks + tperm] = sv[it];
                if constexpr (A8HostSum<Type>::value) ssum[s * kToks + tperm] = qv[it];
            }
        }
        __syncthreads();
        const int rbase = 4 * tr;
        const int tbase = 4 * tt;
        if constexpr (A8Group16<Type>::value) {
            for (int g16 = 0; g16 < 16; ++g16) {
                float wsv[4], xsv[4];
                *reinterpret_cast<float4*>(wsv) =
                    *reinterpret_cast<const float4*>(sws + g16 * kRows + rbase);
                *reinterpret_cast<float4*>(xsv) =
                    *reinterpret_cast<const float4*>(sxs + (g16 >> 1) * kToks + tbase);
                uint4 wv[4];
                uint4 xv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    wv[i] = *reinterpret_cast<const uint4*>(
                        sw + (tr + 16 * i) * kRowStride + g16 * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    xv[j] = *reinterpret_cast<const uint4*>(
                        sxp + (tt + kNT * j) * kRowStride + g16 * 16);
                int dot[4][4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) dot[i][j] = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int dp = 0;
                        dp = i8_sdot4(wv[i].x, xv[j].x, dp);
                        dp = i8_sdot4(wv[i].y, xv[j].y, dp);
                        dp = i8_sdot4(wv[i].z, xv[j].z, dp);
                        dp = i8_sdot4(wv[i].w, xv[j].w, dp);
                        dot[i][j] = dp;
                    }
                }
                if constexpr (A8HasMin<Type>::value) {
                    float wmv[4];
                    *reinterpret_cast<float4*>(wmv) =
                        *reinterpret_cast<const float4*>(swm + g16 * kRows + rbase);
                    int sqv[4];
                    if constexpr (Type == kQ2_K) {
                        // Q2_K has one min per 16 values; sum the staged int8 activation
                        // group directly (the 16-byte group is already in xv[j]).
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int hs = 0;
                            hs = i8_sdot4(xv[j].x, 0x01010101u, hs);
                            hs = i8_sdot4(xv[j].y, 0x01010101u, hs);
                            hs = i8_sdot4(xv[j].z, 0x01010101u, hs);
                            hs = i8_sdot4(xv[j].w, 0x01010101u, hs);
                            sqv[j] = hs;
                        }
                    } else {
                        *reinterpret_cast<int4*>(sqv) =
                            *reinterpret_cast<const int4*>(ssum + g16 * kToks + tbase);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sqf = float(sqv[j]);
                        const float xj = xsv[j];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float t =
                                fmaf(wsv[i], float(dot[i][j]), -(wmv[i] * sqf));
                            acc[i][j] = fmaf(xj, t, acc[i][j]);
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            acc[i][j] =
                                fmaf(wsv[i] * xsv[j], float(dot[i][j]), acc[i][j]);
                        }
                    }
                }
            }
        } else {
            for (int s = 0; s < 8; ++s) {
                if constexpr (Type == kQ8_0) {
                    if (s * 32 >= rem) break;
                }
                float wsv[4], xsv[4];
                *reinterpret_cast<float4*>(wsv) =
                    *reinterpret_cast<const float4*>(sws + s * kRows + rbase);
                *reinterpret_cast<float4*>(xsv) =
                    *reinterpret_cast<const float4*>(sxs + s * kToks + tbase);
                uint4 wv[4][2];
                uint4 xv[4][2];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const std::int8_t* p = sw + (tr + 16 * i) * kRowStride + s * 32;
                    wv[i][0] = *reinterpret_cast<const uint4*>(p);
                    wv[i][1] = *reinterpret_cast<const uint4*>(p + 16);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const std::int8_t* p = sxp + (tt + kNT * j) * kRowStride + s * 32;
                    xv[j][0] = *reinterpret_cast<const uint4*>(p);
                    xv[j][1] = *reinterpret_cast<const uint4*>(p + 16);
                }
                int dot[4][4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) dot[i][j] = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int dp = 0;
                        dp = i8_sdot4(wv[i][0].x, xv[j][0].x, dp);
                        dp = i8_sdot4(wv[i][0].y, xv[j][0].y, dp);
                        dp = i8_sdot4(wv[i][0].z, xv[j][0].z, dp);
                        dp = i8_sdot4(wv[i][0].w, xv[j][0].w, dp);
                        dp = i8_sdot4(wv[i][1].x, xv[j][1].x, dp);
                        dp = i8_sdot4(wv[i][1].y, xv[j][1].y, dp);
                        dp = i8_sdot4(wv[i][1].z, xv[j][1].z, dp);
                        dp = i8_sdot4(wv[i][1].w, xv[j][1].w, dp);
                        dot[i][j] = dp;
                    }
                }
                if constexpr (A8HasMin<Type>::value) {
                    float wmv[4];
                    int sqv[4];
                    *reinterpret_cast<float4*>(wmv) =
                        *reinterpret_cast<const float4*>(swm + s * kRows + rbase);
                    *reinterpret_cast<int4*>(sqv) =
                        *reinterpret_cast<const int4*>(ssum + s * kToks + tbase);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sqf = float(sqv[j]);
                        const float xj = xsv[j];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float t =
                                fmaf(wsv[i], float(dot[i][j]), -(wmv[i] * sqf));
                            acc[i][j] = fmaf(xj, t, acc[i][j]);
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            acc[i][j] =
                                fmaf(wsv[i] * xsv[j], float(dot[i][j]), acc[i][j]);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int grow = row_base + tr + 16 * i;
        if (grow >= rows) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gt = token_base + tt + kNT * j;
            if (gt >= tokens) continue;
            out[std::uint64_t(gt) * out_stride + grow] = acc[i][j];
        }
    }
}

bool matmul_i8_tiled_dense_f32(std::uint32_t type, const void* w_dev, int rows, int k,
                               const std::int8_t* xq, const float* sx,
                               const std::int32_t* sumq, int tokens, int out_stride,
                               float* out, hipStream_t stream) {
    if (rows <= 0 || k <= 0 || tokens <= 0 || xq == nullptr) return false;
    if ((k & 31) != 0) return false;
    // Small token batches (decode / speculative verify) use the compact multi-row dot4
    // kernel instead of the 64/128-token tiled A8 kernel.
    if (tokens <= 8) return false;
    const auto* w = static_cast<const std::uint8_t*>(w_dev);
    const bool prefer_tile32 = (type == kQ8_0 && tokens > 0 && tokens <= 32);
    // Every stored quant type supported by matmul_i8_tiled64_kernel uses the 128- or 64-token
    // A8 tile when K is a multiple of 256 (K-block staging is 256 wide). Q8_0 keeps its
    // original 32-aligned K handling and 32-token tiled32 preference.
    const bool tile64_type =
        (type == kQ8_0 && !prefer_tile32) ||
        ((k & 255) == 0 &&
         (type == kQ4_0 || type == kQ4_1 || type == kQ5_0 || type == kQ5_1 ||
          type == kIQ4_NL || type == kMXFP4 ||
          type == kQ2_K || type == kQ3_K || type == kQ4_K || type == kQ5_K ||
          type == kQ6_K ||
          type == kIQ2_XXS || type == kIQ2_XS || type == kIQ3_XXS || type == kIQ3_S ||
          type == kIQ2_S || type == kIQ4_XS || type == kIQ1_S || type == kIQ1_M ||
          type == kTQ1_0 || type == kTQ2_0 || type == kQ2_0 || type == kPQ2_0 ||
          type == kPTQ1_0 || type == kNVFP4 || type == kIQ2_XXS_128 ||
          type == kIQ2_XS_128 ||
          type == kQ4_0_ROCMFP4 || type == kQ4_0_ROCMFP4_FAST ||
          type == kQ4_0_ROCMI4 || type == kQ6_0_ROCMFPX ||
          type == kQ8_0_ROCMFPX || type == kQ3_0_ROCMFPX ||
          type == kQ2_0_ROCMFPX));
    // Q8_0 tiled32/tiled64 are parity-verified against the NT4 dense-i8 route
    // (tests/ops/test_q8_tiled.cpp, tails and non-256 K included).
    // Set ROCMINFER_RDNA2_Q8_TILED=0 to force the dense-i8 fallback.
    const char* q8_tiled = std::getenv("ROCMINFER_RDNA2_Q8_TILED");
    if (type == kQ8_0 && q8_tiled != nullptr && std::strcmp(q8_tiled, "0") == 0) {
        return false;
    }
    if (tile64_type && std::getenv("NINFER_RDNA2_NO_TILE64") == nullptr) {
        auto launch64 = [&](auto type_tag) {
            constexpr std::uint32_t Type = decltype(type_tag)::value;
            const int g64 = (tokens + 63) / 64;
            // Every type handled by matmul_i8_tiled64_kernel (Q4_K/Q5_K/Q6_K/Q8_0) supports
            // the 128-token template; use it whenever token groups pair up evenly.
            const bool use128 = (g64 & 1) == 0;
            const unsigned gx = static_cast<unsigned>(use128 ? g64 / 2 : g64);
            const unsigned gy = static_cast<unsigned>((rows + 63) / 64);
            const std::uint64_t wbytes =
                std::uint64_t(rows) * grouped_row_bytes<Type>(k) * gx;
            const std::uint64_t out_bytes =
                std::uint64_t(tokens) * std::uint64_t(rows) * 4ull;
            const unsigned threads = use128 ? 512u : 256u;
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "matmul_i8_tiled64_kernel", gx, gy, 1, threads, 1, 1, 0, wbytes, out_bytes);
            if (use128) {
                matmul_i8_tiled64_kernel<Type, 128><<<dim3(gx, gy, 1), 512, 0, stream>>>(
                    w, rows, k, xq, sx, sumq, tokens, out_stride, out, ts.slot, ts.block_end);
            } else {
                matmul_i8_tiled64_kernel<Type, 64><<<dim3(gx, gy, 1), 256, 0, stream>>>(
                    w, rows, k, xq, sx, sumq, tokens, out_stride, out, ts.slot, ts.block_end);
            }
            ::rocminfer::detail::trace_end_kernel();
            ROCMINFER_HIP_CHECK(hipGetLastError());
            return true;
        };
        if (type == kQ4_0) return launch64(std::integral_constant<std::uint32_t, kQ4_0>{});
        if (type == kQ4_1) return launch64(std::integral_constant<std::uint32_t, kQ4_1>{});
        if (type == kQ5_0) return launch64(std::integral_constant<std::uint32_t, kQ5_0>{});
        if (type == kQ5_1) return launch64(std::integral_constant<std::uint32_t, kQ5_1>{});
        if (type == kQ8_0) return launch64(std::integral_constant<std::uint32_t, kQ8_0>{});
        if (type == kIQ4_NL) return launch64(std::integral_constant<std::uint32_t, kIQ4_NL>{});
        if (type == kMXFP4) return launch64(std::integral_constant<std::uint32_t, kMXFP4>{});
        if (type == kQ2_K) return launch64(std::integral_constant<std::uint32_t, kQ2_K>{});
        if (type == kQ3_K) return launch64(std::integral_constant<std::uint32_t, kQ3_K>{});
        if (type == kQ4_K) return launch64(std::integral_constant<std::uint32_t, kQ4_K>{});
        if (type == kQ5_K) return launch64(std::integral_constant<std::uint32_t, kQ5_K>{});
        if (type == kQ6_K) return launch64(std::integral_constant<std::uint32_t, kQ6_K>{});
        if (type == kIQ2_XXS)
            return launch64(std::integral_constant<std::uint32_t, kIQ2_XXS>{});
        if (type == kIQ2_XS) return launch64(std::integral_constant<std::uint32_t, kIQ2_XS>{});
        if (type == kIQ3_XXS)
            return launch64(std::integral_constant<std::uint32_t, kIQ3_XXS>{});
        if (type == kIQ3_S) return launch64(std::integral_constant<std::uint32_t, kIQ3_S>{});
        if (type == kIQ2_S) return launch64(std::integral_constant<std::uint32_t, kIQ2_S>{});
        if (type == kIQ4_XS) return launch64(std::integral_constant<std::uint32_t, kIQ4_XS>{});
        if (type == kIQ1_S) return launch64(std::integral_constant<std::uint32_t, kIQ1_S>{});
        if (type == kIQ1_M) return launch64(std::integral_constant<std::uint32_t, kIQ1_M>{});
        if (type == kTQ1_0) return launch64(std::integral_constant<std::uint32_t, kTQ1_0>{});
        if (type == kTQ2_0) return launch64(std::integral_constant<std::uint32_t, kTQ2_0>{});
        if (type == kQ2_0) return launch64(std::integral_constant<std::uint32_t, kQ2_0>{});
        if (type == kPQ2_0) return launch64(std::integral_constant<std::uint32_t, kPQ2_0>{});
        if (type == kPTQ1_0) return launch64(std::integral_constant<std::uint32_t, kPTQ1_0>{});
        if (type == kNVFP4) return launch64(std::integral_constant<std::uint32_t, kNVFP4>{});
        if (type == kIQ2_XXS_128)
            return launch64(std::integral_constant<std::uint32_t, kIQ2_XXS_128>{});
        if (type == kIQ2_XS_128)
            return launch64(std::integral_constant<std::uint32_t, kIQ2_XS_128>{});
        if (type == kQ4_0_ROCMFP4)
            return launch64(std::integral_constant<std::uint32_t, kQ4_0_ROCMFP4>{});
        if (type == kQ4_0_ROCMFP4_FAST)
            return launch64(std::integral_constant<std::uint32_t, kQ4_0_ROCMFP4_FAST>{});
        if (type == kQ4_0_ROCMI4)
            return launch64(std::integral_constant<std::uint32_t, kQ4_0_ROCMI4>{});
        if (type == kQ6_0_ROCMFPX)
            return launch64(std::integral_constant<std::uint32_t, kQ6_0_ROCMFPX>{});
        if (type == kQ8_0_ROCMFPX)
            return launch64(std::integral_constant<std::uint32_t, kQ8_0_ROCMFPX>{});
        if (type == kQ3_0_ROCMFPX)
            return launch64(std::integral_constant<std::uint32_t, kQ3_0_ROCMFPX>{});
        if (type == kQ2_0_ROCMFPX)
            return launch64(std::integral_constant<std::uint32_t, kQ2_0_ROCMFPX>{});
        return false;
    }
    const bool use_tile32 = prefer_tile32 || std::getenv("NINFER_RDNA2_TILE32") != nullptr;
    const unsigned gx = static_cast<unsigned>((tokens + 31) / 32);
    const unsigned gy = static_cast<unsigned>((rows + (use_tile32 ? 31 : 63)) /
                                              (use_tile32 ? 32 : 64));
    auto launch = [&](auto type_tag) {
        constexpr std::uint32_t Type = decltype(type_tag)::value;
        if constexpr (Type != kQ8_0) {
            if ((k & 255) != 0) return false;
        }
        const std::uint64_t wbytes =
            std::uint64_t(rows) *
            (Type == kQ8_0 ? std::uint64_t(k >> 5) * 34ull
                           : std::uint64_t(k >> 8) *
                                 (Type == kQ6_K ? 210ull : (Type == kQ4_K ? 144ull : 176ull))) *
            gx;
        const std::uint64_t out_bytes = std::uint64_t(tokens) * std::uint64_t(rows) * 4ull;
        if constexpr (Type == kQ4_K) {
            // Q4_K uses the 64x32 tiled kernel (32x32 is not instantiated for it).
            const unsigned gy64 = static_cast<unsigned>((rows + 63) / 64);
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "matmul_i8_tiled_kernel", gx, gy64, 1, 256, 1, 1, 0, wbytes, out_bytes);
            matmul_i8_tiled_kernel<Type><<<dim3(gx, gy64, 1), 256, 0, stream>>>(
                w, rows, k, xq, sx, sumq, tokens, out_stride, out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        } else if (use_tile32) {
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "matmul_i8_tiled32_kernel", gx, gy, 1, 256, 1, 1, 0, wbytes, out_bytes);
            matmul_i8_tiled32_kernel<Type><<<dim3(gx, gy, 1), 256, 0, stream>>>(
                w, rows, k, xq, sx, sumq, tokens, out_stride, out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        } else {
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "matmul_i8_tiled_kernel", gx, gy, 1, 256, 1, 1, 0, wbytes, out_bytes);
            matmul_i8_tiled_kernel<Type><<<dim3(gx, gy, 1), 256, 0, stream>>>(
                w, rows, k, xq, sx, sumq, tokens, out_stride, out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        }
        ROCMINFER_HIP_CHECK(hipGetLastError());
        return true;
    };
    switch (type) {
    case kQ4_K: return launch(std::integral_constant<std::uint32_t, kQ4_K>{});
    case kQ5_K: return launch(std::integral_constant<std::uint32_t, kQ5_K>{});
    case kQ6_K: return launch(std::integral_constant<std::uint32_t, kQ6_K>{});
    case kQ8_0: return launch(std::integral_constant<std::uint32_t, kQ8_0>{});
    default: return false;
    }
}

template <std::uint32_t Type, int NT, int NROW>
void launch_matmul_dense_i8_one(const std::uint8_t* w, int rows, int k,
                                const std::int8_t* xq0, const std::int8_t* xq1,
                                const float* sx0, const float* sx1,
                                const std::int32_t* sumq0, const std::int32_t* sumq1,
                                int tokens, int out_stride, float* out, hipStream_t stream) {
    const unsigned tx = static_cast<unsigned>((tokens + NT - 1) / NT);
    const unsigned ry = static_cast<unsigned>((rows + 8 * NROW - 1) / (8 * NROW));
    const std::uint64_t row_bytes =
        std::uint64_t(k / (IsBlock32<Type>::value ? 32 : 256)) * BlockBytes<Type>::value;
    const std::uint64_t wbytes = std::uint64_t(rows) * row_bytes * std::uint64_t(tx);
    const std::uint64_t out_bytes = std::uint64_t(tokens) * std::uint64_t(rows) * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "matmul_dense_i8_kernel", tx, ry, 1, 256, 1, 1, 0, wbytes, out_bytes);
    if (xq1) {
        matmul_dense_i8_kernel<Type, NT, NROW, true><<<dim3(tx, ry, 1), 256, 0, stream>>>(
            w, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, tokens, out_stride, out, ts.slot,
            ts.block_end);
    } else {
        matmul_dense_i8_kernel<Type, NT, NROW, false><<<dim3(tx, ry, 1), 256, 0, stream>>>(
            w, rows, k, xq0, nullptr, sx0, nullptr, sumq0, nullptr, tokens, out_stride, out,
            ts.slot, ts.block_end);
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

bool matmul_i8_dense_f32(std::uint32_t type, const void* w_dev, int rows, int k,
                         const std::int8_t* xq0, const std::int8_t* xq1, const float* sx0,
                         const float* sx1, const std::int32_t* sumq0,
                         const std::int32_t* sumq1, int tokens, int out_stride, float* out,
                         hipStream_t stream) {
    if (rows <= 0 || k <= 0 || tokens <= 0 || (k & 31) != 0) return false;

    // Explicit Q8_0 MMQ override: route to the MMQ kernel implementation.
    if (type == kQ8_0 && xq1 == nullptr) {
        const char* mmq = std::getenv("ROCMINFER_RDNA2_Q8_MMQ");
        if (mmq != nullptr && std::strcmp(mmq, "1") == 0) {
            matmul_q8_0_i8_f32(w_dev, rows, k, xq0, sx0, tokens, out_stride, out, stream);
            return true;
        }
    }

    if (xq1 == nullptr &&
        matmul_i8_tiled_dense_f32(type, w_dev, rows, k, xq0, sx0, sumq0, tokens, out_stride,
                                  out, stream))
        return true;
    const auto* w = static_cast<const std::uint8_t*>(w_dev);
    auto run = [&](auto type_tag) {
        constexpr std::uint32_t Type = decltype(type_tag)::value;
        if constexpr (IsBlock256<Type>::value) {
            if ((k & 255) != 0) return false;
        }
        launch_matmul_dense_i8_one<Type, 4, 4>(w, rows, k, xq0, xq1, sx0, sx1, sumq0,
                                               sumq1, tokens, out_stride, out, stream);
        return true;
    };
    switch (type) {
    case kQ8_0: return run(std::integral_constant<std::uint32_t, kQ8_0>{});
    case kQ4_K: return run(std::integral_constant<std::uint32_t, kQ4_K>{});
    case kQ5_K: return run(std::integral_constant<std::uint32_t, kQ5_K>{});
    case kQ6_K: return run(std::integral_constant<std::uint32_t, kQ6_K>{});
    case kIQ2_XXS: return run(std::integral_constant<std::uint32_t, kIQ2_XXS>{});
    case kIQ2_XS: return run(std::integral_constant<std::uint32_t, kIQ2_XS>{});
    case kIQ3_XXS: return run(std::integral_constant<std::uint32_t, kIQ3_XXS>{});
    case kIQ3_S: return run(std::integral_constant<std::uint32_t, kIQ3_S>{});
    case kIQ2_S: return run(std::integral_constant<std::uint32_t, kIQ2_S>{});
    case kIQ4_XS: return run(std::integral_constant<std::uint32_t, kIQ4_XS>{});
    case kIQ4_NL: return run(std::integral_constant<std::uint32_t, kIQ4_NL>{});
    default: return false;
    }
}

bool ggml_i8_type_supported(std::uint32_t type) {
    return type == kQ8_0 || type == kQ4_K || type == kQ5_K || type == kQ6_K ||
           type == kQ4_0 || type == kQ4_1 || type == kQ5_0 || type == kQ5_1 ||
           type == kQ2_K || type == kQ3_K ||
           type == kIQ2_XXS || type == kIQ2_XS || type == kIQ3_XXS || type == kIQ3_S ||
           type == kIQ2_S || type == kIQ4_XS || type == kIQ1_S || type == kIQ1_M ||
           type == kIQ4_NL || type == kTQ1_0 || type == kTQ2_0 || type == kQ2_0 ||
           type == kPQ2_0 || type == kPTQ1_0 || type == kMXFP4 || type == kNVFP4 ||
           type == kIQ2_XXS_128 || type == kIQ2_XS_128 || type == kQ4_K_NATIVE ||
           type == kQ4_0_ROCMFP4 || type == kQ4_0_ROCMFP4_FAST || type == kQ4_0_ROCMI4 ||
           type == kQ6_0_ROCMFPX || type == kQ8_0_ROCMFPX || type == kQ3_0_ROCMFPX ||
           type == kQ2_0_ROCMFPX;
}

template <std::uint32_t Type, bool GeGLU = false, int RPW = 2>
void launch_grouped_gate_up_i8(const std::uint8_t* const* wg, const std::uint8_t* const* wu,
                               const int* counts, const int* offsets, int n_experts,
                               int rows, int k, const std::int8_t* xq, const float* sx,
                               const std::int32_t* sumq, int x_tokens, int max_count,
                               const int* x_row_ids, int out_stride, float* out,
                               hipStream_t stream, const std::int8_t* xq2 = nullptr,
                               const float* sx2 = nullptr,
                               const std::int32_t* sumq2 = nullptr) {
    const unsigned gx = static_cast<unsigned>((rows + 8 * RPW - 1) / (8 * RPW));
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const std::uint64_t wbytes =
        std::uint64_t(2) * std::uint64_t(n_experts) * std::uint64_t(rows) *
        grouped_row_bytes<Type>(k);
    auto launch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        const char* kname = GeGLU ? "grouped_moe_gate_up_geglu_i8_kernel"
                                  : "grouped_moe_gate_up_silu_i8_kernel";
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            kname, gx, gy, 1, 256, 1, 1, 0, wbytes + std::uint64_t(x_tokens) * k,
            std::uint64_t(x_tokens) * rows * 4ull);
        if (xq2) {
            grouped_gate_up_silu_i8_kernel<Type, NT, true, GeGLU, RPW>
                <<<dim3(gx, gy, 1), 256, 0, stream>>>(
                    wg, wu, counts, offsets, n_experts, rows, k, xq, sx, sumq, xq2, sx2,
                    sumq2, x_tokens, x_row_ids, out_stride, out, ts.slot, ts.block_end);
        } else {
            grouped_gate_up_silu_i8_kernel<Type, NT, false, GeGLU, RPW>
                <<<dim3(gx, gy, 1), 256, 0, stream>>>(
                    wg, wu, counts, offsets, n_experts, rows, k, xq, sx, sumq, nullptr,
                    nullptr, nullptr, x_tokens, x_row_ids, out_stride, out, ts.slot,
                    ts.block_end);
        }
        ::rocminfer::detail::trace_end_kernel();
    };
    if (max_count <= 1)
        launch(std::integral_constant<int, 1>{});
    else if (max_count <= 2)
        launch(std::integral_constant<int, 2>{});
    else if (max_count <= 4)
        launch(std::integral_constant<int, 4>{});
    else
        launch(std::integral_constant<int, 8>{});
}

template <std::uint32_t Type>
void launch_grouped_down_i8(const std::uint8_t* const* w, const int* counts,
                            const int* offsets, int n_experts, int rows, int k,
                            const std::int8_t* xq, const float* sx, const std::int32_t* sumq,
                            int max_count, float* out, int out_stride, hipStream_t stream,
                            const std::int8_t* xq2 = nullptr, const float* sx2 = nullptr,
                            const std::int32_t* sumq2 = nullptr) {
    const unsigned gx = static_cast<unsigned>((rows + 31) / 32);
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const std::uint64_t wbytes =
        std::uint64_t(n_experts) * std::uint64_t(rows) * grouped_row_bytes<Type>(k);
    auto launch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "grouped_moe_down_i8_kernel", gx, gy, 1, 256, 1, 1, 0, wbytes,
            std::uint64_t(max_count) * rows * 4ull);
        if (xq2) {
            grouped_down_i8_kernel<Type, NT, true><<<dim3(gx, gy, 1), 256, 0, stream>>>(
                w, counts, offsets, n_experts, rows, k, xq, sx, sumq, xq2, sx2, sumq2, out,
                out_stride, ts.slot, ts.block_end);
        } else {
            grouped_down_i8_kernel<Type, NT, false><<<dim3(gx, gy, 1), 256, 0, stream>>>(
                w, counts, offsets, n_experts, rows, k, xq, sx, sumq, nullptr, nullptr,
                nullptr, out, out_stride, ts.slot, ts.block_end);
        }
        ::rocminfer::detail::trace_end_kernel();
    };
    if (max_count <= 1)
        launch(std::integral_constant<int, 1>{});
    else if (max_count <= 2)
        launch(std::integral_constant<int, 2>{});
    else if (max_count <= 4)
        launch(std::integral_constant<int, 4>{});
    else
        launch(std::integral_constant<int, 8>{});
}

template <std::uint32_t Type, int NT, bool GeGLU, bool LoopTiles = false>
void launch_grouped_gate_up_tiled_i8(
    const std::uint8_t* const* wg, const std::uint8_t* const* wu, const int* counts,
    const int* slot_offsets, int n_experts, int rows, int k, const std::int8_t* xq,
    const float* sx, int x_tokens, int max_count, const int* x_row_ids, int out_stride,
    float* out, hipStream_t stream) {
    const unsigned gx = static_cast<unsigned>((rows + 15) / 16);
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const unsigned gz = static_cast<unsigned>((max_count + NT - 1) / NT);
    const std::uint64_t wbytes =
        std::uint64_t(2) * std::uint64_t(n_experts) * std::uint64_t(rows) *
        std::uint64_t(k / 256) * (Type == kIQ3_XXS ? 98ull : 74ull) *
        std::uint64_t(gz);
    const std::uint64_t out_bytes = std::uint64_t(max_count) * std::uint64_t(rows) * 4ull;
    const char* kname = GeGLU ? "grouped_moe_gate_up_geglu_i8_tiled_kernel"
                              : "grouped_moe_gate_up_silu_i8_tiled_kernel";
    constexpr std::size_t kStaticSmem =
        std::size_t(2 * 16 * 272) + std::size_t(2 * 16 * 17) * sizeof(float) +
        std::size_t(NT * 272) + std::size_t(NT * 9) * sizeof(float) +
        std::size_t(Type == kIQ2_XS ? 512 : 1) * sizeof(std::uint64_t) +
        std::size_t(Type == kIQ3_XXS ? 256 : 1) * sizeof(std::uint32_t) +
        std::size_t(Type == kIQ3_XXS ? 128 : 1) * sizeof(std::uint8_t) +
        std::size_t(NT) * sizeof(int);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        kname, gx, gy, gz, 256, 1, 1, static_cast<unsigned>(kStaticSmem), wbytes, out_bytes);
    grouped_gate_up_geglu_i8_tiled_kernel<Type, NT, LoopTiles, GeGLU>
        <<<dim3(gx, gy, gz), 256, 0, stream>>>(
            wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, x_tokens, x_row_ids,
            out_stride, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <std::uint32_t Type, int NT, bool LoopTiles = false>
void launch_grouped_gate_up_geglu_tiled_i8(
    const std::uint8_t* const* wg, const std::uint8_t* const* wu, const int* counts,
    const int* slot_offsets, int n_experts, int rows, int k, const std::int8_t* xq,
    const float* sx, int x_tokens, int max_count, const int* x_row_ids, int out_stride,
    float* out, hipStream_t stream) {
    launch_grouped_gate_up_tiled_i8<Type, NT, true, LoopTiles>(
        wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, x_tokens, max_count,
        x_row_ids, out_stride, out, stream);
}

template <std::uint32_t Type, int NT, bool LoopTiles = false>
void launch_grouped_down_tiled_i8(const std::uint8_t* const* w, const int* counts,
                                  const int* slot_offsets, int n_experts, int rows, int k,
                                  const std::int8_t* xq, const float* sx, int max_count,
                                  float* out, int out_stride, hipStream_t stream) {
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const unsigned gz = static_cast<unsigned>((max_count + NT - 1) / NT);
    const std::uint64_t wbytes =
        std::uint64_t(n_experts) * std::uint64_t(rows) * std::uint64_t(k / 32) * 18ull *
        std::uint64_t(gz);
    const std::uint64_t out_bytes = std::uint64_t(max_count) * std::uint64_t(rows) * 4ull;
    constexpr std::size_t kStaticSmem =
        std::size_t(64 * 272) + std::size_t(NT * 272) +
        std::size_t(64 * 9) * sizeof(float) + std::size_t(NT * 9) * sizeof(float);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "grouped_moe_down_i8_tiled_kernel", gx, gy, gz, 256, 1, 1,
        static_cast<unsigned>(kStaticSmem), wbytes, out_bytes);
    grouped_down_i8_tiled_kernel<Type, NT, LoopTiles><<<dim3(gx, gy, gz), 256, 0, stream>>>(
        w, counts, slot_offsets, n_experts, rows, k, xq, sx, max_count, out, out_stride,
        ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

bool grouped_moe_gate_up_silu_i8_f32(std::uint32_t type, const void* const* gate_ptrs,
                                     const void* const* up_ptrs, const int* counts,
                                     const int* slot_offsets, int n_experts, int rows, int k,
                                     const std::int8_t* xq, const float* sx,
                                     const std::int32_t* sumq, int x_tokens, int max_count,
                                     const int* x_row_ids, int out_stride, float* out,
                                     hipStream_t stream) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || x_tokens <= 0 || max_count <= 0 ||
        (k & 31) != 0)
        return false;
    const auto* wg = reinterpret_cast<const std::uint8_t* const*>(gate_ptrs);
    const auto* wu = reinterpret_cast<const std::uint8_t* const*>(up_ptrs);
    if ((type == kIQ2_XS || type == kIQ3_XXS) && (k & 255) == 0 && max_count > 8 &&
        std::getenv("NINFER_RDNA2_NO_TILED_MOE") == nullptr) {
        const char* nt_env = std::getenv("NINFER_RDNA2_MOE_NT");
        const int nt = nt_env ? std::atoi(nt_env)
                              : (max_count <= 16 ? 16 : (max_count <= 32 ? 32 : 48));
        auto go = [&](auto type_tag) {
            constexpr std::uint32_t Type = decltype(type_tag)::value;
            auto dispatch_nt = [&](auto nt_tag) {
                constexpr int N = decltype(nt_tag)::value;
                // LoopTiles=true: a fixed grid (gz from max_count=48) must still cover every
                // route tile when an expert receives more than NT routes. With LoopTiles=false
                // the kernel stopped after its first tile and silently dropped routes > 48
                // (FULL_CODE_REVIEW C3 / O-05). Template order is
                // <Type, NT, GeGLU, LoopTiles>.
                launch_grouped_gate_up_tiled_i8<Type, N, false, true>(
                    wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, x_tokens,
                    max_count, x_row_ids, out_stride, out, stream);
            };
            if (nt <= 16) dispatch_nt(std::integral_constant<int, 16>{});
            else if (nt <= 32) dispatch_nt(std::integral_constant<int, 32>{});
            else if (nt <= 48) dispatch_nt(std::integral_constant<int, 48>{});
            else dispatch_nt(std::integral_constant<int, 64>{});
        };
        if (type == kIQ3_XXS) go(std::integral_constant<std::uint32_t, kIQ3_XXS>{});
        else go(std::integral_constant<std::uint32_t, kIQ2_XS>{});
        return true;
    }
    switch (type) {
    case kQ8_0: launch_grouped_gate_up_i8<kQ8_0>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ4_K: launch_grouped_gate_up_i8<kQ4_K>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ4_K_NATIVE: launch_grouped_gate_up_i8<kQ4_K_NATIVE>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ5_K: launch_grouped_gate_up_i8<kQ5_K>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ6_K: launch_grouped_gate_up_i8<kQ6_K>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ2_XXS: launch_grouped_gate_up_i8<kIQ2_XXS>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ2_XS: launch_grouped_gate_up_i8<kIQ2_XS>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ3_XXS: launch_grouped_gate_up_i8<kIQ3_XXS>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ4_NL: launch_grouped_gate_up_i8<kIQ4_NL>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    default: return false;
    }
}

bool grouped_moe_gate_up_geglu_i8_f32(std::uint32_t type, const void* const* gate_ptrs,
                                      const void* const* up_ptrs, const int* counts,
                                      const int* slot_offsets, int n_experts, int rows, int k,
                                      const std::int8_t* xq, const float* sx,
                                      const std::int32_t* sumq, int x_tokens, int max_count,
                                      const int* x_row_ids, int out_stride, float* out,
                                      hipStream_t stream, bool loop_tiles) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || x_tokens <= 0 || max_count <= 0 ||
        (k & 31) != 0)
        return false;
    const auto* wg = reinterpret_cast<const std::uint8_t* const*>(gate_ptrs);
    const auto* wu = reinterpret_cast<const std::uint8_t* const*>(up_ptrs);
    if ((type == kIQ2_XS || type == kIQ3_XXS) && (k & 255) == 0 && max_count > 8 &&
        std::getenv("NINFER_RDNA2_NO_TILED_MOE") == nullptr) {
        const char* nt_env = std::getenv("NINFER_RDNA2_MOE_NT");
        const int nt = nt_env ? std::atoi(nt_env)
                              : (max_count <= 16 ? 16 : (max_count <= 32 ? 32 : 48));
        auto dispatch = [&](auto type_tag) {
            constexpr std::uint32_t Type = decltype(type_tag)::value;
            auto go = [&](auto nt_tag) {
                constexpr int NT = decltype(nt_tag)::value;
                if (loop_tiles)
                    launch_grouped_gate_up_geglu_tiled_i8<Type, NT, true>(
                        wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, x_tokens,
                        max_count, x_row_ids, out_stride, out, stream);
                else
                    launch_grouped_gate_up_geglu_tiled_i8<Type, NT, false>(
                        wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, x_tokens,
                        max_count, x_row_ids, out_stride, out, stream);
            };
            if (nt <= 16) go(std::integral_constant<int, 16>{});
            else if (nt <= 32) go(std::integral_constant<int, 32>{});
            else if (nt <= 48) go(std::integral_constant<int, 48>{});
            else go(std::integral_constant<int, 64>{});
        };
        if (type == kIQ3_XXS)
            dispatch(std::integral_constant<std::uint32_t, kIQ3_XXS>{});
        else
            dispatch(std::integral_constant<std::uint32_t, kIQ2_XS>{});
        return true;
    }
    switch (type) {
    case kQ8_0: launch_grouped_gate_up_i8<kQ8_0, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ4_K: launch_grouped_gate_up_i8<kQ4_K, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ5_K: launch_grouped_gate_up_i8<kQ5_K, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ6_K: launch_grouped_gate_up_i8<kQ6_K, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ2_XXS: launch_grouped_gate_up_i8<kIQ2_XXS, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ2_XS: launch_grouped_gate_up_i8<kIQ2_XS, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ3_XXS: launch_grouped_gate_up_i8<kIQ3_XXS, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ4_NL: launch_grouped_gate_up_i8<kIQ4_NL, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    default: return false;
    }
}

bool grouped_moe_down_i8_f32(std::uint32_t type, const void* const* w_ptrs, const int* counts,
                             const int* slot_offsets, int n_experts, int rows, int k,
                             const std::int8_t* xq, const float* sx, const std::int32_t* sumq,
                             int max_count, float* out, int out_stride, hipStream_t stream,
                             bool loop_tiles) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || max_count <= 0 || (k & 31) != 0)
        return false;
    const auto* w = reinterpret_cast<const std::uint8_t* const*>(w_ptrs);
    if (type == kIQ4_NL && max_count > 8 &&
        std::getenv("NINFER_RDNA2_NO_TILED_MOE") == nullptr) {
        const char* nt_env = std::getenv("NINFER_RDNA2_MOE_NT");
        const int nt = nt_env ? std::atoi(nt_env)
                              : (max_count <= 16 ? 16 : (max_count <= 32 ? 32 : 48));
        auto go = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            if (loop_tiles)
                launch_grouped_down_tiled_i8<kIQ4_NL, NT, true>(
                    w, counts, slot_offsets, n_experts, rows, k, xq, sx, max_count, out,
                    out_stride, stream);
            else
                launch_grouped_down_tiled_i8<kIQ4_NL, NT, false>(
                    w, counts, slot_offsets, n_experts, rows, k, xq, sx, max_count, out,
                    out_stride, stream);
        };
        if (nt <= 16) go(std::integral_constant<int, 16>{});
        else if (nt <= 32) go(std::integral_constant<int, 32>{});
        else if (nt <= 48) go(std::integral_constant<int, 48>{});
        else go(std::integral_constant<int, 64>{});
        return true;
    }
    switch (type) {
    case kQ8_0: launch_grouped_down_i8<kQ8_0>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kQ4_K: launch_grouped_down_i8<kQ4_K>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kQ4_K_NATIVE: launch_grouped_down_i8<kQ4_K_NATIVE>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kQ5_K: launch_grouped_down_i8<kQ5_K>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kQ6_K: launch_grouped_down_i8<kQ6_K>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kIQ2_XXS: launch_grouped_down_i8<kIQ2_XXS>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kIQ2_XS: launch_grouped_down_i8<kIQ2_XS>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kIQ3_XXS: launch_grouped_down_i8<kIQ3_XXS>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kIQ4_NL: launch_grouped_down_i8<kIQ4_NL>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    default: return false;
    }
}

bool grouped_moe_gate_up_silu_i8_x2_f32(
    std::uint32_t type, const void* const* gate_ptrs, const void* const* up_ptrs,
    const int* counts, const int* slot_offsets, int n_experts, int rows, int k,
    const std::int8_t* xq0, const std::int8_t* xq1, const float* sx0, const float* sx1,
    const std::int32_t* sumq0, const std::int32_t* sumq1, int x_tokens, int max_count,
    const int* x_row_ids, int out_stride, float* out, hipStream_t stream) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || x_tokens <= 0 || max_count <= 0 ||
        (k & 31) != 0)
        return false;
    const auto* wg = reinterpret_cast<const std::uint8_t* const*>(gate_ptrs);
    const auto* wu = reinterpret_cast<const std::uint8_t* const*>(up_ptrs);
    switch (type) {
    case kQ8_0: launch_grouped_gate_up_i8<kQ8_0>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kQ4_K: launch_grouped_gate_up_i8<kQ4_K>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kQ5_K: launch_grouped_gate_up_i8<kQ5_K>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kQ6_K: launch_grouped_gate_up_i8<kQ6_K>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ2_XXS: launch_grouped_gate_up_i8<kIQ2_XXS>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ2_XS: launch_grouped_gate_up_i8<kIQ2_XS>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ3_XXS: launch_grouped_gate_up_i8<kIQ3_XXS>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ4_NL: launch_grouped_gate_up_i8<kIQ4_NL>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    default: return false;
    }
}

bool grouped_moe_gate_up_geglu_i8_x2_f32(
    std::uint32_t type, const void* const* gate_ptrs, const void* const* up_ptrs,
    const int* counts, const int* slot_offsets, int n_experts, int rows, int k,
    const std::int8_t* xq0, const std::int8_t* xq1, const float* sx0, const float* sx1,
    const std::int32_t* sumq0, const std::int32_t* sumq1, int x_tokens, int max_count,
    const int* x_row_ids, int out_stride, float* out, hipStream_t stream) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || x_tokens <= 0 || max_count <= 0 ||
        (k & 31) != 0)
        return false;
    const auto* wg = reinterpret_cast<const std::uint8_t* const*>(gate_ptrs);
    const auto* wu = reinterpret_cast<const std::uint8_t* const*>(up_ptrs);
    switch (type) {
    case kQ8_0: launch_grouped_gate_up_i8<kQ8_0, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kQ4_K: launch_grouped_gate_up_i8<kQ4_K, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kQ5_K: launch_grouped_gate_up_i8<kQ5_K, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kQ6_K: launch_grouped_gate_up_i8<kQ6_K, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ2_XXS: launch_grouped_gate_up_i8<kIQ2_XXS, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ2_XS: launch_grouped_gate_up_i8<kIQ2_XS, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ3_XXS: launch_grouped_gate_up_i8<kIQ3_XXS, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    case kIQ4_NL: launch_grouped_gate_up_i8<kIQ4_NL, true>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, x_tokens, max_count, x_row_ids, out_stride, out, stream, xq1, sx1, sumq1); return true;
    default: return false;
    }
}

bool grouped_moe_down_i8_x2_f32(
    std::uint32_t type, const void* const* w_ptrs, const int* counts, const int* slot_offsets,
    int n_experts, int rows, int k, const std::int8_t* xq0, const std::int8_t* xq1,
    const float* sx0, const float* sx1, const std::int32_t* sumq0,
    const std::int32_t* sumq1, int max_count, float* out, int out_stride,
    hipStream_t stream) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || max_count <= 0 || (k & 31) != 0)
        return false;
    const auto* w = reinterpret_cast<const std::uint8_t* const*>(w_ptrs);
    switch (type) {
    case kQ8_0: launch_grouped_down_i8<kQ8_0>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kQ4_K: launch_grouped_down_i8<kQ4_K>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kQ5_K: launch_grouped_down_i8<kQ5_K>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kQ6_K: launch_grouped_down_i8<kQ6_K>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kIQ2_XXS: launch_grouped_down_i8<kIQ2_XXS>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kIQ2_XS: launch_grouped_down_i8<kIQ2_XS>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kIQ3_XXS: launch_grouped_down_i8<kIQ3_XXS>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    case kIQ4_NL: launch_grouped_down_i8<kIQ4_NL>(w, counts, slot_offsets, n_experts, rows, k, xq0, sx0, sumq0, max_count, out, out_stride, stream, xq1, sx1, sumq1); return true;
    default: return false;
    }
}

void mla_v_batched_q4k_f32(const void* wv_b_dev, int head_rows, int row_offset, int heads,
                           int vdim, int kv_rank, int tokens, const float* latent, float* out,
                           int out_stride, hipStream_t stream) {
    if (heads <= 0 || vdim <= 0 || tokens <= 0 || tokens > 8) return;
    const auto* kv_b = static_cast<const std::uint8_t*>(wv_b_dev);
    const std::uint64_t wbytes =
        std::uint64_t(heads) * std::uint64_t(vdim) * std::uint64_t(kv_rank / 256) * 144ull;
    const std::uint64_t out_bytes =
        std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(vdim) * 4ull;
    int t0 = 0;
    while (t0 < tokens) {
        const int rem = tokens - t0;
        int nt = 1;
        if (rem >= 8) nt = 8;
        else if (rem >= 4) nt = 4;
        else if (rem >= 2) nt = 2;
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "mla_v_q4k_batched", static_cast<unsigned>(vdim), static_cast<unsigned>(heads), 1,
            128, 1, 1, 0, wbytes, out_bytes);
        switch (nt) {
        case 8:
            mla_v_q4k_batched_kernel<8><<<dim3(vdim, heads, 1), 128, 0, stream>>>(
                kv_b, heads, vdim, kv_rank, tokens, t0, latent, out, out_stride, head_rows,
                row_offset, ts.slot, ts.block_end);
            break;
        case 4:
            mla_v_q4k_batched_kernel<4><<<dim3(vdim, heads, 1), 128, 0, stream>>>(
                kv_b, heads, vdim, kv_rank, tokens, t0, latent, out, out_stride, head_rows,
                row_offset, ts.slot, ts.block_end);
            break;
        case 2:
            mla_v_q4k_batched_kernel<2><<<dim3(vdim, heads, 1), 128, 0, stream>>>(
                kv_b, heads, vdim, kv_rank, tokens, t0, latent, out, out_stride, head_rows,
                row_offset, ts.slot, ts.block_end);
            break;
        default:
            mla_v_q4k_batched_kernel<1><<<dim3(vdim, heads, 1), 128, 0, stream>>>(
                kv_b, heads, vdim, kv_rank, tokens, t0, latent, out, out_stride, head_rows,
                row_offset, ts.slot, ts.block_end);
            break;
        }
        ::rocminfer::detail::trace_end_kernel();
        t0 += nt;
    }
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void mla_v_q4k_batched_f32(const void* kv_b_dev, int heads, int vdim, int kv_rank, int tokens,
                           const float* latent, float* out, int out_stride, hipStream_t stream) {
    mla_v_batched_q4k_f32(kv_b_dev, 2 * vdim, vdim, heads, vdim, kv_rank, tokens, latent, out,
                          out_stride, stream);
}

void copy_row_by_id_u8(const std::uint8_t* src, const int* row_id_dev, int rows_total,
                       std::uint64_t row_bytes, std::uint8_t* dst, hipStream_t stream) {
    if (!src || !row_id_dev || !dst || rows_total <= 0 || row_bytes == 0) return;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "copy_row_by_id_kernel", 1, 1, 1, 256, 1, 1, 0, row_bytes, row_bytes);
    copy_row_by_id_kernel<<<1, 256, 0, stream>>>(src, row_id_dev, rows_total, row_bytes, dst,
                                                 ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void dequant_rows_f32(std::uint32_t type, const void* src_dev, int rows, int row_elems,
                      float* out, hipStream_t stream) {
    if (rows <= 0) return;
    switch (type) {
    case kF32: launch_dequant_rows<kF32>(src_dev, rows, row_elems, out, stream); break;
    case kF16: launch_dequant_rows<kF16>(src_dev, rows, row_elems, out, stream); break;
    case kBF16: launch_dequant_rows<kBF16>(src_dev, rows, row_elems, out, stream); break;
    case kQ4_0: launch_dequant_rows<kQ4_0>(src_dev, rows, row_elems, out, stream); break;
    case kQ4_1: launch_dequant_rows<kQ4_1>(src_dev, rows, row_elems, out, stream); break;
    case kQ5_0: launch_dequant_rows<kQ5_0>(src_dev, rows, row_elems, out, stream); break;
    case kQ5_1: launch_dequant_rows<kQ5_1>(src_dev, rows, row_elems, out, stream); break;
    case kQ8_0: launch_dequant_rows<kQ8_0>(src_dev, rows, row_elems, out, stream); break;
    case kIQ4_NL: launch_dequant_rows<kIQ4_NL>(src_dev, rows, row_elems, out, stream); break;
    case kQ2_K: launch_dequant_rows<kQ2_K>(src_dev, rows, row_elems, out, stream); break;
    case kQ3_K: launch_dequant_rows<kQ3_K>(src_dev, rows, row_elems, out, stream); break;
    case kQ4_K: launch_dequant_rows<kQ4_K>(src_dev, rows, row_elems, out, stream); break;
    case kQ4_K_NATIVE: launch_dequant_rows<kQ4_K_NATIVE>(src_dev, rows, row_elems, out, stream); break;
    case kQ5_K: launch_dequant_rows<kQ5_K>(src_dev, rows, row_elems, out, stream); break;
    case kQ6_K: launch_dequant_rows<kQ6_K>(src_dev, rows, row_elems, out, stream); break;
    case kIQ2_XXS: launch_dequant_rows<kIQ2_XXS>(src_dev, rows, row_elems, out, stream); break;
    case kIQ2_XS: launch_dequant_rows<kIQ2_XS>(src_dev, rows, row_elems, out, stream); break;
    case kIQ3_XXS: launch_dequant_rows<kIQ3_XXS>(src_dev, rows, row_elems, out, stream); break;
    case kIQ1_S: launch_dequant_rows<kIQ1_S>(src_dev, rows, row_elems, out, stream); break;
    case kIQ3_S: launch_dequant_rows<kIQ3_S>(src_dev, rows, row_elems, out, stream); break;
    case kIQ2_S: launch_dequant_rows<kIQ2_S>(src_dev, rows, row_elems, out, stream); break;
    case kIQ4_XS: launch_dequant_rows<kIQ4_XS>(src_dev, rows, row_elems, out, stream); break;
    case kIQ1_M: launch_dequant_rows<kIQ1_M>(src_dev, rows, row_elems, out, stream); break;
    case kTQ1_0: launch_dequant_rows<kTQ1_0>(src_dev, rows, row_elems, out, stream); break;
    case kTQ2_0: launch_dequant_rows<kTQ2_0>(src_dev, rows, row_elems, out, stream); break;
    case kQ2_0: launch_dequant_rows<kQ2_0>(src_dev, rows, row_elems, out, stream); break;
    case kPQ2_0: launch_dequant_rows<kPQ2_0>(src_dev, rows, row_elems, out, stream); break;
    case kPTQ1_0: launch_dequant_rows<kPTQ1_0>(src_dev, rows, row_elems, out, stream); break;
    case kIQ2_XXS_128: launch_dequant_rows<kIQ2_XXS_128>(src_dev, rows, row_elems, out, stream); break;
    case kIQ2_XS_128: launch_dequant_rows<kIQ2_XS_128>(src_dev, rows, row_elems, out, stream); break;
    case kQ4_0_ROCMFP4: launch_dequant_rows<kQ4_0_ROCMFP4>(src_dev, rows, row_elems, out, stream); break;
    case kQ4_0_ROCMFP4_FAST: launch_dequant_rows<kQ4_0_ROCMFP4_FAST>(src_dev, rows, row_elems, out, stream); break;
    case kQ6_0_ROCMFPX: launch_dequant_rows<kQ6_0_ROCMFPX>(src_dev, rows, row_elems, out, stream); break;
    case kQ8_0_ROCMFPX: launch_dequant_rows<kQ8_0_ROCMFPX>(src_dev, rows, row_elems, out, stream); break;
    case kQ3_0_ROCMFPX: launch_dequant_rows<kQ3_0_ROCMFPX>(src_dev, rows, row_elems, out, stream); break;
    case kQ2_0_ROCMFPX: launch_dequant_rows<kQ2_0_ROCMFPX>(src_dev, rows, row_elems, out, stream); break;
    case kQ4_0_ROCMI4: launch_dequant_rows<kQ4_0_ROCMI4>(src_dev, rows, row_elems, out, stream); break;
    case kMXFP4: launch_dequant_rows<kMXFP4>(src_dev, rows, row_elems, out, stream); break;
    case kNVFP4: launch_dequant_rows<kNVFP4>(src_dev, rows, row_elems, out, stream); break;
    default:
        throw std::invalid_argument("ggml::dequant_rows_f32: unsupported tensor type " +
                                    std::to_string(type));
    }
}

void rmsnorm_f32(const float* x, const float* weight, float eps, int tokens, int width,
                 float* out, hipStream_t stream, int row_stride) {
    if (tokens <= 0) return;
    if (row_stride <= 0) row_stride = width;
    const unsigned grid = static_cast<unsigned>(tokens);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 4ull + 256ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 4ull);
    const int iters = (width & 255) == 0 ? width >> 8 : 0;
    switch (iters) {
    case 4: rmsnorm_kernel_fixed<4><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 5: rmsnorm_kernel_fixed<5><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 6: rmsnorm_kernel_fixed<6><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 8: rmsnorm_kernel_fixed<8><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 10: rmsnorm_kernel_fixed<10><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 11: rmsnorm_kernel_fixed<11><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 16: rmsnorm_kernel_fixed<16><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 20: rmsnorm_kernel_fixed<20><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 21: rmsnorm_kernel_fixed<21><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    case 24: rmsnorm_kernel_fixed<24><<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end); break;
    default: rmsnorm_kernel<<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride,
                                                 ts.slot, ts.block_end); break;
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void rmsnorm_aux_pack_f32(const float* features, const float* aux_weights, float eps,
                          int tokens, int row_stride_rows, int aux_count, int width,
                          float* out, hipStream_t stream) {
    if (tokens <= 0 || aux_count <= 0 || width <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * aux_count);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_aux_pack_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * aux_count * std::uint64_t(width) * 8ull,
        std::uint64_t(tokens) * aux_count * std::uint64_t(width) * 4ull);
    rmsnorm_aux_pack_kernel<<<grid, 256, 0, stream>>>(features, aux_weights, eps, tokens,
                                                       row_stride_rows, aux_count, width, out,
                                                       ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void copy_f32(const float* src, float* dst, int n, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "copy_f32_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 8ull,
        std::uint64_t(n) * 4ull);
    copy_f32_kernel<<<blocks, 256, 0, stream>>>(src, dst, n, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void rmsnorm_heads_f32(float* x, const float* weight, float eps, int tokens, int heads,
                       int head_dim, hipStream_t stream) {
    if (tokens <= 0 || heads <= 0) return;
    const int blocks = tokens * heads;
    const unsigned grid = static_cast<unsigned>(blocks);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_heads_kernel", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * heads * head_dim * 8ull,
        std::uint64_t(tokens) * heads * head_dim * 4ull);
    switch (head_dim) {
    case 64: rmsnorm_heads_kernel_fixed<2><<<grid, 32, 0, stream>>>(x, weight, eps, tokens, heads, head_dim, ts.slot, ts.block_end); break;
    case 128: rmsnorm_heads_kernel_fixed<4><<<grid, 32, 0, stream>>>(x, weight, eps, tokens, heads, head_dim, ts.slot, ts.block_end); break;
    case 256: rmsnorm_heads_kernel_fixed<8><<<grid, 32, 0, stream>>>(x, weight, eps, tokens, heads, head_dim, ts.slot, ts.block_end); break;
    case 512: rmsnorm_heads_kernel_fixed<16><<<grid, 32, 0, stream>>>(x, weight, eps, tokens, heads, head_dim, ts.slot, ts.block_end); break;
    default:
        rmsnorm_heads_kernel<<<grid, 32, 0, stream>>>(x, weight, eps, tokens, heads, head_dim,
                                                      ts.slot, ts.block_end);
        break;
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void rmsnorm_qkv_heads_f32(float* q, float* k, float* v, const float* q_weight,
                           const float* k_weight, float eps, int tokens, int q_heads,
                           int kv_heads, int head_dim, hipStream_t stream) {
    if (tokens <= 0 || q_heads <= 0 || kv_heads <= 0) return;
    const int total_heads = q_heads + 2 * kv_heads;
    const unsigned grid = static_cast<unsigned>(tokens * total_heads);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_qkv_heads_kernel", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * total_heads * head_dim * 8ull,
        std::uint64_t(tokens) * total_heads * head_dim * 4ull);
    switch (head_dim) {
    case 64: rmsnorm_qkv_heads_kernel_fixed<2><<<grid, 32, 0, stream>>>(q, k, v, q_weight, k_weight, eps, tokens, q_heads, kv_heads, head_dim, ts.slot, ts.block_end); break;
    case 128: rmsnorm_qkv_heads_kernel_fixed<4><<<grid, 32, 0, stream>>>(q, k, v, q_weight, k_weight, eps, tokens, q_heads, kv_heads, head_dim, ts.slot, ts.block_end); break;
    case 256: rmsnorm_qkv_heads_kernel_fixed<8><<<grid, 32, 0, stream>>>(q, k, v, q_weight, k_weight, eps, tokens, q_heads, kv_heads, head_dim, ts.slot, ts.block_end); break;
    case 512: rmsnorm_qkv_heads_kernel_fixed<16><<<grid, 32, 0, stream>>>(q, k, v, q_weight, k_weight, eps, tokens, q_heads, kv_heads, head_dim, ts.slot, ts.block_end); break;
    default:
        rmsnorm_heads_f32(q, q_weight, eps, tokens, q_heads, head_dim, stream);
        rmsnorm_heads_f32(k, k_weight, eps, tokens, kv_heads, head_dim, stream);
        rmsnorm_heads_f32(v, nullptr, eps, tokens, kv_heads, head_dim, stream);
        break;
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

namespace {
template <int ITERS>
void launch_gemma4_post_norms_fixed(const float* x0, const float* w0, const float* x1,
                                    const float* w1, const float* wpost, float eps,
                                    float layer_scale, int tokens, int width,
                                    float* residual, const float* next_weight,
                                    float* next_norm, hipStream_t stream) {
    const std::uint64_t next_bytes =
        next_weight != nullptr ? std::uint64_t(tokens) * std::uint64_t(width) * 8ull : 0ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "gemma4_post_norms_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 16ull + 512ull) + next_bytes,
        std::uint64_t(tokens) * std::uint64_t(width) * 8ull + next_bytes);
    gemma4_post_norms_kernel_fixed<ITERS><<<tokens, 256, 0, stream>>>(
        x0, w0, x1, w1, wpost, eps, layer_scale, tokens, width, residual, next_weight,
        next_norm, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int ITERS>
void launch_rmsnorm_quantize_fixed(const float* x, const float* weight, float eps, int tokens,
                                   int width, float* norm_out, std::int8_t* xq, float* sx,
                                   std::int32_t* sumq, hipStream_t stream) {
    const std::uint64_t row = std::uint64_t(width);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_quantize_i8_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (row * 8ull + 256ull),
        std::uint64_t(tokens) * (row * 5ull + row / 8ull));
    rmsnorm_quantize_kernel_fixed<ITERS><<<tokens, 256, 0, stream>>>(
        x, weight, eps, tokens, width, norm_out, xq, sx, sumq, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int ITERS>
void launch_rmsnorm_add_then_norm_fixed(const float* proj, const float* post_w, float eps,
                                        float* x, const float* ffn_w, float* norm_out,
                                        int tokens, int width, hipStream_t stream) {
    const std::uint64_t row = std::uint64_t(width);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_add_then_norm_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (row * 16ull + 256ull),
        std::uint64_t(tokens) * row * 8ull);
    rmsnorm_add_then_norm_kernel_fixed<ITERS><<<tokens, 256, 0, stream>>>(
        proj, post_w, eps, x, ffn_w, norm_out, tokens, width, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

// Gemma 4 per-layer input embedding preparation: for each (token, layer) slice:
//   out[l][t] = raw[t][l] * raw_scale
//             + norm(proj[t][l], eps=proj_eps) * norm_w * norm_scale
// raw and proj are [tokens][layers * per]; out is [layers][tokens][per].
__launch_bounds__(256) __global__ void gemma4_ple_prepare_kernel(
    const float* __restrict__ raw, const float* __restrict__ proj,
    const float* __restrict__ norm_w, float* __restrict__ out, int tokens, int layers,
    int per, float proj_eps, float raw_scale, float norm_scale,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int slice = int(blockIdx.x);
    if (slice >= tokens * layers) return;
    const int t = slice / layers;
    const int l = slice - t * layers;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t src = (std::uint64_t(t) * layers + l) * std::uint64_t(per);
    float sum = 0.0f;
    for (int i = tid; i < per; i += 256) {
        const float v = proj[src + std::size_t(i)];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum_32(sum);
    __shared__ float warp_sums[8];
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float sv = (lane < 8) ? warp_sums[lane] : 0.0f;
        const float total = warp_sum_32(sv);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(warp_sums[0] / float(per) + proj_eps);
    const std::uint64_t dst =
        (std::uint64_t(l) * tokens + std::uint64_t(t)) * std::uint64_t(per);
    for (int i = tid; i < per; i += 256) {
        const float r = raw[src + std::size_t(i)] * raw_scale;
        const float q = proj[src + std::size_t(i)] * inv * norm_w[i] * norm_scale;
        out[dst + std::size_t(i)] = r + q;
    }
}
} // namespace

void gemma4_qkv_norm_rope_f32(float* q, float* k, float* v, const float* q_weight,
                              const float* k_weight, const float* inv_freq, float eps,
                              int tokens, int pos0, int q_heads, int kv_heads,
                              int head_dim, hipStream_t stream) {
    if (tokens <= 0 || q_heads <= 0 || kv_heads <= 0) return;
    const int total_heads = q_heads + 2 * kv_heads;
    auto launch = [&](auto tag) {
        constexpr int D = decltype(tag)::value;
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "gemma4_qkv_norm_rope_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
            std::uint64_t(tokens) * total_heads * D * 8ull,
            std::uint64_t(tokens) * total_heads * D * 4ull);
        gemma4_qkv_norm_rope_kernel<D><<<tokens, 256, 0, stream>>>(
            q, k, v, q_weight, k_weight, inv_freq, eps, tokens, pos0, q_heads, kv_heads,
            ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    };
    if (head_dim == 128) launch(std::integral_constant<int, 128>{});
    else if (head_dim == 256) launch(std::integral_constant<int, 256>{});
    else if (head_dim == 512) launch(std::integral_constant<int, 512>{});
    else {
        rmsnorm_qkv_heads_f32(q, k, v, q_weight, k_weight, eps, tokens, q_heads, kv_heads,
                              head_dim, stream);
        rope_qk_f32(q, k, q_heads, kv_heads, tokens, pos0, head_dim, inv_freq, stream);
    }
}

void gemma4_ple_prepare_f32(const float* raw, const float* proj, const float* norm_w,
                            float* out, int tokens, int layers, int per, float proj_eps,
                            float raw_scale, float norm_scale, hipStream_t stream) {
    if (tokens <= 0 || layers <= 0 || per <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * layers);
    const std::uint64_t bytes =
        std::uint64_t(tokens) * std::uint64_t(layers) * std::uint64_t(per) * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "gemma4_ple_prepare_kernel", grid, 1, 1, 256, 1, 1, 0, 3 * bytes, bytes);
    gemma4_ple_prepare_kernel<<<grid, 256, 0, stream>>>(
        raw, proj, norm_w, out, tokens, layers, per, proj_eps, raw_scale, norm_scale,
        ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

bool gemma4_post_norms_f32(const float* dense_out, const float* w1, const float* moe_out,
                           const float* w2, const float* post_norm, float eps,
                           float layer_scale, float* x, int tokens, int width,
                           hipStream_t stream, const float* next_weight, float* next_norm) {
    if (tokens <= 0 || width <= 0 || (width & 255) != 0) return false;
    switch (width >> 8) {
    case 4: launch_gemma4_post_norms_fixed<4>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 5: launch_gemma4_post_norms_fixed<5>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 6: launch_gemma4_post_norms_fixed<6>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 8: launch_gemma4_post_norms_fixed<8>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 10: launch_gemma4_post_norms_fixed<10>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 11: launch_gemma4_post_norms_fixed<11>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 16: launch_gemma4_post_norms_fixed<16>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 20: launch_gemma4_post_norms_fixed<20>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 21: launch_gemma4_post_norms_fixed<21>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    case 24: launch_gemma4_post_norms_fixed<24>(dense_out, w1, moe_out, w2, post_norm, eps, layer_scale, tokens, width, x, next_weight, next_norm, stream); return true;
    default: return false;
    }
}

bool rmsnorm_quantize_i8_f32(const float* x, const float* weight, float eps, int tokens,
                             int width, float* norm_out, std::int8_t* xq, float* sx,
                             std::int32_t* sumq, hipStream_t stream) {
    if (tokens <= 0 || width <= 0 || (width & 255) != 0) return false;
    switch (width >> 8) {
    case 4: launch_rmsnorm_quantize_fixed<4>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 5: launch_rmsnorm_quantize_fixed<5>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 6: launch_rmsnorm_quantize_fixed<6>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 8: launch_rmsnorm_quantize_fixed<8>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 10: launch_rmsnorm_quantize_fixed<10>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 11: launch_rmsnorm_quantize_fixed<11>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 16: launch_rmsnorm_quantize_fixed<16>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 20: launch_rmsnorm_quantize_fixed<20>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 21: launch_rmsnorm_quantize_fixed<21>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    case 24: launch_rmsnorm_quantize_fixed<24>(x, weight, eps, tokens, width, norm_out, xq, sx, sumq, stream); return true;
    default: return false;
    }
}

bool rmsnorm_add_then_norm_f32(const float* proj, const float* post_weight, float eps,
                               float* x, const float* ffn_weight, float* norm_out,
                               int tokens, int width, hipStream_t stream) {
    if (tokens <= 0 || width <= 0 || (width & 255) != 0) return false;
    switch (width >> 8) {
    case 4: launch_rmsnorm_add_then_norm_fixed<4>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 5: launch_rmsnorm_add_then_norm_fixed<5>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 6: launch_rmsnorm_add_then_norm_fixed<6>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 8: launch_rmsnorm_add_then_norm_fixed<8>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 10: launch_rmsnorm_add_then_norm_fixed<10>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 11: launch_rmsnorm_add_then_norm_fixed<11>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 16: launch_rmsnorm_add_then_norm_fixed<16>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 20: launch_rmsnorm_add_then_norm_fixed<20>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 21: launch_rmsnorm_add_then_norm_fixed<21>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    case 24: launch_rmsnorm_add_then_norm_fixed<24>(proj, post_weight, eps, x, ffn_weight, norm_out, tokens, width, stream); return true;
    default: return false;
    }
}

void add_inplace_f32(float* dst, const float* src, int n, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel("add_inplace_kernel", blocks, 1, 1, 256, 1, 1, 0,
                                         std::uint64_t(n) * 8ull, std::uint64_t(n) * 4ull);
    add_inplace_kernel<<<blocks, 256, 0, stream>>>(dst, src, n, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void add_bias_rows_f32(float* x, const float* bias, int tokens, int width,
                       hipStream_t stream) {
    if (tokens <= 0 || width <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * width;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "add_bias_rows_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
    add_bias_rows_kernel<<<blocks, 256, 0, stream>>>(x, bias, tokens, width, ts.slot,
                                                     ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void relu2_mul_f32(const float* gate, const float* up, int n, float* out,
                   hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "relu2_mul_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(n) * 8ull, std::uint64_t(n) * 4ull);
    relu2_mul_kernel<<<blocks, 256, 0, stream>>>(gate, up, n, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void silu_mul_f32(const float* gate, const float* up, int n, float* out, hipStream_t stream,
                  float gate_clamp, float up_clamp) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel("silu_mul_kernel", blocks, 1, 1, 256, 1, 1, 0,
                                         std::uint64_t(n) * 8ull, std::uint64_t(n) * 4ull);
    silu_mul_kernel<<<blocks, 256, 0, stream>>>(gate, up, n, out, gate_clamp, up_clamp, ts.slot,
                                                ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void gelu_tanh_mul_f32(const float* gate, const float* up, int n, float* out,
                       hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "gelu_tanh_mul_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 8ull,
        std::uint64_t(n) * 4ull);
    gelu_tanh_mul_kernel<<<blocks, 256, 0, stream>>>(gate, up, n, out, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void scale_inplace_f32(float* x, int n, float s, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "scale_inplace_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 8ull,
        std::uint64_t(n) * 4ull);
    scale_inplace_kernel<<<blocks, 256, 0, stream>>>(x, n, s, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void scale_cols_f32(float* x, const float* scale, int rows, int width, hipStream_t stream) {
    if (rows <= 0 || width <= 0) return;
    const std::int64_t total = std::int64_t(rows) * width;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "scale_cols_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 8ull,
        std::uint64_t(total) * 4ull);
    scale_cols_kernel<<<blocks, 256, 0, stream>>>(x, scale, rows, width, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void softcap_f32(float* x, int n, float cap, hipStream_t stream) {
    if (n <= 0 || cap <= 0.0f) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "softcap_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 8ull,
        std::uint64_t(n) * 4ull);
    softcap_kernel<<<blocks, 256, 0, stream>>>(x, n, cap, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

namespace {
template <int ITERS>
void launch_rmsnorm_scale_cols_fixed(const float* x, const float* weight,
                                     const float* col_scale, float scalar, float eps,
                                     int tokens, int width, float* out, int row_stride,
                                     hipStream_t stream) {
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_scale_cols_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 8ull + 512ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 4ull);
    rmsnorm_scale_cols_kernel_fixed<ITERS><<<tokens, 256, 0, stream>>>(
        x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}
template <int ITERS>
void launch_rmsnorm_add_fixed(const float* x, const float* weight, float eps,
                              float* residual, int tokens, int width, int row_stride,
                              hipStream_t stream) {
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_add_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 8ull + 256ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 4ull);
    rmsnorm_add_kernel_fixed<ITERS><<<tokens, 256, 0, stream>>>(
        x, weight, eps, residual, tokens, width, row_stride, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}
template <int ITERS>
void launch_add_rmsnorm_fixed(const float* a, const float* b, const float* weight,
                              float eps, int tokens, int width, float* out, int row_stride,
                              hipStream_t stream) {
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "add_rmsnorm_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 12ull + 512ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 4ull);
    add_rmsnorm_kernel_fixed<ITERS><<<tokens, 256, 0, stream>>>(
        a, b, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}
template <int ITERS>
void launch_rmsnorm_pair_fixed(const float* x0, const float* w0, float* out0,
                               const float* x1, const float* w1, float* out1, float eps,
                               int tokens, int width, int row_stride,
                               hipStream_t stream) {
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_pair_kernel", static_cast<unsigned>(tokens), 2, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 16ull + 512ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 8ull);
    rmsnorm_pair_kernel_fixed<ITERS><<<dim3(tokens, 2, 1), 256, 0, stream>>>(
        x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}
} // namespace

void rmsnorm_scale_cols_f32(const float* x, const float* weight, float eps,
                            const float* col_scale, float scalar, int tokens, int width,
                            float* out, hipStream_t stream, int row_stride) {
    if (tokens <= 0 || width <= 0) return;
    if (row_stride <= 0) row_stride = width;
    if ((width & 255) == 0) {
        switch (width >> 8) {
        case 4: launch_rmsnorm_scale_cols_fixed<4>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 5: launch_rmsnorm_scale_cols_fixed<5>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 6: launch_rmsnorm_scale_cols_fixed<6>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 8: launch_rmsnorm_scale_cols_fixed<8>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 10: launch_rmsnorm_scale_cols_fixed<10>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 11: launch_rmsnorm_scale_cols_fixed<11>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 16: launch_rmsnorm_scale_cols_fixed<16>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 20: launch_rmsnorm_scale_cols_fixed<20>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 21: launch_rmsnorm_scale_cols_fixed<21>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        case 24: launch_rmsnorm_scale_cols_fixed<24>(x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, stream); return;
        default: break;
        }
    }
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_scale_cols_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 8ull + 512ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 4ull);
    rmsnorm_scale_cols_kernel_generic<<<tokens, 256, 0, stream>>>(
        x, weight, col_scale, scalar, eps, tokens, width, out, row_stride, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void rmsnorm_add_inplace_f32(const float* x, const float* weight, float eps,
                             float* residual, int tokens, int width, hipStream_t stream,
                             int row_stride) {
    if (tokens <= 0 || width <= 0) return;
    if (row_stride <= 0) row_stride = width;
    if ((width & 255) == 0) {
        switch (width >> 8) {
        case 4: launch_rmsnorm_add_fixed<4>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 5: launch_rmsnorm_add_fixed<5>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 6: launch_rmsnorm_add_fixed<6>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 8: launch_rmsnorm_add_fixed<8>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 10: launch_rmsnorm_add_fixed<10>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 11: launch_rmsnorm_add_fixed<11>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 16: launch_rmsnorm_add_fixed<16>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 20: launch_rmsnorm_add_fixed<20>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 21: launch_rmsnorm_add_fixed<21>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        case 24: launch_rmsnorm_add_fixed<24>(x, weight, eps, residual, tokens, width, row_stride, stream); return;
        default: break;
        }
    }
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_add_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 8ull + 256ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 4ull);
    rmsnorm_add_kernel_generic<<<tokens, 256, 0, stream>>>(
        x, weight, eps, residual, tokens, width, row_stride, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void add_rmsnorm_f32(const float* a, const float* b, const float* weight, float eps,
                     int tokens, int width, float* out, hipStream_t stream, int row_stride) {
    if (tokens <= 0 || width <= 0) return;
    if (row_stride <= 0) row_stride = width;
    if ((width & 255) == 0) {
        switch (width >> 8) {
        case 4: launch_add_rmsnorm_fixed<4>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 5: launch_add_rmsnorm_fixed<5>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 6: launch_add_rmsnorm_fixed<6>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 8: launch_add_rmsnorm_fixed<8>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 10: launch_add_rmsnorm_fixed<10>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 11: launch_add_rmsnorm_fixed<11>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 16: launch_add_rmsnorm_fixed<16>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 20: launch_add_rmsnorm_fixed<20>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 21: launch_add_rmsnorm_fixed<21>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        case 24: launch_add_rmsnorm_fixed<24>(a, b, weight, eps, tokens, width, out, row_stride, stream); return;
        default: break;
        }
    }
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "add_rmsnorm_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 12ull + 512ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 4ull);
    add_rmsnorm_kernel_generic<<<tokens, 256, 0, stream>>>(
        a, b, weight, eps, tokens, width, out, row_stride, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void rmsnorm_pair_f32(const float* x0, const float* w0, float* out0, const float* x1,
                      const float* w1, float* out1, float eps, int tokens, int width,
                      hipStream_t stream, int row_stride) {
    if (tokens <= 0 || width <= 0) return;
    if (row_stride <= 0) row_stride = width;
    if ((width & 255) == 0) {
        switch (width >> 8) {
        case 4: launch_rmsnorm_pair_fixed<4>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 5: launch_rmsnorm_pair_fixed<5>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 6: launch_rmsnorm_pair_fixed<6>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 8: launch_rmsnorm_pair_fixed<8>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 10: launch_rmsnorm_pair_fixed<10>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 11: launch_rmsnorm_pair_fixed<11>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 16: launch_rmsnorm_pair_fixed<16>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 20: launch_rmsnorm_pair_fixed<20>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 21: launch_rmsnorm_pair_fixed<21>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        case 24: launch_rmsnorm_pair_fixed<24>(x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, stream); return;
        default: break;
        }
    }
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rmsnorm_pair_kernel", static_cast<unsigned>(tokens), 2, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 16ull + 512ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 8ull);
    rmsnorm_pair_kernel_generic<<<dim3(tokens, 2, 1), 256, 0, stream>>>(
        x0, w0, out0, x1, w1, out1, eps, tokens, width, row_stride, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void add_scale_inplace_f32(float* x, const float* src, int n, float s, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "add_scale_inplace_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 12ull,
        std::uint64_t(n) * 4ull);
    add_scale_inplace_kernel<<<blocks, 256, 0, stream>>>(x, src, n, s, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void rope_qk_f32(float* q, float* k, int q_heads, int kv_heads, int tokens, int pos0,
                 int head_dim, const float* inv_freq, hipStream_t stream, float rope_scale) {
    if (tokens <= 0 || q_heads <= 0 || kv_heads <= 0 || head_dim <= 0 || head_dim > 512 ||
        (head_dim & 1) != 0)
        throw std::invalid_argument("rope_qk_f32: unsupported geometry");
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rope_qk_kernel", static_cast<unsigned>(tokens), 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * std::uint64_t(q_heads + kv_heads) * head_dim * 8ull +
            std::uint64_t(tokens) * head_dim * 4ull,
        std::uint64_t(tokens) * std::uint64_t(q_heads + kv_heads) * head_dim * 8ull);
    rope_qk_kernel<<<tokens, 256, 0, stream>>>(q, k, q_heads, kv_heads, tokens, pos0,
                                               head_dim, inv_freq, rope_scale, ts.slot,
                                               ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void rope_f32(float* x, const int* positions, int tokens, int heads, int head_dim,
              int rope_start, int rope_dim, const float* inv_freq, bool interleaved,
              hipStream_t stream, int token_stride, int head_stride, float rope_scale) {
    if (tokens <= 0 || heads <= 0) return;
    if (token_stride <= 0) token_stride = heads * head_dim;
    if (head_stride <= 0) head_stride = head_dim;
    const int blocks = tokens * heads;
    const unsigned grid = static_cast<unsigned>(blocks);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rope_kernel", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull +
            std::uint64_t(tokens) * 4ull,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull);
    rope_kernel<<<grid, 32, 0, stream>>>(x, positions, 0, tokens, heads, head_dim, rope_start,
                                         rope_dim, inv_freq, interleaved, token_stride,
                                         head_stride, rope_scale, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void rope_pos_f32(float* x, int pos0, int tokens, int heads, int head_dim, int rope_start,
                  int rope_dim, const float* inv_freq, bool interleaved, hipStream_t stream,
                  int token_stride, int head_stride, float rope_scale) {
    if (tokens <= 0 || heads <= 0) return;
    if (token_stride <= 0) token_stride = heads * head_dim;
    if (head_stride <= 0) head_stride = head_dim;
    const int blocks = tokens * heads;
    const unsigned grid = static_cast<unsigned>(blocks);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rope_kernel", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull);
    rope_kernel<<<grid, 32, 0, stream>>>(x, nullptr, pos0, tokens, heads, head_dim, rope_start,
                                         rope_dim, inv_freq, interleaved, token_stride,
                                         head_stride, rope_scale, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}
void rope_pos_dev_f32(float* x, const int* pos_dev, int tokens, int heads, int head_dim,
                    int rope_start, int rope_dim, const float* inv_freq, bool interleaved,
                    hipStream_t stream, int token_stride, int head_stride, float rope_scale) {
    if (tokens <= 0 || heads <= 0) return;
    if (token_stride <= 0) token_stride = heads * head_dim;
    if (head_stride <= 0) head_stride = head_dim;
    const int blocks = tokens * heads;
    const unsigned grid = static_cast<unsigned>(blocks);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "rope_kernel", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull);
    rope_pos_dev_kernel<<<grid, 32, 0, stream>>>(x, pos_dev, tokens, heads, head_dim, rope_start,
                                                 rope_dim, inv_freq, interleaved, token_stride,
                                                 head_stride, rope_scale, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void rope_rows_f32(float* x, const int* positions, int rows, int heads, int head_dim,
                   int rope_start, int rope_dim, const float* inv_freq, bool interleaved,
                   hipStream_t stream, int token_stride, int head_stride, float rope_scale) {
    if (rows <= 0 || heads <= 0) return;
    if (token_stride <= 0) token_stride = heads * head_dim;
    if (head_stride <= 0) head_stride = head_dim;
    for (int r0 = 0; r0 < rows; r0 += 64) {
        const int chunk = std::min(64, rows - r0);
        IntRows64 rp{};
        for (int i = 0; i < chunk; ++i) rp.p[i] = positions[r0 + i];
        const unsigned grid = static_cast<unsigned>(chunk * heads);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "rope_rows_kernel", grid, 1, 1, 32, 1, 1, 0,
            std::uint64_t(chunk) * heads * std::uint64_t(rope_dim) * 4ull +
                std::uint64_t(chunk) * 4ull,
            std::uint64_t(chunk) * heads * std::uint64_t(rope_dim) * 4ull);
        rope_rows_kernel<<<grid, 32, 0, stream>>>(
            x + std::uint64_t(r0) * std::uint64_t(token_stride), rp, chunk, heads, head_dim,
            rope_start, rope_dim, inv_freq, interleaved, token_stride, head_stride, rope_scale,
            ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    }
}

void argmax_rows_f32(const float* logits, int rows, int vocab, int valid, std::int32_t* out,
                     hipStream_t stream) {
    if (rows <= 0 || valid <= 0) return;
    const unsigned grid = static_cast<unsigned>(rows);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "argmax_rows_kernel", grid, 1, 1, 1024, 1, 1, 0, std::uint64_t(rows) * vocab * 4ull,
        std::uint64_t(rows) * 4ull);
    argmax_rows_kernel<<<grid, 1024, 0, stream>>>(logits, rows, vocab, valid, out, nullptr,
                                                  ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void argmax_rows_with_prob_f32(const float* logits, int rows, int vocab, int valid,
                               std::int32_t* out, float* out_prob, hipStream_t stream) {
    if (rows <= 0 || valid <= 0) return;
    const unsigned grid = static_cast<unsigned>(rows);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "argmax_rows_kernel", grid, 1, 1, 1024, 1, 1, 0, std::uint64_t(rows) * vocab * 4ull,
        std::uint64_t(rows) * 8ull);
    argmax_rows_kernel<<<grid, 1024, 0, stream>>>(logits, rows, vocab, valid, out, out_prob,
                                                  ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void kv_store_bf16(std::uint16_t* k_cache, std::uint16_t* v_cache, const float* k,
                   const float* v, int tokens, int pos0, int kv_heads, int head_dim,
                   int max_context, hipStream_t stream, int cache_rows,
                    const int* pos_dev) {
    if (tokens <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * kv_heads * head_dim;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 8ull,
        std::uint64_t(total) * 4ull);
    kv_store_kernel<<<blocks, 256, 0, stream>>>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                                head_dim, max_context, cache_rows, ts.slot,
                                                ts.block_end, pos_dev);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void attention_gqa_sink_f32(const float* q, const std::uint16_t* k_cache,
                            const std::uint16_t* v_cache, int tokens, int pos0,
                            int max_context, int q_heads, int kv_heads, int head_dim,
                            const float* sinks, float* out, hipStream_t stream,
                            float score_scale, int window, int cache_rows) {
    (void)max_context;
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const unsigned grid = static_cast<unsigned>(tokens * q_heads);
    const std::uint64_t qbytes = std::uint64_t(tokens) * q_heads * head_dim * 4ull;
    const std::uint64_t kvbytes =
        std::uint64_t(tokens) * kv_heads * head_dim * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_sink_kernel", grid, 1, 1, 32, 1, 1, 0,
        qbytes + kvbytes * std::uint64_t(std::max(1, window)),
        qbytes);
    attention_gqa_sink_kernel<<<grid, 32, 0, stream>>>(
        q, k_cache, v_cache, tokens, pos0, q_heads, kv_heads, head_dim, sinks, out,
        score_scale, window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void attention_gqa_f32(const float* q, const std::uint16_t* k_cache,
                       const std::uint16_t* v_cache, int tokens, int pos0, int max_context,
                       int q_heads, int kv_heads, int head_dim, float* out,
                       hipStream_t stream, float score_scale, int window, int cache_rows,
                       float* split_state, int split_chunks, const int* pos_dev,
                       bool non_causal) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    if (split_state != nullptr && split_chunks > 1 && tokens <= 8) {
        const int span_rows = window > 0 ? std::min(pos0 + tokens, window) : (pos0 + tokens);
        const int chunks = std::min(split_chunks, std::max(1, span_rows / 1024));
        if (chunks > 1) {
            switch (head_dim) {
            case 128:
                launch_attention_gqa_bf16_split<128>(
                    q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                    score_scale, window, cache_rows, chunks, split_state, stream, non_causal);
                return;
            case 256:
                launch_attention_gqa_bf16_split<256>(
                    q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                    score_scale, window, cache_rows, chunks, split_state, stream, non_causal);
                return;
            case 512:
                launch_attention_gqa_bf16_split<512>(
                    q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                    score_scale, window, cache_rows, chunks, split_state, stream, non_causal);
                return;
            default:
                break;
            }
        }
    }
    // The grouped kernel is a decode-oriented fallback.  It used to run before the
    // prefill kernel for q_per_kv == 8, which is exactly qwen3moe's 32Q/4KV geometry.
    // That made a long prefill reread the KV cache once per query head and bypassed the
    // tiled prefill kernel below.  Keep grouped for the higher-reuse decode shapes, but
    // let q_per_kv <= 8 reach the prefill dispatch (which tiles K/V in LDS).
    if (tokens < 8 && head_dim <= 256 && (head_dim & 3) == 0 && kv_heads > 0 &&
        q_heads % kv_heads == 0) {
        const int q_per_kv = q_heads / kv_heads;
        if (q_per_kv >= 8 && q_per_kv <= 32) {
            const unsigned grid = static_cast<unsigned>(tokens * kv_heads);
            const unsigned threads = static_cast<unsigned>(q_per_kv * 32);
            const int gsmem = 16 * 2 * head_dim * int(sizeof(float));
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "attention_gqa_grouped_kernel", grid, 1, 1, threads, 1, 1,
                static_cast<unsigned>(gsmem),
                std::uint64_t(tokens) * q_heads * head_dim * 4ull +
                    std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim *
                        4ull,
                std::uint64_t(tokens) * q_heads * head_dim * 4ull);
            attention_gqa_grouped_kernel<<<grid, threads, gsmem, stream>>>(
                q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, head_dim,
                out, score_scale, window, cache_rows, ts.slot, ts.block_end, non_causal);
            ::rocminfer::detail::trace_end_kernel();
            ROCMINFER_HIP_CHECK(hipGetLastError());
            return;
        }
    }
    if (tokens >= 8 && (head_dim == 128 || head_dim == 256 || head_dim == 512) &&
        kv_heads > 0 && q_heads % kv_heads == 0 &&
        std::getenv("NINFER_RDNA2_NO_TILE_ATTN") == nullptr &&
        std::getenv("NINFER_RDNA2_NO_FLASH_ATTN") == nullptr) {
        const int q_per_kv = q_heads / kv_heads;
        // The kernel has 8 warps x NQ query vectors (NQ = 4 for D <= 256, 2 for D = 512),
        // so it can serve any q_per_kv that leaves bq = (8 * NQ) / q_per_kv >= 1.
        const int max_q_per_kv = (head_dim <= 256) ? 32 : 16;
        if (q_per_kv >= 1 && q_per_kv <= max_q_per_kv) {
            const int fsmem = 2 * (4096 / head_dim) * head_dim * 2;
            const std::uint64_t qbytes =
                std::uint64_t(tokens) * q_heads * head_dim * 4ull;
            const std::uint64_t kvbytes =
                std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim * 4ull;
            auto launch = [&](auto tag) {
                constexpr int D = decltype(tag)::value;
                constexpr int NQ = D <= 256 ? 4 : 2;
                const int bq = (8 * NQ) / q_per_kv;
                const unsigned gx = static_cast<unsigned>((tokens + bq - 1) / bq);
                const unsigned gy = static_cast<unsigned>(kv_heads);
                auto ts = ::rocminfer::detail::trace_begin_kernel(
                    "attention_gqa_prefill_kernel", gx, gy, 1, 256, 1, 1,
                    static_cast<unsigned>(fsmem), qbytes + kvbytes, qbytes);
                attention_gqa_prefill_kernel<D, NQ><<<dim3(gx, gy, 1), 256, fsmem, stream>>>(
                    q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                    score_scale, window, cache_rows, ts.slot, ts.block_end, non_causal);
                ::rocminfer::detail::trace_end_kernel();
                ROCMINFER_HIP_CHECK(hipGetLastError());
            };
            if (head_dim == 128) launch(std::integral_constant<int, 128>{});
            else if (head_dim == 256) launch(std::integral_constant<int, 256>{});
            else launch(std::integral_constant<int, 512>{});
            return;
        }
    }
    if (tokens >= 8 && head_dim <= 512 && (head_dim & 3) == 0 && kv_heads > 0 &&
        q_heads % kv_heads == 0 && std::getenv("NINFER_RDNA2_NO_TILE_ATTN") == nullptr) {
        const int q_per_kv = q_heads / kv_heads;
        const char* tmode = std::getenv("NINFER_RDNA2_TILE_ATTN_MODE");
        const bool mode_ok = tmode == nullptr || !*tmode ||
                             (tmode[0] == 's' && head_dim <= 256) ||
                             (tmode[0] == 'f' && head_dim > 256);
        if (q_per_kv >= 1 && q_per_kv <= 8 && mode_ok) {
            const int bq = 1;
            const int warps = bq * q_per_kv;
            const int threads = 256;
            const unsigned grid =
                static_cast<unsigned>(kv_heads * ((tokens + bq - 1) / bq));
            const int kb = 8;
            const int tile_smem = 2 * kb * head_dim * int(sizeof(float));
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "attention_gqa_tile_kernel", grid, 1, 1, static_cast<unsigned>(threads), 1, 1,
                static_cast<unsigned>(tile_smem),
                std::uint64_t(tokens) * q_heads * head_dim * 4ull +
                    std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim *
                        4ull,
                std::uint64_t(tokens) * q_heads * head_dim * 4ull);
            attention_gqa_tile_kernel<<<grid, static_cast<unsigned>(threads),
                                        static_cast<std::size_t>(tile_smem), stream>>>(
                q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, head_dim,
                out, score_scale, window, cache_rows, ts.slot, ts.block_end, non_causal);
            ::rocminfer::detail::trace_end_kernel();
            ROCMINFER_HIP_CHECK(hipGetLastError());
            return;
        }
    }
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    const unsigned grid = static_cast<unsigned>(blocks);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_kernel", grid, 1, 1, 128, 1, 1, static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim * 4ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    if (head_dim == 256) {
        attention_gqa_kernel_fixed<256><<<grid, 128, smem, stream>>>(
            q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, cache_rows, ts.slot, ts.block_end, nullptr, non_causal);
    } else if (head_dim == 512) {
        attention_gqa_kernel_fixed<512><<<grid, 128, smem, stream>>>(
            q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, cache_rows, ts.slot, ts.block_end, nullptr, non_causal);
    } else if (head_dim == 128) {
        attention_gqa_kernel_fixed<128><<<grid, 128, smem, stream>>>(
            q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, cache_rows, ts.slot, ts.block_end, nullptr, non_causal);
    } else {
        attention_gqa_kernel<<<grid, 128, smem, stream>>>(
            q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, head_dim, out,
            score_scale, window, cache_rows, ts.slot, ts.block_end, nullptr, non_causal);
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void kv_store_int8(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                   const float* v, int tokens, int pos0, int kv_heads, int head_dim,
                   int max_context, hipStream_t stream, int cache_rows) {
    if (tokens <= 0) return;
    const int warps = tokens * kv_heads;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    const std::uint64_t data_bytes =
        (std::uint64_t(cache_rows > 0 ? cache_rows : max_context) *
             std::uint64_t(kv_heads) * std::uint64_t(head_dim) + 3ull) &
        ~3ull;
    const std::uint64_t bytes = data_bytes +
                                std::uint64_t(cache_rows > 0 ? cache_rows : max_context) *
                                    std::uint64_t(kv_heads) * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_int8_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * head_dim * 8ull, bytes);
    kv_store_int8_kernel<<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, head_dim, max_context, cache_rows,
        ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void attention_gqa_int8_f32(const float* q, const std::uint8_t* k_cache,
                            const std::uint8_t* v_cache, int tokens, int pos0,
                            int max_context, int q_heads, int kv_heads, int head_dim,
                            float* out, hipStream_t stream, float score_scale, int window,
                            int cache_rows) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int q_per_kv = (kv_heads > 0) ? (q_heads / kv_heads) : 0;
    if (tokens >= 8 && kv_heads > 0 && q_heads % kv_heads == 0 && q_per_kv >= 4 &&
        q_per_kv <= 32) {
        switch (head_dim) {
        case 32:
            launch_attention_gqa_int8_grouped<1>(
                q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                score_scale, window, cache_rows, stream);
            return;
        case 64:
            launch_attention_gqa_int8_grouped<2>(
                q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                score_scale, window, cache_rows, stream);
            return;
        case 128:
            launch_attention_gqa_int8_grouped<4>(
                q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                score_scale, window, cache_rows, stream);
            return;
        case 256:
            launch_attention_gqa_int8_grouped<8>(
                q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                score_scale, window, cache_rows, stream);
            return;
        case 512:
            launch_attention_gqa_int8_grouped<16>(
                q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
                score_scale, window, cache_rows, stream);
            return;
        default:
            break;
        }
    }
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_int8_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                (head_dim + 8ull),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    attention_gqa_int8_kernel<<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, head_dim, out,
        score_scale, window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

namespace {
template <int R, int KBits, int VBits>
void launch_kv_store_rot(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                         const float* v, int tokens, int pos0, int kv_heads,
                         int max_context, int cache_rows, hipStream_t stream) {
    const int warps = tokens * kv_heads;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    const std::size_t k_block =
        R * (KBits == 2 ? 10u : (KBits == 4 ? 18u : 36u));
    const std::size_t v_block =
        R * (VBits == 2 ? 10u : (VBits == 4 ? 18u : 36u));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_rot_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 32) * 8ull,
        std::uint64_t(tokens) * kv_heads * (k_block + v_block));
    kv_store_rot_kernel<R, KBits, VBits><<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, max_context, cache_rows, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R, int KBits, int VBits>
void launch_attention_gqa_rot(const float* q, const std::uint8_t* k_cache,
                              const std::uint8_t* v_cache, int tokens, int pos0,
                              int max_context, int q_heads, int kv_heads, float* out,
                              float score_scale, int window, int cache_rows,
                              hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_rot_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                std::size_t(R * 32) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_rot_kernel<R, KBits, VBits>
        <<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
            q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

// Split-KV launch: `chunks` CTAs per (token, q_head) accumulate partial softmax states in
// `state` (capacity tokens*q_heads*chunks*4*(R*32+2) floats), then a merge kernel writes out.
template <int R, int KBits, int VBits>
void launch_attention_gqa_rot_split(const float* q, const std::uint8_t* k_cache,
                                    const std::uint8_t* v_cache, int tokens, int pos0,
                                    int max_context, int q_heads, int kv_heads, float* out,
                                    float score_scale, int window, int cache_rows,
                                    int chunks, float* state, hipStream_t stream) {
    const int blocks = tokens * q_heads * chunks;
    const std::uint64_t pair_rows =
        std::uint64_t(tokens) * (pos0 + 1 + tokens / 2);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_rot_split_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1, 0,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            pair_rows * kv_heads * std::size_t(R * 32) * 4ull,
        std::uint64_t(tokens) * q_heads * chunks * 4 * std::size_t(R * 32 + 2) * 4ull);
    const std::size_t state_n =
        std::size_t(tokens) * q_heads * chunks * 4;
    float* state_m = state;
    float* state_l = state_m + state_n;
    float* state_acc = state_l + state_n;
    attention_gqa_rot_split_kernel<R, KBits, VBits>
        <<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
            q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, chunks,
            cache_rows, state_m, state_l, state_acc, score_scale, window, ts.slot,
            ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    const unsigned fgrid = static_cast<unsigned>(tokens * q_heads);
    auto ft = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_rot_split_finalize_kernel", fgrid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * q_heads * chunks * 4 * std::size_t(R * 32 + 2) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_rot_split_finalize_kernel<R, true><<<fgrid, 32, 0, stream>>>(
        state_m, state_l, state_acc, tokens, q_heads, chunks * 4, out, ft.slot, ft.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

// Returns true when the (K, V) format pair has a split-KV instantiation.
template <int R>
bool dispatch_attention_gqa_rot_split(int k_bits, int v_bits, const float* q,
                                      const std::uint8_t* k_cache,
                                      const std::uint8_t* v_cache, int tokens, int pos0,
                                      int max_context, int q_heads, int kv_heads, float* out,
                                      float score_scale, int window, int cache_rows,
                                      int chunks, float* state, hipStream_t stream) {
    if (k_bits == 4 && v_bits == 4) {
        launch_attention_gqa_rot_split<R, 4, 4>(q, k_cache, v_cache, tokens, pos0,
                                                max_context, q_heads, kv_heads, out,
                                                score_scale, window, cache_rows, chunks,
                                                state, stream);
        return true;
    }
    if (k_bits == 2 && v_bits == 2) {
        launch_attention_gqa_rot_split<R, 2, 2>(q, k_cache, v_cache, tokens, pos0,
                                                max_context, q_heads, kv_heads, out,
                                                score_scale, window, cache_rows, chunks,
                                                state, stream);
        return true;
    }
    if (k_bits == 4 && v_bits == 8) {
        launch_attention_gqa_rot_split<R, 4, 8>(q, k_cache, v_cache, tokens, pos0,
                                                max_context, q_heads, kv_heads, out,
                                                score_scale, window, cache_rows, chunks,
                                                state, stream);
        return true;
    }
    if (k_bits == 8 && v_bits == 4) {
        launch_attention_gqa_rot_split<R, 8, 4>(q, k_cache, v_cache, tokens, pos0,
                                                max_context, q_heads, kv_heads, out,
                                                score_scale, window, cache_rows, chunks,
                                                state, stream);
        return true;
    }
    if (k_bits == 8 && v_bits == 8) {
        launch_attention_gqa_rot_split<R, 8, 8>(q, k_cache, v_cache, tokens, pos0,
                                                max_context, q_heads, kv_heads, out,
                                                score_scale, window, cache_rows, chunks,
                                                state, stream);
        return true;
    }
    return false;
}

template <int R, int FlagMode>
void launch_kv_store_nvfp4(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                           const float* v, int tokens, int pos0, int kv_heads,
                           int max_context, int cache_rows, hipStream_t stream, const float* q,
                           int q_heads) {
    const int warps = tokens * kv_heads;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    const std::uint64_t q_read =
        (FlagMode == 2 && q != nullptr && q_heads > 0)
            ? std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull
            : 0ull;
    const char* kname = FlagMode == 2 ? "kv_store_nvfp4_flagqw_kernel"
                                      : "kv_store_nvfp4_kernel";
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        kname, blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 32) * 8ull + q_read,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 18) * 2ull);
    kv_store_nvfp4_kernel<R, FlagMode><<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, max_context, cache_rows, q, q_heads,
        ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R, bool FlagRotK>
void launch_attention_gqa_nvfp4(const float* q, const std::uint8_t* k_cache,
                                const std::uint8_t* v_cache, int tokens, int pos0,
                                int max_context, int q_heads, int kv_heads, float* out,
                                float score_scale, int window, int cache_rows,
                                hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_nvfp4_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                std::size_t(R * 32) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_nvfp4_kernel<R, FlagRotK>
        <<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
            q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
            score_scale, window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_kv_store_saw(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                         const float* v, int tokens, int pos0, int kv_heads,
                         int max_context, int cache_rows, hipStream_t stream) {
    const int warps = tokens * kv_heads;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_saw_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 32) * 8ull,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 16 + 8) * 2ull);
    kv_store_saw_kernel<R><<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, max_context, cache_rows, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_attention_gqa_saw(const float* q, const std::uint8_t* k_cache,
                              const std::uint8_t* v_cache, int tokens, int pos0,
                              int max_context, int q_heads, int kv_heads, float* out,
                              float score_scale, int window, int cache_rows,
                              hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_saw_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                std::size_t(R * 32) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_saw_kernel<R><<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out, score_scale,
        window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_kv_store_nvfp4_qjl(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                               const float* v, int tokens, int pos0, int kv_heads,
                               int max_context, int cache_rows, hipStream_t stream) {
    const int warps = tokens * kv_heads;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_nvfp4_qjl_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 32) * 8ull,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 16 + R * 2 + R * 4 + 1) +
            std::uint64_t(tokens) * kv_heads * std::size_t(R * 16 + R * 2));
    kv_store_nvfp4_qjl_kernel<R><<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, max_context, cache_rows, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_attention_gqa_nvfp4_qjl(const float* q, const std::uint8_t* k_cache,
                                    const std::uint8_t* v_cache, int tokens, int pos0,
                                    int max_context, int q_heads, int kv_heads, float* out,
                                    float score_scale, int window, int cache_rows,
                                    hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_nvfp4_qjl_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                std::size_t(R * 32) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_nvfp4_qjl_kernel<R><<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out, score_scale,
        window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_kv_store_kvlinc(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                            const float* v, int tokens, int pos0, int kv_heads, int rows,
                            hipStream_t stream) {
    const int H = kv_heads;
    constexpr int D = 32 * R;
    const int warps = tokens * H;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_kvlinc_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * H * D * 8ull, std::uint64_t(tokens) * H * D * 4ull);
    kv_store_kvlinc_kernel<R><<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R, bool Qjl>
void launch_kv_finalize_kvlinc(std::uint8_t* k_cache, std::uint8_t* v_cache, int group,
                               int kv_heads, int rows, hipStream_t stream) {
    const int H = kv_heads;
    constexpr int D = 32 * R;
    {
        const unsigned blocks = static_cast<unsigned>((H + 7) / 8);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "kv_finalize_kvlinc_k_kernel", blocks, 1, 1, 256, 1, 1, 0,
            std::uint64_t(kKvLinCTokenGroup) * H * D * 2ull,
            std::uint64_t(kKvLinCTokenGroup) * H * D * 19ull / 16ull +
                std::uint64_t(H) * D * 4ull +
                (Qjl ? std::uint64_t(kKvLinCTokenGroup) * H * (R * 4 + 4) : 0ull));
        kv_finalize_kvlinc_k_kernel<R, Qjl><<<blocks, 256, 0, stream>>>(
            k_cache, group, kv_heads, rows, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    }
    {
        const int warps = kKvLinCTokenGroup * H;
        const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "kv_finalize_kvlinc_v_kernel", blocks, 1, 1, 256, 1, 1, 0,
            std::uint64_t(kKvLinCTokenGroup) * H * D * 2ull,
            std::uint64_t(kKvLinCTokenGroup) * H * (D / 4 + (D / 128) * 4) * 2ull);
        kv_finalize_kvlinc_v_kernel<R><<<blocks, 256, 0, stream>>>(
            v_cache, group, kv_heads, rows, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    }
}

template <int R, bool Qjl>
void launch_attention_gqa_kvlinc(const float* q, const std::uint8_t* k_cache,
                                 const std::uint8_t* v_cache, int tokens, int pos0,
                                 int max_context, int q_heads, int kv_heads, float* out,
                                 float score_scale, int window, hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(tokens * q_heads);
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_kvlinc_kernel", blocks, 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                std::size_t(R * 32) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_kvlinc_kernel<R, Qjl><<<blocks, 128, smem, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out, score_scale,
        window, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void dispatch_kv_store_rot(int k_bits, int v_bits, std::uint8_t* k_cache,
                           std::uint8_t* v_cache, const float* k, const float* v,
                           int tokens, int pos0, int kv_heads, int max_context,
                           int cache_rows, hipStream_t stream, const float* q, int q_heads) {
    if (k_bits == 128 || k_bits == 129 || v_bits == 128 || v_bits == 129) {
        const bool qjl = k_bits == 129;
        if (v_bits != 128 || !(k_bits == 128 || k_bits == 129))
            throw std::invalid_argument(
                "kv_store_rot: kvlinc supports (128,128) or (129/128 QJL)");
        if constexpr (R >= 4 && (R % 4) == 0) {
            if (cache_rows > 0)
                throw std::invalid_argument("kv_store_rot: kvlinc requires a flat cache");
            const int H = kv_heads;
            constexpr int D = 32 * R;
            const int rows = max_context;
            int pos = pos0;
            int left = tokens;
            int src_tok = 0;
            while (left > 0) {
                const int slot = pos % kKvLinCTokenGroup;
                const int take = std::min(left, kKvLinCTokenGroup - slot);
                const float* ks = k + std::size_t(src_tok) * H * D;
                const float* vs = v + std::size_t(src_tok) * H * D;
                launch_kv_store_kvlinc<R>(k_cache, v_cache, ks, vs, take, pos, kv_heads, rows,
                                          stream);
                pos += take;
                left -= take;
                src_tok += take;
                if (pos % kKvLinCTokenGroup == 0) {
                    if (qjl)
                        launch_kv_finalize_kvlinc<R, true>(
                            k_cache, v_cache, pos / kKvLinCTokenGroup - 1, kv_heads, rows,
                            stream);
                    else
                        launch_kv_finalize_kvlinc<R, false>(
                            k_cache, v_cache, pos / kKvLinCTokenGroup - 1, kv_heads, rows,
                            stream);
                }
            }
            return;
        }
        throw std::invalid_argument("kv_store_rot: unsupported kvlinc geometry");
    }
    if (k_bits == 64 || v_bits == 64) {
        if (k_bits == 64 && v_bits == 16) {
            launch_kv_store_nvfp4_qjl<R>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                         max_context, cache_rows, stream);
            return;
        }
        throw std::invalid_argument("kv_store_rot: qjl supports K=64, V=16 (NVFP4)");
    }
    if (k_bits == 48 || v_bits == 48) {
        if constexpr (R >= 4 && (R % 4) == 0) {
            if (k_bits == 48 && v_bits == 48) {
                launch_kv_store_saw<R>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                       max_context, cache_rows, stream);
                return;
            }
        }
        throw std::invalid_argument("kv_store_rot: unsupported saw-int4 geometry");
    }
    if (k_bits >= 16 || v_bits >= 16) {
        if (v_bits == 16 && k_bits == 16)
            launch_kv_store_nvfp4<R, 0>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                        max_context, cache_rows, stream, q, q_heads);
        else if (v_bits == 16 && k_bits == 32)
            launch_kv_store_nvfp4<R, 1>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                        max_context, cache_rows, stream, q, q_heads);
        else if (v_bits == 16 && k_bits == 96)
            launch_kv_store_nvfp4<R, 2>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                        max_context, cache_rows, stream, q, q_heads);
        else
            throw std::invalid_argument("kv_store_rot: unsupported nvfp4/flagrot mix");
        return;
    }
    if (k_bits == 4 && v_bits == 4)
        launch_kv_store_rot<R, 4, 4>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                     max_context, cache_rows, stream);
    else if (k_bits == 2 && v_bits == 2)
        launch_kv_store_rot<R, 2, 2>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                     max_context, cache_rows, stream);
    else if (k_bits == 4 && v_bits == 8)
        launch_kv_store_rot<R, 4, 8>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                     max_context, cache_rows, stream);
    else if (k_bits == 8 && v_bits == 4)
        launch_kv_store_rot<R, 8, 4>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                     max_context, cache_rows, stream);
    else if (k_bits == 8 && v_bits == 8)
        launch_kv_store_rot<R, 8, 8>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                     max_context, cache_rows, stream);
    else
        throw std::invalid_argument("kv_store_rot: unsupported bit width");
}

template <int R>
void dispatch_attention_gqa_rot(int k_bits, int v_bits, const float* q,
                                const std::uint8_t* k_cache, const std::uint8_t* v_cache,
                                int tokens, int pos0, int max_context, int q_heads,
                                int kv_heads, float* out, float score_scale, int window,
                                int cache_rows, hipStream_t stream) {
    if (k_bits == 128 || k_bits == 129 || v_bits == 128 || v_bits == 129) {
        const bool qjl = k_bits == 129;
        if (v_bits != 128 || !(k_bits == 128 || k_bits == 129))
            throw std::invalid_argument(
                "attention_gqa_rot_f32: kvlinc supports (128,128) or (129/128 QJL)");
        if constexpr (R >= 4 && (R % 4) == 0) {
            if (cache_rows > 0)
                throw std::invalid_argument(
                    "attention_gqa_rot_f32: kvlinc requires a flat cache");
            if (qjl)
                launch_attention_gqa_kvlinc<R, true>(q, k_cache, v_cache, tokens, pos0,
                                                     max_context, q_heads, kv_heads, out,
                                                     score_scale, window, stream);
            else
                launch_attention_gqa_kvlinc<R, false>(q, k_cache, v_cache, tokens, pos0,
                                                      max_context, q_heads, kv_heads, out,
                                                      score_scale, window, stream);
            return;
        }
        throw std::invalid_argument("attention_gqa_rot_f32: unsupported kvlinc geometry");
    }
    if (k_bits == 64 || v_bits == 64) {
        if (k_bits == 64 && v_bits == 16) {
            launch_attention_gqa_nvfp4_qjl<R>(q, k_cache, v_cache, tokens, pos0,
                                              max_context, q_heads, kv_heads, out,
                                              score_scale, window, cache_rows, stream);
            return;
        }
        throw std::invalid_argument("attention_gqa_rot_f32: qjl supports K=64, V=16 (NVFP4)");
    }
    if (k_bits == 48 || v_bits == 48) {
        if constexpr (R >= 4 && (R % 4) == 0) {
            if (k_bits == 48 && v_bits == 48) {
                launch_attention_gqa_saw<R>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
                return;
            }
        }
        throw std::invalid_argument("attention_gqa_rot_f32: unsupported saw-int4 geometry");
    }
    if (k_bits >= 16 || v_bits >= 16) {
        if (v_bits == 16 && k_bits == 16)
            launch_attention_gqa_nvfp4<R, false>(q, k_cache, v_cache, tokens, pos0,
                                                 max_context, q_heads, kv_heads, out,
                                                 score_scale, window, cache_rows, stream);
        else if (v_bits == 16 && (k_bits == 32 || k_bits == 96))
            launch_attention_gqa_nvfp4<R, true>(q, k_cache, v_cache, tokens, pos0,
                                                max_context, q_heads, kv_heads, out,
                                                score_scale, window, cache_rows, stream);
        else
            throw std::invalid_argument("attention_gqa_rot_f32: unsupported nvfp4/flagrot mix");
        return;
    }
    if (k_bits == 4 && v_bits == 4)
        launch_attention_gqa_rot<R, 4, 4>(q, k_cache, v_cache, tokens, pos0, max_context,
                                          q_heads, kv_heads, out, score_scale, window,
                                          cache_rows, stream);
    else if (k_bits == 2 && v_bits == 2)
        launch_attention_gqa_rot<R, 2, 2>(q, k_cache, v_cache, tokens, pos0, max_context,
                                          q_heads, kv_heads, out, score_scale, window,
                                          cache_rows, stream);
    else if (k_bits == 4 && v_bits == 8)
        launch_attention_gqa_rot<R, 4, 8>(q, k_cache, v_cache, tokens, pos0, max_context,
                                          q_heads, kv_heads, out, score_scale, window,
                                          cache_rows, stream);
    else if (k_bits == 8 && v_bits == 4)
        launch_attention_gqa_rot<R, 8, 4>(q, k_cache, v_cache, tokens, pos0, max_context,
                                          q_heads, kv_heads, out, score_scale, window,
                                          cache_rows, stream);
    else if (k_bits == 8 && v_bits == 8)
        launch_attention_gqa_rot<R, 8, 8>(q, k_cache, v_cache, tokens, pos0, max_context,
                                          q_heads, kv_heads, out, score_scale, window,
                                          cache_rows, stream);
    else
        throw std::invalid_argument("attention_gqa_rot_f32: unsupported bit width");
}

template <int R, int KBits, int VBits>
void launch_attention_gqa_rot_stream_chunk(
    const float* q, const std::uint8_t* k_stage, const std::uint8_t* v_stage,
    int stage_rows, int tokens, int q_pos0, int chunk_pos0, int chunk_rows, int q_heads,
    int kv_heads, float score_scale, float* state_m, float* state_l, float* state_acc,
    bool reset, hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const std::uint64_t stage_row_bytes =
        std::uint64_t(kv_heads) *
        std::size_t(R * (KBits * 4) + (KBits == 2 || KBits == 4 ? 2 : 4) +
                    R * (VBits * 4) + (VBits == 2 || VBits == 4 ? 2 : 4));
    const std::uint64_t state_bytes =
        std::uint64_t(tokens) * q_heads * 4ull * std::size_t(R * 32 + 2) * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_rot_stream_chunk_kernel", static_cast<unsigned>(blocks), 1, 1, 128,
        1, 1, 0,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            std::uint64_t(chunk_rows) * stage_row_bytes + state_bytes,
        state_bytes);
    attention_gqa_rot_stream_chunk_kernel<R, KBits, VBits>
        <<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset ? 1 : 0, ts.slot,
            ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_attention_gqa_rot_stream_finalize(const float* state_m, const float* state_l,
                                              const float* state_acc, int tokens,
                                              int q_heads, float* out, bool rotate,
                                              hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const std::uint64_t state_bytes =
        std::uint64_t(tokens) * q_heads * 4ull * std::size_t(R * 32 + 2) * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_rot_stream_finalize_kernel", static_cast<unsigned>(blocks), 1, 1, 32,
        1, 1, 0, state_bytes,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_rot_stream_finalize_kernel<R>
        <<<static_cast<unsigned>(blocks), 32, 0, stream>>>(state_m, state_l, state_acc,
                                                           tokens, q_heads, out, rotate,
                                                           ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void dispatch_attention_gqa_rot_stream_chunk(
    int k_bits, int v_bits, const float* q, const std::uint8_t* k_stage,
    const std::uint8_t* v_stage, int stage_rows, int tokens, int q_pos0, int chunk_pos0,
    int chunk_rows, int q_heads, int kv_heads, float score_scale, float* state_m,
    float* state_l, float* state_acc, bool reset, hipStream_t stream) {
    if (k_bits == 130 && v_bits == 132)
        launch_attention_gqa_rot_stream_chunk<R, 130, 132>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset, stream);
    else if (k_bits == 130 && v_bits == 131)
        launch_attention_gqa_rot_stream_chunk<R, 130, 131>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset, stream);
    else if (k_bits == 2 && v_bits == 2)
        launch_attention_gqa_rot_stream_chunk<R, 2, 2>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset, stream);
    else if (k_bits == 4 && v_bits == 4)
        launch_attention_gqa_rot_stream_chunk<R, 4, 4>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset, stream);
    else if (k_bits == 4 && v_bits == 8)
        launch_attention_gqa_rot_stream_chunk<R, 4, 8>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset, stream);
    else if (k_bits == 8 && v_bits == 4)
        launch_attention_gqa_rot_stream_chunk<R, 8, 4>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset, stream);
    else if (k_bits == 8 && v_bits == 8)
        launch_attention_gqa_rot_stream_chunk<R, 8, 8>(
            q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads,
            kv_heads, score_scale, state_m, state_l, state_acc, reset, stream);
    else
        throw std::invalid_argument(
            "attention_gqa_rot_stream_chunk_f32: unsupported bit width");
}
} // namespace

// ---------------------------------------------------------------------------
// KIVI KV codec (2-bit): keys are quantized per channel over 32-token groups
// (finalized once the group leaves the 32-token residual window), values per
// token in 32-value groups. The residual window is kept in FP32. Scales and
// zero points are FP32 pairs. Flat or ring cache; the layout lives in
// kivi_layout.cuh so the Inkling2 attention can share it.
// ---------------------------------------------------------------------------

std::size_t kv_kivi_k_bytes(int rows, int kv_heads, int head_dim) {
    if (rows <= 0 || kv_heads <= 0 || head_dim <= 0 || (head_dim % 32) != 0)
        throw std::invalid_argument("kv_kivi_k_bytes: unsupported geometry");
    return kivi::align256(kivi::win_bytes(kv_heads, head_dim)) +
           kivi::align256(kivi::pack_bytes(rows, kv_heads, head_dim)) +
           kivi::align256(kivi::k_scale_bytes(rows, kv_heads, head_dim));
}

std::size_t kv_kivi_v_bytes(int rows, int kv_heads, int head_dim) {
    if (rows <= 0 || kv_heads <= 0 || head_dim <= 0 || (head_dim % 32) != 0)
        throw std::invalid_argument("kv_kivi_v_bytes: unsupported geometry");
    return kivi::align256(kivi::win_bytes(kv_heads, head_dim)) +
           kivi::align256(kivi::pack_bytes(rows, kv_heads, head_dim)) +
           kivi::align256(kivi::v_scale_bytes(rows, kv_heads, head_dim));
}

// 1-bit V tier (K2V1): one uint32 per 32-value group, the same scale/zero pairs.
std::size_t kv_kivi_v1_bytes(int rows, int kv_heads, int head_dim) {
    if (rows <= 0 || kv_heads <= 0 || head_dim <= 0 || (head_dim % 32) != 0)
        throw std::invalid_argument("kv_kivi_v1_bytes: unsupported geometry");
    return kivi::align256(kivi::win_bytes(kv_heads, head_dim)) +
           kivi::align256(kivi::v1_pack_bytes(rows, kv_heads, head_dim)) +
           kivi::align256(kivi::v_scale_bytes(rows, kv_heads, head_dim));
}

__device__ __forceinline__ float kivi_round_code(float val, float scale, float zero) {
    float c = rintf((val - zero) / scale);
    c = c < 0.0f ? 0.0f : (c > 3.0f ? 3.0f : c);
    return c;
}

__device__ __forceinline__ float kivi_warp_min(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor(v, off, 32));
    return v;
}
__device__ __forceinline__ float kivi_warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__global__ void kv_store_kivi_kernel(std::uint8_t* __restrict__ k_cache,
                                     std::uint8_t* __restrict__ v_cache,
                                     const float* __restrict__ k, const float* __restrict__ v,
                                     int tokens, int pos0, int H, int D, int rows,
                                     int v_bits) {
    const int elems = H * D;
    const std::size_t k_pack_off = kivi::align256(kivi::win_bytes(H, D));
    const std::size_t k_sc_off =
        kivi::align256(k_pack_off + kivi::pack_bytes(rows, H, D));
    const std::size_t v_pack_off = kivi::align256(kivi::win_bytes(H, D));
    const std::size_t v_sc_off = kivi::align256(
        v_pack_off +
        (v_bits == 1 ? kivi::v1_pack_bytes(rows, H, D) : kivi::pack_bytes(rows, H, D)));
    float* k_win = reinterpret_cast<float*>(k_cache);
    float* v_win = reinterpret_cast<float*>(v_cache);
    std::uint8_t* k_pack = k_cache + k_pack_off;
    std::uint8_t* v_pack = v_cache + v_pack_off;
    float* k_sc = reinterpret_cast<float*>(k_cache + k_sc_off);
    float* v_sc = reinterpret_cast<float*>(v_cache + v_sc_off);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int tok = 0; tok < tokens; ++tok) {
        const int pos = pos0 + tok;
        const float* krow = k + std::size_t(tok) * elems;
        const float* vrow = v + std::size_t(tok) * elems;
        const int wrow = pos % kivi::kWindow;
        // Ring row: for a flat cache rows > pos so this is pos itself; for a ring buffer
        // (sliding-window layers) the packed data and scales live at pos % rows, with
        // rows a multiple of the 32-token group so groups never straddle the wrap.
        const int rrow = pos % rows;
        for (int i = tid; i < elems; i += int(blockDim.x)) {
            k_win[std::size_t(wrow) * elems + i] = krow[i];
            v_win[std::size_t(wrow) * elems + i] = vrow[i];
        }
        __syncthreads();
        // Per-token V quantization: one warp per 32-value group.
        for (int gi = warp; gi < elems / 32; gi += int(blockDim.x) / 32) {
            const int idx = gi * 32 + lane;
            const float val = vrow[idx];
            const float mn = kivi_warp_min(val);
            const float mx = kivi_warp_max(val);
            const float scale = mx > mn ? (mx - mn) / (v_bits == 1 ? 1.0f : 3.0f) : 1.0f;
            const float zero = mn;
            unsigned code = unsigned(kivi_round_code(val, scale, zero));
            if (v_bits == 1) {
                code = code > 1u ? 1u : code;
                const unsigned word = __ballot(code != 0u);
                if (lane == 0) {
                    reinterpret_cast<unsigned*>(v_pack)[std::size_t(rrow) * H * (D / 32) +
                                                        gi] = word;
                    const std::size_t so = (std::size_t(rrow) * H * (D / 32) + gi) * 2;
                    v_sc[so] = scale;
                    v_sc[so + 1] = zero;
                }
                continue;
            }
            const int base = lane & ~3;
            const unsigned b0 = __shfl(code, base + 0, 32);
            const unsigned b1 = __shfl(code, base + 1, 32);
            const unsigned b2 = __shfl(code, base + 2, 32);
            const unsigned b3 = __shfl(code, base + 3, 32);
            const int byte = (gi * 32 + lane) / 4;
            if ((lane & 3) == 0)
                v_pack[std::size_t(rrow) * H * (D / 4) + byte] =
                    std::uint8_t(b0 | (b1 << 2) | (b2 << 4) | (b3 << 6));
            if (lane == 0) {
                const std::size_t so = (std::size_t(rrow) * H * (D / 32) + gi) * 2;
                v_sc[so] = scale;
                v_sc[so + 1] = zero;
            }
        }
        // Finalize a completed 32-token K group: per-channel asymmetric 2-bit.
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
                        const float val = k_win[std::size_t(wr) * elems + h * D + c0 + j];
                        mn = fminf(mn, val);
                        mx = fmaxf(mx, val);
                    }
                    sc[j] = mx > mn ? (mx - mn) / 3.0f : 1.0f;
                    zr[j] = mn;
                    const std::size_t so =
                        ((std::size_t(group) * H + h) * D + c0 + j) * 2;
                    k_sc[so] = sc[j];
                    k_sc[so + 1] = zr[j];
                }
                for (int i = 0; i < kivi::kGroup; ++i) {
                    const int arow = pos - (kivi::kGroup - 1) + i;
                    const int wr = arow % kivi::kWindow;
                    const int prow = arow % rows;
                    unsigned packed = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float val = k_win[std::size_t(wr) * elems + h * D + c0 + j];
                        const unsigned code = unsigned(kivi_round_code(val, sc[j], zr[j]));
                        packed |= code << (2 * j);
                    }
                    k_pack[std::size_t(prow) * H * (D / 4) + h * (D / 4) + byte] =
                        std::uint8_t(packed);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void kv_dequant_kivi_kernel(const std::uint8_t* __restrict__ k_cache,
                                       const std::uint8_t* __restrict__ v_cache,
                                       float* __restrict__ k_out, float* __restrict__ v_out,
                                       int pos, int H, int D, int rows, int v_bits) {
    const int row = int(blockIdx.x);
    if (row >= pos) return;
    const int elems = H * D;
    const std::size_t k_pack_off = kivi::align256(kivi::win_bytes(H, D));
    const std::size_t k_sc_off =
        kivi::align256(k_pack_off + kivi::pack_bytes(rows, H, D));
    const std::size_t v_pack_off = kivi::align256(kivi::win_bytes(H, D));
    const std::size_t v_sc_off = kivi::align256(
        v_pack_off +
        (v_bits == 1 ? kivi::v1_pack_bytes(rows, H, D) : kivi::pack_bytes(rows, H, D)));
    const float* k_win = reinterpret_cast<const float*>(k_cache);
    const float* v_win = reinterpret_cast<const float*>(v_cache);
    const std::uint8_t* k_pack = k_cache + k_pack_off;
    const std::uint8_t* v_pack = v_cache + v_pack_off;
    const float* k_sc = reinterpret_cast<const float*>(k_cache + k_sc_off);
    const float* v_sc = reinterpret_cast<const float*>(v_cache + v_sc_off);
    const bool in_window = row + kivi::kWindow > pos;
    const int wrow = row % kivi::kWindow;
    const int group = row / kivi::kGroup;
    for (int i = int(threadIdx.x); i < elems; i += int(blockDim.x)) {
        const int h = i / D;
        const int d = i % D;
        if (in_window) {
            k_out[std::size_t(row) * elems + i] = k_win[std::size_t(wrow) * elems + i];
            v_out[std::size_t(row) * elems + i] = v_win[std::size_t(wrow) * elems + i];
        } else {
            const std::size_t kso = ((std::size_t(group) * H + h) * D + d) * 2;
            const unsigned kc = (k_pack[std::size_t(row) * H * (D / 4) + h * (D / 4) +
                                      d / 4] >> (2 * (d % 4))) & 3u;
            k_out[std::size_t(row) * elems + i] = float(kc) * k_sc[kso] + k_sc[kso + 1];
            const int gi = h * (D / 32) + d / 32;
            const std::size_t vso = (std::size_t(row) * H * (D / 32) + gi) * 2;
            float vc;
            if (v_bits == 1) {
                const unsigned word = reinterpret_cast<const unsigned*>(
                    v_pack)[std::size_t(row) * H * (D / 32) + gi];
                vc = float((word >> (d % 32)) & 1u);
            } else {
                vc = float((v_pack[std::size_t(row) * H * (D / 4) + h * (D / 4) + d / 4] >>
                            (2 * (d % 4))) & 3u);
            }
            v_out[std::size_t(row) * elems + i] = vc * v_sc[vso] + v_sc[vso + 1];
        }
    }
}

void kv_store_kivi(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                   const float* v, int tokens, int pos0, int kv_heads, int head_dim,
                   int rows, int v_bits, hipStream_t stream) {
    if (tokens <= 0 || k_cache == nullptr || v_cache == nullptr) return;
    if ((head_dim % 32) != 0) throw std::invalid_argument("kv_store_kivi: head_dim % 32");
    if (v_bits != 1 && v_bits != 2)
        throw std::invalid_argument("kv_store_kivi: v_bits must be 1 or 2");
    kv_store_kivi_kernel<<<1, 256, 0, stream>>>(k_cache, v_cache, k, v, tokens, pos0,
                                               kv_heads, head_dim, rows, v_bits);
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

// Host KIVI tier for the host-backed KV path: copy newly stored staging rows into the flat
// host cache (window, packed rows and scales) and stage a history chunk back. The layout
// comes from kivi_layout.cuh so the host tier and the attention kernels stay in sync.
// `stage_rows` must be a group multiple and `max_context` a group multiple for the flat hosts.
void kv_kivi_store_host(std::uint8_t* host_k, std::uint8_t* host_v,
                        const std::uint8_t* stg_k, const std::uint8_t* stg_v,
                        int stage_rows, int max_context, int kv_heads, int head_dim,
                        int tokens, int pos0, int v_bits, hipStream_t stream) {
    if (tokens <= 0) return;
    if ((stage_rows % kivi::kGroup) != 0 || (max_context % kivi::kGroup) != 0)
        throw std::invalid_argument("kv_kivi_store_host: rows must be group multiples");
    const std::size_t win = kivi::win_bytes(kv_heads, head_dim);
    const std::size_t stg_pack = kivi::align256(win);
    const std::size_t stg_ksc =
        stg_pack + kivi::align256(kivi::pack_bytes(stage_rows, kv_heads, head_dim));
    const std::size_t stg_vsc = stg_pack + kivi::align256(
        v_bits == 1 ? kivi::v1_pack_bytes(stage_rows, kv_heads, head_dim)
                    : kivi::pack_bytes(stage_rows, kv_heads, head_dim));
    const std::size_t h_pack = kivi::align256(win);
    const std::size_t h_ksc =
        h_pack + kivi::align256(kivi::pack_bytes(max_context, kv_heads, head_dim));
    const std::size_t h_vsc = h_pack + kivi::align256(
        v_bits == 1 ? kivi::v1_pack_bytes(max_context, kv_heads, head_dim)
                    : kivi::pack_bytes(max_context, kv_heads, head_dim));
    // The FP32 window is position-indexed in both tiers, so it copies whole.
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(host_k, stg_k, win, hipMemcpyDeviceToHost, stream));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(host_v, stg_v, win, hipMemcpyDeviceToHost, stream));
    const std::size_t k_row = std::size_t(kv_heads) * std::size_t(head_dim / 4);
    const std::size_t v_row = v_bits == 1
                                  ? std::size_t(kv_heads) * std::size_t(head_dim / 32) * 4u
                                  : std::size_t(kv_heads) * std::size_t(head_dim / 4);
    const std::size_t vsc_row = std::size_t(kv_heads) * std::size_t(head_dim / 32) * 8u;
    const std::size_t ksc_row = std::size_t(kv_heads) * std::size_t(head_dim) * 8u;
    // Ring range copy split at the wrap (at most two transfers per region).
    auto ring_copy = [&](std::uint8_t* dst, const std::uint8_t* src, int dst_rows,
                         int src_rows, int p0, int rows, std::size_t row_bytes,
                         bool to_device) {
        int done = 0;
        while (done < rows) {
            const int p = p0 + done;
            const int dr = p % dst_rows;
            const int sr = p % src_rows;
            const int span = std::min(rows - done, std::min(dst_rows - dr, src_rows - sr));
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(
                dst + std::size_t(dr) * row_bytes, src + std::size_t(sr) * row_bytes,
                std::size_t(span) * row_bytes,
                to_device ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost, stream));
            done += span;
        }
    };
    ring_copy(host_v + h_pack, stg_v + stg_pack, max_context, stage_rows, pos0, tokens,
              v_row, false);
    ring_copy(host_v + h_vsc, stg_v + stg_vsc, max_context, stage_rows, pos0, tokens,
              vsc_row, false);
    // K codes are written a whole 32-token group at a time, so each group's pack rows and
    // its scale row are copied together once the group finalizes.
    for (int t = 0; t < tokens; ++t) {
        const int p = pos0 + t;
        if (((p + 1) % kivi::kGroup) != 0) continue;
        const int g = p / kivi::kGroup;
        ring_copy(host_k + h_pack, stg_k + stg_pack, max_context, stage_rows,
                  g * kivi::kGroup, kivi::kGroup, k_row, false);
        ring_copy(host_k + h_ksc, stg_k + stg_ksc, max_context / kivi::kGroup,
                  stage_rows / kivi::kGroup, g, 1, ksc_row, false);
    }
}

void kv_kivi_stage_host(std::uint8_t* stg_k, std::uint8_t* stg_v,
                        const std::uint8_t* host_k, const std::uint8_t* host_v,
                        int stage_rows, int max_context, int kv_heads, int head_dim,
                        int pos0, int rows, int v_bits, hipStream_t stream) {
    if (rows <= 0) return;
    if ((stage_rows % kivi::kGroup) != 0 || (max_context % kivi::kGroup) != 0)
        throw std::invalid_argument("kv_kivi_stage_host: rows must be group multiples");
    const std::size_t win = kivi::win_bytes(kv_heads, head_dim);
    const std::size_t stg_pack = kivi::align256(win);
    const std::size_t stg_ksc =
        stg_pack + kivi::align256(kivi::pack_bytes(stage_rows, kv_heads, head_dim));
    const std::size_t stg_vsc = stg_pack + kivi::align256(
        v_bits == 1 ? kivi::v1_pack_bytes(stage_rows, kv_heads, head_dim)
                    : kivi::pack_bytes(stage_rows, kv_heads, head_dim));
    const std::size_t h_pack = kivi::align256(win);
    const std::size_t h_ksc =
        h_pack + kivi::align256(kivi::pack_bytes(max_context, kv_heads, head_dim));
    const std::size_t h_vsc = h_pack + kivi::align256(
        v_bits == 1 ? kivi::v1_pack_bytes(max_context, kv_heads, head_dim)
                    : kivi::pack_bytes(max_context, kv_heads, head_dim));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(stg_k, host_k, win, hipMemcpyHostToDevice, stream));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(stg_v, host_v, win, hipMemcpyHostToDevice, stream));
    const std::size_t k_row = std::size_t(kv_heads) * std::size_t(head_dim / 4);
    const std::size_t v_row = v_bits == 1
                                  ? std::size_t(kv_heads) * std::size_t(head_dim / 32) * 4u
                                  : std::size_t(kv_heads) * std::size_t(head_dim / 4);
    const std::size_t vsc_row = std::size_t(kv_heads) * std::size_t(head_dim / 32) * 8u;
    const std::size_t ksc_row = std::size_t(kv_heads) * std::size_t(head_dim) * 8u;
    auto ring_copy = [&](std::uint8_t* dst, const std::uint8_t* src, int dst_rows,
                         int src_rows, int p0, int nrows, std::size_t row_bytes) {
        int done = 0;
        while (done < nrows) {
            const int p = p0 + done;
            const int dr = p % dst_rows;
            const int sr = p % src_rows;
            const int span = std::min(nrows - done, std::min(dst_rows - dr, src_rows - sr));
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(dst + std::size_t(dr) * row_bytes,
                                            src + std::size_t(sr) * row_bytes,
                                            std::size_t(span) * row_bytes,
                                            hipMemcpyHostToDevice, stream));
            done += span;
        }
    };
    ring_copy(stg_k + stg_pack, host_k + h_pack, stage_rows, max_context, pos0, rows, k_row);
    ring_copy(stg_v + stg_pack, host_v + h_pack, stage_rows, max_context, pos0, rows, v_row);
    ring_copy(stg_v + stg_vsc, host_v + h_vsc, stage_rows, max_context, pos0, rows, vsc_row);
    const int g0 = pos0 / kivi::kGroup;
    const int g1 = (pos0 + rows - 1) / kivi::kGroup;
    ring_copy(stg_k + stg_ksc, host_k + h_ksc, stage_rows / kivi::kGroup,
              max_context / kivi::kGroup, g0, g1 - g0 + 1, ksc_row);
}

void kv_dequant_kivi(const std::uint8_t* k_cache, const std::uint8_t* v_cache, float* k_out,
                     float* v_out, int pos, int kv_heads, int head_dim, int rows,
                     int v_bits, hipStream_t stream) {
    if (pos <= 0) return;
    kv_dequant_kivi_kernel<<<pos, 256, 0, stream>>>(k_cache, v_cache, k_out, v_out, pos,
                                                   kv_heads, head_dim, rows, v_bits);
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

__global__ void kv_dequant_kivi_bf16_kernel(const std::uint8_t* __restrict__ k_cache,
                                            const std::uint8_t* __restrict__ v_cache,
                                            std::uint16_t* __restrict__ k_out,
                                            std::uint16_t* __restrict__ v_out, int pos, int H,
                                            int D, int rows, int v_bits) {
    const int row = int(blockIdx.x);
    if (row >= pos) return;
    const int elems = H * D;
    const std::size_t k_pack_off = kivi::align256(kivi::win_bytes(H, D));
    const std::size_t k_sc_off = kivi::align256(k_pack_off + kivi::pack_bytes(rows, H, D));
    const std::size_t v_pack_off = kivi::align256(kivi::win_bytes(H, D));
    const std::size_t v_sc_off = kivi::align256(
        v_pack_off +
        (v_bits == 1 ? kivi::v1_pack_bytes(rows, H, D) : kivi::pack_bytes(rows, H, D)));
    const float* k_win = reinterpret_cast<const float*>(k_cache);
    const float* v_win = reinterpret_cast<const float*>(v_cache);
    const std::uint8_t* k_pack = k_cache + k_pack_off;
    const std::uint8_t* v_pack = v_cache + v_pack_off;
    const float* k_sc = reinterpret_cast<const float*>(k_cache + k_sc_off);
    const float* v_sc = reinterpret_cast<const float*>(v_cache + v_sc_off);
    const bool in_window = row + kivi::kWindow > pos;
    const int wrow = row % kivi::kWindow;
    const int group = row / kivi::kGroup;
    auto to_bf16 = [](float x) {
        return std::uint16_t(__float_as_uint(bf16_round_rne(x)) >> 16);
    };
    for (int i = int(threadIdx.x); i < elems; i += int(blockDim.x)) {
        const int h = i / D;
        const int d = i % D;
        float kv, vv;
        if (in_window) {
            kv = k_win[std::size_t(wrow) * elems + i];
            vv = v_win[std::size_t(wrow) * elems + i];
        } else {
            const std::size_t kso = ((std::size_t(group) * H + h) * D + d) * 2;
            const unsigned kc = (k_pack[std::size_t(row) * H * (D / 4) + h * (D / 4) +
                                      d / 4] >> (2 * (d % 4))) & 3u;
            kv = float(kc) * k_sc[kso] + k_sc[kso + 1];
            const int gi = h * (D / 32) + d / 32;
            const std::size_t vso = (std::size_t(row) * H * (D / 32) + gi) * 2;
            float vc;
            if (v_bits == 1) {
                const unsigned word = reinterpret_cast<const unsigned*>(
                    v_pack)[std::size_t(row) * H * (D / 32) + gi];
                vc = float((word >> (d % 32)) & 1u);
            } else {
                vc = float((v_pack[std::size_t(row) * H * (D / 4) + h * (D / 4) + d / 4] >>
                            (2 * (d % 4))) & 3u);
            }
            vv = vc * v_sc[vso] + v_sc[vso + 1];
        }
        k_out[std::size_t(row) * elems + i] = to_bf16(kv);
        v_out[std::size_t(row) * elems + i] = to_bf16(vv);
    }
}

void kv_dequant_kivi_bf16(const std::uint8_t* k_cache, const std::uint8_t* v_cache,
                          std::uint16_t* k_out, std::uint16_t* v_out, int pos, int kv_heads,
                          int head_dim, int rows, int v_bits, hipStream_t stream) {
    if (pos <= 0) return;
    kv_dequant_kivi_bf16_kernel<<<pos, 256, 0, stream>>>(k_cache, v_cache, k_out, v_out, pos,
                                                        kv_heads, head_dim, rows, v_bits);
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

// KIVI attention: materialize the visible rows as BF16 (the layout the GQA attention
// entry consumes) and run it. Staging holds max_context rows of kv_heads * head_dim.
void attention_gqa_kivi_f32(const float* q, const std::uint8_t* k_cache,
                            const std::uint8_t* v_cache, std::uint16_t* k_stage,
                            std::uint16_t* v_stage, int tokens, int pos0, int q_heads,
                            int kv_heads, int head_dim, float* out, hipStream_t stream,
                            float score_scale, int window, int rows, int v_bits) {
    if (tokens <= 0) return;
    const int pos = pos0 + tokens;
    kv_dequant_kivi_bf16(k_cache, v_cache, k_stage, v_stage, pos, kv_heads, head_dim, rows,
                         v_bits, stream);
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    attention_gqa_f32(q, k_stage, v_stage, tokens, pos0, pos, q_heads, kv_heads, head_dim,
                      out, stream, score_scale, window, 0);
}

// Packed-cache KIVI attention: reads the 2-bit K/V codes and their scales directly (no
// staging), one warp per (query token, query head) and one source row at a time, with
// online softmax across four warps. Rows still inside the 32-token residual window come
// from the FP32 window; older rows decode from the packed codes.
template <int R, int VBits>
__launch_bounds__(128) __global__ void attention_gqa_kivi_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, float* __restrict__ out, float score_scale, int window,
    int cache_rows, TraceSlot* __restrict__ trace_slot,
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
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const int pos = pos0 + tokens;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const int elems = kv_heads * kD;

    const std::size_t pack_off = kivi::align256(kivi::win_bytes(kv_heads, kD));
    const std::size_t k_sc_off = kivi::align256(pack_off + kivi::pack_bytes(rows, kv_heads, kD));
    const std::size_t v_sc_off = kivi::align256(
        pack_off + (VBits == 1 ? kivi::v1_pack_bytes(rows, kv_heads, kD)
                               : kivi::pack_bytes(rows, kv_heads, kD)));
    const float* k_win = reinterpret_cast<const float*>(k_cache);
    const float* v_win = reinterpret_cast<const float*>(v_cache);
    const std::uint8_t* k_pack = k_cache + pack_off;
    const std::uint8_t* v_pack = v_cache + pack_off;
    const float* k_sc = reinterpret_cast<const float*>(k_cache + k_sc_off);
    const float* v_sc = reinterpret_cast<const float*>(v_cache + v_sc_off);

    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
        const int row = (cache_rows > 0) ? (s % rows) : s;
        const int wrow = s % kivi::kWindow;
        const bool in_window = (s + kivi::kWindow) > pos;
        float dot = 0.0f;
        if (in_window) {
            const float* kw = k_win + std::size_t(wrow) * elems + kvh * kD;
#pragma unroll
            for (int r = 0; r < R; ++r) dot = fmaf(qreg[r], kw[lane + 32 * r], dot);
        } else {
            const int group = row / kivi::kGroup;
            const std::uint8_t* kp =
                k_pack + std::size_t(row) * kv_heads * (kD / 4) + kvh * (kD / 4);
            const float* ks = k_sc + (std::size_t(group) * kv_heads + kvh) * kD * 2;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int d = lane + 32 * r;
                const unsigned c = (kp[d >> 2] >> (2 * (d & 3))) & 3u;
                dot = fmaf(qreg[r], float(c) * ks[d * 2] + ks[d * 2 + 1], dot);
            }
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;

        float vv[R];
        if (in_window) {
            const float* vw = v_win + std::size_t(wrow) * elems + kvh * kD;
#pragma unroll
            for (int r = 0; r < R; ++r) vv[r] = vw[lane + 32 * r];
        } else {
            const float* vs = v_sc + (std::size_t(row) * kv_heads + kvh) * (kD / 32) * 2;
            if constexpr (VBits == 1) {
                const unsigned* vw = reinterpret_cast<const unsigned*>(
                    v_pack + (std::size_t(row) * kv_heads + kvh) * (kD / 8));
#pragma unroll
                for (int r = 0; r < R; ++r)
                    vv[r] = float((vw[r] >> lane) & 1u) * vs[r * 2] + vs[r * 2 + 1];
            } else {
                const std::uint8_t* vp =
                    v_pack + std::size_t(row) * kv_heads * (kD / 4) + kvh * (kD / 4);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int d = lane + 32 * r;
                    const unsigned c = (vp[d >> 2] >> (2 * (d & 3))) & 3u;
                    const int gi = d >> 5;
                    vv[r] = float(c) * vs[gi * 2] + vs[gi * 2 + 1];
                }
            }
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
    float* ovec = out + (std::uint64_t(t) * q_heads + qh) * kD;
#pragma unroll
    for (int r = 0; r < R; ++r) ovec[lane + 32 * r] = gout[r] * inv;
}

// Split-KV variant of the packed KIVI kernel: each CTA accumulates one contiguous range of
// a (token, q_head) span; the shared finalize kernel merges without rotation.
template <int R, int VBits>
__launch_bounds__(128) __global__ void attention_gqa_kivi_split_kernel(
    const float* __restrict__ q, const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int chunks, int cache_rows, float* __restrict__ state_m,
    float* __restrict__ state_l, float* __restrict__ state_acc, float score_scale, int window,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const int block = int(blockIdx.x);
    const int pair = block / chunks;
    const int chunk = block - pair * chunks;
    const int t = pair / q_heads;
    const int qh = pair - t * q_heads;
    if (t >= tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qpos = pos0 + t;
    const int kvh = qh / (q_heads / kv_heads);
    constexpr int kD = R * 32;
    const int pos = pos0 + tokens;
    const int rows = (cache_rows > 0) ? cache_rows : max_context;
    const int elems = kv_heads * kD;

    const std::size_t pack_off = kivi::align256(kivi::win_bytes(kv_heads, kD));
    const std::size_t k_sc_off = kivi::align256(pack_off + kivi::pack_bytes(rows, kv_heads, kD));
    const std::size_t v_sc_off = kivi::align256(
        pack_off + (VBits == 1 ? kivi::v1_pack_bytes(rows, kv_heads, kD)
                               : kivi::pack_bytes(rows, kv_heads, kD)));
    const float* k_win = reinterpret_cast<const float*>(k_cache);
    const float* v_win = reinterpret_cast<const float*>(v_cache);
    const std::uint8_t* k_pack = k_cache + pack_off;
    const std::uint8_t* v_pack = v_cache + pack_off;
    const float* k_sc = reinterpret_cast<const float*>(k_cache + k_sc_off);
    const float* v_sc = reinterpret_cast<const float*>(v_cache + v_sc_off);

    const float* qvec = q + (std::uint64_t(t) * q_heads + qh) * kD;
    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    const int s_begin = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int span = qpos - s_begin + 1;
    const int per = ((span + chunks - 1) / chunks + 3) & ~3;
    const int lo = s_begin + chunk * per;
    const int hi = min(qpos + 1, lo + per);
    for (int s = lo + warp; s < hi; s += 4) {
        const int row = (cache_rows > 0) ? (s % rows) : s;
        const int wrow = s % kivi::kWindow;
        const bool in_window = (s + kivi::kWindow) > pos;
        float dot = 0.0f;
        if (in_window) {
            const float* kw = k_win + std::size_t(wrow) * elems + kvh * kD;
#pragma unroll
            for (int r = 0; r < R; ++r) dot = fmaf(qreg[r], kw[lane + 32 * r], dot);
        } else {
            const int group = row / kivi::kGroup;
            const std::uint8_t* kp =
                k_pack + std::size_t(row) * kv_heads * (kD / 4) + kvh * (kD / 4);
            const float* ks = k_sc + (std::size_t(group) * kv_heads + kvh) * kD * 2;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int d = lane + 32 * r;
                const unsigned c = (kp[d >> 2] >> (2 * (d & 3))) & 3u;
                dot = fmaf(qreg[r], float(c) * ks[d * 2] + ks[d * 2 + 1], dot);
            }
        }
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;

        float vv[R];
        if (in_window) {
            const float* vw = v_win + std::size_t(wrow) * elems + kvh * kD;
#pragma unroll
            for (int r = 0; r < R; ++r) vv[r] = vw[lane + 32 * r];
        } else {
            const float* vs = v_sc + (std::size_t(row) * kv_heads + kvh) * (kD / 32) * 2;
            if constexpr (VBits == 1) {
                const unsigned* vw = reinterpret_cast<const unsigned*>(
                    v_pack + (std::size_t(row) * kv_heads + kvh) * (kD / 8));
#pragma unroll
                for (int r = 0; r < R; ++r)
                    vv[r] = float((vw[r] >> lane) & 1u) * vs[r * 2] + vs[r * 2 + 1];
            } else {
                const std::uint8_t* vp =
                    v_pack + std::size_t(row) * kv_heads * (kD / 4) + kvh * (kD / 4);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int d = lane + 32 * r;
                    const unsigned c = (vp[d >> 2] >> (2 * (d & 3))) & 3u;
                    const int gi = d >> 5;
                    vv[r] = float(c) * vs[gi * 2] + vs[gi * 2 + 1];
                }
            }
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
    const std::size_t sidx = (std::uint64_t(pair) * chunks + chunk) * 4 + warp;
    if (lane == 0) {
        state_m[sidx] = m;
        state_l[sidx] = l;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) state_acc[sidx * kD + lane + 32 * r] = acc[r];
}

template <int R, int VBits>
void launch_attention_gqa_kivi(const float* q, const std::uint8_t* k_cache,
                               const std::uint8_t* v_cache, int tokens, int pos0,
                               int max_context, int q_heads, int kv_heads, float* out,
                               float score_scale, int window, int cache_rows,
                               hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    // Per source row the packed path reads K codes, K scales, V codes and V scales:
    // about one byte per element of each cache (versus 4 for an FP32 staging path).
    const std::uint64_t rows_read =
        std::uint64_t(tokens) * std::uint64_t(pos0 + 1 + tokens / 2);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_kivi_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            rows_read * kv_heads * std::size_t(R * 32),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_kivi_kernel<R, VBits><<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out,
        score_scale, window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R, int VBits>
void launch_attention_gqa_kivi_split(const float* q, const std::uint8_t* k_cache,
                                     const std::uint8_t* v_cache, int tokens, int pos0,
                                     int max_context, int q_heads, int kv_heads, float* out,
                                     float score_scale, int window, int cache_rows,
                                     int chunks, float* state, hipStream_t stream) {
    const int blocks = tokens * q_heads * chunks;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    const std::size_t state_n = std::size_t(tokens) * q_heads * chunks * 4;
    float* state_m = state;
    float* state_l = state_m + state_n;
    float* state_acc = state_l + state_n;
    const std::uint64_t rows_read =
        std::uint64_t(tokens) * std::uint64_t(pos0 + 1 + tokens / 2);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_kivi_split_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            rows_read * kv_heads * std::size_t(R * 32),
        state_n * std::size_t(R * 32 + 2) * 4ull);
    attention_gqa_kivi_split_kernel<R, VBits><<<static_cast<unsigned>(blocks), 128, smem,
                                                stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, chunks,
        cache_rows, state_m, state_l, state_acc, score_scale, window, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    const unsigned fgrid = static_cast<unsigned>(tokens * q_heads);
    auto ft = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_rot_split_finalize_kernel", fgrid, 1, 1, 32, 1, 1, 0,
        state_n * std::size_t(R * 32 + 2) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_rot_split_finalize_kernel<R, false><<<fgrid, 32, 0, stream>>>(
        state_m, state_l, state_acc, tokens, q_heads, chunks * 4, out, ft.slot, ft.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void dispatch_attention_gqa_kivi_split(int v_bits, const float* q,
                                       const std::uint8_t* k_cache,
                                       const std::uint8_t* v_cache, int tokens, int pos0,
                                       int max_context, int q_heads, int kv_heads, float* out,
                                       float score_scale, int window, int cache_rows,
                                       int chunks, float* state, hipStream_t stream) {
    if (v_bits == 1)
        launch_attention_gqa_kivi_split<R, 1>(q, k_cache, v_cache, tokens, pos0, max_context,
                                             q_heads, kv_heads, out, score_scale, window,
                                             cache_rows, chunks, state, stream);
    else
        launch_attention_gqa_kivi_split<R, 2>(q, k_cache, v_cache, tokens, pos0, max_context,
                                             q_heads, kv_heads, out, score_scale, window,
                                             cache_rows, chunks, state, stream);
}

void attention_gqa_kivi_packed_f32(const float* q, const std::uint8_t* k_cache,
                                   const std::uint8_t* v_cache, int tokens, int pos0,
                                   int max_context, int q_heads, int kv_heads, int head_dim,
                                   float* out, hipStream_t stream, float score_scale,
                                   int window, int cache_rows, int v_bits) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    if (v_bits != 1 && v_bits != 2)
        throw std::invalid_argument("attention_gqa_kivi_packed_f32: v_bits must be 1 or 2");
    switch (head_dim) {
    case 32:
        if (v_bits == 1)
            launch_attention_gqa_kivi<1, 1>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        else
            launch_attention_gqa_kivi<1, 2>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        break;
    case 64:
        if (v_bits == 1)
            launch_attention_gqa_kivi<2, 1>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        else
            launch_attention_gqa_kivi<2, 2>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        break;
    case 128:
        if (v_bits == 1)
            launch_attention_gqa_kivi<4, 1>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        else
            launch_attention_gqa_kivi<4, 2>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        break;
    case 256:
        if (v_bits == 1)
            launch_attention_gqa_kivi<8, 1>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        else
            launch_attention_gqa_kivi<8, 2>(q, k_cache, v_cache, tokens, pos0, max_context,
                                            q_heads, kv_heads, out, score_scale, window,
                                            cache_rows, stream);
        break;
    case 512:
        if (v_bits == 1)
            launch_attention_gqa_kivi<16, 1>(q, k_cache, v_cache, tokens, pos0, max_context,
                                             q_heads, kv_heads, out, score_scale, window,
                                             cache_rows, stream);
        else
            launch_attention_gqa_kivi<16, 2>(q, k_cache, v_cache, tokens, pos0, max_context,
                                             q_heads, kv_heads, out, score_scale, window,
                                             cache_rows, stream);
        break;
    default:
        throw std::invalid_argument("attention_gqa_kivi_packed_f32: unsupported head_dim");
    }
}


std::size_t kv_rot_bytes(int rows, int kv_heads, int head_dim, int bits) {
    if (rows <= 0 || kv_heads <= 0 ||
        !(bits == 2 || bits == 4 || bits == 8 || bits == 16 || bits == 32 ||
          bits == 48 || bits == 64 || bits == 96 || bits == 128 || bits == 129 ||
          bits == 130 || bits == 131 || bits == 132) ||
        !(head_dim == 32 || head_dim == 64 || head_dim == 128 || head_dim == 256 ||
          head_dim == 512))
        throw std::invalid_argument("kv_rot_bytes: unsupported geometry");
    if (bits == 130) return kv_kivi_k_bytes(rows, kv_heads, head_dim);
    if (bits == 131) return kv_kivi_v_bytes(rows, kv_heads, head_dim);
    if (bits == 132) return kv_kivi_v1_bytes(rows, kv_heads, head_dim);
    if (bits == 128 || bits == 129) {
        if (!(head_dim == 128 || head_dim == 256 || head_dim == 512))
            throw std::invalid_argument("kv_rot_bytes: kvlinc needs head_dim 128/256/512");
        const std::size_t ng = (std::size_t(rows) + 127u) / 128u;
        const std::size_t data =
            std::size_t(rows) * std::size_t(kv_heads) * std::size_t(head_dim / 4);
        const std::size_t ks = ng * std::size_t(kv_heads) * std::size_t(head_dim) * 4u;
        const std::size_t vs = std::size_t(rows) * std::size_t(kv_heads) *
                               std::size_t(head_dim / 128) * 4u;
        const std::size_t sm = ks > vs ? ks : vs;
        const std::size_t scales_off = (data + 3u) & ~std::size_t(3u);
        const std::size_t tail_off = (scales_off + sm + 3u) & ~std::size_t(3u);
        std::size_t total = tail_off + std::size_t(128) * std::size_t(kv_heads) *
                                        std::size_t(head_dim) * 2u;
        if (bits == 129) {
            const std::size_t R = static_cast<std::size_t>(head_dim / 32);
            total += std::size_t(rows) * std::size_t(kv_heads) * (R * 4u + 4u);
        }
        return total;
    }
    if (bits == 64) {
        const std::size_t R = static_cast<std::size_t>(head_dim / 32);
        const std::size_t data =
            (std::size_t(rows) * std::size_t(kv_heads) * std::size_t(head_dim / 2) + 3u) &
            ~std::size_t(3u);
        const std::size_t he = std::size_t(rows) * std::size_t(kv_heads);
        const std::size_t signs_off = (data + he * R * 2u + 3u) & ~std::size_t(3u);
        const std::size_t signs = he * R * 4u;
        const std::size_t norms_off = (signs_off + signs + 3u) & ~std::size_t(3u);
        return norms_off + he * 4u;
    }
    if (bits == 48) {
        if (!(head_dim == 128 || head_dim == 256 || head_dim == 512))
            throw std::invalid_argument("kv_rot_bytes: saw-int4 needs head_dim >= 128");
        const std::size_t data =
            (std::size_t(rows) * std::size_t(kv_heads) * std::size_t(head_dim / 2) + 3u) &
            ~std::size_t(3u);
        return data + std::size_t(rows) * std::size_t(kv_heads) * 8u;
    }
    const std::size_t blocks = static_cast<std::size_t>(head_dim / 32);
    const bool nvfp4 = bits >= 16;
    const std::size_t data_bytes_per_head =
        nvfp4 ? std::size_t(head_dim / 2)
              : std::size_t(head_dim) * std::size_t(bits) / 8u;
    const std::size_t data =
        (std::size_t(rows) * std::size_t(kv_heads) * data_bytes_per_head + 3u) &
        ~std::size_t(3u);
    const std::size_t scale_bytes = (bits == 2 || bits == 4 || nvfp4) ? 2u : 4u;
    return data + std::size_t(rows) * std::size_t(kv_heads) * blocks * scale_bytes;
}

std::size_t kv_rot4_bytes(int rows, int kv_heads, int head_dim) {
    return kv_rot_bytes(rows, kv_heads, head_dim, 4);
}

void kv_store_rot(int k_bits, int v_bits, std::uint8_t* k_cache, std::uint8_t* v_cache,
                  const float* k, const float* v, int tokens, int pos0, int kv_heads,
                  int head_dim, int max_context, hipStream_t stream, int cache_rows,
                  const float* q, int q_heads, const int* pos_dev) {
    if (tokens <= 0) return;
    if ((k_bits == 48 || v_bits == 48) && !(k_bits == 48 && v_bits == 48))
        throw std::invalid_argument("kv_store_rot: saw-int4 requires both K and V");
    if (k_bits == 130 && (v_bits == 131 || v_bits == 132)) {
        // KIVI: 2-bit K codes with a 32-token FP32 window (V is 2-bit or the 1-bit K2V1
        // tier). Ring rows must be a whole number of 32-token groups so a group never
        // straddles the ring wrap.
        const int rows = cache_rows > 0 ? cache_rows : max_context;
        if (cache_rows > 0 && cache_rows < max_context && (cache_rows % 32) != 0)
            throw std::invalid_argument("kv_store_rot: kivi ring rows must be a multiple of 32");
        kv_store_kivi(k_cache, v_cache, k, v, tokens, pos0, kv_heads, head_dim, rows,
                      v_bits == 132 ? 1 : 2, stream);
        return;
    }
    switch (head_dim) {
    case 32:
        dispatch_kv_store_rot<1>(k_bits, v_bits, k_cache, v_cache, k, v, tokens, pos0,
                                 kv_heads, max_context, cache_rows, stream, q, q_heads);
        break;
    case 64:
        dispatch_kv_store_rot<2>(k_bits, v_bits, k_cache, v_cache, k, v, tokens, pos0,
                                 kv_heads, max_context, cache_rows, stream, q, q_heads);
        break;
    case 128:
        dispatch_kv_store_rot<4>(k_bits, v_bits, k_cache, v_cache, k, v, tokens, pos0,
                                 kv_heads, max_context, cache_rows, stream, q, q_heads);
        break;
    case 256:
        dispatch_kv_store_rot<8>(k_bits, v_bits, k_cache, v_cache, k, v, tokens, pos0,
                                 kv_heads, max_context, cache_rows, stream, q, q_heads);
        break;
    case 512:
        dispatch_kv_store_rot<16>(k_bits, v_bits, k_cache, v_cache, k, v, tokens, pos0,
                                  kv_heads, max_context, cache_rows, stream, q, q_heads);
        break;
    default:
        throw std::invalid_argument("kv_store_rot: unsupported head_dim");
    }
}

void attention_gqa_rot_f32(int k_bits, int v_bits, const float* q,
                           const std::uint8_t* k_cache, const std::uint8_t* v_cache,
                           int tokens, int pos0, int max_context, int q_heads, int kv_heads,
                           int head_dim, float* out, hipStream_t stream, float score_scale,
                           int window, int cache_rows, float* split_state, int split_chunks, const int* pos_dev) {
    if (tokens <= 0) return;
    if ((k_bits == 48 || v_bits == 48) && !(k_bits == 48 && v_bits == 48))
        throw std::invalid_argument("attention_gqa_rot_f32: saw-int4 requires both K and V");
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    if (k_bits == 130 && (v_bits == 131 || v_bits == 132)) {
        if (cache_rows > 0 && cache_rows < max_context && (cache_rows % 32) != 0)
            throw std::invalid_argument(
                "attention_gqa_rot_f32: kivi ring rows must be a multiple of 32");
        const int v_tier = v_bits == 132 ? 1 : 2;
        if (split_state != nullptr && split_chunks > 1 && tokens <= 8) {
            const int span_rows =
                window > 0 ? std::min(pos0 + tokens, window) : (pos0 + tokens);
            const int chunks = std::min(split_chunks, std::max(1, span_rows / 1024));
            if (chunks > 1) {
                bool handled = true;
                switch (head_dim) {
                case 32:
                    dispatch_attention_gqa_kivi_split<1>(
                        v_tier, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                        kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                        stream);
                    break;
                case 64:
                    dispatch_attention_gqa_kivi_split<2>(
                        v_tier, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                        kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                        stream);
                    break;
                case 128:
                    dispatch_attention_gqa_kivi_split<4>(
                        v_tier, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                        kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                        stream);
                    break;
                case 256:
                    dispatch_attention_gqa_kivi_split<8>(
                        v_tier, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                        kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                        stream);
                    break;
                case 512:
                    dispatch_attention_gqa_kivi_split<16>(
                        v_tier, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                        kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                        stream);
                    break;
                default:
                    handled = false;
                    break;
                }
                if (handled) return;
            }
        }
        attention_gqa_kivi_packed_f32(q, k_cache, v_cache, tokens, pos0, max_context,
                                      q_heads, kv_heads, head_dim, out, stream, score_scale,
                                      window, cache_rows, v_tier);
        return;
    }
    // Split-KV decode: only short token batches with a long causal span benefit, and only
    // the simple ROT formats have a split instantiation (others fall through unchanged).
    if (split_state != nullptr && split_chunks > 1 && tokens <= 8) {
        const int span_rows = window > 0 ? std::min(pos0 + tokens, window) : (pos0 + tokens);
        const int chunks = std::min(split_chunks, std::max(1, span_rows / 1024));
        if (chunks > 1) {
            bool handled = false;
            switch (head_dim) {
            case 32:
                handled = dispatch_attention_gqa_rot_split<1>(
                    k_bits, v_bits, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                    kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                    stream);
                break;
            case 64:
                handled = dispatch_attention_gqa_rot_split<2>(
                    k_bits, v_bits, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                    kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                    stream);
                break;
            case 128:
                handled = dispatch_attention_gqa_rot_split<4>(
                    k_bits, v_bits, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                    kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                    stream);
                break;
            case 256:
                handled = dispatch_attention_gqa_rot_split<8>(
                    k_bits, v_bits, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                    kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                    stream);
                break;
            case 512:
                handled = dispatch_attention_gqa_rot_split<16>(
                    k_bits, v_bits, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                    kv_heads, out, score_scale, window, cache_rows, chunks, split_state,
                    stream);
                break;
            default:
                break;
            }
            if (handled) return;
        }
    }
    switch (head_dim) {
    case 32:
        dispatch_attention_gqa_rot<1>(k_bits, v_bits, q, k_cache, v_cache, tokens, pos0,
                                      max_context, q_heads, kv_heads, out, score_scale,
                                      window, cache_rows, stream);
        break;
    case 64:
        dispatch_attention_gqa_rot<2>(k_bits, v_bits, q, k_cache, v_cache, tokens, pos0,
                                      max_context, q_heads, kv_heads, out, score_scale,
                                      window, cache_rows, stream);
        break;
    case 128:
        dispatch_attention_gqa_rot<4>(k_bits, v_bits, q, k_cache, v_cache, tokens, pos0,
                                      max_context, q_heads, kv_heads, out, score_scale,
                                      window, cache_rows, stream);
        break;
    case 256:
        dispatch_attention_gqa_rot<8>(k_bits, v_bits, q, k_cache, v_cache, tokens, pos0,
                                      max_context, q_heads, kv_heads, out, score_scale,
                                      window, cache_rows, stream);
        break;
    case 512:
        dispatch_attention_gqa_rot<16>(k_bits, v_bits, q, k_cache, v_cache, tokens, pos0,
                                       max_context, q_heads, kv_heads, out, score_scale,
                                       window, cache_rows, stream);
        break;
    default:
        throw std::invalid_argument("attention_gqa_rot_f32: unsupported head_dim");
    }
}

void attention_gqa_rot_stream_chunk_f32(
    int k_bits, int v_bits, const float* q, const std::uint8_t* k_stage,
    const std::uint8_t* v_stage, int stage_rows, int tokens, int q_pos0, int chunk_pos0,
    int chunk_rows, int q_heads, int kv_heads, int head_dim, float* state_m,
    float* state_l, float* state_acc, bool reset, hipStream_t stream, float score_scale) {
    if (tokens <= 0 || chunk_rows <= 0) return;
    if (stage_rows < chunk_rows || stage_rows <= 0)
        throw std::invalid_argument(
            "attention_gqa_rot_stream_chunk_f32: stage_rows must be >= chunk_rows");
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    switch (head_dim) {
    case 32:
        dispatch_attention_gqa_rot_stream_chunk<1>(
            k_bits, v_bits, q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0,
            chunk_rows, q_heads, kv_heads, score_scale, state_m, state_l, state_acc, reset,
            stream);
        break;
    case 64:
        dispatch_attention_gqa_rot_stream_chunk<2>(
            k_bits, v_bits, q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0,
            chunk_rows, q_heads, kv_heads, score_scale, state_m, state_l, state_acc, reset,
            stream);
        break;
    case 128:
        dispatch_attention_gqa_rot_stream_chunk<4>(
            k_bits, v_bits, q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0,
            chunk_rows, q_heads, kv_heads, score_scale, state_m, state_l, state_acc, reset,
            stream);
        break;
    case 256:
        dispatch_attention_gqa_rot_stream_chunk<8>(
            k_bits, v_bits, q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0,
            chunk_rows, q_heads, kv_heads, score_scale, state_m, state_l, state_acc, reset,
            stream);
        break;
    case 512:
        dispatch_attention_gqa_rot_stream_chunk<16>(
            k_bits, v_bits, q, k_stage, v_stage, stage_rows, tokens, q_pos0, chunk_pos0,
            chunk_rows, q_heads, kv_heads, score_scale, state_m, state_l, state_acc, reset,
            stream);
        break;
    default:
        throw std::invalid_argument(
            "attention_gqa_rot_stream_chunk_f32: unsupported head_dim");
    }
}

void attention_gqa_rot_stream_finalize_f32(const float* state_m, const float* state_l,
                                           const float* state_acc, int tokens, int q_heads,
                                           int head_dim, float* out, hipStream_t stream,
                                           bool rotate) {
    if (tokens <= 0) return;
    switch (head_dim) {
    case 32:
        launch_attention_gqa_rot_stream_finalize<1>(state_m, state_l, state_acc, tokens,
                                                    q_heads, out, rotate, stream);
        break;
    case 64:
        launch_attention_gqa_rot_stream_finalize<2>(state_m, state_l, state_acc, tokens,
                                                    q_heads, out, rotate, stream);
        break;
    case 128:
        launch_attention_gqa_rot_stream_finalize<4>(state_m, state_l, state_acc, tokens,
                                                    q_heads, out, rotate, stream);
        break;
    case 256:
        launch_attention_gqa_rot_stream_finalize<8>(state_m, state_l, state_acc, tokens,
                                                    q_heads, out, rotate, stream);
        break;
    case 512:
        launch_attention_gqa_rot_stream_finalize<16>(state_m, state_l, state_acc, tokens,
                                                     q_heads, out, rotate, stream);
        break;
    default:
        throw std::invalid_argument(
            "attention_gqa_rot_stream_finalize_f32: unsupported head_dim");
    }
}

void attention_gqa_bf16_stream_chunk_f32(
    const float* q, const std::uint16_t* k_stage, const std::uint16_t* v_stage, int tokens,
    int q_pos0, int chunk_pos0, int chunk_rows, int q_heads, int kv_heads, int head_dim,
    float* state_m, float* state_l, float* state_acc, bool reset, hipStream_t stream,
    float score_scale) {
    if (tokens <= 0 || chunk_rows <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const unsigned grid = static_cast<unsigned>(tokens * q_heads);
    auto launch = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        const std::uint64_t read_bytes =
            std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(chunk_rows) * kv_heads * head_dim * 4ull;
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "attention_gqa_bf16_stream_chunk_kernel", grid, 1, 1, 128, 1, 1, 0, read_bytes,
            std::uint64_t(tokens) * q_heads * head_dim * 4ull);
        attention_gqa_bf16_stream_chunk_kernel<R><<<grid, 128, 0, stream>>>(
            q, k_stage, v_stage, tokens, q_pos0, chunk_pos0, chunk_rows, q_heads, kv_heads,
            score_scale, state_m, state_l, state_acc, reset ? 1 : 0, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    };
    switch (head_dim) {
    case 32: launch(std::integral_constant<int, 1>{}); break;
    case 64: launch(std::integral_constant<int, 2>{}); break;
    case 128: launch(std::integral_constant<int, 4>{}); break;
    case 256: launch(std::integral_constant<int, 8>{}); break;
    case 512: launch(std::integral_constant<int, 16>{}); break;
    default:
        throw std::invalid_argument(
            "attention_gqa_bf16_stream_chunk_f32: unsupported head_dim");
    }
}

void attention_gqa_bf16_stream_finalize_f32(
    const float* state_m, const float* state_l, const float* state_acc, int tokens, int q_heads,
    int head_dim, float* out, hipStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * q_heads);
    auto launch = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "attention_gqa_bf16_stream_finalize_kernel", grid, 1, 1, 32, 1, 1, 0,
            std::uint64_t(tokens) * q_heads * head_dim * 20ull,
            std::uint64_t(tokens) * q_heads * head_dim * 4ull);
        attention_gqa_bf16_stream_finalize_kernel<R><<<grid, 32, 0, stream>>>(
            state_m, state_l, state_acc, tokens, q_heads, out, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    };
    switch (head_dim) {
    case 32: launch(std::integral_constant<int, 1>{}); break;
    case 64: launch(std::integral_constant<int, 2>{}); break;
    case 128: launch(std::integral_constant<int, 4>{}); break;
    case 256: launch(std::integral_constant<int, 8>{}); break;
    case 512: launch(std::integral_constant<int, 16>{}); break;
    default:
        throw std::invalid_argument(
            "attention_gqa_bf16_stream_finalize_f32: unsupported head_dim");
    }
}

void kv_store_rot4(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                   const float* v, int tokens, int pos0, int kv_heads, int head_dim,
                   int max_context, hipStream_t stream, int cache_rows) {
    kv_store_rot(4, 4, k_cache, v_cache, k, v, tokens, pos0, kv_heads, head_dim, max_context,
                 stream, cache_rows);
}

void attention_gqa_rot4_f32(const float* q, const std::uint8_t* k_cache,
                            const std::uint8_t* v_cache, int tokens, int pos0,
                            int max_context, int q_heads, int kv_heads, int head_dim,
                            float* out, hipStream_t stream, float score_scale, int window,
                            int cache_rows) {
    attention_gqa_rot_f32(4, 4, q, k_cache, v_cache, tokens, pos0, max_context, q_heads,
                          kv_heads, head_dim, out, stream, score_scale, window, cache_rows);
}

void kv_store_paged_bf16(const std::uint64_t* page_table, const float* k, const float* v,
                         int tokens, int pos0, int kv_heads, int head_dim, int tpp,
                         int max_context, hipStream_t stream) {
    if (tokens <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * kv_heads * head_dim;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_paged_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
    kv_store_paged_kernel<<<blocks, 256, 0, stream>>>(
        page_table, k, v, tokens, pos0, kv_heads, head_dim, tpp, max_context, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void attention_gqa_paged_f32(const float* q, const std::uint64_t* page_table, int tokens,
                             int pos0, int q_heads, int kv_heads, int head_dim, int tpp,
                             float* out, hipStream_t stream, float score_scale, int window) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_paged_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim * 4ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    attention_gqa_paged_kernel<<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, page_table, tokens, pos0, q_heads, kv_heads, head_dim, tpp, out, score_scale,
        window, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void kv_store_paged_page_bf16(const std::uint64_t* page_table, const float* k, const float* v,
                              int tokens, int pos0, int kv_heads, int head_dim, int tpp,
                              int max_context, int cache_rows, hipStream_t stream) {
    if (tokens <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * kv_heads * head_dim;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "kv_store_paged_page_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
    kv_store_paged_page_kernel<<<blocks, 256, 0, stream>>>(
        page_table, k, v, tokens, pos0, kv_heads, head_dim, tpp, max_context, cache_rows,
        ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void attention_gqa_paged_page_f32(const float* q, const std::uint64_t* page_table,
                                  int tokens, int pos0, int q_heads, int kv_heads,
                                  int head_dim, int tpp, float* out, hipStream_t stream,
                                  float score_scale, int window, int cache_rows) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attention_gqa_paged_page_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim * 4ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    attention_gqa_paged_page_kernel<<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, page_table, tokens, pos0, q_heads, kv_heads, head_dim, tpp, out, score_scale,
        window, cache_rows, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void kv_store_paged_rows_bf16(const std::uint64_t* const* page_tables, const int* positions,
                              int rows, const float* k, const float* v, int kv_heads,
                              int head_dim, int tpp, int max_context, int cache_rows,
                              hipStream_t stream) {
    if (rows <= 0) return;
    const std::size_t row_elems =
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim);
    for (int r0 = 0; r0 < rows; r0 += 32) {
        const int chunk = std::min(32, rows - r0);
        PageTableRows32 tp{};
        IntRows32 rp{};
        for (int i = 0; i < chunk; ++i) {
            tp.p[i] = page_tables[r0 + i];
            rp.p[i] = positions[r0 + i];
        }
        const std::int64_t total = std::int64_t(chunk) * kv_heads * head_dim;
        const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "kv_store_paged_rows_kernel", blocks, 1, 1, 256, 1, 1, 0,
            std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
        kv_store_paged_rows_kernel<<<blocks, 256, 0, stream>>>(
            tp, rp, k + std::size_t(r0) * row_elems, v + std::size_t(r0) * row_elems, chunk,
            kv_heads, head_dim, tpp, max_context, cache_rows, ts.slot, ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    }
}

void attention_gqa_paged_rows_f32(const float* q, const std::uint64_t* const* page_tables,
                                  int rows, const int* positions, int q_heads, int kv_heads,
                                  int head_dim, int tpp, float* out, hipStream_t stream,
                                  float score_scale, int window, int cache_rows) {
    if (rows <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    const std::size_t row_elems =
        static_cast<std::size_t>(q_heads) * static_cast<std::size_t>(head_dim);
    for (int r0 = 0; r0 < rows; r0 += 32) {
        const int chunk = std::min(32, rows - r0);
        PageTableRows32 tp{};
        IntRows32 rp{};
        std::uint64_t max_pos = 0;
        for (int i = 0; i < chunk; ++i) {
            tp.p[i] = page_tables[r0 + i];
            rp.p[i] = positions[r0 + i];
            if (rp.p[i] > 0) max_pos = std::max(max_pos, static_cast<std::uint64_t>(rp.p[i]));
        }
        const unsigned blocks = static_cast<unsigned>(chunk * q_heads);
        auto ts = ::rocminfer::detail::trace_begin_kernel(
            "attention_gqa_paged_rows_kernel", blocks, 1, 1, 128, 1, 1,
            static_cast<unsigned>(smem),
            std::uint64_t(chunk) * q_heads * head_dim * 4ull +
                std::uint64_t(chunk) * (max_pos + 1) * kv_heads * head_dim * 4ull,
            std::uint64_t(chunk) * q_heads * head_dim * 4ull);
        attention_gqa_paged_rows_kernel<<<blocks, 128, smem, stream>>>(
            q + std::size_t(r0) * row_elems, tp, rp, chunk, q_heads, kv_heads, head_dim, tpp,
            out + std::size_t(r0) * row_elems, score_scale, window, cache_rows, ts.slot,
            ts.block_end);
        ::rocminfer::detail::trace_end_kernel();
        ROCMINFER_HIP_CHECK(hipGetLastError());
    }
}

void attn_gate_softplus_mul_f32(float* out, const float* gate, int tokens, int heads,
                                int head_dim, hipStream_t stream) {
    if (tokens <= 0 || heads <= 0 || head_dim <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * heads);
    const std::uint64_t bytes = std::uint64_t(tokens) * heads * head_dim * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "attn_gate_softplus_mul_kernel", grid, 1, 1, 128, 1, 1, 0, bytes, bytes);
    attn_gate_softplus_mul_kernel<<<grid, 128, 0, stream>>>(out, gate, tokens, heads, head_dim,
                                                            ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void attn_gate_sigmoid_mul_f32(float* out, const float* gate, int n, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned grid = static_cast<unsigned>((n + 255) / 256);
    const std::uint64_t bytes = std::uint64_t(n) * 8ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel("attn_gate_sigmoid_mul_kernel", grid, 1,
                                                       1, 256, 1, 1, 0, bytes, bytes);
    attn_gate_sigmoid_mul_kernel<<<grid, 256, 0, stream>>>(out, gate, n, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void attn_gate_sigmoid_head_mul_f32(float* out, const float* gate, int tokens, int heads,
                                     int head_dim, hipStream_t stream) {
    if (tokens <= 0 || heads <= 0 || head_dim <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * heads);
    const std::uint64_t bytes = std::uint64_t(tokens) * heads * head_dim * 4ull;
    auto ts = ::rocminfer::detail::trace_begin_kernel("attn_gate_sigmoid_head_mul_kernel",
                                                       grid, 1, 1, 128, 1, 1, 0, bytes, bytes);
    attn_gate_sigmoid_head_mul_kernel<<<grid, 128, 0, stream>>>(out, gate, tokens, heads,
                                                                 head_dim, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void route_sigmoid_topk_f32(const float* logits, const float* bias, int tokens, int n_experts,
                            int top_k, bool normalize, float scale, std::int32_t* out_ids,
                            float* out_weights, hipStream_t stream) {
    if (tokens <= 0) return;
    if (n_experts > 512)
        throw std::invalid_argument("ggml::route_sigmoid_topk_f32: >512 experts not supported");
    const unsigned blocks = static_cast<unsigned>((tokens + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "route_sigmoid_topk_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * n_experts * 8ull,
        std::uint64_t(tokens) * top_k * 8ull);
    route_sigmoid_topk_kernel<<<blocks, 256, 0, stream>>>(
        logits, bias, tokens, n_experts, top_k, normalize, scale, out_ids, out_weights, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void route_topk_f32(const float* logits, int tokens, int n_experts, int top_k, bool normalize,
                    std::int32_t* out_ids, float* out_weights, hipStream_t stream) {
    if (tokens <= 0) return;
    if (n_experts > 512)
        throw std::invalid_argument("ggml::route_topk_f32: >512 experts not supported");
    const unsigned blocks = static_cast<unsigned>((tokens + 7) / 8);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "route_topk_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * n_experts * 4ull,
        std::uint64_t(tokens) * top_k * 8ull);
    const int local = (n_experts + 31) / 32;
    if (local <= 1) {
        route_topk_kernel<1><<<blocks, 256, 0, stream>>>(logits, tokens, n_experts, top_k,
                                                         normalize, out_ids, out_weights,
                                                         ts.slot, ts.block_end);
    } else if (local <= 2) {
        route_topk_kernel<2><<<blocks, 256, 0, stream>>>(logits, tokens, n_experts, top_k,
                                                         normalize, out_ids, out_weights,
                                                         ts.slot, ts.block_end);
    } else if (local <= 4) {
        route_topk_kernel<4><<<blocks, 256, 0, stream>>>(logits, tokens, n_experts, top_k,
                                                         normalize, out_ids, out_weights,
                                                         ts.slot, ts.block_end);
    } else if (local <= 8) {
        route_topk_kernel<8><<<blocks, 256, 0, stream>>>(logits, tokens, n_experts, top_k,
                                                         normalize, out_ids, out_weights,
                                                         ts.slot, ts.block_end);
    } else if (local <= 10) {
        route_topk_kernel<10><<<blocks, 256, 0, stream>>>(logits, tokens, n_experts, top_k,
                                                          normalize, out_ids, out_weights,
                                                          ts.slot, ts.block_end);
    } else {
        route_topk_kernel<16><<<blocks, 256, 0, stream>>>(logits, tokens, n_experts, top_k,
                                                          normalize, out_ids, out_weights,
                                                          ts.slot, ts.block_end);
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void moe_scatter_add_f32(float* dst, const float* src, const std::int32_t* token_ids,
                         const float* weights, int count, int width, hipStream_t stream) {
    if (count <= 0) return;
    const std::int64_t total = std::int64_t(count) * width;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "moe_scatter_add_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 8ull,
        std::uint64_t(total) * 4ull);
    moe_scatter_add_kernel<<<blocks, 256, 0, stream>>>(dst, src, token_ids, weights, count,
                                                       width, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

// 32-lane warp: one expert id per lane, atomic increment into the 32-bit histogram.
// Bounded to n_experts entries; launched as a single warp for 1-token decode and
// once per token-block for prefill chunks. No host sync.
__global__ void route_histogram_kernel(const std::int32_t* __restrict__ ids, int count,
                                       int n_experts, std::uint32_t* __restrict__ counts) {
    const int idx = int(blockIdx.x) * 32 + int(threadIdx.x);
    if (idx >= count) return;
    const int e = ids[idx];
    if (e >= 0 && e < n_experts) atomicAdd(&counts[e], 1u);
}

void route_histogram_i32(const std::int32_t* ids, int count, int n_experts,
                         std::uint32_t* counts, hipStream_t stream) {
    if (!ids || !counts || count <= 0 || n_experts <= 0) return;
    const unsigned blocks = static_cast<unsigned>((count + 31) / 32);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "route_histogram_kernel", blocks, 1, 1, 32, 1, 1, 0,
        std::uint64_t(count) * 4ull, std::uint64_t(count) * 4ull);
    route_histogram_kernel<<<blocks, 32, 0, stream>>>(ids, count, n_experts, counts);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void gather_rows_f32(const float* src, const std::int32_t* row_ids, int count, int width,
                     float* dst, hipStream_t stream) {
    if (count <= 0) return;
    const std::int64_t total = std::int64_t(count) * width;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "gather_rows_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 8ull,
        std::uint64_t(total) * 4ull);
    gather_rows_kernel<<<blocks, 256, 0, stream>>>(src, row_ids, count, width, dst, ts.slot,
                                                   ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void row_store_bf16(std::uint16_t* dst, const float* src, int tokens, int pos0, int width,
                    int max_context, hipStream_t stream) {
    if (tokens <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * width;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "row_store_bf16_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 4ull,
        std::uint64_t(total) * 2ull);
    row_store_bf16_kernel<<<blocks, 256, 0, stream>>>(dst, src, tokens, pos0, width, max_context,
                                                      ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

void mla_absorb_q4k(const void* kv_b_dev, int tokens, int heads, int nope_dim, int kv_rank,
                    int rope_dim, const float* q_proj, int q_row_stride, int head_dim_q,
                    float* q_cat, hipStream_t stream) {
    if (tokens <= 0) return;
    const char* nt_env = std::getenv("ROCMINFER_RDNA2_MLA_ABSORB_NT");
    int nt = nt_env ? std::atoi(nt_env) : 4;
    if (nt != 1 && nt != 4 && nt != 8) nt = 4;
    if (nt == 8 && tokens < 8) nt = tokens >= 4 ? 4 : 1;
    if (nt == 4 && tokens < 4) nt = 1;
    dim3 grid(static_cast<unsigned>((tokens + nt - 1) / nt), static_cast<unsigned>(heads), 1);
    const int smem = (8 * 512 + nt * 256) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "mla_absorb_q4k_kernel", grid.x, grid.y, 1, 256, 1, 1, static_cast<unsigned>(smem),
        std::uint64_t(tokens) * heads * std::uint64_t(nope_dim) * 288ull,
        std::uint64_t(tokens) * heads * std::uint64_t(kv_rank + rope_dim) * 4ull);
    if (nt == 8) {
        mla_absorb_q4k_kernel<8><<<grid, 256, smem, stream>>>(
            static_cast<const std::uint8_t*>(kv_b_dev), tokens, heads, nope_dim, kv_rank,
            rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, ts.slot, ts.block_end);
    } else if (nt == 4) {
        mla_absorb_q4k_kernel<4><<<grid, 256, smem, stream>>>(
            static_cast<const std::uint8_t*>(kv_b_dev), tokens, heads, nope_dim, kv_rank,
            rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, ts.slot, ts.block_end);
    } else {
        mla_absorb_q4k_kernel<1><<<grid, 256, smem, stream>>>(
            static_cast<const std::uint8_t*>(kv_b_dev), tokens, heads, nope_dim, kv_rank,
            rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, ts.slot, ts.block_end);
    }
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

namespace {
template <std::uint32_t Type>
void launch_mla_absorb_block32(const std::uint8_t* wk_b, int tokens, int heads, int nope_dim,
                               int kv_rank, int rope_dim, const float* q_proj, int q_row_stride,
                               int head_dim_q, float* q_cat, hipStream_t stream) {
    dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads), 1);
    const int smem = nope_dim * int(sizeof(float));
    constexpr int kBB = BlockBytes<Type>::value;
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "mla_absorb_block32", grid.x, grid.y, 1, 256, 1, 1, static_cast<unsigned>(smem),
        std::uint64_t(tokens) * heads * std::uint64_t(kv_rank) * (nope_dim / 32) * kBB,
        std::uint64_t(tokens) * heads * std::uint64_t(kv_rank + rope_dim) * 4ull);
    mla_absorb_block32_kernel<Type><<<grid, 256, smem, stream>>>(
        wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q,
        q_cat, ts.slot, ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}
} // namespace

void mla_absorb_wk_f32(std::uint32_t type, const void* wk_b_dev, int tokens, int heads,
                       int nope_dim, int kv_rank, int rope_dim, const float* q_proj,
                       int q_row_stride, int head_dim_q, float* q_cat, hipStream_t stream) {
    if (tokens <= 0) return;
    if ((nope_dim & 31) != 0)
        throw std::invalid_argument("mla_absorb_wk_f32: nope_dim must be a multiple of 32");
    const auto* wk_b = static_cast<const std::uint8_t*>(wk_b_dev);
    switch (type) {
    case kQ4_0: launch_mla_absorb_block32<kQ4_0>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ4_1: launch_mla_absorb_block32<kQ4_1>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ5_0: launch_mla_absorb_block32<kQ5_0>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ5_1: launch_mla_absorb_block32<kQ5_1>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ8_0: launch_mla_absorb_block32<kQ8_0>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ4_0_ROCMFP4: launch_mla_absorb_block32<kQ4_0_ROCMFP4>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ4_0_ROCMFP4_FAST: launch_mla_absorb_block32<kQ4_0_ROCMFP4_FAST>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ6_0_ROCMFPX: launch_mla_absorb_block32<kQ6_0_ROCMFPX>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ8_0_ROCMFPX: launch_mla_absorb_block32<kQ8_0_ROCMFPX>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ3_0_ROCMFPX: launch_mla_absorb_block32<kQ3_0_ROCMFPX>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ2_0_ROCMFPX: launch_mla_absorb_block32<kQ2_0_ROCMFPX>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kQ4_0_ROCMI4: launch_mla_absorb_block32<kQ4_0_ROCMI4>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kIQ4_NL: launch_mla_absorb_block32<kIQ4_NL>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    case kMXFP4: launch_mla_absorb_block32<kMXFP4>(wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q, q_cat, stream); return;
    default:
        throw std::invalid_argument("mla_absorb_wk_f32: unsupported weight type " +
                                    std::to_string(type));
    }
}

void mla_attention_f32(const float* q_cat, const std::uint16_t* k_cache, int tokens, int pos0,
                       int max_context, int heads, int qk_dim, int v_dim, float score_scale,
                       float* out, hipStream_t stream, float* split_state, int split_chunks) {
    (void)max_context;
    if (tokens <= 0) return;
    // Head-shared MLA removes the per-head re-read of the same latent KV rows. It is enabled
    // for prefill by default; decode keeps the 4-warp position-split kernel for parallelism
    // unless ROCMINFER_RDNA2_MLA_SHARE=1 forces the shared variant.
    const char* share_env = std::getenv("ROCMINFER_RDNA2_MLA_SHARE");
    const bool force_off = share_env != nullptr && std::strcmp(share_env, "0") == 0;
    const bool force_decode_shared =
        share_env != nullptr && std::strcmp(share_env, "decode") == 0;
    const bool use_shared =
        !force_off && !force_decode_shared && (share_env != nullptr || tokens >= 8);
    if (use_shared && heads > 0 && qk_dim > 0 && v_dim > 0 && qk_dim <= 576 &&
        v_dim <= 512) {
        const char* heads_env = std::getenv("ROCMINFER_RDNA2_MLA_HEADS");
        const int want_heads = heads_env ? std::atoi(heads_env) : 8;
        const int hpb = want_heads <= 4 ? 4 : 8;
        const int groups = (heads + hpb - 1) / hpb;
        const int blocks = tokens * groups;
        const int smem = 2 * 576 * int(sizeof(float));
        const std::uint64_t wbytes =
            std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(qk_dim) * 4ull +
            std::uint64_t(groups) *
                (std::uint64_t(tokens) * std::uint64_t(pos0 + 1) +
                 std::uint64_t(tokens) * std::uint64_t(tokens - 1) / 2) *
                std::uint64_t(qk_dim) * 2ull;
        if (hpb == 4) {
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "mla_attention_shared_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
                static_cast<unsigned>(smem), wbytes,
                std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(v_dim) * 4ull);
            mla_attention_shared_kernel<4><<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
                q_cat, k_cache, tokens, pos0, max_context, heads, qk_dim, v_dim, score_scale,
                out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        } else {
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "mla_attention_shared_kernel", static_cast<unsigned>(blocks), 1, 1, 256, 1, 1,
                static_cast<unsigned>(smem), wbytes,
                std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(v_dim) * 4ull);
            mla_attention_shared_kernel<8><<<static_cast<unsigned>(blocks), 256, smem, stream>>>(
                q_cat, k_cache, tokens, pos0, max_context, heads, qk_dim, v_dim, score_scale,
                out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        }
        ROCMINFER_HIP_CHECK(hipGetLastError());
        return;
    }
    const char* decode_env = std::getenv("ROCMINFER_RDNA2_MLA_DECODE_SHARE");
    const bool decode_shared_allowed =
        !force_off && (decode_env != nullptr ? std::strcmp(decode_env, "0") != 0 : true);
    if (!use_shared &&
        (force_decode_shared || (tokens < 8 && decode_shared_allowed)) && heads > 0 &&
        qk_dim > 0 && v_dim > 0 && qk_dim <= 576 && v_dim <= 512) {
        const char* dh_env = std::getenv("ROCMINFER_RDNA2_MLA_DECODE_HEADS");
        const int want_dh = dh_env ? std::atoi(dh_env) : 4;
        const int hpb = want_dh <= 2 ? 2 : 4;
        const int groups = (heads + hpb - 1) / hpb;
        // Split-KV: decode has only tokens * groups blocks (4 for DeepSeek-V2-Lite), far
        // below the 40-CU grid. Split the 4-position iterations across `chunks` blocks and
        // merge deterministically. Keep at least two iterations per block so the extra
        // launches do not cost more than the parallelism they add.
        const char* split_env = std::getenv("ROCMINFER_RDNA2_MLA_DECODE_SPLIT");
        int chunks = 1;
        if (split_state != nullptr && split_chunks > 1) {
            const int env_want = split_env ? std::atoi(split_env) : split_chunks;
            const int want = std::min(env_want, split_chunks);
            const int max_iters = ((pos0 + tokens - 1) + 4) / 4;
            if (want > 1 && max_iters >= 4)
                chunks = std::min(want, std::max(1, max_iters / 2));
        }
        const int blocks = tokens * groups * chunks;
        const int smem =
            (2 * 4 * 576 + 2 * hpb * 4 + hpb * 4 * 512) * int(sizeof(float));
        const std::uint64_t wbytes =
            std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(qk_dim) * 4ull +
            std::uint64_t(groups) *
                (std::uint64_t(tokens) * std::uint64_t(pos0 + 1) +
                 std::uint64_t(tokens) * std::uint64_t(tokens - 1) / 2) *
                std::uint64_t(qk_dim) * 2ull;
        const std::uint64_t state_bytes = chunks > 1
            ? std::uint64_t(tokens) * std::uint64_t(groups) *
                  std::uint64_t(chunks) * std::uint64_t(hpb) *
                  std::uint64_t(2 + v_dim) * 4ull
            : 0ull;
        const char* kname = chunks > 1 ? "mla_attention_decode_split_kernel"
                                        : "mla_attention_decode_shared_kernel";
        if (hpb == 2) {
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                kname, static_cast<unsigned>(blocks), 1, 1, 256, 1, 1,
                static_cast<unsigned>(smem), wbytes + state_bytes,
                std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(v_dim) * 4ull);
            mla_attention_decode_shared_kernel<2>
                <<<static_cast<unsigned>(blocks), 256, smem, stream>>>(
                    q_cat, k_cache, tokens, pos0, max_context, heads, qk_dim, v_dim,
                    score_scale, chunks, split_state, out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        } else {
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                kname, static_cast<unsigned>(blocks), 1, 1, 512, 1, 1,
                static_cast<unsigned>(smem), wbytes + state_bytes,
                std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(v_dim) * 4ull);
            mla_attention_decode_shared_kernel<4>
                <<<static_cast<unsigned>(blocks), 512, smem, stream>>>(
                    q_cat, k_cache, tokens, pos0, max_context, heads, qk_dim, v_dim,
                    score_scale, chunks, split_state, out, ts.slot, ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        }
        if (chunks > 1) {
            const unsigned mblocks = static_cast<unsigned>(tokens * heads);
            auto ts = ::rocminfer::detail::trace_begin_kernel(
                "mla_attention_decode_merge_kernel", mblocks, 1, 1, 32, 1, 1, 0, state_bytes,
                std::uint64_t(tokens) * std::uint64_t(heads) * std::uint64_t(v_dim) * 4ull);
            mla_attention_decode_merge_kernel<<<mblocks, 32, 0, stream>>>(
                split_state, tokens, groups, chunks, heads, hpb, v_dim, out, ts.slot,
                ts.block_end);
            ::rocminfer::detail::trace_end_kernel();
        }
        ROCMINFER_HIP_CHECK(hipGetLastError());
        return;
    }
    const int blocks = tokens * heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::rocminfer::detail::trace_begin_kernel(
        "mla_attention_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * (heads * qk_dim + std::uint64_t(pos0 + 1 + tokens / 2) * qk_dim) * 4ull,
        std::uint64_t(tokens) * heads * v_dim * 4ull);
    mla_attention_kernel<<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q_cat, k_cache, tokens, pos0, max_context, heads, qk_dim, v_dim, score_scale, out, ts.slot,
        ts.block_end);
    ::rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}


void gather_dequant_rows_f32(std::uint32_t type, const void* src_dev, const int* row_ids_dev, int rows_total, int count, int row_elems,
                      float* out, hipStream_t stream) {
    if (count <= 0) return;
    switch (type) {
    case kF32: launch_gather_dequant_rows<kF32>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kF16: launch_gather_dequant_rows<kF16>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kBF16: launch_gather_dequant_rows<kBF16>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ4_0: launch_gather_dequant_rows<kQ4_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ4_1: launch_gather_dequant_rows<kQ4_1>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ5_0: launch_gather_dequant_rows<kQ5_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ5_1: launch_gather_dequant_rows<kQ5_1>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ8_0: launch_gather_dequant_rows<kQ8_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ4_NL: launch_gather_dequant_rows<kIQ4_NL>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ2_K: launch_gather_dequant_rows<kQ2_K>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ3_K: launch_gather_dequant_rows<kQ3_K>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ4_K: launch_gather_dequant_rows<kQ4_K>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ4_K_NATIVE: launch_gather_dequant_rows<kQ4_K_NATIVE>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ5_K: launch_gather_dequant_rows<kQ5_K>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ6_K: launch_gather_dequant_rows<kQ6_K>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ2_XXS: launch_gather_dequant_rows<kIQ2_XXS>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ2_XS: launch_gather_dequant_rows<kIQ2_XS>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ3_XXS: launch_gather_dequant_rows<kIQ3_XXS>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ1_S: launch_gather_dequant_rows<kIQ1_S>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ3_S: launch_gather_dequant_rows<kIQ3_S>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ2_S: launch_gather_dequant_rows<kIQ2_S>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ4_XS: launch_gather_dequant_rows<kIQ4_XS>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ1_M: launch_gather_dequant_rows<kIQ1_M>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kTQ1_0: launch_gather_dequant_rows<kTQ1_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kTQ2_0: launch_gather_dequant_rows<kTQ2_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ2_0: launch_gather_dequant_rows<kQ2_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kPQ2_0: launch_gather_dequant_rows<kPQ2_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kPTQ1_0: launch_gather_dequant_rows<kPTQ1_0>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ2_XXS_128: launch_gather_dequant_rows<kIQ2_XXS_128>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kIQ2_XS_128: launch_gather_dequant_rows<kIQ2_XS_128>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ4_0_ROCMFP4: launch_gather_dequant_rows<kQ4_0_ROCMFP4>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ4_0_ROCMFP4_FAST: launch_gather_dequant_rows<kQ4_0_ROCMFP4_FAST>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ6_0_ROCMFPX: launch_gather_dequant_rows<kQ6_0_ROCMFPX>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ8_0_ROCMFPX: launch_gather_dequant_rows<kQ8_0_ROCMFPX>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ3_0_ROCMFPX: launch_gather_dequant_rows<kQ3_0_ROCMFPX>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ2_0_ROCMFPX: launch_gather_dequant_rows<kQ2_0_ROCMFPX>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kQ4_0_ROCMI4: launch_gather_dequant_rows<kQ4_0_ROCMI4>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kMXFP4: launch_gather_dequant_rows<kMXFP4>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    case kNVFP4: launch_gather_dequant_rows<kNVFP4>(src_dev, row_ids_dev, rows_total, count, row_elems, out, stream); break;
    default:
        throw std::invalid_argument("ggml::gather_dequant_rows_f32: unsupported tensor type " +
                                    std::to_string(type));
    }
}

} // namespace rocminfer::ops::ggml
