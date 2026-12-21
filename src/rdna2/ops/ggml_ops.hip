// Generic GGUF/GGML block-format GPU ops on native wave32 RDNA2.
#include "rdna2/ops/ggml_kernels.h"
#include "rdna2/ops/ggml_quant.cuh"
#include "rdna2/ops/device_math.cuh"
#include "rdna2/core/hip_check.h"
#include "rdna2/core/trace_device.cuh"
#include "rdna2/core/trace_slot.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninfer::rdna2::ops::ggml {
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
    // With one warp per row (SK=1), eight warps in a block share the same activation rows.
    // Staging a 256-value activation strip in LDS once per block removes the 8x duplicate
    // global/L1 reads of x that otherwise dominate Q8_0/K-quant decode bandwidth.
    __shared__ float s_x[kStageX ? NT * 256 : 1];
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
                __syncthreads();
                const int kbase_g = g * 256;
                const int chunk = min(256, k - kbase_g);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (xp[t] != nullptr)
                        s_x[t * 256 + swz] = (tid < chunk) ? xp[t][kbase_g + tid] : 0.0f;
                }
                __syncthreads();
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
                        const float* xs = s_x + t * 256 + lane * 4;
                        const float4 xa = *reinterpret_cast<const float4*>(xs);
                        const float4 xb = *reinterpret_cast<const float4*>(xs + 128);
                        const float t0 = fmaf(w[0], xa.x, w[1] * xa.y);
                        const float t1 = fmaf(w[2], xa.z, w[3] * xa.w);
                        const float t2 = fmaf(w[4], xb.x, w[5] * xb.y);
                        const float t3 = fmaf(w[6], xb.z, w[7] * xb.w);
                        acc[t] += (t0 + t1) + (t2 + t3);
                    }
                } else {
                    const float d = (Type == kMXFP4) ? ldexpf(1.0f, int(blk[0]) - 127)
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
                        const float* xs = s_x + t * 256 + lane * 4;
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
                    const float d = (Type == kMXFP4) ? ldexpf(1.0f, int(blk[0]) - 127)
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
            for (int b = 0; b < blocks; ++b) {
                if (!row_active) continue;
                float v[8];
                int idx[8];
                decode256<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane, v, idx);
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
            const std::uint8_t* wrow = w + std::uint64_t(row) * blocks * kBlockBytes;
            for (int b = split_id; b < blocks; b += SK) {
                float v[8];
                int idx[8];
                decode256<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane, v, idx);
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
        const float d = (Type == kMXFP4) ? ldexpf(1.0f, int(blk[0]) - 127)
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
template <std::uint32_t Type, int NT, int SK>
__launch_bounds__(SK == 1 ? 256 : 128) __global__ void fused_gate_up_silu_kernel(
    const std::uint8_t* __restrict__ wg, const std::uint8_t* __restrict__ wu, int rows, int k,
    const float* __restrict__ x, int tokens, int token0, int out_stride, float* __restrict__ out,
    const int* __restrict__ x_row_ids, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    __shared__ int s_src[NT];
    __shared__ float s_g[SK > 1 ? SK : 1][NT];
    __shared__ float s_u[SK > 1 ? SK : 1][NT];
    __shared__ float s_x[(SK == 1 && IsBlock256<Type>::value) ? NT * 256 : 1];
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
            const int kbase = b * 256;
            if constexpr (SK == 1) {
                __syncthreads();
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (xp[t] != nullptr) s_x[t * 256 + tid] = xp[t][kbase + tid];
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
                if constexpr (SK == 1)
                    load_x8<Type>(s_x + t * 256, lane, xv);
                else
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
                if (lane == 0)
                    out[std::uint64_t(token0 + t) * out_stride + row] = silu_f32(sg) * su;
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
            out[std::uint64_t(token0 + tid) * out_stride + row] = silu_f32(sg) * su;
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

template <std::uint32_t Type>
__launch_bounds__(256) __global__ void matmul_tile2_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kBK = tile2_bk<Type>();
    constexpr int kStride = kBK + 4; // float4-aligned rows, bank-spread
    extern __shared__ __align__(16) unsigned char t2_smem[];
    float* sw = reinterpret_cast<float*>(t2_smem);
    float* sx = sw + kT2BM * kStride;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = int(blockIdx.x) * kT2BM;
    const int token_base = int(blockIdx.y) * kT2BN;
    const int tr = tid >> 4; // 0..15 -> rows 4*tr .. 4*tr+3
    const int tt = tid & 15; // 0..15 -> tokens tt and tt+16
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

        // Stage activation rows [token_base, token_base+32) x [k0, k0+kBK) into sx.
        {
            constexpr int kVecPerTok = kBK / 4;
            constexpr int kXVec = kT2BN * kVecPerTok;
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
            float4 x1 = *reinterpret_cast<const float4*>(sx + t1 * kStride + kk);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
                wv[ri] = *reinterpret_cast<const float4*>(sw + (rbase + ri) * kStride + kk);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                acc[ri][0] = fmaf(wv[ri].x, x0.x, acc[ri][0]);
                acc[ri][1] = fmaf(wv[ri].x, x1.x, acc[ri][1]);
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                acc[ri][0] = fmaf(wv[ri].y, x0.y, acc[ri][0]);
                acc[ri][1] = fmaf(wv[ri].y, x1.y, acc[ri][1]);
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                acc[ri][0] = fmaf(wv[ri].z, x0.z, acc[ri][0]);
                acc[ri][1] = fmaf(wv[ri].z, x1.z, acc[ri][1]);
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                acc[ri][0] = fmaf(wv[ri].w, x0.w, acc[ri][0]);
                acc[ri][1] = fmaf(wv[ri].w, x1.w, acc[ri][1]);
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "matmul_tile8_kernel", gx, gy, 1, 64, 1, 1, static_cast<unsigned>(t8_smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile8_kernel<Type><<<dim3(gx, gy, 1), 64, t8_smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "matmul_tile8_128_kernel", gx, gy, 1, 128, 1, 1, static_cast<unsigned>(smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile8_128_kernel<Type><<<dim3(gx, gy, 1), 128, smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "matmul_tile32x128_kernel", gx, gy, 1, 256, 1, 1, static_cast<unsigned>(smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile32x128_kernel<Type><<<dim3(gx, gy, 1), 256, smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "matmul_tile64x128_kernel", gx, gy, 1, 256, 1, 1, static_cast<unsigned>(smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile64x128_kernel<Type><<<dim3(gx, gy, 1), 256, smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "matmul_smallrow_kernel", gx, 1, 1, 64, 1, 1, 0,
        wbytes * std::uint64_t((tokens + 3) / 4) + std::uint64_t(tokens) * k * 4ull, out_bytes);
    matmul_smallrow_kernel<Type><<<dim3(gx, 1, 1), 64, 0, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "matmul_f32_rowblock_kernel", static_cast<unsigned>(rows), 1, 1, block, 1, 1, 0,
        wbytes + std::uint64_t(k) * 4ull, out_bytes);
    matmul_f32_rowblock_kernel<<<dim3(static_cast<unsigned>(rows), 1, 1), block, 0, stream>>>(
        reinterpret_cast<const float*>(wb), rows, k, x, out, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
}

void launch_matmul_q51_short(const std::uint8_t* wb, int rows, int k, const float* x,
                             float* out, hipStream_t stream, std::uint64_t wbytes,
                             std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + 7) / 8);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "matmul_q51_short_kernel", gx, 1, 1, 256, 1, 1, 0,
        wbytes + std::uint64_t(k) * 4ull, out_bytes);
    matmul_q51_short_kernel<<<dim3(gx, 1, 1), 256, 0, stream>>>(
        wb, rows, k, x, out, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
}

// 64-row x 32-token 4x4 register-tiled GEMM (128 threads: 16 row groups x 8 token groups).
// Lower thread count and footprint than tile8 give much better WGP occupancy on small row
// counts (expert matrices, hyper-connection projections); rows are strided by 16 and tokens
// by 8 to keep the float4 LDS bank groups conflict-free inside each warp.
template <std::uint32_t Type>
__launch_bounds__(128) __global__ void matmul_tile4s_kernel(
    const std::uint8_t* __restrict__ w, int rows, int k, const float* __restrict__ x,
    int tokens, int out_stride, float* __restrict__ out, const int* __restrict__ x_row_ids,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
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

#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += kBK) {
        if (k0 > 0) __syncthreads();
        // Four warps decode 16 rows each into sw.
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
        // Stage 32 tokens x kBK into sx.
        {
            constexpr int kVecPerTok = kBK / 4;
            constexpr int kXVec = kBN * kVecPerTok;
            constexpr int kXIters = kXVec / 128;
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
                    const float* xp = x + std::uint64_t(src) * k + k0 + ld_j * 4;
                    val = *reinterpret_cast<const float4*>(xp);
                }
                *reinterpret_cast<float4*>(sx + ld_tok * kStride + ld_j * 4) = val;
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

template <std::uint32_t Type>
void launch_matmul_tile4s(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                          int out_stride, float* out, hipStream_t stream,
                          const int* x_row_ids, std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + 63) / 64);
    const unsigned gy = static_cast<unsigned>((tokens + 31) / 32);
    constexpr std::size_t stride = (IsBlock256<Type>::value ? 128 : 64) + 4;
    constexpr std::size_t t4s_smem = std::size_t(64 + 32) * stride * sizeof(float);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "matmul_tile4s_kernel", gx, gy, 1, 128, 1, 1, static_cast<unsigned>(t4s_smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile4s_kernel<Type><<<dim3(gx, gy, 1), 128, t4s_smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
}

template <std::uint32_t Type>
void launch_matmul_tile2(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                         int out_stride, float* out, hipStream_t stream,
                         const int* x_row_ids, std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + kT2BM - 1) / kT2BM);
    const unsigned gy = static_cast<unsigned>((tokens + kT2BN - 1) / kT2BN);
    constexpr int kStride = tile2_bk<Type>() + 4;
    constexpr std::size_t t2_smem =
        std::size_t(kT2BM + kT2BN) * kStride * sizeof(float);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "matmul_tile2_kernel", gx, gy, 1, 256, 1, 1, static_cast<unsigned>(t2_smem),
        wbytes * gy + std::uint64_t(k) * 4ull, out_bytes);
    matmul_tile2_kernel<Type><<<dim3(gx, gy, 1), 256, t2_smem, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
}

template <std::uint32_t Type, int NT, int SK>
void launch_matmul_decode(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                          int token0, int out_stride, float* out, hipStream_t stream,
                          const int* x_row_ids, std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned grid = SK == 1 ? static_cast<unsigned>((rows + 7) / 8)
                                   : static_cast<unsigned>(rows);
    const unsigned block = SK == 1 ? 256u : 128u;
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "matmul_decode_kernel", grid, 1, 1, block, 1, 1, 0, wbytes + std::uint64_t(k) * 4ull,
        out_bytes);
    matmul_decode_kernel<Type, NT, SK><<<grid, block, 0, stream>>>(
        wb, rows, k, x, tokens, token0, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
}

template <std::uint32_t Type>
void launch_matmul_tile(const std::uint8_t* wb, int rows, int k, const float* x, int tokens,
                        int out_stride, float* out, hipStream_t stream, const int* x_row_ids,
                        std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned gx = static_cast<unsigned>((rows + 7) / 8);
    const unsigned gy = static_cast<unsigned>((tokens + 31) / 32);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "matmul_tile_kernel", gx, gy, 1, 256, 1, 1, 0, wbytes * gy + std::uint64_t(k) * 4ull,
        out_bytes);
    matmul_tile_kernel<Type><<<dim3(gx, gy, 1), 256, 0, stream>>>(
        wb, rows, k, x, tokens, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
}

template <std::uint32_t Type>
void launch_matmul_type(const void* w, int rows, int k, const float* x, int tokens,
                        int out_stride, float* out, hipStream_t stream,
                        const int* x_row_ids) {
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
    if constexpr (Type == kF32) {
        if (tokens == 1 && x_row_ids == nullptr && rows <= 512) {
            const unsigned block = rows <= 128 ? 256u : 128u;
            launch_matmul_f32_rowblock(wb, rows, k, x, out, stream, wbytes, out_bytes, block);
            NINFER_HIP_CHECK(hipGetLastError());
            return;
        }
    }
    if constexpr (Type == kQ5_1) {
        if (tokens == 1 && x_row_ids == nullptr && (k & 31) == 0 && k <= 512) {
            launch_matmul_q51_short(wb, rows, k, x, out, stream, wbytes, out_bytes);
            NINFER_HIP_CHECK(hipGetLastError());
            return;
        }
    }
    if constexpr (IsDense<Type>::value) {
        if (rows <= 8 && tokens > 8) {
            launch_matmul_smallrow<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                         x_row_ids, wbytes, out_bytes);
            return;
        }
    }
    if constexpr (Tile2Supported<Type>::value) {
        // Prefill dispatch: block-256 formats with wide prompts use the 32x128 tile (halves
        // repeated weight decode), medium/wide prompts use the 128-thread 64x64 tile, and
        // narrow prompts / short tails use the 32-token tile or the lane=K decode kernel.
        constexpr int kAlign = IsBlock256<Type>::value ? 256 : 32;
        const unsigned blocks8 =
            static_cast<unsigned>((rows + 63) / 64) * static_cast<unsigned>((tokens + 63) / 64);
        if (tokens <= 8 || (k & (kAlign - 1)) != 0) {
            launch_decode_range(0, tokens);
        } else if (IsBlock256<Type>::value && tokens >= 128) {
            if constexpr (IsBlock256<Type>::value) {
                const unsigned blocks64 =
                    static_cast<unsigned>((rows + 63) / 64) *
                    static_cast<unsigned>((tokens + 127) / 128);
                if (blocks64 >= 40)
                    launch_matmul_tile64x128<Type>(wb, rows, k, x, tokens, out_stride, out,
                                                   stream, x_row_ids, wbytes, out_bytes);
                else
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
        } else {
            const int full = tokens / 32;
            const int rem = tokens - full * 32;
            if (rem >= 25) {
                launch_matmul_tile4s<Type>(wb, rows, k, x, tokens, out_stride, out, stream,
                                           x_row_ids, wbytes, out_bytes);
            } else {
                if (full > 0) {
                    const int tn = full * 32;
                    launch_matmul_tile4s<Type>(wb, rows, k, x, tn, out_stride, out, stream,
                                               x_row_ids, wbytes, out_bytes);
                }
                if (rem > 0) launch_decode_range(full * 32, tokens);
            }
        }
    } else if constexpr (IsBlock32<Type>::value) {
        launch_decode_range(0, tokens);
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
    NINFER_HIP_CHECK(hipGetLastError());
}

template <std::uint32_t Type, int NT, int SK>
void launch_fused_gate_up_silu(const std::uint8_t* wg, const std::uint8_t* wu, int rows, int k,
                               const float* x, int tokens, int token0, int out_stride, float* out,
                               const int* x_row_ids, hipStream_t stream, std::uint64_t wbytes,
                               std::uint64_t out_bytes) {
    const unsigned grid = SK == 1 ? static_cast<unsigned>((rows + 7) / 8)
                                  : static_cast<unsigned>(rows);
    const unsigned block = SK == 1 ? 256u : 128u;
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "fused_gate_up_silu_kernel", grid, 1, 1, block, 1, 1, 0,
        2 * wbytes + std::uint64_t(tokens) * k * 4ull, out_bytes);
    fused_gate_up_silu_kernel<Type, NT, SK><<<grid, block, 0, stream>>>(
        wg, wu, rows, k, x, tokens, token0, out_stride, out, x_row_ids, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
}

template <std::uint32_t Type>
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
            case 8: launch_fused_gate_up_silu<Type, 8, 4>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            case 4: launch_fused_gate_up_silu<Type, 4, 4>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            case 2: launch_fused_gate_up_silu<Type, 2, 4>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            default: launch_fused_gate_up_silu<Type, 1, 4>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            }
        } else {
            switch (nt) {
            case 8: launch_fused_gate_up_silu<Type, 8, 1>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            case 4: launch_fused_gate_up_silu<Type, 4, 1>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            case 2: launch_fused_gate_up_silu<Type, 2, 1>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            default: launch_fused_gate_up_silu<Type, 1, 1>(g, u, rows, k, x, tokens, t0, out_stride, out, x_row_ids, stream, wbytes, out_bytes); break;
            }
        }
        t0 += nt;
    }
    NINFER_HIP_CHECK(hipGetLastError());
}

template <std::uint32_t Type, int NT, int SK>
void launch_fused_down_scatter(const std::uint8_t* w, int rows, int k, const float* x, int tokens,
                               int token0, int out_stride, float* out,
                               const std::int32_t* token_ids, const float* weights,
                               hipStream_t stream, std::uint64_t wbytes, std::uint64_t out_bytes) {
    const unsigned grid = SK == 1 ? static_cast<unsigned>((rows + 7) / 8)
                                  : static_cast<unsigned>(rows);
    const unsigned block = SK == 1 ? 256u : 128u;
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "fused_down_scatter_kernel", grid, 1, 1, block, 1, 1, 0,
        wbytes + std::uint64_t(tokens) * k * 4ull, out_bytes);
    fused_down_scatter_kernel<Type, NT, SK><<<grid, block, 0, stream>>>(
        w, rows, k, x, tokens, token0, out_stride, out, token_ids, weights, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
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
    const std::uint64_t out_bytes = std::uint64_t(tokens) * std::uint64_t(rows) * 8ull;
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
    NINFER_HIP_CHECK(hipGetLastError());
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

template <std::uint32_t Type>
void launch_dequant_rows(const void* src, int rows, int row_elems, float* out,
                         hipStream_t stream) {
    if (rows <= 0) return;
    const unsigned grid = static_cast<unsigned>(rows);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "dequant_rows_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(rows) * std::uint64_t(row_elems) * 2ull,
        std::uint64_t(rows) * std::uint64_t(row_elems) * 4ull);
    dequant_rows_kernel<Type><<<grid, 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(src), rows, row_elems, out, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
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
    for (int d = lane; d < head_dim; d += 32) ptr[d] = ptr[d] * inv * weight[d];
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
    const std::uint64_t src = std::uint64_t(t) * kv_heads * head_dim +
                              std::uint64_t(h) * head_dim + d;
    const std::uint64_t dst = (std::uint64_t(row) * kv_heads + h) * head_dim + d;
    k_cache[dst] = f32_to_bf16_rne(k[src]);
    v_cache[dst] = f32_to_bf16_rne(v[src]);
}

// One block (128 threads = 4 warps) per (token, query head). Warps split the key range and
// merge online-softmax partials in shared memory.
__launch_bounds__(128) __global__ void attention_gqa_kernel(
    const float* __restrict__ q, const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, int tokens, int pos0, int max_context,
    int q_heads, int kv_heads, int head_dim, float* __restrict__ out, float score_scale,
    int window, int cache_rows, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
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
    for (int s = s_begin + warp; s <= qpos; s += kMaxWarps) {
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
    const int valid_warps = min(kMaxWarps, qpos - s_begin + 1);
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
    unsigned int* __restrict__ trace_block_end) {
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
    const int elems = 2 * head_dim;
    for (int s0 = s_begin; s0 <= qpos; s0 += kBatch) {
        __syncthreads();
        const int nb = min(kBatch, qpos - s0 + 1);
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
    const std::size_t k_data_bytes = rot_data_bytes<R, KBits>(stage_rows, kv_heads);
    const std::size_t v_data_bytes = rot_data_bytes<R, VBits>(stage_rows, kv_heads);
    const auto* kscales_base = k_stage + k_data_bytes;
    const auto* vscales_base = v_stage + v_data_bytes;
    constexpr int k_data_head = rot_data_head_bytes<R, KBits>();
    constexpr int v_data_head = rot_data_head_bytes<R, VBits>();
    constexpr int k_scale_head = (KBits == 4 || KBits == 2) ? R * 2 : R * 4;
    constexpr int v_scale_head = (VBits == 4 || VBits == 2) ? R * 2 : R * 4;

    float qreg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) qreg[r] = qvec[lane + 32 * r];
    rot_fwht<R>(qreg, lane);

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
        const std::uint8_t* kdata = k_stage + head_index * std::size_t(k_data_head);
        const std::uint8_t* kscale = kscales_base + head_index * std::size_t(k_scale_head);
        float dot = 0.0f;
#pragma unroll
        for (int rr = 0; rr < R; ++rr)
            dot = fmaf(qreg[rr], rot_load_value<KBits>(kdata, kscale, rr, lane), dot);
        dot = warp_sum_32(dot);
        const float scaled = dot * score_scale;
        const std::uint8_t* vdata = v_stage + head_index * std::size_t(v_data_head);
        const std::uint8_t* vscale = vscales_base + head_index * std::size_t(v_scale_head);
        float vv[R];
#pragma unroll
        for (int rr = 0; rr < R; ++rr)
            vv[rr] = rot_load_value<VBits>(vdata, vscale, rr, lane);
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
    rot_fwht<R>(gout, lane);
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

// ---------------------------------------------------------------------------
// MoE routing and scatter/gather
// ---------------------------------------------------------------------------
__launch_bounds__(256) __global__ void route_topk_kernel(const float* __restrict__ logits,
                                                         int tokens, int n_experts, int top_k,
                                                         bool normalize,
                                                         std::int32_t* __restrict__ out_ids,
                                                         float* __restrict__ out_weights,
                                                         TraceSlot* __restrict__ trace_slot,
                                                         unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    constexpr int kMaxLocal = 16; // supports up to 512 experts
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

// One block (8 warps) per (token, head): q_abs = W_k^T * q_nope using Q4_K rows of attn_kv_b.
// Row layout of attn_kv_b: 512 input columns (2 Q4_K superblocks), 4096 output rows ordered by
// head (256 rows/head: first 128 k_nope, next 128 v). Connected to q_proj layout [T, heads*192].
__launch_bounds__(256) __global__ void mla_absorb_q4k_kernel(
    const std::uint8_t* __restrict__ kv_b, int tokens, int heads, int nope_dim, int kv_rank,
    int rope_dim, const float* __restrict__ q_proj, int q_row_stride, int head_dim_q,
    float* __restrict__ q_cat, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    extern __shared__ float smem[];
    // smem layout: [8 warps][512] partials, then 128 q_nope values.
    constexpr int kWarps = 8;
    constexpr int kMaxKv = 512;
    float* partial = smem;
    float* qn = smem + kWarps * kMaxKv;
    const int t = int(blockIdx.x);
    const int h = int(blockIdx.y);
    if (t >= tokens || h >= heads) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < nope_dim)
        qn[tid] = q_proj[std::uint64_t(t) * q_row_stride + std::uint64_t(h) * head_dim_q + tid];
    const int qk_width = kv_rank + rope_dim;
    float* qrow = q_cat + (std::uint64_t(t) * heads + h) * qk_width;
    if (tid < rope_dim) {
        qrow[kv_rank + tid] =
            q_proj[std::uint64_t(t) * q_row_stride + std::uint64_t(h) * head_dim_q +
                   nope_dim + tid];
    }
    __syncthreads();
    constexpr int kRowBytes = 288; // 512 values as two Q4_K blocks
    const int row_base = h * 256;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int idx0[8], idx1[8];
    for (int i = warp; i < nope_dim; i += kWarps) {
        const std::uint8_t* row = kv_b + std::uint64_t(row_base + i) * kRowBytes;
        float v0[8], v1[8];
        decode256<kQ4_K>(row, lane, v0, idx0);
        decode256<kQ4_K>(row + 144, lane, v1, idx1);
        const float qv = qn[i];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc0[j] = fmaf(qv, v0[j], acc0[j]);
            acc1[j] = fmaf(qv, v1[j], acc1[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        partial[warp * kMaxKv + idx0[j]] = acc0[j];
        partial[warp * kMaxKv + 256 + idx1[j]] = acc1[j];
    }
    __syncthreads();
    for (int j = tid; j < kv_rank; j += 256) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) sum += partial[w * kMaxKv + j];
        qrow[j] = sum;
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
    if (tid < nope_dim) qn[tid] = qbase[tid];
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
                const int* x_row_ids) {
    if (rows <= 0 || tokens <= 0) return;
    switch (type) {
    case kF32: launch_matmul_type<kF32>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kF16: launch_matmul_type<kF16>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kBF16: launch_matmul_type<kBF16>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ4_0: launch_matmul_type<kQ4_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ4_1: launch_matmul_type<kQ4_1>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ5_0: launch_matmul_type<kQ5_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ5_1: launch_matmul_type<kQ5_1>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ8_0: launch_matmul_type<kQ8_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kIQ4_NL: launch_matmul_type<kIQ4_NL>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ2_K: launch_matmul_type<kQ2_K>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ3_K: launch_matmul_type<kQ3_K>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ4_K: launch_matmul_type<kQ4_K>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ5_K: launch_matmul_type<kQ5_K>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ6_K: launch_matmul_type<kQ6_K>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kIQ2_XXS: launch_matmul_type<kIQ2_XXS>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kIQ2_XS: launch_matmul_type<kIQ2_XS>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kIQ3_XXS: launch_matmul_type<kIQ3_XXS>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kIQ1_S: launch_matmul_type<kIQ1_S>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kIQ3_S: launch_matmul_type<kIQ3_S>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kIQ2_S: launch_matmul_type<kIQ2_S>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kIQ4_XS: launch_matmul_type<kIQ4_XS>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kIQ1_M: launch_matmul_type<kIQ1_M>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kTQ1_0: launch_matmul_type<kTQ1_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kTQ2_0: launch_matmul_type<kTQ2_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ2_0: launch_matmul_type<kQ2_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kPQ2_0: launch_matmul_type<kPQ2_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kPTQ1_0: launch_matmul_type<kPTQ1_0>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kIQ2_XXS_128: launch_matmul_type<kIQ2_XXS_128>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kIQ2_XS_128: launch_matmul_type<kIQ2_XS_128>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ4_0_ROCMFP4: launch_matmul_type<kQ4_0_ROCMFP4>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ4_0_ROCMFP4_FAST: launch_matmul_type<kQ4_0_ROCMFP4_FAST>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ6_0_ROCMFPX: launch_matmul_type<kQ6_0_ROCMFPX>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ8_0_ROCMFPX: launch_matmul_type<kQ8_0_ROCMFPX>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ3_0_ROCMFPX: launch_matmul_type<kQ3_0_ROCMFPX>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ2_0_ROCMFPX: launch_matmul_type<kQ2_0_ROCMFPX>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kQ4_0_ROCMI4: launch_matmul_type<kQ4_0_ROCMI4>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kMXFP4: launch_matmul_type<kMXFP4>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    case kNVFP4: launch_matmul_type<kNVFP4>(w_dev, rows, k, x, tokens, out_stride, out, stream, x_row_ids); break;
    default:
        throw std::invalid_argument("ggml::matmul_f32: unsupported tensor type " +
                                    std::to_string(type));
    }
}

bool fused_moe_supported(std::uint32_t type) {
    switch (type) {
    case kF32: case kF16: case kBF16:
    case kQ4_0: case kQ4_1: case kQ5_0: case kQ5_1: case kQ8_0: case kIQ4_NL: case kMXFP4:
    case kQ2_K: case kQ3_K: case kQ4_K: case kQ5_K: case kQ6_K:
    case kIQ2_XXS: case kIQ2_XS: case kIQ3_XXS: case kIQ1_S:
    case kIQ3_S: case kIQ2_S: case kIQ4_XS: case kIQ1_M:
    case kTQ1_0: case kTQ2_0:
        return true;
    default:
        return false;
    }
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
    const float scale = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv);
    qi = max(-127, min(127, qi));
    xq[std::uint64_t(row) * k + blk * 32 + lane] = static_cast<std::int8_t>(qi);
    int sum = qi;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0) {
        sx[warp_global] = scale;
        sumq[warp_global] = sum;
    }
}

// Per-lane partial float accumulation for one warp row across NROW weight rows
// and NT token rows. Each lane owns a deterministic slice of every block.
template <std::uint32_t Type, int NT, int NROW, bool X2 = false>
__device__ __forceinline__ void dot4_rows_partial(
    const std::uint8_t* const (&wrow)[NROW], int k, int lane,
    const std::int8_t* const (&xq)[NT], const float* const (&sx)[NT],
    const std::int32_t* const (&sumq)[NT], const std::int8_t* const (&xq2)[NT],
    const float* const (&sx2)[NT], const std::int32_t* const (&sumq2)[NT],
    float (&out)[NROW][NT], const std::uint64_t* __restrict__ iq2_grid,
    const std::uint8_t* __restrict__ iq2_signs) {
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
    } else if constexpr (Type == kIQ2_XXS) {
        // IQ2_XXS grid codes are ±{8,25,43} (exact int8 values) scaled by one FP32 group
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
    }
}

template <std::uint32_t Type, int NT, bool X2 = false>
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
    // Two output rows (gate+up each) per warp: one x load feeds four weight rows instead of two.
    const int row0 = (int(blockIdx.x) * 8 + warp) * 2;
    const bool row0_ok = row0 < rows;
    const int rbase = row0_ok ? row0 : rows - 1;
    const bool row1_ok = row0_ok && row0 + 1 < rows;
    const std::uint8_t* wg = wg_ptrs[expert];
    const std::uint8_t* wu = wu_ptrs[expert];
    constexpr int kBlockElems = IsBlock32<Type>::value ? 32 : 256;
    const std::uint64_t row_bytes =
        std::uint64_t(k / kBlockElems) * BlockBytes<Type>::value;
    const std::uint8_t* wrows[4] = {
        wg + std::uint64_t(rbase) * row_bytes, wu + std::uint64_t(rbase) * row_bytes,
        wg + std::uint64_t(row1_ok ? rbase + 1 : rbase) * row_bytes,
        wu + std::uint64_t(row1_ok ? rbase + 1 : rbase) * row_bytes};
    // IQ2_XXS grid/sign tables are read with per-lane indices. Mirror the small read-only
    // tables into shared memory once per workgroup instead of issuing divergent constant-cache
    // reads in every row/token superblock (UnhobbleX-style per-worker shadow of read-only state).
    __shared__ std::uint64_t s_iq2_grid[Type == kIQ2_XXS ? 256 : 1];
    __shared__ std::uint8_t s_iq2_signs[Type == kIQ2_XXS ? 128 : 1];
    if constexpr (Type == kIQ2_XXS) {
        s_iq2_grid[tid] = kIq2xxsGrid[tid];
        if (tid < 128) s_iq2_signs[tid] = kSignsIq2xs[tid];
        __syncthreads();
    }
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
        float acc[4][NT];
        dot4_rows_partial<Type, NT, 4, X2>(wrows, k, lane, xqt, sxt, sqt, xqt2, sxt2, sqt2,
                                           acc, s_iq2_grid, s_iq2_signs);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (xqt[t] == nullptr) continue;
            const float sg0 = warp_sum_32(acc[0][t]);
            const float su0 = warp_sum_32(acc[1][t]);
            if (row0_ok && lane == 0)
                out[std::uint64_t(out_route[t]) * out_stride + rbase] = silu_f32(sg0) * su0;
            if (row1_ok) {
                const float sg1 = warp_sum_32(acc[2][t]);
                const float su1 = warp_sum_32(acc[3][t]);
                if (lane == 0)
                    out[std::uint64_t(out_route[t]) * out_stride + rbase + 1] =
                        silu_f32(sg1) * su1;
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
    __shared__ std::uint64_t s_iq2_grid[Type == kIQ2_XXS ? 256 : 1];
    __shared__ std::uint8_t s_iq2_signs[Type == kIQ2_XXS ? 128 : 1];
    if constexpr (Type == kIQ2_XXS) {
        s_iq2_grid[tid] = kIq2xxsGrid[tid];
        if (tid < 128) s_iq2_signs[tid] = kSignsIq2xs[tid];
        __syncthreads();
    }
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
                                              sqt2, acc, s_iq2_grid, s_iq2_signs);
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

__launch_bounds__(64) __global__ void moe_build_device_jobs_kernel(
    const int* __restrict__ route_ids, const float* __restrict__ route_w,
    const std::uint64_t* __restrict__ slot_table, std::uint64_t off_gate,
    std::uint64_t off_up, std::uint64_t off_down, float weight_scale, int jobs, int topk,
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
    weighted_w[j] = route_w[j] * weight_scale;
    counts[j] = 1;
    offsets[j] = j;
    token_routes[j] = j;
    row_ids[j] = j / topk;
}

void moe_build_device_jobs_f32(const int* route_ids, const float* route_w,
                               const std::uint64_t* slot_table, std::uint64_t off_gate,
                               std::uint64_t off_up, std::uint64_t off_down,
                               float weight_scale, int jobs, int topk, std::uint64_t* wg,
                               std::uint64_t* wu, std::uint64_t* wd, float* weighted_w,
                               int* counts, int* offsets, int* token_routes, int* row_ids,
                               hipStream_t stream) {
    if (jobs <= 0) return;
    const unsigned blocks = static_cast<unsigned>((jobs + 31) / 32);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "moe_build_device_jobs_kernel", blocks, 1, 1, 32, 1, 1, 0,
        std::uint64_t(jobs) * 12ull, std::uint64_t(jobs) * 36ull);
    moe_build_device_jobs_kernel<<<blocks, 32, 0, stream>>>(
        route_ids, route_w, slot_table, off_gate, off_up, off_down, weight_scale, jobs, topk,
        wg, wu, wd, weighted_w, counts, offsets, token_routes, row_ids, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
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

// Two-row-per-warp grouped gate+up+SiLU: reuses each activation load across two output rows
// and both projections; Block256 paths stage activations in a bank-conflict-free padded LDS
// layout (32-value blocks padded to 36 floats).
template <std::uint32_t Type, int NT, bool Clamped = false>
__launch_bounds__(256) __global__ void grouped_gate_up_r2_kernel(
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
    const int row0 = int(blockIdx.x) * 16 + warp;
    const int row1 = row0 + 8;
    const bool active0 = row0 < rows;
    const bool active1 = row1 < rows;
    const bool any_row = active0 || active1;
    const int r0s = active0 ? row0 : 0;
    const int r1s = active1 ? row1 : 0;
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
        float ag0[NT], au0[NT], ag1[NT], au1[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            ag0[t] = 0.0f; au0[t] = 0.0f; ag1[t] = 0.0f; au1[t] = 0.0f;
        }

        if constexpr (IsBlock32<Type>::value) {
            if (any_row) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wg0 = wg + std::uint64_t(r0s) * blocks * kBlockBytes;
                const std::uint8_t* wu0 = wu + std::uint64_t(r0s) * blocks * kBlockBytes;
                const std::uint8_t* wg1 = wg + std::uint64_t(r1s) * blocks * kBlockBytes;
                const std::uint8_t* wu1 = wu + std::uint64_t(r1s) * blocks * kBlockBytes;
                const int block_local = lane >> 2;
                const int sub = lane & 3;
                const int ngroups = (blocks + 7) >> 3;
                for (int g = 0; g < ngroups; ++g) {
                    const int b = g * 8 + block_local;
                    if (b >= blocks) continue;
                    float vg0[8], vu0[8], vg1[8], vu1[8];
                    decode32_sub8<Type>(wg0 + std::uint64_t(b) * kBlockBytes, sub, vg0);
                    decode32_sub8<Type>(wu0 + std::uint64_t(b) * kBlockBytes, sub, vu0);
                    decode32_sub8<Type>(wg1 + std::uint64_t(b) * kBlockBytes, sub, vg1);
                    decode32_sub8<Type>(wu1 + std::uint64_t(b) * kBlockBytes, sub, vu1);
                    if constexpr (Type == kQ8_0) {
                        const int kbase = b * 32 + sub * 8;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (xp[t] == nullptr) continue;
                            const float4 xa = *reinterpret_cast<const float4*>(xp[t] + kbase);
                            const float4 xb = *reinterpret_cast<const float4*>(xp[t] + kbase + 4);
                            const float xv[8] = {xa.x, xa.y, xa.z, xa.w,
                                                 xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                ag0[t] = fmaf(vg0[j], xv[j], ag0[t]);
                                au0[t] = fmaf(vu0[j], xv[j], au0[t]);
                                ag1[t] = fmaf(vg1[j], xv[j], ag1[t]);
                                au1[t] = fmaf(vu1[j], xv[j], au1[t]);
                            }
                        }
                    } else {
                        const int kbase = b * 32 + sub * 4;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (xp[t] == nullptr) continue;
                            const float4 xl = *reinterpret_cast<const float4*>(xp[t] + kbase);
                            const float4 xh = *reinterpret_cast<const float4*>(xp[t] + kbase + 16);
                            const float xv[8] = {xl.x, xl.y, xl.z, xl.w,
                                                 xh.x, xh.y, xh.z, xh.w};
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                ag0[t] = fmaf(vg0[j], xv[j], ag0[t]);
                                au0[t] = fmaf(vu0[j], xv[j], au0[t]);
                                ag1[t] = fmaf(vg1[j], xv[j], ag1[t]);
                                au1[t] = fmaf(vu1[j], xv[j], au1[t]);
                            }
                        }
                    }
                }
            }
        } else if constexpr (IsBlock256<Type>::value) {
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 8;
            const std::uint8_t* wg0 = wg + std::uint64_t(r0s) * blocks * kBlockBytes;
            const std::uint8_t* wu0 = wu + std::uint64_t(r0s) * blocks * kBlockBytes;
            const std::uint8_t* wg1 = wg + std::uint64_t(r1s) * blocks * kBlockBytes;
            const std::uint8_t* wu1 = wu + std::uint64_t(r1s) * blocks * kBlockBytes;
            for (int b = 0; b < blocks; ++b) {
                const int kbase = b * 256;
                float xv_direct[8];
                if constexpr (NT == 1) {
                    if (any_row && xp[0] != nullptr)
                        load_x8<Type>(xp[0] + kbase, lane, xv_direct);
                } else {
                    __syncthreads();
                    const int sw = (tid >> 5) * 36 + (tid & 31);
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (xp[t] != nullptr) s_x[t * 288 + sw] = xp[t][kbase + tid];
                    __syncthreads();
                }
                if (!any_row) continue;
                float vg0[8], vu0[8], vg1[8], vu1[8];
                int ig0[8], iu0[8], ig1[8], iu1[8];
                decode256<Type>(wg0 + std::uint64_t(b) * kBlockBytes, lane, vg0, ig0);
                decode256<Type>(wu0 + std::uint64_t(b) * kBlockBytes, lane, vu0, iu0);
                decode256<Type>(wg1 + std::uint64_t(b) * kBlockBytes, lane, vg1, ig1);
                decode256<Type>(wu1 + std::uint64_t(b) * kBlockBytes, lane, vu1, iu1);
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
                    for (int j = 0; j < 8; ++j) {
                        ag0[t] = fmaf(vg0[j], xv[j], ag0[t]);
                        au0[t] = fmaf(vu0[j], xv[j], au0[t]);
                        ag1[t] = fmaf(vg1[j], xv[j], ag1[t]);
                        au1[t] = fmaf(vu1[j], xv[j], au1[t]);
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
                        const float* uf = reinterpret_cast<const float*>(wu);
                        g0 = wf[std::uint64_t(r0s) * k + kk];
                        u0 = uf[std::uint64_t(r0s) * k + kk];
                        g1 = wf[std::uint64_t(r1s) * k + kk];
                        u1 = uf[std::uint64_t(r1s) * k + kk];
                    } else if constexpr (Type == kF16) {
                        const std::uint8_t* g0p = wg + std::uint64_t(r0s) * k * 2 + 2 * kk;
                        const std::uint8_t* u0p = wu + std::uint64_t(r0s) * k * 2 + 2 * kk;
                        const std::uint8_t* g1p = wg + std::uint64_t(r1s) * k * 2 + 2 * kk;
                        const std::uint8_t* u1p = wu + std::uint64_t(r1s) * k * 2 + 2 * kk;
                        g0 = fp16_to_f32(detail::load_bytes<std::uint16_t>(g0p));
                        u0 = fp16_to_f32(detail::load_bytes<std::uint16_t>(u0p));
                        g1 = fp16_to_f32(detail::load_bytes<std::uint16_t>(g1p));
                        u1 = fp16_to_f32(detail::load_bytes<std::uint16_t>(u1p));
                    } else {
                        const std::uint8_t* g0p = wg + std::uint64_t(r0s) * k * 2 + 2 * kk;
                        const std::uint8_t* u0p = wu + std::uint64_t(r0s) * k * 2 + 2 * kk;
                        const std::uint8_t* g1p = wg + std::uint64_t(r1s) * k * 2 + 2 * kk;
                        const std::uint8_t* u1p = wu + std::uint64_t(r1s) * k * 2 + 2 * kk;
                        g0 = bf16_to_f32(detail::load_bytes<std::uint16_t>(g0p));
                        u0 = bf16_to_f32(detail::load_bytes<std::uint16_t>(u0p));
                        g1 = bf16_to_f32(detail::load_bytes<std::uint16_t>(g1p));
                        u1 = bf16_to_f32(detail::load_bytes<std::uint16_t>(u1p));
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (xp[t] == nullptr) continue;
                        const float xv2 = xp[t][kk];
                        ag0[t] = fmaf(g0, xv2, ag0[t]);
                        au0[t] = fmaf(u0, xv2, au0[t]);
                        ag1[t] = fmaf(g1, xv2, ag1[t]);
                        au1[t] = fmaf(u1, xv2, au1[t]);
                    }
                }
            }
        }

        if (any_row) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                const float sg0 = warp_sum_32(ag0[t]);
                const float su0 = warp_sum_32(au0[t]);
                const float sg1 = warp_sum_32(ag1[t]);
                const float su1 = warp_sum_32(au1[t]);
                if (lane == 0) {
                    auto act = [&](float sg, float su) {
                        if constexpr (Clamped) {
                            const float g = bf16_round_rne(sg);
                            const float u = bf16_round_rne(su);
                            const float y = silu_f32(fminf(g, swiglu_limit)) *
                                            fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                            return bf16_round_rne(y);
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
__launch_bounds__(256) __global__ void grouped_down_kernel(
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
    int row = int(blockIdx.x) * 8 + warp;
    const bool row_active = row < rows;
    if (!row_active) row = 0;
    const std::uint8_t* w = w_ptrs[expert];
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
                xp[t] = x + std::uint64_t(route) * x_stride;
            } else {
                out_route[t] = 0;
                xp[t] = nullptr;
            }
        }
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

        if constexpr (IsBlock32<Type>::value) {
            if (row_active) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow = w + std::uint64_t(row) * blocks * kBlockBytes;
                const int block_local = lane >> 2;
                const int sub = lane & 3;
                const int ngroups = (blocks + 7) >> 3;
                for (int g = 0; g < ngroups; ++g) {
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
                            acc[t] = fmaf(vw[0], xa.x, acc[t]);
                            acc[t] = fmaf(vw[1], xa.y, acc[t]);
                            acc[t] = fmaf(vw[2], xa.z, acc[t]);
                            acc[t] = fmaf(vw[3], xa.w, acc[t]);
                            acc[t] = fmaf(vw[4], xb.x, acc[t]);
                            acc[t] = fmaf(vw[5], xb.y, acc[t]);
                            acc[t] = fmaf(vw[6], xb.z, acc[t]);
                            acc[t] = fmaf(vw[7], xb.w, acc[t]);
                        }
                    } else {
                        const int kbase = b * 32 + sub * 4;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (xp[t] == nullptr) continue;
                            const float4 xl = *reinterpret_cast<const float4*>(xp[t] + kbase);
                            const float4 xh = *reinterpret_cast<const float4*>(xp[t] + kbase + 16);
                            acc[t] = fmaf(vw[0], xl.x, acc[t]);
                            acc[t] = fmaf(vw[1], xl.y, acc[t]);
                            acc[t] = fmaf(vw[2], xl.z, acc[t]);
                            acc[t] = fmaf(vw[3], xl.w, acc[t]);
                            acc[t] = fmaf(vw[4], xh.x, acc[t]);
                            acc[t] = fmaf(vw[5], xh.y, acc[t]);
                            acc[t] = fmaf(vw[6], xh.z, acc[t]);
                            acc[t] = fmaf(vw[7], xh.w, acc[t]);
                        }
                    }
                }
            }
        } else if constexpr (IsBlock256<Type>::value) {
            constexpr int kBlockBytes = BlockBytes<Type>::value;
            const int blocks = k >> 8;
            const std::uint8_t* wrow = w + std::uint64_t(row) * blocks * kBlockBytes;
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
                float vw[8];
                int idx[8];
                decode256<Type>(wrow + std::uint64_t(b) * kBlockBytes, lane, vw, idx);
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
                    for (int j = 0; j < 8; ++j) acc[t] = fmaf(vw[j], xv[j], acc[t]);
                }
            }
        } else {
            if (row_active) {
                if constexpr (Type == kF32) {
                    const float* wr = reinterpret_cast<const float*>(w + std::uint64_t(row) * k * 4);
                    for (int kk = lane; kk < k; kk += 32) {
                        const float wv = wr[kk];
#pragma unroll
                        for (int t = 0; t < NT; ++t)
                            if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
                    }
                } else if constexpr (Type == kF16) {
                    const std::uint8_t* wr = w + std::uint64_t(row) * k * 2;
                    for (int kk = lane; kk < k; kk += 32) {
                        const float wv = fp16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * kk));
#pragma unroll
                        for (int t = 0; t < NT; ++t)
                            if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
                    }
                } else {
                    const std::uint8_t* wr = w + std::uint64_t(row) * k * 2;
                    for (int kk = lane; kk < k; kk += 32) {
                        const float wv = bf16_to_f32(detail::load_bytes<std::uint16_t>(wr + 2 * kk));
#pragma unroll
                        for (int t = 0; t < NT; ++t)
                            if (xp[t] != nullptr) acc[t] = fmaf(wv, xp[t][kk], acc[t]);
                    }
                }
            }
        }

        if (row_active) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (xp[t] == nullptr) continue;
                const float sum = warp_sum_32(acc[t]);
                if (lane == 0) out[std::uint64_t(out_route[t]) * out_stride + row] = sum;
            }
        }
    }
}

// Two-row-per-warp variant of grouped_down_kernel: each warp decodes two output rows and
// reuses every activation load across both rows (measured ~1.46x on IQ4_NL).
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
                xp[t] = x + std::uint64_t(route) * x_stride;
            } else {
                out_route[t] = 0;
                xp[t] = nullptr;
            }
        }
        float acc0[NT], acc1[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

        if constexpr (IsBlock32<Type>::value) {
            if (any_row) {
                constexpr int kBlockBytes = BlockBytes<Type>::value;
                const int blocks = k >> 5;
                const std::uint8_t* wrow0 = w + std::uint64_t(r0s) * blocks * kBlockBytes;
                const std::uint8_t* wrow1 = w + std::uint64_t(r1s) * blocks * kBlockBytes;
                const int block_local = lane >> 2;
                const int sub = lane & 3;
                const int ngroups = (blocks + 7) >> 3;
                for (int g = 0; g < ngroups; ++g) {
                    const int b = g * 8 + block_local;
                    if (b >= blocks) continue;
                    float vw0[8], vw1[8];
                    decode32_sub8<Type>(wrow0 + std::uint64_t(b) * kBlockBytes, sub, vw0);
                    decode32_sub8<Type>(wrow1 + std::uint64_t(b) * kBlockBytes, sub, vw1);
                    if constexpr (Type == kQ8_0) {
                        const int kbase = b * 32 + sub * 8;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (xp[t] == nullptr) continue;
                            const float4 xa = *reinterpret_cast<const float4*>(xp[t] + kbase);
                            const float4 xb = *reinterpret_cast<const float4*>(xp[t] + kbase + 4);
                            acc0[t] = fmaf(vw0[0], xa.x, acc0[t]);
                            acc1[t] = fmaf(vw1[0], xa.x, acc1[t]);
                            acc0[t] = fmaf(vw0[1], xa.y, acc0[t]);
                            acc1[t] = fmaf(vw1[1], xa.y, acc1[t]);
                            acc0[t] = fmaf(vw0[2], xa.z, acc0[t]);
                            acc1[t] = fmaf(vw1[2], xa.z, acc1[t]);
                            acc0[t] = fmaf(vw0[3], xa.w, acc0[t]);
                            acc1[t] = fmaf(vw1[3], xa.w, acc1[t]);
                            acc0[t] = fmaf(vw0[4], xb.x, acc0[t]);
                            acc1[t] = fmaf(vw1[4], xb.x, acc1[t]);
                            acc0[t] = fmaf(vw0[5], xb.y, acc0[t]);
                            acc1[t] = fmaf(vw1[5], xb.y, acc1[t]);
                            acc0[t] = fmaf(vw0[6], xb.z, acc0[t]);
                            acc1[t] = fmaf(vw1[6], xb.z, acc1[t]);
                            acc0[t] = fmaf(vw0[7], xb.w, acc0[t]);
                            acc1[t] = fmaf(vw1[7], xb.w, acc1[t]);
                        }
                    } else {
                        const int kbase = b * 32 + sub * 4;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (xp[t] == nullptr) continue;
                            const float4 xl = *reinterpret_cast<const float4*>(xp[t] + kbase);
                            const float4 xh = *reinterpret_cast<const float4*>(xp[t] + kbase + 16);
                            acc0[t] = fmaf(vw0[0], xl.x, acc0[t]);
                            acc1[t] = fmaf(vw1[0], xl.x, acc1[t]);
                            acc0[t] = fmaf(vw0[1], xl.y, acc0[t]);
                            acc1[t] = fmaf(vw1[1], xl.y, acc1[t]);
                            acc0[t] = fmaf(vw0[2], xl.z, acc0[t]);
                            acc1[t] = fmaf(vw1[2], xl.z, acc1[t]);
                            acc0[t] = fmaf(vw0[3], xl.w, acc0[t]);
                            acc1[t] = fmaf(vw1[3], xl.w, acc1[t]);
                            acc0[t] = fmaf(vw0[4], xh.x, acc0[t]);
                            acc1[t] = fmaf(vw1[4], xh.x, acc1[t]);
                            acc0[t] = fmaf(vw0[5], xh.y, acc0[t]);
                            acc1[t] = fmaf(vw1[5], xh.y, acc1[t]);
                            acc0[t] = fmaf(vw0[6], xh.z, acc0[t]);
                            acc1[t] = fmaf(vw1[6], xh.z, acc1[t]);
                            acc0[t] = fmaf(vw0[7], xh.w, acc0[t]);
                            acc1[t] = fmaf(vw1[7], xh.w, acc1[t]);
                        }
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
                float xv_direct[8];
                if constexpr (NT == 1) {
                    if (any_row && xp[0] != nullptr)
                        load_x8<Type>(xp[0] + kbase, lane, xv_direct);
                } else {
                    __syncthreads();
                    const int sw = (tid >> 5) * 36 + (tid & 31);
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (xp[t] != nullptr) s_x[t * 288 + sw] = xp[t][kbase + tid];
                    __syncthreads();
                }
                if (!any_row) continue;
                float vw0[8], vw1[8];
                int idx0[8], idx1[8];
                decode256<Type>(wrow0 + std::uint64_t(b) * kBlockBytes, lane, vw0, idx0);
                decode256<Type>(wrow1 + std::uint64_t(b) * kBlockBytes, lane, vw1, idx1);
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
                    for (int j = 0; j < 8; ++j) {
                        acc0[t] = fmaf(vw0[j], xv[j], acc0[t]);
                        acc1[t] = fmaf(vw1[j], xv[j], acc1[t]);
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
        acc = fmaf(weights[slot], partial[std::uint64_t(slot) * width + col], acc);
    }
    out[std::uint64_t(token) * width + col] = acc;
}

template <std::uint32_t Type>
std::uint64_t grouped_row_bytes(int k) {
    if constexpr (IsBlock256<Type>::value)
        return std::uint64_t(k >> 8) * BlockBytes<Type>::value;
    else if constexpr (IsBlock32<Type>::value)
        return std::uint64_t(k >> 5) * BlockBytes<Type>::value;
    else if constexpr (IsNvfp4<Type>::value)
        return std::uint64_t(k >> 6) * 36;
    else
        return std::uint64_t(k) * BlockBytes<Type>::value;
}

template <std::uint32_t Type, bool Clamped>
void launch_grouped_gate_up_impl(const std::uint8_t* const* wg, const std::uint8_t* const* wu,
                                 const int* counts, const int* offsets, int n_experts, int rows,
                                 int k, const float* x, int x_tokens, int max_count,
                                 const int* x_row_ids, int out_stride, float* out,
                                 float swiglu_limit, hipStream_t stream) {
    const unsigned gx = static_cast<unsigned>((rows + 15) / 16);
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const std::uint64_t wbytes =
        std::uint64_t(2) * std::uint64_t(n_experts) * std::uint64_t(rows) * grouped_row_bytes<Type>(k);
    const char* kernel_name = Clamped ? "grouped_moe_gate_up_clamped_r2_kernel"
                                      : "grouped_moe_gate_up_silu_r2_kernel";
    auto launch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
            kernel_name, gx, gy, 1, 256, 1, 1, 0,
            wbytes + std::uint64_t(x_tokens) * k * 4ull,
            std::uint64_t(x_tokens) * rows * 8ull);
        grouped_gate_up_r2_kernel<Type, NT, Clamped><<<dim3(gx, gy, 1), 256, 0, stream>>>(
            wg, wu, counts, offsets, n_experts, rows, k, x, x_tokens, x_row_ids, out_stride,
            out, swiglu_limit, ts.slot, ts.block_end);
        ::ninfer::rdna2::detail::trace_end_kernel();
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
void launch_grouped_gate_up(const std::uint8_t* const* wg, const std::uint8_t* const* wu,
                            const int* counts, const int* offsets, int n_experts, int rows,
                            int k, const float* x, int x_tokens, int max_count,
                            const int* x_row_ids, int out_stride, float* out,
                            hipStream_t stream) {
    launch_grouped_gate_up_impl<Type, false>(wg, wu, counts, offsets, n_experts, rows, k, x,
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
    launch_grouped_gate_up_impl<Type, true>(wg, wu, counts, offsets, n_experts, rows, k, x,
                                            x_tokens, max_count, x_row_ids, out_stride, out,
                                            swiglu_limit, stream);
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
        auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
            "grouped_moe_down_r2_kernel", gx, gy, 1, 256, 1, 1, 0, wbytes,
            std::uint64_t(max_count) * rows * 8ull);
        grouped_down_r2_kernel<Type, NT><<<dim3(gx, gy, 1), 256, 0, stream>>>(
            w, counts, offsets, n_experts, rows, k, x, x_stride, out, out_stride, ts.slot,
            ts.block_end);
        ::ninfer::rdna2::detail::trace_end_kernel();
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

template <bool Clamped>
bool grouped_moe_gate_up_impl_f32(std::uint32_t type, const void* const* gate_ptrs,
                                  const void* const* up_ptrs, const int* counts,
                                  const int* slot_offsets, int n_experts, int rows, int k,
                                  const float* x, int x_tokens, int max_count,
                                  const int* x_row_ids, int out_stride, float* out,
                                  float swiglu_limit, hipStream_t stream) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || x_tokens <= 0 || max_count <= 0) return false;
    const auto* wg = reinterpret_cast<const std::uint8_t* const*>(gate_ptrs);
    const auto* wu = reinterpret_cast<const std::uint8_t* const*>(up_ptrs);
    auto run = [&](auto type_tag) {
        constexpr std::uint32_t Type = decltype(type_tag)::value;
        if constexpr (Clamped) {
            launch_grouped_gate_up_clamped<Type>(wg, wu, counts, slot_offsets, n_experts, rows,
                                                 k, x, x_tokens, max_count, x_row_ids,
                                                 out_stride, out, swiglu_limit, stream);
        } else {
            launch_grouped_gate_up<Type>(wg, wu, counts, slot_offsets, n_experts, rows, k, x,
                                         x_tokens, max_count, x_row_ids, out_stride, out,
                                         stream);
        }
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
    case kQ2_K: run(std::integral_constant<std::uint32_t, kQ2_K>{}); return true;
    case kQ3_K: run(std::integral_constant<std::uint32_t, kQ3_K>{}); return true;
    case kQ4_K: run(std::integral_constant<std::uint32_t, kQ4_K>{}); return true;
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
    return grouped_moe_gate_up_impl_f32<false>(type, gate_ptrs, up_ptrs, counts, slot_offsets,
                                               n_experts, rows, k, x, x_tokens, max_count,
                                               x_row_ids, out_stride, out, 0.0f, stream);
}

bool grouped_moe_gate_up_clamped_f32(std::uint32_t type, const void* const* gate_ptrs,
                                     const void* const* up_ptrs, const int* counts,
                                     const int* slot_offsets, int n_experts, int rows, int k,
                                     const float* x, int x_tokens, int max_count,
                                     const int* x_row_ids, int out_stride, float* out,
                                     float swiglu_limit, hipStream_t stream) {
    return grouped_moe_gate_up_impl_f32<true>(type, gate_ptrs, up_ptrs, counts, slot_offsets,
                                              n_experts, rows, k, x, x_tokens, max_count,
                                              x_row_ids, out_stride, out, swiglu_limit, stream);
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
    case kQ2_K: launch_grouped_down<kQ2_K>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ3_K: launch_grouped_down<kQ3_K>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
    case kQ4_K: launch_grouped_down<kQ4_K>(w, counts, slot_offsets, n_experts, rows, k, x, x_stride, out, out_stride, max_count, stream); return true;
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "grouped_moe_reduce_kernel", gx, gy, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * top_k * width * 4ull,
        std::uint64_t(tokens) * width * 4ull);
    grouped_moe_reduce_kernel<<<dim3(gx, gy, 1), 256, 0, stream>>>(
        partial, weights, token_routes, tokens, top_k, width, out, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void quantize_x_i8_f32(const float* x, int rows, int k, std::int8_t* xq, float* sx,
                       std::int32_t* sumq, hipStream_t stream) {
    if (rows <= 0 || k <= 0) return;
    const int blocks_per_row = k >> 5;
    const int total = rows * blocks_per_row;
    const unsigned grid = static_cast<unsigned>((total + 7) / 8);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "quantize_x_i8_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(rows) * k * 4ull,
        std::uint64_t(rows) * k + std::uint64_t(total) * 8ull);
    quantize_x_i8_kernel<<<grid, 256, 0, stream>>>(x, rows, k, xq, sx, sumq, ts.slot,
                                                    ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "quantize_x_i8_x2_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(rows) * k * 4ull,
        std::uint64_t(rows) * k * 2ull + std::uint64_t(total) * 16ull);
    quantize_x_i8_x2_kernel<<<grid, 256, 0, stream>>>(
        x, rows, k, xq0, xq1, sx0, sx1, sumq0, sumq1, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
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
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "matmul_q8_0_i8_fused_t1_kernel", row_blocks, 1, 1, 256, 1, 1,
        static_cast<unsigned>(smem), wbytes + std::uint64_t(k) * 4ull,
        std::uint64_t(rows) * 4ull);
    matmul_q8_0_i8_fused_t1_kernel<<<row_blocks, 256, smem, stream>>>(
        w, rows, k, x, out, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void matmul_q8_0_i8_f32(const void* w_dev, int rows, int k, const std::int8_t* xq,
                        const float* sx, int tokens, int out_stride, float* out,
                        hipStream_t stream) {
    if (rows <= 0 || k <= 0 || tokens <= 0 || (k & 31) != 0) return;
    const auto* w = static_cast<const std::uint8_t*>(w_dev);
    const std::uint64_t wbytes = std::uint64_t(rows) * std::uint64_t(k >> 5) * 34ull;
    // Padded token widths: inactive token slots are masked inside the kernel, so a 9..16-token
    // group reads its weight matrix once. NT=16 keeps 32 accumulators per lane (no spill) and
    // cuts T=50 weight passes from 7 (NT=8) to 4, while all warps in a block share x in L1.
    // Small token groups (<=4) use NROW=4 rows per warp to amortize each x load over four rows.
    const int nt = tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4
                  : tokens <= 8 ? 8 : 16;
    const unsigned token_blocks = static_cast<unsigned>((tokens + nt - 1) / nt);
    const int nrow = nt <= 4 ? 4 : 2;
    const unsigned row_blocks = static_cast<unsigned>((rows + 8 * nrow - 1) / (8 * nrow));
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "matmul_q8_0_i8_kernel", token_blocks, row_blocks, 1, 256, 1, 1, 0,
        wbytes * std::uint64_t(token_blocks),
        std::uint64_t(tokens) * std::uint64_t(rows) * 4ull);
    const dim3 grid(token_blocks, row_blocks, 1);
    switch (nt) {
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
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

bool ggml_i8_type_supported(std::uint32_t type) {
    return type == kQ8_0 || type == kQ4_K || type == kQ5_K || type == kQ6_K ||
           type == kIQ2_XXS;
}

template <std::uint32_t Type>
void launch_grouped_gate_up_i8(const std::uint8_t* const* wg, const std::uint8_t* const* wu,
                               const int* counts, const int* offsets, int n_experts,
                               int rows, int k, const std::int8_t* xq, const float* sx,
                               const std::int32_t* sumq, int x_tokens, int max_count,
                               const int* x_row_ids, int out_stride, float* out,
                               hipStream_t stream, const std::int8_t* xq2 = nullptr,
                               const float* sx2 = nullptr,
                               const std::int32_t* sumq2 = nullptr) {
    const unsigned gx = static_cast<unsigned>((rows + 15) / 16);
    const unsigned gy = static_cast<unsigned>(std::max(1, n_experts));
    const std::uint64_t wbytes =
        std::uint64_t(2) * std::uint64_t(n_experts) * std::uint64_t(rows) *
        grouped_row_bytes<Type>(k);
    auto launch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
            "grouped_moe_gate_up_silu_i8_kernel", gx, gy, 1, 256, 1, 1, 0,
            wbytes + std::uint64_t(x_tokens) * k,
            std::uint64_t(x_tokens) * rows * 4ull);
        if (xq2) {
            grouped_gate_up_silu_i8_kernel<Type, NT, true>
                <<<dim3(gx, gy, 1), 256, 0, stream>>>(
                    wg, wu, counts, offsets, n_experts, rows, k, xq, sx, sumq, xq2, sx2,
                    sumq2, x_tokens, x_row_ids, out_stride, out, ts.slot, ts.block_end);
        } else {
            grouped_gate_up_silu_i8_kernel<Type, NT, false>
                <<<dim3(gx, gy, 1), 256, 0, stream>>>(
                    wg, wu, counts, offsets, n_experts, rows, k, xq, sx, sumq, nullptr,
                    nullptr, nullptr, x_tokens, x_row_ids, out_stride, out, ts.slot,
                    ts.block_end);
        }
        ::ninfer::rdna2::detail::trace_end_kernel();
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
        auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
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
        ::ninfer::rdna2::detail::trace_end_kernel();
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
    switch (type) {
    case kQ8_0: launch_grouped_gate_up_i8<kQ8_0>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ4_K: launch_grouped_gate_up_i8<kQ4_K>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ5_K: launch_grouped_gate_up_i8<kQ5_K>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kQ6_K: launch_grouped_gate_up_i8<kQ6_K>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    case kIQ2_XXS: launch_grouped_gate_up_i8<kIQ2_XXS>(wg, wu, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, x_tokens, max_count, x_row_ids, out_stride, out, stream); return true;
    default: return false;
    }
}

bool grouped_moe_down_i8_f32(std::uint32_t type, const void* const* w_ptrs, const int* counts,
                             const int* slot_offsets, int n_experts, int rows, int k,
                             const std::int8_t* xq, const float* sx, const std::int32_t* sumq,
                             int max_count, float* out, int out_stride, hipStream_t stream) {
    if (n_experts <= 0 || rows <= 0 || k <= 0 || max_count <= 0 || (k & 31) != 0)
        return false;
    const auto* w = reinterpret_cast<const std::uint8_t* const*>(w_ptrs);
    switch (type) {
    case kQ8_0: launch_grouped_down_i8<kQ8_0>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kQ4_K: launch_grouped_down_i8<kQ4_K>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kQ5_K: launch_grouped_down_i8<kQ5_K>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kQ6_K: launch_grouped_down_i8<kQ6_K>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
    case kIQ2_XXS: launch_grouped_down_i8<kIQ2_XXS>(w, counts, slot_offsets, n_experts, rows, k, xq, sx, sumq, max_count, out, out_stride, stream); return true;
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
        auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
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
        ::ninfer::rdna2::detail::trace_end_kernel();
        t0 += nt;
    }
    NINFER_HIP_CHECK(hipGetLastError());
}

void mla_v_q4k_batched_f32(const void* kv_b_dev, int heads, int vdim, int kv_rank, int tokens,
                           const float* latent, float* out, int out_stride, hipStream_t stream) {
    mla_v_batched_q4k_f32(kv_b_dev, 2 * vdim, vdim, heads, vdim, kv_rank, tokens, latent, out,
                          out_stride, stream);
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "rmsnorm_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * (std::uint64_t(width) * 4ull + 256ull),
        std::uint64_t(tokens) * std::uint64_t(width) * 4ull);
    rmsnorm_kernel<<<grid, 256, 0, stream>>>(x, weight, eps, tokens, width, out, row_stride,
                                             ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void rmsnorm_aux_pack_f32(const float* features, const float* aux_weights, float eps,
                          int tokens, int row_stride_rows, int aux_count, int width,
                          float* out, hipStream_t stream) {
    if (tokens <= 0 || aux_count <= 0 || width <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * aux_count);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "rmsnorm_aux_pack_kernel", grid, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * aux_count * std::uint64_t(width) * 8ull,
        std::uint64_t(tokens) * aux_count * std::uint64_t(width) * 4ull);
    rmsnorm_aux_pack_kernel<<<grid, 256, 0, stream>>>(features, aux_weights, eps, tokens,
                                                       row_stride_rows, aux_count, width, out,
                                                       ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void copy_f32(const float* src, float* dst, int n, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "copy_f32_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(n) * 8ull,
        std::uint64_t(n) * 4ull);
    copy_f32_kernel<<<blocks, 256, 0, stream>>>(src, dst, n, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void rmsnorm_heads_f32(float* x, const float* weight, float eps, int tokens, int heads,
                       int head_dim, hipStream_t stream) {
    if (tokens <= 0 || heads <= 0) return;
    const int blocks = tokens * heads;
    const unsigned grid = static_cast<unsigned>(blocks);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "rmsnorm_heads_kernel", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * heads * head_dim * 8ull,
        std::uint64_t(tokens) * heads * head_dim * 4ull);
    rmsnorm_heads_kernel<<<grid, 32, 0, stream>>>(x, weight, eps, tokens, heads, head_dim,
                                                  ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void add_inplace_f32(float* dst, const float* src, int n, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel("add_inplace_kernel", blocks, 1, 1, 256, 1, 1, 0,
                                         std::uint64_t(n) * 8ull, std::uint64_t(n) * 4ull);
    add_inplace_kernel<<<blocks, 256, 0, stream>>>(dst, src, n, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void add_bias_rows_f32(float* x, const float* bias, int tokens, int width,
                       hipStream_t stream) {
    if (tokens <= 0 || width <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * width;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "add_bias_rows_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
    add_bias_rows_kernel<<<blocks, 256, 0, stream>>>(x, bias, tokens, width, ts.slot,
                                                     ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void relu2_mul_f32(const float* gate, const float* up, int n, float* out,
                   hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "relu2_mul_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(n) * 8ull, std::uint64_t(n) * 4ull);
    relu2_mul_kernel<<<blocks, 256, 0, stream>>>(gate, up, n, out, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void silu_mul_f32(const float* gate, const float* up, int n, float* out, hipStream_t stream,
                  float gate_clamp, float up_clamp) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::int64_t(n) + 255) / 256);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel("silu_mul_kernel", blocks, 1, 1, 256, 1, 1, 0,
                                         std::uint64_t(n) * 8ull, std::uint64_t(n) * 4ull);
    silu_mul_kernel<<<blocks, 256, 0, stream>>>(gate, up, n, out, gate_clamp, up_clamp, ts.slot,
                                                ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void rope_f32(float* x, const int* positions, int tokens, int heads, int head_dim,
              int rope_start, int rope_dim, const float* inv_freq, bool interleaved,
              hipStream_t stream, int token_stride, int head_stride, float rope_scale) {
    if (tokens <= 0 || heads <= 0) return;
    if (token_stride <= 0) token_stride = heads * head_dim;
    if (head_stride <= 0) head_stride = head_dim;
    const int blocks = tokens * heads;
    const unsigned grid = static_cast<unsigned>(blocks);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "rope_kernel", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull +
            std::uint64_t(tokens) * 4ull,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull);
    rope_kernel<<<grid, 32, 0, stream>>>(x, positions, 0, tokens, heads, head_dim, rope_start,
                                         rope_dim, inv_freq, interleaved, token_stride,
                                         head_stride, rope_scale, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void rope_pos_f32(float* x, int pos0, int tokens, int heads, int head_dim, int rope_start,
                  int rope_dim, const float* inv_freq, bool interleaved, hipStream_t stream,
                  int token_stride, int head_stride, float rope_scale) {
    if (tokens <= 0 || heads <= 0) return;
    if (token_stride <= 0) token_stride = heads * head_dim;
    if (head_stride <= 0) head_stride = head_dim;
    const int blocks = tokens * heads;
    const unsigned grid = static_cast<unsigned>(blocks);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "rope_kernel", grid, 1, 1, 32, 1, 1, 0,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull,
        std::uint64_t(tokens) * heads * std::uint64_t(rope_dim) * 4ull);
    rope_kernel<<<grid, 32, 0, stream>>>(x, nullptr, pos0, tokens, heads, head_dim, rope_start,
                                         rope_dim, inv_freq, interleaved, token_stride,
                                         head_stride, rope_scale, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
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
        auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
            "rope_rows_kernel", grid, 1, 1, 32, 1, 1, 0,
            std::uint64_t(chunk) * heads * std::uint64_t(rope_dim) * 4ull +
                std::uint64_t(chunk) * 4ull,
            std::uint64_t(chunk) * heads * std::uint64_t(rope_dim) * 4ull);
        rope_rows_kernel<<<grid, 32, 0, stream>>>(
            x + std::uint64_t(r0) * std::uint64_t(token_stride), rp, chunk, heads, head_dim,
            rope_start, rope_dim, inv_freq, interleaved, token_stride, head_stride, rope_scale,
            ts.slot, ts.block_end);
        ::ninfer::rdna2::detail::trace_end_kernel();
        NINFER_HIP_CHECK(hipGetLastError());
    }
}

void argmax_rows_f32(const float* logits, int rows, int vocab, int valid, std::int32_t* out,
                     hipStream_t stream) {
    if (rows <= 0 || valid <= 0) return;
    const unsigned grid = static_cast<unsigned>(rows);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "argmax_rows_kernel", grid, 1, 1, 1024, 1, 1, 0, std::uint64_t(rows) * vocab * 4ull,
        std::uint64_t(rows) * 4ull);
    argmax_rows_kernel<<<grid, 1024, 0, stream>>>(logits, rows, vocab, valid, out, nullptr,
                                                  ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void argmax_rows_with_prob_f32(const float* logits, int rows, int vocab, int valid,
                               std::int32_t* out, float* out_prob, hipStream_t stream) {
    if (rows <= 0 || valid <= 0) return;
    const unsigned grid = static_cast<unsigned>(rows);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "argmax_rows_kernel", grid, 1, 1, 1024, 1, 1, 0, std::uint64_t(rows) * vocab * 4ull,
        std::uint64_t(rows) * 8ull);
    argmax_rows_kernel<<<grid, 1024, 0, stream>>>(logits, rows, vocab, valid, out, out_prob,
                                                  ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void kv_store_bf16(std::uint16_t* k_cache, std::uint16_t* v_cache, const float* k,
                   const float* v, int tokens, int pos0, int kv_heads, int head_dim,
                   int max_context, hipStream_t stream, int cache_rows) {
    if (tokens <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * kv_heads * head_dim;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "kv_store_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 8ull,
        std::uint64_t(total) * 4ull);
    kv_store_kernel<<<blocks, 256, 0, stream>>>(k_cache, v_cache, k, v, tokens, pos0, kv_heads,
                                                head_dim, max_context, cache_rows, ts.slot,
                                                ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void attention_gqa_f32(const float* q, const std::uint16_t* k_cache,
                       const std::uint16_t* v_cache, int tokens, int pos0, int max_context,
                       int q_heads, int kv_heads, int head_dim, float* out,
                       hipStream_t stream, float score_scale, int window, int cache_rows) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    if (tokens >= 8 && head_dim <= 256 && (head_dim & 3) == 0 && kv_heads > 0 &&
        q_heads % kv_heads == 0) {
        const int q_per_kv = q_heads / kv_heads;
        if (q_per_kv >= 8 && q_per_kv <= 32) {
            const unsigned grid = static_cast<unsigned>(tokens * kv_heads);
            const unsigned threads = static_cast<unsigned>(q_per_kv * 32);
            const int gsmem = 16 * 2 * head_dim * int(sizeof(float));
            auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
                "attention_gqa_grouped_kernel", grid, 1, 1, threads, 1, 1,
                static_cast<unsigned>(gsmem),
                std::uint64_t(tokens) * q_heads * head_dim * 4ull +
                    std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim *
                        4ull,
                std::uint64_t(tokens) * q_heads * head_dim * 4ull);
            attention_gqa_grouped_kernel<<<grid, threads, gsmem, stream>>>(
                q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, head_dim,
                out, score_scale, window, cache_rows, ts.slot, ts.block_end);
            ::ninfer::rdna2::detail::trace_end_kernel();
            NINFER_HIP_CHECK(hipGetLastError());
            return;
        }
    }
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    const unsigned grid = static_cast<unsigned>(blocks);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "attention_gqa_kernel", grid, 1, 1, 128, 1, 1, static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim * 4ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    attention_gqa_kernel<<<grid, 128, smem, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, head_dim, out,
        score_scale, window, cache_rows, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "kv_store_int8_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * head_dim * 8ull, bytes);
    kv_store_int8_kernel<<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, head_dim, max_context, cache_rows,
        ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void attention_gqa_int8_f32(const float* q, const std::uint8_t* k_cache,
                            const std::uint8_t* v_cache, int tokens, int pos0,
                            int max_context, int q_heads, int kv_heads, int head_dim,
                            float* out, hipStream_t stream, float score_scale, int window,
                            int cache_rows) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "attention_gqa_int8_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                (head_dim + 8ull),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    attention_gqa_int8_kernel<<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, head_dim, out,
        score_scale, window, cache_rows, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "kv_store_rot_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 32) * 8ull,
        std::uint64_t(tokens) * kv_heads * (k_block + v_block));
    kv_store_rot_kernel<R, KBits, VBits><<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, max_context, cache_rows, ts.slot,
        ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

template <int R, int KBits, int VBits>
void launch_attention_gqa_rot(const float* q, const std::uint8_t* k_cache,
                              const std::uint8_t* v_cache, int tokens, int pos0,
                              int max_context, int q_heads, int kv_heads, float* out,
                              float score_scale, int window, int cache_rows,
                              hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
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
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        kname, blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 32) * 8ull + q_read,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 18) * 2ull);
    kv_store_nvfp4_kernel<R, FlagMode><<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, max_context, cache_rows, q, q_heads,
        ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

template <int R, bool FlagRotK>
void launch_attention_gqa_nvfp4(const float* q, const std::uint8_t* k_cache,
                                const std::uint8_t* v_cache, int tokens, int pos0,
                                int max_context, int q_heads, int kv_heads, float* out,
                                float score_scale, int window, int cache_rows,
                                hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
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
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_kv_store_saw(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                         const float* v, int tokens, int pos0, int kv_heads,
                         int max_context, int cache_rows, hipStream_t stream) {
    const int warps = tokens * kv_heads;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "kv_store_saw_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 32) * 8ull,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 16 + 8) * 2ull);
    kv_store_saw_kernel<R><<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, max_context, cache_rows, ts.slot,
        ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_attention_gqa_saw(const float* q, const std::uint8_t* k_cache,
                              const std::uint8_t* v_cache, int tokens, int pos0,
                              int max_context, int q_heads, int kv_heads, float* out,
                              float score_scale, int window, int cache_rows,
                              hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "attention_gqa_saw_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                std::size_t(R * 32) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_saw_kernel<R><<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out, score_scale,
        window, cache_rows, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_kv_store_nvfp4_qjl(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                               const float* v, int tokens, int pos0, int kv_heads,
                               int max_context, int cache_rows, hipStream_t stream) {
    const int warps = tokens * kv_heads;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "kv_store_nvfp4_qjl_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 32) * 8ull,
        std::uint64_t(tokens) * kv_heads * std::size_t(R * 16 + R * 2 + R * 4 + 1) +
            std::uint64_t(tokens) * kv_heads * std::size_t(R * 16 + R * 2));
    kv_store_nvfp4_qjl_kernel<R><<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, max_context, cache_rows, ts.slot,
        ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_attention_gqa_nvfp4_qjl(const float* q, const std::uint8_t* k_cache,
                                    const std::uint8_t* v_cache, int tokens, int pos0,
                                    int max_context, int q_heads, int kv_heads, float* out,
                                    float score_scale, int window, int cache_rows,
                                    hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "attention_gqa_nvfp4_qjl_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                std::size_t(R * 32) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_nvfp4_qjl_kernel<R><<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out, score_scale,
        window, cache_rows, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_kv_store_kvlinc(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                            const float* v, int tokens, int pos0, int kv_heads, int rows,
                            hipStream_t stream) {
    const int H = kv_heads;
    constexpr int D = 32 * R;
    const int warps = tokens * H;
    const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "kv_store_kvlinc_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * H * D * 8ull, std::uint64_t(tokens) * H * D * 4ull);
    kv_store_kvlinc_kernel<R><<<blocks, 256, 0, stream>>>(
        k_cache, v_cache, k, v, tokens, pos0, kv_heads, rows, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

template <int R, bool Qjl>
void launch_kv_finalize_kvlinc(std::uint8_t* k_cache, std::uint8_t* v_cache, int group,
                               int kv_heads, int rows, hipStream_t stream) {
    const int H = kv_heads;
    constexpr int D = 32 * R;
    {
        const unsigned blocks = static_cast<unsigned>((H + 7) / 8);
        auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
            "kv_finalize_kvlinc_k_kernel", blocks, 1, 1, 256, 1, 1, 0,
            std::uint64_t(kKvLinCTokenGroup) * H * D * 2ull,
            std::uint64_t(kKvLinCTokenGroup) * H * D * 19ull / 16ull +
                std::uint64_t(H) * D * 4ull +
                (Qjl ? std::uint64_t(kKvLinCTokenGroup) * H * (R * 4 + 4) : 0ull));
        kv_finalize_kvlinc_k_kernel<R, Qjl><<<blocks, 256, 0, stream>>>(
            k_cache, group, kv_heads, rows, ts.slot, ts.block_end);
        ::ninfer::rdna2::detail::trace_end_kernel();
        NINFER_HIP_CHECK(hipGetLastError());
    }
    {
        const int warps = kKvLinCTokenGroup * H;
        const unsigned blocks = static_cast<unsigned>((warps + 7) / 8);
        auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
            "kv_finalize_kvlinc_v_kernel", blocks, 1, 1, 256, 1, 1, 0,
            std::uint64_t(kKvLinCTokenGroup) * H * D * 2ull,
            std::uint64_t(kKvLinCTokenGroup) * H * (D / 4 + (D / 128) * 4) * 2ull);
        kv_finalize_kvlinc_v_kernel<R><<<blocks, 256, 0, stream>>>(
            v_cache, group, kv_heads, rows, ts.slot, ts.block_end);
        ::ninfer::rdna2::detail::trace_end_kernel();
        NINFER_HIP_CHECK(hipGetLastError());
    }
}

template <int R, bool Qjl>
void launch_attention_gqa_kvlinc(const float* q, const std::uint8_t* k_cache,
                                 const std::uint8_t* v_cache, int tokens, int pos0,
                                 int max_context, int q_heads, int kv_heads, float* out,
                                 float score_scale, int window, hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(tokens * q_heads);
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "attention_gqa_kvlinc_kernel", blocks, 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads *
                std::size_t(R * 32) * 4ull,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_kvlinc_kernel<R, Qjl><<<blocks, 128, smem, stream>>>(
        q, k_cache, v_cache, tokens, pos0, max_context, q_heads, kv_heads, out, score_scale,
        window, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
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
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void launch_attention_gqa_rot_stream_finalize(const float* state_m, const float* state_l,
                                              const float* state_acc, int tokens,
                                              int q_heads, float* out, hipStream_t stream) {
    const int blocks = tokens * q_heads;
    const std::uint64_t state_bytes =
        std::uint64_t(tokens) * q_heads * 4ull * std::size_t(R * 32 + 2) * 4ull;
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "attention_gqa_rot_stream_finalize_kernel", static_cast<unsigned>(blocks), 1, 1, 32,
        1, 1, 0, state_bytes,
        std::uint64_t(tokens) * q_heads * std::size_t(R * 32) * 4ull);
    attention_gqa_rot_stream_finalize_kernel<R>
        <<<static_cast<unsigned>(blocks), 32, 0, stream>>>(state_m, state_l, state_acc,
                                                           tokens, q_heads, out, ts.slot,
                                                           ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

template <int R>
void dispatch_attention_gqa_rot_stream_chunk(
    int k_bits, int v_bits, const float* q, const std::uint8_t* k_stage,
    const std::uint8_t* v_stage, int stage_rows, int tokens, int q_pos0, int chunk_pos0,
    int chunk_rows, int q_heads, int kv_heads, float score_scale, float* state_m,
    float* state_l, float* state_acc, bool reset, hipStream_t stream) {
    if (k_bits == 2 && v_bits == 2)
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

std::size_t kv_rot_bytes(int rows, int kv_heads, int head_dim, int bits) {
    if (rows <= 0 || kv_heads <= 0 ||
        !(bits == 2 || bits == 4 || bits == 8 || bits == 16 || bits == 32 ||
          bits == 48 || bits == 64 || bits == 96 || bits == 128 || bits == 129) ||
        !(head_dim == 32 || head_dim == 64 || head_dim == 128 || head_dim == 256 ||
          head_dim == 512))
        throw std::invalid_argument("kv_rot_bytes: unsupported geometry");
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
                  const float* q, int q_heads) {
    if (tokens <= 0) return;
    if ((k_bits == 48 || v_bits == 48) && !(k_bits == 48 && v_bits == 48))
        throw std::invalid_argument("kv_store_rot: saw-int4 requires both K and V");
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
                           int window, int cache_rows) {
    if (tokens <= 0) return;
    if ((k_bits == 48 || v_bits == 48) && !(k_bits == 48 && v_bits == 48))
        throw std::invalid_argument("attention_gqa_rot_f32: saw-int4 requires both K and V");
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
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
                                           int head_dim, float* out, hipStream_t stream) {
    if (tokens <= 0) return;
    switch (head_dim) {
    case 32:
        launch_attention_gqa_rot_stream_finalize<1>(state_m, state_l, state_acc, tokens,
                                                    q_heads, out, stream);
        break;
    case 64:
        launch_attention_gqa_rot_stream_finalize<2>(state_m, state_l, state_acc, tokens,
                                                    q_heads, out, stream);
        break;
    case 128:
        launch_attention_gqa_rot_stream_finalize<4>(state_m, state_l, state_acc, tokens,
                                                    q_heads, out, stream);
        break;
    case 256:
        launch_attention_gqa_rot_stream_finalize<8>(state_m, state_l, state_acc, tokens,
                                                    q_heads, out, stream);
        break;
    case 512:
        launch_attention_gqa_rot_stream_finalize<16>(state_m, state_l, state_acc, tokens,
                                                     q_heads, out, stream);
        break;
    default:
        throw std::invalid_argument(
            "attention_gqa_rot_stream_finalize_f32: unsupported head_dim");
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
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "kv_store_paged_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
    kv_store_paged_kernel<<<blocks, 256, 0, stream>>>(
        page_table, k, v, tokens, pos0, kv_heads, head_dim, tpp, max_context, ts.slot,
        ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void attention_gqa_paged_f32(const float* q, const std::uint64_t* page_table, int tokens,
                             int pos0, int q_heads, int kv_heads, int head_dim, int tpp,
                             float* out, hipStream_t stream, float score_scale, int window) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "attention_gqa_paged_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim * 4ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    attention_gqa_paged_kernel<<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, page_table, tokens, pos0, q_heads, kv_heads, head_dim, tpp, out, score_scale,
        window, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void kv_store_paged_page_bf16(const std::uint64_t* page_table, const float* k, const float* v,
                              int tokens, int pos0, int kv_heads, int head_dim, int tpp,
                              int max_context, int cache_rows, hipStream_t stream) {
    if (tokens <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * kv_heads * head_dim;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "kv_store_paged_page_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
    kv_store_paged_page_kernel<<<blocks, 256, 0, stream>>>(
        page_table, k, v, tokens, pos0, kv_heads, head_dim, tpp, max_context, cache_rows,
        ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void attention_gqa_paged_page_f32(const float* q, const std::uint64_t* page_table,
                                  int tokens, int pos0, int q_heads, int kv_heads,
                                  int head_dim, int tpp, float* out, hipStream_t stream,
                                  float score_scale, int window, int cache_rows) {
    if (tokens <= 0) return;
    if (score_scale <= 0.0f) score_scale = 1.0f / sqrtf(float(head_dim));
    const int blocks = tokens * q_heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "attention_gqa_paged_page_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * q_heads * head_dim * 4ull +
            std::uint64_t(tokens) * (pos0 + 1 + tokens / 2) * kv_heads * head_dim * 4ull,
        std::uint64_t(tokens) * q_heads * head_dim * 4ull);
    attention_gqa_paged_page_kernel<<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q, page_table, tokens, pos0, q_heads, kv_heads, head_dim, tpp, out, score_scale,
        window, cache_rows, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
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
        auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
            "kv_store_paged_rows_kernel", blocks, 1, 1, 256, 1, 1, 0,
            std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
        kv_store_paged_rows_kernel<<<blocks, 256, 0, stream>>>(
            tp, rp, k + std::size_t(r0) * row_elems, v + std::size_t(r0) * row_elems, chunk,
            kv_heads, head_dim, tpp, max_context, cache_rows, ts.slot, ts.block_end);
        ::ninfer::rdna2::detail::trace_end_kernel();
        NINFER_HIP_CHECK(hipGetLastError());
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
        auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
            "attention_gqa_paged_rows_kernel", blocks, 1, 1, 128, 1, 1,
            static_cast<unsigned>(smem),
            std::uint64_t(chunk) * q_heads * head_dim * 4ull +
                std::uint64_t(chunk) * (max_pos + 1) * kv_heads * head_dim * 4ull,
            std::uint64_t(chunk) * q_heads * head_dim * 4ull);
        attention_gqa_paged_rows_kernel<<<blocks, 128, smem, stream>>>(
            q + std::size_t(r0) * row_elems, tp, rp, chunk, q_heads, kv_heads, head_dim, tpp,
            out + std::size_t(r0) * row_elems, score_scale, window, cache_rows, ts.slot,
            ts.block_end);
        ::ninfer::rdna2::detail::trace_end_kernel();
        NINFER_HIP_CHECK(hipGetLastError());
    }
}

void attn_gate_softplus_mul_f32(float* out, const float* gate, int tokens, int heads,
                                int head_dim, hipStream_t stream) {
    if (tokens <= 0 || heads <= 0 || head_dim <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * heads);
    const std::uint64_t bytes = std::uint64_t(tokens) * heads * head_dim * 4ull;
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "attn_gate_softplus_mul_kernel", grid, 1, 1, 128, 1, 1, 0, bytes, bytes);
    attn_gate_softplus_mul_kernel<<<grid, 128, 0, stream>>>(out, gate, tokens, heads, head_dim,
                                                            ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void route_sigmoid_topk_f32(const float* logits, const float* bias, int tokens, int n_experts,
                            int top_k, bool normalize, float scale, std::int32_t* out_ids,
                            float* out_weights, hipStream_t stream) {
    if (tokens <= 0) return;
    if (n_experts > 512)
        throw std::invalid_argument("ggml::route_sigmoid_topk_f32: >512 experts not supported");
    const unsigned blocks = static_cast<unsigned>((tokens + 7) / 8);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "route_sigmoid_topk_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * n_experts * 8ull,
        std::uint64_t(tokens) * top_k * 8ull);
    route_sigmoid_topk_kernel<<<blocks, 256, 0, stream>>>(
        logits, bias, tokens, n_experts, top_k, normalize, scale, out_ids, out_weights, ts.slot,
        ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void route_topk_f32(const float* logits, int tokens, int n_experts, int top_k, bool normalize,
                    std::int32_t* out_ids, float* out_weights, hipStream_t stream) {
    if (tokens <= 0) return;
    if (n_experts > 512)
        throw std::invalid_argument("ggml::route_topk_f32: >512 experts not supported");
    const unsigned blocks = static_cast<unsigned>((tokens + 7) / 8);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "route_topk_kernel", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(tokens) * n_experts * 4ull,
        std::uint64_t(tokens) * top_k * 8ull);
    route_topk_kernel<<<blocks, 256, 0, stream>>>(logits, tokens, n_experts, top_k, normalize,
                                                  out_ids, out_weights, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void moe_scatter_add_f32(float* dst, const float* src, const std::int32_t* token_ids,
                         const float* weights, int count, int width, hipStream_t stream) {
    if (count <= 0) return;
    const std::int64_t total = std::int64_t(count) * width;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "moe_scatter_add_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 8ull,
        std::uint64_t(total) * 4ull);
    moe_scatter_add_kernel<<<blocks, 256, 0, stream>>>(dst, src, token_ids, weights, count,
                                                       width, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void gather_rows_f32(const float* src, const std::int32_t* row_ids, int count, int width,
                     float* dst, hipStream_t stream) {
    if (count <= 0) return;
    const std::int64_t total = std::int64_t(count) * width;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "gather_rows_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 8ull,
        std::uint64_t(total) * 4ull);
    gather_rows_kernel<<<blocks, 256, 0, stream>>>(src, row_ids, count, width, dst, ts.slot,
                                                   ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void row_store_bf16(std::uint16_t* dst, const float* src, int tokens, int pos0, int width,
                    int max_context, hipStream_t stream) {
    if (tokens <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * width;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "row_store_bf16_kernel", blocks, 1, 1, 256, 1, 1, 0, std::uint64_t(total) * 4ull,
        std::uint64_t(total) * 2ull);
    row_store_bf16_kernel<<<blocks, 256, 0, stream>>>(dst, src, tokens, pos0, width, max_context,
                                                      ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void mla_absorb_q4k(const void* kv_b_dev, int tokens, int heads, int nope_dim, int kv_rank,
                    int rope_dim, const float* q_proj, int q_row_stride, int head_dim_q,
                    float* q_cat, hipStream_t stream) {
    if (tokens <= 0) return;
    dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads), 1);
    const int smem = (8 * 512 + 128) * int(sizeof(float));
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "mla_absorb_q4k_kernel", grid.x, grid.y, 1, 256, 1, 1, static_cast<unsigned>(smem),
        std::uint64_t(tokens) * heads * std::uint64_t(nope_dim) * 288ull,
        std::uint64_t(tokens) * heads * std::uint64_t(kv_rank + rope_dim) * 4ull);
    mla_absorb_q4k_kernel<<<grid, 256, smem, stream>>>(
        static_cast<const std::uint8_t*>(kv_b_dev), tokens, heads, nope_dim, kv_rank, rope_dim,
        q_proj, q_row_stride, head_dim_q, q_cat, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

namespace {
template <std::uint32_t Type>
void launch_mla_absorb_block32(const std::uint8_t* wk_b, int tokens, int heads, int nope_dim,
                               int kv_rank, int rope_dim, const float* q_proj, int q_row_stride,
                               int head_dim_q, float* q_cat, hipStream_t stream) {
    dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads), 1);
    const int smem = nope_dim * int(sizeof(float));
    constexpr int kBB = BlockBytes<Type>::value;
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "mla_absorb_block32", grid.x, grid.y, 1, 256, 1, 1, static_cast<unsigned>(smem),
        std::uint64_t(tokens) * heads * std::uint64_t(kv_rank) * (nope_dim / 32) * kBB,
        std::uint64_t(tokens) * heads * std::uint64_t(kv_rank + rope_dim) * 4ull);
    mla_absorb_block32_kernel<Type><<<grid, 256, smem, stream>>>(
        wk_b, tokens, heads, nope_dim, kv_rank, rope_dim, q_proj, q_row_stride, head_dim_q,
        q_cat, ts.slot, ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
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
                       float* out, hipStream_t stream) {
    (void)max_context;
    if (tokens <= 0) return;
    const int blocks = tokens * heads;
    const int smem = (4 * 512 + 8) * int(sizeof(float));
    auto ts = ::ninfer::rdna2::detail::trace_begin_kernel(
        "mla_attention_kernel", static_cast<unsigned>(blocks), 1, 1, 128, 1, 1,
        static_cast<unsigned>(smem),
        std::uint64_t(tokens) * (heads * qk_dim + std::uint64_t(pos0 + 1 + tokens / 2) * qk_dim) * 4ull,
        std::uint64_t(tokens) * heads * v_dim * 4ull);
    mla_attention_kernel<<<static_cast<unsigned>(blocks), 128, smem, stream>>>(
        q_cat, k_cache, tokens, pos0, max_context, heads, qk_dim, v_dim, score_scale, out, ts.slot,
        ts.block_end);
    ::ninfer::rdna2::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

} // namespace ninfer::rdna2::ops::ggml
