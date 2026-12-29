// Standalone gfx1031 Q8 kernels. CMake compiles this translation unit to a
// loadable HIP code object so Q8 tuning does not rebuild the large generic ops TU.
#include "ops/ggml_quant.cuh"
#include "ops/device_math.cuh"
#include "core/trace_device.cuh"

#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

__device__ __forceinline__ int i8_sdot4(std::uint32_t a, std::uint32_t b, int acc) {
    return __builtin_amdgcn_sdot4(a, b, acc, false);
}

template <int NT, int NROW>
__device__ __forceinline__ void q8_prepacked_body(
    const std::uint8_t* __restrict__ qs, const float* __restrict__ d, int rows, int k,
    const std::int8_t* __restrict__ xq, const float* __restrict__ sx, int tokens,
    int out_stride, float* __restrict__ out) {
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (int(blockIdx.y) * 8 + warp) * NROW;
    const int token0 = int(blockIdx.x) * NT;
    if (token0 >= tokens) return;
    const int blocks = k >> 5;
    const int ngroups = (blocks + 7) >> 3;
    const int block_local = lane >> 2;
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
        xt[t] = tok_ok[t] ? xq + std::uint64_t(tok) * k : nullptr;
        xst[t] = tok_ok[t] ? sx + std::uint64_t(tok) * blocks : nullptr;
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
            const std::uint64_t w01 = rocminfer::ops::ggml::detail::load_bytes<std::uint64_t>(
                wq[r] + woff);
            wc0[r] = static_cast<std::uint32_t>(w01);
            wc1[r] = static_cast<std::uint32_t>(w01 >> 32);
            dw[r] = wd[r][b];
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (!tok_ok[t]) continue;
            const std::uint64_t x01 = rocminfer::ops::ggml::detail::load_bytes<std::uint64_t>(
                reinterpret_cast<const std::uint8_t*>(xt[t]) + woff);
            const std::uint32_t x0 = static_cast<std::uint32_t>(x01);
            const std::uint32_t x1 = static_cast<std::uint32_t>(x01 >> 32);
            const float xs = xst[t][b];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const int dp0 = i8_sdot4(wc0[r], x0, 0);
                const int dp = i8_sdot4(wc1[r], x1, dp0);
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
            const float sum = rocminfer::ops::dev::warp_sum_32(acc[r][t]);
            if (lane == 0) out[std::uint64_t(token0 + t) * out_stride + row0 + r] = sum;
        }
    }
}

template <int NT, int WARPS = 8>
__device__ __forceinline__ void q8_decode_body(
    const std::uint8_t* __restrict__ w, int rows, int k,
    const std::int8_t* __restrict__ xq, const float* __restrict__ sx, int tokens,
    int token0, int out_stride, float* __restrict__ out) {
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = int(blockIdx.x) * WARPS + warp;
    if (row >= rows) return;
    const int blocks = k >> 5;
    const std::uint8_t* wrow = w + std::uint64_t(row) * blocks * 34ull;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int b = lane; b < blocks; b += 32) {
        const std::uint8_t* blk = wrow + std::uint64_t(b) * 34ull;
        const float dw = rocminfer::ops::ggml::detail::half_at(blk);
        const std::uint8_t* qp = blk + 2;
        const std::uint64_t q0 = rocminfer::ops::ggml::detail::load_bytes<std::uint64_t>(qp);
        const std::uint64_t q1 = rocminfer::ops::ggml::detail::load_bytes<std::uint64_t>(qp + 8);
        const std::uint64_t q2 = rocminfer::ops::ggml::detail::load_bytes<std::uint64_t>(qp + 16);
        const std::uint64_t q3 = rocminfer::ops::ggml::detail::load_bytes<std::uint64_t>(qp + 24);
        const std::uint32_t qw[8] = {
            static_cast<std::uint32_t>(q0), static_cast<std::uint32_t>(q0 >> 32),
            static_cast<std::uint32_t>(q1), static_cast<std::uint32_t>(q1 >> 32),
            static_cast<std::uint32_t>(q2), static_cast<std::uint32_t>(q2 >> 32),
            static_cast<std::uint32_t>(q3), static_cast<std::uint32_t>(q3 >> 32)};
        const std::uint64_t kpos = std::uint64_t(b) * 32ull;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tok = token0 + t;
            if (tok >= tokens) continue;
            const auto* xp = reinterpret_cast<const std::uint8_t*>(xq) +
                             std::uint64_t(tok) * k + kpos;
            const std::uint64_t x0 = rocminfer::ops::ggml::detail::load_bytes<std::uint64_t>(xp);
            const std::uint64_t x1 = rocminfer::ops::ggml::detail::load_bytes<std::uint64_t>(xp + 8);
            const std::uint64_t x2 = rocminfer::ops::ggml::detail::load_bytes<std::uint64_t>(xp + 16);
            const std::uint64_t x3 = rocminfer::ops::ggml::detail::load_bytes<std::uint64_t>(xp + 24);
            const std::uint32_t xv[8] = {
                static_cast<std::uint32_t>(x0), static_cast<std::uint32_t>(x0 >> 32),
                static_cast<std::uint32_t>(x1), static_cast<std::uint32_t>(x1 >> 32),
                static_cast<std::uint32_t>(x2), static_cast<std::uint32_t>(x2 >> 32),
                static_cast<std::uint32_t>(x3), static_cast<std::uint32_t>(x3 >> 32)};
            int dp = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                dp = i8_sdot4(qw[i], xv[i], dp);
            const float xscale = sx[std::uint64_t(tok) * blocks + b];
            acc[t] = fmaf(dw * xscale, float(dp), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int tok = token0 + t;
        if (tok >= tokens) continue;
        const float sum = rocminfer::ops::dev::warp_sum_32(acc[t]);
        if (lane == 0) out[std::uint64_t(tok) * out_stride + row] = sum;
    }
}

__device__ __forceinline__ int q8_dot32(uint4 w0, uint4 w1, uint4 x0, uint4 x1) {
    int dp = i8_sdot4(w0.x, x0.x, 0);
    dp = i8_sdot4(w0.y, x0.y, dp);
    dp = i8_sdot4(w0.z, x0.z, dp);
    dp = i8_sdot4(w0.w, x0.w, dp);
    dp = i8_sdot4(w1.x, x1.x, dp);
    dp = i8_sdot4(w1.y, x1.y, dp);
    dp = i8_sdot4(w1.z, x1.z, dp);
    return i8_sdot4(w1.w, x1.w, dp);
}

__device__ __forceinline__ float q8_float4_at(float4 v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
__device__ __forceinline__ float q8_float2_at(float2 v, int i) {
    return i == 0 ? v.x : v.y;
}

} // namespace

// Fused Q8_0 gate/up projection on the same 64-row x 64-token mapping as the
// production tiled GEMM. Both weight banks share the staged activation tile;
// SiLU(gate)*up is written directly, avoiding a second activation read/write.
extern "C" __global__ __launch_bounds__(256) void rocminfer_q8_gate_up_silu_64x64(
    const std::uint8_t* __restrict__ wg, const std::uint8_t* __restrict__ wu,
    int rows, int k, const std::int8_t* __restrict__ xq,
    const float* __restrict__ sx, int tokens, int out_stride,
    float* __restrict__ out, rocminfer::TraceSlot* trace_slot,
    unsigned int* trace_block_end) {
    rocminfer::TraceBlockGuard guard(trace_slot, trace_block_end);
    constexpr int kRows = 64;
    constexpr int kToks = 64;
    constexpr int kStride = 272;
    constexpr int kThreads = 256;
    constexpr int kNT = 16;
    __shared__ __align__(16) std::int8_t swg[kRows * kStride];
    __shared__ __align__(16) std::int8_t swu[kRows * kStride];
    __shared__ __align__(16) std::int8_t sxp[kToks * kStride];
    __shared__ float swsg[8 * kRows];
    __shared__ float swsu[8 * kRows];
    __shared__ float sxs[8 * kToks];

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tr = warp * 2 + (lane >> 4);
    const int tt = lane & 15;
    const int row_base = int(blockIdx.y) * kRows;
    const int token_base = int(blockIdx.x) * kToks;
    const int blocks = k >> 5;
    const int row_bytes = blocks * 34;
    float accg[4][4] = {};
    float accu[4][4] = {};

    for (int k0 = 0; k0 < k; k0 += 256) {
        if (k0 != 0) __syncthreads();
        const int rem = min(256, k - k0);
        const int bslot = lane >> 2;
        const int sub = lane & 3;
        const bool block_ok = bslot * 32 < rem;
        std::uint64_t qg[8], qu[8];
        float dg[8], du[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int local_row = warp * 8 + j;
            const int global_row = row_base + local_row;
            qg[j] = qu[j] = 0ull;
            dg[j] = du[j] = 0.0f;
            if (block_ok && global_row < rows) {
                const std::uint64_t block = std::uint64_t((k0 >> 5) + bslot) * 34ull;
                const auto* gptr = wg + std::uint64_t(global_row) * row_bytes + block;
                const auto* uptr = wu + std::uint64_t(global_row) * row_bytes + block;
                qg[j] = rocminfer::ops::ggml::detail::load_bytes<std::uint64_t>(
                    gptr + 2 + sub * 8);
                qu[j] = rocminfer::ops::ggml::detail::load_bytes<std::uint64_t>(
                    uptr + 2 + sub * 8);
                if (sub == 0) {
                    dg[j] = rocminfer::ops::ggml::detail::half_at(gptr);
                    du[j] = rocminfer::ops::ggml::detail::half_at(uptr);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int local_row = warp * 8 + j;
            if (block_ok) {
                *reinterpret_cast<std::uint64_t*>(
                    swg + local_row * kStride + bslot * 32 + sub * 8) = qg[j];
                *reinterpret_cast<std::uint64_t*>(
                    swu + local_row * kStride + bslot * 32 + sub * 8) = qu[j];
                if (sub == 0) {
                    const int perm = ((local_row & 15) << 2) | (local_row >> 4);
                    swsg[bslot * kRows + perm] = dg[j];
                    swsu[bslot * kRows + perm] = du[j];
                }
            }
        }

        uint4 xv[4];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * kThreads;
            const int token = idx >> 4;
            const int chunk = idx & 15;
            const int global_token = token_base + token;
            if (global_token < tokens && chunk * 16 < rem) {
                xv[it] = *reinterpret_cast<const uint4*>(
                    reinterpret_cast<const std::uint8_t*>(xq) +
                    std::uint64_t(global_token) * k + k0 + chunk * 16);
            } else {
                xv[it] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * kThreads;
            const int token = idx >> 4;
            const int chunk = idx & 15;
            *reinterpret_cast<uint4*>(sxp + token * kStride + chunk * 16) = xv[it];
        }
        if (tid < kToks) {
            const int global_token = token_base + tid;
            const int perm = ((tid & (kNT - 1)) << 2) | (tid / kNT);
            for (int sb = 0; sb < 8; ++sb) {
                const int global_block = (k0 >> 5) + sb;
                const float scale = global_token < tokens && global_block < blocks
                    ? sx[std::uint64_t(global_token) * blocks + global_block] : 0.0f;
                sxs[sb * kToks + perm] = scale;
            }
        }
        __syncthreads();

        const int rbase = 4 * tr;
        const int tbase = 4 * tt;
        for (int sb = 0; sb < 8; ++sb) {
            if (sb * 32 >= rem) break;
            float4 wsg, wsu, xs;
            *reinterpret_cast<float4*>(&wsg) =
                *reinterpret_cast<const float4*>(swsg + sb * kRows + rbase);
            *reinterpret_cast<float4*>(&wsu) =
                *reinterpret_cast<const float4*>(swsu + sb * kRows + rbase);
            *reinterpret_cast<float4*>(&xs) =
                *reinterpret_cast<const float4*>(sxs + sb * kToks + tbase);
            uint4 wg0[4], wg1[4], wu0[4], wu1[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int local_row = tr + 16 * i;
                const auto* gp = swg + local_row * kStride + sb * 32;
                const auto* up = swu + local_row * kStride + sb * 32;
                wg0[i] = *reinterpret_cast<const uint4*>(gp);
                wg1[i] = *reinterpret_cast<const uint4*>(gp + 16);
                wu0[i] = *reinterpret_cast<const uint4*>(up);
                wu1[i] = *reinterpret_cast<const uint4*>(up + 16);
            }
            uint4 x0[4], x1[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int local_token = tt + kNT * j;
                const auto* xp = sxp + local_token * kStride + sb * 32;
                x0[j] = *reinterpret_cast<const uint4*>(xp);
                x1[j] = *reinterpret_cast<const uint4*>(xp + 16);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int dpg = q8_dot32(wg0[i], wg1[i], x0[j], x1[j]);
                    const int dpu = q8_dot32(wu0[i], wu1[i], x0[j], x1[j]);
                    accg[i][j] = fmaf(wsg[i] * xs[j], float(dpg), accg[i][j]);
                    accu[i][j] = fmaf(wsu[i] * xs[j], float(dpu), accu[i][j]);
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int global_row = row_base + tr + 16 * i;
        if (global_row >= rows) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int global_token = token_base + tt + kNT * j;
            if (global_token < tokens)
                out[std::uint64_t(global_token) * out_stride + global_row] =
                    rocminfer::ops::dev::silu_f32(accg[i][j]) * accu[i][j];
        }
    }
}

// 128-row variant: one Q8 weight tile is staged at a time, so the activation
// tile is reused for gate and up while LDS stays below 64 KiB. This reduces
// duplicate activation staging and halves the row-grid CTA count.
extern "C" __global__ __launch_bounds__(256) void rocminfer_q8_gate_up_silu_128x64(
    const std::uint8_t* __restrict__ wg, const std::uint8_t* __restrict__ wu,
    int rows, int k, const std::int8_t* __restrict__ xq,
    const float* __restrict__ sx, int tokens, int out_stride,
    float* __restrict__ out, rocminfer::TraceSlot* trace_slot,
    unsigned int* trace_block_end) {
    rocminfer::TraceBlockGuard guard(trace_slot, trace_block_end);
    constexpr int kRows = 128;
    constexpr int kToks = 64;
    constexpr int kStride = 272;
    constexpr int kThreads = 256;
    constexpr int kNT = 16;
    __shared__ __align__(16) std::int8_t sw[kRows * kStride];
    __shared__ __align__(16) std::int8_t sxp[kToks * kStride];
    __shared__ float sws[8 * kRows];
    __shared__ float sxs[8 * kToks];

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tr = warp * 2 + (lane >> 4);
    const int tt = lane & 15;
    const int row_base = int(blockIdx.y) * kRows;
    const int token_base = int(blockIdx.x) * kToks;
    const int blocks = k >> 5;
    const int row_bytes = blocks * 34;
    float accg[8][4] = {};
    float accu[8][4] = {};

    for (int k0 = 0; k0 < k; k0 += 256) {
        if (k0 != 0) __syncthreads();
        const int rem = min(256, k - k0);
        const int bslot = lane >> 2;
        const int sub = lane & 3;
        const bool block_ok = bslot * 32 < rem;

        uint4 xv[4];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * kThreads;
            const int token = idx >> 4;
            const int chunk = idx & 15;
            const int global_token = token_base + token;
            if (global_token < tokens && chunk * 16 < rem) {
                xv[it] = *reinterpret_cast<const uint4*>(
                    reinterpret_cast<const std::uint8_t*>(xq) +
                    std::uint64_t(global_token) * k + k0 + chunk * 16);
            } else {
                xv[it] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * kThreads;
            const int token = idx >> 4;
            const int chunk = idx & 15;
            *reinterpret_cast<uint4*>(sxp + token * kStride + chunk * 16) = xv[it];
        }
        if (tid < kToks) {
            const int global_token = token_base + tid;
            const int perm = ((tid & (kNT - 1)) << 2) | (tid / kNT);
#pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                const int global_block = (k0 >> 5) + sb;
                const float scale = global_token < tokens && global_block < blocks
                    ? sx[std::uint64_t(global_token) * blocks + global_block] : 0.0f;
                sxs[sb * kToks + perm] = scale;
            }
        }

        auto stage_weights = [&](const std::uint8_t* weights) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int local_row = warp * 16 + j;
                const int global_row = row_base + local_row;
                std::uint64_t q = 0;
                float d = 0.0f;
                if (block_ok && global_row < rows) {
                    const std::uint64_t block = std::uint64_t((k0 >> 5) + bslot) * 34ull;
                    const auto* ptr = weights + std::uint64_t(global_row) * row_bytes + block;
                    q = rocminfer::ops::ggml::detail::load_bytes<std::uint64_t>(
                        ptr + 2 + sub * 8);
                    if (sub == 0) d = rocminfer::ops::ggml::detail::half_at(ptr);
                }
                if (block_ok) {
                    *reinterpret_cast<std::uint64_t*>(
                        sw + local_row * kStride + bslot * 32 + sub * 8) = q;
                    if (sub == 0) {
                        const int perm = ((local_row & 15) << 3) | (local_row >> 4);
                        sws[bslot * kRows + perm] = d;
                    }
                }
            }
        };

        __syncthreads();
        stage_weights(wg);
        __syncthreads();
        const int rbase = 8 * tr;
        const int tbase = 4 * tt;
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            if (sb * 32 >= rem) break;
            float4 ws0, ws1, xs;
            *reinterpret_cast<float4*>(&ws0) =
                *reinterpret_cast<const float4*>(sws + sb * kRows + rbase);
            *reinterpret_cast<float4*>(&ws1) =
                *reinterpret_cast<const float4*>(sws + sb * kRows + rbase + 4);
            *reinterpret_cast<float4*>(&xs) =
                *reinterpret_cast<const float4*>(sxs + sb * kToks + tbase);
            uint4 w0[8], w1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int local_row = tr + 16 * i;
                const auto* p = sw + local_row * kStride + sb * 32;
                w0[i] = *reinterpret_cast<const uint4*>(p);
                w1[i] = *reinterpret_cast<const uint4*>(p + 16);
            }
            uint4 x0[4], x1[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int local_token = tt + kNT * j;
                const auto* p = sxp + local_token * kStride + sb * 32;
                x0[j] = *reinterpret_cast<const uint4*>(p);
                x1[j] = *reinterpret_cast<const uint4*>(p + 16);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int dp = q8_dot32(w0[i], w1[i], x0[j], x1[j]);
                    const float scale = i < 4 ? q8_float4_at(ws0, i)
                                              : q8_float4_at(ws1, i - 4);
                    accg[i][j] = fmaf(scale * q8_float4_at(xs, j), float(dp), accg[i][j]);
                }
            }
        }

        __syncthreads();
        stage_weights(wu);
        __syncthreads();
        uint4 w0[4], w1[4];
        for (int sb = 0; sb < 8; ++sb) {
            if (sb * 32 >= rem) break;
            float4 ws0, ws1, xs;
            *reinterpret_cast<float4*>(&ws0) =
                *reinterpret_cast<const float4*>(sws + sb * kRows + rbase);
            *reinterpret_cast<float4*>(&ws1) =
                *reinterpret_cast<const float4*>(sws + sb * kRows + rbase + 4);
            *reinterpret_cast<float4*>(&xs) =
                *reinterpret_cast<const float4*>(sxs + sb * kToks + tbase);
            uint4 w0[8], w1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int local_row = tr + 16 * i;
                const auto* p = sw + local_row * kStride + sb * 32;
                w0[i] = *reinterpret_cast<const uint4*>(p);
                w1[i] = *reinterpret_cast<const uint4*>(p + 16);
            }
            uint4 x0[4], x1[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int local_token = tt + kNT * j;
                const auto* p = sxp + local_token * kStride + sb * 32;
                x0[j] = *reinterpret_cast<const uint4*>(p);
                x1[j] = *reinterpret_cast<const uint4*>(p + 16);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int dp = q8_dot32(w0[i], w1[i], x0[j], x1[j]);
                    const float scale = i < 4 ? q8_float4_at(ws0, i)
                                              : q8_float4_at(ws1, i - 4);
                    accu[i][j] = fmaf(scale * q8_float4_at(xs, j), float(dp), accu[i][j]);
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int global_row = row_base + tr + 16 * i;
        if (global_row >= rows) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int global_token = token_base + tt + kNT * j;
            if (global_token < tokens)
                out[std::uint64_t(global_token) * out_stride + global_row] =
                    rocminfer::ops::dev::silu_f32(accg[i][j]) * accu[i][j];
        }
    }
}

// 64-row x 128-token sequential-weight variant. It halves duplicate weight
// staging across prompt tiles while sharing one activation tile between gate/up.
extern "C" __global__ __launch_bounds__(256) void rocminfer_q8_gate_up_silu_64x128(
    const std::uint8_t* __restrict__ wg, const std::uint8_t* __restrict__ wu,
    int rows, int k, const std::int8_t* __restrict__ xq,
    const float* __restrict__ sx, int tokens, int out_stride,
    float* __restrict__ out, rocminfer::TraceSlot* trace_slot,
    unsigned int* trace_block_end) {
    rocminfer::TraceBlockGuard guard(trace_slot, trace_block_end);
    constexpr int kRows = 64;
    constexpr int kToks = 128;
    constexpr int kStride = 272;
    constexpr int kThreads = 256;
    constexpr int kNT = 16;
    __shared__ __align__(16) std::int8_t sw[kRows * kStride];
    __shared__ __align__(16) std::int8_t sxp[kToks * kStride];
    __shared__ float sws[8 * kRows];
    __shared__ float sxs[8 * kToks];

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tr = warp * 2 + (lane >> 4);
    const int tt = lane & 15;
    const int row_base = int(blockIdx.y) * kRows;
    const int token_base = int(blockIdx.x) * kToks;
    const int blocks = k >> 5;
    const int row_bytes = blocks * 34;
    float accg[4][8] = {};
    float accu[4][8] = {};

    for (int k0 = 0; k0 < k; k0 += 256) {
        if (k0 != 0) __syncthreads();
        const int rem = min(256, k - k0);
        const int bslot = lane >> 2;
        const int sub = lane & 3;
        const bool block_ok = bslot * 32 < rem;
        uint4 xv[8];
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * kThreads;
            const int token = idx >> 4;
            const int chunk = idx & 15;
            const int global_token = token_base + token;
            if (global_token < tokens && chunk * 16 < rem) {
                xv[it] = *reinterpret_cast<const uint4*>(
                    reinterpret_cast<const std::uint8_t*>(xq) +
                    std::uint64_t(global_token) * k + k0 + chunk * 16);
            } else {
                xv[it] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * kThreads;
            const int token = idx >> 4;
            const int chunk = idx & 15;
            *reinterpret_cast<uint4*>(sxp + token * kStride + chunk * 16) = xv[it];
        }
        if (tid < kToks) {
            const int global_token = token_base + tid;
            const int perm = ((tid & (kNT - 1)) << 3) | (tid / kNT);
#pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                const int global_block = (k0 >> 5) + sb;
                const float scale = global_token < tokens && global_block < blocks
                    ? sx[std::uint64_t(global_token) * blocks + global_block] : 0.0f;
                sxs[sb * kToks + perm] = scale;
            }
        }
        auto stage_weights = [&](const std::uint8_t* weights) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int local_row = warp * 8 + j;
                const int global_row = row_base + local_row;
                std::uint64_t q = 0;
                float d = 0.0f;
                if (block_ok && global_row < rows) {
                    const std::uint64_t block = std::uint64_t((k0 >> 5) + bslot) * 34ull;
                    const auto* ptr = weights + std::uint64_t(global_row) * row_bytes + block;
                    q = rocminfer::ops::ggml::detail::load_bytes<std::uint64_t>(
                        ptr + 2 + sub * 8);
                    if (sub == 0) d = rocminfer::ops::ggml::detail::half_at(ptr);
                }
                if (block_ok) {
                    *reinterpret_cast<std::uint64_t*>(
                        sw + local_row * kStride + bslot * 32 + sub * 8) = q;
                    if (sub == 0) {
                        const int perm = ((local_row & 15) << 2) | (local_row >> 4);
                        sws[bslot * kRows + perm] = d;
                    }
                }
            }
        };
        const int rbase = 4 * tr;
        const int tbase = 8 * tt;
        stage_weights(wg);
        __syncthreads();
        for (int sb = 0; sb < 8; ++sb) {
            if (sb * 32 >= rem) break;
            float4 ws, xs0, xs1;
            *reinterpret_cast<float4*>(&ws) =
                *reinterpret_cast<const float4*>(sws + sb * kRows + rbase);
            *reinterpret_cast<float4*>(&xs0) =
                *reinterpret_cast<const float4*>(sxs + sb * kToks + tbase);
            *reinterpret_cast<float4*>(&xs1) =
                *reinterpret_cast<const float4*>(sxs + sb * kToks + tbase + 4);
            uint4 w0[4], w1[4];
            uint4 x0[8], x1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int local_token = tt + kNT * j;
                const auto* p = sxp + local_token * kStride + sb * 32;
                x0[j] = *reinterpret_cast<const uint4*>(p);
                x1[j] = *reinterpret_cast<const uint4*>(p + 16);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int local_row = tr + 16 * i;
                const auto* p = sw + local_row * kStride + sb * 32;
                w0[i] = *reinterpret_cast<const uint4*>(p);
                w1[i] = *reinterpret_cast<const uint4*>(p + 16);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int dp = q8_dot32(w0[i], w1[i], x0[j], x1[j]);
                    const float xs = j < 4 ? q8_float4_at(xs0, j)
                                           : q8_float4_at(xs1, j - 4);
                    accg[i][j] = fmaf(q8_float4_at(ws, i) * xs, float(dp), accg[i][j]);
                }
            }
        }
        __syncthreads();
        stage_weights(wu);
        __syncthreads();
        for (int sb = 0; sb < 8; ++sb) {
            if (sb * 32 >= rem) break;
            float4 ws, xs0, xs1;
            *reinterpret_cast<float4*>(&ws) =
                *reinterpret_cast<const float4*>(sws + sb * kRows + rbase);
            *reinterpret_cast<float4*>(&xs0) =
                *reinterpret_cast<const float4*>(sxs + sb * kToks + tbase);
            *reinterpret_cast<float4*>(&xs1) =
                *reinterpret_cast<const float4*>(sxs + sb * kToks + tbase + 4);
            uint4 wu0[4], wu1[4];
            uint4 ux0[8], ux1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int local_token = tt + kNT * j;
                const auto* p = sxp + local_token * kStride + sb * 32;
                ux0[j] = *reinterpret_cast<const uint4*>(p);
                ux1[j] = *reinterpret_cast<const uint4*>(p + 16);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int local_row = tr + 16 * i;
                const auto* p = sw + local_row * kStride + sb * 32;
                wu0[i] = *reinterpret_cast<const uint4*>(p);
                wu1[i] = *reinterpret_cast<const uint4*>(p + 16);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int dp = q8_dot32(wu0[i], wu1[i], ux0[j], ux1[j]);
                    const float xs = j < 4 ? q8_float4_at(xs0, j)
                                           : q8_float4_at(xs1, j - 4);
                    accu[i][j] = fmaf(q8_float4_at(ws, i) * xs, float(dp), accu[i][j]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int global_row = row_base + tr + 16 * i;
        if (global_row >= rows) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int global_token = token_base + tt + kNT * j;
            if (global_token < tokens)
                out[std::uint64_t(global_token) * out_stride + global_row] =
                    rocminfer::ops::dev::silu_f32(accg[i][j]) * accu[i][j];
        }
    }
}

#define ROCMINFER_Q8_PREPACK_ENTRY(name, nt, nrow)                                      \
    extern "C" __global__ __launch_bounds__(256) void name(                             \
        const std::uint8_t* qs, const float* d, int rows, int k, const std::int8_t* xq,  \
        const float* sx, int tokens, int out_stride, float* out,                         \
        rocminfer::TraceSlot* trace_slot, unsigned int* trace_block_end) {               \
        rocminfer::TraceBlockGuard guard(trace_slot, trace_block_end);                   \
        q8_prepacked_body<nt, nrow>(qs, d, rows, k, xq, sx, tokens, out_stride, out);    \
    }

ROCMINFER_Q8_PREPACK_ENTRY(rocminfer_q8_prepack_4x4, 4, 4)
ROCMINFER_Q8_PREPACK_ENTRY(rocminfer_q8_prepack_8x4, 8, 4)
ROCMINFER_Q8_PREPACK_ENTRY(rocminfer_q8_prepack_8x2, 8, 2)
ROCMINFER_Q8_PREPACK_ENTRY(rocminfer_q8_prepack_16x1, 16, 1)
ROCMINFER_Q8_PREPACK_ENTRY(rocminfer_q8_prepack_16x2, 16, 2)

#define ROCMINFER_Q8_DECODE_ENTRY(name, nt)                                             \
    extern "C" __global__ __launch_bounds__(256) void name(                             \
        const std::uint8_t* w, int rows, int k, const std::int8_t* xq, const float* sx,  \
        int tokens, int token0, int out_stride, float* out,                             \
        rocminfer::TraceSlot* trace_slot, unsigned int* trace_block_end) {               \
        rocminfer::TraceBlockGuard guard(trace_slot, trace_block_end);                   \
        q8_decode_body<nt>(w, rows, k, xq, sx, tokens, token0, out_stride, out);         \
    }

ROCMINFER_Q8_DECODE_ENTRY(rocminfer_q8_decode_1, 1)
ROCMINFER_Q8_DECODE_ENTRY(rocminfer_q8_decode_2, 2)
ROCMINFER_Q8_DECODE_ENTRY(rocminfer_q8_decode_4, 4)
ROCMINFER_Q8_DECODE_ENTRY(rocminfer_q8_decode_8, 8)

#undef ROCMINFER_Q8_PREPACK_ENTRY
#undef ROCMINFER_Q8_DECODE_ENTRY
