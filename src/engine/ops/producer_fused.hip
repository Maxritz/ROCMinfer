// Fused producer kernels: norm/gate/SwiGLU -> BF16-RNE -> signs -> 512-FWHT -> A16/A8 prep.
// Grid is (width/512, tokens) with 256 threads per block: every block owns exactly one
// 512-element FWHT block, preserving the original rotate parallelism (4 or 12 blocks/token)
// while removing the separate intermediate kernel, its launch gap and global round-trip.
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

constexpr float kFusedFwhtInvSqrt512 = 0.04419417382415922f;

__device__ __forceinline__ void warp_fwht512(float (&v)[16], int lane) {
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
    for (int r = 0; r < 16; ++r) v[r] *= kFusedFwhtInvSqrt512;
}

template <bool A8>
__device__ __forceinline__ bool quant_slice_store(
    float x, int lane, std::uint64_t out_idx, std::uint64_t meta_idx,
    float* __restrict__ out_f32, std::uint16_t* __restrict__ out_half,
    std::int8_t* __restrict__ out_i8, float* __restrict__ inv_or_scale,
    std::int32_t* __restrict__ sums) {
    out_f32[out_idx] = x;
    const std::uint32_t bits = __float_as_uint(x);
    bool bad = ((bits & 0x7f800000u) == 0x7f800000u) ||
               ((bits & 0x7f800000u) == 0u && (bits & 0x007fffffu) != 0u);
    float amax = fabsf(x);
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    if constexpr (!A8) {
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
            inv = 1.0f;
            hbits = 0;
        }
        out_half[out_idx] = hbits;
        if (lane == 0) inv_or_scale[meta_idx] = inv;
        return bad;
    } else {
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
            scale = 0.0f;
            qcode = 0;
        }
        out_i8[out_idx] = static_cast<std::int8_t>(qcode);
        int qsum = qcode;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor(qsum, off, 32);
        if (lane == 0) {
            inv_or_scale[meta_idx] = scale;
            sums[meta_idx] = qsum;
        }
        return bad;
    }
}

// FWHT + slice quantization of one scratch[512] block; writes per-block token fallback flag.
template <bool A8, int BlocksPerToken>
__device__ __forceinline__ void fwht_and_quant_block(
    float* __restrict__ scratch, int (&warp_bad)[8], int blk, int token, int lane, int warp,
    int tid, float* __restrict__ out_f32, std::uint16_t* __restrict__ out_half,
    std::int8_t* __restrict__ out_i8, float* __restrict__ inv_or_scale,
    std::int32_t* __restrict__ sums, std::int32_t* __restrict__ token_flags) {
    __syncthreads();
    if (warp == 0) {
        float v[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) v[r] = scratch[lane + 32 * r];
        warp_fwht512(v, lane);
#pragma unroll
        for (int r = 0; r < 16; ++r) scratch[lane + 32 * r] = v[r];
    }
    __syncthreads();
    const std::uint64_t token_base = static_cast<std::uint64_t>(token) * (BlocksPerToken * 512);
    const std::uint64_t blk_base = token_base + static_cast<std::uint64_t>(blk) * 512;
    const std::uint64_t meta_base =
        static_cast<std::uint64_t>(token) * (BlocksPerToken * 16) + blk * 16;
    bool bad_any = false;
    for (int r = warp; r < 16; r += 8) {
        const int local = r * 32 + lane;
        const float x = scratch[local];
        if (quant_slice_store<A8>(x, lane, blk_base + local, meta_base + r, out_f32, out_half,
                                  out_i8, inv_or_scale, sums))
            bad_any = true;
    }
    int any = bad_any ? 1 : 0;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) any |= __shfl_xor(any, off, 32);
    if (lane == 0) warp_bad[warp] = any;
    __syncthreads();
    if (tid == 0) {
        int all = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) all |= warp_bad[w];
        token_flags[token * BlocksPerToken + blk] = all;
    }
}

// ---------------------------------------------------------------------------
// RMSNorm (width 2048) -> BF16-RNE -> signs -> FWHT512 -> prep.
// Grid (4, tokens). Each block redundantly reduces the same 2048-element RMSNorm sum (the
// reduction arithmetic is identical to rmsnorm_bf16_f32_gain), then writes/rotates only its
// own 512-channel block. Redundant norm work runs on 4 CUs in parallel, preserving the
// 4-block rotate occupancy that a single-block fused kernel lost.
// ---------------------------------------------------------------------------
template <bool A8>
__launch_bounds__(256) __global__ void rmsnorm_rotate_fused_kernel(
    const std::uint16_t* __restrict__ in, const float* __restrict__ gain, float eps,
    const float* __restrict__ signs, int tokens, float* __restrict__ out_f32,
    std::uint16_t* __restrict__ out_half, std::int8_t* __restrict__ out_i8,
    float* __restrict__ inv_or_scale, std::int32_t* __restrict__ sums,
    std::int32_t* __restrict__ token_flags, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float scratch[512];
    __shared__ float warp_sums[8];
    __shared__ int warp_bad[8];
    const int blk = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    if (token >= tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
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
    if (tid >= blk * 64 && tid < (blk + 1) * 64) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid * 8 + i;
            const float rounded = bf16_to_f32(f32_to_bf16_rne(xv[i] * inv * gain[idx]));
            scratch[idx - blk * 512] = rounded * signs[idx];
        }
    }
    fwht_and_quant_block<A8, 4>(scratch, warp_bad, blk, token, lane, warp, tid, out_f32, out_half,
                                out_i8, inv_or_scale, sums, token_flags);
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// GDN gated RMSNorm + SiLU (16 heads x 128, width 2048) -> BF16-RNE -> signs -> FWHT512.
// Grid (4, tokens); each block owns 4 heads (warps 0..3 compute one head each into scratch).
// ---------------------------------------------------------------------------
template <bool A8>
__launch_bounds__(256) __global__ void gated_norm_rotate_fused_kernel(
    const std::uint16_t* __restrict__ o, const std::uint16_t* __restrict__ z,
    const float* __restrict__ norm, float eps, const float* __restrict__ signs, int tokens,
    float* __restrict__ out_f32, std::uint16_t* __restrict__ out_half,
    std::int8_t* __restrict__ out_i8, float* __restrict__ inv_or_scale,
    std::int32_t* __restrict__ sums, std::int32_t* __restrict__ token_flags,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float scratch[512];
    __shared__ int warp_bad[8];
    const int blk = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    if (token >= tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp < 4) {
        const int head = blk * 4 + warp;
        const std::uint64_t hb = static_cast<std::uint64_t>(token) * 2048 +
                                 static_cast<std::uint64_t>(head) * 128;
        float ov[4], zv[4];
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int d = lane + 32 * r;
            ov[r] = bf16_to_f32(o[hb + d]);
            zv[r] = bf16_to_f32(z[hb + d]);
            sum = fmaf(ov[r], ov[r], sum);
        }
        sum = warp_sum_32(sum);
        const float inv = 1.0f / sqrtf(sum * (1.0f / 128.0f) + eps);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int d = lane + 32 * r;
            const float val = ov[r] * inv * norm[d] * silu_f32(zv[r]);
            const float rounded = bf16_to_f32(f32_to_bf16_rne(val));
            const int local = warp * 128 + d;
            scratch[local] = rounded * signs[blk * 512 + local];
        }
    }
    fwht_and_quant_block<A8, 4>(scratch, warp_bad, blk, token, lane, warp, tid, out_f32, out_half,
                                out_i8, inv_or_scale, sums, token_flags);
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// Attention gate sigmoid_mul (width 2048) -> BF16-RNE -> signs -> FWHT512.
// ---------------------------------------------------------------------------
template <bool A8>
__launch_bounds__(256) __global__ void sigmoid_gate_rotate_fused_kernel(
    const std::uint16_t* __restrict__ qg, const std::uint16_t* __restrict__ attn,
    const float* __restrict__ signs, int tokens, float* __restrict__ out_f32,
    std::uint16_t* __restrict__ out_half, std::int8_t* __restrict__ out_i8,
    float* __restrict__ inv_or_scale, std::int32_t* __restrict__ sums,
    std::int32_t* __restrict__ token_flags, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float scratch[512];
    __shared__ int warp_bad[8];
    const int blk = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    if (token >= tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t qbase = static_cast<std::uint64_t>(token) * 4096;
    const std::uint64_t abase = static_cast<std::uint64_t>(token) * 2048;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int local = tid + k * 256;
        const int channel = blk * 512 + local;
        const int head = channel >> 8;
        const int d = channel & 255;
        const float gate =
            bf16_to_f32(qg[qbase + static_cast<std::uint64_t>(head) * 512 + 256 + d]);
        const float a = bf16_to_f32(attn[abase + channel]);
        const float rounded = bf16_to_f32(f32_to_bf16_rne(a * sigmoid_f32(gate)));
        scratch[local] = rounded * signs[channel];
    }
    fwht_and_quant_block<A8, 4>(scratch, warp_bad, blk, token, lane, warp, tid, out_f32, out_half,
                                out_i8, inv_or_scale, sums, token_flags);
    trace_slot_end(trace_slot, trace_block_end);
}

// ---------------------------------------------------------------------------
// SwiGLU (width 6144) -> BF16-RNE -> signs -> FWHT512.
// Grid (12, tokens); each block computes its own 512-element slice (no redundancy).
// ---------------------------------------------------------------------------
template <bool A8>
__launch_bounds__(256) __global__ void swiglu_rotate_fused_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    const float* __restrict__ signs, int tokens, float* __restrict__ out_f32,
    std::uint16_t* __restrict__ out_half, std::int8_t* __restrict__ out_i8,
    float* __restrict__ inv_or_scale, std::int32_t* __restrict__ sums,
    std::int32_t* __restrict__ token_flags, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    trace_slot_begin(trace_slot);
    __shared__ float scratch[512];
    __shared__ int warp_bad[8];
    const int blk = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    if (token >= tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t base = static_cast<std::uint64_t>(token) * 6144;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int local = tid + k * 256;
        const int channel = blk * 512 + local;
        const float x = gate[base + channel];
        const float y = up[base + channel];
        const float rounded = bf16_to_f32(f32_to_bf16_rne(silu_f32(x) * y));
        scratch[local] = rounded * signs[channel];
    }
    fwht_and_quant_block<A8, 12>(scratch, warp_bad, blk, token, lane, warp, tid, out_f32,
                                 out_half, out_i8, inv_or_scale, sums, token_flags);
    trace_slot_end(trace_slot, trace_block_end);
}

} // namespace

// ---------------------------------------------------------------------------
// Exported wrappers
// ---------------------------------------------------------------------------
void rmsnorm_rotate_fused_a16fast(const std::uint16_t* in, const float* gain, float eps,
                                  const float* signs, int tokens, float* out_f32,
                                  std::uint16_t* out_half, float* inv_scale,
                                  std::int32_t* token_flags, hipStream_t stream) {
    if (!in || !gain || !signs || !out_f32 || !out_half || !inv_scale || !token_flags || tokens <= 0)
        throw std::invalid_argument("rmsnorm_rotate_fused_a16fast: invalid operands");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 4ull * (2048 * 2 + 2048 * 4) +
                             static_cast<std::uint64_t>(tokens) * 2048ull * 4;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * (2048ull * 6ull + 64ull * 4ull);
    dim3 grid(4, static_cast<unsigned>(tokens), 1);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "rmsnorm_rotate_fused_a16fast_kernel", grid.x, grid.y, grid.z, 256, 1, 1, 0, rb, wb);
    rmsnorm_rotate_fused_kernel<false><<<grid, 256, 0, stream>>>(
        in, gain, eps, signs, tokens, out_f32, out_half, nullptr, inv_scale, nullptr, token_flags,
        ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void rmsnorm_rotate_fused_a8(const std::uint16_t* in, const float* gain, float eps,
                             const float* signs, int tokens, float* out_f32, std::int8_t* out_i8,
                             float* scales, std::int32_t* sums, std::int32_t* token_flags,
                             hipStream_t stream) {
    if (!in || !gain || !signs || !out_f32 || !out_i8 || !scales || !sums || !token_flags ||
        tokens <= 0)
        throw std::invalid_argument("rmsnorm_rotate_fused_a8: invalid operands");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 4ull * (2048 * 2 + 2048 * 4) +
                             static_cast<std::uint64_t>(tokens) * 2048ull * 4;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * (2048ull * 5ull + 64ull * 8ull);
    dim3 grid(4, static_cast<unsigned>(tokens), 1);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "rmsnorm_rotate_fused_a8_kernel", grid.x, grid.y, grid.z, 256, 1, 1, 0, rb, wb);
    rmsnorm_rotate_fused_kernel<true><<<grid, 256, 0, stream>>>(
        in, gain, eps, signs, tokens, out_f32, nullptr, out_i8, scales, sums, token_flags,
        ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void gated_norm_rotate_fused_a16fast(const std::uint16_t* o, const std::uint16_t* z,
                                     const float* norm, float eps, const float* signs, int tokens,
                                     float* out_f32, std::uint16_t* out_half, float* inv_scale,
                                     std::int32_t* token_flags, hipStream_t stream) {
    if (!o || !z || !norm || !signs || !out_f32 || !out_half || !inv_scale || !token_flags ||
        tokens <= 0)
        throw std::invalid_argument("gated_norm_rotate_fused_a16fast: invalid operands");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 2048ull * 4ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * (2048ull * 6ull + 64ull * 4ull);
    dim3 grid(4, static_cast<unsigned>(tokens), 1);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "gated_norm_rotate_fused_a16fast_kernel", grid.x, grid.y, grid.z, 256, 1, 1, 0, rb, wb);
    gated_norm_rotate_fused_kernel<false><<<grid, 256, 0, stream>>>(
        o, z, norm, eps, signs, tokens, out_f32, out_half, nullptr, inv_scale, nullptr,
        token_flags, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void gated_norm_rotate_fused_a8(const std::uint16_t* o, const std::uint16_t* z,
                                const float* norm, float eps, const float* signs, int tokens,
                                float* out_f32, std::int8_t* out_i8, float* scales,
                                std::int32_t* sums, std::int32_t* token_flags,
                                hipStream_t stream) {
    if (!o || !z || !norm || !signs || !out_f32 || !out_i8 || !scales || !sums || !token_flags ||
        tokens <= 0)
        throw std::invalid_argument("gated_norm_rotate_fused_a8: invalid operands");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 2048ull * 4ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * (2048ull * 5ull + 64ull * 8ull);
    dim3 grid(4, static_cast<unsigned>(tokens), 1);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "gated_norm_rotate_fused_a8_kernel", grid.x, grid.y, grid.z, 256, 1, 1, 0, rb, wb);
    gated_norm_rotate_fused_kernel<true><<<grid, 256, 0, stream>>>(
        o, z, norm, eps, signs, tokens, out_f32, nullptr, out_i8, scales, sums, token_flags,
        ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void sigmoid_gate_rotate_fused_a16fast(const std::uint16_t* qg, const std::uint16_t* attn,
                                       const float* signs, int tokens, float* out_f32,
                                       std::uint16_t* out_half, float* inv_scale,
                                       std::int32_t* token_flags, hipStream_t stream) {
    if (!qg || !attn || !signs || !out_f32 || !out_half || !inv_scale || !token_flags ||
        tokens <= 0)
        throw std::invalid_argument("sigmoid_gate_rotate_fused_a16fast: invalid operands");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * (4096ull + 2048ull) * 2ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * (2048ull * 6ull + 64ull * 4ull);
    dim3 grid(4, static_cast<unsigned>(tokens), 1);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "sigmoid_gate_rotate_fused_a16fast_kernel", grid.x, grid.y, grid.z, 256, 1, 1, 0, rb, wb);
    sigmoid_gate_rotate_fused_kernel<false><<<grid, 256, 0, stream>>>(
        qg, attn, signs, tokens, out_f32, out_half, nullptr, inv_scale, nullptr, token_flags,
        ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void sigmoid_gate_rotate_fused_a8(const std::uint16_t* qg, const std::uint16_t* attn,
                                  const float* signs, int tokens, float* out_f32,
                                  std::int8_t* out_i8, float* scales, std::int32_t* sums,
                                  std::int32_t* token_flags, hipStream_t stream) {
    if (!qg || !attn || !signs || !out_f32 || !out_i8 || !scales || !sums || !token_flags ||
        tokens <= 0)
        throw std::invalid_argument("sigmoid_gate_rotate_fused_a8: invalid operands");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * (4096ull + 2048ull) * 2ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * (2048ull * 5ull + 64ull * 8ull);
    dim3 grid(4, static_cast<unsigned>(tokens), 1);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "sigmoid_gate_rotate_fused_a8_kernel", grid.x, grid.y, grid.z, 256, 1, 1, 0, rb, wb);
    sigmoid_gate_rotate_fused_kernel<true><<<grid, 256, 0, stream>>>(
        qg, attn, signs, tokens, out_f32, nullptr, out_i8, scales, sums, token_flags, ts.slot,
        ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void swiglu_rotate_fused_a16fast(const float* gate, const float* up, const float* signs,
                                 int tokens, float* out_f32, std::uint16_t* out_half,
                                 float* inv_scale, std::int32_t* token_flags, hipStream_t stream) {
    if (!gate || !up || !signs || !out_f32 || !out_half || !inv_scale || !token_flags || tokens <= 0)
        throw std::invalid_argument("swiglu_rotate_fused_a16fast: invalid operands");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 6144ull * 8ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * (6144ull * 6ull + 192ull * 4ull);
    dim3 grid(12, static_cast<unsigned>(tokens), 1);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "swiglu_rotate_fused_a16fast_kernel", grid.x, grid.y, grid.z, 256, 1, 1, 0, rb, wb);
    swiglu_rotate_fused_kernel<false><<<grid, 256, 0, stream>>>(
        gate, up, signs, tokens, out_f32, out_half, nullptr, inv_scale, nullptr, token_flags,
        ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void swiglu_rotate_fused_a8(const float* gate, const float* up, const float* signs, int tokens,
                            float* out_f32, std::int8_t* out_i8, float* scales,
                            std::int32_t* sums, std::int32_t* token_flags, hipStream_t stream) {
    if (!gate || !up || !signs || !out_f32 || !out_i8 || !scales || !sums || !token_flags ||
        tokens <= 0)
        throw std::invalid_argument("swiglu_rotate_fused_a8: invalid operands");
    const std::uint64_t rb = static_cast<std::uint64_t>(tokens) * 6144ull * 8ull;
    const std::uint64_t wb = static_cast<std::uint64_t>(tokens) * (6144ull * 5ull + 192ull * 8ull);
    dim3 grid(12, static_cast<unsigned>(tokens), 1);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "swiglu_rotate_fused_a8_kernel", grid.x, grid.y, grid.z, 256, 1, 1, 0, rb, wb);
    swiglu_rotate_fused_kernel<true><<<grid, 256, 0, stream>>>(
        gate, up, signs, tokens, out_f32, nullptr, out_i8, scales, sums, token_flags, ts.slot,
        ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

} // namespace rocminfer::engine::ops
