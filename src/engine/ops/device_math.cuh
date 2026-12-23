#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

namespace rocminfer::engine::ops::dev {

__device__ __forceinline__ float bf16_to_f32(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

// IEEE round-to-nearest-even FP32 -> BF16, with quiet-NaN preservation and overflow to Inf.
__device__ __forceinline__ std::uint16_t f32_to_bf16_rne(float value) {
    std::uint32_t u = __float_as_uint(value);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
        return static_cast<std::uint16_t>(u >> 16);
    }
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ float fp16_to_f32(std::uint16_t bits) {
    __half h = *reinterpret_cast<__half*>(&bits);
    return __half2float(h);
}

__device__ __forceinline__ std::uint16_t f32_to_fp16_rne(float value) {
    __half h = __float2half_rn(value);
    return *reinterpret_cast<std::uint16_t*>(&h);
}

__device__ __forceinline__ float warp_sum_32(float v) {
    constexpr unsigned long long mask = 0xffffffffULL;
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1)
        v += __shfl_xor(v, offset, 32);
    return v;
}

__device__ __forceinline__ float warp_sum_width(float v, int width) {
    constexpr unsigned long long mask = 0xffffffffULL;
    for (int offset = width >> 1; offset >= 1; offset >>= 1)
        v += __shfl_xor(v, offset, 32);
    return v;
}

__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f32(float x) {
    const float ax = fabsf(x);
    return fmaxf(x, 0.0f) + log1pf(expf(-ax));
}

// 5-trit PTQ1_0 digit t (0..4) of stored byte q.
__device__ __forceinline__ int ptq_digit(std::uint32_t q, int t) {
    static constexpr std::uint32_t kPow3[5] = {1u, 53u, 1u, 1u, 1u};
    (void)kPow3;
    std::uint32_t mult = 1u;
    for (int i = 0; i < t; ++i) mult *= 3u;
    const std::uint32_t rem = (q * mult) & 0xffu;
    return static_cast<int>((rem * 3u) >> 8u); // 0,1,2 -> trit -1,0,+1
}

} // namespace rocminfer::engine::ops::dev
