// KIVI 2-bit KV cache layout, shared by the generic ROT attention (ggml_ops.hip) and the
// Inkling2 attention (inkling2_ops.hip).
//
// Keys are quantized per channel over 32-token groups (a group is finalized once it
// leaves the 32-token residual window); values are quantized per token in 32-value
// groups. The residual window is kept in FP32 and scales/zero points are FP32 pairs.
// The cache is flat or a ring: offsets derive from rows, and a ring's row count must be
// a multiple of the 32-token group so a group never straddles the ring wrap.
#pragma once

#include <cstddef>

namespace rocminfer::engine::ops::kivi {

constexpr int kGroup = 32;
constexpr int kWindow = 32;

__host__ __device__ inline std::size_t align256(std::size_t n) {
    return (n + 255) & ~std::size_t(255);
}
__host__ __device__ inline std::size_t win_bytes(int H, int D) {
    return std::size_t(kWindow) * H * D * 4;
}
__host__ __device__ inline std::size_t pack_bytes(int rows, int H, int D) {
    return std::size_t(rows) * H * (D / 4);
}
// 1-bit V tier (K2V1): one uint32 per 32-value group.
__host__ __device__ inline std::size_t v1_pack_bytes(int rows, int H, int D) {
    return std::size_t(rows) * H * (D / 32) * 4;
}
__host__ __device__ inline std::size_t k_scale_bytes(int rows, int H, int D) {
    return std::size_t((rows + 31) / 32) * H * D * 8;
}
__host__ __device__ inline std::size_t v_scale_bytes(int rows, int H, int D) {
    return std::size_t(rows) * H * (D / 32) * 8;
}

// Warp reductions and code rounding shared by every KIVI store kernel.
__device__ __forceinline__ float warp_min(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor(v, off, 32));
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}
__device__ __forceinline__ float round_code(float val, float scale, float zero) {
    float c = rintf((val - zero) / scale);
    c = c < 0.0f ? 0.0f : (c > 3.0f ? 3.0f : c);
    return c;
}

} // namespace rocminfer::engine::ops::kivi
