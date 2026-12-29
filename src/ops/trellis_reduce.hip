// Deterministic route reduction for packed trellis expert outputs.
#include "core/hip_check.h"
#include "core/trace_device.cuh"
#include "core/trace_slot.h"
#include "ops/trellis_reduce.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <hip/hip_runtime.h>

namespace rocminfer::ops::ggml {
namespace {

__global__ void trellis_reduce_routes_kernel(const float* __restrict__ src,
                                             const float* __restrict__ weights,
                                             int tokens, int n_used, int width,
                                             float* __restrict__ dst,
                                             TraceSlot* __restrict__ trace_slot,
                                             unsigned int* __restrict__ trace_block_end) {
    rocminfer::detail::TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = static_cast<std::int64_t>(tokens) * width;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int token = static_cast<int>(i / width);
        const int col = static_cast<int>(i % width);
        float sum = 0.0f;
        for (int route = 0; route < n_used; ++route) {
            const std::size_t wi = static_cast<std::size_t>(token) * n_used + route;
            const std::size_t si = wi * width + col;
            sum += weights[wi] * src[si];
        }
        dst[i] = sum;
    }
}

} // namespace

void trellis_reduce_routes_f32(const float* src, const float* weights, int tokens,
                               int n_used, int width, float* dst, hipStream_t stream) {
    if (tokens <= 0 || n_used <= 0 || width <= 0) return;
    if (!src || !weights || !dst)
        throw std::invalid_argument("trellis_reduce_routes_f32: null buffer");
    const std::int64_t total = static_cast<std::int64_t>(tokens) * width;
    const unsigned blocks = static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    auto ts = rocminfer::detail::trace_begin_kernel(
        "trellis_reduce_routes", blocks, 1, 1, 256, 1, 1, 0,
        static_cast<std::uint64_t>(total) * (static_cast<std::uint64_t>(n_used) + 1u) * 4u,
        static_cast<std::uint64_t>(total) * 4u);
    trellis_reduce_routes_kernel<<<blocks, 256, 0, stream>>>(
        src, weights, tokens, n_used, width, dst, ts.slot, ts.block_end);
    rocminfer::detail::trace_end_kernel();
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

} // namespace rocminfer::ops::ggml
