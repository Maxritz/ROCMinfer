// Auxiliary RDNA2 kernels used by the K2-Horizon, DeepSeek-V4 and Inkling2 runtimes.
#include "engine/ops/extra_kernels.h"
#include "engine/ops/device_math.cuh"
#include "engine/core/hip_check.h"
#include "engine/core/trace_device.cuh"
#include "engine/core/trace_slot.h"

#include <cmath>
#include <cstdint>

namespace rocminfer::engine::ops::extra {
namespace {
using namespace dev;

__launch_bounds__(256) __global__ void softplus_beta_mul_kernel(
    float* __restrict__ attn, const float* __restrict__ gate, int n, float beta,
    float inv_beta, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    for (int i = int(blockIdx.x) * 256 + int(threadIdx.x); i < n;
         i += int(gridDim.x) * 256) {
        const float v = gate[i] * beta;
        const float sp = v > 20.0f ? v : log1pf(expf(v));
        attn[i] *= sp * inv_beta;
    }
}

__launch_bounds__(256) __global__ void silu_inplace_kernel(
    float* __restrict__ x, int n, TraceSlot* __restrict__ trace_slot,
    unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    for (int i = int(blockIdx.x) * 256 + int(threadIdx.x); i < n;
         i += int(gridDim.x) * 256)
        x[i] = silu_f32(x[i]);
}

__launch_bounds__(256) __global__ void add_ape_rows_kernel(
    float* __restrict__ x, const float* __restrict__ ape, int tokens, int width, int pos0,
    int ratio, TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * width;
    for (std::int64_t i = std::int64_t(blockIdx.x) * 256 + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * 256) {
        const int t = int(i / width);
        const int d = int(i - std::int64_t(t) * width);
        const int row = (pos0 + t) % ratio;
        x[i] += ape[std::int64_t(row) * width + d];
    }
}

} // namespace

void add_ape_rows_f32(float* x, const float* ape, int tokens, int width, int pos0, int ratio,
                      hipStream_t stream) {
    if (tokens <= 0 || width <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * width;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "extra.add_ape_rows", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
    add_ape_rows_kernel<<<blocks, 256, 0, stream>>>(x, ape, tokens, width, pos0, ratio,
                                                    ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void softplus_beta_mul_f32(float* attn, const float* gate, int n, float beta, float inv_beta,
                           hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "extra.softplus_beta_mul", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(n) * 8ull, std::uint64_t(n) * 4ull);
    softplus_beta_mul_kernel<<<blocks, 256, 0, stream>>>(attn, gate, n, beta, inv_beta,
                                                         ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

void silu_inplace_f32(float* x, int n, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "extra.silu_inplace", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(n) * 4ull, std::uint64_t(n) * 4ull);
    silu_inplace_kernel<<<blocks, 256, 0, stream>>>(x, n, ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

} // namespace rocminfer::engine::ops::extra
