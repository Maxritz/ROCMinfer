// DeepSeek-V4 MTP companion helper kernels.
#include "engine/ops/ds4_mtp_kernels.h"
#include "engine/core/hip_check.h"
#include "engine/core/trace_device.cuh"
#include "engine/core/trace_slot.h"

#include <cstdint>

namespace rocminfer::engine::ops::ds4_mtp {
namespace {

__launch_bounds__(256) __global__ void add_stream_broadcast_kernel(
    float* __restrict__ x, const float* __restrict__ e, int tokens, int streams, int hidden,
    TraceSlot* __restrict__ trace_slot, unsigned int* __restrict__ trace_block_end) {
    TraceBlockGuard trace_guard(trace_slot, trace_block_end);
    const std::int64_t total = std::int64_t(tokens) * streams * hidden;
    for (std::int64_t idx = std::int64_t(blockIdx.x) * 256 + threadIdx.x; idx < total;
         idx += std::int64_t(gridDim.x) * 256) {
        const int d = int(idx % hidden);
        const std::int64_t row = idx / hidden;
        const int t = int(row / streams);
        x[idx] += e[std::int64_t(t) * hidden + d];
    }
}

} // namespace

void add_stream_broadcast_f32(float* x, const float* e, int tokens, int streams, int hidden,
                              hipStream_t stream) {
    if (tokens <= 0 || streams <= 0 || hidden <= 0) return;
    const std::int64_t total = std::int64_t(tokens) * streams * hidden;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    auto ts = ::rocminfer::engine::detail::trace_begin_kernel(
        "ds4_mtp_stream_add", blocks, 1, 1, 256, 1, 1, 0,
        std::uint64_t(total) * 8ull, std::uint64_t(total) * 4ull);
    add_stream_broadcast_kernel<<<blocks, 256, 0, stream>>>(x, e, tokens, streams, hidden,
                                                           ts.slot, ts.block_end);
    ::rocminfer::engine::detail::trace_end_kernel();
    NINFER_HIP_CHECK(hipGetLastError());
}

} // namespace rocminfer::engine::ops::ds4_mtp
