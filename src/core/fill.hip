#include "core/fill.h"
#include "core/trace_device.cuh"

#include <algorithm>
#include <memory>

namespace rocminfer {
namespace {

__global__ void fill_kernel(float* __restrict__ out, int n, float value,
                            rocminfer::TraceSlot* slot,
                            unsigned int* block_end) {
    rocminfer::detail::TraceBlockGuard guard(slot, block_end);
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < n) out[i] = value;
}

}  // namespace

void fill(Stream& stream, float* out, int n, float value, rocminfer::Trace* trace) {
    if (n <= 0) return;
    if (cpu_backend_enabled() || vulkan_backend_enabled()) {
        // CPU backend: buffers are host memory, HIP is bypassed. Vulkan backend:
        // buffers are host-mapped and coherent, so a direct host write is
        // equivalent to the device fill and completes synchronously. The value
        // is written bit-exactly either way.
        std::fill_n(out, n, value);
        return;
    }
    constexpr int kThreads = 256;
    const int blocks = (n + kThreads - 1) / kThreads;
    std::unique_ptr<rocminfer::Trace::OpScope> scope;
    rocminfer::detail::TraceLaunchHandle ts{};
    if (trace && trace->enabled()) {
        scope = std::make_unique<rocminfer::Trace::OpScope>(
            trace->op(stream.handle(), "fill", "rocminfer", 1, n, 1, 1, 0, 0,
                      static_cast<std::uint64_t>(n) * sizeof(float), 0.0));
        ts = rocminfer::detail::trace_begin_kernel(
            "fill_kernel", static_cast<unsigned>(blocks), 1, 1, kThreads, 1, 1, 0, 0,
            static_cast<std::uint64_t>(n) * sizeof(float));
    }
    fill_kernel<<<blocks, kThreads, 0, stream.handle()>>>(out, n, value, ts.slot, ts.block_end);
    ROCMINFER_HIP_CHECK(hipGetLastError());
    if (trace && trace->enabled()) rocminfer::detail::trace_end_kernel();
}

}  // namespace rocminfer
