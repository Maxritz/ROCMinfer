#include "core/fill.h"

namespace rocminfer {
namespace {

__global__ void fill_kernel(float* __restrict__ out, int n, float value) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < n) out[i] = value;
}

}  // namespace

void fill(Stream& stream, float* out, int n, float value, Trace* trace) {
    if (n <= 0) return;
    constexpr int kThreads = 256;
    const int blocks = (n + kThreads - 1) / kThreads;
    if (trace)
        trace->begin_kernel("fill", "fill_kernel", static_cast<unsigned>(blocks), 1, 1,
                            kThreads, 1, 1, 0, 0,
                            static_cast<std::uint64_t>(n) * sizeof(float));
    fill_kernel<<<blocks, kThreads, 0, stream.handle()>>>(out, n, value);
    ROCMINFER_HIP_CHECK(hipGetLastError());
    if (trace) trace->end_kernel();
}

}  // namespace rocminfer
