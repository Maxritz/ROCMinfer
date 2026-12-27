// RDNA2 GEMV probe. This is a device-resident diagnostic, not a model kernel.
// It distinguishes the gfx1031/WDDM large-working-set floor from RocmInfer's
// production quantized decode implementation before a new GEMV route is wired in.
#include "core/hip_check.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
__global__ void q8_gemv_probe(const std::int8_t* w, const std::int8_t* x, float scale,
                              int rows, int k, float* out) {
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int row = int(blockIdx.x) * 8 + warp;
    if (row >= rows) return;
    int sum = 0;
    const std::int8_t* wr = w + std::uint64_t(row) * k;
    for (int i = lane * 4; i < k; i += 32 * 4) {
        const std::uint32_t wa = *reinterpret_cast<const std::uint32_t*>(wr + i);
        const std::uint32_t xa = *reinterpret_cast<const std::uint32_t*>(x + i);
        sum = __builtin_amdgcn_sdot4(wa, xa, sum, false);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0) out[row] = scale * float(sum);
}

double run_probe(std::size_t weight_bytes, int rows, int k, int repeats) {
    std::int8_t* w = nullptr;
    std::int8_t* x = nullptr;
    float* out = nullptr;
    ROCMINFER_HIP_CHECK(hipMalloc(&w, weight_bytes));
    ROCMINFER_HIP_CHECK(hipMalloc(&x, std::size_t(k)));
    ROCMINFER_HIP_CHECK(hipMalloc(&out, std::size_t(rows) * sizeof(float)));
    std::vector<std::int8_t> host_w(weight_bytes, 1), host_x(std::size_t(k), 1);
    ROCMINFER_HIP_CHECK(hipMemcpy(w, host_w.data(), weight_bytes, hipMemcpyHostToDevice));
    ROCMINFER_HIP_CHECK(hipMemcpy(x, host_x.data(), host_x.size(), hipMemcpyHostToDevice));
    const dim3 grid(static_cast<unsigned>((rows + 7) / 8));
    const dim3 block(256);
    for (int i = 0; i < 10; ++i)
        q8_gemv_probe<<<grid, block>>>(w, x, 1.0f, rows, k, out);
    ROCMINFER_HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t start = nullptr, stop = nullptr;
    ROCMINFER_HIP_CHECK(hipEventCreate(&start));
    ROCMINFER_HIP_CHECK(hipEventCreate(&stop));
    ROCMINFER_HIP_CHECK(hipEventRecord(start));
    for (int i = 0; i < repeats; ++i)
        q8_gemv_probe<<<grid, block>>>(w, x, 1.0f, rows, k, out);
    ROCMINFER_HIP_CHECK(hipEventRecord(stop));
    ROCMINFER_HIP_CHECK(hipEventSynchronize(stop));
    float ms = 0.0f;
    ROCMINFER_HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    ROCMINFER_HIP_CHECK(hipEventDestroy(start));
    ROCMINFER_HIP_CHECK(hipEventDestroy(stop));
    ROCMINFER_HIP_CHECK(hipFree(w));
    ROCMINFER_HIP_CHECK(hipFree(x));
    ROCMINFER_HIP_CHECK(hipFree(out));
    return double(ms) / repeats;
}
} // namespace

int main() {
    int device = 0;
    hipDeviceProp_t prop{};
    ROCMINFER_HIP_CHECK(hipGetDevice(&device));
    ROCMINFER_HIP_CHECK(hipGetDeviceProperties(&prop, device));
    std::printf("device=%s arch=%s\n", prop.name, prop.gcnArchName);
    constexpr int rows = 16384;
    constexpr int k = 4096;
    constexpr int repeats = 20;
    const double ms = run_probe(std::size_t(rows) * k, rows, k, repeats);
    const double bytes = double(rows) * k;
    const double gbps = bytes / (ms * 1.0e6);
    std::printf("shape=%dx%d working_set=%.3f MiB kernel_ms=%.4f effective_GBps=%.2f\n",
                rows, k, bytes / (1024.0 * 1024.0), ms, gbps);
    return 0;
}
