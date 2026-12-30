// Measure RDNA2 read bandwidth from hipHostMallocMapped host memory (ReBAR path)
// vs device VRAM, using a memory-bound kernel. Decides whether the grouped MoE
// kernels can read host-resident expert slabs directly at >10 GB/s.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <chrono>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    std::fprintf(stderr, "HIP error %s at %d\n", hipGetErrorString(e), __LINE__); return 1; } } while (0)

// Each block reads a contiguous span with float4 loads and reduces; enough blocks
// in flight to saturate the bus.
__global__ __launch_bounds__(256) void read_bw_kernel(const float4* __restrict__ src,
                                                       float* __restrict__ sink,
                                                       std::size_t n4) {
    const std::size_t stride = gridDim.x * blockDim.x;
    float acc = 0.f;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 v = src[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 1234.5678f) sink[0] = acc;  // never true; keeps loads alive
}

static double bench(const void* src, std::size_t bytes, int reps) {
    float* sink = nullptr;
    CHECK(hipMalloc(&sink, 16));
    CHECK(hipMemset(sink, 0, 16));
    const std::size_t n4 = bytes / 16;
    // warm
    read_bw_kernel<<<2048, 256>>>(static_cast<const float4*>(src), sink, n4);
    CHECK(hipDeviceSynchronize());
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < reps; ++r)
        read_bw_kernel<<<2048, 256>>>(static_cast<const float4*>(src), sink, n4);
    CHECK(hipDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    CHECK(hipFree(sink));
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    return bytes / (ms * 1e6);
}

int main() {
    CHECK(hipInit(0));
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s  integrated=%d  hostNativeAtomic=%d\n", prop.name,
                prop.integrated, int(prop.hostNativeAtomicSupported));
    const std::size_t bytes = 256ull << 20;  // 256 MB working set (larger than L2 6MB)
    // 1) device VRAM baseline
    void* dev = nullptr;
    CHECK(hipMalloc(&dev, bytes));
    CHECK(hipMemset(dev, 1, bytes));
    std::printf("VRAM read   : %7.2f GB/s\n", bench(dev, bytes, 20));
    CHECK(hipFree(dev));

    // 2) mapped host memory (ReBAR when available)
    void* host = nullptr;
    CHECK(hipHostMalloc(&host, bytes, hipHostMallocMapped | hipHostMallocNonCoherent));
    void* dev_mapped = nullptr;
    CHECK(hipHostGetDevicePointer(&dev_mapped, host, 0));
    std::memset(host, 1, bytes);
    std::printf("Mapped read : %7.2f GB/s  (device ptr %p == host %p: %d)\n",
                bench(dev_mapped, bytes, 20), dev_mapped, host, dev_mapped == host);
    CHECK(hipHostFree(host));

    // 3) coherent mapped (no NonCoherent flag)
    void* host2 = nullptr;
    CHECK(hipHostMalloc(&host2, bytes, hipHostMallocMapped));
    void* dev_mapped2 = nullptr;
    CHECK(hipHostGetDevicePointer(&dev_mapped2, host2, 0));
    std::memset(host2, 1, bytes);
    std::printf("Mapped coher: %7.2f GB/s\n", bench(dev_mapped2, bytes, 20));
    CHECK(hipHostFree(host2));
    return 0;
}
