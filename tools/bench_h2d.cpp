// Measure H2D bandwidth vs transfer size on the local GPU: large single copies
// vs the ~1.7 MB average copies the expert pump issues, pinned source.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <chrono>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    std::fprintf(stderr, "HIP error %s at %d\n", hipGetErrorString(e), __LINE__); return 1; } } while (0)

int main() {
    CHECK(hipInit(0));
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s  asyncEngines=%d\n", prop.name, prop.asyncEngineCount);
    const std::size_t pool = 256ull << 20;
    void* dev = nullptr;
    CHECK(hipMalloc(&dev, pool));
    std::vector<std::size_t> sizes = {
        256 << 10, 512 << 10, 1 << 20, 2 << 20, 4 << 20,
        8 << 20, 16 << 20, 64 << 20, 256 << 20,
    };
    for (std::size_t bytes : sizes) {
        // pinned host source
        void* host = nullptr;
        CHECK(hipHostMalloc(&host, bytes, hipHostMallocDefault));
        std::memset(host, 1, bytes);
        // warm
        for (int i = 0; i < 3; ++i)
            CHECK(hipMemcpyAsync(dev, host, bytes, hipMemcpyHostToDevice, 0));
        CHECK(hipStreamSynchronize(0));
        const int reps = bytes >= (16 << 20) ? 8 : 32;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < reps; ++i)
            CHECK(hipMemcpyAsync(dev, host, bytes, hipMemcpyHostToDevice, 0));
        CHECK(hipStreamSynchronize(0));
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
        double gbs = bytes / (ms * 1e6);
        std::printf("H2D %7.1f MB  %8.3f ms  %7.2f GB/s\n",
                    bytes / 1048576.0, ms, gbs);
        // many small copies back-to-back (pump pattern): 16 x bytes/16
        const std::size_t chunk = bytes / 16;
        if (chunk >= (64 << 10)) {
            for (int i = 0; i < 3; ++i)
                for (int c = 0; c < 16; ++c)
                    CHECK(hipMemcpyAsync(static_cast<char*>(dev) + c * chunk,
                                         static_cast<char*>(host) + c * chunk, chunk,
                                         hipMemcpyHostToDevice, 0));
            CHECK(hipStreamSynchronize(0));
            const int rreps = 16;
            auto u0 = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < rreps; ++i)
                for (int c = 0; c < 16; ++c)
                    CHECK(hipMemcpyAsync(static_cast<char*>(dev) + c * chunk,
                                         static_cast<char*>(host) + c * chunk, chunk,
                                         hipMemcpyHostToDevice, 0));
            CHECK(hipStreamSynchronize(0));
            auto u1 = std::chrono::high_resolution_clock::now();
            double ums = std::chrono::duration<double, std::milli>(u1 - u0).count()
                         / rreps;
            double ugbs = bytes / (ums * 1e6);
            std::printf("      16x%6.2f MB  %8.3f ms  %7.2f GB/s (16 copies/burst)\n",
                        chunk / 1048576.0, ums, ugbs);
        }
        CHECK(hipHostFree(host));
    }
    CHECK(hipFree(dev));
    return 0;
}
