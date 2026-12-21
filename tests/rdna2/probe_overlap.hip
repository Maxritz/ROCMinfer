// WDDM / RDNA2 hardware queue probe: do kernels on two HIP streams overlap?
// Also queries stream priority range and tests copy/compute overlap with pinned H2D.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { hipError_t e=(x); if(e!=hipSuccess){std::fprintf(stderr,"HIP err %d %s line %d\n",int(e),hipGetErrorString(e),__LINE__);std::exit(2);} } while(0)

__global__ void busy_kernel(float* out, int iters, int seed) {
    float a0 = 0.999f + (threadIdx.x + seed) * 1e-6f, a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
    const float b = 1.000001f, c = 1e-7f;
    for (int i = 0; i < iters; ++i) {
        a0 = fmaf(a0, b, c); a1 = fmaf(a1, b, c); a2 = fmaf(a2, b, c); a3 = fmaf(a3, b, c);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a0 + a1 + a2 + a3;
}

__global__ void dummy_wait(float* out) { if (threadIdx.x == 999999) out[0] = 1.0f; }

template <class F>
double time_ms(F f, int reps = 5) {
    std::vector<double> v;
    for (int r = 0; r < reps; ++r) {
        CHECK(hipDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        f();
        CHECK(hipDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        v.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    hipStream_t s0{}, s1{}, s2{};
    CHECK(hipStreamCreateWithFlags(&s0, hipStreamNonBlocking));
    CHECK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));
    CHECK(hipStreamCreateWithFlags(&s2, hipStreamNonBlocking));
    int lo = 0, hi = 0;
    CHECK(hipDeviceGetStreamPriorityRange(&lo, &hi));
    std::printf("stream_priority_range low=%d high=%d\n", lo, hi);
    hipStream_t shi{}, slo{};
    CHECK(hipStreamCreateWithPriority(&shi, hipStreamNonBlocking, hi));
    CHECK(hipStreamCreateWithPriority(&slo, hipStreamNonBlocking, lo));

    float* out = nullptr;
    const int blocks = 80 * 2, threads = 256;
    CHECK(hipMalloc(&out, size_t(blocks) * threads * 4));
    dummy_wait<<<1, 1, 0, s0>>>(out);
    CHECK(hipDeviceSynchronize());

    // 1. Same stream serial (two launches)
    double serial = time_ms([&] {
        busy_kernel<<<blocks, threads, 0, s0>>>(out, 4096, 1);
        busy_kernel<<<blocks, threads, 0, s0>>>(out, 4096, 2);
    });
    // 2. Two streams concurrent
    double conc = time_ms([&] {
        busy_kernel<<<blocks, threads, 0, s0>>>(out, 4096, 1);
        busy_kernel<<<blocks, threads, 0, s1>>>(out, 4096, 2);
    });
    // 3. Two streams, high priority vs low priority
    double conc_prio = time_ms([&] {
        busy_kernel<<<blocks, threads, 0, shi>>>(out, 4096, 1);
        busy_kernel<<<blocks, threads, 0, slo>>>(out, 4096, 2);
    });
    // 4. Small-grid kernels (one block per stream) serial vs concurrent, many launches
    const int small_blocks = 1;
    double small_serial = time_ms([&] {
        for (int i = 0; i < 200; ++i) busy_kernel<<<small_blocks, threads, 0, s0>>>(out, 1024, i);
        CHECK(hipStreamSynchronize(s0));
    });
    double small_conc = time_ms([&] {
        for (int i = 0; i < 100; ++i) busy_kernel<<<small_blocks, threads, 0, s0>>>(out, 1024, i);
        for (int i = 0; i < 100; ++i) busy_kernel<<<small_blocks, threads, 0, s1>>>(out, 1024, i + 1000);
        CHECK(hipStreamSynchronize(s0));
        CHECK(hipStreamSynchronize(s1));
    });

    std::printf("serial_2same_stream_ms=%.4f concurrent_2streams_ms=%.4f speedup=%.3f\n",
                serial, conc, serial / conc);
    std::printf("concurrent_hi_lo_ms=%.4f\n", conc_prio);
    std::printf("small_serial_200_ms=%.4f small_concurrent_200_ms=%.4f speedup=%.3f\n",
                small_serial, small_conc, small_serial / small_conc);
    std::fflush(stdout);
    return 0;
}
