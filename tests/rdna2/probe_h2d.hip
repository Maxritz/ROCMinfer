// Pinned H2D bandwidth and copy/compute overlap probe on the WDDM ROCm stack.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#define CHECK(x) do { hipError_t e=(x); if(e!=hipSuccess){std::fprintf(stderr,"HIP %d %s line %d\n",int(e),hipGetErrorString(e),__LINE__);std::exit(2);} } while(0)

__global__ void busy_kernel(float* out, int iters) {
    float a0 = 0.999f + threadIdx.x * 1e-6f, a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
    const float b = 1.000001f, c = 1e-7f;
    for (int i = 0; i < iters; ++i) {
        a0 = fmaf(a0, b, c); a1 = fmaf(a1, b, c); a2 = fmaf(a2, b, c); a3 = fmaf(a3, b, c);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a0 + a1 + a2 + a3;
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    hipStream_t s0{}, s1{};
    CHECK(hipStreamCreate(&s0));
    CHECK(hipStreamCreate(&s1));
    const size_t chunk = 2ull << 20;
    const int reps = 256;
    void* dev = nullptr;
    CHECK(hipMalloc(&dev, chunk));
    float* out = nullptr;
    CHECK(hipMalloc(&out, 80 * 256 * 4));
    for (int mode = 0; mode < 2; ++mode) {
        void* host = nullptr;
        CHECK(hipHostMalloc(&host, chunk, mode == 1 ? hipHostMallocWriteCombined : 0));
        std::vector<unsigned char> src(chunk, 0);
        std::memcpy(host, src.data(), chunk);
        CHECK(hipDeviceSynchronize());
        // warm
        for (int i = 0; i < 8; ++i) CHECK(hipMemcpyAsync(dev, host, chunk, hipMemcpyHostToDevice, s0));
        CHECK(hipStreamSynchronize(s0));
        double t0 = now_s();
        for (int i = 0; i < reps; ++i) CHECK(hipMemcpyAsync(dev, host, chunk, hipMemcpyHostToDevice, s0));
        CHECK(hipStreamSynchronize(s0));
        double t1 = now_s();
        const double bytes = double(chunk) * reps;
        std::printf("h2d_pinned mode=%s bytes=%.1fMB time=%.4fs GB/s=%.2f\n",
                    mode == 1 ? "writecombined" : "regular", bytes / 1e6, t1 - t0,
                    bytes / 1e9 / (t1 - t0));
        // Per-transfer overhead: the same total bytes split into smaller copies (the
        // expert streaming path issues one copy per expert, 100-500 KB each).
        for (const size_t small : {64ull << 10, 256ull << 10, 1ull << 20}) {
            const int n = static_cast<int>((32ull << 20) / small);
            for (int i = 0; i < 4; ++i)
                CHECK(hipMemcpyAsync(dev, host, small, hipMemcpyHostToDevice, s0));
            CHECK(hipStreamSynchronize(s0));
            double q0 = now_s();
            for (int i = 0; i < n; ++i)
                CHECK(hipMemcpyAsync(dev, host, small, hipMemcpyHostToDevice, s0));
            CHECK(hipStreamSynchronize(s0));
            double q1 = now_s();
            const double qb = double(small) * n;
            std::printf("h2d_small mode=%s chunk=%4.0fKB copies=%4d bytes=%.1fMB time=%.4fs GB/s=%.2f us/copy=%.1f\n",
                        mode == 1 ? "wc" : "regular", small / 1024.0, n, qb / 1e6, q1 - q0,
                        qb / 1e9 / (q1 - q0), (q1 - q0) * 1e6 / n);
        }
        // Copy/compute overlap: busy kernel on s0 and H2D on s1 (or same stream), for a
        // short and a long compute kernel so the overlap capability is visible at both ends.
        for (const int iters : {60000, 600000}) {
            const int blocks = 20 * 4, threads = 256;
            CHECK(hipStreamSynchronize(s0)); CHECK(hipStreamSynchronize(s1));
            double a0 = now_s();
            busy_kernel<<<blocks, threads, 0, s0>>>(out, iters);
            CHECK(hipStreamSynchronize(s0));
            double a1 = now_s();
            double b0 = now_s();
            for (int i = 0; i < reps; ++i) CHECK(hipMemcpyAsync(dev, host, chunk, hipMemcpyHostToDevice, s0));
            CHECK(hipStreamSynchronize(s0));
            double b1 = now_s();
            double c0 = now_s();
            busy_kernel<<<blocks, threads, 0, s0>>>(out, iters);
            for (int i = 0; i < reps; ++i) CHECK(hipMemcpyAsync(dev, host, chunk, hipMemcpyHostToDevice, s1));
            CHECK(hipStreamSynchronize(s0));
            CHECK(hipStreamSynchronize(s1));
            double c1 = now_s();
            double d0 = now_s();
            busy_kernel<<<blocks, threads, 0, s0>>>(out, iters);
            for (int i = 0; i < reps; ++i) CHECK(hipMemcpyAsync(dev, host, chunk, hipMemcpyHostToDevice, s0));
            CHECK(hipStreamSynchronize(s0));
            double d1 = now_s();
            std::printf("overlap mode=%s iters=%d compute=%.4fs copy=%.4fs conc_streams=%.4fs "
                        "same_stream=%.4fs hidden=%.2f\n",
                        mode == 1 ? "wc" : "regular", iters, a1 - a0, b1 - b0, c1 - c0, d1 - d0,
                        ((a1 - a0) + (b1 - b0) - (c1 - c0)) / (a1 - a0));
        }
        CHECK(hipHostFree(host));
    }
#if defined(_WIN32)
    {
        // Pageable heap source vs file-backed mapped source (OS page cache), same 2 MiB chunks.
        const int preps = 64;
        unsigned char* pageable = static_cast<unsigned char*>(
            VirtualAlloc(nullptr, chunk, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        if (pageable) {
            std::memset(pageable, 1, chunk);
            for (int i = 0; i < 8; ++i)
                CHECK(hipMemcpyAsync(dev, pageable + (i & 7) * (chunk / 8), chunk / 8,
                                     hipMemcpyHostToDevice, s0));
            CHECK(hipStreamSynchronize(s0));
            double t0 = now_s();
            for (int i = 0; i < preps; ++i)
                CHECK(hipMemcpyAsync(dev, pageable, chunk, hipMemcpyHostToDevice, s0));
            CHECK(hipStreamSynchronize(s0));
            double t1 = now_s();
            std::printf("h2d_pageable bytes=%.1fMB time=%.4fs GB/s=%.2f\n",
                        double(chunk) * preps / 1e6, t1 - t0,
                        double(chunk) * preps / 1e9 / (t1 - t0));
            VirtualFree(pageable, 0, MEM_RELEASE);
        }
        const char* path = std::getenv("NINFER_RDNA2_H2D_MAP_FILE");
        if (path) {
            HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                   FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (f != INVALID_HANDLE_VALUE) {
                HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
                const unsigned char* view =
                    m ? static_cast<const unsigned char*>(MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0))
                      : nullptr;
                if (view) {
                    const size_t off = 512ull << 20;
                    volatile unsigned char sink = 0;
                    for (size_t i = 0; i < chunk; i += 4096) sink ^= view[off + i];
                    (void)sink;
                    for (int i = 0; i < 8; ++i)
                        CHECK(hipMemcpyAsync(dev, view + off + (i & 7) * (chunk / 8),
                                             chunk / 8, hipMemcpyHostToDevice, s0));
                    CHECK(hipStreamSynchronize(s0));
                    double t0 = now_s();
                    for (int i = 0; i < preps; ++i)
                        CHECK(hipMemcpyAsync(dev, view + off, chunk, hipMemcpyHostToDevice, s0));
                    CHECK(hipStreamSynchronize(s0));
                    double t1 = now_s();
                    std::printf("h2d_mapped_file bytes=%.1fMB time=%.4fs GB/s=%.2f\n",
                                double(chunk) * preps / 1e6, t1 - t0,
                                double(chunk) * preps / 1e9 / (t1 - t0));
                    UnmapViewOfFile(view);
                }
                if (m) CloseHandle(m);
                CloseHandle(f);
            }
        }
    }
#endif
    CHECK(hipFree(dev));
    CHECK(hipFree(out));
    return 0;
}
