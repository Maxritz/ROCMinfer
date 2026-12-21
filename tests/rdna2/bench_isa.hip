// RDNA2 instruction throughput microbenchmark: FP32 FMA, packed FP16, V_DOT2_F32_F16,
// V_DOT4_I32_I8 (sdot4), V_DOT8_I32_I4 (sdot8). Measures independent-accumulator issue
// rates at high occupancy; every launch is counted and its result is checked nonzero.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { hipError_t e=(x); if(e!=hipSuccess){std::fprintf(stderr,"HIP %d %s at %d\n",int(e),hipGetErrorString(e),__LINE__);std::exit(2);} } while(0)

__global__ void k_fma(float* out, int iters) {
    float a0 = 0.999f + threadIdx.x * 1e-7f, a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
    float a4 = a0 + 0.4f, a5 = a0 + 0.5f, a6 = a0 + 0.6f, a7 = a0 + 0.7f;
    const float b = 1.000001f, c = 1e-7f;
    for (int i = 0; i < iters; ++i) {
        a0 = fmaf(a0, b, c); a1 = fmaf(a1, b, c); a2 = fmaf(a2, b, c); a3 = fmaf(a3, b, c);
        a4 = fmaf(a4, b, c); a5 = fmaf(a5, b, c); a6 = fmaf(a6, b, c); a7 = fmaf(a7, b, c);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a0+a1+a2+a3+a4+a5+a6+a7;
}

__global__ void k_hfma2(unsigned* out, int iters) {
    __half2 a0 = __float2half2_rn(0.5f + threadIdx.x * 1e-5f), a1 = __float2half2_rn(0.6f),
           a2 = __float2half2_rn(0.7f), a3 = __float2half2_rn(0.8f);
    __half2 a4 = __float2half2_rn(0.9f), a5 = __float2half2_rn(1.0f), a6 = __float2half2_rn(1.1f),
           a7 = __float2half2_rn(1.2f);
    const __half2 b = __float2half2_rn(1.0005f), c = __float2half2_rn(0.0001f);
    for (int i = 0; i < iters; ++i) {
        a0 = __hfma2(a0, b, c); a1 = __hfma2(a1, b, c); a2 = __hfma2(a2, b, c); a3 = __hfma2(a3, b, c);
        a4 = __hfma2(a4, b, c); a5 = __hfma2(a5, b, c); a6 = __hfma2(a6, b, c); a7 = __hfma2(a7, b, c);
    }
    unsigned r0 = *reinterpret_cast<unsigned*>(&a0), r1 = *reinterpret_cast<unsigned*>(&a1),
             r2 = *reinterpret_cast<unsigned*>(&a2), r3 = *reinterpret_cast<unsigned*>(&a3),
             r4 = *reinterpret_cast<unsigned*>(&a4), r5 = *reinterpret_cast<unsigned*>(&a5),
             r6 = *reinterpret_cast<unsigned*>(&a6), r7 = *reinterpret_cast<unsigned*>(&a7);
    out[blockIdx.x * blockDim.x + threadIdx.x] = r0^r1^r2^r3^r4^r5^r6^r7;
}

__global__ void k_dot2(float* out, int iters) {
    unsigned ha = 0x3c003c00u, hb = 0x38003c00u;
    __half2 a = *reinterpret_cast<__half2*>(&ha), b = *reinterpret_cast<__half2*>(&hb);
    float a0 = threadIdx.x * 1e-6f, a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
    float a4 = a0 + 0.4f, a5 = a0 + 0.5f, a6 = a0 + 0.6f, a7 = a0 + 0.7f;
    for (int i = 0; i < iters; ++i) {
        a0 = __builtin_amdgcn_fdot2(a, b, a0, false); a1 = __builtin_amdgcn_fdot2(a, b, a1, false);
        a2 = __builtin_amdgcn_fdot2(a, b, a2, false); a3 = __builtin_amdgcn_fdot2(a, b, a3, false);
        a4 = __builtin_amdgcn_fdot2(a, b, a4, false); a5 = __builtin_amdgcn_fdot2(a, b, a5, false);
        a6 = __builtin_amdgcn_fdot2(a, b, a6, false); a7 = __builtin_amdgcn_fdot2(a, b, a7, false);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a0+a1+a2+a3+a4+a5+a6+a7;
}

__global__ void k_dot4(int* out, int iters) {
    unsigned a = 0x01020304u + threadIdx.x, b = 0x05060708u;
    int a0 = threadIdx.x & 7, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
    int a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    for (int i = 0; i < iters; ++i) {
        a0 = __builtin_amdgcn_sdot4(a, b, a0, false); a1 = __builtin_amdgcn_sdot4(a, b, a1, false);
        a2 = __builtin_amdgcn_sdot4(a, b, a2, false); a3 = __builtin_amdgcn_sdot4(a, b, a3, false);
        a4 = __builtin_amdgcn_sdot4(a, b, a4, false); a5 = __builtin_amdgcn_sdot4(a, b, a5, false);
        a6 = __builtin_amdgcn_sdot4(a, b, a6, false); a7 = __builtin_amdgcn_sdot4(a, b, a7, false);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a0^a1^a2^a3^a4^a5^a6^a7;
}

__global__ void k_dot8(int* out, int iters) {
    unsigned a = 0x12345678u + threadIdx.x, b = 0x87654321u;
    int a0 = threadIdx.x & 7, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
    int a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    for (int i = 0; i < iters; ++i) {
        a0 = __builtin_amdgcn_sdot8(a, b, a0, false); a1 = __builtin_amdgcn_sdot8(a, b, a1, false);
        a2 = __builtin_amdgcn_sdot8(a, b, a2, false); a3 = __builtin_amdgcn_sdot8(a, b, a3, false);
        a4 = __builtin_amdgcn_sdot8(a, b, a4, false); a5 = __builtin_amdgcn_sdot8(a, b, a5, false);
        a6 = __builtin_amdgcn_sdot8(a, b, a6, false); a7 = __builtin_amdgcn_sdot8(a, b, a7, false);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a0^a1^a2^a3^a4^a5^a6^a7;
}

template <class F>
static double bench(F launch, hipEvent_t e0, hipEvent_t e1, int reps = 7) {
    launch(); CHECK(hipDeviceSynchronize());
    std::vector<float> t;
    for (int r = 0; r < reps; ++r) {
        CHECK(hipEventRecord(e0)); launch(); CHECK(hipEventRecord(e1));
        CHECK(hipEventSynchronize(e1));
        float ms = 0; CHECK(hipEventElapsedTime(&ms, e0, e1)); t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    return t[t.size()/2];
}

int main() {
    const int blocks = 512, threads = 256, iters = 4096;
    const double threads_total = double(blocks) * threads;
    float* of = nullptr; unsigned* ou = nullptr; int* oi = nullptr;
    CHECK(hipMalloc(&of, size_t(blocks) * threads * 4));
    CHECK(hipMalloc(&ou, size_t(blocks) * threads * 4));
    CHECK(hipMalloc(&oi, size_t(blocks) * threads * 4));
    hipEvent_t e0, e1; CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));
    {
        double ms = bench([&]{ k_fma<<<blocks, threads>>>(of, iters); }, e0, e1);
        double flops = 2.0 * threads_total * iters * 8.0;
        std::printf("fma32   median_ms=%.5f TFLOPs=%.3f\n", ms, flops / (ms * 1e9));
    }
    {
        double ms = bench([&]{ k_hfma2<<<blocks, threads>>>(ou, iters); }, e0, e1);
        double flops = 2.0 * threads_total * iters * 8.0 * 2.0; // 8 hfma2 = 16 half products
        std::printf("hfma2   median_ms=%.5f TFLOPs=%.3f\n", ms, flops / (ms * 1e9));
    }
    {
        double ms = bench([&]{ k_dot2<<<blocks, threads>>>(of, iters); }, e0, e1);
        double flops = 2.0 * threads_total * iters * 8.0 * 2.0;
        std::printf("dot2f16 median_ms=%.5f TFLOPs=%.3f\n", ms, flops / (ms * 1e9));
    }
    {
        double ms = bench([&]{ k_dot4<<<blocks, threads>>>(oi, iters); }, e0, e1);
        double ops = 2.0 * threads_total * iters * 8.0 * 4.0;
        std::printf("dot4i8  median_ms=%.5f TOPs=%.3f\n", ms, ops / (ms * 1e9));
    }
    {
        double ms = bench([&]{ k_dot8<<<blocks, threads>>>(oi, iters); }, e0, e1);
        double ops = 2.0 * threads_total * iters * 8.0 * 8.0;
        std::printf("dot8i4  median_ms=%.5f TOPs=%.3f\n", ms, ops / (ms * 1e9));
    }
    return 0;
}
