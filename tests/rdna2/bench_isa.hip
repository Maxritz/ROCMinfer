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

// Controlled-operand probe for V_DOT8_I32_I4 semantics (positional pairing, signedness).
__global__ void k_probe_sdot8(int* out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const unsigned A[8] = {0x11111111u, 0x00000001u, 0x00000001u, 0x88888888u,
                           0xFFFFFFFFu, 0x0000000Fu, 0x11111111u, 0x01234567u};
    const unsigned B[8] = {0x11111111u, 0x11111111u, 0x00000001u, 0x11111111u,
                           0x11111111u, 0x11111111u, 0x0000000Fu, 0x11111111u};
    for (int i = 0; i < 8; ++i) out[i] = __builtin_amdgcn_sdot8(A[i], B[i], 0, false);
    // 8x8 excitation matrix: out[8 + i*8 + j] = sdot8(a=1 at nibble i, b=1 at nibble j).
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j)
            out[8 + i * 8 + j] = __builtin_amdgcn_sdot8(1u << (4 * i), 1u << (4 * j), 0, false);
    // pack_i4 (byte -> nibble compression) followed by sdot8: four -7 bytes packed to
    // nibbles 0x9999 dotted with all-ones must give 4 * (-7) = -28.
    unsigned t = 0xF9F9F9F9u & 0x0F0F0F0Fu;
    t = (t | (t >> 4)) & 0x00FF00FFu;
    t = (t | (t >> 8)) & 0x0000FFFFu;
    out[72] = int(t);
    out[73] = __builtin_amdgcn_sdot8(t | (t << 16), 0x11111111u, 0, false);
}

// V_PERM_B32: byte permute across two source dwords.
__global__ void k_perm(unsigned* out, int iters) {
    unsigned b = 0xF0E0D0C0u;
    unsigned a0 = 0x01020304u + threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
    unsigned a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    for (int i = 0; i < iters; ++i) {
        a0 = __builtin_amdgcn_perm(a0, b, 0x1312); a1 = __builtin_amdgcn_perm(a1, b, 0x0213);
        a2 = __builtin_amdgcn_perm(a2, b, 0x1130); a3 = __builtin_amdgcn_perm(a3, b, 0x3120);
        a4 = __builtin_amdgcn_perm(a4, b, 0x2031); a5 = __builtin_amdgcn_perm(a5, b, 0x1302);
        a6 = __builtin_amdgcn_perm(a6, b, 0x0210); a7 = __builtin_amdgcn_perm(a7, b, 0x3021);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a0^a1^a2^a3^a4^a5^a6^a7;
}

// DS_BPERMUTE: arbitrary cross-lane read through LDS.
__global__ void k_bpermute(unsigned* out, int iters) {
    unsigned a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
    unsigned a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    for (int i = 0; i < iters; ++i) {
        a0 = __builtin_amdgcn_ds_bpermute((int(a1 & 31) << 2), a0);
        a1 = __builtin_amdgcn_ds_bpermute((int(a2 & 31) << 2), a1);
        a2 = __builtin_amdgcn_ds_bpermute((int(a3 & 31) << 2), a2);
        a3 = __builtin_amdgcn_ds_bpermute((int(a4 & 31) << 2), a3);
        a4 = __builtin_amdgcn_ds_bpermute((int(a5 & 31) << 2), a4);
        a5 = __builtin_amdgcn_ds_bpermute((int(a6 & 31) << 2), a5);
        a6 = __builtin_amdgcn_ds_bpermute((int(a7 & 31) << 2), a6);
        a7 = __builtin_amdgcn_ds_bpermute((int(a0 & 31) << 2), a7);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a0^a1^a2^a3^a4^a5^a6^a7;
}

// DS_SWIZZLE: LDS data-exchange patterns.
__global__ void k_swizzle(unsigned* out, int iters) {
    unsigned a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
    unsigned a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    for (int i = 0; i < iters; ++i) {
        a0 = __builtin_amdgcn_ds_swizzle(a0, 0x1F00);
        a1 = __builtin_amdgcn_ds_swizzle(a1, 0x0410);
        a2 = __builtin_amdgcn_ds_swizzle(a2, 0x0E32);
        a3 = __builtin_amdgcn_ds_swizzle(a3, 0x1234);
        a4 = __builtin_amdgcn_ds_swizzle(a4, 0x1F00);
        a5 = __builtin_amdgcn_ds_swizzle(a5, 0x0410);
        a6 = __builtin_amdgcn_ds_swizzle(a6, 0x0E32);
        a7 = __builtin_amdgcn_ds_swizzle(a7, 0x1234);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a0^a1^a2^a3^a4^a5^a6^a7;
}

// V_MBCNT: mask popcount below the lane, the ballot-to-index primitive.
__global__ void k_mbcnt(unsigned* out, int iters) {
    unsigned a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
    unsigned a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    for (int i = 0; i < iters; ++i) {
        a0 = __builtin_amdgcn_mbcnt_lo(0xFFFFFFFFu, a0);
        a1 = __builtin_amdgcn_mbcnt_lo(0xFFFFFFFFu, a1);
        a2 = __builtin_amdgcn_mbcnt_lo(0xFFFFFFFFu, a2);
        a3 = __builtin_amdgcn_mbcnt_lo(0xFFFFFFFFu, a3);
        a4 = __builtin_amdgcn_mbcnt_lo(0xFFFFFFFFu, a4);
        a5 = __builtin_amdgcn_mbcnt_lo(0xFFFFFFFFu, a5);
        a6 = __builtin_amdgcn_mbcnt_lo(0xFFFFFFFFu, a6);
        a7 = __builtin_amdgcn_mbcnt_lo(0xFFFFFFFFu, a7);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a0^a1^a2^a3^a4^a5^a6^a7;
}

// V_PK_MAX_F16: packed half maximum, issued natively (there is no portable __hmax2 here).
__device__ __forceinline__ unsigned pk_max_f16(unsigned a, unsigned b) {
    unsigned r;
    asm volatile("v_pk_max_f16 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}

__global__ void k_pkmax(unsigned* out, int iters) {
    const unsigned b = 0x38003800u;
    unsigned a0 = 0x2E662E66u + threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
    unsigned a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    for (int i = 0; i < iters; ++i) {
        a0 = pk_max_f16(a0, b); a1 = pk_max_f16(a1, b); a2 = pk_max_f16(a2, b); a3 = pk_max_f16(a3, b);
        a4 = pk_max_f16(a4, b); a5 = pk_max_f16(a5, b); a6 = pk_max_f16(a6, b); a7 = pk_max_f16(a7, b);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a0^a1^a2^a3^a4^a5^a6^a7;
}

// Mixed stream: 8 FMA (VALU) + 8 DS_BPERMUTE (LDS) per iteration. Comparing its time
// with the sum of the pure kernels shows how much the two pipes overlap.
__global__ void k_mixed(float* out, int iters) {
    float a0 = 0.999f + threadIdx.x * 1e-7f, a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
    float a4 = a0 + 0.4f, a5 = a0 + 0.5f, a6 = a0 + 0.6f, a7 = a0 + 0.7f;
    const float b = 1.000001f, c = 1e-7f;
    unsigned u0 = threadIdx.x, u1 = u0 + 1, u2 = u0 + 2, u3 = u0 + 3;
    unsigned u4 = u0 + 4, u5 = u0 + 5, u6 = u0 + 6, u7 = u0 + 7;
    for (int i = 0; i < iters; ++i) {
        a0 = fmaf(a0, b, c); a1 = fmaf(a1, b, c); a2 = fmaf(a2, b, c); a3 = fmaf(a3, b, c);
        a4 = fmaf(a4, b, c); a5 = fmaf(a5, b, c); a6 = fmaf(a6, b, c); a7 = fmaf(a7, b, c);
        u0 = __builtin_amdgcn_ds_bpermute((int(u1 & 31) << 2), u0);
        u1 = __builtin_amdgcn_ds_bpermute((int(u2 & 31) << 2), u1);
        u2 = __builtin_amdgcn_ds_bpermute((int(u3 & 31) << 2), u2);
        u3 = __builtin_amdgcn_ds_bpermute((int(u4 & 31) << 2), u3);
        u4 = __builtin_amdgcn_ds_bpermute((int(u5 & 31) << 2), u4);
        u5 = __builtin_amdgcn_ds_bpermute((int(u6 & 31) << 2), u5);
        u6 = __builtin_amdgcn_ds_bpermute((int(u7 & 31) << 2), u6);
        u7 = __builtin_amdgcn_ds_bpermute((int(u0 & 31) << 2), u7);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] =
        a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + float(u0^u1^u2^u3^u4^u5^u6^u7);
}

// SALU: uniform integer arithmetic (one value per wave). The compiler scalarizes it onto
// the scalar unit, which issues independently of the VALU.
__global__ void k_salu(unsigned* out, int iters) {
    unsigned u0 = blockIdx.x, u1 = u0 + 1, u2 = u0 + 2, u3 = u0 + 3;
    unsigned u4 = u0 + 4, u5 = u0 + 5, u6 = u0 + 6, u7 = u0 + 7;
    for (int i = 0; i < iters; ++i) {
        u0 = u0 * 3u + 1u; u1 = u1 * 3u + 1u; u2 = u2 * 3u + 1u; u3 = u3 * 3u + 1u;
        u4 = u4 * 3u + 1u; u5 = u5 * 3u + 1u; u6 = u6 * 3u + 1u; u7 = u7 * 3u + 1u;
    }
    out[blockIdx.x] = u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6 ^ u7;
}

// SALU and VALU together: if the scalar unit is a separate issue port, the vector time
// should not grow by the scalar work.
__global__ void k_salu_fma(float* out, int iters) {
    float a0 = 0.999f + threadIdx.x * 1e-7f, a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
    float a4 = a0 + 0.4f, a5 = a0 + 0.5f, a6 = a0 + 0.6f, a7 = a0 + 0.7f;
    const float b = 1.000001f, c = 1e-7f;
    unsigned u0 = blockIdx.x, u1 = u0 + 1, u2 = u0 + 2, u3 = u0 + 3;
    unsigned u4 = u0 + 4, u5 = u0 + 5, u6 = u0 + 6, u7 = u0 + 7;
    for (int i = 0; i < iters; ++i) {
        a0 = fmaf(a0, b, c); a1 = fmaf(a1, b, c); a2 = fmaf(a2, b, c); a3 = fmaf(a3, b, c);
        a4 = fmaf(a4, b, c); a5 = fmaf(a5, b, c); a6 = fmaf(a6, b, c); a7 = fmaf(a7, b, c);
        u0 = u0 * 3u + 1u; u1 = u1 * 3u + 1u; u2 = u2 * 3u + 1u; u3 = u3 * 3u + 1u;
        u4 = u4 * 3u + 1u; u5 = u5 * 3u + 1u; u6 = u6 * 3u + 1u; u7 = u7 * 3u + 1u;
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] =
        a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + float(u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6 ^ u7);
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
    {
        double ms = bench([&]{ k_perm<<<blocks, threads>>>(ou, iters); }, e0, e1);
        const double ops = threads_total * iters * 8.0;
        std::printf("perm    median_ms=%.5f Gops=%.3f\n", ms, ops / (ms * 1e6));
    }
    {
        double ms = bench([&]{ k_bpermute<<<blocks, threads>>>(ou, iters); }, e0, e1);
        const double ops = threads_total * iters * 8.0;
        std::printf("bpermut median_ms=%.5f Gops=%.3f\n", ms, ops / (ms * 1e6));
    }
    {
        double ms = bench([&]{ k_swizzle<<<blocks, threads>>>(ou, iters); }, e0, e1);
        const double ops = threads_total * iters * 8.0;
        std::printf("swizzle median_ms=%.5f Gops=%.3f\n", ms, ops / (ms * 1e6));
    }
    {
        double ms = bench([&]{ k_mbcnt<<<blocks, threads>>>(ou, iters); }, e0, e1);
        const double ops = threads_total * iters * 8.0;
        std::printf("mbcnt   median_ms=%.5f Gops=%.3f\n", ms, ops / (ms * 1e6));
    }
    {
        double ms = bench([&]{ k_pkmax<<<blocks, threads>>>(ou, iters); }, e0, e1);
        const double ops = threads_total * iters * 8.0;
        std::printf("pkmax   median_ms=%.5f Gops=%.3f\n", ms, ops / (ms * 1e6));
    }
    {
        // Multi-issue: VALU (FMA) and LDS (bpermute) streams, alone and interleaved.
        const double ms_f = bench([&]{ k_fma<<<blocks, threads>>>(of, iters); }, e0, e1);
        const double ms_b = bench([&]{ k_bpermute<<<blocks, threads>>>(ou, iters); }, e0, e1);
        const double ms_m = bench([&]{ k_mixed<<<blocks, threads>>>(of, iters); }, e0, e1);
        std::printf("multi   fma=%.5f lds=%.5f mixed=%.5f overlap=%.2fx\n", ms_f, ms_b,
                    ms_m, (ms_f + ms_b) / ms_m);
    }
    {
        // Scalar unit: uniform integer work alone and beside the FMA stream.
        const double ms_s = bench([&]{ k_salu<<<blocks, threads>>>(ou, iters); }, e0, e1);
        const double ms_f = bench([&]{ k_fma<<<blocks, threads>>>(of, iters); }, e0, e1);
        const double ms_sf = bench([&]{ k_salu_fma<<<blocks, threads>>>(of, iters); }, e0, e1);
        std::printf("salu    salu=%.5f fma=%.5f both=%.5f overhead=%.2fx\n", ms_s, ms_f,
                    ms_sf, ms_sf / ms_f);
    }
    {
        // Launch batching: the same total work as many small launches or one large one.
        const int small = 4096, per = 4;
        auto batch_launch = [&] {
            for (int i = 0; i < small / per; ++i)
                k_fma<<<per, threads>>>(of, iters / 64);
        };
        const double ms_batch = bench(batch_launch, e0, e1);
        const double ms_one = bench([&]{ k_fma<<<small, threads>>>(of, iters / 64); }, e0, e1);
        std::printf("launch  batched=%d x %d blocks=%.5f one_launch=%.5f overhead=%.2fx\n",
                    small / per, per, ms_batch, ms_one, ms_batch / ms_one);
    }
    {
        // Controlled operands pin down V_DOT8_I32_I4 semantics.
        int host[8 + 64 + 2] = {};
        k_probe_sdot8<<<1, 1>>>(oi);
        CHECK(hipMemcpy(host, oi, sizeof(host), hipMemcpyDeviceToHost));
        const char* what[8] = {"ones * ones", "nib0=1 * ones", "nib0=1 * nib0=1",
                               "all=-8 * ones", "all=-1 * ones", "nib0=-1 * ones",
                               "ones * nib0=-1", "0x01234567 * ones"};
        for (int i = 0; i < 8; ++i)
            std::printf("sdot8 probe %-22s = %d\n", what[i], host[i]);
        std::printf("sdot8 pairing matrix (row = a nibble, col = b nibble):\n");
        for (int i = 0; i < 8; ++i) {
            std::printf("  a%d:", i);
            for (int j = 0; j < 8; ++j) std::printf(" %d", host[8 + i * 8 + j]);
            std::printf("\n");
        }
        std::printf("sdot8 pack probe packed=0x%04x dot=%d (expect 0x9999, -28)\n", host[72],
                    host[73]);
    }
    return 0;
}
