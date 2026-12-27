/**
 * @file test_rdna2_wgp_local_scmu.hip
 * @brief Bounded RDNA2 WGP-local SCMU experiment.
 *
 * This is deliberately a diagnostic, not a production dispatch route.  A
 * 128-thread workgroup is four wave32s and cooperatively stages an A/B tile in
 * workgroup LDS.  The experiment measures the lowest-risk SCMU layer: local
 * cooperation without GDS, GWS, a cooperative launch, a grid barrier, or a
 * persistent worker that could wait indefinitely.  The global-memory kernel
 * uses the same scalar arithmetic and provides the cache-mediated baseline.
 */
#include "core/hip_check.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr int kM = 32;
constexpr int kN = 64;
constexpr int kK = 512;
constexpr int kKT = 32;
constexpr int kThreads = 128; // four wave32s; WGP placement is measured, not assumed
constexpr int kBlocks = 256;
constexpr int kWarmup = 3;
constexpr int kRepeats = 20;

__device__ __forceinline__ float input_a(int row, int k) {
    return float((row * 17 + k * 7) % 31 - 15) * 0.03125f;
}

__device__ __forceinline__ float input_b(int k, int col) {
    return float((k * 11 + col * 13) % 29 - 14) * 0.02734375f;
}

/** @brief Four-wave WGP-local candidate using only workgroup LDS. */
__global__ void wgp_local_scmu_kernel(float* out) {
    __shared__ float a_tile[kM * kKT];
    __shared__ float b_tile[kKT * kN];
    const int tid = int(threadIdx.x);

    float* block_out = out + std::uint64_t(blockIdx.x) * kM * kN;
    for (int flat = tid; flat < kM * kN; flat += kThreads) {
        const int row = flat / kN;
        const int col = flat % kN;
        float acc = 0.0f;
        for (int kt0 = 0; kt0 < kK; kt0 += kKT) {
            // Every workgroup loads the same tile cooperatively.  Keeping the
            // barriers at the loop boundary makes the local-SCMU contract
            // explicit and avoids any dependence on a GPU-wide rendezvous.
            for (int i = tid; i < kM * kKT; i += kThreads) {
                a_tile[i] = input_a(i / kKT, (i % kKT) + kt0);
            }
            for (int i = tid; i < kKT * kN; i += kThreads) {
                b_tile[i] = input_b((i / kN) + kt0, i % kN);
            }
            __syncthreads();
            for (int kk = 0; kk < kKT; ++kk) {
                acc = fmaf(a_tile[row * kKT + kk],
                           b_tile[kk * kN + col], acc);
            }
            __syncthreads();
        }
        block_out[flat] = acc;
    }
}

/** @brief Same arithmetic without LDS, used as the cache-mediated baseline. */
__global__ void cache_mediated_baseline_kernel(float* out) {
    const int tid = int(threadIdx.x);
    float* block_out = out + std::uint64_t(blockIdx.x) * kM * kN;
    for (int flat = tid; flat < kM * kN; flat += kThreads) {
        const int row = flat / kN;
        const int col = flat % kN;
        float acc = 0.0f;
        for (int kk = 0; kk < kK; ++kk) {
            acc = fmaf(input_a(row, kk), input_b(kk, col), acc);
        }
        block_out[flat] = acc;
    }
}

double elapsed_ms(float* out, bool local) {
    const dim3 grid(kBlocks), block(kThreads);
    for (int i = 0; i < kWarmup; ++i) {
        if (local) wgp_local_scmu_kernel<<<grid, block>>>(out);
        else cache_mediated_baseline_kernel<<<grid, block>>>(out);
    }
    ROCMINFER_HIP_CHECK(hipGetLastError());
    ROCMINFER_HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    ROCMINFER_HIP_CHECK(hipEventCreate(&start));
    ROCMINFER_HIP_CHECK(hipEventCreate(&stop));
    ROCMINFER_HIP_CHECK(hipEventRecord(start));
    for (int i = 0; i < kRepeats; ++i) {
        if (local) wgp_local_scmu_kernel<<<grid, block>>>(out);
        else cache_mediated_baseline_kernel<<<grid, block>>>(out);
    }
    ROCMINFER_HIP_CHECK(hipGetLastError());
    ROCMINFER_HIP_CHECK(hipEventRecord(stop));
    ROCMINFER_HIP_CHECK(hipEventSynchronize(stop));
    float ms = 0.0f;
    ROCMINFER_HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    ROCMINFER_HIP_CHECK(hipEventDestroy(start));
    ROCMINFER_HIP_CHECK(hipEventDestroy(stop));
    return double(ms) / kRepeats;
}

std::vector<float> reference() {
    std::vector<float> ref(std::size_t(kM) * kN);
    for (int row = 0; row < kM; ++row) {
        for (int col = 0; col < kN; ++col) {
            float acc = 0.0f;
            for (int kk = 0; kk < kK; ++kk) {
                const float a = float((row * 17 + kk * 7) % 31 - 15) * 0.03125f;
                const float b = float((kk * 11 + col * 13) % 29 - 14) * 0.02734375f;
                acc = std::fma(a, b, acc);
            }
            ref[std::size_t(row) * kN + col] = acc;
        }
    }
    return ref;
}

void verify(const std::vector<float>& got, const std::vector<float>& ref,
            const char* label) {
    float max_abs = 0.0f;
    double checksum = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        checksum += double(got[i]);
    }
    if (max_abs > 2.0e-4f) {
        std::fprintf(stderr, "%s correctness failure: max_abs=%.9g\n", label,
                     double(max_abs));
        std::exit(1);
    }
    std::printf("%s max_abs=%.9g checksum=%.9f\n", label, double(max_abs), checksum);
}

} // namespace

int main() {
    hipDeviceProp_t prop{};
    ROCMINFER_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device=%s arch=%s geometry=M%d N%d K%d waves_per_block=4 blocks=%d\n",
                prop.name, prop.gcnArchName, kM, kN, kK, kBlocks);

    float* out = nullptr;
    const std::size_t output_count = std::size_t(kBlocks) * kM * kN;
    ROCMINFER_HIP_CHECK(hipMalloc(&out, output_count * sizeof(float)));
    const std::vector<float> ref = reference();
    const double local_ms = elapsed_ms(out, true);
    std::vector<float> local(kM * kN);
    ROCMINFER_HIP_CHECK(hipMemcpy(local.data(), out, local.size() * sizeof(float),
                                  hipMemcpyDeviceToHost));
    verify(local, ref, "wgp_local_scmu");

    const double baseline_ms = elapsed_ms(out, false);
    std::vector<float> baseline(kM * kN);
    ROCMINFER_HIP_CHECK(hipMemcpy(baseline.data(), out, baseline.size() * sizeof(float),
                                  hipMemcpyDeviceToHost));
    verify(baseline, ref, "cache_mediated_baseline");

    const double flops = 2.0 * kBlocks * kM * kN * kK;
    std::printf("local_ms=%.5f baseline_ms=%.5f local_GFLOPs=%.2f baseline_GFLOPs=%.2f\n",
                local_ms, baseline_ms, flops / (local_ms * 1.0e6),
                flops / (baseline_ms * 1.0e6));
    ROCMINFER_HIP_CHECK(hipFree(out));
    return 0;
}
