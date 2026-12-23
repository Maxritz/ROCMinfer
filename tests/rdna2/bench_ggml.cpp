// GGML quantized/dense matmul microbenchmark: warm-VRAM kernel throughput for the shapes the
// streaming runtime exercises (dense projections, expert matrices, decode and prefill widths).
#include "rdna2/core/device.h"
#include "rdna2/core/hip_check.h"
#include "rdna2/ops/ggml_kernels.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace ninfer::rdna2;

static std::uint32_t type_id(int t) {
    switch (t) {
    case 0: return 0;
    case 1: return 1;
    case 2: return 2;
    case 6: return 6;
    case 8: return 8;
    case 12: return 12;
    case 13: return 13;
    case 14: return 14;
    case 16: return 16;
    case 17: return 17;
    case 18: return 18;
    case 20: return 20;
    case 29: return 29;
    case 30: return 30;
    default: return 0xFFFFFFFFu;
    }
}

static double row_bytes_of(int t, int k) {
    switch (t) {
    case 0: return double(k) * 4.0;
    case 1: case 30: return double(k) * 2.0;
    case 2: return double(k / 32) * 18.0;
    case 6: return double(k / 32) * 22.0;
    case 8: return double(k / 32) * 34.0;
    case 20: return double(k / 32) * 18.0;
    case 12: return double(k / 256) * 144.0;
    case 13: return double(k / 256) * 176.0;
    case 14: return double(k / 256) * 210.0;
    case 16: return double(k / 256) * 66.0;
    case 17: return double(k / 256) * 74.0;
    case 18: return double(k / 256) * 98.0;
    case 29: return double(k / 256) * 56.0;
    default: return 0.0;
    }
}

int main() {
    try {
        Device device;
        auto stream = device.create_stream();
        const hipStream_t s = stream->handle();
        DeviceBuffer w = DeviceBuffer::allocate(600ull << 20, "bench_w");
        w.zero(*stream);
        std::vector<float> hx(64 * 8192, 0.01f);
        DeviceBuffer x = DeviceBuffer::allocate(hx.size() * 4, "bench_x");
        NINFER_HIP_CHECK(hipMemcpyAsync(x.data(), hx.data(), hx.size() * 4,
                                        hipMemcpyHostToDevice, s));
        DeviceBuffer out = DeviceBuffer::allocate(64 * 130000 * 4, "bench_out");
        out.zero(*stream);
        stream->synchronize();
        hipEvent_t e0{}, e1{};
        NINFER_HIP_CHECK(hipEventCreate(&e0));
        NINFER_HIP_CHECK(hipEventCreate(&e1));
        struct Case {
            const char* name;
            int type;
            int rows;
            int k;
            int tokens;
            int reps;
        };
        std::vector<Case> cases = {
            {"q8_0_dense_T1", 8, 12288, 2048, 1, 20},
            {"q8_0_dense_T37", 8, 12288, 2048, 37, 5},
            {"q8_0_dense_T64", 8, 12288, 2048, 64, 4},
            {"q8_0_small_T1", 8, 260, 8192, 1, 40},
            {"q8_0_small_T37", 8, 260, 8192, 37, 10},
            {"q8_0_small_T64", 8, 260, 8192, 64, 10},
            {"q4k_exp_T1", 12, 512, 2048, 1, 80},
            {"q4k_exp_T4", 12, 512, 2048, 4, 30},
            {"q4k_exp_T8", 12, 512, 2048, 8, 20},
            {"q4k_exp_T64", 12, 512, 2048, 64, 5},
            {"q5k_exp_T1", 13, 512, 2048, 1, 80},
            {"q5k_exp_T4", 13, 512, 2048, 4, 30},
            {"q6k_down_T1", 14, 2048, 512, 1, 80},
            {"q6k_down_T4", 14, 2048, 512, 4, 30},
            {"q4k_row1408_T1", 12, 1408, 2048, 1, 40},
            {"q4k_row1408_T37", 12, 1408, 2048, 37, 5},
            {"f32_hc_T37", 0, 260, 8192, 37, 10},
            {"q4k_dense_T37", 12, 10944, 2048, 37, 3},
            {"iq3_xxs_exp_T1", 18, 512, 2048, 1, 80},
            {"iq3_xxs_exp_T8", 18, 512, 2048, 8, 20},
            {"iq3_xxs_down_T1", 18, 2048, 512, 1, 80},
            // Amortized variants: the 512-row cases above are small enough that
            // launch/setup cost is a large share of the 5 us timing. 8192 rows keeps
            // the same weight format and k while making the kernel cost dominant.
            {"q4k_exp_T1_big", 12, 8192, 2048, 1, 40},
            {"iq3_xxs_exp_T1_big", 18, 8192, 2048, 1, 40},
            {"iq3_xxs_exp_T8_big", 18, 8192, 2048, 8, 10},
            {"iq3_xxs_down_T1_big", 18, 8192, 512, 1, 40},
        };
        std::printf("device=%s cu=%d\n", device.facts().name.c_str(), device.facts().compute_units);
        for (const Case& c : cases) {
            const std::uint64_t rb = std::uint64_t(row_bytes_of(c.type, c.k));
            const std::uint64_t bytes = rb * c.rows;
            if (bytes > w.bytes()) {
                std::printf("skip %s bytes=%llu\n", c.name, (unsigned long long)bytes);
                continue;
            }
            for (int i = 0; i < 3; ++i)
                ops::ggml::matmul_f32(type_id(c.type), w.data(), c.rows, c.k, x.as<float>(),
                                      c.tokens, c.rows, out.as<float>(), s, nullptr);
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            NINFER_HIP_CHECK(hipEventRecord(e0, s));
            for (int i = 0; i < c.reps; ++i)
                ops::ggml::matmul_f32(type_id(c.type), w.data(), c.rows, c.k, x.as<float>(),
                                      c.tokens, c.rows, out.as<float>(), s, nullptr);
            NINFER_HIP_CHECK(hipEventRecord(e1, s));
            NINFER_HIP_CHECK(hipEventSynchronize(e1));
            float ms = 0.0f;
            NINFER_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
            const double us = ms * 1000.0 / c.reps;
            const double gbps = double(bytes) / (us * 1e3);
            const double tflops = 2.0 * c.rows * c.k * c.tokens / (us * 1e6);
            std::printf("%-18s type=%2d rows=%5d k=%4d T=%2d us=%9.2f weight_MB=%7.2f GB/s=%7.1f TFLOP/s=%6.3f\n",
                        c.name, c.type, c.rows, c.k, c.tokens, us, bytes / 1e6, gbps, tflops);
            std::fflush(stdout);
        }
        (void)hipEventDestroy(e0);
        (void)hipEventDestroy(e1);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
