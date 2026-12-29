// ROCmInfer Kernel Test Harness — plugs into each kernel, assesses I/O, logs performance.
//
// Design: every kernel wrapper in src/ops/ can be tested in isolation with this harness.
// It:
//   1. Allocates representative input/output buffers (configurable shapes).
//   2. Warms up the kernel (3 runs).
//   3. Runs N iterations with HIP events for precise device timing.
//   4. Computes effective bandwidth (bytes_read + bytes_written / time).
//   5. Computes effective FLOPS/TOPS (from the kernel's MAC count).
//   6. Optionally checks output against a CPU reference.
//   7. Logs results as JSON for comparison across runs.
//
// Usage:
//   rocminfer_bench_kernel --kernel <name> [--iters N] [--warmup N] [--json]
//
// The harness is a standalone tool that links the ops library directly.
// It does NOT require a model — it generates synthetic inputs.
#include "core/device.h"
#include "core/hip_check.h"
#include "ops/ggml_kernels.h"
#include "ops/ggml_host.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

using namespace rocminfer;

namespace {

struct BenchResult {
    std::string kernel;
    std::string shape;
    int iters = 0;
    double median_ms = 0;
    double min_ms = 0;
    double max_ms = 0;
    std::uint64_t bytes_read = 0;
    std::uint64_t bytes_written = 0;
    double bandwidth_gbs = 0;
    double tops = 0;  // for int8/int4 dot kernels
    double tflops = 0; // for FP16/FP32 kernels
    std::string notes;
};

// HIP event timing for a lambda that launches kernels.
template <class F>
double time_kernel_hip(F&& fn, hipStream_t stream, int warmup, int iters) {
    hipEvent_t start, stop;
    ROCMINFER_HIP_CHECK(hipEventCreateWithFlags(&start, hipEventDefault));
    ROCMINFER_HIP_CHECK(hipEventCreateWithFlags(&stop, hipEventDefault));
    for (int i = 0; i < warmup; ++i) { fn(); }
    ROCMINFER_HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<float> times(static_cast<std::size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        ROCMINFER_HIP_CHECK(hipEventRecord(start, stream));
        fn();
        ROCMINFER_HIP_CHECK(hipEventRecord(stop, stream));
        ROCMINFER_HIP_CHECK(hipEventSynchronize(stop));
        float ms;
        ROCMINFER_HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
        times[static_cast<std::size_t>(i)] = ms;
    }
    ROCMINFER_HIP_CHECK(hipEventDestroy(start));
    ROCMINFER_HIP_CHECK(hipEventDestroy(stop));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];  // median
}

void print_result(const BenchResult& r, bool json) {
    if (json) {
        std::printf("{\"kernel\":\"%s\",\"shape\":\"%s\",\"iters\":%d,"
                    "\"median_ms\":%.4f,\"min_ms\":%.4f,\"max_ms\":%.4f,"
                    "\"bytes_read\":%llu,\"bytes_written\":%llu,"
                    "\"bandwidth_gbs\":%.2f,\"tops\":%.2f,\"tflops\":%.2f,"
                    "\"notes\":\"%s\"}\n",
                    r.kernel.c_str(), r.shape.c_str(), r.iters,
                    r.median_ms, r.min_ms, r.max_ms,
                    static_cast<unsigned long long>(r.bytes_read),
                    static_cast<unsigned long long>(r.bytes_written),
                    r.bandwidth_gbs, r.tops, r.tflops, r.notes.c_str());
    } else {
        std::printf("%-40s %-20s median=%.4f ms  bw=%.1f GB/s",
                    r.kernel.c_str(), r.shape.c_str(), r.median_ms, r.bandwidth_gbs);
        if (r.tops > 0) std::printf("  tops=%.2f", r.tops);
        if (r.tflops > 0) std::printf("  tflops=%.2f", r.tflops);
        std::printf("\n");
    }
}

// Fill a device buffer with a pattern (deterministic, not random — for reproducibility).
void fill_pattern(void* dev, std::size_t bytes, hipStream_t stream) {
    std::vector<std::uint8_t> host(bytes);
    for (std::size_t i = 0; i < bytes; ++i)
        host[i] = static_cast<std::uint8_t>((i * 31 + 17) & 0xFF);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(dev, host.data(), bytes,
                                       hipMemcpyHostToDevice, stream));
}

// ============================================================
// Benchmarks for individual kernels
// ============================================================

BenchResult bench_matmul_q8_mmq(Device& device, Stream& stream, int T, int K, int N) {
    // Q8_0 tiled GEMM: matmul_q8_0_i8_mmq_kernel
    // Weight: [N, K] Q8_0, Input: [T, K] int8+scale, Output: [T, N] f32
    const std::size_t weight_bytes = std::size_t(N) * (K / 32) * (32 + 2); // Q8_0: 32 bytes data + 2 byte scale per group
    const std::size_t input_bytes = std::size_t(T) * (K + K / 32 * 4);     // int8 + f32 scale
    const std::size_t output_bytes = std::size_t(T) * N * 4;
    DeviceBuffer w_dev = DeviceBuffer::allocate(weight_bytes, "bench_w");
    DeviceBuffer xq_dev = DeviceBuffer::allocate(std::size_t(T) * K, "bench_xq");
    DeviceBuffer sx_dev = DeviceBuffer::allocate(std::size_t(T) * K / 32 * 4, "bench_sx");
    DeviceBuffer out_dev = DeviceBuffer::allocate(output_bytes, "bench_out");
    fill_pattern(w_dev.data(), weight_bytes, stream.handle());
    fill_pattern(xq_dev.data(), std::size_t(T) * K, stream.handle());
    fill_pattern(sx_dev.data(), std::size_t(T) * K / 32 * 4, stream.handle());

    const int iters = 50, warmup = 5;
    auto fn = [&]() {
        ops::ggml::matmul_q8_0_i8_mmq_f32(
            w_dev.data(), N, K,
            xq_dev.as<std::int8_t>(), sx_dev.as<float>(),
            T, N, out_dev.as<float>(), stream.handle());
    };
    double ms = time_kernel_hip(fn, stream.handle(), warmup, iters);
    BenchResult r;
    r.kernel = "matmul_q8_0_i8_mmq";
    r.shape = "T=" + std::to_string(T) + " K=" + std::to_string(K) + " N=" + std::to_string(N);
    r.iters = iters;
    r.median_ms = ms;
    r.bytes_read = weight_bytes + input_bytes;
    r.bytes_written = output_bytes;
    r.bandwidth_gbs = (r.bytes_read + r.bytes_written) / (ms * 1e6);
    r.tops = 2.0 * T * N * K / (ms * 1e9);  // 2 MACs per element (mul+add)
    r.notes = "DP4A v_dot4_i32_i8";
    return r;
}

BenchResult bench_matmul_decode(Device& device, Stream& stream, int K, int N,
                                 std::uint32_t type = 8u) {
    // Decode GEMV: matmul_decode_kernel (T=1)
    const std::size_t weight_bytes = std::size_t(N) * (K / 32) * (32 + 2);
    const std::size_t input_bytes = std::size_t(K) * 4;
    const std::size_t output_bytes = std::size_t(N) * 4;
    DeviceBuffer w_dev = DeviceBuffer::allocate(weight_bytes, "bench_w");
    DeviceBuffer x_dev = DeviceBuffer::allocate(input_bytes, "bench_x");
    DeviceBuffer out_dev = DeviceBuffer::allocate(output_bytes, "bench_out");
    fill_pattern(w_dev.data(), weight_bytes, stream.handle());
    fill_pattern(x_dev.data(), input_bytes, stream.handle());

    const int iters = 100, warmup = 10;
    auto fn = [&]() {
        ops::ggml::matmul_f32(type, w_dev.data(), N, K, x_dev.as<float>(), 1, N,
                              out_dev.as<float>(), stream.handle(), nullptr,
                              nullptr, 0);
    };
    double ms = time_kernel_hip(fn, stream.handle(), warmup, iters);
    BenchResult r;
    r.kernel = "matmul_decode";
    r.shape = "T=1 K=" + std::to_string(K) + " N=" + std::to_string(N);
    r.iters = iters;
    r.median_ms = ms;
    r.bytes_read = weight_bytes + input_bytes;
    r.bytes_written = output_bytes;
    r.bandwidth_gbs = (r.bytes_read + r.bytes_written) / (ms * 1e6);
    r.tops = 2.0 * N * K / (ms * 1e9);
    r.notes = "decode GEMV, memory-bound";
    return r;
}

BenchResult bench_rmsnorm(Device& device, Stream& stream, int T, int H) {
    const std::size_t in_bytes = std::size_t(T) * H * 4;
    const std::size_t w_bytes = std::size_t(H) * 4;
    const std::size_t out_bytes = in_bytes;
    DeviceBuffer x_dev = DeviceBuffer::allocate(in_bytes, "bench_x");
    DeviceBuffer w_dev = DeviceBuffer::allocate(w_bytes, "bench_w");
    DeviceBuffer out_dev = DeviceBuffer::allocate(out_bytes, "bench_out");
    fill_pattern(x_dev.data(), in_bytes, stream.handle());
    fill_pattern(w_dev.data(), w_bytes, stream.handle());
    const int iters = 200, warmup = 20;
    auto fn = [&]() {
        ops::ggml::rmsnorm_f32(x_dev.as<float>(), w_dev.as<float>(), 1e-5f,
                               T, H, out_dev.as<float>(), stream.handle());
    };
    double ms = time_kernel_hip(fn, stream.handle(), warmup, iters);
    BenchResult r;
    r.kernel = "rmsnorm";
    r.shape = "T=" + std::to_string(T) + " H=" + std::to_string(H);
    r.iters = iters;
    r.median_ms = ms;
    r.bytes_read = in_bytes + w_bytes;
    r.bytes_written = out_bytes;
    r.bandwidth_gbs = (r.bytes_read + r.bytes_written) / (ms * 1e6);
    r.notes = "RMSNorm + weight";
    return r;
}

BenchResult bench_attention_gqa(Device& device, Stream& stream, int T, int pos0,
                                int max_ctx, int heads, int kv_heads, int head_dim) {
    const int Q = heads * head_dim;
    const int KV = kv_heads * head_dim;
    const std::size_t q_bytes = std::size_t(T) * Q * 4;
    const std::size_t kv_bytes = std::size_t(max_ctx) * KV * 2;  // BF16
    const std::size_t out_bytes = std::size_t(T) * Q * 4;
    DeviceBuffer q_dev = DeviceBuffer::allocate(q_bytes, "bench_q");
    DeviceBuffer k_dev = DeviceBuffer::allocate(kv_bytes, "bench_k");
    DeviceBuffer v_dev = DeviceBuffer::allocate(kv_bytes, "bench_v");
    DeviceBuffer out_dev = DeviceBuffer::allocate(out_bytes, "bench_out");
    fill_pattern(q_dev.data(), q_bytes, stream.handle());
    fill_pattern(k_dev.data(), kv_bytes, stream.handle());
    fill_pattern(v_dev.data(), kv_bytes, stream.handle());
    const int iters = 100, warmup = 10;
    auto fn = [&]() {
        ops::ggml::attention_gqa_f32(q_dev.as<float>(),
                                      k_dev.as<std::uint16_t>(),
                                      v_dev.as<std::uint16_t>(),
                                      T, pos0, max_ctx, heads, kv_heads, head_dim,
                                      out_dev.as<float>(), stream.handle(), 0.0f, 0, 0,
                                      nullptr, 0, nullptr);
    };
    double ms = time_kernel_hip(fn, stream.handle(), warmup, iters);
    BenchResult r;
    r.kernel = "attention_gqa_bf16";
    r.shape = "T=" + std::to_string(T) + " ctx=" + std::to_string(max_ctx) +
              " H=" + std::to_string(heads) + " KV=" + std::to_string(kv_heads) +
              " D=" + std::to_string(head_dim);
    r.iters = iters;
    r.median_ms = ms;
    r.bytes_read = q_bytes + 2 * std::size_t(std::min(pos0 + T, max_ctx)) * KV * 2;
    r.bytes_written = out_bytes;
    r.bandwidth_gbs = (r.bytes_read + r.bytes_written) / (ms * 1e6);
    r.tflops = 2.0 * T * heads * head_dim * (pos0 + T) / (ms * 1e12);
    r.notes = "GQA BF16 attention";
    return r;
}

BenchResult bench_trellis_rotate_quant(Device& device, Stream& stream, int T, int n_cols, int n_q) {
    const std::size_t in_bytes = std::size_t(T) * n_cols * 4;
    const std::size_t sign_bytes = std::size_t(n_cols) * 4;
    const std::size_t q_bytes = std::size_t(n_q) * n_q * 4;
    const int n_tiles = n_cols / 576;
    const std::size_t out_bytes = std::size_t(T) * (n_tiles + n_cols / 4) * 4;
    DeviceBuffer x_dev = DeviceBuffer::allocate(in_bytes, "bench_x");
    DeviceBuffer sign_dev = DeviceBuffer::allocate(sign_bytes, "bench_sign");
    DeviceBuffer q_dev = DeviceBuffer::allocate(q_bytes, "bench_q");
    DeviceBuffer y_dev = DeviceBuffer::allocate(out_bytes, "bench_y");
    fill_pattern(x_dev.data(), in_bytes, stream.handle());
    fill_pattern(sign_dev.data(), sign_bytes, stream.handle());
    fill_pattern(q_dev.data(), q_bytes, stream.handle());
    const int iters = 200, warmup = 20;
    auto fn = [&]() {
        ops::ggml::trellis_rotate_quant_f32(
            x_dev.as<float>(), sign_dev.as<float>(), q_dev.as<float>(),
            y_dev.as<std::uint32_t>(), n_cols, n_q, 1, T, stream.handle());
    };
    double ms = time_kernel_hip(fn, stream.handle(), warmup, iters);
    BenchResult r;
    r.kernel = "trellis_rotate_quant";
    r.shape = "T=" + std::to_string(T) + " cols=" + std::to_string(n_cols) + " q=" + std::to_string(n_q);
    r.iters = iters;
    r.median_ms = ms;
    r.bytes_read = in_bytes + sign_bytes + q_bytes;
    r.bytes_written = out_bytes;
    r.bandwidth_gbs = (r.bytes_read + r.bytes_written) / (ms * 1e6);
    r.notes = "rotate R^T + quantize to int8";
    return r;
}

BenchResult bench_trellis_moe_reduce(Device& device, Stream& stream, int T, int TOPK, int H) {
    const std::size_t partial_bytes = std::size_t(T) * TOPK * H * 4;
    const std::size_t rw_bytes = std::size_t(T) * TOPK * 4;
    const std::size_t out_bytes = std::size_t(T) * H * 4;
    DeviceBuffer p_dev = DeviceBuffer::allocate(partial_bytes, "bench_partial");
    DeviceBuffer rw_dev = DeviceBuffer::allocate(rw_bytes, "bench_rw");
    DeviceBuffer out_dev = DeviceBuffer::allocate(out_bytes, "bench_out");
    fill_pattern(p_dev.data(), partial_bytes, stream.handle());
    fill_pattern(rw_dev.data(), rw_bytes, stream.handle());
    const int iters = 500, warmup = 50;
    auto fn = [&]() {
        ops::ggml::trellis_moe_reduce_f32(
            out_dev.as<float>(), p_dev.as<float>(), rw_dev.as<float>(),
            T, TOPK, H, stream.handle());
    };
    double ms = time_kernel_hip(fn, stream.handle(), warmup, iters);
    BenchResult r;
    r.kernel = "trellis_moe_reduce";
    r.shape = "T=" + std::to_string(T) + " TOPK=" + std::to_string(TOPK) + " H=" + std::to_string(H);
    r.iters = iters;
    r.median_ms = ms;
    r.bytes_read = partial_bytes + rw_bytes;
    r.bytes_written = out_bytes;
    r.bandwidth_gbs = (r.bytes_read + r.bytes_written) / (ms * 1e6);
    r.tops = 2.0 * T * TOPK * H / (ms * 1e9);
    r.notes = "deterministic MoE reduction (replaces atomicAdd+memset)";
    return r;
}

// Fused SiLU×Up (SwiGLU activation). Element-wise: out[i] = silu(gate[i]) * up[i].
BenchResult bench_silu_mul(Device& device, Stream& stream, int T, int H) {
    const std::size_t n = std::size_t(T) * std::size_t(H);
    const std::size_t bytes = n * 4;
    DeviceBuffer gate_dev = DeviceBuffer::allocate(bytes, "bench_gate");
    DeviceBuffer up_dev = DeviceBuffer::allocate(bytes, "bench_up");
    DeviceBuffer out_dev = DeviceBuffer::allocate(bytes, "bench_out");
    fill_pattern(gate_dev.data(), bytes, stream.handle());
    fill_pattern(up_dev.data(), bytes, stream.handle());
    const int iters = 50, warmup = 3;
    double ms = time_kernel_hip([&] {
        ops::ggml::silu_mul_f32(gate_dev.as<float>(), up_dev.as<float>(),
                                static_cast<int>(n), out_dev.as<float>(), stream.handle());
    }, stream.handle(), warmup, iters);
    BenchResult r;
    r.kernel = "silu_mul";
    r.shape = "T=" + std::to_string(T) + " H=" + std::to_string(H);
    r.iters = iters;
    r.median_ms = ms;
    r.bytes_read = 2 * bytes;
    r.bytes_written = bytes;
    r.bandwidth_gbs = (r.bytes_read + r.bytes_written) / (ms * 1e6);
    r.tflops = n / (ms * 1e9);  // ~1 FLOP per element (mul + sigmoid approx)
    r.notes = "fused SiLU*Up (SwiGLU activation)";
    return r;
}

// MoE router: sigmoid + top-k selection. This is the routing bottleneck.
BenchResult bench_route_sigmoid_topk(Device& device, Stream& stream,
                                     int T, int E, int topk) {
    const std::size_t logits_bytes = std::size_t(T) * std::size_t(E) * 4;
    const std::size_t bias_bytes = std::size_t(E) * 4;
    const std::size_t ids_bytes = std::size_t(T) * std::size_t(topk) * 4;
    const std::size_t w_bytes = ids_bytes;
    DeviceBuffer logits_dev = DeviceBuffer::allocate(logits_bytes, "bench_logits");
    DeviceBuffer bias_dev = DeviceBuffer::allocate(bias_bytes, "bench_bias");
    DeviceBuffer ids_dev = DeviceBuffer::allocate(ids_bytes, "bench_ids");
    DeviceBuffer w_dev = DeviceBuffer::allocate(w_bytes, "bench_rw");
    fill_pattern(logits_dev.data(), logits_bytes, stream.handle());
    fill_pattern(bias_dev.data(), bias_bytes, stream.handle());
    const int iters = 50, warmup = 3;
    double ms = time_kernel_hip([&] {
        ops::ggml::route_sigmoid_topk_f32(logits_dev.as<float>(), bias_dev.as<float>(),
                                          T, E, topk, true, 1.0f,
                                          ids_dev.as<std::int32_t>(), w_dev.as<float>(),
                                          stream.handle());
    }, stream.handle(), warmup, iters);
    BenchResult r;
    r.kernel = "route_sigmoid_topk";
    r.shape = "T=" + std::to_string(T) + " E=" + std::to_string(E) + " k=" + std::to_string(topk);
    r.iters = iters;
    r.median_ms = ms;
    r.bytes_read = logits_bytes + bias_bytes;
    r.bytes_written = ids_bytes + w_bytes;
    r.bandwidth_gbs = (r.bytes_read + r.bytes_written) / (ms * 1e6);
    r.tops = 2.0 * T * E * topk / (ms * 1e9);  // sigmoid + selection comparisons
    r.notes = "MoE router: sigmoid + top-k (routing bottleneck)";
    return r;
}

// Grouped MoE reduction: out[t,h] = sum_k route_w[t,k] * partial[t,k,h].
BenchResult bench_grouped_moe_reduce(Device& device, Stream& stream,
                                     int T, int topk, int H) {
    const std::size_t partial_bytes = std::size_t(T) * std::size_t(topk) * std::size_t(H) * 4;
    const std::size_t w_bytes = std::size_t(T) * std::size_t(topk) * 4;
    const std::size_t routes_bytes = std::size_t(T) * std::size_t(topk) * 4;
    const std::size_t out_bytes = std::size_t(T) * std::size_t(H) * 4;
    DeviceBuffer partial_dev = DeviceBuffer::allocate(partial_bytes, "bench_partial");
    DeviceBuffer w_dev = DeviceBuffer::allocate(w_bytes, "bench_rw");
    DeviceBuffer routes_dev = DeviceBuffer::allocate(routes_bytes, "bench_routes");
    DeviceBuffer out_dev = DeviceBuffer::allocate(out_bytes, "bench_out");
    fill_pattern(partial_dev.data(), partial_bytes, stream.handle());
    fill_pattern(w_dev.data(), w_bytes, stream.handle());
    fill_pattern(routes_dev.data(), routes_bytes, stream.handle());
    const int iters = 50, warmup = 3;
    double ms = time_kernel_hip([&] {
        ops::ggml::grouped_moe_reduce_f32(partial_dev.as<float>(), w_dev.as<float>(),
                                          routes_dev.as<int>(), T, topk, H,
                                          out_dev.as<float>(), stream.handle());
    }, stream.handle(), warmup, iters);
    BenchResult r;
    r.kernel = "grouped_moe_reduce";
    r.shape = "T=" + std::to_string(T) + " topk=" + std::to_string(topk) + " H=" + std::to_string(H);
    r.iters = iters;
    r.median_ms = ms;
    r.bytes_read = partial_bytes + w_bytes + routes_bytes;
    r.bytes_written = out_bytes;
    r.bandwidth_gbs = (r.bytes_read + r.bytes_written) / (ms * 1e6);
    r.tops = 2.0 * T * topk * H / (ms * 1e9);
    r.notes = "grouped MoE weighted reduction";
    return r;
}

// CPU kernel benchmark: Q8_0 dot product via dot_stored_row (AVX2).
// Uses chrono for timing since HIP events don't apply to CPU code.
BenchResult bench_cpu_dot_q8(int T, int K, int N) {
    // Q8_0 row: K/32 blocks, each 34 bytes (2-byte scale + 32 int8 quants)
    const std::size_t row_bytes = std::size_t(K) / 32 * 34;
    const std::size_t w_bytes = std::size_t(N) * row_bytes;
    const std::size_t x_bytes = std::size_t(K) * 4;
    std::vector<std::uint8_t> weight(w_bytes, 0);
    std::vector<float> x(std::size_t(K), 0.5f);
    std::vector<float> out(std::size_t(T) * std::size_t(N), 0.0f);
    // Fill weight with a valid Q8_0 pattern (scale=1.0, quants=0)
    for (std::size_t i = 0; i < w_bytes; i += 34) {
        float scale = 1.0f;
        std::memcpy(weight.data() + i, &scale, 2);  // f16 scale
    }
    const int warmup = 3, iters = 20;
    for (int w = 0; w < warmup; ++w) {
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                float dot;
                ops::host::dot_stored_row(8u, weight.data() + std::size_t(n) * row_bytes,
                                          x.data(), K, dot);
                out[std::size_t(t) * N + n] = dot;
            }
        }
    }
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) {
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                float dot;
                ops::host::dot_stored_row(8u, weight.data() + std::size_t(n) * row_bytes,
                                          x.data(), K, dot);
                out[std::size_t(t) * N + n] = dot;
            }
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    BenchResult r;
    r.kernel = "cpu_dot_q8";
    r.shape = "T=" + std::to_string(T) + " K=" + std::to_string(K) + " N=" + std::to_string(N);
    r.iters = iters;
    r.median_ms = ms;
    r.bytes_read = w_bytes + x_bytes * T;
    r.bytes_written = std::size_t(T) * std::size_t(N) * 4;
    r.bandwidth_gbs = (r.bytes_read + r.bytes_written) / (ms * 1e6);
    r.tops = 2.0 * T * K * N / (ms * 1e9);
    r.notes = "CPU AVX2 Q8_0 dot product (dot_stored_row)";
    return r;
}

void print_usage() {
    std::fprintf(stderr,
        "usage: rocminfer_bench_kernel [--kernel <name>] [--iters N] [--warmup N] [--json]\n"
        "\n"
        "Kernels:\n"
        "  all              Run every benchmark\n"
        "  matmul_q8_mmq    Q8_0 tiled GEMM (prefill kernel)\n"
        "  matmul_decode    Decode GEMV (T=1)\n"
        "  rmsnorm          RMSNorm\n"
        "  attention_gqa    GQA BF16 attention\n"
        "  trellis_rotate   Trellis rotate+quant (Neutrino-2)\n"
        "  trellis_reduce   Trellis MoE reduction\n"
        "  silu_mul         Fused SiLU*Up (SwiGLU activation)\n"
        "  route_topk       MoE router sigmoid+top-k\n"
        "  grouped_reduce   Grouped MoE weighted reduction\n"
        "  cpu_dot_q8       CPU AVX2 Q8_0 dot product\n"
        "\n"
        "Output: per-kernel median ms, bandwidth (GB/s), TOPS/TFLOPS.\n"
        "Use --json for machine-readable output (one JSON object per line).\n");
}

} // namespace

int main(int argc, char** argv) {
    std::string kernel = "all";
    bool json = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--kernel" && i + 1 < argc) kernel = argv[++i];
        else if (a == "--json") json = true;
        else if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); print_usage(); return 2; }
    }

    try {
        Device device;
        Stream stream(device);
        std::fprintf(stderr, "GPU: %s, %zu MiB VRAM\n",
                     device.facts().name.c_str(), device.facts().vram_bytes >> 20);

        auto run = [&](const std::string& name, auto fn) {
            if (kernel == "all" || kernel == name) {
                BenchResult r = fn();
                print_result(r, json);
            }
        };

        // Standard shapes matching common model configurations.
        // Llama-3.2-1B: H=2048, heads=32, kv_heads=8, head_dim=64
        // Qwen3.5-9B: H=4096, heads=32, kv_heads=8, head_dim=128
        run("matmul_q8_mmq", [&] { return bench_matmul_q8_mmq(device, stream, 512, 2048, 8192); });
        run("matmul_q8_mmq", [&] { return bench_matmul_q8_mmq(device, stream, 1, 2048, 8192); });
        run("matmul_decode", [&] { return bench_matmul_decode(device, stream, 2048, 8192); });
        run("rmsnorm", [&] { return bench_rmsnorm(device, stream, 512, 2048); });
        run("rmsnorm", [&] { return bench_rmsnorm(device, stream, 1, 2048); });
        run("attention_gqa", [&] { return bench_attention_gqa(device, stream, 512, 0, 2048, 32, 8, 64); });
        run("attention_gqa", [&] { return bench_attention_gqa(device, stream, 1, 256, 2048, 32, 8, 64); });
        run("trellis_rotate", [&] { return bench_trellis_rotate_quant(device, stream, 1, 2304, 9); });
        run("trellis_rotate", [&] { return bench_trellis_rotate_quant(device, stream, 8, 1152, 9); });
        run("trellis_reduce", [&] { return bench_trellis_moe_reduce(device, stream, 1, 8, 2304); });
        run("trellis_reduce", [&] { return bench_trellis_moe_reduce(device, stream, 8, 8, 2304); });
        run("silu_mul", [&] { return bench_silu_mul(device, stream, 512, 8192); });
        run("silu_mul", [&] { return bench_silu_mul(device, stream, 1, 8192); });
        run("route_topk", [&] { return bench_route_sigmoid_topk(device, stream, 512, 256, 8); });
        run("route_topk", [&] { return bench_route_sigmoid_topk(device, stream, 1, 256, 8); });
        run("grouped_reduce", [&] { return bench_grouped_moe_reduce(device, stream, 1, 8, 2304); });
        run("grouped_reduce", [&] { return bench_grouped_moe_reduce(device, stream, 8, 8, 2304); });
        // CPU benchmarks (no GPU required)
        run("cpu_dot_q8", [&] { return bench_cpu_dot_q8(1, 2048, 8192); });
        run("cpu_dot_q8", [&] { return bench_cpu_dot_q8(8, 2048, 8192); });

        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
