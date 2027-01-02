// ROCmInfer Performance Chase Harness
// =============================================================================
// A standalone tool for systematically chasing performance optimizations.
// It goes beyond the basic bench_kernel harness by:
//
//   1. ROOFLINE:   Computes each kernel's achieved bandwidth / TOPS and compares
//                  it against the device's theoretical peak (from DeviceFacts).
//                  Reports "fraction of peak" so the agent knows where headroom is.
//
//   2. SWEEP:      Sweeps a parameter (K, N, T, or context) across a range to
//                  find scaling cliffs — where performance drops or plateaus.
//
//   3. A/B:        Runs two configurations back-to-back (env var toggle) and
//                  reports the delta, so the agent can measure an optimization's
//                  impact in a single invocation with the same warm cache.
//
//   4. ROOFTOP:    Prints the device's theoretical limits (bandwidth, int8 TOPS,
//                  FP16 TFLOPS) derived from clock × CUs × bus width, as the
//                  denominator for all "fraction of peak" numbers.
//
//   5. KERNEL SCAN: Lists every benchmarkable kernel with its current peak
//                  achieved metrics, sorted by "distance from roofline" so the
//                  agent knows which kernel to optimize next.
//
// Usage:
//   rocminfer_perf_chase roofline                  — print device theoretical limits
//   rocminfer_perf_chase kernel <name> [...]       — bench one kernel (like bench_kernel)
//   rocminfer_perf_chase sweep <kernel> <dim> <lo> <hi> <step>
//                                                  — sweep K/N/T/context
//   rocminfer_perf_chase ab <env> <name> [...]     — A/B compare env=0 vs env=1
//   rocminfer_perf_chase scan [--json]             — run all kernels, rank by roofline gap
//   rocminfer_perf_chase all [--json]              — alias for scan
//
// All output is also available as --json (one JSON object per line).
//
// The harness links the ops + core libraries directly. It generates synthetic
// inputs — no model file required.
#include "core/device.h"
#include "core/hip_check.h"
#include "ops/ggml_kernels.h"
#include "ops/ggml_host.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

using namespace rocminfer;

namespace {

// =========================================================================
// Device roofline model
// =========================================================================

struct RooflineModel {
    // Theoretical peaks derived from hardware constants.
    double peak_bw_gbs = 0;       // VRAM bandwidth (GB/s)
    double peak_int8_tops = 0;    // INT8 dot4 TOPS
    double peak_fp16_tflops = 0;  // FP16 TFLOPS
    double peak_fp32_tflops = 0;  // FP32 TFLOPS
    int compute_units = 0;
    int warp_size = 32;
    long long clock_khz = 0;
    long long mem_clock_khz = 0;
    int bus_width_bits = 0;
    int l2_bytes = 0;
    int shared_per_block = 0;
    std::string name;
    std::string gfx;
};

[[nodiscard]] RooflineModel compute_roofline(const DeviceFacts& f) {
    RooflineModel r;
    r.name = f.name;
    r.gfx = f.gfx;
    r.compute_units = f.compute_units;
    r.warp_size = f.warp_size;
    r.clock_khz = f.clock_khz;
    r.mem_clock_khz = f.mem_clock_khz;
    r.bus_width_bits = f.bus_width_bits;
    r.l2_bytes = f.l2_bytes;
    r.shared_per_block = f.shared_block_bytes;

    // Every number here is derived from the device capabilities reported by HIP.
    // HIP's multiProcessorCount on gfx1031 is the WGP count (20 for RX 6700 XT);
    // each WGP contains 2 CUs, each CU has 64 lanes (2 SIMD32, wave32).
    // Measured on this card with a hand-written microbenchmark:
    //   sdot4    40.09 TOPS   (80.8% of the 49.64 theoretical)
    //   sdot8    81.63 TOPS   (82.2% of the 99.28 theoretical)
    //   fma      12.03 TFLOPS (96.9% of the 12.41 theoretical)
    //   D2D copy 302.6 GB/s read+write (peak 384 GB/s from bus width)
    const double cus = static_cast<double>(f.compute_units) * 2.0;

    // Peak memory bandwidth: GDDR6 data rate x bus width. HIP reports the
    // memory clock in kHz as the command clock (1 GHz on this card); GDDR6
    // transfers 16 bits per pin at that clock (8n prefetch, WCK = 2x CK),
    // which yields 16 Gbps/pin -> 384 GB/s on a 192-bit bus.
    if (f.mem_clock_khz > 0 && f.bus_width_bits > 0) {
        const double hz = static_cast<double>(f.mem_clock_khz) * 1000.0 * 16.0;
        const double bus_bytes = static_cast<double>(f.bus_width_bits) / 8.0;
        r.peak_bw_gbs = hz * bus_bytes / 1e9;
    }

    // Peak compute from 64 lanes/CU:
    //   FP32 FMA  : 1 FMA = 2 FLOPs per lane per clock
    //   FP16 HFMA2: 2 FMA = 4 FLOPs per lane per clock
    //   INT8 dot4 : 4 MACs = 8 ops per lane per clock
    if (cus > 0.0 && f.clock_khz > 0) {
        const double lanes_clk = cus * 64.0 * (static_cast<double>(f.clock_khz) / 1e6);
        r.peak_fp32_tflops = lanes_clk * 2.0 / 1e3;
        r.peak_fp16_tflops = lanes_clk * 4.0 / 1e3;
        r.peak_int8_tops = lanes_clk * 8.0 / 1e3;
    }
    return r;
}

void print_roofline(const RooflineModel& r, bool json) {
    if (json) {
        std::printf("{\"type\":\"roofline\",\"gpu\":\"%s\",\"gfx\":\"%s\","
                    "\"cus\":%d,\"warp\":%d,\"clock_mhz\":%.0f,\"mem_clock_mhz\":%.0f,"
                    "\"bus_bits\":%d,\"l2_kib\":%d,\"shared_block\":%d,"
                    "\"peak_bw_gbs\":%.1f,\"peak_int8_tops\":%.1f,"
                    "\"peak_fp16_tflops\":%.2f,\"peak_fp32_tflops\":%.2f}\n",
                    r.name.c_str(), r.gfx.c_str(),
                    r.compute_units, r.warp_size,
                    static_cast<double>(r.clock_khz) / 1000.0,
                    static_cast<double>(r.mem_clock_khz) / 1000.0,
                    r.bus_width_bits, r.l2_bytes / 1024, r.shared_per_block,
                    r.peak_bw_gbs, r.peak_int8_tops,
                    r.peak_fp16_tflops, r.peak_fp32_tflops);
    } else {
        std::printf("=== Device Roofline: %s (%s) ===\n", r.name.c_str(), r.gfx.c_str());
        std::printf("  CUs / WGs       : %d CUs (%d WGP reported, warp %d)\n", r.compute_units * 2, r.compute_units, r.warp_size);
        std::printf("  Core clock      : %.0f MHz\n", static_cast<double>(r.clock_khz) / 1000.0);
        std::printf("  Mem clock       : %.0f MHz (effective)\n", static_cast<double>(r.mem_clock_khz) / 1000.0);
        std::printf("  Bus width       : %d bit\n", r.bus_width_bits);
        std::printf("  L2 cache        : %d KiB\n", r.l2_bytes / 1024);
        std::printf("  Shared / block  : %d B\n", r.shared_per_block);
        std::printf("  ---\n");
        std::printf("  Peak bandwidth  : %.1f GB/s\n", r.peak_bw_gbs);
        std::printf("  Peak INT8 TOPS  : %.1f  (dot4 dual-issue est.)\n", r.peak_int8_tops);
        std::printf("  Peak FP16 TFLOPS: %.2f  (dual-issue est.)\n", r.peak_fp16_tflops);
        std::printf("  Peak FP32 TFLOPS: %.2f\n", r.peak_fp32_tflops);
    }
}

// =========================================================================
// Benchmark result + timing
// =========================================================================

struct PerfResult {
    std::string kernel;
    std::string shape;
    std::string dim_swept;   // "K"/"N"/"T"/"ctx" when sweeping, else ""
    int swept_value = 0;
    int iters = 0;
    double median_ms = 0;
    double min_ms = 0;
    double max_ms = 0;
    std::uint64_t bytes_read = 0;
    std::uint64_t bytes_written = 0;
    double bandwidth_gbs = 0;
    double tops = 0;
    double tflops = 0;
    double bw_fraction = 0;   // achieved / peak_bw
    double tops_fraction = 0; // achieved / peak_int8_tops
    double tflops_fraction = 0; // achieved / peak_fp16_tflops
    std::string notes;
};

template <class F>
std::vector<float> time_kernel_collect(F&& fn, hipStream_t stream, int warmup, int iters) {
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
    return times;
}

void fill_pattern(void* dev, std::size_t bytes, hipStream_t stream) {
    std::vector<std::uint8_t> host(bytes);
    for (std::size_t i = 0; i < bytes; ++i)
        host[i] = static_cast<std::uint8_t>((i * 31 + 17) & 0xFF);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(dev, host.data(), bytes,
                                       hipMemcpyHostToDevice, stream));
}

void fill_q8_pattern(void* dev, std::size_t bytes, hipStream_t stream) {
    // Fill with a valid Q8_0 layout: every 34-byte block has f16 scale=1.0
    // (0x3C00) followed by 32 int8 values.
    std::vector<std::uint8_t> host(bytes, 0);
    for (std::size_t i = 0; i + 34 <= bytes; i += 34) {
        host[i] = 0x00; host[i + 1] = 0x3C; // f16 1.0 little-endian
        for (int j = 0; j < 32; ++j) host[i + 2 + j] = static_cast<std::uint8_t>(j);
    }
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(dev, host.data(), bytes,
                                       hipMemcpyHostToDevice, stream));
}

// Fill a bf16 KV buffer. We reuse the raw byte pattern (same as bench_kernel.cpp):
// the attention kernel reads these as bf16, and since we are measuring timing
// rather than correctness, a deterministic byte pattern is sufficient. A proper
// f16 conversion is avoided to keep this harness dependency-free.
void fill_f16_pattern(void* dev, std::size_t bytes, hipStream_t stream) {
    fill_pattern(dev, bytes, stream);
}

void finalize_perf(PerfResult& r, const std::vector<float>& times, const RooflineModel& roof) {
    // `times` may be empty when the caller already populated median_ms and only
    // wants the roofline fractions recomputed (attach() and cmd_sweep()).
    if (!times.empty()) {
        r.iters = static_cast<int>(times.size());
        r.median_ms = times[times.size() / 2];
        r.min_ms = times[0];
        r.max_ms = times.back();
        r.bandwidth_gbs = (r.bytes_read + r.bytes_written) / (r.median_ms * 1e6);
    }
    if (roof.peak_bw_gbs > 0)
        r.bw_fraction = r.bandwidth_gbs / roof.peak_bw_gbs;
    if (r.tops > 0 && roof.peak_int8_tops > 0)
        r.tops_fraction = r.tops / roof.peak_int8_tops;
    if (r.tflops > 0 && roof.peak_fp16_tflops > 0)
        r.tflops_fraction = r.tflops / roof.peak_fp16_tflops;
}

void print_perf(const PerfResult& r, bool json) {
    if (json) {
        std::printf("{\"kernel\":\"%s\",\"shape\":\"%s\",\"dim\":\"%s\",\"val\":%d,"
                    "\"iters\":%d,\"median_ms\":%.4f,\"min_ms\":%.4f,\"max_ms\":%.4f,"
                    "\"bytes_read\":%llu,\"bytes_written\":%llu,\"bw_gbs\":%.1f,"
                    "\"tops\":%.2f,\"tflops\":%.2f,\"bw_frac\":%.3f,\"tops_frac\":%.3f,"
                    "\"tflops_frac\":%.3f,\"notes\":\"%s\"}\n",
                    r.kernel.c_str(), r.shape.c_str(), r.dim_swept.c_str(), r.swept_value,
                    r.iters, r.median_ms, r.min_ms, r.max_ms,
                    static_cast<unsigned long long>(r.bytes_read),
                    static_cast<unsigned long long>(r.bytes_written),
                    r.bandwidth_gbs, r.tops, r.tflops,
                    r.bw_fraction, r.tops_fraction, r.tflops_fraction,
                    r.notes.c_str());
    } else {
        std::printf("%-28s %-22s ", r.kernel.c_str(), r.shape.c_str());
        if (!r.dim_swept.empty())
            std::printf("%s=%-6d ", r.dim_swept.c_str(), r.swept_value);
        std::printf("med=%.4fms bw=%.1fGB/s", r.median_ms, r.bandwidth_gbs);
        if (r.bw_fraction > 0)
            std::printf(" (%.0f%% peak)", r.bw_fraction * 100.0);
        if (r.tops > 0) {
            std::printf(" tops=%.1f", r.tops);
            if (r.tops_fraction > 0)
                std::printf(" (%.0f%% peak)", r.tops_fraction * 100.0);
        }
        if (r.tflops > 0) {
            std::printf(" tflops=%.2f", r.tflops);
            if (r.tflops_fraction > 0)
                std::printf(" (%.0f%% peak)", r.tflops_fraction * 100.0);
        }
        std::printf("\n");
    }
}

// =========================================================================
// Kernel benchmark functions.
// Each returns a PerfResult populated with bytes + FLOPS metadata.
// Parameters are passed as a struct so sweeps can override one dimension.
// =========================================================================

struct MatmulParams {
    int T = 1;
    int K = 2048;
    int N = 8192;
    std::uint32_t type = 8u; // Q8_0
};

PerfResult bench_matmul_q8(Device& device, Stream& stream, const MatmulParams& p) {
    const int T = p.T, K = p.K, N = p.N;
    const std::size_t weight_bytes = std::size_t(N) * (K / 32) * (32 + 2);
    const std::size_t xq_bytes = std::size_t(T) * K;
    const std::size_t sx_bytes = std::size_t(T) * (K / 32) * 4;
    const std::size_t out_bytes = std::size_t(T) * N * 4;
    DeviceBuffer w = DeviceBuffer::allocate(weight_bytes, "w");
    DeviceBuffer xq = DeviceBuffer::allocate(xq_bytes, "xq");
    DeviceBuffer sx = DeviceBuffer::allocate(sx_bytes, "sx");
    DeviceBuffer out = DeviceBuffer::allocate(out_bytes, "out");
    fill_q8_pattern(w.data(), weight_bytes, stream.handle());
    fill_pattern(xq.data(), xq_bytes, stream.handle());
    fill_pattern(sx.data(), sx_bytes, stream.handle());
    const int warmup = 5, iters = 50;
    auto times = time_kernel_collect([&] {
        ops::ggml::matmul_q8_0_i8_f32(
            w.data(), N, K, xq.as<std::int8_t>(), sx.as<float>(),
            T, N, out.as<float>(), stream.handle());
    }, stream.handle(), warmup, iters);
    PerfResult r;
    r.kernel = "matmul_q8_0";
    r.shape = "T=" + std::to_string(T) + " K=" + std::to_string(K) + " N=" + std::to_string(N);
    r.bytes_read = weight_bytes + xq_bytes + sx_bytes;
    r.bytes_written = out_bytes;
    r.notes = "Q8_0 tiled GEMM (prefill)";
    finalize_perf(r, times, {});
    r.tops = 2.0 * T * N * K / (r.median_ms * 1e9);
    return r;
}

PerfResult bench_matmul_decode(Device& device, Stream& stream, const MatmulParams& p) {
    const int K = p.K, N = p.N;
    const std::size_t weight_bytes = std::size_t(N) * (K / 32) * (32 + 2);
    const std::size_t x_bytes = std::size_t(K) * 4;
    const std::size_t out_bytes = std::size_t(N) * 4;
    DeviceBuffer w = DeviceBuffer::allocate(weight_bytes, "w");
    DeviceBuffer x = DeviceBuffer::allocate(x_bytes, "x");
    DeviceBuffer out = DeviceBuffer::allocate(out_bytes, "out");
    fill_q8_pattern(w.data(), weight_bytes, stream.handle());
    fill_pattern(x.data(), x_bytes, stream.handle());
    const int warmup = 10, iters = 100;
    auto times = time_kernel_collect([&] {
        ops::ggml::matmul_f32(p.type, w.data(), N, K, x.as<float>(), 1, N,
                              out.as<float>(), stream.handle(), nullptr,
                              nullptr, 0);
    }, stream.handle(), warmup, iters);
    PerfResult r;
    r.kernel = "matmul_decode";
    r.shape = "K=" + std::to_string(K) + " N=" + std::to_string(N);
    r.bytes_read = weight_bytes + x_bytes;
    r.bytes_written = out_bytes;
    r.notes = "decode GEMV (T=1)";
    finalize_perf(r, times, {});
    r.tops = 2.0 * N * K / (r.median_ms * 1e9);
    return r;
}

struct AttnParams {
    int T = 1;
    int pos0 = 256;
    int max_ctx = 2048;
    int heads = 32;
    int kv_heads = 8;
    int head_dim = 64;
};

PerfResult bench_attention(Device& device, Stream& stream, const AttnParams& p) {
    const int Q = p.heads * p.head_dim;
    const int KV = p.kv_heads * p.head_dim;
    const std::size_t q_bytes = std::size_t(p.T) * Q * 4;
    const std::size_t kv_bytes = std::size_t(p.max_ctx) * KV * 2; // bf16
    const std::size_t out_bytes = std::size_t(p.T) * Q * 4;
    DeviceBuffer q = DeviceBuffer::allocate(q_bytes, "q");
    DeviceBuffer k = DeviceBuffer::allocate(kv_bytes, "k");
    DeviceBuffer v = DeviceBuffer::allocate(kv_bytes, "v");
    DeviceBuffer out = DeviceBuffer::allocate(out_bytes, "out");
    fill_pattern(q.data(), q_bytes, stream.handle());
    fill_f16_pattern(k.data(), kv_bytes, stream.handle());
    fill_f16_pattern(v.data(), kv_bytes, stream.handle());
    const int warmup = 10, iters = 100;
    auto times = time_kernel_collect([&] {
        ops::ggml::attention_gqa_f32(q.as<float>(), k.as<std::uint16_t>(),
                                      v.as<std::uint16_t>(),
                                      p.T, p.pos0, p.max_ctx, p.heads, p.kv_heads,
                                      p.head_dim, out.as<float>(), stream.handle(),
                                      0.0f, 0, 0, nullptr, 0, nullptr);
    }, stream.handle(), warmup, iters);
    PerfResult r;
    r.kernel = "attention_gqa";
    r.shape = "T=" + std::to_string(p.T) + " ctx=" + std::to_string(p.max_ctx) +
              " H=" + std::to_string(p.heads) + " D=" + std::to_string(p.head_dim);
    r.bytes_read = q_bytes + 2 * std::size_t(std::min(p.pos0 + p.T, p.max_ctx)) * KV * 2;
    r.bytes_written = out_bytes;
    r.notes = "GQA attention (BF16 KV)";
    finalize_perf(r, times, {});
    r.tflops = 2.0 * p.T * p.heads * p.head_dim * (p.pos0 + p.T) / (r.median_ms * 1e12);
    return r;
}

PerfResult bench_rmsnorm(Device& device, Stream& stream, int T, int H) {
    const std::size_t in_bytes = std::size_t(T) * H * 4;
    const std::size_t w_bytes = std::size_t(H) * 4;
    DeviceBuffer x = DeviceBuffer::allocate(in_bytes, "x");
    DeviceBuffer w = DeviceBuffer::allocate(w_bytes, "w");
    DeviceBuffer out = DeviceBuffer::allocate(in_bytes, "out");
    fill_pattern(x.data(), in_bytes, stream.handle());
    fill_pattern(w.data(), w_bytes, stream.handle());
    const int warmup = 20, iters = 200;
    auto times = time_kernel_collect([&] {
        ops::ggml::rmsnorm_f32(x.as<float>(), w.as<float>(), 1e-5f,
                               T, H, out.as<float>(), stream.handle());
    }, stream.handle(), warmup, iters);
    PerfResult r;
    r.kernel = "rmsnorm";
    r.shape = "T=" + std::to_string(T) + " H=" + std::to_string(H);
    r.bytes_read = in_bytes + w_bytes;
    r.bytes_written = in_bytes;
    r.notes = "RMSNorm + weight";
    finalize_perf(r, times, {});
    return r;
}

PerfResult bench_silu_mul(Device& device, Stream& stream, int T, int H) {
    const std::size_t n = std::size_t(T) * std::size_t(H);
    const std::size_t bytes = n * 4;
    DeviceBuffer g = DeviceBuffer::allocate(bytes, "g");
    DeviceBuffer u = DeviceBuffer::allocate(bytes, "u");
    DeviceBuffer out = DeviceBuffer::allocate(bytes, "out");
    fill_pattern(g.data(), bytes, stream.handle());
    fill_pattern(u.data(), bytes, stream.handle());
    const int warmup = 5, iters = 100;
    auto times = time_kernel_collect([&] {
        ops::ggml::silu_mul_f32(g.as<float>(), u.as<float>(),
                                static_cast<int>(n), out.as<float>(),
                                stream.handle());
    }, stream.handle(), warmup, iters);
    PerfResult r;
    r.kernel = "silu_mul";
    r.shape = "T=" + std::to_string(T) + " H=" + std::to_string(H);
    r.bytes_read = 2 * bytes;
    r.bytes_written = bytes;
    r.notes = "SwiGLU activation";
    finalize_perf(r, times, {});
    return r;
}

PerfResult bench_route_topk(Device& device, Stream& stream, int T, int E, int topk) {
    const std::size_t logits_bytes = std::size_t(T) * std::size_t(E) * 4;
    const std::size_t bias_bytes = std::size_t(E) * 4;
    const std::size_t ids_bytes = std::size_t(T) * std::size_t(topk) * 4;
    DeviceBuffer logits = DeviceBuffer::allocate(logits_bytes, "logits");
    DeviceBuffer bias = DeviceBuffer::allocate(bias_bytes, "bias");
    DeviceBuffer ids = DeviceBuffer::allocate(ids_bytes, "ids");
    DeviceBuffer w = DeviceBuffer::allocate(ids_bytes, "w");
    fill_pattern(logits.data(), logits_bytes, stream.handle());
    fill_pattern(bias.data(), bias_bytes, stream.handle());
    const int warmup = 5, iters = 100;
    auto times = time_kernel_collect([&] {
        ops::ggml::route_sigmoid_topk_f32(logits.as<float>(), bias.as<float>(),
                                          T, E, topk, true, 1.0f,
                                          ids.as<std::int32_t>(), w.as<float>(),
                                          stream.handle());
    }, stream.handle(), warmup, iters);
    PerfResult r;
    r.kernel = "route_topk";
    r.shape = "T=" + std::to_string(T) + " E=" + std::to_string(E) + " k=" + std::to_string(topk);
    r.bytes_read = logits_bytes + bias_bytes;
    r.bytes_written = 2 * ids_bytes;
    r.notes = "MoE router sigmoid + top-k";
    finalize_perf(r, times, {});
    r.tops = 2.0 * T * E * topk / (r.median_ms * 1e9);
    return r;
}

PerfResult bench_grouped_reduce(Device& device, Stream& stream, int T, int topk, int H) {
    const std::size_t partial_bytes = std::size_t(T) * std::size_t(topk) * std::size_t(H) * 4;
    const std::size_t w_bytes = std::size_t(T) * std::size_t(topk) * 4;
    const std::size_t routes_bytes = w_bytes;
    const std::size_t out_bytes = std::size_t(T) * std::size_t(H) * 4;
    DeviceBuffer partial = DeviceBuffer::allocate(partial_bytes, "p");
    DeviceBuffer rw = DeviceBuffer::allocate(w_bytes, "rw");
    DeviceBuffer routes = DeviceBuffer::allocate(routes_bytes, "rt");
    DeviceBuffer out = DeviceBuffer::allocate(out_bytes, "out");
    fill_pattern(partial.data(), partial_bytes, stream.handle());
    fill_pattern(rw.data(), w_bytes, stream.handle());
    fill_pattern(routes.data(), routes_bytes, stream.handle());
    const int warmup = 5, iters = 100;
    auto times = time_kernel_collect([&] {
        ops::ggml::grouped_moe_reduce_f32(partial.as<float>(), rw.as<float>(),
                                          routes.as<int>(), T, topk, H,
                                          out.as<float>(), stream.handle());
    }, stream.handle(), warmup, iters);
    PerfResult r;
    r.kernel = "moe_reduce";
    r.shape = "T=" + std::to_string(T) + " k=" + std::to_string(topk) + " H=" + std::to_string(H);
    r.bytes_read = partial_bytes + w_bytes + routes_bytes;
    r.bytes_written = out_bytes;
    r.notes = "grouped MoE weighted reduction";
    finalize_perf(r, times, {});
    r.tops = 2.0 * T * topk * H / (r.median_ms * 1e9);
    return r;
}

// =========================================================================
// CPU reference benchmark (no GPU needed)
// =========================================================================

PerfResult bench_cpu_dot_q8(int T, int K, int N) {
    const std::size_t row_bytes = std::size_t(K) / 32 * 34;
    const std::size_t w_bytes = std::size_t(N) * row_bytes;
    const std::size_t x_bytes = std::size_t(K) * 4;
    std::vector<std::uint8_t> weight(w_bytes, 0);
    std::vector<float> x(std::size_t(K), 0.5f);
    std::vector<float> out(std::size_t(T) * std::size_t(N), 0.0f);
    for (std::size_t i = 0; i + 34 <= w_bytes; i += 34) {
        float scale = 1.0f;
        std::memcpy(weight.data() + i, &scale, 2);
    }
    const int warmup = 3, iters = 20;
    for (int w = 0; w < warmup; ++w)
        for (int t = 0; t < T; ++t)
            for (int n = 0; n < N; ++n) {
                float dot;
                ops::host::dot_stored_row(8u, weight.data() + std::size_t(n) * row_bytes,
                                          x.data(), K, dot);
                out[std::size_t(t) * N + n] = dot;
            }
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i)
        for (int t = 0; t < T; ++t)
            for (int n = 0; n < N; ++n) {
                float dot;
                ops::host::dot_stored_row(8u, weight.data() + std::size_t(n) * row_bytes,
                                          x.data(), K, dot);
                out[std::size_t(t) * N + n] = dot;
            }
    auto t1 = std::chrono::high_resolution_clock::now();
    PerfResult r;
    r.kernel = "cpu_dot_q8";
    r.shape = "T=" + std::to_string(T) + " K=" + std::to_string(K) + " N=" + std::to_string(N);
    r.iters = iters;
    r.median_ms = r.min_ms = r.max_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    r.bytes_read = w_bytes + x_bytes * T;
    r.bytes_written = std::size_t(T) * std::size_t(N) * 4;
    r.bandwidth_gbs = (r.bytes_read + r.bytes_written) / (r.median_ms * 1e6);
    r.tops = 2.0 * T * K * N / (r.median_ms * 1e9);
    r.notes = "CPU AVX2 Q8_0 dot (dot_stored_row)";
    return r;
}

// =========================================================================
// Registry: maps a kernel name to a benchmark function + default params.
// =========================================================================

struct KernelEntry {
    const char* name;
    std::function<PerfResult(Device&, Stream&, const RooflineModel&)> run;
    const char* description;
};

std::vector<KernelEntry> build_registry() {
    std::vector<KernelEntry> entries;

    // Helper to attach roofline fractions after computing the raw result.
    auto attach = [](PerfResult r, const RooflineModel& roof) {
        finalize_perf(r, {}, roof);
        return r;
    };

    entries.push_back({"matmul_q8_prefill", [=](Device& d, Stream& s, const RooflineModel& roof) {
        MatmulParams p; p.T = 512; p.K = 2048; p.N = 8192;
        return attach(bench_matmul_q8(d, s, p), roof);
    }, "Q8_0 prefill GEMM (T=512)"});

    entries.push_back({"matmul_q8_decode", [=](Device& d, Stream& s, const RooflineModel& roof) {
        MatmulParams p; p.T = 1; p.K = 2048; p.N = 8192;
        return attach(bench_matmul_q8(d, s, p), roof);
    }, "Q8_0 decode GEMV (T=1)"});

    entries.push_back({"matmul_decode", [=](Device& d, Stream& s, const RooflineModel& roof) {
        MatmulParams p; p.K = 2048; p.N = 8192;
        return attach(bench_matmul_decode(d, s, p), roof);
    }, "dispatch decode GEMV"});

    entries.push_back({"attention_prefill", [=](Device& d, Stream& s, const RooflineModel& roof) {
        AttnParams p; p.T = 512; p.pos0 = 0; p.max_ctx = 2048;
        return attach(bench_attention(d, s, p), roof);
    }, "GQA attention prefill (T=512)"});

    entries.push_back({"attention_decode", [=](Device& d, Stream& s, const RooflineModel& roof) {
        AttnParams p; p.T = 1; p.pos0 = 256; p.max_ctx = 2048;
        return attach(bench_attention(d, s, p), roof);
    }, "GQA attention decode (T=1, ctx=256)"});

    entries.push_back({"attention_decode_long", [=](Device& d, Stream& s, const RooflineModel& roof) {
        AttnParams p; p.T = 1; p.pos0 = 1024; p.max_ctx = 2048; p.head_dim = 128;
        return attach(bench_attention(d, s, p), roof);
    }, "GQA attention decode (ctx=1024, D=128)"});

    entries.push_back({"rmsnorm_prefill", [=](Device& d, Stream& s, const RooflineModel& roof) {
        return attach(bench_rmsnorm(d, s, 512, 2048), roof);
    }, "RMSNorm (T=512, H=2048)"});

    entries.push_back({"rmsnorm_decode", [=](Device& d, Stream& s, const RooflineModel& roof) {
        return attach(bench_rmsnorm(d, s, 1, 2048), roof);
    }, "RMSNorm (T=1)"});

    entries.push_back({"silu_mul_prefill", [=](Device& d, Stream& s, const RooflineModel& roof) {
        return attach(bench_silu_mul(d, s, 512, 8192), roof);
    }, "SwiGLU (T=512)"});

    entries.push_back({"silu_mul_decode", [=](Device& d, Stream& s, const RooflineModel& roof) {
        return attach(bench_silu_mul(d, s, 1, 8192), roof);
    }, "SwiGLU (T=1)"});

    entries.push_back({"route_topk_prefill", [=](Device& d, Stream& s, const RooflineModel& roof) {
        return attach(bench_route_topk(d, s, 512, 256, 8), roof);
    }, "MoE router (T=512)"});

    entries.push_back({"route_topk_decode", [=](Device& d, Stream& s, const RooflineModel& roof) {
        return attach(bench_route_topk(d, s, 1, 256, 8), roof);
    }, "MoE router (T=1)"});

    entries.push_back({"moe_reduce_decode", [=](Device& d, Stream& s, const RooflineModel& roof) {
        return attach(bench_grouped_reduce(d, s, 1, 8, 2304), roof);
    }, "MoE reduce (T=1)"});

    entries.push_back({"cpu_dot_q8", [=](Device&, Stream&, const RooflineModel&) {
        return bench_cpu_dot_q8(1, 2048, 8192);
    }, "CPU AVX2 Q8_0 dot (T=1)"});

    return entries;
}

// =========================================================================
// Commands
// =========================================================================

void cmd_roofline(Device& device, bool json) {
    print_roofline(compute_roofline(device.facts()), json);
}

void cmd_scan(Device& device, Stream& stream, bool json) {
    const auto roof = compute_roofline(device.facts());
    if (!json) print_roofline(roof, false);
    auto registry = build_registry();

    // Run all and collect, then rank by the relevant roofline fraction.
    std::vector<PerfResult> results;
    for (const auto& e : registry) {
        if (!json) std::fprintf(stderr, "  %-26s ... ", e.name);
        try {
            PerfResult r = e.run(device, stream, roof);
            results.push_back(r);
            if (!json) std::fprintf(stderr, "%.4f ms\n", r.median_ms);
        } catch (const std::exception& ex) {
            if (!json) std::fprintf(stderr, "SKIP (%s)\n", ex.what());
        }
    }

    // Rank: determine each kernel's dominant metric (bw for memory-bound,
    // tops/tflops for compute-bound) and report its fraction of peak.
    // Lower fraction = more optimization headroom = higher priority.
    struct Ranked {
        std::string name;
        double fraction;
        std::string metric;
        PerfResult result;
    };
    std::vector<Ranked> ranked;
    for (auto& r : results) {
        Ranked item;
        item.name = r.kernel;
        item.result = r;
        if (r.tflops_fraction > 0 && r.tflops_fraction >= r.bw_fraction) {
            item.fraction = r.tflops_fraction;
            item.metric = "fp16_tflops";
        } else if (r.tops_fraction > 0 && r.tops_fraction >= r.bw_fraction) {
            item.fraction = r.tops_fraction;
            item.metric = "int8_tops";
        } else if (r.bw_fraction > 0) {
            item.fraction = r.bw_fraction;
            item.metric = "bandwidth";
        } else {
            item.fraction = -1;
            item.metric = "n/a";
        }
        ranked.push_back(item);
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const Ranked& a, const Ranked& b) { return a.fraction < b.fraction; });

    if (json) {
        for (const auto& r : ranked) print_perf(r.result, true);
    } else {
        std::printf("\n=== Optimization Priority (lowest fraction of peak = most headroom) ===\n");
        std::printf("%-28s %-22s %12s %12s %10s\n",
                    "kernel", "shape", "achieved", "peak", "fraction");
        std::printf("%-28s %-22s %12s %12s %10s\n",
                    "-------", "-----", "--------", "----", "--------");
        for (const auto& item : ranked) {
            const auto& r = item.result;
            double achieved = 0, peak = 0;
            if (item.metric == "bandwidth") {
                achieved = r.bandwidth_gbs; peak = roof.peak_bw_gbs;
            } else if (item.metric == "int8_tops") {
                achieved = r.tops; peak = roof.peak_int8_tops;
            } else if (item.metric == "fp16_tflops") {
                achieved = r.tflops; peak = roof.peak_fp16_tflops;
            }
            std::printf("%-28s %-22s %10.1f   %10.1f   %7.1f%%  [%s]\n",
                        r.kernel.c_str(), r.shape.c_str(),
                        achieved, peak, item.fraction * 100.0,
                        item.metric.c_str());
        }
    }
}

// Sweep one dimension of one kernel across lo..hi (step).
void cmd_sweep(Device& device, Stream& stream,
               const std::string& kernel_name, const std::string& dim,
               int lo, int hi, int step, bool json) {
    const auto roof = compute_roofline(device.facts());
    if (!json) print_roofline(roof, false);

    for (int v = lo; v <= hi; v += step) {
        PerfResult r;
        r.dim_swept = dim;
        r.swept_value = v;

        if (kernel_name == "matmul_q8") {
            MatmulParams p; p.T = 512;
            if (dim == "K") p.K = v; else if (dim == "N") p.N = v; else if (dim == "T") p.T = v;
            else { std::fprintf(stderr, "sweep dim must be K/N/T\n"); return; }
            r = bench_matmul_q8(device, stream, p);
        } else if (kernel_name == "matmul_decode") {
            MatmulParams p;
            if (dim == "K") p.K = v; else if (dim == "N") p.N = v;
            else { std::fprintf(stderr, "sweep dim must be K/N\n"); return; }
            r = bench_matmul_decode(device, stream, p);
        } else if (kernel_name == "attention") {
            AttnParams p; p.T = 1; p.pos0 = v / 2;
            if (dim == "ctx") { p.max_ctx = v; p.pos0 = v / 2; }
            else if (dim == "T") p.T = v;
            else if (dim == "D") p.head_dim = v;
            else { std::fprintf(stderr, "sweep dim must be ctx/T/D\n"); return; }
            r = bench_attention(device, stream, p);
        } else if (kernel_name == "rmsnorm") {
            int T = 512;
            if (dim == "H") r = bench_rmsnorm(device, stream, T, v);
            else if (dim == "T") r = bench_rmsnorm(device, stream, v, 2048);
            else { std::fprintf(stderr, "sweep dim must be H/T\n"); return; }
        } else if (kernel_name == "silu_mul") {
            int T = 512;
            if (dim == "H") r = bench_silu_mul(device, stream, T, v);
            else if (dim == "T") r = bench_silu_mul(device, stream, v, 8192);
            else { std::fprintf(stderr, "sweep dim must be H/T\n"); return; }
        } else if (kernel_name == "route_topk") {
            int T = 512, topk = 8;
            if (dim == "E") r = bench_route_topk(device, stream, T, v, topk);
            else if (dim == "T") r = bench_route_topk(device, stream, v, 256, topk);
            else if (dim == "k") r = bench_route_topk(device, stream, T, 256, v);
            else { std::fprintf(stderr, "sweep dim must be E/T/k\n"); return; }
        } else {
            std::fprintf(stderr, "unknown kernel for sweep: %s\n", kernel_name.c_str());
            std::fprintf(stderr, "sweepable: matmul_q8 matmul_decode attention rmsnorm silu_mul route_topk\n");
            return;
        }
        finalize_perf(r, {}, roof);
        print_perf(r, json);
    }
}

// Cross-platform env var setter (POSIX setenv / Windows _putenv_s).
void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
    rocminfer::ops::ggml::refresh_dispatch_env();
}

void unset_env_var(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
    rocminfer::ops::ggml::refresh_dispatch_env();
}

// A/B comparison: set env var to 0 (baseline), bench, then set to 1, bench.
// Reports the delta. The env var name is the full ROCMINFER_RDNA2_* knob.
void cmd_ab(Device& device, Stream& stream,
            const std::string& env_var, const std::string& kernel_name,
            bool json) {
    const auto roof = compute_roofline(device.facts());
    auto registry = build_registry();

    // Find the kernel.
    std::function<PerfResult(Device&, Stream&, const RooflineModel&)> run_fn;
    for (const auto& e : registry) {
        if (kernel_name == e.name) { run_fn = e.run; break; }
    }
    if (!run_fn) {
        // Allow loose match (e.g. "matmul_q8" matches "matmul_q8_prefill").
        for (const auto& e : registry) {
            if (std::string(e.name).find(kernel_name) != std::string::npos) {
                run_fn = e.run; break;
            }
        }
    }
    if (!run_fn) {
        std::fprintf(stderr, "unknown kernel: %s\n", kernel_name.c_str());
        return;
    }

    const std::string full_env = (env_var.find("ROCMINFER_") == 0)
        ? env_var : std::string("ROCMINFER_RDNA2_") + env_var;

    // Baseline: env=0
    set_env_var(full_env.c_str(), "0");
    PerfResult baseline = run_fn(device, stream, roof);

    // Optimized: env=1
    set_env_var(full_env.c_str(), "1");
    PerfResult optimized = run_fn(device, stream, roof);

    // Restore: unset
    unset_env_var(full_env.c_str());

    if (json) {
        std::printf("{\"ab\":\"%s\",\"env\":\"%s\",", kernel_name.c_str(), full_env.c_str());
        std::printf("\"baseline_ms\":%.4f,\"optimized_ms\":%.4f,",
                    baseline.median_ms, optimized.median_ms);
        std::printf("\"delta_ms\":%.4f,\"speedup\":%.3f,\"bw_gbs_base\":%.1f,"
                     "\"bw_gbs_opt\":%.1f}\n",
                    optimized.median_ms - baseline.median_ms,
                    baseline.median_ms / (optimized.median_ms > 0 ? optimized.median_ms : 1),
                    baseline.bandwidth_gbs, optimized.bandwidth_gbs);
    } else {
        const double speedup = baseline.median_ms /
                               (optimized.median_ms > 0 ? optimized.median_ms : 1);
        std::printf("=== A/B: %s  (env %s) ===\n", kernel_name.c_str(), full_env.c_str());
        std::printf("  baseline (env=0) : %.4f ms  bw=%.1f GB/s\n",
                    baseline.median_ms, baseline.bandwidth_gbs);
        std::printf("  optimized (env=1): %.4f ms  bw=%.1f GB/s\n",
                    optimized.median_ms, optimized.bandwidth_gbs);
        std::printf("  delta            : %+.4f ms  speedup=%.3fx\n",
                    optimized.median_ms - baseline.median_ms, speedup);
        if (speedup > 1.01)
            std::printf("  >> optimization HELPS (+%.1f%%)\n", (speedup - 1) * 100);
        else if (speedup < 0.99)
            std::printf("  >> optimization HURTS (%.1f%%)\n", (1 - speedup) * 100);
        else
            std::printf("  >> no significant change\n");
    }
}

void print_usage() {
    std::fprintf(stderr,
        "ROCmInfer Performance Chase Harness\n"
        "usage: rocminfer_perf_chase <command> [options] [--json]\n"
        "\n"
        "Commands:\n"
        "  roofline                         Print device theoretical peak limits.\n"
        "  scan / all                       Bench all kernels, rank by roofline gap.\n"
        "  sweep <kernel> <dim> <lo> <hi> <step>\n"
        "                                   Sweep one dimension to find cliffs.\n"
        "  ab <env_var> <kernel>            A/B compare env=0 vs env=1.\n"
        "  kernel <name>                    Run a single kernel benchmark.\n"
        "\n"
        "Sweepable kernels & dims:\n"
        "  matmul_q8       K N T\n"
        "  matmul_decode   K N\n"
        "  attention       ctx T D\n"
        "  rmsnorm         H T\n"
        "  silu_mul        H T\n"
        "  route_topk      E T k\n"
        "\n"
        "Kernel names for scan/ab/kernel:\n"
        "  matmul_q8_prefill  matmul_q8_decode  matmul_decode\n"
        "  attention_prefill  attention_decode  attention_decode_long\n"
        "  rmsnorm_prefill    rmsnorm_decode\n"
        "  silu_mul_prefill   silu_mul_decode\n"
        "  route_topk_prefill route_topk_decode\n"
        "  moe_reduce_decode  cpu_dot_q8\n"
        "\n"
        "Examples:\n"
        "  rocminfer_perf_chase roofline --json\n"
        "  rocminfer_perf_chase scan --json\n"
        "  rocminfer_perf_chase sweep matmul_q8 K 512 8192 512\n"
        "  rocminfer_perf_chase sweep attention ctx 256 4096 256\n"
        "  rocminfer_perf_chase ab ATTN_DOT2 attention_decode\n"
        "  rocminfer_perf_chase ab ROCMINFER_RDNA2_A8_DECODE matmul_decode\n"
        "\n");
}

} // namespace

int main(int argc, char** argv) {
    bool json = false;
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json") json = true;
        else if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else args.push_back(a);
    }
    if (args.empty()) { print_usage(); return 2; }

    const std::string cmd = args[0];

    // CPU-only commands that don't need a GPU.
    if (cmd == "cpu") {
        PerfResult r = bench_cpu_dot_q8(1, 2048, 8192);
        print_perf(r, json);
        return 0;
    }

    try {
        Device device;
        Stream stream(device);
        std::fprintf(stderr, "GPU: %s (%s), %zu MiB VRAM\n",
                     device.facts().name.c_str(),
                     device.facts().gfx.c_str(),
                     device.facts().vram_total >> 20);

        if (cmd == "roofline") {
            cmd_roofline(device, json);
        } else if (cmd == "scan" || cmd == "all") {
            cmd_scan(device, stream, json);
        } else if (cmd == "sweep" && args.size() >= 6) {
            cmd_sweep(device, stream, args[1], args[2],
                      std::atoi(args[3].c_str()),
                      std::atoi(args[4].c_str()),
                      std::atoi(args[5].c_str()), json);
        } else if (cmd == "ab" && args.size() >= 3) {
            cmd_ab(device, stream, args[1], args[2], json);
        } else if (cmd == "kernel" && args.size() >= 2) {
            const auto roof = compute_roofline(device.facts());
            auto registry = build_registry();
            bool found = false;
            for (const auto& e : registry) {
                if (args[1] == e.name || std::string(e.name).find(args[1]) != std::string::npos) {
                    PerfResult r = e.run(device, stream, roof);
                    if (!json) print_roofline(roof, false);
                    print_perf(r, json);
                    found = true;
                    break;
                }
            }
            if (!found) {
                std::fprintf(stderr, "unknown kernel: %s\n", args[1].c_str());
                print_usage();
                return 2;
            }
        } else {
            print_usage();
            return 2;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
