// Controlled matmul dispatch-matrix benchmark.
//
// For each representative quantisation family and projection shape (K, N), times
// the production matmul_f32 dispatch with each selectable route at
// M = 1,4,8,12,16,28,32,64,128,256,512:
//   default  - current production choice
//   decode   - ROCMINFER_RDNA2_PREFILL_TILE=decode (decode-range kernels)
//   tile4s   - ROCMINFER_RDNA2_PREFILL_TILE=tile4s
//   64x128   - ROCMINFER_RDNA2_PREFILL_TILE=64x128 (FP16-operand 64-row tile)
//   tile2/8_128/32x128 - block-256 specific forced routes
//
// Same weights and activations. Every alternate route is checked against the
// default route using the absolute tolerance used by test_matmul_oracles.cpp.
// A finite but numerically divergent route is reported as a mismatch and makes
// the diagnostic exit nonzero. This is not a CTest target.
#include "core/device.h"
#include "core/hip_check.h"
#include "ops/ggml_host.h"
#include "ops/ggml_kernels.h"
#include "ops/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rocminfer;

namespace {

constexpr std::uint32_t kF32 = 0;
constexpr std::uint32_t kQ4_0 = 2;
constexpr std::uint32_t kQ4_1 = 3;
constexpr std::uint32_t kQ5_0 = 6;
constexpr std::uint32_t kQ5_1 = 7;
constexpr std::uint32_t kQ8_0 = 8;
constexpr std::uint32_t kQ2_K = 10;
constexpr std::uint32_t kQ3_K = 11;
constexpr std::uint32_t kQ4_K = 12;
constexpr std::uint32_t kQ5_K = 13;
constexpr std::uint32_t kQ6_K = 14;
constexpr std::uint32_t kIQ2_XXS = 16;
constexpr std::uint32_t kIQ2_XS = 17;
constexpr std::uint32_t kIQ3_XXS = 18;
constexpr std::uint32_t kIQ4_NL = 20;
constexpr std::uint32_t kIQ4_XS = 23;
constexpr std::uint32_t kMXFP4 = 39;
constexpr std::uint32_t kQ2_0 = 42;
constexpr std::uint32_t kPTQ1_0 = 143;

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    if (_putenv_s(name, value ? value : "") != 0)
        throw std::runtime_error("_putenv_s failed");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
    rocminfer::ops::ggml::refresh_dispatch_env();
}

std::vector<std::uint8_t> make_weights(std::uint32_t type, int rows, int k) {
    const ops::TypeInfo* info = ops::type_info(type);
    if (!info) throw std::runtime_error("make_weights: unknown type");
    const std::size_t row_bytes =
        std::size_t(k) / info->block_elems * info->block_bytes;
    std::vector<std::uint8_t> w(std::size_t(rows) * row_bytes);
    std::mt19937 rng(0x9E3779B9u ^ (type * 2654435761u) ^ (rows * 131u) ^ (k * 7u));
    for (auto& b : w) b = static_cast<std::uint8_t>(rng() & 0xFFu);
    const std::size_t blocks_per_row = std::size_t(k) / info->block_elems;
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    if (type == kF32) {
        auto* f = reinterpret_cast<float*>(w.data());
        for (std::size_t i = 0; i < std::size_t(rows) * std::size_t(k); ++i) f[i] = fdist(rng);
        return w;
    }
    // Use realistic LLM-magnitude block scales so FP16-operand tiles are tested in
    // their actual operating range (d=1.0 with uniform 0..255 bytes creates weights ~945).
    const std::uint16_t d_scale = 0x2c00u;   // 1/16 = 0.0625
    const std::uint16_t d_small = 0x2400u;   // 1/64 = 0.015625
    for (int r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            std::uint8_t* blk = w.data() + (std::size_t(r) * blocks_per_row + b) * info->block_bytes;
            if (type == kQ4_0 || type == kQ5_0 || type == kQ8_0 || type == kIQ4_NL) {
                std::memcpy(blk, &d_scale, 2);
            } else if (type == kQ4_1 || type == kQ5_1) {
                std::memcpy(blk, &d_scale, 2);
                std::memcpy(blk + 2, &d_small, 2);
            } else if (type == kMXFP4) {
                blk[0] = static_cast<std::uint8_t>(120 + int((r + int(b)) % 5));
            } else if (type == kQ4_K || type == kQ5_K) {
                std::memcpy(blk, &d_scale, 2);
                std::memcpy(blk + 2, &d_small, 2);
            } else if (type == kQ6_K) {
                std::memcpy(blk + 208, &d_scale, 2);
            } else if (type == kQ2_K) {
                std::memcpy(blk + 80, &d_scale, 2);
                std::memcpy(blk + 82, &d_small, 2);
            } else if (type == kQ3_K) {
                std::memcpy(blk + 108, &d_scale, 2);
            } else if (type == kIQ2_XXS || type == kIQ2_XS || type == kIQ3_XXS ||
                       type == kIQ4_XS) {
                std::memcpy(blk, &d_scale, 2);
            } else if (type == kQ2_0) {
                std::memcpy(blk, &d_scale, 2);
            } else if (type == kPTQ1_0) {
                std::memcpy(blk + 26, &d_scale, 2);
            }
        }
    }
    return w;
}

struct Mode {
    const char* name;
    const char* tile_mode;
    bool block256_only;
};

double run_mode(std::uint32_t type, const std::vector<std::uint8_t>& w, int rows, int k,
                 const std::vector<float>& x, int tokens, const Mode& mode,
                 std::vector<float>& out, Device& device, Stream& stream) {
    if (mode.tile_mode != nullptr)
        set_env("ROCMINFER_RDNA2_PREFILL_TILE", mode.tile_mode);
    else
        set_env("ROCMINFER_RDNA2_PREFILL_TILE", nullptr);

    DeviceBuffer wd = DeviceBuffer::allocate(w.size(), "bench_w");
    DeviceBuffer xd = DeviceBuffer::allocate(x.size() * 4, "bench_x");
    DeviceBuffer od = DeviceBuffer::allocate(std::size_t(tokens) * rows * 4, "bench_o");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(wd.data(), w.data(), w.size(), hipMemcpyHostToDevice,
                                        stream.handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(xd.data(), x.data(), x.size() * 4,
                                        hipMemcpyHostToDevice, stream.handle()));
    stream.synchronize();

    const int warmup = tokens >= 128 ? 2 : 3;
    const int iters = tokens >= 128 ? 6 : 12;
    for (int i = 0; i < warmup; ++i)
        ops::ggml::matmul_f32(type, wd.data(), rows, k, xd.as<float>(), tokens, rows,
                               od.as<float>(), stream.handle());
    stream.synchronize();
    Event e0(device), e1(device);
    e0.record(stream);
    for (int i = 0; i < iters; ++i)
        ops::ggml::matmul_f32(type, wd.data(), rows, k, xd.as<float>(), tokens, rows,
                               od.as<float>(), stream.handle());
    e1.record(stream);
    e1.synchronize();
    const double ms = e1.elapsed_ms(e0) / double(iters);

    out.resize(std::size_t(tokens) * rows);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(out.data(), od.data(), out.size() * 4,
                                        hipMemcpyDeviceToHost, stream.handle()));
    stream.synchronize();
    return ms;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        d = std::max(d, std::abs(double(a[i]) - double(b[i])));
    }
    return d;
}

double peak_abs(const std::vector<float>& values) {
    double peak = 0.0;
    for (float value : values) {
        if (!std::isfinite(value)) return INFINITY;
        peak = std::max(peak, std::abs(static_cast<double>(value)));
    }
    return peak;
}

// Independent O1/O0 CPU reference matmul using stored-format dequantization + float64 accumulation.
std::vector<float> cpu_ref_matmul_sample(std::uint32_t type,
                                         const std::vector<std::uint8_t>& w,
                                         int rows, int k,
                                         const std::vector<float>& x, int tokens,
                                         int row_step, int tok_step) {
    const auto* info = ops::type_info(type);
    const std::size_t row_bytes = std::size_t(k) / info->block_elems * info->block_bytes;
    std::vector<float> out(std::size_t(tokens) * rows, 0.0f);
    std::vector<float> wrow(static_cast<std::size_t>(k));
    for (int r = 0; r < rows; r += row_step) {
        const std::uint8_t* rp = w.data() + std::size_t(r) * row_bytes;
        if (!ops::host::dequant_row_host(type, rp, k, wrow.data()))
            throw std::runtime_error("dequant_row_host unsupported for type");
        for (int t = 0; t < tokens; t += tok_step) {
            const float* xp = x.data() + std::size_t(t) * k;
            double acc = 0.0;
            for (int i = 0; i < k; ++i)
                acc += static_cast<double>(wrow[static_cast<std::size_t>(i)]) *
                       static_cast<double>(xp[i]);
            out[std::size_t(t) * rows + r] = static_cast<float>(acc);
        }
    }
    return out;
}

double max_abs_diff_sampled(const std::vector<float>& ref, const std::vector<float>& cand,
                            int rows, int tokens, int row_step, int tok_step) {
    double d = 0.0;
    for (int r = 0; r < rows; r += row_step) {
        for (int t = 0; t < tokens; t += tok_step) {
            const std::size_t idx = std::size_t(t) * rows + r;
            if (!std::isfinite(ref[idx]) || !std::isfinite(cand[idx])) return INFINITY;
            d = std::max(d, std::abs(double(ref[idx]) - double(cand[idx])));
        }
    }
    return d;
}

} // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    // Optional type-name filter (e.g. `rocminfer_bench_matmul_dispatch PTQ1_0`).
    const std::string only_type =
        argc > 1 && argv[1][0] != '-' ? std::string(argv[1]) : std::string();
    struct TypeSpec {
        std::uint32_t id;
        const char* name;
    };
    const TypeSpec types[] = {
        {kF32, "F32"},     {kQ4_0, "Q4_0"},    {kQ8_0, "Q8_0"},
        {kIQ4_NL, "IQ4_NL"}, {kMXFP4, "MXFP4"}, {kQ2_0, "Q2_0"},
        {kQ2_K, "Q2_K"},   {kQ4_K, "Q4_K"},    {kQ5_K, "Q5_K"},
        {kQ6_K, "Q6_K"},   {kIQ2_XS, "IQ2_XS"},
        {kPTQ1_0, "PTQ1_0"},
    };
    struct Shape {
        int rows;
        int k;
    };
    const Shape shapes[] = {{512, 2048},  {1024, 2048}, {2048, 2048},
                              {4096, 2048}, {8192, 2048}, {2048, 512}};
    const int ms[] = {1, 4, 8, 12, 16, 28, 32, 64, 128, 256, 512};
    const Mode modes[] = {
        {"default", nullptr, false},
        {"decode", "decode", false},
        {"tile4s", "tile4s", false},
        {"64x128", "64x128", false},
        {"tile2", "tile2", true},
        {"8_128", "8_128", true},
        {"32x128", "32x128", true},
    };

    constexpr double kCeilingGBps = 384.0;
    Device device;
    auto stream = device.create_stream();
    std::printf("type,rows,k,M,mode,ms,effective_GBps,efficiency_pct,max_abs_vs_cpu_o0,flags,status\n");
    int failures = 0;
    for (const auto& ty : types) {
        if (!only_type.empty() && only_type != ty.name) continue;
        if (quick && ty.id != kMXFP4 && ty.id != kQ4_K && ty.id != kQ8_0) continue;
        const auto* info = ops::type_info(ty.id);
        if (!info) continue;
        for (const auto& sh : shapes) {
            if (quick && sh.k != 2048) continue;
            if (quick && sh.rows != 512 && sh.rows != 4096) continue;
            std::vector<std::uint8_t> w = make_weights(ty.id, sh.rows, sh.k);
            const std::size_t row_bytes =
                std::size_t(sh.k) / info->block_elems * info->block_bytes;
            const std::uint64_t weight_bytes = std::uint64_t(sh.rows) * row_bytes;
            for (int m : ms) {
                if (quick && m != 12 && m != 16 && m != 28 && m != 32 && m != 48 && m != 64)
                    continue;
                std::mt19937 rng(0x1234u + ty.id * 17u + m * 31u + sh.k);
                std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
                std::vector<float> x(std::size_t(m) * sh.k);
                for (auto& v : x) v = fdist(rng);

                // Sample O0 float64 reference across rows and tokens so verification is
                // fast across large matrices while checking every route independently.
                const int row_step = std::max(1, sh.rows / 32);
                const int tok_step = std::max(1, m / 8);
                std::vector<float> ref = cpu_ref_matmul_sample(
                    ty.id, w, sh.rows, sh.k, x, m, row_step, tok_step);
                const double ref_peak = peak_abs(ref);

                double decode_ms = 0.0;
                for (const auto& mode : modes) {
                    const bool is_block256 =
                        info->block_elems == 256;
                    if (mode.block256_only && !is_block256) continue;
                    if (mode.tile_mode != nullptr &&
                        (std::strcmp(mode.tile_mode, "tile2") == 0 ||
                         std::strcmp(mode.tile_mode, "8_128") == 0 ||
                         std::strcmp(mode.tile_mode, "32x128") == 0) &&
                        (m < 9))
                        continue;
                    if (std::strcmp(mode.name, "64x128") == 0 && (sh.k & 127) != 0) continue;
                    if (m <= 8 && mode.tile_mode != nullptr) continue;
                    std::vector<float> out;
                    const double ms_time = run_mode(ty.id, w, sh.rows, sh.k, x, m, mode, out,
                                                     device, *stream);
                    if (std::strcmp(mode.name, "decode") == 0) decode_ms = ms_time;
                    const double diff = max_abs_diff_sampled(ref, out, sh.rows, m, row_step, tok_step);
                    // FP16-operand dot2 routes round activations/weights to FP16 (~5e-4 rel).
                    // Use the same absolute+relative floor bound as test_matmul_oracles.
                    const bool is_fp16_tile =
                        std::strcmp(mode.name, "64x128") == 0 ||
                        std::strcmp(mode.name, "default") == 0;
                    const double rel_tol = is_fp16_tile ? 5e-3 : 1e-3;
                    const double abs_tol = is_fp16_tile ? 5e-3 : 5e-4;
                    const double tolerance = abs_tol + rel_tol * ref_peak;
                    bool all_finite = true;
                    for (float v : out) {
                        if (!std::isfinite(v)) { all_finite = false; break; }
                    }
                    const bool within_tolerance = all_finite && std::isfinite(diff) &&
                        std::isfinite(ref_peak) && diff <= tolerance;
                    if (!within_tolerance) ++failures;
                    const std::uint64_t bytes =
                        weight_bytes + std::uint64_t(m) * sh.k * 4ull +
                        std::uint64_t(m) * sh.rows * 4ull;
                    const double gbps = ms_time > 0.0 ? double(bytes) / (ms_time * 1e6) : 0.0;
                    const double eff_pct = 100.0 * gbps / kCeilingGBps;
                    std::string flags;
                    if (eff_pct < 40.0) flags += "LOW_EFFICIENCY";
                    if (std::strcmp(mode.name, "decode") != 0 && decode_ms > 0.0 &&
                        ms_time > decode_ms * 1.05) {
                        if (!flags.empty()) flags += "|";
                        flags += "SLOWER_THAN_DECODE";
                    }
                    if (flags.empty()) flags = "ok";
                    std::printf("%-6s,%5d,%5d,%4d,%-7s,%.4f,%.2f,%.1f,%.4g,%s,%s\n", ty.name,
                                sh.rows, sh.k, m, mode.name, ms_time, gbps, eff_pct, diff,
                                flags.c_str(),
                                within_tolerance ? "match" :
                                    (all_finite ? "NUMERIC_MISMATCH" : "NONFINITE"));
                }
                std::fflush(stdout);
            }
        }
    }
    set_env("ROCMINFER_RDNA2_PREFILL_TILE", nullptr);
    std::printf("bench failures=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
