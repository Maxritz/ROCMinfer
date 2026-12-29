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

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    if (_putenv_s(name, value ? value : "") != 0)
        throw std::runtime_error("_putenv_s failed");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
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
    const std::uint16_t one = 0x3c00u;
    const std::uint16_t small = 0x3400u;
    for (int r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            std::uint8_t* blk = w.data() + (std::size_t(r) * blocks_per_row + b) * info->block_bytes;
            if (type == kQ4_0 || type == kQ5_0 || type == kQ8_0 || type == kIQ4_NL) {
                std::memcpy(blk, &one, 2);
            } else if (type == kQ4_1 || type == kQ5_1) {
                std::memcpy(blk, &one, 2);
                std::memcpy(blk + 2, &small, 2);
            } else if (type == kMXFP4) {
                blk[0] = static_cast<std::uint8_t>(120 + int((r + int(b)) % 5));
            } else if (type == kQ4_K || type == kQ5_K) {
                std::memcpy(blk, &one, 2);
                std::memcpy(blk + 2, &small, 2);
            } else if (type == kQ6_K) {
                std::memcpy(blk + 208, &one, 2);
            } else if (type == kQ2_K) {
                std::memcpy(blk + 80, &one, 2);
                std::memcpy(blk + 82, &small, 2);
            } else if (type == kQ3_K) {
                std::memcpy(blk + 108, &one, 2);
            } else if (type == kIQ2_XXS || type == kIQ2_XS || type == kIQ3_XXS ||
                       type == kIQ4_XS) {
                std::memcpy(blk, &one, 2);
            } else if (type == kQ2_0) {
                std::memcpy(blk, &one, 2);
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

} // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    struct TypeSpec {
        std::uint32_t id;
        const char* name;
    };
    const TypeSpec types[] = {
        {kF32, "F32"},     {kQ4_0, "Q4_0"},    {kQ8_0, "Q8_0"},
        {kIQ4_NL, "IQ4_NL"}, {kMXFP4, "MXFP4"}, {kQ2_0, "Q2_0"},
        {kQ2_K, "Q2_K"},   {kQ4_K, "Q4_K"},    {kQ5_K, "Q5_K"},
        {kQ6_K, "Q6_K"},   {kIQ2_XS, "IQ2_XS"},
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

    Device device;
    auto stream = device.create_stream();
    std::printf("type,rows,k,M,mode,ms,effective_GBps,max_abs_vs_default,status\n");
    int failures = 0;
    for (const auto& ty : types) {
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

                std::vector<float> ref;
                double ref_peak = 0.0;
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
                    double diff = 0.0;
                    if (ref.empty()) {
                        ref = out;
                        ref_peak = peak_abs(ref);
                    } else {
                        diff = max_abs_diff(ref, out);
                    }
                    const double tolerance = 1e-5 + 1e-5 * ref_peak;
                    const bool within_tolerance = std::isfinite(diff) &&
                        std::isfinite(ref_peak) && diff <= tolerance;
                    if (!within_tolerance) ++failures;
                    const std::uint64_t bytes =
                        weight_bytes + std::uint64_t(m) * sh.k * 4ull +
                        std::uint64_t(m) * sh.rows * 4ull;
                    const double gbps = ms_time > 0.0 ? double(bytes) / (ms_time * 1e6) : 0.0;
                    const bool finite = std::isfinite(diff) && std::isfinite(ref_peak);
                    std::printf("%-6s,%5d,%5d,%4d,%-7s,%.4f,%.2f,%.4g,%s\n", ty.name,
                                sh.rows, sh.k, m, mode.name, ms_time, gbps, diff,
                                within_tolerance ? "match" :
                                    (finite ? "NUMERIC_MISMATCH" : "NONFINITE"));
                }
                if (!ref.empty()) {
                    for (float v : ref)
                        if (!std::isfinite(v)) ++failures;
                }
                std::fflush(stdout);
            }
        }
    }
    set_env("ROCMINFER_RDNA2_PREFILL_TILE", nullptr);
    std::printf("bench failures=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
