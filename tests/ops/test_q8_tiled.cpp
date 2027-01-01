// Q8_0 tiled i8 prefill correctness against the NT4 dense i8 route.
#include "core/device.h"
#include "core/hip_check.h"
#include "ops/ggml_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(_WIN32)
static void set_env(const char* n, const char* v) {
    if (_putenv_s(n, v) != 0) throw std::runtime_error("_putenv_s failed");
    rocminfer::ops::ggml::refresh_dispatch_env();
}
static void clear_env(const char* n) {
    if (_putenv_s(n, "") != 0) throw std::runtime_error("_putenv_s failed");
    rocminfer::ops::ggml::refresh_dispatch_env();
}
#else
static void set_env(const char* n, const char* v) {
    setenv(n, v, 1);
    rocminfer::ops::ggml::refresh_dispatch_env();
}
static void clear_env(const char* n) {
    unsetenv(n);
    rocminfer::ops::ggml::refresh_dispatch_env();
}
#endif

static bool run_shape(int rows, int k, int tokens) {
    using namespace rocminfer;
    const int blocks = k / 32;
    const std::size_t wbytes = std::size_t(rows) * blocks * 34;
    const std::size_t xbytes = std::size_t(tokens) * k;
    const std::size_t sbytes = std::size_t(tokens) * blocks * 4;
    const int out_stride = rows + 3;
    const std::size_t obytes = std::size_t(tokens) * out_stride * 4;

    std::mt19937 rng(0x51A7E + rows + k * 3 + tokens * 7);
    std::uniform_int_distribution<int> qdist(-100, 100);
    std::vector<std::uint8_t> w(wbytes);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            const std::size_t off = (std::size_t(r) * blocks + b) * 34;
            const std::uint16_t scale = 0x3c00u; // 1.0 fp16
            w[off] = static_cast<std::uint8_t>(scale & 0xff);
            w[off + 1] = static_cast<std::uint8_t>(scale >> 8);
            for (int i = 0; i < 32; ++i)
                w[off + 2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qdist(rng)));
        }
    }
    std::vector<std::int8_t> xq(xbytes);
    std::vector<float> sx(std::size_t(tokens) * blocks);
    for (auto& v : xq) v = static_cast<std::int8_t>(qdist(rng));
    for (std::size_t i = 0; i < sx.size(); ++i)
        sx[i] = 0.003f + 0.0001f * float(i % 13);

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer wd = DeviceBuffer::allocate(wbytes, "q8t_w");
    DeviceBuffer xd = DeviceBuffer::allocate(xbytes, "q8t_x");
    DeviceBuffer sd = DeviceBuffer::allocate(sbytes, "q8t_s");
    DeviceBuffer od0 = DeviceBuffer::allocate(obytes, "q8t_o0");
    DeviceBuffer od1 = DeviceBuffer::allocate(obytes, "q8t_o1");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(wd.data(), w.data(), wbytes, hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(xd.data(), xq.data(), xbytes, hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(sd.data(), sx.data(), sbytes, hipMemcpyHostToDevice, stream->handle()));
    stream->synchronize();

    set_env("ROCMINFER_RDNA2_Q8_MMQ", "0");
    set_env("ROCMINFER_RDNA2_Q8_TILED", "0");
    if (!ops::ggml::matmul_i8_dense_f32(
            8u, wd.data(), rows, k, xd.as<std::int8_t>(), nullptr,
            sd.as<float>(), nullptr, nullptr, nullptr, tokens, out_stride,
            od0.as<float>(), stream->handle()))
        throw std::runtime_error("reference matmul declined");
    stream->synchronize();

    set_env("ROCMINFER_RDNA2_Q8_TILED", "1");
    if (!ops::ggml::matmul_i8_dense_f32(
            8u, wd.data(), rows, k, xd.as<std::int8_t>(), nullptr,
            sd.as<float>(), nullptr, nullptr, nullptr, tokens, out_stride,
            od1.as<float>(), stream->handle()))
        throw std::runtime_error("tiled matmul declined");
    stream->synchronize();

    std::vector<float> ref(obytes / 4), got(obytes / 4);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(ref.data(), od0.data(), obytes, hipMemcpyDeviceToHost, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(got.data(), od1.data(), obytes, hipMemcpyDeviceToHost, stream->handle()));
    stream->synchronize();
    clear_env("ROCMINFER_RDNA2_Q8_TILED");

    double max_abs = 0.0, max_rel = 0.0, ref_peak = 0.0, dot = 0.0, rn = 0.0, gn = 0.0;
    for (int t = 0; t < tokens; ++t) {
        for (int r = 0; r < rows; ++r) {
            const std::size_t i = std::size_t(t) * out_stride + r;
            const double a = ref[i], b = got[i];
            ref_peak = std::max(ref_peak, std::abs(a));
            max_abs = std::max(max_abs, std::abs(a - b));
            max_rel = std::max(max_rel, std::abs(a - b) / std::max(1e-6, std::abs(a)));
            dot += a * b;
            rn += a * a;
            gn += b * b;
        }
    }
    const double cosine = (rn > 0 && gn > 0) ? dot / std::sqrt(rn * gn) : 1.0;
    std::printf("Q8 tiled %dx%d tokens=%d max_abs=%.6g max_rel=%.6g cosine=%.9f peak=%.4g\n",
                rows, k, tokens, max_abs, max_rel, cosine, ref_peak);
    const double tol = 1e-5 + 1e-6 * ref_peak;
    return std::isfinite(max_abs) && max_abs <= tol && cosine > 0.9999999;
}

int main() {
    bool ok = true;
    ok = run_shape(64, 256, 64) && ok;
    ok = run_shape(64, 256, 28) && ok;
    ok = run_shape(512, 512, 64) && ok;
    ok = run_shape(128, 512, 128) && ok;
    ok = run_shape(37, 64, 29) && ok;
    ok = run_shape(100, 160, 70) && ok;
    ok = run_shape(64, 288, 64) && ok;
    return ok ? 0 : 1;
}
