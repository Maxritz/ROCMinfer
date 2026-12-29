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
}
static void clear_env(const char* n) {
    if (_putenv_s(n, "") != 0) throw std::runtime_error("_putenv_s failed");
}
#else
static void set_env(const char* n, const char* v) { setenv(n, v, 1); }
static void clear_env(const char* n) { unsetenv(n); }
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

static bool run_fused_rmsnorm_quantize_case() {
    using namespace rocminfer;
    constexpr int tokens = 4;
    constexpr int width = 2048;
    constexpr float eps = 1e-5f;
    const std::size_t values = std::size_t(tokens) * width;
    const std::size_t scales = std::size_t(tokens) * (width / 32);
    std::mt19937 rng(0xA8F051u);
    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> wdist(0.5f, 1.5f);
    std::vector<float> x(values), weight(width);
    for (float& v : x) v = xdist(rng);
    for (float& v : weight) v = wdist(rng);

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer xd = DeviceBuffer::allocate(values * sizeof(float), "fuse_norm_x");
    DeviceBuffer wd = DeviceBuffer::allocate(weight.size() * sizeof(float), "fuse_norm_w");
    DeviceBuffer ref_norm = DeviceBuffer::allocate(values * sizeof(float), "fuse_ref_norm");
    DeviceBuffer fused_norm = DeviceBuffer::allocate(values * sizeof(float), "fuse_got_norm");
    DeviceBuffer ref_q = DeviceBuffer::allocate(values, "fuse_ref_q");
    DeviceBuffer fused_q = DeviceBuffer::allocate(values, "fuse_got_q");
    DeviceBuffer ref_sx = DeviceBuffer::allocate(scales * sizeof(float), "fuse_ref_sx");
    DeviceBuffer fused_sx = DeviceBuffer::allocate(scales * sizeof(float), "fuse_got_sx");
    DeviceBuffer ref_sum = DeviceBuffer::allocate(scales * sizeof(std::int32_t), "fuse_ref_sum");
    DeviceBuffer fused_sum = DeviceBuffer::allocate(scales * sizeof(std::int32_t), "fuse_got_sum");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(xd.data(), x.data(), values * sizeof(float),
                                        hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(wd.data(), weight.data(), weight.size() * sizeof(float),
                                        hipMemcpyHostToDevice, stream->handle()));
    ops::ggml::rmsnorm_f32(xd.as<float>(), wd.as<float>(), eps, tokens, width,
                            ref_norm.as<float>(), stream->handle());
    ops::ggml::quantize_x_i8_f32(ref_norm.as<float>(), tokens, width, ref_q.as<std::int8_t>(),
                                  ref_sx.as<float>(), ref_sum.as<std::int32_t>(),
                                  stream->handle());
    const bool supported = ops::ggml::rmsnorm_quantize_i8_f32(
        xd.as<float>(), wd.as<float>(), eps, tokens, width, fused_norm.as<float>(),
        fused_q.as<std::int8_t>(), fused_sx.as<float>(), fused_sum.as<std::int32_t>(),
        stream->handle());
    stream->synchronize();
    if (!supported) {
        std::puts("RMSNorm+Q8 fused route unsupported for test width FAIL");
        return false;
    }

    std::vector<float> rn(values), fn(values), rs(scales), fs(scales);
    std::vector<std::int8_t> rq(values), fq(values);
    std::vector<std::int32_t> rsum(scales), fsum(scales);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(rn.data(), ref_norm.data(), values * sizeof(float),
                                        hipMemcpyDeviceToHost, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(fn.data(), fused_norm.data(), values * sizeof(float),
                                        hipMemcpyDeviceToHost, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(rq.data(), ref_q.data(), values,
                                        hipMemcpyDeviceToHost, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(fq.data(), fused_q.data(), values,
                                        hipMemcpyDeviceToHost, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(rs.data(), ref_sx.data(), scales * sizeof(float),
                                        hipMemcpyDeviceToHost, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(fs.data(), fused_sx.data(), scales * sizeof(float),
                                        hipMemcpyDeviceToHost, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(rsum.data(), ref_sum.data(),
                                        scales * sizeof(std::int32_t), hipMemcpyDeviceToHost,
                                        stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(fsum.data(), fused_sum.data(),
                                        scales * sizeof(std::int32_t), hipMemcpyDeviceToHost,
                                        stream->handle()));
    stream->synchronize();
    float norm_max_abs = 0.0f, scale_max_abs = 0.0f;
    for (std::size_t i = 0; i < values; ++i)
        norm_max_abs = std::max(norm_max_abs, std::abs(rn[i] - fn[i]));
    for (std::size_t i = 0; i < scales; ++i)
        scale_max_abs = std::max(scale_max_abs, std::abs(rs[i] - fs[i]));
    const bool q_equal = rq == fq;
    const bool sum_equal = rsum == fsum;
    const bool pass = norm_max_abs <= 1e-7f && scale_max_abs <= 1e-7f && q_equal && sum_equal;
    std::printf("RMSNorm+Q8 fused parity norm_abs=%.3g scale_abs=%.3g q=%s sum=%s %s\n",
                norm_max_abs, scale_max_abs, q_equal ? "same" : "DIFF",
                sum_equal ? "same" : "DIFF", pass ? "PASS" : "FAIL");
    return pass;
}

static bool benchmark_q8_tile64_down_shape() {
    using namespace rocminfer;
    constexpr int rows = 2048, k = 8192, tokens = 512;
    const std::size_t blocks = std::size_t(k / 32);
    const std::size_t wbytes = std::size_t(rows) * blocks * 34;
    const std::size_t xbytes = std::size_t(tokens) * k;
    const std::size_t scales = std::size_t(tokens) * blocks;
    const std::size_t values = std::size_t(tokens) * rows;
    std::mt19937 rng(0xD064128u);
    std::uniform_int_distribution<int> qdist(-32, 32);
    std::vector<std::uint8_t> w(wbytes);
    for (int row = 0; row < rows; ++row) {
        for (int b = 0; b < k / 32; ++b) {
            const std::size_t base = (std::size_t(row) * blocks + b) * 34;
            w[base] = 0x00;
            w[base + 1] = 0x38; // Q8_0 scale = 0.5
            for (int i = 0; i < 32; ++i)
                w[base + 2 + i] = static_cast<std::uint8_t>(
                    static_cast<std::int8_t>(qdist(rng)));
        }
    }
    std::vector<std::int8_t> xq(xbytes);
    std::vector<float> sx(scales, 0.01f);
    for (auto& q : xq) q = static_cast<std::int8_t>(qdist(rng));

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer wd = DeviceBuffer::allocate(wbytes, "q8_tile_ab_w");
    DeviceBuffer xd = DeviceBuffer::allocate(xbytes, "q8_tile_ab_x");
    DeviceBuffer sd = DeviceBuffer::allocate(scales * sizeof(float), "q8_tile_ab_s");
    DeviceBuffer out64 = DeviceBuffer::allocate(values * sizeof(float), "q8_tile_ab_64");
    DeviceBuffer out128 = DeviceBuffer::allocate(values * sizeof(float), "q8_tile_ab_128");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(wd.data(), w.data(), wbytes,
                                        hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(xd.data(), xq.data(), xbytes,
                                        hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(sd.data(), sx.data(), scales * sizeof(float),
                                        hipMemcpyHostToDevice, stream->handle()));
    stream->synchronize();
    set_env("ROCMINFER_RDNA2_Q8_MMQ", "0");
    clear_env("ROCMINFER_RDNA2_Q8_TILED");
    auto launch = [&](bool tile64, float* out) {
        set_env("ROCMINFER_RDNA2_Q8_TILE64", tile64 ? "1" : "0");
        return ops::ggml::matmul_i8_dense_f32(
            8u, wd.data(), rows, k, xd.as<std::int8_t>(), nullptr, sd.as<float>(), nullptr,
            nullptr, nullptr, tokens, rows, out, stream->handle());
    };
    if (!launch(true, out64.as<float>()) || !launch(false, out128.as<float>())) {
        std::puts("Q8 down-shape tile64/tile128 dispatch FAIL");
        return false;
    }
    stream->synchronize();
    hipEvent_t start = nullptr, stop = nullptr;
    ROCMINFER_HIP_CHECK(hipEventCreate(&start));
    ROCMINFER_HIP_CHECK(hipEventCreate(&stop));
    std::vector<double> t64, t128;
    constexpr int order[] = {1, 0, 0, 1};
    for (int sample = 0; sample < 8; ++sample) {
        for (int j : order) {
            const bool tile64 = j != 0;
            float* out = tile64 ? out64.as<float>() : out128.as<float>();
            ROCMINFER_HIP_CHECK(hipEventRecord(start, stream->handle()));
            if (!launch(tile64, out)) throw std::runtime_error("Q8 tile A/B dispatch declined");
            ROCMINFER_HIP_CHECK(hipEventRecord(stop, stream->handle()));
            ROCMINFER_HIP_CHECK(hipEventSynchronize(stop));
            float ms = 0.0f;
            ROCMINFER_HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
            (tile64 ? t64 : t128).push_back(ms);
        }
    }
    ROCMINFER_HIP_CHECK(hipEventDestroy(stop));
    ROCMINFER_HIP_CHECK(hipEventDestroy(start));
    std::vector<float> h64(values), h128(values);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(h64.data(), out64.data(), values * sizeof(float),
                                        hipMemcpyDeviceToHost, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(h128.data(), out128.data(), values * sizeof(float),
                                        hipMemcpyDeviceToHost, stream->handle()));
    stream->synchronize();
    clear_env("ROCMINFER_RDNA2_Q8_TILE64");
    std::sort(t64.begin(), t64.end());
    std::sort(t128.begin(), t128.end());
    double max_abs = 0.0;
    for (std::size_t i = 0; i < values; ++i)
        max_abs = std::max(max_abs, std::abs(double(h64[i]) - h128[i]));
    const double med64 = t64[t64.size() / 2];
    const double med128 = t128[t128.size() / 2];
    const bool pass = std::isfinite(max_abs) && max_abs <= 2.0e-3;
    std::printf("Q8 down-shape tile schedule N=%d K=%d T=%d: tile64 %.4f ms, "
                "tile128 %.4f ms, ratio %.3f, max_abs %.6g %s\n",
                rows, k, tokens, med64, med128, med64 / med128, max_abs,
                pass ? "PASS" : "FAIL");
    return pass;
}

int main() {
    bool ok = true;
    ok = run_fused_rmsnorm_quantize_case() && ok;
    ok = benchmark_q8_tile64_down_shape() && ok;
    ok = run_shape(64, 256, 64) && ok;
    ok = run_shape(64, 256, 28) && ok;
    ok = run_shape(512, 512, 64) && ok;
    ok = run_shape(128, 512, 128) && ok;
    // Exercise the automatic gfx1031 Q8_0 64-token schedule selected at T >= 512.
    ok = run_shape(128, 2048, 512) && ok;
    ok = run_shape(37, 64, 29) && ok;
    ok = run_shape(100, 160, 70) && ok;
    ok = run_shape(64, 288, 64) && ok;
    return ok ? 0 : 1;
}
