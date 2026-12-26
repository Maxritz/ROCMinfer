// Q8_0 dense-I8 prefill schedule parity and microbenchmark.
// NT4 is the established reference; NT8/NT16 are opt-in variants of the same
// K-parallel dot4 kernel. This test must run on the target HIP device.
#include "core/device.h"
#include "core/trace.h"
#include "ops/ggml_kernels.h"
#include "ops/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <stdlib.h> // _putenv_s on Windows CRT
#include <vector>

namespace {
using rocminfer::Device;
using rocminfer::DeviceBuffer;
using rocminfer::Stream;

struct Shape {
    int rows;
    int k;
    int tokens;
    bool check_cpu_oracle;
};

struct Metrics {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double rmse = 0.0;
    double cosine = 1.0;
    bool finite = true;
};

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    if (_putenv_s(name, value) != 0) throw std::runtime_error("_putenv_s failed");
#else
    if (setenv(name, value, 1) != 0) throw std::runtime_error("setenv failed");
#endif
}

void clear_env(const char* name) {
#if defined(_WIN32)
    if (_putenv_s(name, "") != 0) throw std::runtime_error("_putenv_s clear failed");
#else
    if (unsetenv(name) != 0) throw std::runtime_error("unsetenv failed");
#endif
}

void configure_schedule(const char* nt) {
    // Explicitly neutralise external developer settings so every run follows
    // the same dispatcher path and cannot accidentally select MMQ or tiled code.
    set_env("ROCMINFER_RDNA2_Q8_MMQ", "0");
    set_env("ROCMINFER_RDNA2_Q8_TILED", "0");
    if (nt == nullptr)
        clear_env("ROCMINFER_RDNA2_Q8_DENSE_NT");
    else
        set_env("ROCMINFER_RDNA2_Q8_DENSE_NT", nt);
}

void copy_h2d(const Stream& stream, void* dst, const void* src, std::size_t bytes) {
    ROCMINFER_HIP_CHECK(
        hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream.handle()));
}

void copy_d2h(const Stream& stream, void* dst, const void* src, std::size_t bytes) {
    ROCMINFER_HIP_CHECK(
        hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream.handle()));
    stream.synchronize();
}

Metrics compare(const std::vector<float>& ref, const std::vector<float>& got,
                const std::vector<std::uint8_t>& valid) {
    if (ref.size() != got.size() || ref.size() != valid.size())
        throw std::runtime_error("comparison vector size mismatch");

    Metrics m;
    double squared_error = 0.0;
    double dot = 0.0;
    double ref_norm = 0.0;
    double got_norm = 0.0;
    std::size_t count = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (!valid[i]) continue;
        const double a = ref[i];
        const double b = got[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            m.finite = false;
            continue;
        }
        const double error = std::abs(a - b);
        m.max_abs = std::max(m.max_abs, error);
        m.max_rel = std::max(m.max_rel, error / std::max(1.0e-6, std::abs(a)));
        squared_error += error * error;
        dot += a * b;
        ref_norm += a * a;
        got_norm += b * b;
        ++count;
    }
    m.rmse = count ? std::sqrt(squared_error / static_cast<double>(count)) : 0.0;
    m.cosine = (ref_norm > 0.0 && got_norm > 0.0)
                   ? dot / std::sqrt(ref_norm * got_norm)
                   : 1.0;
    return m;
}

float decode_test_half(std::uint16_t bits) {
    // The test writer emits only these exactly representable normal FP16 values.
    switch (bits) {
    case 0x3400u: return 0.25f;
    case 0x3800u: return 0.5f;
    case 0x3c00u: return 1.0f;
    case 0x4000u: return 2.0f;
    default: throw std::runtime_error("unexpected FP16 scale in Q8_0 oracle input");
    }
}

void build_cpu_oracle(const Shape& shape, const std::vector<std::uint8_t>& weights,
                      const std::vector<std::int8_t>& xq, const std::vector<float>& sx,
                      int out_stride, std::vector<float>& out) {
    const int blocks_per_row = shape.k / 32;
    for (int token = 0; token < shape.tokens; ++token) {
        for (int row = 0; row < shape.rows; ++row) {
            float accumulator = 0.0f;
            for (int block = 0; block < blocks_per_row; ++block) {
                const std::size_t woff =
                    (static_cast<std::size_t>(row) * blocks_per_row + block) * 34;
                const std::uint16_t half_bits =
                    static_cast<std::uint16_t>(weights[woff]) |
                    (static_cast<std::uint16_t>(weights[woff + 1]) << 8);
                const float weight_scale = decode_test_half(half_bits);
                int dot = 0;
                for (int i = 0; i < 32; ++i) {
                    const auto weight_q = static_cast<std::int8_t>(weights[woff + 2 + i]);
                    const auto activation_q = xq[static_cast<std::size_t>(token) * shape.k +
                                                  block * 32 + i];
                    dot += static_cast<int>(weight_q) * static_cast<int>(activation_q);
                }
                const float activation_scale =
                    sx[static_cast<std::size_t>(token) * blocks_per_row + block];
                const float combined_scale = weight_scale * activation_scale;
                const float contribution = combined_scale * static_cast<float>(dot);
                accumulator += contribution;
            }
            out[static_cast<std::size_t>(token) * out_stride + row] = accumulator;
        }
    }
}

bool padding_is_intact(const std::vector<float>& values, const Shape& shape,
                       int out_stride, float sentinel) {
    for (int token = 0; token < shape.tokens; ++token) {
        for (int row = shape.rows; row < out_stride; ++row) {
            if (values[static_cast<std::size_t>(token) * out_stride + row] != sentinel)
                return false;
        }
    }
    return true;
}

void launch_q8_dense(const Shape& shape, const DeviceBuffer& weights_dev,
                     const DeviceBuffer& xq_dev, const DeviceBuffer& sx_dev,
                     const DeviceBuffer& sumq_dev, const DeviceBuffer& out_dev,
                     int out_stride, const Stream& stream) {
    const bool launched = rocminfer::ops::ggml::matmul_i8_dense_f32(
        static_cast<std::uint32_t>(rocminfer::ops::GgmlType::Q8_0), weights_dev.data(), shape.rows, shape.k,
        xq_dev.as<std::int8_t>(), nullptr, sx_dev.as<float>(), nullptr,
        sumq_dev.as<std::int32_t>(), nullptr, shape.tokens, out_stride,
        out_dev.as<float>(), stream.handle());
    if (!launched) throw std::runtime_error("Q8_0 dense dispatcher declined valid test input");
}

void run_and_copy(const Shape& shape, const char* nt, const std::vector<float>& initial,
                  std::vector<float>& host_out, const DeviceBuffer& weights_dev,
                  const DeviceBuffer& xq_dev, const DeviceBuffer& sx_dev,
                  const DeviceBuffer& sumq_dev, const DeviceBuffer& out_dev,
                  int out_stride, const Stream& stream) {
    configure_schedule(nt);
    copy_h2d(stream, out_dev.data(), initial.data(), initial.size() * sizeof(float));
    launch_q8_dense(shape, weights_dev, xq_dev, sx_dev, sumq_dev, out_dev, out_stride, stream);
    copy_d2h(stream, host_out.data(), out_dev.data(), host_out.size() * sizeof(float));
}

void benchmark_schedules(const Shape& shape, const char* const schedules[3],
                         const DeviceBuffer& weights_dev, const DeviceBuffer& xq_dev,
                         const DeviceBuffer& sx_dev, const DeviceBuffer& sumq_dev,
                         const DeviceBuffer& out_dev, int out_stride, const Stream& stream,
                         double medians_ms[3], double p95_ms[3]) {
    constexpr int kWarmup = 3;
    constexpr int kSamples = 21;
    constexpr int kRepeats = 5;
    for (int schedule = 0; schedule < 3; ++schedule) {
        configure_schedule(schedules[schedule]);
        for (int i = 0; i < kWarmup; ++i)
            launch_q8_dense(shape, weights_dev, xq_dev, sx_dev, sumq_dev, out_dev,
                            out_stride, stream);
    }
    stream.synchronize();

    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    ROCMINFER_HIP_CHECK(hipEventCreate(&start));
    try {
        ROCMINFER_HIP_CHECK(hipEventCreate(&stop));
        std::vector<double> samples[3];
        for (auto& series : samples) series.reserve(kSamples);

        // Rotate the schedule order each sample. This reduces systematic bias
        // from clock drift, temperature and cache-state changes during a long run.
        for (int sample = 0; sample < kSamples; ++sample) {
            for (int offset = 0; offset < 3; ++offset) {
                const int schedule = (sample + offset) % 3;
                configure_schedule(schedules[schedule]);
                ROCMINFER_HIP_CHECK(hipEventRecord(start, stream.handle()));
                for (int repeat = 0; repeat < kRepeats; ++repeat)
                    launch_q8_dense(shape, weights_dev, xq_dev, sx_dev, sumq_dev,
                                    out_dev, out_stride, stream);
                ROCMINFER_HIP_CHECK(hipEventRecord(stop, stream.handle()));
                ROCMINFER_HIP_CHECK(hipEventSynchronize(stop));
                float elapsed_ms = 0.0f;
                ROCMINFER_HIP_CHECK(hipEventElapsedTime(&elapsed_ms, start, stop));
                samples[schedule].push_back(static_cast<double>(elapsed_ms) / kRepeats);
            }
        }

        for (int schedule = 0; schedule < 3; ++schedule) {
            auto& series = samples[schedule];
            std::sort(series.begin(), series.end());
            const std::size_t p95_index = (series.size() * 95 + 99) / 100 - 1;
            p95_ms[schedule] = series[p95_index];
            medians_ms[schedule] = series[series.size() / 2];
        }
        ROCMINFER_HIP_CHECK(hipEventDestroy(stop));
        ROCMINFER_HIP_CHECK(hipEventDestroy(start));
    } catch (...) {
        if (stop) (void)hipEventDestroy(stop);
        if (start) (void)hipEventDestroy(start);
        throw;
    }
}

bool run_case(const Shape& shape, const Device& device, const Stream& stream, std::mt19937& rng) {
    if (shape.rows <= 0 || shape.k <= 0 || shape.tokens <= 0 || (shape.k % 32) != 0)
        throw std::invalid_argument("invalid Q8_0 test shape");

    const int blocks = shape.k / 32;
    const int out_stride = shape.rows + 7; // deliberately exercise non-tight output rows
    const std::size_t weight_bytes = static_cast<std::size_t>(shape.rows) * blocks * 34;
    const std::size_t xq_bytes = static_cast<std::size_t>(shape.tokens) * shape.k;
    const std::size_t scale_count = static_cast<std::size_t>(shape.tokens) * blocks;
    const std::size_t output_count = static_cast<std::size_t>(shape.tokens) * out_stride;

    std::vector<std::uint8_t> weights(weight_bytes);
    std::vector<std::int8_t> xq(xq_bytes);
    std::vector<float> sx(scale_count);
    std::vector<std::int32_t> sumq(scale_count, 0);
    std::uniform_int_distribution<int> qdist(-96, 96);
    static constexpr std::uint16_t kHalfScales[] = {0x3400u, 0x3800u, 0x3c00u, 0x4000u};

    for (int row = 0; row < shape.rows; ++row) {
        for (int block = 0; block < blocks; ++block) {
            const std::size_t woff =
                (static_cast<std::size_t>(row) * blocks + block) * 34;
            const std::uint16_t half = kHalfScales[(row + 3 * block) & 3];
            weights[woff] = static_cast<std::uint8_t>(half & 0xffu);
            weights[woff + 1] = static_cast<std::uint8_t>(half >> 8);
            for (int i = 0; i < 32; ++i) {
                weights[woff + 2 + i] =
                    static_cast<std::uint8_t>(static_cast<std::int8_t>(qdist(rng)));
            }
        }
    }
    for (auto& value : xq) value = static_cast<std::int8_t>(qdist(rng));
    for (int token = 0; token < shape.tokens; ++token) {
        for (int block = 0; block < blocks; ++block) {
            sx[static_cast<std::size_t>(token) * blocks + block] =
                0.003f + 0.0001f * static_cast<float>((token + 3 * block) % 11);
        }
    }

    DeviceBuffer weights_dev = DeviceBuffer::allocate(weight_bytes, "test_q8_weights");
    DeviceBuffer xq_dev = DeviceBuffer::allocate(xq_bytes, "test_q8_xq");
    DeviceBuffer sx_dev = DeviceBuffer::allocate(scale_count * sizeof(float), "test_q8_sx");
    DeviceBuffer sumq_dev =
        DeviceBuffer::allocate(scale_count * sizeof(std::int32_t), "test_q8_sumq");
    DeviceBuffer out_dev =
        DeviceBuffer::allocate(output_count * sizeof(float), "test_q8_output");
    copy_h2d(stream, weights_dev.data(), weights.data(), weight_bytes);
    copy_h2d(stream, xq_dev.data(), xq.data(), xq_bytes);
    copy_h2d(stream, sx_dev.data(), sx.data(), sx.size() * sizeof(float));
    copy_h2d(stream, sumq_dev.data(), sumq.data(), sumq.size() * sizeof(std::int32_t));
    stream.synchronize();

    // Assert the feature flag reaches the intended compiled template rather than
    // merely producing output through the NT4 fallback. Do this once on the odd-tail
    // case so the test also exercises row/token masking in every schedule.
    if (shape.rows == 37 && shape.k == 64 && shape.tokens == 29) {
        const char* schedule_values[] = {nullptr, "8", "16"};
        const char* expected_kernels[] = {
            "matmul_dense_i8_kernel",
            "matmul_dense_i8_nt8_kernel",
            "matmul_dense_i8_nt16_kernel"};
        const char* expected_grids[] = {"[8,2,1]", "[4,3,1]", "[2,5,1]"};
        const char* trace_path = "rocminfer_q8_dense_nt_dispatch.jsonl";
        std::remove(trace_path);
        rocminfer::TraceOptions trace_options;
        trace_options.enabled = true;
        trace_options.path = trace_path;
        rocminfer::Trace dispatch_trace(trace_options, device, stream.handle());
        for (int i = 0; i < 3; ++i) {
            configure_schedule(schedule_values[i]);
            dispatch_trace.set_step("dispatch", i);
            {
                auto scope = dispatch_trace.op(
                    stream.handle(), "test.q8_dense_dispatch", "Q8_0", shape.tokens,
                    shape.rows, shape.k, 1, weight_bytes,
                    xq_bytes + scale_count * sizeof(float), output_count * sizeof(float), 0.0);
                launch_q8_dense(shape, weights_dev, xq_dev, sx_dev, sumq_dev,
                                out_dev, out_stride, stream);
            }
        }
        dispatch_trace.finish();
        std::ifstream trace_file(trace_path, std::ios::binary);
        const std::string trace_text((std::istreambuf_iterator<char>(trace_file)),
                                     std::istreambuf_iterator<char>());
        const bool trace_open = trace_file.is_open();
        trace_file.close();
        if (!trace_open || trace_text.empty()) {
            std::fprintf(stderr, "FAIL: dispatch trace was not written\n");
            return false;
        }
        auto count_occurrences = [&trace_text](const std::string& needle) {
            std::size_t count = 0;
            std::size_t position = 0;
            while ((position = trace_text.find(needle, position)) != std::string::npos) {
                ++count;
                position += needle.size();
            }
            return count;
        };
        if (count_occurrences("\"kind\":\"kernel\"") != 3) {
            std::fprintf(stderr, "FAIL: expected exactly three kernel launches in dispatch trace\n");
            return false;
        }
        for (int i = 0; i < 3; ++i) {
            const std::string expected_record =
                std::string("\"kernel\":\"") + expected_kernels[i] +
                "\",\"grid\":" + expected_grids[i] +
                ",\"block\":[256,1,1]";
            if (count_occurrences(expected_record) != 1) {
                std::fprintf(stderr,
                             "FAIL: expected exactly one %s dispatch with grid %s\n",
                             expected_kernels[i], expected_grids[i]);
                return false;
            }
        }
        if (trace_text.find("matmul_q8_0_i8_mmq_kernel") != std::string::npos ||
            trace_text.find("matmul_i8_tiled") != std::string::npos) {
            std::fprintf(stderr, "FAIL: an MMQ/tiled kernel bypassed the dense NT test path\n");
            return false;
        }
        if (std::remove(trace_path) != 0) {
            std::fprintf(stderr, "WARN: could not remove dispatch trace %s\n", trace_path);
        }
    }

    constexpr float kSentinel = 12345.0f;
    std::vector<float> initial(output_count, kSentinel);
    std::vector<float> reference(output_count, kSentinel);
    std::vector<float> candidate(output_count, kSentinel);
    std::vector<std::uint8_t> valid(output_count, 0);
    for (int token = 0; token < shape.tokens; ++token) {
        for (int row = 0; row < shape.rows; ++row)
            valid[static_cast<std::size_t>(token) * out_stride + row] = 1;
    }

    run_and_copy(shape, nullptr, initial, reference, weights_dev, xq_dev, sx_dev,
                 sumq_dev, out_dev, out_stride, stream);
    if (!padding_is_intact(reference, shape, out_stride, kSentinel)) {
        std::fprintf(stderr, "FAIL: NT4 modified output padding\n");
        return false;
    }

    double reference_peak = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        if (!valid[i]) continue;
        if (!std::isfinite(reference[i])) {
            std::fprintf(stderr, "FAIL: NT4 produced non-finite output\n");
            return false;
        }
        reference_peak = std::max(reference_peak, std::abs(static_cast<double>(reference[i])));
    }

    if (shape.check_cpu_oracle) {
        std::vector<float> oracle(output_count, kSentinel);
        build_cpu_oracle(shape, weights, xq, sx, out_stride, oracle);
        const Metrics m = compare(oracle, reference, valid);
        const double tolerance = 5.0e-3 + 5.0e-5 * reference_peak;
        std::printf("  CPU oracle max_abs=%.7g max_rel=%.7g RMSE=%.7g cosine=%.10f\n",
                    m.max_abs, m.max_rel, m.rmse, m.cosine);
        if (!m.finite || m.max_abs > tolerance || m.cosine < 0.999999) {
            std::fprintf(stderr, "FAIL: NT4 differs from independent CPU Q8_0 oracle\n");
            return false;
        }
    }

    double timings[3]{};
    double p95[3]{};
    const char* schedules[] = {nullptr, "8", "16"};
    const char* schedule_labels[] = {"4", "8", "16"};
    for (int schedule = 1; schedule < 3; ++schedule) {
        run_and_copy(shape, schedules[schedule], initial, candidate, weights_dev,
                     xq_dev, sx_dev, sumq_dev, out_dev, out_stride, stream);
        if (!padding_is_intact(candidate, shape, out_stride, kSentinel)) {
            std::fprintf(stderr, "FAIL: NT%s modified output padding\n", schedules[schedule]);
            return false;
        }
        const Metrics m = compare(reference, candidate, valid);
        // NT changes ownership but not the K partition, accumulation sequence, or reduction.
        const double tolerance = 1.0e-5 + 1.0e-6 * reference_peak;
        std::printf("  NT%s max_abs=%.7g max_rel=%.7g RMSE=%.7g cosine=%.10f\n",
                    schedule_labels[schedule], m.max_abs, m.max_rel, m.rmse, m.cosine);
        if (!m.finite || m.max_abs > tolerance || m.cosine < 0.99999999) {
            std::fprintf(stderr, "FAIL: NT%s schedule parity\n", schedules[schedule]);
            return false;
        }
    }

    // Experimental prepacked Q8_0 kernels parity (same activations, prepacked weights).
    {
        const int qs_stride = rocminfer::ops::ggml::q8_0_prepack_qs_stride(shape.k);
        const int d_stride = rocminfer::ops::ggml::q8_0_prepack_d_stride(shape.k);
        std::vector<std::uint8_t> qs_packed((std::size_t)shape.rows * qs_stride);
        std::vector<float> d_packed((std::size_t)shape.rows * d_stride);
        rocminfer::ops::ggml::prepack_q8_0_cpu(weights.data(), shape.rows, shape.k, qs_packed.data(), d_packed.data());
        rocminfer::DeviceBuffer qs_dev = rocminfer::DeviceBuffer::allocate(qs_packed.size(), "test_q8_qs_pack");
        rocminfer::DeviceBuffer d_dev = rocminfer::DeviceBuffer::allocate(d_packed.size() * sizeof(float), "test_q8_d_pack");
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(qs_dev.data(), qs_packed.data(), qs_packed.size(), hipMemcpyHostToDevice, stream.handle()));
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(d_dev.data(), d_packed.data(), d_packed.size() * sizeof(float), hipMemcpyHostToDevice, stream.handle()));
        const auto check_pack = [&](const char* label, int mode) {
            std::fill(candidate.begin(), candidate.end(), kSentinel);
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(out_dev.data(), candidate.data(), candidate.size() * sizeof(float), hipMemcpyHostToDevice, stream.handle()));
            stream.synchronize();
            if (mode == 1)
                rocminfer::ops::ggml::matmul_q8_0_i8_prepacked_dense_f32(qs_dev.data(), d_dev.data(), shape.rows, shape.k,
                    static_cast<const std::int8_t*>(xq_dev.data()), static_cast<const float*>(sx_dev.data()),
                    shape.tokens, out_stride, static_cast<float*>(out_dev.data()), stream.handle());
            else if (mode == 0)
                rocminfer::ops::ggml::matmul_q8_0_i8_prepacked_f32(qs_dev.data(), d_dev.data(), shape.rows, shape.k,
                    static_cast<const std::int8_t*>(xq_dev.data()), static_cast<const float*>(sx_dev.data()),
                    shape.tokens, out_stride, static_cast<float*>(out_dev.data()), stream.handle());
            else
                rocminfer::ops::ggml::matmul_q8_0_i8_mmq_tile_f32(qs_dev.data(), d_dev.data(), shape.rows, shape.k,
                    static_cast<const std::int8_t*>(xq_dev.data()), static_cast<const float*>(sx_dev.data()),
                    shape.tokens, out_stride, static_cast<float*>(out_dev.data()), mode, stream.handle());
            stream.synchronize();
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(candidate.data(), out_dev.data(), candidate.size() * sizeof(float), hipMemcpyDeviceToHost, stream.handle()));
            stream.synchronize();
            if (!padding_is_intact(candidate, shape, out_stride, kSentinel)) {
                std::fprintf(stderr, "FAIL: %s modified output padding\n", label);
                return false;
            }
            const Metrics m = compare(reference, candidate, valid);
            const double tolerance = 1.0e-5 + 1.0e-6 * reference_peak;
            std::printf("  %s max_abs=%.7g max_rel=%.7g RMSE=%.7g cosine=%.10f\n",
                        label, m.max_abs, m.max_rel, m.rmse, m.cosine);
            if (!m.finite || m.max_abs > tolerance || m.cosine < 0.99999999) {
                std::fprintf(stderr, "FAIL: %s parity\n", label);
                return false;
            }
            return true;
        };
        if (!check_pack("PREPACK", 0)) return false;
        if (!check_pack("PREPACK_DENSE", 1)) return false;
        if ((shape.k & 255) == 0) {
            if (!check_pack("MMQ_TILE32", 32)) return false;
            if (!check_pack("MMQ_TILE64", 64)) return false;
            if (!check_pack("MMQ_TILE128", 128)) return false;
        }
        // GEMV parity (single-token prepacked path).
        if (shape.tokens == 1) {
            std::fill(candidate.begin(), candidate.end(), kSentinel);
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(out_dev.data(), candidate.data(), candidate.size() * sizeof(float), hipMemcpyHostToDevice, stream.handle()));
            stream.synchronize();
            rocminfer::ops::ggml::matmul_q8_0_i8_prepacked_gemv_f32(qs_dev.data(), d_dev.data(), shape.rows, shape.k,
                static_cast<const std::int8_t*>(xq_dev.data()), static_cast<const float*>(sx_dev.data()),
                static_cast<float*>(out_dev.data()), stream.handle());
            stream.synchronize();
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(candidate.data(), out_dev.data(), candidate.size() * sizeof(float), hipMemcpyDeviceToHost, stream.handle()));
            stream.synchronize();
            const Metrics m = compare(reference, candidate, valid);
            const double tolerance = 1.0e-5 + 1.0e-6 * reference_peak;
            std::printf("  GEMV max_abs=%.7g max_rel=%.7g RMSE=%.7g cosine=%.10f\n",
                        m.max_abs, m.max_rel, m.rmse, m.cosine);
            if (!m.finite || m.max_abs > tolerance || m.cosine < 0.99999999) {
                std::fprintf(stderr, "FAIL: prepacked GEMV parity\n");
                return false;
            }
        }
    }

    if (shape.rows >= 512 && shape.tokens > 8) {
        benchmark_schedules(shape, schedules, weights_dev, xq_dev, sx_dev, sumq_dev,
                             out_dev, out_stride, stream, timings, p95);
        // Quick interleaved timing: NT4 vs prepacked kernel.
        {
            const int qs_stride = rocminfer::ops::ggml::q8_0_prepack_qs_stride(shape.k);
            const int d_stride = rocminfer::ops::ggml::q8_0_prepack_d_stride(shape.k);
            std::vector<std::uint8_t> qs_packed((std::size_t)shape.rows * qs_stride);
            std::vector<float> d_packed((std::size_t)shape.rows * d_stride);
            rocminfer::ops::ggml::prepack_q8_0_cpu(weights.data(), shape.rows, shape.k, qs_packed.data(), d_packed.data());
            rocminfer::DeviceBuffer qs_dev = rocminfer::DeviceBuffer::allocate(qs_packed.size(), "bench_qs");
            rocminfer::DeviceBuffer d_dev = rocminfer::DeviceBuffer::allocate(d_packed.size() * sizeof(float), "bench_d");
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(qs_dev.data(), qs_packed.data(), qs_packed.size(), hipMemcpyHostToDevice, stream.handle()));
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(d_dev.data(), d_packed.data(), d_packed.size() * sizeof(float), hipMemcpyHostToDevice, stream.handle()));
            stream.synchronize();
            configure_schedule(nullptr);
            constexpr int kWarm = 3, kSamples = 15, kRep = 5;
            for (int i = 0; i < kWarm; ++i) {
                launch_q8_dense(shape, weights_dev, xq_dev, sx_dev, sumq_dev, out_dev, out_stride, stream);
                rocminfer::ops::ggml::matmul_q8_0_i8_prepacked_f32(qs_dev.data(), d_dev.data(), shape.rows, shape.k,
                    static_cast<const std::int8_t*>(xq_dev.data()), static_cast<const float*>(sx_dev.data()),
                    shape.tokens, out_stride, static_cast<float*>(out_dev.data()), stream.handle());
                rocminfer::ops::ggml::matmul_q8_0_i8_prepacked_dense_f32(qs_dev.data(), d_dev.data(), shape.rows, shape.k,
                    static_cast<const std::int8_t*>(xq_dev.data()), static_cast<const float*>(sx_dev.data()),
                    shape.tokens, out_stride, static_cast<float*>(out_dev.data()), stream.handle());
                rocminfer::ops::ggml::matmul_q8_0_i8_mmq_tile_f32(qs_dev.data(), d_dev.data(), shape.rows, shape.k,
                    static_cast<const std::int8_t*>(xq_dev.data()), static_cast<const float*>(sx_dev.data()),
                    shape.tokens, out_stride, static_cast<float*>(out_dev.data()), 32, stream.handle());
                rocminfer::ops::ggml::matmul_q8_0_i8_mmq_tile_f32(qs_dev.data(), d_dev.data(), shape.rows, shape.k,
                    static_cast<const std::int8_t*>(xq_dev.data()), static_cast<const float*>(sx_dev.data()),
                    shape.tokens, out_stride, static_cast<float*>(out_dev.data()), 64, stream.handle());
            }
            stream.synchronize();
            hipEvent_t st = nullptr, sp = nullptr;
            ROCMINFER_HIP_CHECK(hipEventCreate(&st));
            ROCMINFER_HIP_CHECK(hipEventCreate(&sp));
            std::vector<double> nt4_t, pre_t, pred_t, t32_t, t64_t;
            for (int sample = 0; sample < kSamples; ++sample) {
                for (int which = 0; which < 5; ++which) {
                    const int w = (sample + which) % 5;
                    ROCMINFER_HIP_CHECK(hipEventRecord(st, stream.handle()));
                    for (int r = 0; r < kRep; ++r) {
                        if (w == 0)
                            launch_q8_dense(shape, weights_dev, xq_dev, sx_dev, sumq_dev, out_dev, out_stride, stream);
                        else if (w == 1)
                            rocminfer::ops::ggml::matmul_q8_0_i8_prepacked_f32(qs_dev.data(), d_dev.data(), shape.rows, shape.k,
                                static_cast<const std::int8_t*>(xq_dev.data()), static_cast<const float*>(sx_dev.data()),
                                shape.tokens, out_stride, static_cast<float*>(out_dev.data()), stream.handle());
                        else if (w == 2)
                            rocminfer::ops::ggml::matmul_q8_0_i8_prepacked_dense_f32(qs_dev.data(), d_dev.data(), shape.rows, shape.k,
                                static_cast<const std::int8_t*>(xq_dev.data()), static_cast<const float*>(sx_dev.data()),
                                shape.tokens, out_stride, static_cast<float*>(out_dev.data()), stream.handle());
                        else if (w == 3)
                            rocminfer::ops::ggml::matmul_q8_0_i8_mmq_tile_f32(qs_dev.data(), d_dev.data(), shape.rows, shape.k,
                                static_cast<const std::int8_t*>(xq_dev.data()), static_cast<const float*>(sx_dev.data()),
                                shape.tokens, out_stride, static_cast<float*>(out_dev.data()), 32, stream.handle());
                        else
                            rocminfer::ops::ggml::matmul_q8_0_i8_mmq_tile_f32(qs_dev.data(), d_dev.data(), shape.rows, shape.k,
                                static_cast<const std::int8_t*>(xq_dev.data()), static_cast<const float*>(sx_dev.data()),
                                shape.tokens, out_stride, static_cast<float*>(out_dev.data()), 64, stream.handle());
                    }
                    ROCMINFER_HIP_CHECK(hipEventRecord(sp, stream.handle()));
                    ROCMINFER_HIP_CHECK(hipEventSynchronize(sp));
                    float ms = 0.0f;
                    ROCMINFER_HIP_CHECK(hipEventElapsedTime(&ms, st, sp));
                    std::vector<double>& dst = (w == 0 ? nt4_t : (w == 1 ? pre_t : (w == 2 ? pred_t : (w == 3 ? t32_t : t64_t))));
                    dst.push_back(ms / kRep);
                }
            }
            ROCMINFER_HIP_CHECK(hipEventDestroy(st));
            ROCMINFER_HIP_CHECK(hipEventDestroy(sp));
            auto med = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
            const double m_nt4 = med(nt4_t), m_pre = med(pre_t), m_pred = med(pred_t), m_t32 = med(t32_t), m_t64 = med(t64_t);
            std::printf("  PREPACK TIME vs NT4: NT4 %.4f ms | prepacked %.4f (%.3fx) | prepacked_dense %.4f (%.3fx) | tile32 %.4f (%.3fx) | tile64 %.4f (%.3fx)\n",
                        m_nt4, m_pre, m_nt4 / m_pre, m_pred, m_nt4 / m_pred, m_t32, m_nt4 / m_t32, m_t64, m_nt4 / m_t64);
        }
        const double gain8 = timings[0] / timings[1];
        const double gain16 = timings[0] / timings[2];
        std::printf("  GPU median/p95 ms: NT4 %.4f/%.4f | NT8 %.4f/%.4f (%.3fx) | "
                    "NT16 %.4f/%.4f (%.3fx)\n",
                    timings[0], p95[0], timings[1], p95[1], gain8,
                    timings[2], p95[2], gain16);
    }

    std::printf("PASS Q8_0 dense schedule rows=%d k=%d tokens=%d\n",
                shape.rows, shape.k, shape.tokens);
    return true;
}
} // namespace

int main() {
    try {
        Device device;
        auto stream = device.create_stream();
        std::printf("GPU=%s gfx=%s\n", device.facts().name.c_str(), device.facts().gfx.c_str());
        std::mt19937 rng(0x51A7E);

        // Odd row/token tails expose bounds errors; the 512x2048 case also
        // compares the GPU path with an independent CPU Q8_0 implementation.
        const Shape shapes[] = {
            {37, 64, 29, true},
            {512, 2048, 28, true},
            {2048, 2048, 28, false},
            {8192, 2048, 28, false},
            {2048, 8192, 28, false},
            {2048, 2048, 1, true},
        };
        for (const Shape& shape : shapes) {
            if (!run_case(shape, device, *stream, rng)) return 1;
        }
        configure_schedule(nullptr);
        // Cold-working-set benchmark: 24 distinct 8192x2048 Q8_0 matrices (~427 MB) defeat IC/L2.
        {
            const int rows = 8192, k = 2048, tokens = 28;
            const int blocks = k >> 5;
            const int qs_stride = rocminfer::ops::ggml::q8_0_prepack_qs_stride(k);
            const int d_stride = rocminfer::ops::ggml::q8_0_prepack_d_stride(k);
            const int nm = 24;
            const std::size_t wbytes = (std::size_t)rows * blocks * 34;
            std::mt19937 crng(0xC01D);
            std::vector<DeviceBuffer> wdevs; wdevs.reserve(nm);
            std::vector<DeviceBuffer> qdevs; qdevs.reserve(nm);
            std::vector<DeviceBuffer> ddevs; ddevs.reserve(nm);
            std::vector<std::uint8_t> wtmp(wbytes);
            std::vector<std::uint8_t> qp((std::size_t)rows * qs_stride);
            std::vector<float> dp((std::size_t)rows * d_stride);
            for (int i = 0; i < nm; ++i) {
                for (std::size_t j = 0; j < wbytes; ++j) wtmp[j] = (std::uint8_t)crng();
                DeviceBuffer wb = DeviceBuffer::allocate(wbytes, "cold_w");
                ROCMINFER_HIP_CHECK(hipMemcpyAsync(wb.data(), wtmp.data(), wbytes, hipMemcpyHostToDevice, stream->handle()));
                rocminfer::ops::ggml::prepack_q8_0_cpu(wtmp.data(), rows, k, qp.data(), dp.data());
                DeviceBuffer qb = DeviceBuffer::allocate(qp.size(), "cold_q");
                DeviceBuffer db = DeviceBuffer::allocate(dp.size() * sizeof(float), "cold_d");
                ROCMINFER_HIP_CHECK(hipMemcpyAsync(qb.data(), qp.data(), qp.size(), hipMemcpyHostToDevice, stream->handle()));
                ROCMINFER_HIP_CHECK(hipMemcpyAsync(db.data(), dp.data(), dp.size() * sizeof(float), hipMemcpyHostToDevice, stream->handle()));
                wdevs.push_back(std::move(wb)); qdevs.push_back(std::move(qb)); ddevs.push_back(std::move(db));
            }
            const std::size_t xq_bytes = (std::size_t)tokens * k;
            const std::size_t scale_count = (std::size_t)tokens * blocks;
            const int out_stride = rows + 7;
            const std::size_t output_count = (std::size_t)tokens * out_stride;
            std::vector<std::int8_t> xq(xq_bytes);
            for (auto& v : xq) v = (std::int8_t)(crng() & 0xFF);
            std::vector<float> sx(scale_count, 0.01f);
            std::vector<std::int32_t> sumq(scale_count, 0);
            DeviceBuffer xq_dev = DeviceBuffer::allocate(xq_bytes, "cold_xq");
            DeviceBuffer sx_dev = DeviceBuffer::allocate(scale_count * sizeof(float), "cold_sx");
            DeviceBuffer sumq_dev = DeviceBuffer::allocate(scale_count * sizeof(std::int32_t), "cold_sumq");
            DeviceBuffer out_dev = DeviceBuffer::allocate(output_count * sizeof(float), "cold_out");
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(xq_dev.data(), xq.data(), xq_bytes, hipMemcpyHostToDevice, stream->handle()));
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(sx_dev.data(), sx.data(), scale_count * sizeof(float), hipMemcpyHostToDevice, stream->handle()));
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(sumq_dev.data(), sumq.data(), scale_count * sizeof(std::int32_t), hipMemcpyHostToDevice, stream->handle()));
            stream->synchronize();
            const Shape sh{rows, k, tokens, false};
            // warm
            configure_schedule(nullptr);
            for (int i = 0; i < nm; ++i) {
                launch_q8_dense(sh, wdevs[i], xq_dev, sx_dev, sumq_dev, out_dev, out_stride, *stream);
                rocminfer::ops::ggml::matmul_q8_0_i8_prepacked_dense_f32(qdevs[i].data(), ddevs[i].data(), rows, k,
                    static_cast<const std::int8_t*>(xq_dev.data()), static_cast<const float*>(sx_dev.data()),
                    tokens, out_stride, static_cast<float*>(out_dev.data()), stream->handle());
            }
            stream->synchronize();
            double nt_ms = 0.0, pp_ms = 0.0;
            hipEvent_t st = nullptr, sp = nullptr;
            ROCMINFER_HIP_CHECK(hipEventCreate(&st));
            ROCMINFER_HIP_CHECK(hipEventCreate(&sp));
            const int rounds = 3;
            for (int r = 0; r < rounds; ++r) {
                ROCMINFER_HIP_CHECK(hipEventRecord(st, stream->handle()));
                for (int i = 0; i < nm; ++i)
                    launch_q8_dense(sh, wdevs[i], xq_dev, sx_dev, sumq_dev, out_dev, out_stride, *stream);
                ROCMINFER_HIP_CHECK(hipEventRecord(sp, stream->handle()));
                ROCMINFER_HIP_CHECK(hipEventSynchronize(sp));
                float ms = 0.0f; ROCMINFER_HIP_CHECK(hipEventElapsedTime(&ms, st, sp));
                nt_ms += ms / nm;
                ROCMINFER_HIP_CHECK(hipEventRecord(st, stream->handle()));
                for (int i = 0; i < nm; ++i)
                    rocminfer::ops::ggml::matmul_q8_0_i8_prepacked_dense_f32(qdevs[i].data(), ddevs[i].data(), rows, k,
                        static_cast<const std::int8_t*>(xq_dev.data()), static_cast<const float*>(sx_dev.data()),
                        tokens, out_stride, static_cast<float*>(out_dev.data()), stream->handle());
                ROCMINFER_HIP_CHECK(hipEventRecord(sp, stream->handle()));
                ROCMINFER_HIP_CHECK(hipEventSynchronize(sp));
                ROCMINFER_HIP_CHECK(hipEventElapsedTime(&ms, st, sp));
                pp_ms += ms / nm;
            }
            ROCMINFER_HIP_CHECK(hipEventDestroy(st));
            ROCMINFER_HIP_CHECK(hipEventDestroy(sp));
            nt_ms /= rounds; pp_ms /= rounds;
            std::printf("COLD 8192x2048 x%d: NT4 %.4f ms | prepacked_dense %.4f ms (%.3fx)\n",
                        nm, nt_ms, pp_ms, nt_ms / pp_ms);
        }
        std::puts("Q8_0 dense default-NT4/NT8/NT16 parity PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
}
