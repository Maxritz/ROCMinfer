// Correctness oracle for Neutrino's packed 3/4/5-bit native-float matrix path.
#include "core/device.h"
#include "core/hip_check.h"
#include "ops/inkling2_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace rocminfer;

namespace {

bool run_case(int bits, int group) {
    constexpr int rows = 64;
    constexpr int cols = 256;
    const int groups = cols / group;
    constexpr int tokens = 2;
    const int n_words = 16 + group * bits;
    std::mt19937 rng(static_cast<unsigned>(0x4e4600 + bits * 17 + group));
    std::uniform_int_distribution<int> qv(-127, 127);
    std::uniform_int_distribution<int> av(-31, 31);
    std::uniform_real_distribution<float> sc(0.002f, 0.02f);
    std::uniform_int_distribution<std::uint32_t> u32;

    std::vector<std::uint32_t> table(1347, 0);
    const int table_base = bits == 3 ? 0 : bits == 4 ? 64 : 320;
    for (int c = 0; c < (1 << (2 * bits)); ++c) {
        const auto b0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(qv(rng)));
        const auto b1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(qv(rng)));
        table[static_cast<std::size_t>(table_base + c)] =
            std::uint32_t(b0) | (std::uint32_t(b1) << 8);
    }
    const float norm = 0.75f;
    std::memcpy(&table[static_cast<std::size_t>(1344 + bits - 3)], &norm, sizeof(norm));

    const std::size_t data_words = static_cast<std::size_t>(rows / 32) * groups * n_words * 32;
    std::vector<std::uint32_t> data(data_words);
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = u32(rng);
    for (int rb = 0; rb < rows / 32; ++rb) {
        for (int g = 0; g < groups; ++g) {
            std::uint32_t* base = data.data() +
                (static_cast<std::size_t>(rb) * groups + g) * n_words * 32;
            for (int r = 0; r < 32; ++r) {
                reinterpret_cast<std::uint16_t*>(base)[r] = 0x3c00u; // FP16 1.0
            }
        }
    }

    std::vector<float> xscale(static_cast<std::size_t>(tokens) * (cols / 128));
    std::vector<std::int8_t> x(static_cast<std::size_t>(tokens) * cols);
    for (float& s : xscale) s = sc(rng);
    for (auto& v : x) v = static_cast<std::int8_t>(av(rng));

    std::vector<float> expected(static_cast<std::size_t>(tokens) * rows, 0.0f);
    const std::uint32_t* pair_table = table.data() + table_base;
    for (int t = 0; t < tokens; ++t) {
        for (int r = 0; r < rows; ++r) {
            float acc = 0.0f;
            for (int g = 0; g < groups; ++g) {
                const std::size_t base =
                    (static_cast<std::size_t>(r / 32) * groups + g) * n_words * 32;
                const std::uint32_t* words = data.data() + base;
                int sum = 0;
                for (int i = 0; i < group; i += 2) {
                    const int pos = i * bits;
                    const int wi = pos / 32;
                    const int shift = pos % 32;
                    std::uint64_t code = words[16 + static_cast<std::size_t>(wi) * 32 + r % 32];
                    if (shift + 2 * bits > 32)
                        code |= std::uint64_t(words[16 + static_cast<std::size_t>(wi + 1) * 32 +
                                                        r % 32]) << 32;
                    const std::uint32_t packed = pair_table[(code >> shift) &
                                                             ((1u << (2 * bits)) - 1u)];
                    const int w0 = static_cast<std::int8_t>(packed & 0xffu);
                    const int w1 = static_cast<std::int8_t>((packed >> 8) & 0xffu);
                    const int xi = t * cols + g * group + i;
                    sum += w0 * int(x[static_cast<std::size_t>(xi)]) +
                           w1 * int(x[static_cast<std::size_t>(xi + 1)]);
                }
                const int activation_group = g * group / 128;
                acc += float(sum) *
                       xscale[static_cast<std::size_t>(t * (cols / 128) + activation_group)] *
                       norm;
            }
            expected[static_cast<std::size_t>(t * rows + r)] = acc;
        }
    }

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer dd = DeviceBuffer::allocate(data.size() * sizeof(std::uint32_t), "nf_data");
    DeviceBuffer td = DeviceBuffer::allocate(table.size() * sizeof(std::uint32_t), "nf_table");
    DeviceBuffer sd = DeviceBuffer::allocate(xscale.size() * sizeof(float), "nf_scales");
    DeviceBuffer xd = DeviceBuffer::allocate(x.size() * sizeof(std::int8_t), "nf_activation");
    DeviceBuffer od = DeviceBuffer::allocate(expected.size() * sizeof(float), "nf_output");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(dd.data(), data.data(), data.size() * sizeof(std::uint32_t),
                                       hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(td.data(), table.data(), table.size() * sizeof(std::uint32_t),
                                       hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(sd.data(), xscale.data(), xscale.size() * sizeof(float),
                                       hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(xd.data(), x.data(), x.size() * sizeof(std::int8_t),
                                       hipMemcpyHostToDevice, stream->handle()));
    ops::inkling2::nf_matmul_i8(dd.as<std::uint32_t>(), td.as<std::uint32_t>(), sd.as<float>(),
                                 xd.as<std::int8_t>(), n_words, groups, rows, cols, tokens,
                                 od.as<float>(), stream->handle());
    std::vector<float> actual(expected.size());
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(actual.data(), od.data(), actual.size() * sizeof(float),
                                       hipMemcpyDeviceToHost, stream->handle()));
    ROCMINFER_HIP_CHECK(hipStreamSynchronize(stream->handle()));

    float max_abs = 0.0f;
    for (std::size_t i = 0; i < expected.size(); ++i)
        max_abs = std::max(max_abs, std::abs(actual[i] - expected[i]));
    std::printf("Neutrino NF%d group=%d matmul max_abs=%.7g %s\n", bits, group, max_abs,
                max_abs < 1e-4f ? "PASS" : "FAIL");
    return max_abs < 1e-4f;
}

bool run_rotation_case(int cols, int nq) {
    constexpr int tokens = 2;
    const int nh = cols / nq;
    std::mt19937 rng(static_cast<unsigned>(0x524f5400 + cols));
    std::uniform_real_distribution<float> values(-0.8f, 0.8f);
    std::vector<float> x(static_cast<std::size_t>(tokens) * cols);
    std::vector<float> sign(static_cast<std::size_t>(cols));
    std::vector<float> q(static_cast<std::size_t>(nq) * nq, 0.0f);
    for (float& v : x) v = values(rng);
    for (int i = 0; i < cols; ++i) sign[static_cast<std::size_t>(i)] = (i & 2) ? -1.0f : 1.0f;
    for (int i = 0; i < nq; ++i)
        q[static_cast<std::size_t>(i * nq + (i + 1) % nq)] = (i & 1) ? -1.0f : 1.0f;

    std::vector<float> expected_scales(static_cast<std::size_t>(tokens) * cols / 128);
    std::vector<std::int8_t> expected_q(static_cast<std::size_t>(tokens) * cols);
    for (int t = 0; t < tokens; ++t) {
        std::vector<float> y(static_cast<std::size_t>(cols));
        for (int i = 0; i < cols; ++i)
            y[static_cast<std::size_t>(i)] = x[static_cast<std::size_t>(t * cols + i)] *
                                             sign[static_cast<std::size_t>(i)];
        int len = 1;
        if ((31 - __builtin_clz(static_cast<unsigned>(nh))) & 1) {
            for (int i = 0; i < cols / 2; ++i) {
                const float a = y[static_cast<std::size_t>(2 * i)];
                const float b = y[static_cast<std::size_t>(2 * i + 1)];
                y[static_cast<std::size_t>(2 * i)] = a + b;
                y[static_cast<std::size_t>(2 * i + 1)] = a - b;
            }
            len = 2;
        }
        for (; len < nh; len *= 4) {
            for (int i = 0; i < cols / 4; ++i) {
                const int j = ((i & ~(len - 1)) << 2) | (i & (len - 1));
                const float a = y[static_cast<std::size_t>(j)];
                const float b = y[static_cast<std::size_t>(j + len)];
                const float c = y[static_cast<std::size_t>(j + 2 * len)];
                const float d = y[static_cast<std::size_t>(j + 3 * len)];
                const float s0 = a + b, d0 = a - b, s1 = c + d, d1 = c - d;
                y[static_cast<std::size_t>(j)] = s0 + s1;
                y[static_cast<std::size_t>(j + len)] = d0 + d1;
                y[static_cast<std::size_t>(j + 2 * len)] = s0 - s1;
                y[static_cast<std::size_t>(j + 3 * len)] = d0 - d1;
            }
        }
        const float inv_h = 1.0f / std::sqrt(static_cast<float>(nh));
        const std::vector<float> hadamard = y;
        for (int j = 0; j < nh; ++j) {
            for (int i = 0; i < nq; ++i) {
                float sum = 0.0f;
                for (int k = 0; k < nq; ++k)
                    sum += q[static_cast<std::size_t>(i * nq + k)] *
                           hadamard[static_cast<std::size_t>(k * nh + j)] * inv_h;
                y[static_cast<std::size_t>(i * nh + j)] = sum;
            }
        }
        for (int g = 0; g < cols / 128; ++g) {
            float peak = 0.0f;
            for (int i = 0; i < 128; ++i)
                peak = std::max(peak, std::abs(y[static_cast<std::size_t>(g * 128 + i)]));
            const float scale = peak / 127.0f;
            expected_scales[static_cast<std::size_t>(t * cols / 128 + g)] = scale;
            for (int i = 0; i < 128; ++i) {
                const float v = y[static_cast<std::size_t>(g * 128 + i)];
                const int qv = scale > 0 ? static_cast<int>(std::nearbyint(v / scale)) : 0;
                expected_q[static_cast<std::size_t>(t * cols + g * 128 + i)] =
                    static_cast<std::int8_t>(std::clamp(qv, -127, 127));
            }
        }
    }

    Device device;
    auto stream = device.create_stream();
    DeviceBuffer xd = DeviceBuffer::allocate(x.size() * sizeof(float), "nf_rot_x");
    DeviceBuffer sign_d = DeviceBuffer::allocate(sign.size() * sizeof(float), "nf_rot_sign");
    DeviceBuffer qd = DeviceBuffer::allocate(q.size() * sizeof(float), "nf_rot_q");
    DeviceBuffer sd = DeviceBuffer::allocate(expected_scales.size() * sizeof(float), "nf_rot_scales");
    DeviceBuffer yd = DeviceBuffer::allocate(expected_q.size() * sizeof(std::int8_t), "nf_rot_quant");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(xd.data(), x.data(), x.size() * sizeof(float),
                                       hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(sign_d.data(), sign.data(), sign.size() * sizeof(float),
                                       hipMemcpyHostToDevice, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(qd.data(), q.data(), q.size() * sizeof(float),
                                       hipMemcpyHostToDevice, stream->handle()));
    ops::inkling2::nf_rotate_quant_f32(xd.as<float>(), sign_d.as<float>(), qd.as<float>(),
                                        cols, nq, tokens, sd.as<float>(), yd.as<std::int8_t>(),
                                        stream->handle());
    std::vector<float> actual_scales(expected_scales.size());
    std::vector<std::int8_t> actual_q(expected_q.size());
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(actual_scales.data(), sd.data(),
                                       actual_scales.size() * sizeof(float),
                                       hipMemcpyDeviceToHost, stream->handle()));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(actual_q.data(), yd.data(),
                                       actual_q.size() * sizeof(std::int8_t),
                                       hipMemcpyDeviceToHost, stream->handle()));
    ROCMINFER_HIP_CHECK(hipStreamSynchronize(stream->handle()));
    float max_scale_error = 0.0f;
    int q_mismatches = 0;
    for (std::size_t i = 0; i < expected_scales.size(); ++i)
        max_scale_error = std::max(max_scale_error,
                                   std::abs(actual_scales[i] - expected_scales[i]));
    for (std::size_t i = 0; i < expected_q.size(); ++i)
        q_mismatches += actual_q[i] != expected_q[i];
    const bool ok = max_scale_error < 1e-6f && q_mismatches == 0;
    std::printf("Neutrino rotate cols=%d q=%d scale_err=%.7g q_mismatches=%d %s\n",
                cols, nq, max_scale_error, q_mismatches, ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main() {
    bool ok = true;
    ok = run_case(3, 128) && ok;
    ok = run_case(4, 128) && ok;
    ok = run_case(5, 64) && ok;
    ok = run_case(5, 128) && ok;
    ok = run_rotation_case(2304, 9) && ok;
    ok = run_rotation_case(3072, 3) && ok;
    return ok ? 0 : 1;
}
