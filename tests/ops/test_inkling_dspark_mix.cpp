#include "core/device.h"
#include "core/hip_check.h"
#include "ops/inkling2_kernels.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace rocminfer;

int main() {
    constexpr int H = 259;
    constexpr int Taps = 3;
    constexpr int Contexts = 2;
    constexpr int Tokens = 3;
    constexpr int RingSlots = 5;
    constexpr int Pos0 = 7;
    constexpr int RingBegin = 1;
    constexpr float Eps = 1e-6f;

    std::array<std::vector<float>, Taps> taps;
    for (int j = 0; j < Taps; ++j) {
        taps[static_cast<std::size_t>(j)].resize(static_cast<std::size_t>(Tokens) * H);
        for (int i = 0; i < Tokens * H; ++i)
            taps[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] =
                0.2f * static_cast<float>(j + 1) + 0.001f * static_cast<float>(i % 31) -
                0.003f * static_cast<float>(i / H);
    }
    std::vector<float> mix(static_cast<std::size_t>(Contexts + 1) * H * Taps);
    std::array<std::vector<float>, Contexts + 1> norms;
    for (int m = 0; m <= Contexts; ++m) {
        norms[static_cast<std::size_t>(m)].resize(H);
        for (int d = 0; d < H; ++d) {
            norms[static_cast<std::size_t>(m)][static_cast<std::size_t>(d)] =
                0.8f + 0.03f * static_cast<float>((m + d) % 9);
            for (int j = 0; j < Taps; ++j)
                mix[(static_cast<std::size_t>(m) * H + d) * Taps + j] =
                    0.05f * static_cast<float>(1 + m + j) +
                    0.002f * static_cast<float>((d * (j + 3) + m) % 17);
        }
    }

    Device device;
    auto stream = device.create_stream();
    std::array<DeviceBuffer, Taps> tap_dev;
    for (int j = 0; j < Taps; ++j) {
        tap_dev[static_cast<std::size_t>(j)] = DeviceBuffer::allocate(
            static_cast<std::size_t>(Tokens) * H * sizeof(float), "dspark_test_tap");
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(
            tap_dev[static_cast<std::size_t>(j)].data(),
            taps[static_cast<std::size_t>(j)].data(),
            static_cast<std::size_t>(Tokens) * H * sizeof(float), hipMemcpyHostToDevice,
            stream->handle()));
    }
    DeviceBuffer mix_dev = DeviceBuffer::allocate(mix.size() * sizeof(float), "dspark_test_mix");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(mix_dev.data(), mix.data(), mix.size() * sizeof(float),
                                      hipMemcpyHostToDevice, stream->handle()));
    std::array<DeviceBuffer, Contexts + 1> norm_dev;
    for (int m = 0; m <= Contexts; ++m) {
        norm_dev[static_cast<std::size_t>(m)] =
            DeviceBuffer::allocate(H * sizeof(float), "dspark_test_norm");
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(
            norm_dev[static_cast<std::size_t>(m)].data(),
            norms[static_cast<std::size_t>(m)].data(), H * sizeof(float),
            hipMemcpyHostToDevice, stream->handle()));
    }
    const std::size_t out_elems = static_cast<std::size_t>(Contexts + 1) * Tokens * H;
    DeviceBuffer out_dev = DeviceBuffer::allocate(out_elems * sizeof(float), "dspark_test_out");
    std::vector<float> ring(static_cast<std::size_t>(RingSlots) * H, -7.0f);
    DeviceBuffer ring_dev = DeviceBuffer::allocate(ring.size() * sizeof(float), "dspark_test_ring");
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(ring_dev.data(), ring.data(), ring.size() * sizeof(float),
                                      hipMemcpyHostToDevice, stream->handle()));

    ops::inkling2::DSparkMixArgs args;
    for (int j = 0; j < Taps; ++j)
        args.taps[j] = tap_dev[static_cast<std::size_t>(j)].as<float>();
    for (int m = 0; m <= Contexts; ++m)
        args.norm[m] = norm_dev[static_cast<std::size_t>(m)].as<float>();
    args.mix = mix_dev.as<float>();
    args.tap_count = Taps;
    args.context_count = Contexts;
    args.tokens = Tokens;
    args.hidden = H;
    args.pos0 = Pos0;
    args.ring_slots = RingSlots;
    args.ring_begin = RingBegin;
    args.eps = Eps;
    args.out = out_dev.as<float>();
    args.ring = ring_dev.as<float>();
    double max_abs = 0.0;
    for (int normalize_taps = 0; normalize_taps <= 1; ++normalize_taps) {
        args.normalize_taps = normalize_taps != 0;
        ops::inkling2::ds_mix_f32(args, stream->handle());
        stream->synchronize();
        std::vector<float> got(out_elems);
        ROCMINFER_HIP_CHECK(hipMemcpy(got.data(), out_dev.data(), got.size() * sizeof(float),
                                      hipMemcpyDeviceToHost));
        ROCMINFER_HIP_CHECK(hipMemcpy(ring.data(), ring_dev.data(), ring.size() * sizeof(float),
                                      hipMemcpyDeviceToHost));
        for (int m = 0; m <= Contexts; ++m) {
            for (int t = 0; t < Tokens; ++t) {
                std::vector<float> raw(H);
                double ss = 0.0;
                std::array<float, Taps> tap_inv{};
                if (normalize_taps) {
                    for (int j = 0; j < Taps; ++j) {
                        double tap_ss = 0.0;
                        for (int d = 0; d < H; ++d) {
                            const float x = taps[static_cast<std::size_t>(j)]
                                                [static_cast<std::size_t>(t) * H + d];
                            tap_ss += static_cast<double>(x) * x;
                        }
                        tap_inv[static_cast<std::size_t>(j)] =
                            1.0f / std::sqrt(static_cast<float>(tap_ss / H) + Eps);
                    }
                }
                for (int d = 0; d < H; ++d) {
                    float x = 0.0f;
                    for (int j = 0; j < Taps; ++j)
                        x += mix[(static_cast<std::size_t>(m) * H + d) * Taps + j] *
                             taps[static_cast<std::size_t>(j)]
                                 [static_cast<std::size_t>(t) * H + d] *
                             (normalize_taps ? tap_inv[static_cast<std::size_t>(j)] : 1.0f);
                    raw[static_cast<std::size_t>(d)] = x;
                    ss += static_cast<double>(x) * x;
                }
                const float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + Eps);
                const std::size_t base = (static_cast<std::size_t>(m) * Tokens + t) * H;
                for (int d = 0; d < H; ++d) {
                    const float expected = raw[static_cast<std::size_t>(d)] * inv *
                                           norms[static_cast<std::size_t>(m)][static_cast<std::size_t>(d)];
                    const double err = std::fabs(static_cast<double>(got[base + d] - expected));
                    if (err > max_abs) max_abs = err;
                    if (err > 2e-5) {
                        std::fprintf(stderr,
                                     "dspark mix mismatch normalize=%d m=%d t=%d d=%d got=%.9g expected=%.9g\n",
                                     normalize_taps, m, t, d, got[base + d], expected);
                        return 1;
                    }
                    if (m == Contexts && t >= RingBegin) {
                        const std::size_t ring_at =
                            static_cast<std::size_t>((Pos0 + t) % RingSlots) * H + d;
                        if (std::fabs(ring[ring_at] - expected) > 2e-5f) {
                            std::fprintf(stderr, "dspark ring mismatch normalize=%d t=%d d=%d\n",
                                         normalize_taps, t, d);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    std::printf("DSpark per-channel mix oracle passed max_abs=%.3g\n", max_abs);
    return 0;
}
