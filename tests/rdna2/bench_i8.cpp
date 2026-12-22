// Isolated RDNA2 int8-activation GEMM/MoE benchmark for the Gemma 4 class shapes.
// Measures the production GGML-format kernels (DOT4 A8 route) on warm VRAM with the
// stored IQ2_XS/IQ4_NL/Q5_K/Q6_K/Q8_0 block layouts. Usage:
//   ninfer_rdna2_bench_i8 [dense|moe|all] [tokens]
#include "rdna2/core/device.h"
#include "rdna2/core/hip_check.h"
#include "rdna2/ops/ggml_kernels.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

using namespace ninfer::rdna2;

namespace {

constexpr std::uint32_t kQ8_0 = 8, kQ5_K = 13, kQ6_K = 14, kIQ2_XS = 17, kIQ4_NL = 20;

std::uint64_t row_bytes_of(std::uint32_t type, int k) {
    switch (type) {
    case kQ8_0: return std::uint64_t(k >> 5) * 34ull;
    case kQ5_K: return std::uint64_t(k >> 8) * 176ull;
    case kQ6_K: return std::uint64_t(k >> 8) * 210ull;
    case kIQ2_XS: return std::uint64_t(k >> 8) * 74ull;
    case kIQ4_NL: return std::uint64_t(k >> 5) * 18ull;
    default: return 0;
    }
}

std::vector<float> make_floats(std::size_t n, float scale = 0.1f) {
    std::vector<float> v(n);
    std::uint32_t s = 0x12345678u;
    for (std::size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = (float(std::int32_t(s)) / 2147483648.0f) * scale;
    }
    return v;
}

struct Timer {
    hipEvent_t e0{}, e1{};
    explicit Timer(hipStream_t s) {
        NINFER_HIP_CHECK(hipEventCreate(&e0));
        NINFER_HIP_CHECK(hipEventCreate(&e1));
    }
    ~Timer() {
        hipEventDestroy(e0);
        hipEventDestroy(e1);
    }
    double time_ms(hipStream_t s, int reps, const std::function<void()>& fn) {
        fn();
        NINFER_HIP_CHECK(hipStreamSynchronize(s));
        NINFER_HIP_CHECK(hipEventRecord(e0, s));
        for (int r = 0; r < reps; ++r) fn();
        NINFER_HIP_CHECK(hipEventRecord(e1, s));
        NINFER_HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0.0f;
        NINFER_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        return ms / reps;
    }
};

} // namespace

int main(int argc, char** argv) {
    try {
        const char* mode = argc > 1 ? argv[1] : "all";
        const int tok_arg = argc > 2 ? std::atoi(argv[2]) : 512;
        const int tokens = std::max(9, tok_arg);
        Device device;
        auto stream = device.create_stream();
        const hipStream_t s = stream->handle();
        std::printf("device=%s cu=%d tokens=%d\n", device.facts().name.c_str(),
                    device.facts().compute_units, tokens);
        Timer timer(s);
        // Device scratch for quantized activations / output is sized per case.
        DeviceBuffer x_dev, xq_dev, sx_dev, sq_dev;
        if (std::strcmp(mode, "decode") == 0 || std::strcmp(mode, "stream") == 0) {
            // Exact single-token decode layout used by the runtime: 8 active routes, each its
            // own expert slot (n_experts=8), counts=1, offsets=j, gate and up in distinct
            // tensors, max_count=1, x_row_ids=nullptr. Timed with distinct weight buffers so
            // the measured bytes match real VRAM traffic. `stream` cycles 30 layers over all
            // 128 expert slices (544 MB/pass) so the 96 MB Infinity Cache cannot hide VRAM
            // latency, matching real end-to-end decode weight streaming.
            constexpr int kActive = 8, kRows = 704, kH = 2816, kEF = 704;
            const int experts[kActive] = {0, 7, 13, 29, 44, 71, 93, 120};
            const std::uint64_t gu_slice = std::uint64_t(kRows) * row_bytes_of(kIQ2_XS, kH);
            const std::uint64_t dn_slice = std::uint64_t(kH) * row_bytes_of(kIQ4_NL, kEF);
            DeviceBuffer wg = DeviceBuffer::allocate(static_cast<std::size_t>(gu_slice * 128), "wg");
            DeviceBuffer wu = DeviceBuffer::allocate(static_cast<std::size_t>(gu_slice * 128), "wu");
            DeviceBuffer wd = DeviceBuffer::allocate(static_cast<std::size_t>(dn_slice * 128), "wd");
            NINFER_HIP_CHECK(hipMemsetAsync(wg.data(), 0x11, static_cast<std::size_t>(gu_slice * 128), s));
            NINFER_HIP_CHECK(hipMemsetAsync(wu.data(), 0x22, static_cast<std::size_t>(gu_slice * 128), s));
            NINFER_HIP_CHECK(hipMemsetAsync(wd.data(), 0x33, static_cast<std::size_t>(dn_slice * 128), s));
            std::vector<const void*> gp(kActive), up(kActive), dp(kActive);
            for (int j = 0; j < kActive; ++j) {
                const int e = experts[j];
                gp[j] = static_cast<const std::uint8_t*>(wg.data()) + gu_slice * e;
                up[j] = static_cast<const std::uint8_t*>(wu.data()) + gu_slice * e;
                dp[j] = static_cast<const std::uint8_t*>(wd.data()) + dn_slice * e;
            }
            DeviceBuffer gp_d = DeviceBuffer::allocate(sizeof(void*) * kActive, "gp");
            DeviceBuffer up_d = DeviceBuffer::allocate(sizeof(void*) * kActive, "up");
            DeviceBuffer dp_d = DeviceBuffer::allocate(sizeof(void*) * kActive, "dp");
            NINFER_HIP_CHECK(hipMemcpyAsync(gp_d.data(), gp.data(), sizeof(void*) * kActive,
                                            hipMemcpyHostToDevice, s));
            NINFER_HIP_CHECK(hipMemcpyAsync(up_d.data(), up.data(), sizeof(void*) * kActive,
                                            hipMemcpyHostToDevice, s));
            NINFER_HIP_CHECK(hipMemcpyAsync(dp_d.data(), dp.data(), sizeof(void*) * kActive,
                                            hipMemcpyHostToDevice, s));
            std::vector<std::int32_t> counts(kActive, 1), offsets(kActive, 0);
            for (int j = 0; j < kActive; ++j) offsets[j] = j;
            DeviceBuffer c_d = DeviceBuffer::allocate(sizeof(int) * kActive, "c");
            DeviceBuffer o_d = DeviceBuffer::allocate(sizeof(int) * kActive, "o");
            NINFER_HIP_CHECK(hipMemcpyAsync(c_d.data(), counts.data(), sizeof(int) * kActive,
                                            hipMemcpyHostToDevice, s));
            NINFER_HIP_CHECK(hipMemcpyAsync(o_d.data(), offsets.data(), sizeof(int) * kActive,
                                            hipMemcpyHostToDevice, s));
            auto xh = make_floats(std::size_t(kH));
            x_dev = DeviceBuffer::allocate(std::size_t(kH) * 4, "x");
            NINFER_HIP_CHECK(hipMemcpyAsync(x_dev.data(), xh.data(), std::size_t(kH) * 4,
                                            hipMemcpyHostToDevice, s));
            xq_dev = DeviceBuffer::allocate(std::size_t(kH), "xq");
            sx_dev = DeviceBuffer::allocate(std::size_t(kH / 32) * 4, "sx");
            sq_dev = DeviceBuffer::allocate(std::size_t(kH / 32) * 4, "sq");
            ops::ggml::quantize_x_i8_f32(x_dev.as<float>(), 1, kH, xq_dev.as<std::int8_t>(),
                                         sx_dev.as<float>(), sq_dev.as<std::int32_t>(), s);
            DeviceBuffer gate_out = DeviceBuffer::allocate(std::size_t(kActive) * kRows * 4, "gate_out");
            DeviceBuffer gxq = DeviceBuffer::allocate(std::size_t(kActive) * kEF, "gxq");
            DeviceBuffer gsx = DeviceBuffer::allocate(std::size_t(kActive) * (kEF / 32) * 4, "gsx");
            DeviceBuffer gsq = DeviceBuffer::allocate(std::size_t(kActive) * (kEF / 32) * 4, "gsq");
            auto gxh = make_floats(std::size_t(kActive) * kEF, 0.2f);
            DeviceBuffer gx = DeviceBuffer::allocate(std::size_t(kActive) * kEF * 4, "gx");
            NINFER_HIP_CHECK(hipMemcpyAsync(gx.data(), gxh.data(),
                                            std::size_t(kActive) * kEF * 4,
                                            hipMemcpyHostToDevice, s));
            ops::ggml::quantize_x_i8_f32(gx.as<float>(), kActive, kEF, gxq.as<std::int8_t>(),
                                         gsx.as<float>(), gsq.as<std::int32_t>(), s);
            DeviceBuffer down_out = DeviceBuffer::allocate(std::size_t(kActive) * kH * 4, "down_out");
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            const bool stream = std::strcmp(mode, "stream") == 0;
            constexpr int kLayers = 30;
            std::vector<DeviceBuffer> gp_l, up_l, dp_l;
            if (stream) {
                gp_l.resize(kLayers);
                up_l.resize(kLayers);
                dp_l.resize(kLayers);
                for (int l = 0; l < kLayers; ++l) {
                    gp_l[l] = DeviceBuffer::allocate(sizeof(void*) * kActive, "gpl");
                    up_l[l] = DeviceBuffer::allocate(sizeof(void*) * kActive, "upl");
                    dp_l[l] = DeviceBuffer::allocate(sizeof(void*) * kActive, "dpl");
                    std::vector<const void*> gph(kActive), uph(kActive), dph(kActive);
                    for (int j = 0; j < kActive; ++j) {
                        const int e = (experts[j] + l * 17 + j * 3) & 127;
                        gph[j] = static_cast<const std::uint8_t*>(wg.data()) + gu_slice * e;
                        uph[j] = static_cast<const std::uint8_t*>(wu.data()) + gu_slice * e;
                        dph[j] = static_cast<const std::uint8_t*>(wd.data()) + dn_slice * e;
                    }
                    NINFER_HIP_CHECK(hipMemcpyAsync(gp_l[l].data(), gph.data(),
                                                    sizeof(void*) * kActive,
                                                    hipMemcpyHostToDevice, s));
                    NINFER_HIP_CHECK(hipMemcpyAsync(up_l[l].data(), uph.data(),
                                                    sizeof(void*) * kActive,
                                                    hipMemcpyHostToDevice, s));
                    NINFER_HIP_CHECK(hipMemcpyAsync(dp_l[l].data(), dph.data(),
                                                    sizeof(void*) * kActive,
                                                    hipMemcpyHostToDevice, s));
                }
                NINFER_HIP_CHECK(hipStreamSynchronize(s));
            }
            const int reps = stream ? 12 : 200;
            double ms_gu = 0.0, ms_dn = 0.0;
            if (stream) {
                const double pass_gu = timer.time_ms(s, reps, [&] {
                    for (int l = 0; l < kLayers; ++l) {
                        const bool ok = ops::ggml::grouped_moe_gate_up_geglu_i8_f32(
                            kIQ2_XS,
                            reinterpret_cast<const void* const*>(gp_l[l].data()),
                            reinterpret_cast<const void* const*>(up_l[l].data()),
                            c_d.as<std::int32_t>(), o_d.as<std::int32_t>(), kActive, kRows,
                            kH, xq_dev.as<std::int8_t>(), sx_dev.as<float>(),
                            sq_dev.as<std::int32_t>(), 1, 1, nullptr, kRows,
                            gate_out.as<float>(), s, false);
                        if (!ok) std::fprintf(stderr, "grouped gate_up rejected\n");
                    }
                });
                const double pass_dn = timer.time_ms(s, reps, [&] {
                    for (int l = 0; l < kLayers; ++l) {
                        const bool ok = ops::ggml::grouped_moe_down_i8_f32(
                            kIQ4_NL,
                            reinterpret_cast<const void* const*>(dp_l[l].data()),
                            c_d.as<std::int32_t>(), o_d.as<std::int32_t>(), kActive, kH, kEF,
                            gxq.as<std::int8_t>(), gsx.as<float>(),
                            gsq.as<std::int32_t>(), 1, down_out.as<float>(), kH, s, false);
                        if (!ok) std::fprintf(stderr, "grouped down rejected\n");
                    }
                });
                ms_gu = pass_gu / kLayers;
                ms_dn = pass_dn / kLayers;
            } else {
                ms_gu = timer.time_ms(s, reps, [&] {
                    const bool ok = ops::ggml::grouped_moe_gate_up_geglu_i8_f32(
                        kIQ2_XS, reinterpret_cast<const void* const*>(gp_d.data()),
                        reinterpret_cast<const void* const*>(up_d.data()),
                        c_d.as<std::int32_t>(), o_d.as<std::int32_t>(), kActive, kRows, kH,
                        xq_dev.as<std::int8_t>(), sx_dev.as<float>(),
                        sq_dev.as<std::int32_t>(), 1, 1, nullptr, kRows,
                        gate_out.as<float>(), s, false);
                    if (!ok) std::fprintf(stderr, "grouped gate_up rejected\n");
                });
                ms_dn = timer.time_ms(s, reps, [&] {
                    const bool ok = ops::ggml::grouped_moe_down_i8_f32(
                        kIQ4_NL, reinterpret_cast<const void* const*>(dp_d.data()),
                        c_d.as<std::int32_t>(), o_d.as<std::int32_t>(), kActive, kH, kEF,
                        gxq.as<std::int8_t>(), gsx.as<float>(), gsq.as<std::int32_t>(), 1,
                        down_out.as<float>(), kH, s, false);
                    if (!ok) std::fprintf(stderr, "grouped down rejected\n");
                });
            }
            const double gu_bytes = 2.0 * kActive * kRows * double(row_bytes_of(kIQ2_XS, kH));
            const double dn_bytes = kActive * kH * double(row_bytes_of(kIQ4_NL, kEF));
            std::printf("%s gate_up ms=%8.4f GB/s=%6.1f  down ms=%8.4f GB/s=%6.1f\n",
                        mode, ms_gu, gu_bytes / (ms_gu * 1e6), ms_dn,
                        dn_bytes / (ms_dn * 1e6));
            return 0;
        }
        const bool do_dense = std::strcmp(mode, "moe") != 0;
        const bool do_moe = std::strcmp(mode, "dense") != 0;
        const bool moe_tiled = std::getenv("NINFER_RDNA2_NO_TILED_MOE") == nullptr;
        const bool dense_tile32 = std::getenv("NINFER_RDNA2_TILE32") != nullptr;
        std::printf("dense_tile=%s moe_tiled=%s\n", dense_tile32 ? "32x32" : "64x32",
                    moe_tiled ? "tiled" : "grouped-legacy");

        if (do_dense) {
            struct DenseCase {
                const char* name;
                std::uint32_t type;
                int rows, k, tokens;
            };
            const std::vector<DenseCase> cases = {
                {"q5k_ffn_gate", kQ5_K, 2112, 2816, tokens},
                {"q5k_ffn_up", kQ5_K, 2112, 2816, tokens},
                {"q5k_attn_q", kQ5_K, 4096, 2816, tokens},
                {"q5k_attn_o", kQ5_K, 2816, 4096, tokens},
                {"q6k_attn_k", kQ6_K, 2048, 2816, tokens},
                {"q6k_attn_v", kQ6_K, 2048, 2816, tokens},
                {"q8_ffn_down", kQ8_0, 2816, 2112, tokens},
                {"q5k_ffn_gate_t102", kQ5_K, 2112, 2816, 102},
                {"q5k_attn_q_t102", kQ5_K, 4096, 2816, 102},
                {"q5k_ffn_gate_t1024", kQ5_K, 2112, 2816, 1024},
            };
            for (const DenseCase& c : cases) {
                if (c.tokens != tokens && (tok_arg != 512)) continue;
                const std::uint64_t rb = row_bytes_of(c.type, c.k);
                const std::uint64_t wb = rb * std::uint64_t(c.rows);
                DeviceBuffer w = DeviceBuffer::allocate(static_cast<std::size_t>(wb), "w");
                NINFER_HIP_CHECK(hipMemsetAsync(w.data(), 0x3c, static_cast<std::size_t>(wb), s));
                const int tk = c.tokens;
                auto xh = make_floats(std::size_t(tk) * c.k);
                x_dev = DeviceBuffer::allocate(std::size_t(tk) * c.k * 4, "x");
                NINFER_HIP_CHECK(hipMemcpyAsync(x_dev.data(), xh.data(),
                                                std::size_t(tk) * c.k * 4,
                                                hipMemcpyHostToDevice, s));
                xq_dev = DeviceBuffer::allocate(std::size_t(tk) * c.k, "xq");
                sx_dev = DeviceBuffer::allocate(std::size_t(tk) * (c.k / 32) * 4, "sx");
                sq_dev = DeviceBuffer::allocate(std::size_t(tk) * (c.k / 32) * 4, "sq");
                DeviceBuffer out = DeviceBuffer::allocate(std::size_t(tk) * c.rows * 4, "out");
                ops::ggml::quantize_x_i8_f32(x_dev.as<float>(), tk, c.k, xq_dev.as<std::int8_t>(),
                                             sx_dev.as<float>(), sq_dev.as<std::int32_t>(), s);
                NINFER_HIP_CHECK(hipStreamSynchronize(s));
                const int reps = c.tokens >= 1024 ? 3 : 5;
                double ms = timer.time_ms(s, reps, [&] {
                    const bool ok = ops::ggml::matmul_i8_dense_f32(
                        c.type, w.data(), c.rows, c.k, xq_dev.as<std::int8_t>(), nullptr,
                        sx_dev.as<float>(), nullptr, sq_dev.as<std::int32_t>(), nullptr, tk,
                        c.rows, out.as<float>(), s);
                    if (!ok) std::fprintf(stderr, "dense call rejected\n");
                });
                const double flops = 2.0 * c.rows * c.k * double(tk);
                std::printf("%-20s type=%2u rows=%4d k=%4d T=%4d ms=%8.3f TF/s=%6.2f GB/s=%6.1f\n",
                            c.name, c.type, c.rows, c.k, tk, ms, flops / (ms * 1e9),
                            double(wb) / (ms * 1e6));
            }
        }

        if (do_moe) {
            constexpr int kExperts = 128, kRows = 704, kH = 2816, kEF = 704;
            const int routes = tokens * 8;
            const std::uint64_t gu_rb = row_bytes_of(kIQ2_XS, kH);
            const std::uint64_t gu_slice = std::uint64_t(kRows) * gu_rb;
            const std::uint64_t dn_rb = row_bytes_of(kIQ4_NL, kEF);
            const std::uint64_t dn_slice = std::uint64_t(kH) * dn_rb;
            DeviceBuffer wg = DeviceBuffer::allocate(static_cast<std::size_t>(gu_slice * kExperts), "wg");
            DeviceBuffer wd = DeviceBuffer::allocate(static_cast<std::size_t>(dn_slice * kExperts), "wd");
            NINFER_HIP_CHECK(hipMemsetAsync(wg.data(), 0x5a,
                                            static_cast<std::size_t>(gu_slice * kExperts), s));
            NINFER_HIP_CHECK(hipMemsetAsync(wd.data(), 0x5a,
                                            static_cast<std::size_t>(dn_slice * kExperts), s));
            std::vector<const void*> gp(kExperts), up(kExperts), dp(kExperts);
            for (int e = 0; e < kExperts; ++e) {
                gp[e] = static_cast<const std::uint8_t*>(wg.data()) + gu_slice * e;
                up[e] = gp[e];
                dp[e] = static_cast<const std::uint8_t*>(wd.data()) + dn_slice * e;
            }
            DeviceBuffer gp_d = DeviceBuffer::allocate(sizeof(void*) * kExperts, "gp");
            DeviceBuffer up_d = DeviceBuffer::allocate(sizeof(void*) * kExperts, "up");
            DeviceBuffer dp_d = DeviceBuffer::allocate(sizeof(void*) * kExperts, "dp");
            NINFER_HIP_CHECK(hipMemcpyAsync(gp_d.data(), gp.data(), sizeof(void*) * kExperts,
                                            hipMemcpyHostToDevice, s));
            NINFER_HIP_CHECK(hipMemcpyAsync(up_d.data(), up.data(), sizeof(void*) * kExperts,
                                            hipMemcpyHostToDevice, s));
            NINFER_HIP_CHECK(hipMemcpyAsync(dp_d.data(), dp.data(), sizeof(void*) * kExperts,
                                            hipMemcpyHostToDevice, s));

            // Match the grouped runtime layout: counts sum to routes, offsets are prefix sums,
            // x_row_ids maps each grouped route slot to a token id in [0, tokens).
            std::vector<std::int32_t> counts(kExperts, 0);
            const int base = routes / kExperts;
            const int extra = routes - base * kExperts;
            for (int e = 0; e < kExperts; ++e) counts[e] = base + (e < extra ? 1 : 0);
            // Common skewed max-count pattern (counts average 32, max around 56).
            if (tokens == 512) {
                for (int e = 0; e < kExperts; ++e) {
                    const int delta = ((e * 37) % 25) - 12;
                    counts[e] = std::max(0, base + delta);
                }
                int sum = 0;
                for (int c : counts) sum += c;
                counts[0] += routes - sum; // keep total routes
            }
            std::vector<std::int32_t> offsets(kExperts, 0);
            int max_count = 0, running = 0;
            for (int e = 0; e < kExperts; ++e) {
                offsets[e] = running;
                running += counts[e];
                max_count = std::max(max_count, counts[e]);
            }
            std::vector<std::int32_t> row_ids(routes);
            for (int r = 0; r < routes; ++r) row_ids[r] = r % tokens;
            DeviceBuffer c_d = DeviceBuffer::allocate(sizeof(int) * kExperts, "c");
            DeviceBuffer o_d = DeviceBuffer::allocate(sizeof(int) * kExperts, "o");
            DeviceBuffer r_d = DeviceBuffer::allocate(sizeof(int) * routes, "r");
            NINFER_HIP_CHECK(hipMemcpyAsync(c_d.data(), counts.data(), sizeof(int) * kExperts,
                                            hipMemcpyHostToDevice, s));
            NINFER_HIP_CHECK(hipMemcpyAsync(o_d.data(), offsets.data(), sizeof(int) * kExperts,
                                            hipMemcpyHostToDevice, s));
            NINFER_HIP_CHECK(hipMemcpyAsync(r_d.data(), row_ids.data(), sizeof(int) * routes,
                                            hipMemcpyHostToDevice, s));

            // Gate/up: x is the token hidden state (H=2816), routes reference tokens.
            const int tk = tokens;
            auto xh = make_floats(std::size_t(tk) * kH);
            x_dev = DeviceBuffer::allocate(std::size_t(tk) * kH * 4, "moe_x");
            NINFER_HIP_CHECK(hipMemcpyAsync(x_dev.data(), xh.data(), std::size_t(tk) * kH * 4,
                                            hipMemcpyHostToDevice, s));
            xq_dev = DeviceBuffer::allocate(std::size_t(tk) * kH, "moe_xq");
            sx_dev = DeviceBuffer::allocate(std::size_t(tk) * (kH / 32) * 4, "moe_sx");
            sq_dev = DeviceBuffer::allocate(std::size_t(tk) * (kH / 32) * 4, "moe_sq");
            ops::ggml::quantize_x_i8_f32(x_dev.as<float>(), tk, kH, xq_dev.as<std::int8_t>(),
                                         sx_dev.as<float>(), sq_dev.as<std::int32_t>(), s);
            DeviceBuffer gate_out = DeviceBuffer::allocate(std::size_t(routes) * kRows * 4, "gate_out");
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            double ms_gu = timer.time_ms(s, 5, [&] {
                const bool ok = ops::ggml::grouped_moe_gate_up_geglu_i8_f32(
                    kIQ2_XS, reinterpret_cast<const void* const*>(gp_d.data()),
                    reinterpret_cast<const void* const*>(up_d.data()),
                    c_d.as<std::int32_t>(), o_d.as<std::int32_t>(), kExperts, kRows, kH,
                    xq_dev.as<std::int8_t>(), sx_dev.as<float>(), sq_dev.as<std::int32_t>(), tk,
                    max_count, r_d.as<std::int32_t>(), kRows, gate_out.as<float>(), s);
                if (!ok) std::fprintf(stderr, "grouped gate_up rejected\n");
            });
            const double gu_flops = 4.0 * kRows * kH * double(routes);
            std::printf("moe_gate_up_geglu   experts=%d routes=%d max_cnt=%d ms=%8.3f TF/s=%6.2f\n",
                        kExperts, routes, max_count, ms_gu, gu_flops / (ms_gu * 1e9));

            // Down: x is the grouped gate output per route (k=704); one grouped row per route.
            const int groutes = routes;
            DeviceBuffer gx = DeviceBuffer::allocate(std::size_t(groutes) * kEF * 4, "gx");
            auto gxh = make_floats(std::size_t(groutes) * kEF, 0.2f);
            NINFER_HIP_CHECK(hipMemcpyAsync(gx.data(), gxh.data(), std::size_t(groutes) * kEF * 4,
                                            hipMemcpyHostToDevice, s));
            DeviceBuffer gxq = DeviceBuffer::allocate(std::size_t(groutes) * kEF, "gxq");
            DeviceBuffer gsx = DeviceBuffer::allocate(std::size_t(groutes) * (kEF / 32) * 4, "gsx");
            DeviceBuffer gsq = DeviceBuffer::allocate(std::size_t(groutes) * (kEF / 32) * 4, "gsq");
            ops::ggml::quantize_x_i8_f32(gx.as<float>(), groutes, kEF, gxq.as<std::int8_t>(),
                                         gsx.as<float>(), gsq.as<std::int32_t>(), s);
            DeviceBuffer down_out = DeviceBuffer::allocate(std::size_t(routes) * kH * 4, "down_out");
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            double ms_dn = timer.time_ms(s, 5, [&] {
                const bool ok = ops::ggml::grouped_moe_down_i8_f32(
                    kIQ4_NL, reinterpret_cast<const void* const*>(dp_d.data()),
                    c_d.as<std::int32_t>(), o_d.as<std::int32_t>(), kExperts, kH, kEF,
                    gxq.as<std::int8_t>(), gsx.as<float>(), gsq.as<std::int32_t>(),
                    max_count, down_out.as<float>(), kH, s);
                if (!ok) std::fprintf(stderr, "grouped down rejected\n");
            });
            const double dn_flops = 2.0 * kH * kEF * double(routes);
            std::printf("moe_down            experts=%d routes=%d max_cnt=%d ms=%8.3f TF/s=%6.2f\n",
                        kExperts, routes, max_count, ms_dn, dn_flops / (ms_dn * 1e9));
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
