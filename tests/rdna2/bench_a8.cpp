// A8 opt-in producer + V_DOT4_I32_I8 linear qualification and benchmark.
#include "rdna2/artifact/gguf.h"
#include "rdna2/core/device.h"
#include "rdna2/core/hip_check.h"
#include "rdna2/models/qwen35/gguf_model.h"
#include "rdna2/ops/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace ninfer::rdna2;
using namespace ninfer::rdna2::models::qwen35;

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    try {
        const char* model_path = argc > 1 ? argv[1] : nullptr;
        const char* out_path = argc > 2 ? argv[2] : "a8_bench.txt";
        if (!model_path) return 2;
        FILE* out = std::fopen(out_path, "w");
        Device device;
        auto stream = device.create_stream();
        hipStream_t s = stream->handle();
        artifact::GgufFile gguf = artifact::parse_gguf_file(model_path);
        GgufQwen35Model model(gguf, device, *stream);
        const LayerWeights& Lg = model.layer(0);
        const LayerWeights& La = model.layer(3);

        const int KMAX = 6144;
        DeviceBuffer xf = DeviceBuffer::allocate(24 * KMAX * 4, "xf");
        DeviceBuffer xh = DeviceBuffer::allocate(24 * KMAX, "xh");
        DeviceBuffer inv = DeviceBuffer::allocate(24 * (KMAX / 32) * 4, "inv");
        DeviceBuffer sums = DeviceBuffer::allocate(24 * (KMAX / 32) * 4, "sums");
        DeviceBuffer flg = DeviceBuffer::allocate(24 * 12 * 4, "flg");
        DeviceBuffer out_exact = DeviceBuffer::allocate(24 * 248320 * 4, "out_exact");
        DeviceBuffer out_fast = DeviceBuffer::allocate(24 * 248320 * 4, "out_fast");
        DeviceBuffer in_f = DeviceBuffer::allocate(24 * KMAX * 4, "inf");
        DeviceBuffer in_bf = DeviceBuffer::allocate(24 * KMAX * 2, "inbf");

        // Random normal activation.
        std::mt19937 rng(123);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> hx(24 * KMAX);
        for (auto& v : hx) v = dist(rng);
        NINFER_HIP_CHECK(hipMemcpyAsync(xf.data(), hx.data(), hx.size() * 4, hipMemcpyHostToDevice, s));
        NINFER_HIP_CHECK(hipMemcpyAsync(in_f.data(), hx.data(), hx.size() * 4, hipMemcpyHostToDevice, s));
        NINFER_HIP_CHECK(hipStreamSynchronize(s));

        struct Shape { const char* name; const TensorView* w; int n; int k; int mode; };
        std::vector<Shape> shapes = {
            {"gdn_qkv", &Lg.attn_qkv, 6144, 2048, 0},
            {"gdn_z", &Lg.attn_gate, 2048, 2048, 1},
            {"gdn_out", &Lg.ssm_out, 2048, 2048, 2},
            {"attn_qg", &La.attn_q, 4096, 2048, 1},
            {"attn_k", &La.attn_k, 512, 2048, 1},
            {"attn_out", &La.attn_output, 2048, 2048, 2},
            {"ffn_gate", &Lg.ffn_gate, 6144, 2048, 0},
            {"ffn_up", &Lg.ffn_up, 6144, 2048, 0},
            {"ffn_down", &Lg.ffn_down, 2048, 6144, 2},
        };
        hipEvent_t e0{}, e1{};
        NINFER_HIP_CHECK(hipEventCreate(&e0));
        NINFER_HIP_CHECK(hipEventCreate(&e1));
        auto time_us = [&](auto fn, int inner) {
            fn();
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            std::vector<double> v;
            for (int r = 0; r < 5; ++r) {
                NINFER_HIP_CHECK(hipEventRecord(e0, s));
                for (int i = 0; i < inner; ++i) fn();
                NINFER_HIP_CHECK(hipEventRecord(e1, s));
                NINFER_HIP_CHECK(hipEventSynchronize(e1));
                float ms = 0; NINFER_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
                v.push_back(ms * 1000.0 / inner);
            }
            return median(v);
        };
        for (int T : {1, 8, 24}) {
            for (const auto& sh : shapes) {
                const TensorView& w = *sh.w;
                // Prep for this k.
                ops::a8_prepare(xf.as<float>(), T, sh.k, xh.as<std::int8_t>(),
                                     inv.as<float>(), sums.as<std::int32_t>(), flg.as<std::int32_t>(), s);
                std::int32_t flags[24 * 12]{};
                const int bb = sh.k / 512;
                NINFER_HIP_CHECK(hipMemcpyAsync(flags, flg.data(), T * bb * 4,
                                                 hipMemcpyDeviceToHost, s));
                NINFER_HIP_CHECK(hipStreamSynchronize(s));
                int bad = 0;
                for (int i = 0; i < T * bb; ++i) bad |= flags[i];
                auto exact_fn = [&] {
                    if (sh.mode == 0)
                        ops::linear_ptq_f32(w.dev, sh.n, sh.k, xf.as<float>(), T,
                                            out_exact.as<float>(), 8, s);
                    else if (sh.mode == 1)
                        ops::linear_ptq_bf16(w.dev, sh.n, sh.k, xf.as<float>(), T,
                                             out_exact.as<std::uint16_t>(), 8, s);
                    else
                        ops::linear_ptq_add_bf16(w.dev, sh.n, sh.k, xf.as<float>(), T,
                                                 out_exact.as<std::uint16_t>(), 8, s);
                };
                auto fast_fn = [&] {
                    if (sh.mode == 0)
                        ops::linear_ptq_a8_f32(w.dev, sh.n, sh.k, xh.as<std::int8_t>(),
                                                    inv.as<float>(), sums.as<std::int32_t>(), flg.as<std::int32_t>(), T,
                                                    xf.as<float>(), out_fast.as<float>(), 8, s);
                    else if (sh.mode == 1)
                        ops::linear_ptq_a8_bf16(w.dev, sh.n, sh.k, xh.as<std::int8_t>(),
                                                     inv.as<float>(), sums.as<std::int32_t>(), flg.as<std::int32_t>(), T,
                                                     xf.as<float>(), out_fast.as<std::uint16_t>(),
                                                     8, s);
                    else
                        ops::linear_ptq_a8_add_bf16(w.dev, sh.n, sh.k, xh.as<std::int8_t>(),
                                                         inv.as<float>(), sums.as<std::int32_t>(), flg.as<std::int32_t>(),
                                                         T, xf.as<float>(),
                                                         out_fast.as<std::uint16_t>(), 8, s);
                };
                // Reset residual buffers to same zero for correctness comparison.
                out_exact.zero(*stream);
                out_fast.zero(*stream);
                NINFER_HIP_CHECK(hipStreamSynchronize(s));
                exact_fn();
                fast_fn();
                NINFER_HIP_CHECK(hipStreamSynchronize(s));
                // Compare on host (f32 or bf16 elements).
                double max_abs = 0, max_rel = 0, max_ref = 0;
                const bool bf = sh.mode != 0;
                if (!bf) {
                    std::vector<float> a(T * sh.n), b(T * sh.n);
                    NINFER_HIP_CHECK(hipMemcpy(a.data(), out_exact.data(), a.size() * 4, hipMemcpyDeviceToHost));
                    NINFER_HIP_CHECK(hipMemcpy(b.data(), out_fast.data(), b.size() * 4, hipMemcpyDeviceToHost));
                    for (size_t i = 0; i < a.size(); ++i) {
                        double d = std::fabs(double(a[i]) - double(b[i]));
                        max_abs = std::max(max_abs, d);
                        max_rel = std::max(max_rel, d / std::max(1e-6, std::fabs(double(a[i]))));
                        max_ref = std::max(max_ref, std::fabs(double(a[i])));
                    }
                } else {
                    std::vector<std::uint16_t> a(T * sh.n), b(T * sh.n);
                    NINFER_HIP_CHECK(hipMemcpy(a.data(), out_exact.data(), a.size() * 2, hipMemcpyDeviceToHost));
                    NINFER_HIP_CHECK(hipMemcpy(b.data(), out_fast.data(), b.size() * 2, hipMemcpyDeviceToHost));
                    for (size_t i = 0; i < a.size(); ++i) {
                        auto bf2f = [](std::uint16_t v) { std::uint32_t u = std::uint32_t(v) << 16; float f; std::memcpy(&f, &u, 4); return f; };
                        double fa = bf2f(a[i]), fb = bf2f(b[i]);
                        double d = std::fabs(fa - fb);
                        max_abs = std::max(max_abs, d);
                        max_rel = std::max(max_rel, d / std::max(1e-6, std::fabs(fa)));
                        max_ref = std::max(max_ref, std::fabs(fa));
                    }
                }
                const double ex_us = time_us(exact_fn, T == 1 ? 10 : 4);
                const double fast_us = time_us(fast_fn, T == 1 ? 10 : 4);
                std::fprintf(out,
                             "T=%d,shape=%s,mode=%d,bad=%d,max_abs=%.6g,max_rel=%.6g,max_ref=%.6g,"
                             "exact_us=%.3f,fast_us=%.3f,speedup=%.3f\n",
                             T, sh.name, sh.mode, bad, max_abs, max_rel, max_ref, ex_us, fast_us,
                             ex_us / fast_us);
                std::fflush(out);
                std::printf("T=%d %-10s bad=%d rel=%.5g exact=%.1fus fast=%.1fus x%.2f\n", T,
                            sh.name, bad, max_rel, ex_us, fast_us, ex_us / fast_us);
            }
        }
        // Head T=1.
        {
            const TensorView& w = model.token_embedding();
            ops::a8_prepare(xf.as<float>(), 1, 2048, xh.as<std::int8_t>(), inv.as<float>(),
                                 sums.as<std::int32_t>(), flg.as<std::int32_t>(), s);
            auto ex = [&] {
                ops::linear_ptq_f32(w.dev, 248320, 2048, xf.as<float>(), 1, out_exact.as<float>(), 8, s);
            };
            auto fa = [&] {
                ops::linear_ptq_a8_f32(w.dev, 248320, 2048, xh.as<std::int8_t>(),
                                            inv.as<float>(), sums.as<std::int32_t>(), flg.as<std::int32_t>(), 1,
                                            xf.as<float>(), out_fast.as<float>(), 8, s);
            };
            ex(); fa(); NINFER_HIP_CHECK(hipStreamSynchronize(s));
            std::vector<float> a(248320), b(248320);
            NINFER_HIP_CHECK(hipMemcpy(a.data(), out_exact.data(), a.size() * 4, hipMemcpyDeviceToHost));
            NINFER_HIP_CHECK(hipMemcpy(b.data(), out_fast.data(), b.size() * 4, hipMemcpyDeviceToHost));
            double ma = 0, mr = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                double d = std::fabs(double(a[i]) - double(b[i]));
                ma = std::max(ma, d);
                mr = std::max(mr, d / std::max(1e-6, std::fabs(double(a[i]))));
            }
            const double ex_us = time_us(ex, 5), fast_us = time_us(fa, 5);
            std::fprintf(out,
                         "T=1,shape=head,mode=0,bad=0,max_abs=%.6g,max_rel=%.6g,exact_us=%.3f,"
                         "fast_us=%.3f,speedup=%.3f\n",
                         ma, mr, ex_us, fast_us, ex_us / fast_us);
            std::printf("T=1 head rel=%.5g exact=%.1fus fast=%.1fus x%.2f\n", mr, ex_us, fast_us,
                        ex_us / fast_us);
        }
        // Extreme-range fallback test: huge + tiny values within slices must set flags and match exact.
        {
            std::vector<float> ex(24 * 2048, 0.0f);
            ex[0] = 1e30f; ex[1] = 1e-40f; ex[33] = -3e20f; ex[100] = 2.0f;
            DeviceBuffer xfe = DeviceBuffer::allocate(ex.size() * 4, "xfe");
            DeviceBuffer xhe = DeviceBuffer::allocate(ex.size(), "xhe");
            DeviceBuffer inve = DeviceBuffer::allocate(24 * 64 * 4, "inve");
            DeviceBuffer sumse = DeviceBuffer::allocate(24 * 64 * 4, "sumse");
            DeviceBuffer flge = DeviceBuffer::allocate(24 * 12 * 4, "flge");
            NINFER_HIP_CHECK(hipMemcpyAsync(xfe.data(), ex.data(), ex.size() * 4, hipMemcpyHostToDevice, s));
            ops::a8_prepare(xfe.as<float>(), 2, 2048, xhe.as<std::int8_t>(), inve.as<float>(),
                            sumse.as<std::int32_t>(), flge.as<std::int32_t>(), s);
            std::int32_t fraw[2 * 4]{};
            NINFER_HIP_CHECK(hipMemcpyAsync(fraw, flge.data(), 8 * 4, hipMemcpyDeviceToHost, s));
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            std::int32_t f[2] = {fraw[0] | fraw[1] | fraw[2] | fraw[3],
                                 fraw[4] | fraw[5] | fraw[6] | fraw[7]};
            const TensorView& w = Lg.ffn_gate;
            DeviceBuffer oe = DeviceBuffer::allocate(2 * 6144 * 4, "oe");
            DeviceBuffer of = DeviceBuffer::allocate(2 * 6144 * 4, "of");
            ops::linear_ptq_f32(w.dev, 6144, 2048, xfe.as<float>(), 2, oe.as<float>(), 8, s);
            ops::linear_ptq_a8_f32(w.dev, 6144, 2048, xhe.as<std::int8_t>(), inve.as<float>(),
                                        sumse.as<std::int32_t>(), flge.as<std::int32_t>(), 2, xfe.as<float>(), of.as<float>(), 8, s);
            NINFER_HIP_CHECK(hipStreamSynchronize(s));
            std::vector<float> a(2 * 6144), b(2 * 6144);
            NINFER_HIP_CHECK(hipMemcpy(a.data(), oe.data(), a.size() * 4, hipMemcpyDeviceToHost));
            NINFER_HIP_CHECK(hipMemcpy(b.data(), of.data(), b.size() * 4, hipMemcpyDeviceToHost));
            double ma = 0;
            for (size_t i = 0; i < a.size(); ++i) ma = std::max(ma, std::fabs(double(a[i]) - double(b[i])));
            std::fprintf(out, "extreme_fallback flags=%d,%d max_abs=%.6g\n", f[0], f[1], ma);
            std::printf("extreme flags=%d,%d max_abs=%.6g\n", f[0], f[1], ma);
        }
        std::fclose(out);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
