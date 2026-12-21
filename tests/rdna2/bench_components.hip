// Isolated per-component timing map for the dense 2B engine (prefill T=24 and decode T=1).
// Each op is warmed and timed with HIP events around inner_reps back-to-back launches, so
// WDDM per-op event overhead is amortized; cycles use a live clock64 calibration.
#include "rdna2/artifact/gguf.h"
#include "rdna2/core/device.h"
#include "rdna2/core/hip_check.h"
#include "rdna2/models/qwen35/gguf_model.h"
#include "rdna2/ops/kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer::rdna2;
using namespace ninfer::rdna2::models::qwen35;

__global__ void clock_calib_kernel(unsigned long long* out_cycles, float* sink, int iters) {
    const unsigned long long c0 = clock64();
    float a0 = 0.999f + threadIdx.x * 1e-7f, a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
    const float b = 1.000001f, c = 1e-7f;
    for (int i = 0; i < iters; ++i) {
        a0 = fmaf(a0, b, c); a1 = fmaf(a1, b, c); a2 = fmaf(a2, b, c); a3 = fmaf(a3, b, c);
    }
    const unsigned long long c1 = clock64();
    if (blockIdx.x == 0 && threadIdx.x == 0) out_cycles[0] = c1 - c0;
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    sink[tid] = a0 + a1 + a2 + a3;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Timer {
    hipEvent_t e0{}, e1{};
    hipStream_t stream{};
    int launches = 0;
    Timer(hipStream_t s) : stream(s) {
        NINFER_HIP_CHECK(hipEventCreate(&e0));
        NINFER_HIP_CHECK(hipEventCreate(&e1));
    }
    ~Timer() {
        (void)hipEventDestroy(e0);
        (void)hipEventDestroy(e1);
    }
    // launch_fn is called once; launches_per_call counts kernel launches it submits.
    template <class F>
    double measure_us(F&& launch_fn, int launches_per_call = 1, int inner = 12) {
        launch_fn();
        NINFER_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<double> us;
        for (int r = 0; r < 5; ++r) {
            NINFER_HIP_CHECK(hipEventRecord(e0, stream));
            for (int i = 0; i < inner; ++i) launch_fn();
            NINFER_HIP_CHECK(hipEventRecord(e1, stream));
            NINFER_HIP_CHECK(hipEventSynchronize(e1));
            float ms = 0.0f;
            NINFER_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
            us.push_back(ms * 1000.0 / inner);
        }
        launches = launches_per_call;
        return median(us);
    }
};

static double g_clock_khz = 2424000.0;
static std::FILE* g_out = nullptr;

static void row(const char* comp, const char* op, int tokens, int launches, double us,
                double bytes, double flops, const char* note = "") {
    const double cycles = us * g_clock_khz / 1000.0;
    const double gbs = bytes > 0 ? bytes / (us * 1e3) : 0.0;
    const double tflops = flops > 0 ? flops / (us * 1e6) : 0.0;
    std::fprintf(g_out,
                 "component=%s,op=%s,tokens=%d,launches=%d,us=%.3f,cycles=%.1f,bytes=%.0f,"
                 "GBps=%.2f,flops=%.0f,TFLOPs=%.4f,note=%s\n",
                 comp, op, tokens, launches, us, cycles, bytes, gbs, flops, tflops, note);
}

int main(int argc, char** argv) {
    try {
        const char* model_path = argc > 1 ? argv[1] : nullptr;
        const char* out_path = argc > 2 ? argv[2] : "bench_components.txt";
        if (!model_path) return 2;
        g_out = std::fopen(out_path, "w");
        if (!g_out) return 3;

        Device device;
        auto stream = device.create_stream();
        const hipStream_t s = stream->handle();

        // Live clock calibration.
        DeviceBuffer cyc_buf = DeviceBuffer::allocate(16, "cyc");
        DeviceBuffer sink_buf = DeviceBuffer::allocate(256 * 256 * 4, "sink");
        hipEvent_t ce0{}, ce1{};
        NINFER_HIP_CHECK(hipEventCreate(&ce0));
        NINFER_HIP_CHECK(hipEventCreate(&ce1));
        // Warm up the GPU, then measure clock64 on block 0 under a full-GPU FMA load.
        clock_calib_kernel<<<64, 256, 0, s>>>(cyc_buf.as<unsigned long long>(), sink_buf.as<float>(), 65536);
        NINFER_HIP_CHECK(hipStreamSynchronize(s));
        NINFER_HIP_CHECK(hipEventRecord(ce0, s));
        clock_calib_kernel<<<64, 256, 0, s>>>(cyc_buf.as<unsigned long long>(), sink_buf.as<float>(), 65536);
        NINFER_HIP_CHECK(hipEventRecord(ce1, s));
        NINFER_HIP_CHECK(hipEventSynchronize(ce1));
        float cms = 0.0f;
        NINFER_HIP_CHECK(hipEventElapsedTime(&cms, ce0, ce1));
        unsigned long long cc[2]{};
        NINFER_HIP_CHECK(hipMemcpy(cc, cyc_buf.data(), 16, hipMemcpyDeviceToHost));
        g_clock_khz = double(cc[0]) / double(cms); // cycles per ms = kHz*1000? cycles/ms = kHz
        // 1 cycle/ms = 1000 Hz = 1 kHz, so cycles/ms is kHz.
        std::printf("clock_calib_load: reported_khz=%.0f measured_khz=%.0f cycles=%llu ms=%.4f\n",
                    double(device.facts().clock_khz), g_clock_khz, cc[0], cms);
        std::fprintf(g_out, "clock_calib,reported_khz=%.0f,measured_khz=%.0f,cycles=%llu,ms=%.4f\n",
                     double(device.facts().clock_khz), g_clock_khz, cc[0], cms);
        NINFER_HIP_CHECK(hipEventDestroy(ce0));
        NINFER_HIP_CHECK(hipEventDestroy(ce1));

        artifact::GgufFile gguf = artifact::parse_gguf_file(model_path);
        GgufQwen35Model model(gguf, device, *stream);
        Timer timer(s);

        const int TMAX = 24;
        const int hidden = 2048, inter = 6144, vocab = 248320;
        const float* signs2048 = static_cast<const float*>(model.signs_device().data());
        const float* signs6144 = signs2048 + 2048;

        // Workspace allocations.
        DeviceBuffer ids_d = DeviceBuffer::allocate(64 * 4, "ids");
        std::vector<int> ids(TMAX);
        const int seeds[] = {9419, 11, 1814, 0, 353, 2688, 264, 220};
        for (int i = 0; i < TMAX; ++i) ids[i] = seeds[i % 8];
        NINFER_HIP_CHECK(hipMemcpyAsync(ids_d.data(), ids.data(), TMAX * 4, hipMemcpyHostToDevice, s));
        DeviceBuffer emb = DeviceBuffer::allocate(TMAX * hidden * 2, "emb");
        DeviceBuffer bf_a = DeviceBuffer::allocate(TMAX * inter * 2, "bfa");
        DeviceBuffer bf_b = DeviceBuffer::allocate(TMAX * inter * 2, "bfb");
        DeviceBuffer bf_c = DeviceBuffer::allocate(TMAX * inter * 2, "bfc");
        DeviceBuffer f4_a = DeviceBuffer::allocate(TMAX * inter * 4, "f4a");
        DeviceBuffer f4_b = DeviceBuffer::allocate(TMAX * inter * 4, "f4b");
        DeviceBuffer f4_c = DeviceBuffer::allocate(TMAX * inter * 4, "f4c");
        DeviceBuffer f4_hidden_a = DeviceBuffer::allocate(TMAX * hidden * 4, "f4ha");
        DeviceBuffer f4_hidden_b = DeviceBuffer::allocate(TMAX * hidden * 4, "f4hb");
        DeviceBuffer qg = DeviceBuffer::allocate(TMAX * 4096 * 2, "qg");
        DeviceBuffer kraw = DeviceBuffer::allocate(TMAX * 512 * 2, "kraw");
        DeviceBuffer vraw = DeviceBuffer::allocate(TMAX * 512 * 2, "vraw");
        DeviceBuffer qrope = DeviceBuffer::allocate(TMAX * 2048 * 2, "qrope");
        DeviceBuffer krope = DeviceBuffer::allocate(TMAX * 512 * 2, "krope");
        DeviceBuffer attn_out = DeviceBuffer::allocate(TMAX * 2048 * 2, "attnout");
        DeviceBuffer qkv = DeviceBuffer::allocate(TMAX * 6144 * 4, "qkv");
        DeviceBuffer qbf = DeviceBuffer::allocate(TMAX * 2048 * 2, "qbf");
        DeviceBuffer kbf = DeviceBuffer::allocate(TMAX * 2048 * 2, "kbf");
        DeviceBuffer vbf = DeviceBuffer::allocate(TMAX * 2048 * 2, "vbf");
        DeviceBuffer qn = DeviceBuffer::allocate(TMAX * 2048 * 4, "qn");
        DeviceBuffer kn = DeviceBuffer::allocate(TMAX * 2048 * 4, "kn");
        DeviceBuffer obf = DeviceBuffer::allocate(TMAX * 2048 * 2, "obf");
        DeviceBuffer g16 = DeviceBuffer::allocate(TMAX * 16 * 4, "g16");
        DeviceBuffer beta16 = DeviceBuffer::allocate(TMAX * 16 * 4, "beta16");
        DeviceBuffer conv_state = DeviceBuffer::allocate(6144 * 3 * 2, "convstate");
        DeviceBuffer rec_state = DeviceBuffer::allocate(16 * 128 * 128 * 4, "recstate");
        DeviceBuffer pred = DeviceBuffer::allocate(16 * 128 * 4, "pred");
        DeviceBuffer kcache = DeviceBuffer::allocate(6 * 2 * 256 * 256 * 2, "kcache");
        DeviceBuffer vcache = DeviceBuffer::allocate(6 * 2 * 256 * 256 * 2, "vcache");
        DeviceBuffer logits = DeviceBuffer::allocate(vocab * 4, "logits");
        DeviceBuffer argt = DeviceBuffer::allocate(4, "argt");
        DeviceBuffer argv = DeviceBuffer::allocate(4, "argv");
        conv_state.zero(*stream);
        rec_state.zero(*stream);
        kcache.zero(*stream);
        vcache.zero(*stream);
        emb.zero(*stream); bf_a.zero(*stream); f4_a.zero(*stream); f4_b.zero(*stream);
        logits.zero(*stream);
        // Fill some non-zero small values so no undefined data path is taken.
        NINFER_HIP_CHECK(hipMemsetAsync(qg.data(), 0x3c, TMAX * 4096 * 2, s));
        NINFER_HIP_CHECK(hipStreamSynchronize(s));

        // ---------------- Linear projections (all real shapes) ----------------
        struct LinCase {
            const char* comp;
            const TensorView* tv;
            int mode; // 0 f32, 1 bf16, 2 add_bf16
            int n, k;
            float* out_f32;
            std::uint16_t* out_bf16;
            std::uint16_t* residual;
        };
        const LayerWeights& Lg = model.layer(0);
        const LayerWeights& La = model.layer(3);
        std::vector<LinCase> linc = {
            {"projection_gdn", &Lg.attn_qkv, 0, 6144, 2048, f4_a.as<float>(), nullptr, nullptr},
            {"projection_gdn", &Lg.attn_gate, 1, 2048, 2048, nullptr, bf_c.as<std::uint16_t>(), nullptr},
            {"projection_gdn", &Lg.ssm_out, 2, 2048, 2048, nullptr, nullptr, emb.as<std::uint16_t>()},
            {"projection_attn", &La.attn_q, 1, 4096, 2048, nullptr, qg.as<std::uint16_t>(), nullptr},
            {"projection_attn", &La.attn_k, 1, 512, 2048, nullptr, kraw.as<std::uint16_t>(), nullptr},
            {"projection_attn", &La.attn_v, 1, 512, 2048, nullptr, vraw.as<std::uint16_t>(), nullptr},
            {"projection_attn", &La.attn_output, 2, 2048, 2048, nullptr, nullptr, emb.as<std::uint16_t>()},
            {"projection_ffn", &Lg.ffn_gate, 0, 6144, 2048, f4_a.as<float>(), nullptr, nullptr},
            {"projection_ffn", &Lg.ffn_up, 0, 6144, 2048, f4_b.as<float>(), nullptr, nullptr},
            {"projection_ffn", &Lg.ffn_down, 2, 2048, 6144, nullptr, nullptr, emb.as<std::uint16_t>()},
        };
        for (const int T : {1, 8, 24}) {
            for (const auto& c : linc) {
                const TensorView& w = *c.tv;
                const std::uint64_t calls = 4; // called per model structure aggregate below
                auto fn = [&] {
                    if (c.mode == 0)
                        ops::linear_ptq_f32(w.dev, c.n, c.k, f4_a.as<float>(), T, c.out_f32, 8, s);
                    else if (c.mode == 1)
                        ops::linear_ptq_bf16(w.dev, c.n, c.k, f4_a.as<float>(), T, c.out_bf16, 8,
                                             s);
                    else
                        ops::linear_ptq_add_bf16(w.dev, c.n, c.k, f4_a.as<float>(), T, c.residual, 8,
                                                 s);
                };
                const double us = timer.measure_us(fn, 1, T == 1 ? 15 : 8);
                const double bytes = double(w.bytes) + double(T) * c.k * 4 + double(T) * c.n * (c.mode == 0 ? 4 : (c.mode == 2 ? 4 : 2));
                const double flops = 2.0 * c.n * c.k * T;
                row(c.comp, w.name.c_str(), T, 1, us, bytes, flops, "exact_a16");
                (void)calls;
            }
        }
        // Tied head T=1.
        {
            const TensorView& w = model.token_embedding();
            auto fn = [&] {
                ops::linear_ptq_f32(w.dev, vocab, hidden, f4_a.as<float>(), 1, logits.as<float>(), 8, s);
            };
            const double us = timer.measure_us(fn, 1, 10);
            row("head", "token_embd.weight", 1, 1, us, double(w.bytes) + 2048 * 4 + vocab * 4,
                2.0 * vocab * hidden, "exact_a16");
        }

        // ---------------- Non-linear ops ----------------
        for (const int T : {1, 24}) {
            // embedding inverse (4 warps per token)
            {
                auto fn = [&] {
                    ops::embedding_gather_ptq(model.token_embedding().dev, ids_d.as<std::int32_t>(),
                                              T, signs2048, emb.as<std::uint16_t>(), s);
                };
                const double us = timer.measure_us(fn, 1, 20);
                row("embedding", "embedding_gather_ptq", T, 1, us,
                    double(T) * 448.0 + 2048 * 4, 0.0);
            }
            // RMSNorm (same kernel used for attn/post/final)
            {
                const float* gain = static_cast<const float*>(Lg.input_norm.dev);
                auto fn = [&] {
                    ops::rmsnorm_bf16_f32_gain(emb.as<std::uint16_t>(), gain, 1e-6f, T, hidden,
                                               bf_a.as<std::uint16_t>(), s);
                };
                const double us = timer.measure_us(fn, 1, 20);
                row("norm", "rmsnorm_bf16_f32_gain", T, 1, us,
                    double(T) * hidden * 4 + hidden * 4, 5.0 * hidden * T);
            }
            // rotate width 2048 (attn/gdn/head producer)
            {
                auto fn = [&] {
                    ops::rotate_bf16_to_fp32(emb.as<std::uint16_t>(), signs2048, T, hidden,
                                             f4_hidden_a.as<float>(), s);
                };
                const double us = timer.measure_us(fn, 1, 20);
                row("rotate", "rotate_bf16_to_fp32_w2048", T, 1, us,
                    double(T) * hidden * 6 + hidden * 4, 9.0 * hidden * T);
            }
            // rotate width 6144 (ffn intermediate)
            {
                auto fn = [&] {
                    ops::rotate_bf16_to_fp32(bf_a.as<std::uint16_t>(), signs6144, T, inter,
                                             f4_c.as<float>(), s);
                };
                const double us = timer.measure_us(fn, 1, 20);
                row("rotate", "rotate_bf16_to_fp32_w6144", T, 1, us,
                    double(T) * inter * 6 + inter * 4, 9.0 * inter * T);
            }
            // GDN norm+control
            {
                auto fn = [&] {
                    ops::gdn_norm_control(
                        emb.as<std::uint16_t>(), static_cast<const float*>(Lg.input_norm.dev),
                        1e-6f, static_cast<const float*>(Lg.ssm_alpha.dev),
                        static_cast<const float*>(Lg.ssm_beta.dev),
                        static_cast<const float*>(Lg.ssm_a.dev),
                        static_cast<const float*>(Lg.ssm_dt_bias.dev), T,
                        bf_a.as<std::uint16_t>(), g16.as<float>(), beta16.as<float>(), s);
                };
                const double us = timer.measure_us(fn, 1, 20);
                row("gdn", "gdn_norm_control", T, 1, us,
                    double(T) * hidden * 4 + double(2 * 16) * hidden * 4 + hidden * 4,
                    2.0 * 32 * hidden * T);
            }
            // GDN conv+silu+split
            {
                auto fn = [&] {
                    ops::gdn_conv_silu_split(qkv.as<float>(),
                                             static_cast<const float*>(Lg.ssm_conv.dev),
                                             conv_state.as<std::uint16_t>(), T,
                                             qbf.as<std::uint16_t>(), kbf.as<std::uint16_t>(),
                                             vbf.as<std::uint16_t>(), s);
                };
                const double us = timer.measure_us(fn, 1, 20);
                row("gdn", "gdn_conv_silu_split", T, 1, us,
                    double(T) * 6144 * 4 + double(T) * 6144 * 2 + 6144 * 4 * 4,
                    8.0 * 6144 * T);
            }
            // GDN normalize qk
            {
                auto fn = [&] {
                    ops::gdn_normalize_qk(qbf.as<std::uint16_t>(), kbf.as<std::uint16_t>(), T,
                                          qn.as<float>(), kn.as<float>(), s);
                };
                const double us = timer.measure_us(fn, 1, 20);
                row("gdn", "gdn_normalize_qk", T, 1, us,
                    double(T) * 2 * hidden * 2 + double(T) * 2 * hidden * 4, 3.0 * T * 2 * hidden);
            }
            // GDN recurrent exactly as engine calls it (2 launches per token)
            {
                auto fn = [&] {
                    for (int t = 0; t < T; ++t) {
                        ops::gdn_recurrent_token(qn.as<float>(), kn.as<float>(),
                                                 vbf.as<std::uint16_t>(), g16.as<float>(),
                                                 beta16.as<float>(), rec_state.as<float>(),
                                                 pred.as<float>(), t, obf.as<std::uint16_t>(), s);
                    }
                };
                const double us = timer.measure_us(fn, 2 * T, T == 1 ? 12 : 4);
                const double state_bytes = 16.0 * 128 * 128 * 4;
                row("gdn", "gdn_recurrent_token_engine_loop", T, 2 * T, us,
                    state_bytes * 2.0 * T + double(T) * hidden * 8, 6.0 * T * 16 * 128 * 128);
            }
            // GDN gated norm+silu
            {
                auto fn = [&] {
                    ops::gdn_gated_norm_silu(obf.as<std::uint16_t>(), bf_a.as<std::uint16_t>(),
                                             static_cast<const float*>(Lg.ssm_norm.dev), 1e-6f, T,
                                             bf_b.as<std::uint16_t>(), s);
                };
                const double us = timer.measure_us(fn, 1, 20);
                row("gdn", "gdn_gated_norm_silu", T, 1, us, double(T) * hidden * 6, 5.0 * T * hidden);
            }
            // attention QK norm + RoPE
            {
                auto fn = [&] {
                    ops::attention_norm_rope(qg.as<std::uint16_t>(), kraw.as<std::uint16_t>(),
                                             static_cast<const float*>(La.attn_q_norm.dev),
                                             static_cast<const float*>(La.attn_k_norm.dev), 1e-6f,
                                             T, 0, qrope.as<std::uint16_t>(),
                                             krope.as<std::uint16_t>(), s);
                };
                const double us = timer.measure_us(fn, 1, 20);
                row("attention", "attention_norm_rope", T, 1, us,
                    double(T) * (2 * 2048 + 512) * 2 + double(T) * (2048 + 512) * 2,
                    6.0 * T * (2048 + 512));
            }
            // KV append (layer 0 single cache)
            {
                auto fn = [&] {
                    ops::append_kv_default(krope.as<std::uint16_t>(), vraw.as<std::uint16_t>(), T, 0,
                                           256, kcache.as<std::uint16_t>(),
                                           vcache.as<std::uint16_t>(), s);
                };
                const double us = timer.measure_us(fn, 1, 20);
                row("attention", "append_kv_default", T, 1, us, double(T) * 2 * 512 * 2 * 2, 0.0);
            }
            // causal GQA attention (one layer); decode uses start_position=64
            {
                const int start = T == 1 ? 64 : 0;
                auto fn = [&] {
                    ops::attention_forward_default(qrope.as<std::uint16_t>(),
                                                   kcache.as<std::uint16_t>(),
                                                   vcache.as<std::uint16_t>(), T, start, 256,
                                                   attn_out.as<std::uint16_t>(), s);
                };
                const double us = timer.measure_us(fn, 1, T == 1 ? 20 : 10);
                const double kv_read = double(T) * 8 * 256 * 2 * (start + T);
                row("attention", "attention_forward_default", T, 1, us,
                    kv_read + double(T) * 4 * 2048 + double(T) * 2048 * 2,
                    4.0 * T * 8 * (start + T) * 256);
            }
            // sigmoid gate
            {
                auto fn = [&] {
                    ops::sigmoid_mul_gate(qg.as<std::uint16_t>(), attn_out.as<std::uint16_t>(), T,
                                          bf_a.as<std::uint16_t>(), s);
                };
                const double us = timer.measure_us(fn, 1, 20);
                row("attention", "sigmoid_mul_gate", T, 1, us, double(T) * 4096 * 2 + double(T) * 2048 * 2, 3.0 * T * 2048);
            }
            // SwiGLU
            {
                auto fn = [&] {
                    ops::swiglu_f32_to_bf16(f4_a.as<float>(), f4_b.as<float>(), T, inter,
                                            bf_a.as<std::uint16_t>(), s);
                };
                const double us = timer.measure_us(fn, 1, 20);
                row("ffn", "swiglu_f32_to_bf16", T, 1, us,
                    double(T) * inter * 10, 4.0 * T * inter);
            }
            // argmax (head logits)
            {
                auto fn = [&] {
                    ops::argmax_logits_f32(logits.as<float>(), 248077, argt.as<std::int32_t>(),
                                           argv.as<float>(), f4_a.as<float>(), argt.as<std::int32_t>() + 1, s);
                };
                const double us = timer.measure_us(fn, 1, 20);
                row("head", "argmax_logits_f32", 1, 1, us, double(248077) * 4, 0.0);
            }
        }

        // Fused producers and fused GDN chunk for current engine map.
        {
            DeviceBuffer fh = DeviceBuffer::allocate(24 * 6144 * 2, "fh");
            DeviceBuffer fi = DeviceBuffer::allocate(24 * 6144 * 2, "fi");
            DeviceBuffer finv = DeviceBuffer::allocate(24 * 192 * 4, "finv");
            DeviceBuffer fi8 = DeviceBuffer::allocate(24 * 6144, "fi8");
            DeviceBuffer fsc = DeviceBuffer::allocate(24 * 192 * 4, "fsc");
            DeviceBuffer fsm = DeviceBuffer::allocate(24 * 192 * 4, "fsm");
            DeviceBuffer ffl = DeviceBuffer::allocate(24 * 12 * 4, "ffl");
            for (const int T : {1, 24}) {
                auto fn16 = [&] {
                    ops::rotate_bf16_to_fp32_a16fast(emb.as<std::uint16_t>(), signs2048, T, hidden,
                                                     f4_hidden_a.as<float>(), fh.as<std::uint16_t>(),
                                                     finv.as<float>(), ffl.as<std::int32_t>(), s);
                };
                const double us16 = timer.measure_us(fn16, 1, 20);
                row("rotate", "rotate_fused_a16fast_w2048", T, 1, us16,
                    double(T) * hidden * 12 + hidden * 4, 9.0 * hidden * T);
                auto fn8 = [&] {
                    ops::rotate_bf16_to_fp32_a8(emb.as<std::uint16_t>(), signs2048, T, hidden,
                                                f4_hidden_a.as<float>(), fi8.as<std::int8_t>(),
                                                fsc.as<float>(), fsm.as<std::int32_t>(),
                                                ffl.as<std::int32_t>(), s);
                };
                const double us8 = timer.measure_us(fn8, 1, 20);
                row("rotate", "rotate_fused_a8_w2048", T, 1, us8,
                    double(T) * hidden * 9 + hidden * 4, 9.0 * hidden * T);
                auto fn8b = [&] {
                    ops::rotate_bf16_to_fp32_a8(bf_a.as<std::uint16_t>(), signs6144, T, inter,
                                                f4_c.as<float>(), fi8.as<std::int8_t>(),
                                                fsc.as<float>(), fsm.as<std::int32_t>(),
                                                ffl.as<std::int32_t>(), s);
                };
                const double us8b = timer.measure_us(fn8b, 1, 20);
                row("rotate", "rotate_fused_a8_w6144", T, 1, us8b,
                    double(T) * inter * 9 + inter * 4, 9.0 * inter * T);
                auto fnchunk = [&] {
                    ops::gdn_recurrent_chunk(qn.as<float>(), kn.as<float>(),
                                             vbf.as<std::uint16_t>(), g16.as<float>(),
                                             beta16.as<float>(), rec_state.as<float>(), T,
                                             obf.as<std::uint16_t>(), s);
                };
                const double usc = timer.measure_us(fnchunk, 1, T == 1 ? 15 : 8);
                const double state_bytes = 16.0 * 128 * 128 * 4;
                row("gdn", "gdn_recurrent_chunk", T, 1, usc,
                    state_bytes * 2.0 + double(T) * hidden * 8, 6.0 * T * 16 * 128 * 128);
            }
        }

        std::fclose(g_out);
        g_out = nullptr;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
