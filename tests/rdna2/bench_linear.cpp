#include "rdna2/artifact/gguf.h"
#include "rdna2/core/device.h"
#include "rdna2/core/hip_check.h"
#include "rdna2/models/qwen35/gguf_model.h"
#include "rdna2/ops/kernels.h"

#include <algorithm>
#include <chrono>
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
        const char* model_path = argc > 1 ? argv[1] : std::getenv("NINFER_RDNA2_MODEL");
        if (!model_path) return 2;
        Device device;
        auto stream = device.create_stream();
        artifact::GgufFile gguf = artifact::parse_gguf_file(model_path);
        GgufQwen35Model model(gguf, device, *stream);
        constexpr int KMAX = 248320;
        // x buffer [T=64, 6144]
        const int maxT = 64;
        std::vector<float> hx(std::size_t(maxT) * 6144);
        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (auto& v : hx) v = dist(rng);
        DeviceBuffer xd = DeviceBuffer::allocate(hx.size() * 4, "x");
        NINFER_HIP_CHECK(hipMemcpyAsync(xd.data(), hx.data(), hx.size() * 4, hipMemcpyHostToDevice,
                                        stream->handle()));
        stream->synchronize();
        DeviceBuffer outd = DeviceBuffer::allocate(std::size_t(maxT) * KMAX * 4, "out");
        if (!outd.data()) return 3;
        hipEvent_t e0{}, e1{};
        NINFER_HIP_CHECK(hipEventCreate(&e0));
        NINFER_HIP_CHECK(hipEventCreate(&e1));
        struct Case { const char* label; const char* tensor; int lane; };
        std::vector<Case> cases = {
            {"gate_2048", "blk.0.ffn_gate.weight", 0},
            {"down_2048", "blk.0.ffn_down.weight", 0},
            {"qkv_2048", "blk.0.attn_qkv.weight", 0},
            {"out_2048", "blk.0.ssm_out.weight", 0},
            {"attn_q_2048", "blk.3.attn_q.weight", 0},
            {"head_2048", "token_embd.weight", 0},
        };
        const int ts[] = {1, 2, 8, 24, 64};
        for (const auto& c : cases) {
            const TensorView& w = (std::string(c.tensor) == "token_embd.weight")
                                      ? model.token_embedding()
                                      : [&]() -> const TensorView& {
                                            // locate by name through layers
                                            for (int l = 0; l < 24; ++l) {
                                                const auto& lw = model.layer(l);
                                                if (lw.ffn_gate.name == c.tensor) return lw.ffn_gate;
                                                if (lw.ffn_down.name == c.tensor) return lw.ffn_down;
                                                if (lw.attn_qkv.name == c.tensor) return lw.attn_qkv;
                                                if (lw.ssm_out.name == c.tensor) return lw.ssm_out;
                                                if (lw.attn_q.name == c.tensor) return lw.attn_q;
                                            }
                                            return model.token_embedding();
                                        }();
            const int N = int(w.rows), K = int(w.width);
            for (int T : ts) {
                if (T > 1 && N > 100000) continue;
                // warmup
                for (int i = 0; i < 3; ++i)
                    ops::linear_ptq_f32(w.dev, N, K, xd.as<float>(), T, outd.as<float>(), 8,
                                        stream->handle());
                NINFER_HIP_CHECK(hipStreamSynchronize(stream->handle()));
                std::vector<double> times;
                for (int r = 0; r < 15; ++r) {
                    NINFER_HIP_CHECK(hipEventRecord(e0, stream->handle()));
                    ops::linear_ptq_f32(w.dev, N, K, xd.as<float>(), T, outd.as<float>(), 8,
                                        stream->handle());
                    NINFER_HIP_CHECK(hipEventRecord(e1, stream->handle()));
                    NINFER_HIP_CHECK(hipEventSynchronize(e1));
                    float ms = 0;
                    NINFER_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
                    times.push_back(ms);
                }
                const double ms = median(times);
                const double bytes = double(w.bytes) * T + double(T) * K * 4 +
                                     double(T) * N * 4;
                const double gbs = bytes / (ms * 1e6);
                const double flop = 2.0 * N * K * T / (ms * 1e6);
                std::printf("linear,%s,T=%d,N=%d,K=%d,median_ms=%.5f,weight_MB=%.2f,"
                            "eff_GBs=%.1f,TFLOPs=%.3f\n",
                            c.label, T, N, K, ms, double(w.bytes * T) / 1e6, gbs, flop);
                std::fflush(stdout);
            }
        }
        NINFER_HIP_CHECK(hipEventDestroy(e0));
        NINFER_HIP_CHECK(hipEventDestroy(e1));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
