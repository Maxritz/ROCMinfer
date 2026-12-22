// Host-side ceiling probe: achievable DRAM streaming bandwidth and multi-thread
// AVX2 dot throughput on the expert weight formats. A CPU-first path is only worth
// designing if these measured numbers can carry a model's bytes per token.
#include "rdna2/ops/ggml_host.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#if defined(_M_X64) || defined(__x86_64__)
#include <intrin.h>
#endif

namespace host = ninfer::rdna2::ops::host;

namespace {
bool cpu_has_avx2() {
#if defined(_M_X64) || defined(__x86_64__)
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    __cpuidex(info, 7, 0);
    const bool avx2 = (info[1] & (1 << 5)) != 0;
    return osxsave && avx && avx2;
#else
    return false;
#endif
}
double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
int hw_threads() {
    const unsigned n = std::thread::hardware_concurrency();
    return n == 0 ? 1 : static_cast<int>(n);
}
// One streaming read pass over [p, p+n) with 8 independent accumulators so the
// loop is bandwidth-bound, not load-latency-bound. Returns bytes consumed.
float stream_sum(const float* p, std::size_t n) {
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        a0 += p[i]; a1 += p[i + 1]; a2 += p[i + 2]; a3 += p[i + 3];
        a4 += p[i + 4]; a5 += p[i + 5]; a6 += p[i + 6]; a7 += p[i + 7];
    }
    return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
} // namespace

int main() {
    const int hw = hw_threads();
    std::printf("probe_cpu threads_available=%d avx2=%d\n", hw, cpu_has_avx2() ? 1 : 0);

    // --- DRAM streaming read bandwidth (working set far above L3). ---
    {
        constexpr std::size_t kBytes = std::size_t(1) << 30;
        std::vector<float> buf(kBytes / sizeof(float));
        for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = float(i & 1023) * 1e-3f;
        for (int threads : {1, 2, 4, hw}) {
            std::atomic<float> sink{0.0f};
            std::vector<std::thread> pool;
            const std::size_t per = buf.size() / std::size_t(threads);
            const double t0 = now_s();
            for (int t = 0; t < threads; ++t) {
                pool.emplace_back([&, t]() {
                    const std::size_t b = std::size_t(t) * per;
                    const std::size_t e = t + 1 == threads ? buf.size() : b + per;
                    sink.fetch_add(stream_sum(buf.data() + b, e - b),
                                   std::memory_order_relaxed);
                });
            }
            for (auto& th : pool) th.join();
            const double dt = now_s() - t0;
            std::printf("ram_stream threads=%2d bytes=%.0fMB time=%.4fs GB/s=%.2f sink=%.1f\n",
                        threads, double(kBytes) / 1e6, dt, double(kBytes) / 1e9 / dt,
                        double(sink.load()));
        }
    }

    // --- AVX2 dot throughput on stored expert formats (256 values per block). ---
    {
        constexpr int kBlocks = 1 << 21; // ~1.1 GB of blocks: long enough to time
        std::vector<float> x(256);
        for (int i = 0; i < 256; ++i) x[std::size_t(i)] = float((i * 37) & 255) * 1e-3f;
        std::vector<std::uint8_t> q4k(std::size_t(kBlocks) * 144);
        std::vector<std::uint8_t> q5k(std::size_t(kBlocks) * 176);
        std::vector<std::uint8_t> q6k(std::size_t(kBlocks) * 210);
        for (std::size_t i = 0; i < q4k.size(); ++i) q4k[i] = std::uint8_t(i * 131 + 7);
        for (std::size_t i = 0; i < q5k.size(); ++i) q5k[i] = std::uint8_t(i * 197 + 11);
        for (std::size_t i = 0; i < q6k.size(); ++i) q6k[i] = std::uint8_t(i * 251 + 3);
        // Keep the half scales sane so the dots do not overflow.
        for (int b = 0; b < kBlocks; ++b) {
            q4k[std::size_t(b) * 144] = 0x00; q4k[std::size_t(b) * 144 + 1] = 0x24;
            q5k[std::size_t(b) * 176] = 0x00; q5k[std::size_t(b) * 176 + 1] = 0x24;
            q6k[std::size_t(b) * 210 + 208] = 0x00; q6k[std::size_t(b) * 210 + 209] = 0x24;
        }
        for (int threads : {1, 2, 4, hw}) {
            std::atomic<float> sink{0.0f};
            std::vector<std::thread> pool;
            const int per = kBlocks / threads;
            const double t0 = now_s();
            for (int t = 0; t < threads; ++t) {
                pool.emplace_back([&, t]() {
                    const int b = t * per;
                    const int e = t + 1 == threads ? kBlocks : b + per;
                    float a = 0;
                    for (int i = b; i < e; ++i) {
                        a += host::dot_q4_k_avx2(q4k.data() + std::size_t(i) * 144, x.data());
                        a += host::dot_q5_k_avx2(q5k.data() + std::size_t(i) * 176, x.data());
                        a += host::dot_q6_k_avx2(q6k.data() + std::size_t(i) * 210, x.data());
                    }
                    sink.fetch_add(a, std::memory_order_relaxed);
                });
            }
            for (auto& th : pool) th.join();
            const double dt = now_s() - t0;
            const double macs = double(kBlocks) * 3.0 * 256.0; // q4k + q5k + q6k per block
            const double bytes = double(kBlocks) * (144.0 + 176.0 + 210.0);
            std::printf(
                "dot_avx2 K-quant threads=%2d MACs=%.3fG time=%.4fs GMAC/s=%.2f GB/s=%.2f sink=%.1f\n",
                threads, macs / 1e9, dt, macs / 1e9 / dt, bytes / 1e9 / dt, double(sink.load()));
        }
    }

    // --- What those numbers mean per model (bandwidth is the SRAM/DRAM bound). ---
    std::printf("ceiling: for B bytes/token, tok/s = measured_GB/s / B. Examples at 4 threads.\n");
    return 0;
}
