// Shared paged-KV multi-sequence scheduler benchmark: N sequences x L layers decode steps
// through one bounded PagedKvPool with per-(sequence, layer) page tables, compared with
// independent contiguous BF16 caches (Qwen4 QSA geometry: 16 Q / 2 KV heads, D=256, tpp=2).
#include "rdna2/core/device.h"
#include "rdna2/core/hip_check.h"
#include "rdna2/ops/ggml_kernels.h"
#include "rdna2/runtime/multi_seq_kv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace ninfer::rdna2;

namespace {
double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}
} // namespace

int main(int argc, char** argv) {
    try {
        int seqs = argc > 1 ? std::atoi(argv[1]) : 4;
        int layers = argc > 2 ? std::atoi(argv[2]) : 10;
        int maxctx = argc > 3 ? std::atoi(argv[3]) : 512;
        int steps = argc > 4 ? std::atoi(argv[4]) : 32;
        int pool_pages = argc > 5 ? std::atoi(argv[5]) : 512;
        const int qh = 16, kvh = 2, hd = 256, tpp = 2;
        const int logical_pages = (maxctx + tpp - 1) / tpp;
        if (pool_pages < logical_pages) {
            std::fprintf(stderr, "pool_pages (%d) must be >= logical_pages (%d)\n", pool_pages,
                         logical_pages);
            return 2;
        }
        if (steps > maxctx) steps = maxctx;
        const int prefill = maxctx - steps;

        Device device;
        auto stream = device.create_stream();
        const auto h = stream->handle();
        TraceOptions to;
        Trace tr(to, device, h);

        MultiSeqPagedKvScheduler sched;
        sched.init(device, *stream, tr, seqs, layers, logical_pages, pool_pages, tpp,
                   "bench_multi_seq_page_table");

        std::mt19937 rng(424242);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        const std::size_t kv_elems = std::size_t(kvh) * hd;
        const std::size_t q_elems = std::size_t(qh) * hd;
        std::vector<float> hk(kv_elems), hv(kv_elems), hq(q_elems);
        for (float& x : hk) x = dist(rng);
        for (float& x : hv) x = dist(rng);
        for (float& x : hq) x = dist(rng);
        DeviceBuffer kdev = DeviceBuffer::allocate(kv_elems * 4, "bpm_k");
        DeviceBuffer vdev = DeviceBuffer::allocate(kv_elems * 4, "bpm_v");
        DeviceBuffer qdev = DeviceBuffer::allocate(q_elems * 4, "bpm_q");
        DeviceBuffer outdev = DeviceBuffer::allocate(q_elems * 4, "bpm_out");
        NINFER_HIP_CHECK(hipMemcpyAsync(kdev.data(), hk.data(), kv_elems * 4,
                                        hipMemcpyHostToDevice, h));
        NINFER_HIP_CHECK(hipMemcpyAsync(vdev.data(), hv.data(), kv_elems * 4,
                                        hipMemcpyHostToDevice, h));
        NINFER_HIP_CHECK(hipMemcpyAsync(qdev.data(), hq.data(), q_elems * 4,
                                        hipMemcpyHostToDevice, h));
        NINFER_HIP_CHECK(hipStreamSynchronize(h));

        // Independent contiguous BF16 KV caches for the same sequences/layers.
        const std::size_t per_cache_elems = std::size_t(maxctx) * kv_elems;
        const std::size_t per_cache_bytes = per_cache_elems * sizeof(std::uint16_t);
        const std::size_t total_tables = std::size_t(seqs) * std::size_t(layers);
        DeviceBuffer ck = DeviceBuffer::allocate(total_tables * per_cache_bytes, "bpm_ck");
        DeviceBuffer cv = DeviceBuffer::allocate(total_tables * per_cache_bytes, "bpm_cv");

        const int prefill_chunk = 64;
        // Fill the shared paged cache and the contiguous caches with the same prefix tokens.
        for (int s = 0; s < seqs; ++s) {
            for (int l = 0; l < layers; ++l) {
                for (int pos = 0; pos < prefill; pos += prefill_chunk) {
                    const int take = std::min(prefill_chunk, prefill - pos);
                    sched.store_bf16(s, l, kdev.as<float>(), vdev.as<float>(), take, pos, kvh,
                                     hd, maxctx, 0, *stream);
                    std::uint16_t* kp =
                        ck.as<std::uint16_t>() + (std::size_t(s) * layers + l) * per_cache_elems;
                    std::uint16_t* vp =
                        cv.as<std::uint16_t>() + (std::size_t(s) * layers + l) * per_cache_elems;
                    ops::ggml::kv_store_bf16(kp, vp, kdev.as<float>(), vdev.as<float>(), take,
                                             pos, kvh, hd, maxctx, h);
                }
            }
        }
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const double prefill_evict = double(sched.pool.evictions);
        const double prefill_loads = double(sched.pool.host_loads);

        // Paged shared-pool decode steps: layer-major order across all active sequences.
        const double pt0 = now_seconds();
        for (int step = 0; step < steps; ++step) {
            const int pos = prefill + step;
            for (int l = 0; l < layers; ++l) {
                for (int s = 0; s < seqs; ++s) {
                    sched.store_bf16(s, l, kdev.as<float>(), vdev.as<float>(), 1, pos, kvh, hd,
                                     maxctx, 0, *stream);
                    sched.attention_bf16(s, l, qdev.as<float>(), 1, pos, qh, kvh, hd, maxctx, 0,
                                         0, outdev.as<float>(), *stream);
                }
            }
        }
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const double pt = now_seconds() - pt0;

        // Contiguous decode steps with identical order.
        const double ct0 = now_seconds();
        for (int step = 0; step < steps; ++step) {
            const int pos = prefill + step;
            for (int l = 0; l < layers; ++l) {
                for (int s = 0; s < seqs; ++s) {
                    const std::size_t idx = std::size_t(s) * layers + l;
                    std::uint16_t* kp = ck.as<std::uint16_t>() + idx * per_cache_elems;
                    std::uint16_t* vp = cv.as<std::uint16_t>() + idx * per_cache_elems;
                    ops::ggml::kv_store_bf16(kp, vp, kdev.as<float>(), vdev.as<float>(), 1, pos,
                                             kvh, hd, maxctx, h);
                    ops::ggml::attention_gqa_f32(qdev.as<float>(), kp, vp, 1, pos, maxctx, qh,
                                                 kvh, hd, outdev.as<float>(), h, 0.0f, 0, 0);
                }
            }
        }
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        const double ct = now_seconds() - ct0;

        const double tokens = double(seqs) * double(steps);
        const std::size_t contiguous_bytes = 2 * total_tables * per_cache_bytes;
        std::printf("multi-seq paged bench: sequences=%d layers=%d max_context=%d steps=%d "
                    "pool_pages=%d logical_pages=%d tpp=%d\n",
                    seqs, layers, maxctx, steps, pool_pages, logical_pages, tpp);
        std::printf("  memory: contiguous=%zu B (%.2f MiB) paged_pool=%zu B (%.2f MiB) "
                    "table_bytes=%zu B host_pinned=%zu B host_pages=%d "
                    "device_saving=%.2fx\n",
                    contiguous_bytes, contiguous_bytes / 1048576.0, sched.pool.pool_bytes,
                    sched.pool.pool_bytes / 1048576.0, sched.pool.table_bytes_total(),
                    sched.pool.host_pinned_bytes, sched.pool.host_pages_used,
                    double(contiguous_bytes) / double(sched.pool.pool_bytes));
        std::printf("  paged_stats: evictions=%.0f host_loads=%.0f prefetch=%llu "
                    "h2d_bytes=%llu d2h_bytes=%llu zero_bytes=%llu "
                    "(prefill evict=%.0f loads=%.0f)\n",
                    double(sched.pool.evictions), double(sched.pool.host_loads),
                    (unsigned long long)sched.pool.prefetch_calls,
                    (unsigned long long)sched.pool.h2d_bytes,
                    (unsigned long long)sched.pool.d2h_bytes,
                    (unsigned long long)sched.pool.zero_bytes, prefill_evict, prefill_loads);
        std::printf("  speed: paged=%.4f s (%.1f tok/s) contiguous=%.4f s (%.1f tok/s) "
                    "ratio=%.3fx\n",
                    pt, tokens / pt, ct, tokens / ct, ct / pt);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
