// Correctness/oracle tests for the multi-sequence shared paged-KV scheduler: per-sequence page
// tables over one bounded shared LRU pool, forced cross-sequence eviction/reload, sequence
// release/reuse, and ring/window cache mapping against contiguous BF16 references.
#include "rdna2/core/device.h"
#include "rdna2/core/hip_check.h"
#include "rdna2/ops/ggml_kernels.h"
#include "rdna2/runtime/multi_seq_kv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

using namespace ninfer::rdna2;

namespace {

struct LayerData {
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> q;
};

template <typename T>
std::vector<T> d2h(const DeviceBuffer& buf, std::size_t count, Stream& stream) {
    std::vector<T> out(count);
    NINFER_HIP_CHECK(hipMemcpyAsync(out.data(), buf.data(), count * sizeof(T),
                                    hipMemcpyDeviceToHost, stream.handle()));
    NINFER_HIP_CHECK(hipStreamSynchronize(stream.handle()));
    return out;
}

void upload_slice(DeviceBuffer& dst, const std::vector<float>& src, std::size_t offset,
                  std::size_t count, hipStream_t h) {
    NINFER_HIP_CHECK(hipMemcpyAsync(dst.data(), src.data() + offset, count * sizeof(float),
                                    hipMemcpyHostToDevice, h));
}

bool reference_attention(Stream& stream, const LayerData& d, int len, int pos0, int nq,
                         int qh, int kvh, int hd, int maxctx, int cache_rows, int window,
                         const DeviceBuffer& kchunk, const DeviceBuffer& vchunk,
                         DeviceBuffer& qdev, DeviceBuffer& outdev, DeviceBuffer& kcache,
                         DeviceBuffer& vcache, std::vector<float>& out, int chunk) {
    const auto h = stream.handle();
    const int row_count = cache_rows > 0 ? cache_rows : maxctx;
    const std::size_t cache_elems = std::size_t(row_count) * kvh * hd;
    // Fill the contiguous flat cache with the same chunk order as the paged scheduler.
    for (int pos = 0; pos < len; pos += chunk) {
        const int take = std::min(chunk, len - pos);
        const std::size_t off = std::size_t(pos) * kvh * hd;
        const std::size_t count = std::size_t(take) * kvh * hd;
        upload_slice(const_cast<DeviceBuffer&>(kchunk), d.k, off, count, h);
        upload_slice(const_cast<DeviceBuffer&>(vchunk), d.v, off, count, h);
        ops::ggml::kv_store_bf16(kcache.as<std::uint16_t>(), vcache.as<std::uint16_t>(),
                                 kchunk.as<float>(), vchunk.as<float>(), take, pos, kvh, hd,
                                 maxctx, h, cache_rows);
    }
    (void)cache_elems;
    upload_slice(qdev, d.q, 0, std::size_t(nq) * qh * hd, h);
    ops::ggml::attention_gqa_f32(qdev.as<float>(), kcache.as<std::uint16_t>(),
                                 vcache.as<std::uint16_t>(), nq, pos0, maxctx, qh, kvh, hd,
                                 outdev.as<float>(), h, 0.0f, window, cache_rows);
    NINFER_HIP_CHECK(hipStreamSynchronize(h));
    out = d2h<float>(outdev, std::size_t(nq) * qh * hd, stream);
    return true;
}

bool test_flat_shared_pool(Device& device, Stream& stream) {
    const auto h = stream.handle();
    TraceOptions to;
    Trace tr(to, device, h);
    const int qh = 16, kvh = 2, hd = 256, tpp = 2, maxctx = 128;
    const int logical = maxctx / tpp; // 64 pages per table
    const int layers = 3, seqs = 3, pool_pages = 72;
    MultiSeqPagedKvScheduler sched;
    sched.init(device, stream, tr, seqs, layers, logical, pool_pages, tpp,
               "multi_seq_page_table");
    std::mt19937 rng(31415);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    const std::vector<int> lens = {128, 104, 124};
    const int nq = 4;
    std::vector<std::vector<LayerData>> data(static_cast<std::size_t>(seqs),
                                             std::vector<LayerData>(layers));
    for (int s = 0; s < seqs; ++s) {
        for (int l = 0; l < layers; ++l) {
            LayerData& d = data[static_cast<std::size_t>(s)][static_cast<std::size_t>(l)];
            const std::size_t kv_elems = std::size_t(lens[s]) * kvh * hd;
            const std::size_t q_elems = std::size_t(nq) * qh * hd;
            d.k.resize(kv_elems);
            d.v.resize(kv_elems);
            d.q.resize(q_elems);
            for (float& x : d.k) x = dist(rng);
            for (float& x : d.v) x = dist(rng);
            for (float& x : d.q) x = dist(rng);
        }
    }
    const int chunk = 32;
    const std::size_t chunk_elems = std::size_t(chunk) * kvh * hd;
    const std::size_t q_elems = std::size_t(nq) * qh * hd;
    DeviceBuffer kchunk = DeviceBuffer::allocate(chunk_elems * 4, "msp_kchunk");
    DeviceBuffer vchunk = DeviceBuffer::allocate(chunk_elems * 4, "msp_vchunk");
    DeviceBuffer qdev = DeviceBuffer::allocate(q_elems * 4, "msp_q");
    DeviceBuffer out_paged = DeviceBuffer::allocate(q_elems * 4, "msp_op");
    DeviceBuffer out_ref = DeviceBuffer::allocate(q_elems * 4, "msp_or");
    const std::size_t flat_bytes = std::size_t(maxctx) * kvh * hd * 2;
    DeviceBuffer kref = DeviceBuffer::allocate(flat_bytes, "msp_kref");
    DeviceBuffer vref = DeviceBuffer::allocate(flat_bytes, "msp_vref");

    // Store all sequences/layers in interleaved chunks so the shared pool thrashes across tables.
    int max_len = 0;
    for (int len : lens) max_len = std::max(max_len, len);
    for (int pos = 0; pos < max_len; pos += chunk) {
        for (int s = 0; s < seqs; ++s) {
            if (pos >= lens[s]) continue;
            const int take = std::min(chunk, lens[s] - pos);
            const std::size_t off = std::size_t(pos) * kvh * hd;
            const std::size_t count = std::size_t(take) * kvh * hd;
            for (int l = 0; l < layers; ++l) {
                const LayerData& d =
                    data[static_cast<std::size_t>(s)][static_cast<std::size_t>(l)];
                upload_slice(kchunk, d.k, off, count, h);
                upload_slice(vchunk, d.v, off, count, h);
                sched.store_bf16(s, l, kchunk.as<float>(), vchunk.as<float>(), take, pos, kvh,
                                 hd, maxctx, 0, stream);
            }
        }
    }
    NINFER_HIP_CHECK(hipStreamSynchronize(h));

    double max_abs = 0.0;
    double max_mag = 0.0;
    for (int s = 0; s < seqs; ++s) {
        const int pos0 = lens[s] - nq;
        for (int l = layers - 1; l >= 0; --l) {
            const LayerData& d =
                data[static_cast<std::size_t>(s)][static_cast<std::size_t>(l)];
            upload_slice(qdev, d.q, 0, q_elems, h);
            sched.attention_bf16(s, l, qdev.as<float>(), nq, pos0, qh, kvh, hd, maxctx, 0, 0,
                                 out_paged.as<float>(), stream);
            NINFER_HIP_CHECK(hipStreamSynchronize(h));
            std::vector<float> op = d2h<float>(out_paged, q_elems, stream);
            std::vector<float> orf;
            reference_attention(stream, d, lens[s], pos0, nq, qh, kvh, hd, maxctx, 0, 0,
                                kchunk, vchunk, qdev, out_ref, kref, vref, orf, chunk);
            for (std::size_t i = 0; i < op.size(); ++i) {
                max_abs = std::max(max_abs, std::fabs(double(op[i]) - double(orf[i])));
                max_mag = std::max(max_mag, std::fabs(double(orf[i])));
            }
        }
    }
    // Table/LRU oracle.
    bool tables_ok = true;
    std::set<int> resident_slots;
    std::set<std::uint64_t> resident_addrs;
    const std::uint64_t pool_lo = sched.pool.pool_base;
    const std::uint64_t pool_hi = pool_lo + sched.pool.pool_bytes;
    for (std::size_t tid = 0; tid < sched.pool.tables.size(); ++tid) {
        const PagedKvPool::Table& t = sched.pool.tables[tid];
        if (t.seq != int(tid) / layers || t.logical_pages != logical) tables_ok = false;
        for (int p = 0; p < t.logical_pages; ++p) {
            const int sl = t.slot_of_page[static_cast<std::size_t>(p)];
            if (sl < 0) {
                if (t.host[static_cast<std::size_t>(p)] != 0) tables_ok = false;
                continue;
            }
            const auto& slot = sched.pool.slots[static_cast<std::size_t>(sl)];
            const std::uint64_t addr = t.host[static_cast<std::size_t>(p)];
            if (slot.table != int(tid) || slot.logical != p || !slot.resident) tables_ok = false;
            if (addr != pool_lo + std::uint64_t(sl) * PagedKvPool::kPageBytes) tables_ok = false;
            if (addr < pool_lo || addr >= pool_hi || (addr & 4095u) != 0) tables_ok = false;
            if (!resident_slots.insert(sl).second) tables_ok = false;
            if (!resident_addrs.insert(addr).second) tables_ok = false;
        }
    }
    const std::size_t resident_count = resident_slots.size();
    const bool evicted = sched.pool.evictions > 0 && sched.pool.host_loads > 0 &&
                         sched.pool.d2h_bytes > 0 && sched.pool.h2d_bytes > 0;
    const bool bound_ok = sched.pool.pool_bytes ==
                              std::size_t(pool_pages) * PagedKvPool::kPageBytes &&
                          sched.pool.allocated_pool_bytes ==
                              std::size_t(pool_pages) * PagedKvPool::kPageBytes + 4096 &&
                          resident_count <= std::size_t(pool_pages);
    const bool value_ok = max_abs <= 1e-5;

    // Release sequence 1, verify its tables are cleared and no host slot is shared, then reuse
    // it with fresh data and re-check against the reference.
    sched.release_sequence(1, stream);
    NINFER_HIP_CHECK(hipStreamSynchronize(h));
    bool release_ok = true;
    if (sched.pool.free_host_slots.empty()) {
        // only require host slots freed if seq 1 had spilled any dirty page; it must have under
        // this forced-eviction schedule
        release_ok = false;
    }
    for (std::size_t tid = 0; tid < sched.pool.tables.size(); ++tid) {
        PagedKvPool::Table& t = sched.pool.tables[tid];
        if (t.seq != 1) continue;
        for (int p = 0; p < t.logical_pages; ++p) {
            if (t.slot_of_page[static_cast<std::size_t>(p)] != -1 ||
                t.host[static_cast<std::size_t>(p)] != 0 ||
                t.host_slot[static_cast<std::size_t>(p)] != -1)
                release_ok = false;
        }
        std::vector<std::uint64_t> table_host(static_cast<std::size_t>(t.logical_pages));
        NINFER_HIP_CHECK(hipMemcpyAsync(table_host.data(), t.dev.data(),
                                        table_host.size() * sizeof(std::uint64_t),
                                        hipMemcpyDeviceToHost, h));
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        for (std::uint64_t v : table_host)
            if (v != 0) release_ok = false;
    }
    // Verify live tables never share a host backing slot.
    std::set<int> live_host_slots;
    for (const auto& t : sched.pool.tables) {
        for (int hs : t.host_slot) {
            if (hs >= 0 && !live_host_slots.insert(hs).second) release_ok = false;
        }
    }
    for (int l = 0; l < layers; ++l) {
        LayerData d;
        d.k.resize(std::size_t(lens[1]) * kvh * hd);
        d.v.resize(d.k.size());
        d.q.resize(q_elems);
        for (float& x : d.k) x = dist(rng);
        for (float& x : d.v) x = dist(rng);
        for (float& x : d.q) x = dist(rng);
        for (int pos = 0; pos < lens[1]; pos += chunk) {
            const int take = std::min(chunk, lens[1] - pos);
            const std::size_t off = std::size_t(pos) * kvh * hd;
            const std::size_t count = std::size_t(take) * kvh * hd;
            upload_slice(kchunk, d.k, off, count, h);
            upload_slice(vchunk, d.v, off, count, h);
            sched.store_bf16(1, l, kchunk.as<float>(), vchunk.as<float>(), take, pos, kvh, hd,
                             maxctx, 0, stream);
        }
        const int pos0 = lens[1] - nq;
        upload_slice(qdev, d.q, 0, q_elems, h);
        sched.attention_bf16(1, l, qdev.as<float>(), nq, pos0, qh, kvh, hd, maxctx, 0, 0,
                             out_paged.as<float>(), stream);
        NINFER_HIP_CHECK(hipStreamSynchronize(h));
        std::vector<float> op = d2h<float>(out_paged, q_elems, stream);
        std::vector<float> orf;
        reference_attention(stream, d, lens[1], pos0, nq, qh, kvh, hd, maxctx, 0, 0, kchunk,
                            vchunk, qdev, out_ref, kref, vref, orf, chunk);
        for (std::size_t i = 0; i < op.size(); ++i)
            max_abs = std::max(max_abs, std::fabs(double(op[i]) - double(orf[i])));
    }
    // Release handles uninitialized kref/vref contents for rows not written? All queried rows
    // were written above; keep kref/vref used.
    (void)max_mag;
    const bool ok = tables_ok && evicted && bound_ok && value_ok && release_ok;
    std::printf("multi-seq paged flat: max_abs=%.4g tables=%d evict=%llu loads=%llu "
                "pool=%zu resident<=%d host_pinned=%zu release=%d %s\n",
                max_abs, int(tables_ok), (unsigned long long)sched.pool.evictions,
                (unsigned long long)sched.pool.host_loads, sched.pool.pool_bytes, pool_pages,
                sched.pool.host_pinned_bytes, int(release_ok), ok ? "PASS" : "FAIL");
    return ok;
}

bool test_ring_window(Device& device, Stream& stream) {
    const auto h = stream.handle();
    TraceOptions to;
    Trace tr(to, device, h);
    const int qh = 16, kvh = 2, hd = 256, tpp = 2;
    const int cache_rows = 32, maxctx = 64, window = 24;
    const int logical = cache_rows / tpp; // 16 pages
    const int layers = 2, seqs = 2, pool_pages = 20;
    MultiSeqPagedKvScheduler sched;
    sched.init(device, stream, tr, seqs, layers, logical, pool_pages, tpp,
               "multi_seq_ring_table");
    std::mt19937 rng(27182);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    const std::vector<int> lens = {48, 40};
    const int nq = 4, chunk = 16;
    const std::size_t chunk_elems = std::size_t(chunk) * kvh * hd;
    const std::size_t q_elems = std::size_t(nq) * qh * hd;
    DeviceBuffer kchunk = DeviceBuffer::allocate(chunk_elems * 4, "msr_kchunk");
    DeviceBuffer vchunk = DeviceBuffer::allocate(chunk_elems * 4, "msr_vchunk");
    DeviceBuffer qdev = DeviceBuffer::allocate(q_elems * 4, "msr_q");
    DeviceBuffer out_paged = DeviceBuffer::allocate(q_elems * 4, "msr_op");
    DeviceBuffer out_ref = DeviceBuffer::allocate(q_elems * 4, "msr_or");
    const std::size_t flat_bytes = std::size_t(cache_rows) * kvh * hd * 2;
    DeviceBuffer kref = DeviceBuffer::allocate(flat_bytes, "msr_kref");
    DeviceBuffer vref = DeviceBuffer::allocate(flat_bytes, "msr_vref");
    double max_abs = 0.0;
    for (int s = 0; s < seqs; ++s) {
        for (int l = 0; l < layers; ++l) {
            LayerData d;
            d.k.resize(std::size_t(lens[s]) * kvh * hd);
            d.v.resize(d.k.size());
            d.q.resize(q_elems);
            for (float& x : d.k) x = dist(rng);
            for (float& x : d.v) x = dist(rng);
            for (float& x : d.q) x = dist(rng);
            for (int pos = 0; pos < lens[s]; pos += chunk) {
                const int take = std::min(chunk, lens[s] - pos);
                const std::size_t off = std::size_t(pos) * kvh * hd;
                const std::size_t count = std::size_t(take) * kvh * hd;
                upload_slice(kchunk, d.k, off, count, h);
                upload_slice(vchunk, d.v, off, count, h);
                sched.store_bf16(s, l, kchunk.as<float>(), vchunk.as<float>(), take, pos, kvh,
                                 hd, maxctx, cache_rows, stream);
            }
            const int pos0 = lens[s] - nq;
            upload_slice(qdev, d.q, 0, q_elems, h);
            sched.attention_bf16(s, l, qdev.as<float>(), nq, pos0, qh, kvh, hd, maxctx,
                                 cache_rows, window, out_paged.as<float>(), stream);
            NINFER_HIP_CHECK(hipStreamSynchronize(h));
            std::vector<float> op = d2h<float>(out_paged, q_elems, stream);
            std::vector<float> orf;
            reference_attention(stream, d, lens[s], pos0, nq, qh, kvh, hd, maxctx, cache_rows,
                                window, kchunk, vchunk, qdev, out_ref, kref, vref, orf, chunk);
            double loc_abs = 0.0;
            for (std::size_t i = 0; i < op.size(); ++i)
                loc_abs = std::max(loc_abs, std::fabs(double(op[i]) - double(orf[i])));
            if (loc_abs > 1e-5)
                std::fprintf(stderr, "ring mismatch s=%d l=%d max_abs=%.6g\n", s, l, loc_abs);
            max_abs = std::max(max_abs, loc_abs);
        }
    }
    const bool ok = max_abs <= 1e-5;
    std::printf("multi-seq paged ring/window: max_abs=%.4g evict=%llu loads=%llu %s\n",
                max_abs, (unsigned long long)sched.pool.evictions,
                (unsigned long long)sched.pool.host_loads, ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main() {
    try {
        Device device;
        auto stream = device.create_stream();
        const bool ok = test_flat_shared_pool(device, *stream) &&
                        test_ring_window(device, *stream);
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
