#pragma once
#include "engine/ops/ggml_kernels.h"
#include "engine/runtime/paged_kv_pool.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rocminfer::engine {

// Multi-sequence scheduler over one shared PagedKvPool. Every (sequence, layer) pair owns an
// independent device page table; all tables allocate physical 4 KiB pages from the same shared
// LRU pool, so active sequences compete for the bounded device budget and evicted dirty pages
// spill to bounded/reusable pinned host backing. The scheduler ensures needed page ranges are
// resident before store/attention, marks written pages dirty, and offers per-sequence prefetch
// and release/cleanup.
struct MultiSeqPagedKvScheduler {
    PagedKvPool pool;
    int sequences = 0;
    int layers = 0;
    int logical_pages = 0;
    int tpp = 1;
    int hot_layer_start = 0;
    std::vector<int> table_ids;

    void init(const Device& dev, Stream& main, Trace& tr, int seqs, int layer_count,
              int logical_pages_, int pool_pages, int tokens_per_page,
              const char* label = "kv_page_table") {
        if (seqs <= 0 || layer_count <= 0 || logical_pages_ <= 0 || tokens_per_page <= 0)
            throw std::invalid_argument("MultiSeqPagedKvScheduler: invalid geometry");
        sequences = seqs;
        layers = layer_count;
        logical_pages = logical_pages_;
        tpp = tokens_per_page;
        pool.init(dev, main, tr, pool_pages, logical_pages_);
        table_ids.assign(static_cast<std::size_t>(seqs) * std::size_t(layer_count), -1);
        for (int s = 0; s < seqs; ++s)
            for (int l = 0; l < layer_count; ++l)
                table_ids[static_cast<std::size_t>(s) * layers + l] =
                    pool.add_table(logical_pages_, main, label, s);
        // Layer-aware hot-page retention: keep a bounded slice of the highest layers resident
        // across decode passes so a tiny pool does not evict and reload the same tail layers
        // every step. Pins are advisory and fall back to normal LRU eviction under pressure.
        pool.pin_cap = pool_pages / 2;
        const int by_pool = std::max(1, pool_pages / std::max(1, seqs * 64));
        const int keep = std::max(1, std::min({layer_count, std::max(1, layer_count / 8), by_pool}));
        hot_layer_start = layer_count - keep;
    }

    int pages_needed(const std::vector<PagedKvPool::EnsureRequest>& reqs) const {
        int needed = 0;
        for (const auto& req : reqs)
            for (const auto& r : req.ranges) needed += std::max(0, r.second - r.first + 1);
        return needed;
    }

    void maybe_pin_layer(int layer, const std::vector<PagedKvPool::EnsureRequest>& reqs) {
        if (layer < hot_layer_start) return;
        const int needed = pages_needed(reqs);
        const int reserve = needed + std::max(1, pool.pool_pages / 16);
        pool.pin_cap = std::max(0, pool.pool_pages - reserve);
        for (const auto& req : reqs) pool.pin_ranges(req.tid, req.ranges);
    }

    int table_id(int seq, int layer) const {
        if (seq < 0 || seq >= sequences || layer < 0 || layer >= layers)
            throw std::out_of_range("MultiSeqPagedKvScheduler: sequence/layer out of range");
        return table_ids[static_cast<std::size_t>(seq) * layers + layer];
    }

    std::vector<std::pair<int, int>> position_page_ranges(int s0, int s1, int max_context,
                                                          int cache_rows) const {
        std::vector<std::pair<int, int>> ranges;
        if (s1 < s0) return ranges;
        const int rows = cache_rows > 0 ? cache_rows : max_context;
        const int max_page = logical_pages - 1;
        auto add_rows = [&](int r0, int r1) {
            if (r0 > r1) return;
            const int p0 = r0 / tpp;
            const int p1 = std::min(r1 / tpp, max_page);
            if (p0 <= p1) ranges.emplace_back(p0, p1);
        };
        if (cache_rows <= 0) {
            add_rows(std::max(s0, 0), std::min(s1, rows - 1));
            return ranges;
        }
        const int len = s1 - s0 + 1;
        if (len >= cache_rows) {
            add_rows(0, rows - 1);
            return ranges;
        }
        const int r0 = ((s0 % cache_rows) + cache_rows) % cache_rows;
        const int r1 = r0 + len - 1;
        if (r1 < cache_rows) {
            add_rows(r0, r1);
        } else {
            add_rows(r0, cache_rows - 1);
            add_rows(0, r1 - cache_rows);
        }
        return ranges;
    }

    void store_bf16(int seq, int layer, const float* k, const float* v, int tokens, int pos0,
                    int kv_heads, int head_dim, int max_context, int cache_rows, Stream& main) {
        if (tokens <= 0) return;
        const int tid = table_id(seq, layer);
        const auto ranges = position_page_ranges(pos0, pos0 + tokens - 1, max_context, cache_rows);
        pool.ensure_ranges_main(tid, ranges, main);
        ops::ggml::kv_store_paged_page_bf16(pool.table_dev(tid), k, v, tokens, pos0, kv_heads,
                                            head_dim, tpp, max_context, cache_rows,
                                            main.handle());
        pool.mark_dirty_ranges(tid, ranges);
    }

    void store_bf16_rows(const std::vector<int>& seqs, int layer, const float* k, const float* v,
                         const std::vector<int>& positions, int kv_heads, int head_dim,
                         int max_context, int cache_rows, Stream& main) {
        const int rows = static_cast<int>(seqs.size());
        if (rows <= 0) return;
        if (static_cast<int>(positions.size()) != rows)
            throw std::invalid_argument("store_bf16_rows: positions size mismatch");
        struct Run {
            int start;
            int end;
            int tid;
            std::vector<std::pair<int, int>> ranges;
        };
        std::vector<const std::uint64_t*> tables(static_cast<std::size_t>(rows));
        std::vector<Run> runs;
        std::vector<PagedKvPool::EnsureRequest> reqs;
        for (int r = 0; r < rows;) {
            const int seq = seqs[static_cast<std::size_t>(r)];
            int end = r + 1;
            while (end < rows && seqs[static_cast<std::size_t>(end)] == seq &&
                   positions[static_cast<std::size_t>(end)] ==
                       positions[static_cast<std::size_t>(end - 1)] + 1)
                ++end;
            const int tid = table_id(seq, layer);
            const int p0 = positions[static_cast<std::size_t>(r)];
            const int p1 = positions[static_cast<std::size_t>(end - 1)];
            auto ranges = position_page_ranges(p0, p1, max_context, cache_rows);
            reqs.push_back({tid, ranges});
            runs.push_back({r, end, tid, std::move(ranges)});
            r = end;
        }
        pool.ensure_multi_main(reqs, main);
        for (const Run& run : runs) {
            const std::uint64_t* tab = pool.table_dev(run.tid);
            for (int i = run.start; i < run.end; ++i)
                tables[static_cast<std::size_t>(i)] = tab;
        }
        ops::ggml::kv_store_paged_rows_bf16(
            tables.data(), positions.data(), rows, k, v, kv_heads, head_dim, tpp, max_context,
            cache_rows, main.handle());
        for (const Run& run : runs) pool.mark_dirty_ranges(run.tid, run.ranges);
    }

    void attention_bf16_rows(const std::vector<int>& seqs, int layer, const float* q,
                             const std::vector<int>& positions, int q_heads, int kv_heads,
                             int head_dim, int max_context, int cache_rows, int window,
                             float* out, Stream& main, float score_scale = 0.0f) {
        const int rows = static_cast<int>(seqs.size());
        if (rows <= 0) return;
        if (static_cast<int>(positions.size()) != rows)
            throw std::invalid_argument("attention_bf16_rows: positions size mismatch");
        std::vector<const std::uint64_t*> tables(static_cast<std::size_t>(rows));
        struct Run {
            int start;
            int end;
            int tid;
        };
        std::vector<Run> runs;
        std::vector<PagedKvPool::EnsureRequest> reqs;
        for (int r = 0; r < rows;) {
            const int seq = seqs[static_cast<std::size_t>(r)];
            int end = r + 1;
            while (end < rows && seqs[static_cast<std::size_t>(end)] == seq &&
                   positions[static_cast<std::size_t>(end)] ==
                       positions[static_cast<std::size_t>(end - 1)] + 1)
                ++end;
            const int tid = table_id(seq, layer);
            const int p0 = positions[static_cast<std::size_t>(r)];
            const int p1 = positions[static_cast<std::size_t>(end - 1)];
            const int s_min = (window > 0 && p0 - window + 1 > 0) ? (p0 - window + 1) : 0;
            auto ranges = position_page_ranges(s_min, p1, max_context, cache_rows);
            reqs.push_back({tid, std::move(ranges)});
            runs.push_back({r, end, tid});
            r = end;
        }
        pool.ensure_multi_main(reqs, main);
        maybe_pin_layer(layer, reqs);
        for (const Run& run : runs) {
            const std::uint64_t* tab = pool.table_dev(run.tid);
            for (int i = run.start; i < run.end; ++i)
                tables[static_cast<std::size_t>(i)] = tab;
        }
        ops::ggml::attention_gqa_paged_rows_f32(
            q, tables.data(), rows, positions.data(), q_heads, kv_heads, head_dim, tpp, out,
            main.handle(), score_scale, window, cache_rows);
    }

    // Fused store + attention residency pass for a batch of rows: the attention context ranges
    // already cover the current-row store pages, so one ensure/table flush and one coalesced
    // page-copy batch serve both kernels.
    void store_attention_bf16_rows(const std::vector<int>& seqs, int layer, const float* k,
                                   const float* v, const float* q,
                                   const std::vector<int>& positions, int q_heads, int kv_heads,
                                   int head_dim, int max_context, int cache_rows, int window,
                                   float* out, Stream& main, float score_scale = 0.0f) {
        const int rows = static_cast<int>(seqs.size());
        if (rows <= 0) return;
        if (static_cast<int>(positions.size()) != rows)
            throw std::invalid_argument("store_attention_bf16_rows: positions size mismatch");
        struct Run {
            int start;
            int end;
            int tid;
            std::vector<std::pair<int, int>> store_ranges;
        };
        std::vector<const std::uint64_t*> tables(static_cast<std::size_t>(rows));
        std::vector<Run> runs;
        std::vector<PagedKvPool::EnsureRequest> reqs;
        for (int r = 0; r < rows;) {
            const int seq = seqs[static_cast<std::size_t>(r)];
            int end = r + 1;
            while (end < rows && seqs[static_cast<std::size_t>(end)] == seq &&
                   positions[static_cast<std::size_t>(end)] ==
                       positions[static_cast<std::size_t>(end - 1)] + 1)
                ++end;
            const int tid = table_id(seq, layer);
            const int p0 = positions[static_cast<std::size_t>(r)];
            const int p1 = positions[static_cast<std::size_t>(end - 1)];
            const int s_min = (window > 0 && p0 - window + 1 > 0) ? (p0 - window + 1) : 0;
            auto attn_ranges = position_page_ranges(s_min, p1, max_context, cache_rows);
            auto store_ranges = position_page_ranges(p0, p1, max_context, cache_rows);
            reqs.push_back({tid, std::move(attn_ranges)});
            runs.push_back({r, end, tid, std::move(store_ranges)});
            r = end;
        }
        pool.ensure_multi_main(reqs, main);
        maybe_pin_layer(layer, reqs);
        for (const Run& run : runs) {
            const std::uint64_t* tab = pool.table_dev(run.tid);
            for (int i = run.start; i < run.end; ++i)
                tables[static_cast<std::size_t>(i)] = tab;
        }
        ops::ggml::kv_store_paged_rows_bf16(
            tables.data(), positions.data(), rows, k, v, kv_heads, head_dim, tpp, max_context,
            cache_rows, main.handle());
        for (const Run& run : runs) pool.mark_dirty_ranges(run.tid, run.store_ranges);
        ops::ggml::attention_gqa_paged_rows_f32(
            q, tables.data(), rows, positions.data(), q_heads, kv_heads, head_dim, tpp, out,
            main.handle(), score_scale, window, cache_rows);
    }

    void attention_bf16(int seq, int layer, const float* q, int tokens, int pos0, int q_heads,
                        int kv_heads, int head_dim, int max_context, int cache_rows,
                        int window, float* out, Stream& main, float score_scale = 0.0f) {
        if (tokens <= 0) return;
        ensure_attention(seq, layer, tokens, pos0, max_context, cache_rows, window, main);
        const int tid = table_id(seq, layer);
        ops::ggml::attention_gqa_paged_page_f32(q, pool.table_dev(tid), tokens, pos0, q_heads,
                                                kv_heads, head_dim, tpp, out, main.handle(),
                                                score_scale, window, cache_rows);
    }

    // Ensure (and pin for hot layers) the context page ranges a dense or sparse attention
    // pass will read. Split out so per-segment sparse kernels can share the residency
    // logic without going through the dense kernel.
    void ensure_attention(int seq, int layer, int tokens, int pos0, int max_context,
                          int cache_rows, int window, Stream& main) {
        if (tokens <= 0) return;
        const int tid = table_id(seq, layer);
        const int s_min = (window > 0 && pos0 - window + 1 > 0) ? (pos0 - window + 1) : 0;
        const int s_max = pos0 + tokens - 1;
        const auto ranges = position_page_ranges(s_min, s_max, max_context, cache_rows);
        pool.ensure_ranges_main(tid, ranges, main);
        if (layer >= hot_layer_start) {
            int needed = 0;
            for (const auto& r : ranges) needed += std::max(0, r.second - r.first + 1);
            const int reserve = needed + std::max(1, pool.pool_pages / 16);
            pool.pin_cap = std::max(0, pool.pool_pages - reserve);
            pool.pin_ranges(tid, ranges);
        }
    }

    void prefetch_attention(int seq, int layer, int tokens, int pos0, int max_context,
                            int cache_rows, int window, Stream& main) {
        if (tokens <= 0) return;
        const int tid = table_id(seq, layer);
        const int s_min = (window > 0 && pos0 - window + 1 > 0) ? (pos0 - window + 1) : 0;
        const int s_max = pos0 + tokens - 1;
        const auto ranges = position_page_ranges(s_min, s_max, max_context, cache_rows);
        pool.prefetch_ranges(tid, ranges, main);
    }

    void release_sequence(int seq, Stream& main) {
        if (seq < 0 || seq >= sequences) throw std::out_of_range("release_sequence: seq");
        pool.release_sequence(seq, main);
    }

    void reset(Stream& main) { pool.reset(main); }
};

} // namespace rocminfer::engine
