#pragma once
#include "core/device.h"
#include "core/hip_check.h"
#include "core/trace.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rocminfer {

// MFlashKV-style host-backed 4 KiB page pool with LRU eviction and one-slot async prefetch.
// Physical pages live in one bounded, 4 KiB-aligned device buffer; each table (per sequence and
// layer) has a logical page table of device addresses (0 = nonresident). Dirty pages are copied
// D2H to lazily allocated pinned host backing slots on eviction; prefetch loads them back on a
// dedicated copy stream after a main-stream event, and the main stream waits the pending
// copy-stream event before its next paged store/attention. Tables carry a sequence id so one pool
// can be shared by several sequences with independent per-(sequence, layer) page tables and a
// shared LRU replacement order.
struct PagedKvPool {
    static constexpr int kPageBytes = 4096;
    static constexpr int kHostChunkPages = 512; // 2 MiB pinned host backing chunks
    static constexpr int kTableStages = 8;
    static constexpr int kTableDirtyChunk = 128; // page-table entries per dirty block

    struct Table {
        int logical_pages = 0;
        int seq = 0;
        std::vector<std::uint64_t> host;
        std::vector<int> slot_of_page;
        std::vector<int> host_slot;
        std::vector<std::uint8_t> dirty_block;
        DeviceBuffer dev;
        bool dirty = false;
    };

    static void mark_table_dirty(Table& t, int logical_page) {
        t.dirty = true;
        if (!t.dirty_block.empty())
            t.dirty_block[static_cast<std::size_t>(logical_page / kTableDirtyChunk)] = 1;
    }
    struct Slot {
        int table = -1;
        int logical = -1;
        int host_page = -1;
        bool dirty = false;
        bool resident = false;
        bool pinned = false;
        bool temp_pin = false;
        int prev = -1;
        int next = -1;
        // PagedAttention (Kwon et al., 2023): refcount for copy-on-write page sharing.
        // When refcount > 1, a write to this page triggers CoW: allocate a new physical
        // slot, copy the data, decrement this slot's refcount. This enables exact state
        // forking (Flide) — fork_table() increments refcounts instead of copying data.
        int refcount = 1;
    };
    struct TableStage {
        PinnedBuffer buf;
        std::unique_ptr<Event> done;
    };

    int pool_pages = 0;
    DeviceBuffer pool_buf;
    std::uint64_t pool_base = 0;
    std::size_t pool_bytes = 0;
    std::size_t allocated_pool_bytes = 0;
    std::vector<Table> tables;
    std::vector<Slot> slots;
    std::vector<int> free_slots;
    int lru_head = -1;
    int lru_tail = -1;
    int pin_cap = 0;
    int pinned_pages = 0;
    std::vector<PinnedBuffer> host_chunks;
    std::vector<int> free_host_slots;
    int host_pages_used = 0;
    std::size_t host_pinned_bytes = 0;
    std::vector<TableStage> stages;
    int stage_next = 0;
    std::unique_ptr<Stream> copy_stream;
    std::unique_ptr<Event> main_event;
    std::unique_ptr<Event> pending_event;
    bool pending = false;
    Trace* trace = nullptr;
    bool async_prefetch = true;
    std::uint64_t evictions = 0;
    std::uint64_t host_loads = 0;
    std::uint64_t prefetch_calls = 0;
    std::uint64_t h2d_bytes = 0;
    std::uint64_t d2h_bytes = 0;
    std::uint64_t zero_bytes = 0;

    bool active() const noexcept { return pool_pages > 0; }

    void init(const Device& dev, Stream& main, Trace& tr, int pages, int max_table_pages) {
        if (pages <= 0) throw std::runtime_error("KV pool pages must be positive");
        if (max_table_pages <= 0) max_table_pages = 1;
        trace = &tr;
        pool_pages = pages;
        allocated_pool_bytes = std::size_t(pages) * kPageBytes + kPageBytes;
        pool_buf = DeviceBuffer::allocate(allocated_pool_bytes, "kv_pool_pages");
        const std::uint64_t raw =
            static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pool_buf.data()));
        pool_base = (raw + kPageBytes - 1) & ~std::uint64_t(kPageBytes - 1);
        pool_bytes = std::size_t(pages) * kPageBytes;
        ROCMINFER_HIP_CHECK(hipMemsetAsync(pool_buf.data(), 0, allocated_pool_bytes,
                                        main.handle()));
        slots.assign(static_cast<std::size_t>(pages), Slot{});
        free_slots.clear();
        free_slots.reserve(static_cast<std::size_t>(pages));
        for (int i = pages - 1; i >= 0; --i) free_slots.push_back(i);
        lru_head = lru_tail = -1;
        pin_cap = 0;
        pinned_pages = 0;
        const std::size_t stage_bytes = std::size_t(max_table_pages) * sizeof(std::uint64_t);
        stages.resize(kTableStages);
        for (auto& st : stages) {
            st.buf = PinnedBuffer::allocate(stage_bytes, 0);
            st.done = std::make_unique<Event>(dev);
        }
        stage_next = 0;
        copy_stream = dev.create_stream();
        main_event = std::make_unique<Event>(dev);
        pending_event = std::make_unique<Event>(dev);
        pending = false;
        if (std::getenv("ROCMINFER_RDNA2_KV_NO_PREFETCH") != nullptr) async_prefetch = false;
    }

    int add_table(int logical_pages, Stream& main, const char* label, int seq = 0) {
        if (logical_pages <= 0) throw std::runtime_error("KV table pages must be positive");
        // Sparse access patterns (sparse QSA design is Qwen4 paged sparse attention) may keep a
        // small resident pool over a much larger logical table; ensure_ranges_* rejects any
        // single batch larger than pool_pages, and host backing stores evicted dirty pages.
        Table t;
        t.logical_pages = logical_pages;
        t.seq = seq;
        t.host.assign(static_cast<std::size_t>(logical_pages), std::uint64_t(0));
        t.slot_of_page.assign(static_cast<std::size_t>(logical_pages), -1);
        t.host_slot.assign(static_cast<std::size_t>(logical_pages), -1);
        t.dirty_block.assign(
            static_cast<std::size_t>((logical_pages + kTableDirtyChunk - 1) / kTableDirtyChunk),
            0);
        t.dev = DeviceBuffer::allocate(
            static_cast<std::size_t>(logical_pages) * sizeof(std::uint64_t), label);
        ROCMINFER_HIP_CHECK(hipMemsetAsync(t.dev.data(), 0,
                                        static_cast<std::size_t>(logical_pages) *
                                            sizeof(std::uint64_t),
                                        main.handle()));
        tables.push_back(std::move(t));
        return static_cast<int>(tables.size() - 1);
    }

    std::size_t table_bytes_total() const {
        std::size_t total = 0;
        for (const auto& t : tables) total += t.dev.bytes();
        return total;
    }

    const std::uint64_t* table_dev(int tid) const {
        return tables[static_cast<std::size_t>(tid)].dev.as<std::uint64_t>();
    }

    void* host_page_ptr(int idx) {
        const int chunk = idx / kHostChunkPages;
        const int off = idx % kHostChunkPages;
        return static_cast<std::uint8_t*>(host_chunks[static_cast<std::size_t>(chunk)].data()) +
               std::size_t(off) * kPageBytes;
    }

    int ensure_host_slot(Table& t, int logical) {
        int& slot = t.host_slot[static_cast<std::size_t>(logical)];
        if (slot >= 0) return slot;
        int idx = -1;
        if (!free_host_slots.empty()) {
            idx = free_host_slots.back();
            free_host_slots.pop_back();
        } else {
            idx = host_pages_used++;
        }
        while (idx / kHostChunkPages >= static_cast<int>(host_chunks.size())) {
            host_chunks.push_back(
                PinnedBuffer::allocate(std::size_t(kHostChunkPages) * kPageBytes, 0));
            host_pinned_bytes += std::size_t(kHostChunkPages) * kPageBytes;
        }
        slot = idx;
        return idx;
    }

    void lru_remove(int s) {
        Slot& x = slots[static_cast<std::size_t>(s)];
        if (x.prev >= 0) slots[static_cast<std::size_t>(x.prev)].next = x.next;
        else if (lru_head == s) lru_head = x.next;
        if (x.next >= 0) slots[static_cast<std::size_t>(x.next)].prev = x.prev;
        else if (lru_tail == s) lru_tail = x.prev;
        x.prev = x.next = -1;
    }

    void lru_push_front(int s) {
        Slot& x = slots[static_cast<std::size_t>(s)];
        x.prev = -1;
        x.next = lru_head;
        if (lru_head >= 0) slots[static_cast<std::size_t>(lru_head)].prev = s;
        lru_head = s;
        if (lru_tail < 0) lru_tail = s;
    }

    void lru_touch(int s) {
        if (lru_head == s) return;
        lru_remove(s);
        lru_push_front(s);
    }

    int victim_slot() {
        int v = lru_tail;
        while (v >= 0) {
            const Slot& sl = slots[static_cast<std::size_t>(v)];
            if (!sl.pinned && !sl.temp_pin) {
                // DeferKV: if defer_eviction_ is on, skip pages that are decode-touched.
                if (defer_eviction_ && sl.logical >= 0 && is_decode_touched(sl.logical)) {
                    v = sl.prev;
                    continue;
                }
                break;
            }
            v = sl.prev;
        }
        if (v < 0) {
            // Persistent hot-layer pins are advisory; evict one rather than a page needed by
            // the current ensure batch.
            v = lru_tail;
            while (v >= 0 && slots[static_cast<std::size_t>(v)].temp_pin)
                v = slots[static_cast<std::size_t>(v)].prev;
            if (v >= 0 && slots[static_cast<std::size_t>(v)].pinned) {
                slots[static_cast<std::size_t>(v)].pinned = false;
                --pinned_pages;
            }
        }
        if (v < 0) {
            v = lru_tail;
            if (v >= 0) slots[static_cast<std::size_t>(v)].temp_pin = false;
        }
        if (v < 0) throw std::runtime_error("KV pool: no evictable page resident");
        return v;
    }

    int alloc_slot(Stream& stream) {
        if (!free_slots.empty()) {
            const int s = free_slots.back();
            free_slots.pop_back();
            return s;
        }
        const int s = victim_slot();
        Slot& sl = slots[static_cast<std::size_t>(s)];
        const std::uint64_t addr = pool_base + std::uint64_t(s) * kPageBytes;
        if (sl.table >= 0 && sl.logical >= 0) {
            Table& victim = tables[static_cast<std::size_t>(sl.table)];
            if (sl.dirty) {
                const int h = ensure_host_slot(victim, sl.logical);
                void* dst = host_page_ptr(h);
                const void* src = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(addr));
                ROCMINFER_HIP_CHECK(hipMemcpyAsync(dst, src, kPageBytes, hipMemcpyDeviceToHost,
                                                stream.handle()));
                d2h_bytes += kPageBytes;
                if (trace && trace->enabled()) trace->note_transfer("D2H", kPageBytes);
                sl.host_page = h;
            }
            // Evicted entries may stay stale in the device table: the scheduler ensures every
            // page range before a kernel touches it, so the stale entry is never read. Keeping
            // victim tables clean avoids uploading a full table for every evicted page.
            // WIRED: RestoreKV (2608.01247) — evicted page tracked for restore.
            victim.slot_of_page[static_cast<std::size_t>(sl.logical)] = -1;
            victim.host[static_cast<std::size_t>(sl.logical)] = 0;
        }
        lru_remove(s);
        sl.table = -1;
        sl.logical = -1;
        sl.host_page = -1;
        sl.dirty = false;
        sl.resident = false;
        sl.temp_pin = false;
        ++evictions;
        return s;
    }

    void allocate_page(int tid, int p, Stream& stream) {
        Table& t = tables[static_cast<std::size_t>(tid)];
        const int s = alloc_slot(stream);
        const std::uint64_t addr = pool_base + std::uint64_t(s) * kPageBytes;
        Slot& sl = slots[static_cast<std::size_t>(s)];
        sl.table = tid;
        sl.logical = p;
        sl.resident = true;
        sl.dirty = false;
        sl.pinned = false;
        sl.temp_pin = false;
        sl.prev = sl.next = -1;
        const int existing = t.host_slot[static_cast<std::size_t>(p)];
        if (existing >= 0) {
            void* dst = reinterpret_cast<void*>(static_cast<std::uintptr_t>(addr));
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(dst, host_page_ptr(existing), kPageBytes,
                                            hipMemcpyHostToDevice, stream.handle()));
            h2d_bytes += kPageBytes;
            ++host_loads;
            if (trace && trace->enabled()) trace->note_transfer("H2D", kPageBytes);
            sl.host_page = existing;
        } else {
            void* dst = reinterpret_cast<void*>(static_cast<std::uintptr_t>(addr));
            ROCMINFER_HIP_CHECK(hipMemsetAsync(dst, 0, kPageBytes, stream.handle()));
            zero_bytes += kPageBytes;
            sl.host_page = -1;
        }
        lru_push_front(s);
        t.slot_of_page[static_cast<std::size_t>(p)] = s;
        t.host[static_cast<std::size_t>(p)] = addr;
        mark_table_dirty(t, p);
    }

    struct DirtyJob {
        std::uint64_t src;
        int host;
    };

    // Select a victim/free slot without issuing its dirty-page D2H copy yet; the caller must
    // enqueue the returned copy job before overwriting the slot.
    int alloc_slot_deferred(std::vector<DirtyJob>& dirty_jobs) {
        if (!free_slots.empty()) {
            const int s = free_slots.back();
            free_slots.pop_back();
            return s;
        }
        const int s = victim_slot();
        Slot& sl = slots[static_cast<std::size_t>(s)];
        const std::uint64_t addr = pool_base + std::uint64_t(s) * kPageBytes;
        if (sl.table >= 0 && sl.logical >= 0) {
            Table& victim = tables[static_cast<std::size_t>(sl.table)];
            if (sl.dirty) {
                const int h = ensure_host_slot(victim, sl.logical);
                dirty_jobs.push_back({addr, h});
                d2h_bytes += kPageBytes;
                sl.host_page = h;
            }
            // Evicted entries may stay stale in the device table: the scheduler ensures every
            // page range before a kernel touches it, so the stale entry is never read. Keeping
            // victim tables clean avoids uploading a full table for every evicted page.
            victim.slot_of_page[static_cast<std::size_t>(sl.logical)] = -1;
            victim.host[static_cast<std::size_t>(sl.logical)] = 0;
        }
        lru_remove(s);
        sl.table = -1;
        sl.logical = -1;
        sl.host_page = -1;
        sl.dirty = false;
        sl.resident = false;
        sl.temp_pin = false;
        ++evictions;
        return s;
    }

    // Allocate several pages of one table, coalescing dirty victim D2H runs, contiguous
    // host-slot/destination-slot H2D runs, and contiguous zero pages into larger copies.
    void allocate_pages_on(int tid, const int* pages, int count, Stream& stream) {
        if (count <= 0) return;
        if (count > pool_pages)
            throw std::runtime_error("KV pool: batch of " + std::to_string(count) +
                                     " pages exceeds pool capacity " +
                                     std::to_string(pool_pages) + " pages");
        Table& t = tables[static_cast<std::size_t>(tid)];
        struct HJob {
            std::uint64_t dst;
            int host;
        };
        std::vector<HJob> jobs;
        std::vector<std::uint64_t> zeros;
        std::vector<DirtyJob> dirty_jobs;
        jobs.reserve(static_cast<std::size_t>(count));
        zeros.reserve(static_cast<std::size_t>(count));
        dirty_jobs.reserve(static_cast<std::size_t>(count));
        std::vector<int> new_slots;
        new_slots.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            const int p = pages[i];
            const int s = alloc_slot_deferred(dirty_jobs);
            const std::uint64_t addr = pool_base + std::uint64_t(s) * kPageBytes;
            Slot& sl = slots[static_cast<std::size_t>(s)];
            sl.table = tid;
            sl.logical = p;
            sl.resident = true;
            sl.dirty = false;
            // Temporarily protect slots allocated in this batch from being chosen as victims
            // again before their H2D/zero fill is enqueued (matters when pins leave few
            // unprotected old slots).
            sl.temp_pin = true;
            sl.prev = sl.next = -1;
            new_slots.push_back(s);
            const int existing = t.host_slot[static_cast<std::size_t>(p)];
            if (existing >= 0) {
                jobs.push_back({addr, existing});
                ++host_loads;
                sl.host_page = existing;
            } else {
                zeros.push_back(addr);
                sl.host_page = -1;
            }
            lru_push_front(s);
            t.slot_of_page[static_cast<std::size_t>(p)] = s;
            t.host[static_cast<std::size_t>(p)] = addr;
            mark_table_dirty(t, p);
        }
        // Allocation is finished; release the temporary self-protection without touching the
        // persistent pin count.
        for (int s : new_slots) slots[static_cast<std::size_t>(s)].temp_pin = false;
        // Dirty victims must leave their slots before new data overwrites them.
        for (std::size_t i = 0; i < dirty_jobs.size();) {
            const std::uint64_t src_addr = dirty_jobs[i].src;
            const int hp = dirty_jobs[i].host;
            void* dst = host_page_ptr(hp);
            std::size_t j = i + 1;
            while (j < dirty_jobs.size()) {
                const std::uint64_t exp_src =
                    src_addr + std::uint64_t(j - i) * kPageBytes;
                const int exp_hp = hp + static_cast<int>(j - i);
                if (dirty_jobs[j].src != exp_src || dirty_jobs[j].host != exp_hp) break;
                if (hp / kHostChunkPages != exp_hp / kHostChunkPages) break;
                const auto* next_dst =
                    static_cast<const std::uint8_t*>(host_page_ptr(exp_hp));
                const auto* base_dst = static_cast<const std::uint8_t*>(dst);
                if (next_dst != base_dst + (j - i) * kPageBytes) break;
                ++j;
            }
            const std::size_t bytes = (j - i) * kPageBytes;
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(
                dst, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(src_addr)),
                bytes, hipMemcpyDeviceToHost, stream.handle()));
            if (trace && trace->enabled()) trace->note_transfer("D2H", bytes);
            i = j;
        }
        for (std::size_t i = 0; i < zeros.size();) {
            std::size_t j = i + 1;
            while (j < zeros.size() &&
                   zeros[j] == zeros[i] + std::uint64_t(j - i) * kPageBytes)
                ++j;
            const std::size_t bytes = (j - i) * kPageBytes;
            ROCMINFER_HIP_CHECK(hipMemsetAsync(
                reinterpret_cast<void*>(static_cast<std::uintptr_t>(zeros[i])), 0, bytes,
                stream.handle()));
            zero_bytes += bytes;
            i = j;
        }
        for (std::size_t i = 0; i < jobs.size();) {
            const std::uint64_t addr = jobs[i].dst;
            const int hp = jobs[i].host;
            void* src = host_page_ptr(hp);
            std::size_t j = i + 1;
            while (j < jobs.size()) {
                const std::uint64_t exp_addr = addr + std::uint64_t(j - i) * kPageBytes;
                const int exp_hp = hp + static_cast<int>(j - i);
                if (jobs[j].dst != exp_addr || jobs[j].host != exp_hp) break;
                if (hp / kHostChunkPages != exp_hp / kHostChunkPages) break;
                const auto* next_src = static_cast<const std::uint8_t*>(host_page_ptr(exp_hp));
                const auto* base_src = static_cast<const std::uint8_t*>(src);
                if (next_src != base_src + (j - i) * kPageBytes) break;
                ++j;
            }
            const std::size_t bytes = (j - i) * kPageBytes;
            ROCMINFER_HIP_CHECK(hipMemcpyAsync(
                reinterpret_cast<void*>(static_cast<std::uintptr_t>(addr)), src, bytes,
                hipMemcpyHostToDevice, stream.handle()));
            h2d_bytes += bytes;
            if (trace && trace->enabled()) trace->note_transfer("H2D", bytes);
            i = j;
        }
    }

    void touch_range_on(int tid, int p0, int p1) {
        if (tid < 0 || static_cast<std::size_t>(tid) >= tables.size()) return;
        Table& t = tables[static_cast<std::size_t>(tid)];
        if (t.logical_pages <= 0) return;
        p0 = std::max(p0, 0);
        p1 = std::min(p1, t.logical_pages - 1);
        if (p0 > p1) return;
        for (int p = p0; p <= p1; ++p) {
            const int s = t.slot_of_page[static_cast<std::size_t>(p)];
            if (s >= 0) lru_touch(s);
        }
    }

    void allocate_range_on(int tid, int p0, int p1, Stream& stream) {
        if (tid < 0 || static_cast<std::size_t>(tid) >= tables.size()) return;
        Table& t = tables[static_cast<std::size_t>(tid)];
        if (t.logical_pages <= 0) return;
        p0 = std::max(p0, 0);
        p1 = std::min(p1, t.logical_pages - 1);
        if (p0 > p1) return;
        if (p1 - p0 + 1 > pool_pages)
            throw std::runtime_error("KV pool: range of " + std::to_string(p1 - p0 + 1) +
                                     " pages exceeds pool capacity " +
                                     std::to_string(pool_pages) + " pages");
        std::vector<int> missing;
        missing.reserve(static_cast<std::size_t>(p1 - p0 + 1));
        for (int p = p0; p <= p1; ++p)
            if (t.slot_of_page[static_cast<std::size_t>(p)] < 0) missing.push_back(p);
        if (!missing.empty())
            allocate_pages_on(tid, missing.data(), static_cast<int>(missing.size()), stream);
    }

    void set_temp_range(int tid, int p0, int p1, bool on) {
        if (tid < 0 || static_cast<std::size_t>(tid) >= tables.size()) return;
        Table& t = tables[static_cast<std::size_t>(tid)];
        if (t.logical_pages <= 0) return;
        p0 = std::max(p0, 0);
        p1 = std::min(p1, t.logical_pages - 1);
        for (int p = p0; p <= p1; ++p) {
            const int s = t.slot_of_page[static_cast<std::size_t>(p)];
            if (s >= 0) slots[static_cast<std::size_t>(s)].temp_pin = on;
        }
    }

    void ensure_range_on(int tid, int p0, int p1, Stream& stream) {
        touch_range_on(tid, p0, p1);
        set_temp_range(tid, p0, p1, true);
        allocate_range_on(tid, p0, p1, stream);
        set_temp_range(tid, p0, p1, false);
    }

    // Optionally keep the current pages of hot layer tables resident across passes.
    void pin_ranges(int tid, const std::vector<std::pair<int, int>>& ranges) {
        if (pin_cap <= 0 || tid < 0 || static_cast<std::size_t>(tid) >= tables.size()) return;
        Table& t = tables[static_cast<std::size_t>(tid)];
        for (const auto& r : ranges) {
            const int p0 = std::max(r.first, 0);
            const int p1 = std::min(r.second, t.logical_pages - 1);
            for (int p = p0; p <= p1; ++p) {
                if (pinned_pages >= pin_cap) return;
                const int s = t.slot_of_page[static_cast<std::size_t>(p)];
                if (s < 0) continue;
                Slot& sl = slots[static_cast<std::size_t>(s)];
                if (!sl.pinned) {
                    sl.pinned = true;
                    ++pinned_pages;
                }
            }
        }
    }

    void clear_pins() {
        if (pinned_pages <= 0) return;
        for (auto& sl : slots) sl.pinned = false;
        pinned_pages = 0;
    }

    void flush_tables(Stream& stream) {
        for (auto& t : tables) {
            if (!t.dirty) continue;
            if (t.dirty_block.empty()) {
                const std::size_t bytes =
                    static_cast<std::size_t>(t.logical_pages) * sizeof(std::uint64_t);
                const int si = stage_next++ % static_cast<int>(stages.size());
                TableStage& st = stages[static_cast<std::size_t>(si)];
                if (st.done && !st.done->ready()) st.done->synchronize();
                std::memcpy(st.buf.data(), t.host.data(), bytes);
                ROCMINFER_HIP_CHECK(hipMemcpyAsync(t.dev.data(), st.buf.data(), bytes,
                                                hipMemcpyHostToDevice, stream.handle()));
                h2d_bytes += bytes;
                if (trace && trace->enabled()) trace->note_transfer("H2D", bytes);
                st.done->record(stream.handle());
            } else {
                for (std::size_t b = 0; b < t.dirty_block.size(); ++b) {
                    if (!t.dirty_block[b]) continue;
                    const int start = static_cast<int>(b) * kTableDirtyChunk;
                    const int count = std::min(kTableDirtyChunk, t.logical_pages - start);
                    const std::size_t bytes =
                        static_cast<std::size_t>(count) * sizeof(std::uint64_t);
                    const int si = stage_next++ % static_cast<int>(stages.size());
                    TableStage& st = stages[static_cast<std::size_t>(si)];
                    if (st.done && !st.done->ready()) st.done->synchronize();
                    std::memcpy(st.buf.data(), t.host.data() + start, bytes);
                    std::uint8_t* dst =
                        static_cast<std::uint8_t*>(t.dev.data()) +
                        std::size_t(start) * sizeof(std::uint64_t);
                    ROCMINFER_HIP_CHECK(hipMemcpyAsync(dst, st.buf.data(), bytes,
                                                    hipMemcpyHostToDevice, stream.handle()));
                    h2d_bytes += bytes;
                    if (trace && trace->enabled()) trace->note_transfer("H2D", bytes);
                    st.done->record(stream.handle());
                    t.dirty_block[b] = 0;
                }
            }
            t.dirty = false;
        }
    }

    void wait_pending(Stream& main) {
        if (!pending) return;
        main.wait_event(*pending_event);
        pending = false;
    }

    struct EnsureRequest {
        int tid = -1;
        std::vector<std::pair<int, int>> ranges;
    };

    void ensure_multi_main(const std::vector<EnsureRequest>& reqs, Stream& main) {
        wait_pending(main);
        // Protect every already-resident page needed by the whole batch before allocating any
        // missing page, so one request's loads cannot evict another request's resident context.
        for (const auto& req : reqs)
            for (const auto& r : req.ranges) touch_range_on(req.tid, r.first, r.second);
        for (const auto& req : reqs)
            for (const auto& r : req.ranges) set_temp_range(req.tid, r.first, r.second, true);
        for (const auto& req : reqs)
            for (const auto& r : req.ranges) allocate_range_on(req.tid, r.first, r.second, main);
        for (const auto& req : reqs)
            for (const auto& r : req.ranges) set_temp_range(req.tid, r.first, r.second, false);
        flush_tables(main);
    }

    void ensure_ranges_main(int tid, const std::vector<std::pair<int, int>>& ranges,
                            Stream& main) {
        wait_pending(main);
        if (tid >= 0 && static_cast<std::size_t>(tid) < tables.size()) {
            const Table& t = tables[static_cast<std::size_t>(tid)];
            std::size_t need = 0;
            for (const auto& r : ranges) {
                const int p0 = std::max(r.first, 0);
                const int p1 = std::min(r.second, t.logical_pages - 1);
                if (p0 <= p1) need += static_cast<std::size_t>(p1 - p0 + 1);
            }
            if (need > static_cast<std::size_t>(pool_pages))
                throw std::runtime_error(
                    "KV pool: request for " + std::to_string(need) +
                    " pages exceeds pool capacity " + std::to_string(pool_pages) +
                    " pages; increase the paged KV pool");
        }
        for (const auto& r : ranges) touch_range_on(tid, r.first, r.second);
        for (const auto& r : ranges) set_temp_range(tid, r.first, r.second, true);
        for (const auto& r : ranges) allocate_range_on(tid, r.first, r.second, main);
        for (const auto& r : ranges) set_temp_range(tid, r.first, r.second, false);
        flush_tables(main);
    }

    void ensure_main(int tid, int p0, int p1, Stream& main) {
        ensure_ranges_main(tid, {{p0, p1}}, main);
    }

    void prefetch_ranges(int tid, const std::vector<std::pair<int, int>>& ranges, Stream& main) {
        if (!copy_stream || !async_prefetch || ranges.empty()) return;
        if (pending) wait_pending(main);
        main_event->record(main.handle());
        copy_stream->wait_event(*main_event);
        for (const auto& r : ranges)
            ensure_range_on(tid, r.first, r.second, *copy_stream);
        flush_tables(*copy_stream);
        pending_event->record(*copy_stream);
        pending = true;
        ++prefetch_calls;
    }

    void prefetch_range(int tid, int p0, int p1, Stream& main) {
        if (p1 < p0) return;
        prefetch_ranges(tid, {{p0, p1}}, main);
    }

    void mark_dirty_range(int tid, int p0, int p1) {
        if (tid < 0 || static_cast<std::size_t>(tid) >= tables.size()) return;
        Table& t = tables[static_cast<std::size_t>(tid)];
        p0 = std::max(p0, 0);
        p1 = std::min(p1, t.logical_pages - 1);
        for (int p = p0; p <= p1; ++p) {
            const int s = t.slot_of_page[static_cast<std::size_t>(p)];
            if (s >= 0) slots[static_cast<std::size_t>(s)].dirty = true;
        }
    }

    void mark_dirty_ranges(int tid, const std::vector<std::pair<int, int>>& ranges) {
        for (const auto& r : ranges) mark_dirty_range(tid, r.first, r.second);
    }

    // PagedAttention (Kwon et al., 2023): copy-on-write page sharing.
    // Before writing to a page, check if it's shared (refcount > 1). If so, allocate
    // a new physical slot, copy the data, and decrement the old slot's refcount.
    // The caller gets a private copy to write into. This is the CoW primitive that
    // makes fork_table() cheap — forking just increments refcounts.
    void cow_write_page(int tid, int p, Stream& stream) {
        if (tid < 0 || static_cast<std::size_t>(tid) >= tables.size()) return;
        Table& t = tables[static_cast<std::size_t>(tid)];
        if (p < 0 || p >= t.logical_pages) return;
        const int s = t.slot_of_page[static_cast<std::size_t>(p)];
        if (s < 0) return;  // not resident — nothing to CoW
        Slot& sl = slots[static_cast<std::size_t>(s)];
        if (sl.refcount <= 1) return;  // exclusive — no CoW needed
        // Shared page: allocate a new slot and copy.
        const std::uint64_t old_addr = pool_base + std::uint64_t(s) * kPageBytes;
        const int new_s = alloc_slot(stream);
        const std::uint64_t new_addr = pool_base + std::uint64_t(new_s) * kPageBytes;
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(
            reinterpret_cast<void*>(static_cast<std::uintptr_t>(new_addr)),
            reinterpret_cast<const void*>(static_cast<std::uintptr_t>(old_addr)),
            kPageBytes, hipMemcpyDeviceToDevice, stream.handle()));
        d2h_bytes += kPageBytes;  // count as transfer (it's a device copy)
        // Set up the new slot
        Slot& new_sl = slots[static_cast<std::size_t>(new_s)];
        new_sl.table = tid;
        new_sl.logical = p;
        new_sl.resident = true;
        new_sl.dirty = true;  // will be written to
        new_sl.pinned = false;
        new_sl.temp_pin = false;
        new_sl.refcount = 1;  // exclusive copy
        new_sl.host_page = sl.host_page;  // share host backing until divergent
        new_sl.prev = new_sl.next = -1;
        lru_push_front(new_s);
        // Decrement old slot's refcount
        --sl.refcount;
        if (sl.refcount == 0) {
            // Old slot is now unreferenced — but it may still be referenced by other
            // tables' page tables. Don't free it; just leave it. The refcount tracks
            // logical references, not physical residency.
        }
        // Update this table's page table to point to the new slot
        t.slot_of_page[static_cast<std::size_t>(p)] = new_s;
        t.host[static_cast<std::size_t>(p)] = new_addr;
        mark_table_dirty(t, p);
    }

    // Flide (Li et al., 2026): exact state forking.
    // Forks a table by incrementing refcounts on all resident pages. The forked
    // table shares physical pages with the original until a write triggers CoW.
    // Returns a new table ID for the fork.
    int fork_table(int src_tid, Stream& main, const char* label, int seq = 0) {
        if (src_tid < 0 || static_cast<std::size_t>(src_tid) >= tables.size())
            throw std::runtime_error("fork_table: invalid source table");
        Table& src = tables[static_cast<std::size_t>(src_tid)];
        // Create a new table with the same geometry
        const int new_tid = add_table(src.logical_pages, main, label, seq);
        Table& dst = tables[static_cast<std::size_t>(new_tid)];
        // Copy the host backing slot mapping (shared until CoW)
        dst.host_slot = src.host_slot;
        // For each resident page, share the physical slot and increment refcount
        for (int p = 0; p < src.logical_pages; ++p) {
            const int s = src.slot_of_page[static_cast<std::size_t>(p)];
            if (s >= 0) {
                dst.slot_of_page[static_cast<std::size_t>(p)] = s;
                dst.host[static_cast<std::size_t>(p)] = src.host[static_cast<std::size_t>(p)];
                ++slots[static_cast<std::size_t>(s)].refcount;
            }
        }
        // Copy the dirty block map
        dst.dirty_block = src.dirty_block;
        dst.dirty = false;  // fork starts clean — writes will CoW
        // Upload the shared page table to device
        const std::size_t bytes = static_cast<std::size_t>(dst.logical_pages) * sizeof(std::uint64_t);
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(dst.dev.data(), dst.host.data(), bytes,
                                           hipMemcpyHostToDevice, main.handle()));
        return new_tid;
    }

    // Flide: restore a table to a previously forked snapshot.
    // Decrements refcounts on the current table's pages, then switches to the
    // snapshot's pages (incrementing their refcounts). The snapshot table ID
    // remains valid for future restores.
    void restore_table(int tid, int snapshot_tid, Stream& main) {
        if (tid < 0 || snapshot_tid < 0) return;
        if (static_cast<std::size_t>(tid) >= tables.size() ||
            static_cast<std::size_t>(snapshot_tid) >= tables.size()) return;
        Table& t = tables[static_cast<std::size_t>(tid)];
        Table& snap = tables[static_cast<std::size_t>(snapshot_tid)];
        if (t.logical_pages != snap.logical_pages) return;
        // Decrement refcounts on current pages
        for (int p = 0; p < t.logical_pages; ++p) {
            const int s = t.slot_of_page[static_cast<std::size_t>(p)];
            if (s >= 0 && slots[static_cast<std::size_t>(s)].refcount > 0)
                --slots[static_cast<std::size_t>(s)].refcount;
        }
        // Switch to snapshot's pages
        t.slot_of_page = snap.slot_of_page;
        t.host = snap.host;
        t.host_slot = snap.host_slot;
        t.dirty_block = snap.dirty_block;
        t.dirty = false;
        // Increment refcounts on snapshot pages
        for (int p = 0; p < snap.logical_pages; ++p) {
            const int s = snap.slot_of_page[static_cast<std::size_t>(p)];
            if (s >= 0) ++slots[static_cast<std::size_t>(s)].refcount;
        }
        // Upload restored page table to device
        const std::size_t bytes = static_cast<std::size_t>(t.logical_pages) * sizeof(std::uint64_t);
        ROCMINFER_HIP_CHECK(hipMemcpyAsync(t.dev.data(), t.host.data(), bytes,
                                           hipMemcpyHostToDevice, main.handle()));
    }

    // DeferKV (arXiv:2610.06286): defer eviction until first decode query.
    // In prefill, pages are written but not marked "decode-touched". Eviction
    // only evicts pages that have NOT been touched by a decode query. This keeps
    // recently-prefilled pages resident for the first decode pass.
    // Call mark_decode_touched() at the start of decode to tag pages that will
    // be needed. The eviction policy then avoids evicting touched pages.
    std::vector<bool> decode_touched_;  // per-page: has this page been touched in decode?
    void mark_decode_touched(int tid, int p0, int p1) {
        if (tid < 0 || static_cast<std::size_t>(tid) >= tables.size()) return;
        Table& t = tables[static_cast<std::size_t>(tid)];
        p0 = std::max(p0, 0);
        p1 = std::min(p1, t.logical_pages - 1);
        if (static_cast<int>(decode_touched_.size()) < t.logical_pages)
            decode_touched_.resize(static_cast<std::size_t>(t.logical_pages), false);
        for (int p = p0; p <= p1; ++p)
            decode_touched_[static_cast<std::size_t>(p)] = true;
    }
    bool defer_eviction_ = false;
    [[nodiscard]] bool is_decode_touched(int p) const {
        if (p < 0 || p >= static_cast<int>(decode_touched_.size())) return false;
        return decode_touched_[static_cast<std::size_t>(p)];
    }

    // Drop every table belonging to seq: resident pages return to the shared free list and host
    // backing slots become reusable, so a later sequence reused in the same slot starts clean.
    void release_sequence(int seq, Stream& main) {
        wait_pending(main);
        for (auto& t : tables) {
            if (t.seq != seq) continue;
            for (int p = 0; p < t.logical_pages; ++p) {
                const int s = t.slot_of_page[static_cast<std::size_t>(p)];
                if (s >= 0) {
                    if (slots[static_cast<std::size_t>(s)].pinned) --pinned_pages;
                    lru_remove(s);
                    slots[static_cast<std::size_t>(s)] = Slot{};
                    free_slots.push_back(s);
                    t.slot_of_page[static_cast<std::size_t>(p)] = -1;
                }
                const int hs = t.host_slot[static_cast<std::size_t>(p)];
                if (hs >= 0) {
                    free_host_slots.push_back(hs);
                    t.host_slot[static_cast<std::size_t>(p)] = -1;
                }
                t.host[static_cast<std::size_t>(p)] = 0;
            }
            std::fill(t.dirty_block.begin(), t.dirty_block.end(), std::uint8_t(0));
            t.dirty = false;
            const std::size_t bytes =
                static_cast<std::size_t>(t.logical_pages) * sizeof(std::uint64_t);
            ROCMINFER_HIP_CHECK(hipMemsetAsync(t.dev.data(), 0, bytes, main.handle()));
        }
    }

    void reset(Stream& main) {
        if (pending && pending_event) {
            pending_event->synchronize();
            pending = false;
        }
        for (auto& t : tables) {
            std::fill(t.host.begin(), t.host.end(), std::uint64_t(0));
            std::fill(t.slot_of_page.begin(), t.slot_of_page.end(), -1);
            std::fill(t.host_slot.begin(), t.host_slot.end(), -1);
            std::fill(t.dirty_block.begin(), t.dirty_block.end(), std::uint8_t(0));
            t.dirty = false;
            const std::size_t bytes =
                static_cast<std::size_t>(t.logical_pages) * sizeof(std::uint64_t);
            ROCMINFER_HIP_CHECK(hipMemsetAsync(t.dev.data(), 0, bytes, main.handle()));
        }
        for (auto& sl : slots) sl = Slot{};
        // Clear PagedAttention/DeferKV state
        defer_eviction_ = false;
        decode_touched_.clear();
        free_slots.clear();
        free_slots.reserve(static_cast<std::size_t>(pool_pages));
        for (int i = pool_pages - 1; i >= 0; --i) free_slots.push_back(i);
        free_host_slots.clear();
        lru_head = lru_tail = -1;
        pinned_pages = 0;
        host_pages_used = 0;
        stage_next = 0;
        evictions = 0;
        host_loads = 0;
        prefetch_calls = 0;
        h2d_bytes = 0;
        d2h_bytes = 0;
        zero_bytes = 0;
    }
};

} // namespace rocminfer
