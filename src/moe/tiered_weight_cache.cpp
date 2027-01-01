#include "moe/tiered_weight_cache.h"

#include "core/hip_check.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace rocminfer::moe {

TieredWeightCache::TieredWeightCache(ExpertStore store, const Device& device,
                                       Stream& stream, Config config,
                                       PrefillStager* stager, Trace* trace)
    : store_(std::move(store)),
      device_(device),
      stream_(stream),
      config_(config),
      stager_(stager),
      trace_(trace),
      residency_(1, {1}, {1}) {
    if (store_.layers() <= 0)
        throw std::invalid_argument("TieredWeightCache: ExpertStore has no layers");
    if (config_.ring_slots > 0 && stager_ == nullptr) {
        PrefillStager::Config sc;
        sc.ring_slots = config_.ring_slots;
        sc.io_threads = std::max(1, config_.io_threads);
        owned_stager_ =
            std::make_unique<PrefillStager>(store_, device_, stream_, sc);
        stager_ = owned_stager_.get();
    }
    if (config_.vram_base != nullptr) {
        vram_base_ = config_.vram_base;
        vram_arena_bytes_ = config_.vram_base_bytes;
    } else if (config_.vram_bytes > 0) {
        owned_vram_ = DeviceBuffer::allocate(config_.vram_bytes, "tiered_weight_cache_vram");
        vram_base_ = owned_vram_.data();
        vram_arena_bytes_ = config_.vram_bytes;
    }
    if (vram_base_ == nullptr || vram_arena_bytes_ == 0)
        throw std::invalid_argument("TieredWeightCache: no VRAM arena");
}

TieredWeightCache::~TieredWeightCache() {
    finish_all_pending_host_batches();
    try {
        if (direct_copy_done_) direct_copy_done_->synchronize();
        for (const auto& layer_events : host_copy_event_) {
            for (const auto& ev : layer_events)
                if (ev && !ev->ready()) ev->synchronize();
        }
    } catch (...) {
    }
}

void TieredWeightCache::finish_pending_host_batch(int layer) {
    if (layer < 0 || static_cast<std::size_t>(layer) >= pending_host_batches_.size()) return;
    auto& pending_ref = pending_host_batches_[static_cast<std::size_t>(layer)];
    if (!pending_ref) return;
    auto pending = std::move(pending_ref);
    const std::size_t li = static_cast<std::size_t>(layer);
    try {
        auto span = (trace_ && trace_->enabled())
                        ? trace_->span("moe.tiered_async_batch_wait", pending->bytes)
                        : Trace::SpanScope();
        pending->read.get();
    } catch (...) {
        for (int slot : pending->slots) {
            if (slot < 0 || static_cast<std::size_t>(slot) >= host_reserved_[li].size()) continue;
            auto& reserved = host_reserved_[li][static_cast<std::size_t>(slot)];
            if (reserved > 0) --reserved;
        }
        throw;
    }

    for (std::size_t i = 0; i < pending->experts.size(); ++i) {
        const int expert = pending->experts[i];
        const int slot = pending->slots[i];
        const std::size_t si = static_cast<std::size_t>(slot);
        host_slot_expert_[li][si] = expert;
        host_stamp_[li][si] = ++clock_;
        host_heat_[li][si] = 0.0;
        host_epoch_[li][si] = host_pass_epoch_;
        host_map_[li][static_cast<std::size_t>(expert)] = slot;
        --host_reserved_[li][si];
        ++stats_.host_admissions;
    }
    stats_.host_read_bytes += pending->bytes;
}

void TieredWeightCache::finish_all_pending_host_batches() noexcept {
    for (std::size_t layer = 0; layer < pending_host_batches_.size(); ++layer) {
        try {
            finish_pending_host_batch(static_cast<int>(layer));
        } catch (...) {
        }
    }
}

void TieredWeightCache::configure(const std::vector<int>& vram_slots_per_layer,
                                   const std::vector<int>& host_slots_per_layer) {
    finish_all_pending_host_batches();
    const int L = store_.layers();
    if (static_cast<int>(vram_slots_per_layer.size()) != L)
        throw std::invalid_argument("TieredWeightCache: vram slot vector size mismatch");
    if (!host_slots_per_layer.empty() &&
        static_cast<int>(host_slots_per_layer.size()) != L)
        throw std::invalid_argument("TieredWeightCache: host slot vector size mismatch");

    std::vector<int> experts_per_layer(static_cast<std::size_t>(L));
    std::vector<int> residency_slots(static_cast<std::size_t>(L), 1);
    layer_active_.assign(static_cast<std::size_t>(L), 0);
    vram_slots_.assign(static_cast<std::size_t>(L), 0);
    for (int l = 0; l < L; ++l) {
        const std::size_t li = static_cast<std::size_t>(l);
        if (store_.experts(l) <= 0 || store_.slot_bytes(l) == 0) {
            // Dense-only layer: no experts. ExpertResidency still needs positive dummy
            // geometry; TieredWeightCache refuses access to inactive layers.
            experts_per_layer[li] = 1;
            residency_slots[li] = 1;
            continue;
        }
        if (vram_slots_per_layer[li] <= 0)
            throw std::invalid_argument("TieredWeightCache: active layer needs a VRAM slot");
        layer_active_[li] = 1;
        experts_per_layer[li] = store_.experts(l);
        vram_slots_[li] = vram_slots_per_layer[li];
        residency_slots[li] = vram_slots_[li];
    }
    residency_ = ExpertResidency(L, experts_per_layer, residency_slots);

    layer_vram_base_.assign(static_cast<std::size_t>(L), 0);
    layer_vram_bytes_.assign(static_cast<std::size_t>(L), 0);
    layer_vram_version_.assign(static_cast<std::size_t>(L), 0);
    std::uint64_t cursor = 0;
    for (int l = 0; l < L; ++l) {
        const std::size_t li = static_cast<std::size_t>(l);
        if (!layer_active_[li]) continue;
        layer_vram_base_[li] = cursor;
        layer_vram_bytes_[li] = store_.slot_bytes(l);
        cursor += std::uint64_t(vram_slots_[li]) * layer_vram_bytes_[li];
    }
    if (cursor > vram_arena_bytes_)
        throw std::invalid_argument("TieredWeightCache: VRAM slots exceed the arena");
    vram_bytes_used_ = cursor;

    host_slots_ = host_slots_per_layer;
    host_slots_.resize(static_cast<std::size_t>(L), 0);
    host_map_.assign(static_cast<std::size_t>(L), {});
    host_slot_expert_.assign(static_cast<std::size_t>(L), {});
    host_stamp_.assign(static_cast<std::size_t>(L), {});
    host_heat_.assign(static_cast<std::size_t>(L), {});
    host_reserved_.assign(static_cast<std::size_t>(L), {});
    host_epoch_.assign(static_cast<std::size_t>(L), {});
    host_copy_event_.clear();
    host_copy_event_.resize(static_cast<std::size_t>(L));
    debug_verified_slot_expert_.assign(static_cast<std::size_t>(L), {});
    host_slabs_.clear();
    host_slabs_.resize(static_cast<std::size_t>(L));
    pending_host_batches_.clear();
    pending_host_batches_.resize(static_cast<std::size_t>(L));
    for (int l = 0; l < L; ++l) {
        const std::size_t li = static_cast<std::size_t>(l);
        if (!layer_active_[li]) host_slots_[li] = 0;
        const std::size_t ex = static_cast<std::size_t>(store_.experts(l));
        const std::size_t hs = static_cast<std::size_t>(std::max(0, host_slots_[li]));
        host_map_[li].assign(ex, -1);
        host_slot_expert_[li].assign(hs, -1);
        host_stamp_[li].assign(hs, 0);
        host_heat_[li].assign(hs, 0.0);
        host_reserved_[li].assign(hs, 0);
        host_epoch_[li].assign(hs, 0);
        host_copy_event_[li].resize(hs);
        debug_verified_slot_expert_[li].assign(
            static_cast<std::size_t>(vram_slots_[li]), -1);
        if (hs > 0)
            host_slabs_[li].resize((hs + kHostSlabSlots - 1) / kHostSlabSlots);
    }
    configured_ = true;
}

int TieredWeightCache::vram_quota(int layer) const {
    if (layer < 0 || static_cast<std::size_t>(layer) >= vram_slots_.size()) return 0;
    return vram_slots_[static_cast<std::size_t>(layer)];
}

int TieredWeightCache::host_quota(int layer) const {
    if (layer < 0 || static_cast<std::size_t>(layer) >= host_slots_.size()) return 0;
    return host_slots_[static_cast<std::size_t>(layer)];
}

std::uint64_t TieredWeightCache::resident_host_slots() {
    // Complete pending reads before taking the snapshot; async admissions become
    // resident only after their bytes are ready and their map entries are published.
    finish_all_pending_host_batches();
    std::uint64_t count = 0;
    for (const auto& layer : host_slot_expert_)
        for (const int expert : layer)
            if (expert >= 0) ++count;
    return count;
}

std::uint64_t TieredWeightCache::resident_host_bytes() {
    finish_all_pending_host_batches();
    std::uint64_t bytes = 0;
    for (std::size_t layer = 0; layer < host_slot_expert_.size(); ++layer) {
        std::uint64_t count = 0;
        for (const int expert : host_slot_expert_[layer])
            if (expert >= 0) ++count;
        bytes += count * store_.slot_bytes(static_cast<int>(layer));
    }
    return bytes;
}

void* TieredWeightCache::vram_slot_ptr(int layer, int vram_slot) const {
    const std::size_t li = static_cast<std::size_t>(layer);
    return static_cast<std::uint8_t*>(vram_base_) + layer_vram_base_[li] +
           std::uint64_t(vram_slot) * layer_vram_bytes_[li];
}

std::uint8_t* TieredWeightCache::host_slot_ptr(int layer, int host_slot) {
    const std::size_t li = static_cast<std::size_t>(layer);
    const std::size_t local = static_cast<std::size_t>(host_slot);
    const std::size_t slab = local / kHostSlabSlots;
    const std::size_t off = local % kHostSlabSlots;
    PinnedBuffer& buf = host_slabs_[li][slab];
    if (!buf.data()) {
        std::lock_guard<std::mutex> lk(host_mu_);
        if (!buf.data()) {
            const std::size_t total = static_cast<std::size_t>(host_slots_[li]);
            const std::size_t slots_in_slab =
                std::min<std::size_t>(kHostSlabSlots, total - slab * kHostSlabSlots);
            const std::size_t bytes = slots_in_slab *
                                       static_cast<std::size_t>(store_.slot_bytes(layer));
            buf = PinnedBuffer::allocate(bytes, 0);
            stats_.host_slab_bytes += bytes;
            stats_.host_slab_allocations += 1;
        }
    }
    return static_cast<std::uint8_t*>(buf.data()) +
           off * static_cast<std::size_t>(store_.slot_bytes(layer));
}

int TieredWeightCache::host_find(int layer, int expert) const {
    if (layer < 0 || static_cast<std::size_t>(layer) >= host_map_.size()) return -1;
    const auto& m = host_map_[static_cast<std::size_t>(layer)];
    if (expert < 0 || static_cast<std::size_t>(expert) >= m.size()) return -1;
    return m[static_cast<std::size_t>(expert)];
}

int TieredWeightCache::alloc_host_slot(int layer, int expert) {
    const std::size_t li = static_cast<std::size_t>(layer);
    const int slots = host_slots_[li];
    if (slots <= 0) return -1;
    // Free slot first.
    for (int s = 0; s < slots; ++s) {
        if (host_slot_expert_[li][static_cast<std::size_t>(s)] >= 0) continue;
        if (host_reserved_[li][static_cast<std::size_t>(s)] != 0) continue;
        if (host_copy_event_[li][static_cast<std::size_t>(s)] &&
            !host_copy_event_[li][static_cast<std::size_t>(s)]->ready()) {
            ++stats_.host_evict_skips_inflight;
            continue;
        }
        return s;
    }
    // Evict: skip prefetch-reserved, active-set-epoch-protected and in-flight-copy slots,
    // then pick the coldest slot (heat, then LRU stamp).
    int victim = -1;
    double best_heat = std::numeric_limits<double>::infinity();
    std::uint64_t best_stamp = std::numeric_limits<std::uint64_t>::max();
    for (int s = 0; s < slots; ++s) {
        const std::size_t si = static_cast<std::size_t>(s);
        if (host_slot_expert_[li][si] < 0) continue;
        if (host_reserved_[li][si] != 0) {
            ++stats_.host_evict_skips_reserved;
            continue;
        }
        if (host_pass_epoch_ != 0 && host_epoch_[li][si] == host_pass_epoch_) {
            ++stats_.host_evict_skips_epoch;
            continue;
        }
        if (host_copy_event_[li][si] && !host_copy_event_[li][si]->ready()) {
            ++stats_.host_evict_skips_inflight;
            continue;
        }
        const double h = host_heat_[li][si];
        if (victim < 0 || h < best_heat ||
            (h == best_heat && host_stamp_[li][si] < best_stamp)) {
            victim = s;
            best_heat = h;
            best_stamp = host_stamp_[li][si];
        }
    }
    if (victim < 0) return -1;
    const std::size_t vi = static_cast<std::size_t>(victim);
    const int old_expert = host_slot_expert_[li][vi];
    if (old_expert >= 0 &&
        static_cast<std::size_t>(old_expert) < host_map_[li].size())
        host_map_[li][static_cast<std::size_t>(old_expert)] = -1;
    host_slot_expert_[li][vi] = -1;
    host_epoch_[li][vi] = 0;
    ++stats_.host_evictions;
    return victim;
}

void TieredWeightCache::h2d_from_host(int layer, int vram_slot, int host_slot) {
    const std::size_t bytes = static_cast<std::size_t>(store_.slot_bytes(layer));
    void* dst = vram_slot_ptr(layer, vram_slot);
    const std::uint8_t* src = host_slot_ptr(layer, host_slot);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice,
                                        stream_.handle()));
    const std::size_t li = static_cast<std::size_t>(layer);
    const std::size_t hs = static_cast<std::size_t>(host_slot);
    if (!host_copy_event_[li][hs]) host_copy_event_[li][hs] = std::make_unique<Event>(device_);
    host_copy_event_[li][hs]->record(stream_.handle());
    ++stats_.h2d_copies;
    stats_.h2d_bytes += bytes;
    if (trace_ && trace_->enabled()) trace_->note_transfer("H2D", bytes);
}

void TieredWeightCache::h2d_from_ring(int layer, int vram_slot, void* ring_ptr) {
    const std::size_t bytes = static_cast<std::size_t>(store_.slot_bytes(layer));
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(vram_slot_ptr(layer, vram_slot), ring_ptr, bytes,
                                        hipMemcpyDeviceToDevice, stream_.handle()));
    ++stats_.h2d_copies;
    stats_.h2d_bytes += bytes;
}

bool TieredWeightCache::prefetch_host(int layer, int expert) {
    if (!configured_) return false;
    finish_pending_host_batch(layer);
    if (host_find(layer, expert) >= 0) return true;
    const std::size_t li = static_cast<std::size_t>(layer);
    if (host_slots_[li] <= 0) return false;
    const int hs = alloc_host_slot(layer, expert);
    if (hs < 0) return false;
    const std::size_t si = static_cast<std::size_t>(hs);
    {
        auto span = (trace_ && trace_->enabled())
                         ? trace_->span("moe.tiered_file_read", store_.slot_bytes(layer))
                         : Trace::SpanScope();
        store_.read_expert(layer, expert, host_slot_ptr(layer, hs));
    }
    stats_.host_read_bytes += store_.slot_bytes(layer);
    host_slot_expert_[li][si] = expert;
    host_stamp_[li][si] = ++clock_;
    host_heat_[li][si] = 0.0;
    host_epoch_[li][si] = 0;
    host_map_[li][static_cast<std::size_t>(expert)] = hs;
    ++stats_.host_admissions;
    return true;
}

int TieredWeightCache::prefetch_host_batch(int layer, const int* experts, int count) {
    if (!configured_ || !experts || count <= 0 || layer < 0 ||
        layer >= store_.layers())
        return 0;
    finish_pending_host_batch(layer);
    const std::size_t li = static_cast<std::size_t>(layer);
    if (host_slots_[li] <= 0) return 0;

    std::vector<std::uint8_t> seen(static_cast<std::size_t>(store_.experts(layer)), 0);
    std::vector<int> pending_experts;
    std::vector<int> pending_slots;
    std::vector<std::uint8_t*> pending_dsts;
    pending_experts.reserve(static_cast<std::size_t>(std::min(count, host_slots_[li])));
    pending_slots.reserve(pending_experts.capacity());
    pending_dsts.reserve(pending_experts.capacity());

    for (int i = 0; i < count; ++i) {
        const int expert = experts[i];
        if (expert < 0 || expert >= store_.experts(layer)) continue;
        auto& was_seen = seen[static_cast<std::size_t>(expert)];
        if (was_seen || host_find(layer, expert) >= 0 || residency_.is_resident(layer, expert))
            continue;
        was_seen = 1;
        const int slot = alloc_host_slot(layer, expert);
        if (slot < 0) break;
        ++host_reserved_[li][static_cast<std::size_t>(slot)];
        pending_experts.push_back(expert);
        pending_slots.push_back(slot);
    }
    if (pending_experts.empty()) return 0;

    const std::uint64_t slot_bytes = store_.slot_bytes(layer);
    const std::uint64_t batch_bytes = slot_bytes * pending_experts.size();
    try {
        auto span = (trace_ && trace_->enabled())
                        ? trace_->span("moe.tiered_batch_file_read", batch_bytes)
                        : Trace::SpanScope();
        for (int slot : pending_slots)
            pending_dsts.push_back(host_slot_ptr(layer, slot));
        store_.read_experts_batch(layer, pending_experts.data(), pending_dsts.data(),
                                  static_cast<int>(pending_experts.size()));
    } catch (...) {
        for (int slot : pending_slots) {
            auto& reserved = host_reserved_[li][static_cast<std::size_t>(slot)];
            if (reserved > 0) --reserved;
        }
        throw;
    }

    for (std::size_t i = 0; i < pending_experts.size(); ++i) {
        const int expert = pending_experts[i];
        const int slot = pending_slots[i];
        const std::size_t si = static_cast<std::size_t>(slot);
        host_slot_expert_[li][si] = expert;
        host_stamp_[li][si] = ++clock_;
        host_heat_[li][si] = 0.0;
        host_epoch_[li][si] = 0;
        host_map_[li][static_cast<std::size_t>(expert)] = slot;
        --host_reserved_[li][si];
        ++stats_.host_admissions;
    }
    stats_.host_read_bytes += batch_bytes;
    return static_cast<int>(pending_experts.size());
}

int TieredWeightCache::prefetch_host_batch_async(int layer, const int* experts, int count) {
    if (!configured_ || !experts || count <= 0 || layer < 0 || layer >= store_.layers())
        return 0;
    finish_pending_host_batch(layer);
    const std::size_t li = static_cast<std::size_t>(layer);
    if (host_slots_[li] <= 0) return 0;

    std::vector<std::uint8_t> seen(static_cast<std::size_t>(store_.experts(layer)), 0);
    auto pending = std::make_unique<PendingHostBatch>();
    pending->experts.reserve(static_cast<std::size_t>(std::min(count, host_slots_[li])));
    pending->slots.reserve(pending->experts.capacity());
    std::vector<std::uint8_t*> destinations;
    destinations.reserve(pending->experts.capacity());

    for (int i = 0; i < count; ++i) {
        const int expert = experts[i];
        if (expert < 0 || expert >= store_.experts(layer)) continue;
        auto& was_seen = seen[static_cast<std::size_t>(expert)];
        if (was_seen || host_find(layer, expert) >= 0 || residency_.is_resident(layer, expert))
            continue;
        was_seen = 1;
        const int slot = alloc_host_slot(layer, expert);
        if (slot < 0) break;
        ++host_reserved_[li][static_cast<std::size_t>(slot)];
        pending->experts.push_back(expert);
        pending->slots.push_back(slot);
    }
    if (pending->experts.empty()) return 0;

    pending->bytes = store_.slot_bytes(layer) * pending->experts.size();
    const int admitted = static_cast<int>(pending->experts.size());
    try {
        // Lazy slab allocation can fail too. Release the reservations on that path.
        for (int slot : pending->slots)
            destinations.push_back(host_slot_ptr(layer, slot));
        pending->read = std::async(
            std::launch::async,
            [this, layer, count = admitted,
             read_experts = std::vector<int>(pending->experts),
             read_destinations = std::move(destinations)]() mutable {
                store_.read_experts_batch(layer, read_experts.data(),
                                          read_destinations.data(), count);
            });
    } catch (...) {
        for (int slot : pending->slots) {
            auto& reserved = host_reserved_[li][static_cast<std::size_t>(slot)];
            if (reserved > 0) --reserved;
        }
        throw;
    }
    pending_host_batches_[li] = std::move(pending);
    return admitted;
}

bool TieredWeightCache::admit_host(int layer, int expert) { return prefetch_host(layer, expert); }

const void* TieredWeightCache::acquire(int layer, int expert) {
    if (!configured_) throw std::runtime_error("TieredWeightCache: acquire before configure");
    if (layer < 0 || layer >= store_.layers() ||
        static_cast<std::size_t>(layer) >= layer_active_.size() ||
        !layer_active_[static_cast<std::size_t>(layer)] || expert < 0 ||
        expert >= store_.experts(layer))
        throw std::out_of_range("TieredWeightCache: expert out of range");
    const std::size_t li = static_cast<std::size_t>(layer);
    const bool was_resident = residency_.is_resident(layer, expert);
    if (was_resident) {
        const int slot = residency_.acquire(layer, expert);
        if (slot < 0) return nullptr;
        residency_.note_use(layer, expert, 1.0);
        ++stats_.vram_hits;
        const int hs = host_find(layer, expert);
        if (hs >= 0) host_stamp_[li][static_cast<std::size_t>(hs)] = ++clock_;
        debug_verify_vram_slot(layer, expert, slot);
        return vram_slot_ptr(layer, slot);
    }
    const int slot = residency_.acquire(layer, expert);
    if (slot < 0) return nullptr;
    residency_.note_use(layer, expert, 1.0);
    ++stats_.vram_misses;
    ++layer_vram_version_[li];

    int hs = host_find(layer, expert);
    if (hs < 0 && li < pending_host_batches_.size() && pending_host_batches_[li]) {
        const auto& pending_experts = pending_host_batches_[li]->experts;
        for (int pe : pending_experts) {
            if (pe == expert) {
                finish_pending_host_batch(layer);
                hs = host_find(layer, expert);
                break;
            }
        }
    }
    if (hs >= 0) {
        ++stats_.host_hits;
        const std::size_t si = static_cast<std::size_t>(hs);
        host_stamp_[li][si] = ++clock_;
        host_heat_[li][si] += 1.0;
        h2d_from_host(layer, slot, hs);
        debug_verify_vram_slot(layer, expert, slot);
        return vram_slot_ptr(layer, slot);
    }
    ++stats_.host_misses;

    // Disk miss: prefer admitting into the bounded host tier (so the hot set is learned),
    // otherwise use the injected PrefillStager ring, otherwise a direct read.
    if (host_slots_[li] > 0) {
        const int new_hs = alloc_host_slot(layer, expert);
        if (new_hs >= 0) {
            const std::size_t si = static_cast<std::size_t>(new_hs);
            {
                auto span = (trace_ && trace_->enabled())
                                 ? trace_->span("moe.tiered_file_read", store_.slot_bytes(layer))
                                 : Trace::SpanScope();
                store_.read_expert(layer, expert, host_slot_ptr(layer, new_hs));
            }
            stats_.host_read_bytes += store_.slot_bytes(layer);
            host_slot_expert_[li][si] = expert;
            host_stamp_[li][si] = ++clock_;
            host_heat_[li][si] = 0.0;
            host_epoch_[li][si] = 0;
            host_map_[li][static_cast<std::size_t>(expert)] = new_hs;
            ++stats_.host_admissions;
            h2d_from_host(layer, slot, new_hs);
            debug_verify_vram_slot(layer, expert, slot);
            return vram_slot_ptr(layer, slot);
        }
    }
    if (stager_ != nullptr) {
        ++stats_.stager_reads;
        const int exp = expert;
        stager_->run_layer_blocking(layer, &exp, 1, [&](int, void* ring_ptr) {
            h2d_from_ring(layer, slot, ring_ptr);
        });
        debug_verify_vram_slot(layer, expert, slot);
        return vram_slot_ptr(layer, slot);
    }
    // No host tier and no stager: read into a single reusable pinned scratch and copy.
    const std::size_t bytes = static_cast<std::size_t>(store_.slot_bytes(layer));
    if (!direct_copy_done_) {
        direct_copy_done_ = std::make_unique<Event>(device_);
    } else if (!direct_copy_done_->ready()) {
        direct_copy_done_->synchronize();
        if (trace_ && trace_->enabled()) trace_->note_sync();
    }
    if (direct_scratch_.bytes() < bytes)
        direct_scratch_ = PinnedBuffer::allocate(bytes, 0);
    {
        auto span = (trace_ && trace_->enabled())
                         ? trace_->span("moe.tiered_file_read", bytes)
                         : Trace::SpanScope();
        store_.read_expert(layer, expert, static_cast<std::uint8_t*>(direct_scratch_.data()));
    }
    stats_.host_read_bytes += bytes;
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(vram_slot_ptr(layer, slot), direct_scratch_.data(),
                                        bytes, hipMemcpyHostToDevice, stream_.handle()));
    direct_copy_done_->record(stream_);
    ++stats_.direct_reads;
    ++stats_.h2d_copies;
    stats_.h2d_bytes += bytes;
    if (trace_ && trace_->enabled()) trace_->note_transfer("H2D", bytes);
    debug_verify_vram_slot(layer, expert, slot);
    return vram_slot_ptr(layer, slot);
}

void TieredWeightCache::debug_verify_vram_slot(int layer, int expert, int slot) {
    const char* verify_env = std::getenv("ROCMINFER_RDNA2_VERIFY_TIERED");
    if (!verify_env || !*verify_env || *verify_env == '0' ||
        (layer != 1 && layer != 2 && layer != 6) || slot < 0 ||
        static_cast<std::size_t>(layer) >= debug_verified_slot_expert_.size() ||
        static_cast<std::size_t>(slot) >=
            debug_verified_slot_expert_[static_cast<std::size_t>(layer)].size())
        return;
    auto& prior = debug_verified_slot_expert_[static_cast<std::size_t>(layer)]
                                              [static_cast<std::size_t>(slot)];
    if (prior == expert) return;

    const auto& layout = store_.layout(layer);
    const std::size_t bytes = static_cast<std::size_t>(layout.slot_bytes);
    std::vector<std::uint8_t> actual(bytes);
    std::vector<std::uint8_t> expected(bytes);
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(actual.data(), vram_slot_ptr(layer, slot), bytes,
                                        hipMemcpyDeviceToHost, stream_.handle()));
    stream_.synchronize();
    store_.read_expert(layer, expert, expected.data());

    bool matches = true;
    int mismatch_plane = -1;
    std::uint64_t mismatch_offset = 0;
    for (int p = 0; p < layout.planes; ++p) {
        const auto pi = static_cast<std::size_t>(p);
        const auto offset = layout.slot_offset[pi];
        const auto plane_bytes = layout.plane[pi].slice_bytes;
        if (std::memcmp(actual.data() + offset, expected.data() + offset,
                        static_cast<std::size_t>(plane_bytes)) == 0)
            continue;
        matches = false;
        mismatch_plane = p;
        for (std::uint64_t i = 0; i < plane_bytes; ++i) {
            if (actual[static_cast<std::size_t>(offset + i)] !=
                expected[static_cast<std::size_t>(offset + i)]) {
                mismatch_offset = i;
                break;
            }
        }
        break;
    }
    std::fprintf(stderr,
                 "TIERED_SLOT_VERIFY layer=%d expert=%d slot=%d match=%d bytes=%zu",
                 layer, expert, slot, matches ? 1 : 0, bytes);
    if (!matches) {
        const auto pi = static_cast<std::size_t>(mismatch_plane);
        const auto base = layout.slot_offset[pi] + mismatch_offset;
        std::fprintf(stderr,
                     " plane=%d offset=%llu expected=%02x actual=%02x",
                     mismatch_plane, static_cast<unsigned long long>(mismatch_offset),
                     static_cast<unsigned>(expected[static_cast<std::size_t>(base)]),
                     static_cast<unsigned>(actual[static_cast<std::size_t>(base)]));
    }
    std::fputc('\n', stderr);
    prior = expert;
}

void TieredWeightCache::begin_layer_pass(int layer, const int* active_experts, int count) {
    if (!configured_) return;
    if (layer < 0 || static_cast<std::size_t>(layer) >= layer_active_.size() ||
        !layer_active_[static_cast<std::size_t>(layer)])
        return;
    residency_.begin_layer_pass(layer, active_experts, count);
    ++host_pass_epoch_;
    if (host_pass_epoch_ == 0) host_pass_epoch_ = 1;
    if (!active_experts || count <= 0) return;
    const std::size_t li = static_cast<std::size_t>(layer);
    for (int i = 0; i < count; ++i) {
        const int e = active_experts[i];
        const int hs = host_find(layer, e);
        if (hs >= 0)
            host_epoch_[li][static_cast<std::size_t>(hs)] = host_pass_epoch_;
    }
}

void TieredWeightCache::begin_host_pass(int layer, const int* active_experts, int count) {
    if (!configured_) return;
    if (layer < 0 || static_cast<std::size_t>(layer) >= layer_active_.size() ||
        !layer_active_[static_cast<std::size_t>(layer)])
        return;
    // Advance the VRAM epoch without protecting any VRAM slot: the grouped batch loop pins
    // each expert it has acquired, and the active set can exceed the VRAM quota.
    residency_.begin_layer_pass(layer, nullptr, 0);
    ++host_pass_epoch_;
    if (host_pass_epoch_ == 0) host_pass_epoch_ = 1;
    if (!active_experts || count <= 0 || layer < 0 ||
        static_cast<std::size_t>(layer) >= host_map_.size())
        return;
    const std::size_t li = static_cast<std::size_t>(layer);
    for (int i = 0; i < count; ++i) {
        const int e = active_experts[i];
        const int hs = host_find(layer, e);
        if (hs >= 0)
            host_epoch_[li][static_cast<std::size_t>(hs)] = host_pass_epoch_;
    }
}

void TieredWeightCache::end_layer_pass() {
    if (!configured_) return;
    residency_.end_layer_pass();
    ++host_pass_epoch_;
    if (host_pass_epoch_ == 0) host_pass_epoch_ = 1;
}

void TieredWeightCache::consume(int layer, int expert) {
    if (!configured_) return;
    if (layer < 0 || static_cast<std::size_t>(layer) >= layer_active_.size() ||
        !layer_active_[static_cast<std::size_t>(layer)])
        return;
    residency_.consume(layer, expert);
    if (layer < 0 || static_cast<std::size_t>(layer) >= host_map_.size()) return;
    const int hs = host_find(layer, expert);
    if (hs >= 0)
        host_epoch_[static_cast<std::size_t>(layer)][static_cast<std::size_t>(hs)] = 0;
}

void TieredWeightCache::pin(int layer, int expert) {
    if (!configured_) return;
    if (layer < 0 || static_cast<std::size_t>(layer) >= layer_active_.size() ||
        !layer_active_[static_cast<std::size_t>(layer)])
        return;
    residency_.pin(layer, expert);
}

void TieredWeightCache::unpin(int layer, int expert) {
    if (!configured_) return;
    if (layer < 0 || static_cast<std::size_t>(layer) >= layer_active_.size() ||
        !layer_active_[static_cast<std::size_t>(layer)])
        return;
    residency_.unpin(layer, expert);
}

void TieredWeightCache::set_protected(int layer, int expert, bool flag) {
    if (!configured_) return;
    if (layer < 0 || static_cast<std::size_t>(layer) >= layer_active_.size() ||
        !layer_active_[static_cast<std::size_t>(layer)])
        return;
    residency_.set_protected(layer, expert, flag);
}

void TieredWeightCache::note_use(int layer, int expert, double amount) {
    if (!configured_) return;
    if (layer < 0 || static_cast<std::size_t>(layer) >= layer_active_.size() ||
        !layer_active_[static_cast<std::size_t>(layer)])
        return;
    residency_.note_use(layer, expert, amount);
    // Periodic heat decay for the Heat policy (matches WeightCache's 0.95 every 1024 notes).
    // LFU intentionally skips decay (raw frequency); LRU ignores heat entirely.
    if (residency_.eviction_policy() == moe::ExpertResidency::EvictionPolicy::Heat &&
        (++heat_notes_ & 1023) == 0)
        residency_.decay(0.95);
    if (layer < 0 || static_cast<std::size_t>(layer) >= host_map_.size()) return;
    const int hs = host_find(layer, expert);
    if (hs >= 0)
        host_heat_[static_cast<std::size_t>(layer)][static_cast<std::size_t>(hs)] += amount;
}

void TieredWeightCache::drop_all() {
    finish_all_pending_host_batches();
    if (!configured_) return;
    residency_.drop_all();
    for (std::size_t l = 0; l < host_map_.size(); ++l) {
        std::fill(host_map_[l].begin(), host_map_[l].end(), -1);
        std::fill(host_slot_expert_[l].begin(), host_slot_expert_[l].end(), -1);
        std::fill(host_epoch_[l].begin(), host_epoch_[l].end(), 0);
        ++layer_vram_version_[l];
    }
}

bool TieredWeightCache::resident(int layer, int expert) const {
    return configured_ && residency_.is_resident(layer, expert);
}

bool TieredWeightCache::host_resident(int layer, int expert) const {
    const_cast<TieredWeightCache*>(this)->finish_pending_host_batch(layer);
    return configured_ && host_find(layer, expert) >= 0;
}

const void* TieredWeightCache::slot_ptr(int layer, int expert) const {
    if (!configured_) return nullptr;
    const int slot = residency_.slot_of(layer, expert);
    if (slot < 0) return nullptr;
    return vram_slot_ptr(layer, slot);
}

const std::uint8_t* TieredWeightCache::host_ptr(int layer, int expert) const {
    if (!configured_) return nullptr;
    const_cast<TieredWeightCache*>(this)->finish_pending_host_batch(layer);
    const int hs = host_find(layer, expert);
    if (hs < 0) return nullptr;
    return const_cast<TieredWeightCache*>(this)->host_slot_ptr(layer, hs);
}

std::uint64_t TieredWeightCache::layer_version(int layer) const {
    if (layer < 0 || static_cast<std::size_t>(layer) >= layer_vram_version_.size()) return 0;
    return layer_vram_version_[static_cast<std::size_t>(layer)];
}

void TieredWeightCache::stage_layer(int layer, const int* experts, int count,
                                     const std::function<void(int, void*)>& ready) {
    if (!configured_) throw std::runtime_error("TieredWeightCache: stage before configure");
    if (!experts || count <= 0) return;
    if (stager_ != nullptr) {
        stager_->run_layer_blocking(layer, experts, count, ready);
        stats_.stager_reads += static_cast<std::uint64_t>(count);
        return;
    }
    for (int i = 0; i < count; ++i) {
        const int e = experts[i];
        const void* p = acquire(layer, e);
        if (p) {
            if (ready) ready(e, const_cast<void*>(p));
            consume(layer, e);
        }
    }
}

void TieredWeightCache::warm_start(const std::vector<std::vector<int>>& ranked_experts,
                                    std::uint64_t max_bytes) {
    if (!configured_ || max_bytes == 0) return;
    const std::size_t L = static_cast<std::size_t>(store_.layers());
    const std::size_t limit = std::min(L, ranked_experts.size());
    const std::uint64_t per_layer = std::max<std::uint64_t>(1, max_bytes / std::max<std::size_t>(1, limit));
    std::uint64_t total = 0;
    for (std::size_t l = 0; l < limit; ++l) {
        const int layer = static_cast<int>(l);
        std::uint64_t layer_bytes = 0;
        const std::size_t ex = static_cast<std::size_t>(store_.experts(layer));
        for (int e : ranked_experts[l]) {
            if (e < 0 || static_cast<std::size_t>(e) >= ex) continue;
            if (total + store_.slot_bytes(layer) > max_bytes) return;
            if (layer_bytes + store_.slot_bytes(layer) > per_layer && layer_bytes > 0) break;
            if (host_resident(layer, e) || resident(layer, e)) continue;
            if (!prefetch_host(layer, e)) break;
            ++stats_.warm_start_experts;
            stats_.warm_start_bytes += store_.slot_bytes(layer);
            layer_bytes += store_.slot_bytes(layer);
            total += store_.slot_bytes(layer);
        }
    }
}

} // namespace rocminfer::moe
