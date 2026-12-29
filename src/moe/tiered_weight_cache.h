#pragma once

// Three-tier whole-expert cache (docs/MOE_STREAMING_REDESIGN.md §8.8).
//
// Replaces the ad-hoc host/disk logic with a component that owns:
//  - ExpertStore      : exact stored GGUF bytes, one whole expert per slot (disk tier)
//  - ExpertResidency  : bounded VRAM slot placement, active-set epoch protection, pins,
//                         protected profile experts, heat + LRU victim order
//  - a bounded, lazily allocated pinned host tier (pageable/pinned whole-expert slots)
//  - an injected PrefillStager (event-gated H2D ring for disk misses / prefill bursts)
//
// Demand path `acquire(layer, expert)`:
//   1. VRAM hit  -> bump heat/stamp, return the whole-expert slot base pointer.
//   2. Host hit  -> H2D on the compute stream, per-slot completion event, return.
//   3. Disk miss -> read exact bytes with ExpertStore into a host slot (admit with
//                    eviction protection) or through the injected PrefillStager ring,
//                    H2D on the compute stream, return.
//
// Host eviction skips slots that are prefetch-reserved, protected by the current
// active-set epoch, or still the source of an in-flight H2D copy. Active-set protection
// is cleared when the expert is consumed (`consume`). The host tier is bounded and lazy:
// slabs are allocated on first use and only a small warm seed may be preloaded.
//
// The cache never synchronizes a stream on the host demand path; correctness relies on
// stream ordering plus the per-host-slot copy events that guard host eviction.

#include "core/device.h"
#include "core/trace.h"
#include "moe/expert_residency.h"
#include "moe/expert_store.h"
#include "moe/prefill_stager.h"

#include <cstdint>
#include <future>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace rocminfer::moe {

/**
 * @brief Bounded three-tier whole-expert cache (§8.8).
 */
class TieredWeightCache {
public:
    static constexpr std::size_t kHostSlabSlots = 16;

    struct Config {
        std::uint64_t vram_bytes = 0;   ///< VRAM arena to allocate when vram_base is null
        void* vram_base = nullptr;     ///< optional external VRAM arena (e.g. WeightCache region)
        std::uint64_t vram_base_bytes = 0;
        std::uint64_t host_bytes = 0;  ///< bounded host tier budget (0 = no host tier)
        int ring_slots = 0;             ///< if > 0 and no stager injected, own a PrefillStager
        int io_threads = 4;            ///< PrefillStager I/O worker count
    };

    struct Stats {
        std::uint64_t vram_hits = 0;
        std::uint64_t vram_misses = 0;
        std::uint64_t host_hits = 0;
        std::uint64_t host_misses = 0;
        std::uint64_t host_admissions = 0;
        std::uint64_t host_read_bytes = 0;
        std::uint64_t host_evictions = 0;
        std::uint64_t host_evict_skips_reserved = 0;
        std::uint64_t host_evict_skips_epoch = 0;
        std::uint64_t host_evict_skips_inflight = 0;
        std::uint64_t stager_reads = 0;
        std::uint64_t direct_reads = 0;
        std::uint64_t h2d_copies = 0;
        std::uint64_t h2d_bytes = 0;
        std::uint64_t host_slab_bytes = 0;
        std::uint64_t host_slab_allocations = 0;
        std::uint64_t warm_start_experts = 0;
        std::uint64_t warm_start_bytes = 0;
    };

    /**
     * @param store   Disk tier; its layouts define the whole-expert slot geometry.
     * @param device  Device used to allocate VRAM slots and per-slot events.
     * @param stream  Compute stream on which H2D copies are ordered.
     * @param config  VRAM/host budgets (or an external VRAM arena).
     * @param stager  Optional injected PrefillStager. When non-null, disk misses with no
     *                 host tier (and `stage_layer`) go through its event-gated ring instead of
     *                 a direct read into VRAM.
     */
    TieredWeightCache(ExpertStore store, const Device& device, Stream& stream, Config config,
                       PrefillStager* stager = nullptr, Trace* trace = nullptr);
    ~TieredWeightCache();
    TieredWeightCache(const TieredWeightCache&) = delete;
    TieredWeightCache& operator=(const TieredWeightCache&) = delete;

    // ---- Geometry --------------------------------------------------------
    [[nodiscard]] int layers() const noexcept { return store_.layers(); }
    [[nodiscard]] int experts(int layer) const { return store_.experts(layer); }
    [[nodiscard]] std::uint64_t slot_bytes(int layer) const {
        return store_.slot_bytes(layer);
    }
    [[nodiscard]] std::uint64_t plane_offset(int layer, int plane) const {
        return store_.layout(layer).slot_offset.at(static_cast<std::size_t>(plane));
    }
    [[nodiscard]] std::uint64_t max_slot_bytes() const noexcept {
        return store_.max_slot_bytes();
    }
    void* vram_base() const noexcept { return vram_base_; }
    std::uint64_t vram_bytes_used() const noexcept { return vram_bytes_used_; }

    // ---- Configuration ---------------------------------------------------
    /**
     * @brief Fixes per-layer VRAM and host slot counts.
     *
     * The VRAM slots are owned by the ExpertResidency policy (one quota per layer);
     * host slots are a bounded, lazy pinned tier sized by layer slot bytes.
     */
    void configure(const std::vector<int>& vram_slots_per_layer,
                    const std::vector<int>& host_slots_per_layer);

    [[nodiscard]] bool configured() const noexcept { return configured_; }
    [[nodiscard]] int vram_quota(int layer) const;
    [[nodiscard]] int host_quota(int layer) const;
    /// Current admitted host slots/bytes (not cumulative admissions or reads).
    [[nodiscard]] std::uint64_t resident_host_slots();
    [[nodiscard]] std::uint64_t resident_host_bytes();

    // ---- Residency / active-set protocol ---------------------------------
    /// Marks the layer's active expert set as protected for this pass (both tiers).
    void begin_layer_pass(int layer, const int* active_experts, int count);
    /**
     * @brief Begins a pass that protects only the active HOST-resident experts in VRAM-neutral
     *        fashion (the VRAM epoch is advanced but no VRAM slot is protected).
     *
     * Used by the grouped host-routed batch loop, which pins each expert it has acquired and
     * can have more active experts than VRAM slots; protecting the whole active VRAM set there
     * would leave no eviction victim.
     */
    void begin_host_pass(int layer, const int* active_experts, int count);
    void end_layer_pass();
    /// Marks one active expert consumed, releasing its active-set protection.
    void consume(int layer, int expert);
    void pin(int layer, int expert);
    void unpin(int layer, int expert);
    void set_protected(int layer, int expert, bool flag = true);
    void note_use(int layer, int expert, double amount = 1.0);
    /// Sets the VRAM eviction policy on the underlying ExpertResidency.
    void set_eviction_policy(moe::ExpertResidency::EvictionPolicy policy) {
        residency_.set_eviction_policy(policy);
    }
    /// Periodic heat decay (only meaningful for Heat policy; LFU intentionally skips decay).
    /// Called by the runtime every `kHeatDecayInterval` note_use calls.
    void decay_heat(double factor) {
        if (residency_.eviction_policy() == moe::ExpertResidency::EvictionPolicy::Heat)
            residency_.decay(factor);
    }
    void drop_all();
    [[nodiscard]] bool resident(int layer, int expert) const;
    [[nodiscard]] bool host_resident(int layer, int expert) const;
    /// VRAM slot base pointer when resident, otherwise null.
    [[nodiscard]] const void* slot_ptr(int layer, int expert) const;
    /// Host slot pointer when host-resident, otherwise null.
    [[nodiscard]] const std::uint8_t* host_ptr(int layer, int expert) const;
    /// Monotonic residency version of one layer's VRAM map.
    [[nodiscard]] std::uint64_t layer_version(int layer) const;

    // ---- Demand / prefetch ------------------------------------------------
    /**
     * @brief Returns the whole-expert VRAM slot base pointer for (layer, expert).
     *
     * Loads the expert from the host tier, the PrefillStager ring or ExpertStore when needed.
     * Returns nullptr only when ExpertResidency has no evictable slot (every slot pinned,
     * protected or active-set-protected).
     */
    const void* acquire(int layer, int expert);

    /// Reads one expert into the bounded host tier (no VRAM touch). Returns false when the
    /// host tier is disabled or has no evictable slot.
    bool prefetch_host(int layer, int expert);

    /// Bounded host-tier admission for a set of experts, submitting their stored GGUF planes
    /// through one positioned-read batch. Returns the number of experts admitted.
    int prefetch_host_batch(int layer, const int* experts, int count);

    /// Asynchronous bounded batch admission. The same host slots and reservation
    /// rules are used as prefetch_host_batch; completion is joined before the
    /// layer's first acquire/host lookup can observe the admitted bytes.
    int prefetch_host_batch_async(int layer, const int* experts, int count);

    /**
     * @brief Stages a set of experts through the injected PrefillStager ring.
     *
     * The callback runs once per staged expert with its ring device pointer while that slot is
     * valid; the ring slot is released only after the compute stream reaches the consumed
     * event recorded after the callback returns. Without an injected stager this falls back to
     * a direct acquire per expert.
     */
    void stage_layer(int layer, const int* experts, int count,
                      const std::function<void(int, void*)>& ready);

    /// Admission helper used when a ring-consumed expert should be remembered in the host
    /// tier (learns the live hot set). Reads exact bytes from ExpertStore if not present.
    bool admit_host(int layer, int expert);

    /// Small bounded warm-start seed (profile order), at most `max_bytes` total.
    void warm_start(const std::vector<std::vector<int>>& ranked_experts,
                     std::uint64_t max_bytes);

    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = Stats{}; }
    [[nodiscard]] const ExpertResidency& residency() const noexcept { return residency_; }
    [[nodiscard]] const PrefillStager* stager() const noexcept { return stager_; }

private:
    struct PendingHostBatch {
        std::vector<int> experts;
        std::vector<int> slots;
        std::future<void> read;
        std::uint64_t bytes = 0;
    };

    void ensure_layout();
    void finish_pending_host_batch(int layer);
    void finish_all_pending_host_batches() noexcept;
    void* vram_slot_ptr(int layer, int vram_slot) const;
    std::uint8_t* host_slot_ptr(int layer, int host_slot);
    int host_find(int layer, int expert) const;
    int alloc_host_slot(int layer, int expert);
    void h2d_from_host(int layer, int vram_slot, int host_slot);
    void h2d_from_ring(int layer, int vram_slot, void* ring_ptr);
    void debug_verify_vram_slot(int layer, int expert, int slot);

    const ExpertStore& store() const noexcept { return store_; }

    const ExpertStore store_;
    const Device& device_;
    Stream& stream_;
    Config config_;
    PrefillStager* stager_ = nullptr;
    std::unique_ptr<PrefillStager> owned_stager_;
    Trace* trace_ = nullptr;
    DeviceBuffer owned_vram_;
    void* vram_base_ = nullptr;
    std::uint64_t vram_arena_bytes_ = 0;
    std::uint64_t vram_bytes_used_ = 0;

    bool configured_ = false;
    std::vector<unsigned char> layer_active_;      // 0 for dense-only layers with no experts
    std::vector<int> vram_slots_;
    std::vector<int> host_slots_;
    std::vector<std::uint64_t> layer_vram_base_;   // byte offset in vram_base_
    std::vector<std::uint64_t> layer_vram_bytes_;
    std::vector<std::uint64_t> layer_vram_version_;

    ExpertResidency residency_;

    // Host tier: per-layer slabs of kHostSlabSlots slots, lazily allocated.
    std::vector<std::vector<int>> host_map_;            // [layer][expert] -> local slot or -1
    std::vector<std::vector<int>> host_slot_expert_;    // [layer][local] -> expert or -1
    std::vector<std::vector<std::uint64_t>> host_stamp_;
    std::vector<std::vector<double>> host_heat_;
    std::vector<std::vector<unsigned char>> host_reserved_;
    std::vector<std::vector<std::uint64_t>> host_epoch_;
    std::vector<std::vector<std::unique_ptr<Event>>> host_copy_event_;
    // Only populated for the opt-in disk-vs-VRAM integrity diagnostic.
    std::vector<std::vector<int>> debug_verified_slot_expert_;
    std::vector<std::vector<PinnedBuffer>> host_slabs_;
    std::vector<std::unique_ptr<PendingHostBatch>> pending_host_batches_;
    std::vector<int> host_layer_start_;
    mutable std::mutex host_mu_;

    // Also used when all host slots are protected or in flight. The CPU cannot
    // refill or resize this buffer until the previous asynchronous DMA finishes.
    PinnedBuffer direct_scratch_;
    std::unique_ptr<Event> direct_copy_done_;

    std::uint64_t clock_ = 0;
    std::uint64_t host_pass_epoch_ = 0;
    std::uint64_t heat_notes_ = 0;  // periodic decay counter for Heat policy
    Stats stats_{};
};

} // namespace rocminfer::moe
