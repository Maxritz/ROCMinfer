#pragma once

#include <cstdint>
#include <vector>

namespace rocminfer::moe {

// Host-side residency policy for the bounded VRAM expert cache.
//
// This class owns no device memory: it decides which (layer, expert) occupies which slot.
// The runtime keeps one slot table per layer and translates slot ids to device pointers.
// Policy:
//   - per-layer slot quota (a hot layer cannot consume another layer's quota),
//   - an acquired slot is protected by pin() until the consuming kernels have completed,
//   - the current layer's unconsumed active set is protected for that pass (epoch),
//   - victim selection is configurable via set_eviction_policy():
//       Heat   (default): decayed-heat first, then least-recently-used stamp,
//       LRU:   pure least-recently-used stamp (heat ignored) — SpecMD baseline,
//       LFU:   least-frequently-used (heat as frequency, no decay) — arXiv:2511.05814,
//   - protected profile experts can be marked non-evictable until explicitly released.
class ExpertResidency {
public:
    enum class EvictionPolicy {
        Heat,  // decayed heat first, then LRU stamp (default)
        LRU,   // pure least-recently-used stamp (SpecMD/LLRU baseline)
        LFU,   // least-frequently-used (no decay; arXiv:2511.05814)
    };

    struct Stats {
        std::uint64_t hits = 0;
        std::uint64_t misses = 0;
        std::uint64_t evictions = 0;
        std::uint64_t active_set_protected_skips = 0;
        std::uint64_t pin_protected_skips = 0;
        std::uint64_t protected_expert_skips = 0;
    };

    ExpertResidency(int layers, std::vector<int> experts_per_layer,
                    std::vector<int> slots_per_layer);

    [[nodiscard]] int layers() const noexcept { return static_cast<int>(experts_per_layer_.size()); }
    [[nodiscard]] int experts(int layer) const {
        return experts_per_layer_.at(static_cast<std::size_t>(layer));
    }
    [[nodiscard]] int slots(int layer) const {
        return slots_per_layer_.at(static_cast<std::size_t>(layer));
    }
    [[nodiscard]] std::uint64_t total_slots() const noexcept { return slot_base_.back(); }

    // Begin a layer pass with the active experts whose unconsumed host/VRAM slots must not
    // be evicted by another demand miss in the same pass.
    void begin_layer_pass(int layer, const int* active_experts, int count);
    void end_layer_pass();
    // Mark one active expert consumed, allowing its slot to become a victim again.
    void consume(int layer, int expert);

    // Returns the slot id for (layer, expert), loading/evicting as needed, or -1 when every
    // slot is pinned/protected. The caller must pin() before issuing asynchronous work and
    // unpin() after the work has completed.
    [[nodiscard]] int acquire(int layer, int expert);
    [[nodiscard]] bool is_resident(int layer, int expert) const;
    [[nodiscard]] int slot_of(int layer, int expert) const;

    void pin(int layer, int expert);
    void unpin(int layer, int expert);

    void set_protected(int layer, int expert, bool protected_flag = true);
    [[nodiscard]] bool is_protected(int layer, int expert) const;

    void note_use(int layer, int expert, double amount = 1.0);
    void decay(double factor);

    /// Sets the victim selection policy. Default is Heat (decayed heat + LRU stamp).
    /// LRU ignores heat and evicts by stamp only (SpecMD baseline). LFU uses heat as
    /// raw frequency without decay (arXiv:2511.05814).
    void set_eviction_policy(EvictionPolicy policy) noexcept { policy_ = policy; }
    [[nodiscard]] EvictionPolicy eviction_policy() const noexcept { return policy_; }

    void drop_all();
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }

private:
    [[nodiscard]] std::size_t expert_index(int layer, int expert) const;
    [[nodiscard]] std::size_t slot_index(int layer, int slot) const;

    int layers_ = 0;
    std::vector<int> experts_per_layer_;
    std::vector<int> slots_per_layer_;
    std::vector<std::size_t> slot_base_;

    std::vector<int> vram_map_;          // flat [layer, expert] -> local slot or -1
    std::vector<int> slot_expert_;       // flat [slot] -> expert or -1
    std::vector<std::uint64_t> slot_stamp_;
    std::vector<int> slot_pin_;
    std::vector<std::uint64_t> slot_epoch_;
    std::vector<double> expert_heat_;    // flat [layer, expert]
    std::vector<unsigned char> protected_expert_;
    std::uint64_t clock_ = 0;
    std::uint64_t epoch_ = 0;
    EvictionPolicy policy_ = EvictionPolicy::Heat;
    Stats stats_{};
};

} // namespace rocminfer::moe
