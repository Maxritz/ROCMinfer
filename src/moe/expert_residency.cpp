#include "moe/expert_residency.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace rocminfer::moe {

ExpertResidency::ExpertResidency(int layers, std::vector<int> experts_per_layer,
                                 std::vector<int> slots_per_layer)
    : layers_(layers),
      experts_per_layer_(std::move(experts_per_layer)),
      slots_per_layer_(std::move(slots_per_layer)) {
    if (layers_ <= 0 || static_cast<int>(experts_per_layer_.size()) != layers_ ||
        static_cast<int>(slots_per_layer_.size()) != layers_)
        throw std::invalid_argument("ExpertResidency: layer geometry mismatch");
    slot_base_.assign(static_cast<std::size_t>(layers_) + 1, 0);
    std::size_t expert_total = 0;
    for (int l = 0; l < layers_; ++l) {
        if (experts_per_layer_[static_cast<std::size_t>(l)] <= 0 ||
            slots_per_layer_[static_cast<std::size_t>(l)] <= 0)
            throw std::invalid_argument("ExpertResidency: non-positive geometry");
        slot_base_[static_cast<std::size_t>(l) + 1] =
            slot_base_[static_cast<std::size_t>(l)] +
            static_cast<std::size_t>(slots_per_layer_[static_cast<std::size_t>(l)]);
        expert_total += static_cast<std::size_t>(experts_per_layer_[static_cast<std::size_t>(l)]);
    }
    vram_map_.assign(expert_total, -1);
    slot_expert_.assign(slot_base_.back(), -1);
    slot_stamp_.assign(slot_base_.back(), 0);
    slot_pin_.assign(slot_base_.back(), 0);
    slot_epoch_.assign(slot_base_.back(), 0);
    expert_heat_.assign(expert_total, 0.0);
    protected_expert_.assign(expert_total, 0);
}

std::size_t ExpertResidency::expert_index(int layer, int expert) const {
    if (layer < 0 || layer >= layers_) throw std::out_of_range("ExpertResidency: layer");
    if (expert < 0 || expert >= experts_per_layer_[static_cast<std::size_t>(layer)])
        throw std::out_of_range("ExpertResidency: expert");
    std::size_t base = 0;
    for (int l = 0; l < layer; ++l)
        base += static_cast<std::size_t>(experts_per_layer_[static_cast<std::size_t>(l)]);
    return base + static_cast<std::size_t>(expert);
}

std::size_t ExpertResidency::slot_index(int layer, int slot) const {
    if (layer < 0 || layer >= layers_) throw std::out_of_range("ExpertResidency: layer");
    if (slot < 0 || slot >= slots_per_layer_[static_cast<std::size_t>(layer)])
        throw std::out_of_range("ExpertResidency: slot");
    return slot_base_[static_cast<std::size_t>(layer)] + static_cast<std::size_t>(slot);
}

void ExpertResidency::begin_layer_pass(int layer, const int* active_experts, int count) {
    if (layer < 0 || layer >= layers_) return;
    ++epoch_;
    if (epoch_ == 0) epoch_ = 1;
    if (!active_experts || count <= 0) return;
    for (int i = 0; i < count; ++i) {
        const int e = active_experts[i];
        if (e < 0 || e >= experts_per_layer_[static_cast<std::size_t>(layer)]) continue;
        const int slot = vram_map_[expert_index(layer, e)];
        if (slot >= 0) slot_epoch_[slot_index(layer, slot)] = epoch_;
    }
}

void ExpertResidency::end_layer_pass() {
    ++epoch_;
    if (epoch_ == 0) epoch_ = 1;
}

void ExpertResidency::consume(int layer, int expert) {
    if (layer < 0 || layer >= layers_) return;
    if (expert < 0 || expert >= experts_per_layer_[static_cast<std::size_t>(layer)]) return;
    const int slot = vram_map_[expert_index(layer, expert)];
    if (slot >= 0) slot_epoch_[slot_index(layer, slot)] = 0;
}

int ExpertResidency::slot_of(int layer, int expert) const {
    if (layer < 0 || layer >= layers_) return -1;
    if (expert < 0 || expert >= experts_per_layer_[static_cast<std::size_t>(layer)]) return -1;
    return vram_map_[expert_index(layer, expert)];
}

bool ExpertResidency::is_resident(int layer, int expert) const {
    return slot_of(layer, expert) >= 0;
}

int ExpertResidency::acquire(int layer, int expert) {
    const std::size_t ei = expert_index(layer, expert);
    const int existing = vram_map_[ei];
    if (existing >= 0) {
        const std::size_t si = slot_index(layer, existing);
        slot_stamp_[si] = ++clock_;
        ++stats_.hits;
        return existing;
    }
    ++stats_.misses;

    int slot = -1;
    const int n_slots = slots_per_layer_[static_cast<std::size_t>(layer)];
    for (int s = 0; s < n_slots; ++s) {
        if (slot_expert_[slot_index(layer, s)] < 0) {
            slot = s;
            break;
        }
    }
    if (slot < 0) {
        double best_heat = std::numeric_limits<double>::infinity();
        std::uint64_t best_stamp = std::numeric_limits<std::uint64_t>::max();
        for (int s = 0; s < n_slots; ++s) {
            const std::size_t si = slot_index(layer, s);
            const int e = slot_expert_[si];
            if (e < 0) { slot = s; break; }
            if (slot_pin_[si] > 0) { ++stats_.pin_protected_skips; continue; }
            if (protected_expert_[expert_index(layer, e)]) {
                ++stats_.protected_expert_skips;
                continue;
            }
            if (slot_epoch_[si] == epoch_ && epoch_ != 0) {
                ++stats_.active_set_protected_skips;
                continue;
            }
            // Victim score depends on the eviction policy:
            //   Heat: decayed heat (lower = colder = evict first), then LRU stamp.
            //   LRU:  ignore heat; pure LRU by stamp (SpecMD baseline).
            //   LFU:  raw frequency (no decay; lower = less used = evict first), then LRU stamp.
            const double heat =
                policy_ == EvictionPolicy::LRU
                    ? 0.0
                    : expert_heat_[expert_index(layer, e)];
            if (slot < 0 || heat < best_heat ||
                (heat == best_heat && slot_stamp_[si] < best_stamp)) {
                slot = s;
                best_heat = heat;
                best_stamp = slot_stamp_[si];
            }
        }
    }
    if (slot < 0) return -1;

    const std::size_t si = slot_index(layer, slot);
    const int old_expert = slot_expert_[si];
    if (old_expert >= 0) {
        vram_map_[expert_index(layer, old_expert)] = -1;
        ++stats_.evictions;
    }
    vram_map_[ei] = slot;
    slot_expert_[si] = expert;
    slot_stamp_[si] = ++clock_;
    slot_pin_[si] = 0;
    slot_epoch_[si] = 0;
    return slot;
}

void ExpertResidency::pin(int layer, int expert) {
    const int slot = slot_of(layer, expert);
    if (slot >= 0) ++slot_pin_[slot_index(layer, slot)];
}

void ExpertResidency::unpin(int layer, int expert) {
    const int slot = slot_of(layer, expert);
    if (slot >= 0) {
        const std::size_t si = slot_index(layer, slot);
        if (slot_pin_[si] > 0) --slot_pin_[si];
    }
}

void ExpertResidency::set_protected(int layer, int expert, bool protected_flag) {
    protected_expert_[expert_index(layer, expert)] = protected_flag ? 1 : 0;
}

bool ExpertResidency::is_protected(int layer, int expert) const {
    return protected_expert_[expert_index(layer, expert)] != 0;
}

void ExpertResidency::note_use(int layer, int expert, double amount) {
    expert_heat_[expert_index(layer, expert)] += amount;
}

void ExpertResidency::decay(double factor) {
    if (factor < 0.0 || factor > 1.0) throw std::invalid_argument("ExpertResidency: decay");
    for (double& h : expert_heat_) h *= factor;
}

void ExpertResidency::drop_all() {
    std::fill(vram_map_.begin(), vram_map_.end(), -1);
    std::fill(slot_expert_.begin(), slot_expert_.end(), -1);
    std::fill(slot_pin_.begin(), slot_pin_.end(), 0);
    std::fill(slot_epoch_.begin(), slot_epoch_.end(), 0);
}

} // namespace rocminfer::moe
