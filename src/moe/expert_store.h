#pragma once

#include "artifact/gguf.h"
#include "artifact/mapped_file.h"
#include "moe/expert_layout.h"

#include <cstdint>
#include <vector>

namespace rocminfer::moe {

// The disk tier for routed experts. It owns only geometry and I/O: every expert is read as
// exact stored GGUF bytes (no dequantization, no sidecar), from the mapped shard or through a
// positioned read. A destination slot has the layout described by ExpertLayerLayout.
class ExpertStore {
public:
    ExpertStore(const artifact::GgufFile& gguf, const artifact::MappedFiles& files,
                std::vector<ExpertLayerLayout> layers);

    [[nodiscard]] int layers() const noexcept { return static_cast<int>(layers_.size()); }
    [[nodiscard]] int experts(int layer) const {
        return layers_.at(static_cast<std::size_t>(layer)).experts;
    }
    [[nodiscard]] std::uint64_t slot_bytes(int layer) const {
        return layers_.at(static_cast<std::size_t>(layer)).slot_bytes;
    }
    [[nodiscard]] std::uint64_t max_slot_bytes() const noexcept { return max_slot_bytes_; }
    [[nodiscard]] const ExpertLayerLayout& layout(int layer) const {
        return layers_.at(static_cast<std::size_t>(layer));
    }

    // Reads one whole expert into `dst` at the layout's plane offsets. The bytes outside
    // the planes are not required to be zeroed. `scratch` is unused for stored-layout reads
    // and retained in the signature for the future requantizing path.
    void read_expert(int layer, int expert, std::uint8_t* dst,
                     std::uint8_t* scratch = nullptr) const;

    // Reads several whole experts in one positioned-read batch. Each destination must hold
    // at least slot_bytes(layer). This lets the platform issue the independent expert-plane
    // reads together while keeping every destination in the caller's bounded host tier.
    void read_experts_batch(int layer, const int* experts, std::uint8_t* const* dsts,
                            int count) const;

    // Positioned-read variant; always copies through read_at instead of the mapping.
    void read_expert_direct(int layer, int expert, std::uint8_t* dst) const;

    // Best-effort page-cache hint for one expert's planes.
    void prefetch_expert(int layer, int expert) const;

    // Best-effort page-cache hint for a set of experts in one layer.
    void prefetch_experts(int layer, const int* experts, int count) const;

    [[nodiscard]] std::uint64_t total_expert_bytes() const noexcept { return total_bytes_; }

private:
    void check_range(int layer, int expert) const;

    const artifact::GgufFile& gguf_;
    const artifact::MappedFiles& files_;
    std::vector<ExpertLayerLayout> layers_;
    std::uint64_t max_slot_bytes_ = 0;
    std::uint64_t total_bytes_ = 0;
};

} // namespace rocminfer::moe
