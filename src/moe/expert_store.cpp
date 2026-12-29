#include "moe/expert_store.h"

#include <cstring>
#include <stdexcept>

namespace rocminfer::moe {

ExpertStore::ExpertStore(const artifact::GgufFile& gguf,
                         const artifact::MappedFiles& files,
                         std::vector<ExpertLayerLayout> layers)
    : gguf_(gguf), files_(files), layers_(std::move(layers)) {
    if (layers_.empty()) throw std::invalid_argument("ExpertStore: no layers");
    for (const auto& layer : layers_) {
        // Inactive (dense-only) layers carry no expert tensors: experts == 0, planes == 0
        // and slot_bytes == 0. They occupy a slot in the layer table so layer ids stay
        // aligned with the model's block indices.
        if (layer.experts == 0 && layer.planes == 0 && layer.slot_bytes == 0) continue;
        if (layer.slot_bytes == 0 || layer.planes <= 0 || layer.experts <= 0)
            throw std::invalid_argument("ExpertStore: invalid layer layout");
        max_slot_bytes_ = std::max(max_slot_bytes_, layer.slot_bytes);
        total_bytes_ += layer.slot_bytes * static_cast<std::uint64_t>(layer.experts);
    }
}

void ExpertStore::check_range(int layer, int expert) const {
    if (layer < 0 || static_cast<std::size_t>(layer) >= layers_.size())
        throw std::out_of_range("ExpertStore: layer out of range");
    if (expert < 0 || expert >= layers_[static_cast<std::size_t>(layer)].experts)
        throw std::out_of_range("ExpertStore: expert out of range");
}

void ExpertStore::read_expert(int layer, int expert, std::uint8_t* dst,
                              std::uint8_t* scratch) const {
    (void)scratch;
    check_range(layer, expert);
    if (!dst) throw std::invalid_argument("ExpertStore::read_expert: null destination");
    const auto& l = layers_[static_cast<std::size_t>(layer)];
    artifact::MultiReadRequest reqs[8];
    int n = 0;
    if (l.planes > 8) throw std::out_of_range("ExpertStore: too many planes");
    for (int p = 0; p < l.planes; ++p) {
        const auto& plane = l.plane[static_cast<std::size_t>(p)];
        if (!plane.tensor || plane.slice_bytes == 0)
            throw std::runtime_error("ExpertStore: missing plane tensor");
        const auto& t = *plane.tensor;
        const std::uint64_t file_offset =
            t.file_offset + static_cast<std::uint64_t>(expert) * plane.slice_bytes;
        if (file_offset > t.file_offset + t.nbytes ||
            plane.slice_bytes > t.nbytes - (file_offset - t.file_offset))
            throw std::out_of_range("ExpertStore: expert slice exceeds tensor bytes");
        reqs[n].part = t.part;
        reqs[n].offset = file_offset;
        reqs[n].dst = dst + l.slot_offset[static_cast<std::size_t>(p)];
        reqs[n].bytes = plane.slice_bytes;
        ++n;
    }
    // One concurrent read_batch for all planes (2-3 overlapped reads per expert).
    files_.read_batch(reqs, n);
}

void ExpertStore::read_experts_batch(int layer, const int* experts,
                                     std::uint8_t* const* dsts, int count) const {
    if (count <= 0) return;
    if (!experts || !dsts)
        throw std::invalid_argument("ExpertStore::read_experts_batch: null input");
    if (layer < 0 || static_cast<std::size_t>(layer) >= layers_.size())
        throw std::out_of_range("ExpertStore: layer out of range");
    const auto& l = layers_[static_cast<std::size_t>(layer)];
    if (l.planes > 8) throw std::out_of_range("ExpertStore: too many planes");

    std::vector<artifact::MultiReadRequest> reqs;
    reqs.reserve(static_cast<std::size_t>(count) * static_cast<std::size_t>(l.planes));
    for (int i = 0; i < count; ++i) {
        check_range(layer, experts[i]);
        if (!dsts[i])
            throw std::invalid_argument("ExpertStore::read_experts_batch: null destination");
        for (int p = 0; p < l.planes; ++p) {
            const auto& plane = l.plane[static_cast<std::size_t>(p)];
            if (!plane.tensor || plane.slice_bytes == 0)
                throw std::runtime_error("ExpertStore: missing plane tensor");
            const auto& t = *plane.tensor;
            const std::uint64_t file_offset =
                t.file_offset + static_cast<std::uint64_t>(experts[i]) * plane.slice_bytes;
            if (file_offset > t.file_offset + t.nbytes ||
                plane.slice_bytes > t.nbytes - (file_offset - t.file_offset))
                throw std::out_of_range("ExpertStore: expert slice exceeds tensor bytes");
            reqs.push_back({t.part, file_offset,
                            dsts[i] + l.slot_offset[static_cast<std::size_t>(p)],
                            plane.slice_bytes});
        }
    }
    files_.read_batch(reqs.data(), static_cast<int>(reqs.size()));
}

void ExpertStore::read_expert_direct(int layer, int expert, std::uint8_t* dst) const {
    // Current MappedFiles::read_at is already a positioned read; keep this entry point so
    // the store can later select direct/unbuffered reads without changing callers.
    read_expert(layer, expert, dst, nullptr);
}

void ExpertStore::prefetch_expert(int layer, int expert) const {
    check_range(layer, expert);
    const auto& l = layers_[static_cast<std::size_t>(layer)];
    for (int p = 0; p < l.planes; ++p) {
        const auto& plane = l.plane[static_cast<std::size_t>(p)];
        if (!plane.tensor) continue;
        const auto& t = *plane.tensor;
        const std::uint64_t file_offset =
            t.file_offset + static_cast<std::uint64_t>(expert) * plane.slice_bytes;
        files_.prefetch(t.part, file_offset, plane.slice_bytes);
    }
}

void ExpertStore::prefetch_experts(int layer, const int* experts, int count) const {
    if (!experts || count <= 0) return;
    for (int i = 0; i < count; ++i) prefetch_expert(layer, experts[i]);
}

} // namespace rocminfer::moe
