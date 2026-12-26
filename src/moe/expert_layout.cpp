#include "moe/expert_layout.h"

#include <stdexcept>
#include <string>

namespace rocminfer::moe {

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    if (alignment == 0) throw std::invalid_argument("align_up: zero alignment");
    return (value + alignment - 1) / alignment * alignment;
}

ExpertLayerLayout make_expert_layout(
    int layer, int experts, bool two_bank,
    const artifact::GgufTensor* gate, const artifact::GgufTensor* up,
    const artifact::GgufTensor* down) {
    if (layer < 0 || experts <= 0) throw std::invalid_argument("make_expert_layout: bad layer/experts");
    if (!gate || !down) throw std::invalid_argument("make_expert_layout: missing gate/down tensor");

    ExpertLayerLayout out;
    out.layer = layer;
    out.experts = experts;
    out.two_bank = two_bank;
    if (two_bank) {
        out.planes = 2;
        out.plane[0] = {gate, gate->nbytes / static_cast<std::uint64_t>(experts)};
        out.plane[1] = {down, down->nbytes / static_cast<std::uint64_t>(experts)};
        if (gate->nbytes % static_cast<std::uint64_t>(experts) != 0 ||
            down->nbytes % static_cast<std::uint64_t>(experts) != 0)
            throw std::invalid_argument("make_expert_layout: two-bank tensor not divisible by experts");
    } else {
        if (!up) throw std::invalid_argument("make_expert_layout: missing up tensor");
        out.planes = 3;
        out.plane[0] = {gate, gate->nbytes / static_cast<std::uint64_t>(experts)};
        out.plane[1] = {up, up->nbytes / static_cast<std::uint64_t>(experts)};
        out.plane[2] = {down, down->nbytes / static_cast<std::uint64_t>(experts)};
        if (gate->nbytes % static_cast<std::uint64_t>(experts) != 0 ||
            up->nbytes % static_cast<std::uint64_t>(experts) != 0 ||
            down->nbytes % static_cast<std::uint64_t>(experts) != 0)
            throw std::invalid_argument("make_expert_layout: plane tensor not divisible by experts");
    }

    std::uint64_t cursor = 0;
    for (int p = 0; p < out.planes; ++p) {
        if (out.plane[static_cast<std::size_t>(p)].slice_bytes == 0)
            throw std::invalid_argument("make_expert_layout: empty expert slice");
        out.slot_offset[static_cast<std::size_t>(p)] = cursor;
        cursor = align_up(cursor + out.plane[static_cast<std::size_t>(p)].slice_bytes,
                          kPlaneAlignment);
    }
    out.slot_bytes = align_up(cursor, kSlotAlignment);
    return out;
}

ExpertLayerLayout make_qwen_expert_layout(
    const artifact::GgufFile& gguf, int layer, int experts, bool gate_up_combined) {
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    if (gate_up_combined) {
        const auto& gate_up = gguf.tensor(prefix + "ffn_gate_up_exps.weight");
        const auto& down = gguf.tensor(prefix + "ffn_down_exps.weight");
        return make_expert_layout(layer, experts, true, &gate_up, nullptr, &down);
    }
    const auto& gate = gguf.tensor(prefix + "ffn_gate_exps.weight");
    const auto& up = gguf.tensor(prefix + "ffn_up_exps.weight");
    const auto& down = gguf.tensor(prefix + "ffn_down_exps.weight");
    return make_expert_layout(layer, experts, false, &gate, &up, &down);
}

} // namespace rocminfer::moe
