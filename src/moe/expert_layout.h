#pragma once

#include "artifact/gguf.h"

#include <array>
#include <cstdint>
#include <vector>

namespace rocminfer::moe {

// Exact byte layout of one (layer, expert) blob in the kernel-visible whole-expert slot.
// The three planes are gate/up/down for a three-plane layer, or combined gate_up/down for
// a two-bank layer. Plane offsets are 64-byte aligned; the slot stride is 4 KiB aligned so
// every expert can be DMA'd into its own non-overlapping VRAM/host slot.
constexpr std::uint64_t kPlaneAlignment = 64;
constexpr std::uint64_t kSlotAlignment = 4096;

struct ExpertPlaneRef {
    const artifact::GgufTensor* tensor = nullptr;
    std::uint64_t slice_bytes = 0; // bytes of one expert in this plane
};

struct ExpertLayerLayout {
    int layer = 0;
    int experts = 0;
    int planes = 0;
    bool two_bank = false;
    std::array<ExpertPlaneRef, 3> plane{};
    std::array<std::uint64_t, 3> slot_offset{};
    std::uint64_t slot_bytes = 0; // 4 KiB aligned stride for one whole expert
};

[[nodiscard]] std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment);

// Builds the exact slot layout for one MoE layer from GGUF tensors.
// two_bank: gate is the combined [experts][2*ff][hidden] bank and up is ignored;
//           plane 0 = gate_up, plane 1 = down.
// three_plane: plane 0 = gate, plane 1 = up, plane 2 = down.
[[nodiscard]] ExpertLayerLayout make_expert_layout(
    int layer, int experts, bool two_bank,
    const artifact::GgufTensor* gate, const artifact::GgufTensor* up,
    const artifact::GgufTensor* down);

// Builds the standard split GGUF expert layout for a block:
// blk.<layer>.ffn_gate_exps.weight, blk.<layer>.ffn_up_exps.weight,
// blk.<layer>.ffn_down_exps.weight, with an optional combined gate_up tensor.
[[nodiscard]] ExpertLayerLayout make_qwen_expert_layout(
    const artifact::GgufFile& gguf, int layer, int experts, bool gate_up_combined = false);

} // namespace rocminfer::moe
