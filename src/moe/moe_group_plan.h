#pragma once

#include <cstdint>
#include <vector>

namespace rocminfer::moe {

struct GroupedRoute {
    int tokens = 0;
    int topk = 0;
    int experts = 0;
    std::vector<int> counts;             // [experts]
    std::vector<int> offsets;            // [experts + 1]
    std::vector<int> active_experts;     // expert ids with count > 0, ascending
    std::vector<int> token_rows;         // [tokens * topk], expert-major token ids
    std::vector<int> route_slot;         // [tokens * topk], original route -> grouped slot
    std::vector<std::uint8_t> active_mask; // [experts], 1 for active
};

// Builds the deterministic expert-major CSR grouping from top-k route ids.
GroupedRoute build_grouped_route(const int* route_ids, int tokens, int topk, int experts);

struct ExpertWindow {
    std::vector<int> experts;         // active expert ids in this window
    std::vector<std::uint8_t> mask;   // [experts], 1 for selected experts
};

// Partitions active experts into bounded windows. Resident experts are selected first,
// then at most dynamic_limit missing experts per window. Every selected expert appears in
// exactly one window, in activation order. This planner never owns or releases pins.
std::vector<ExpertWindow> plan_active_windows(
    const GroupedRoute& route, int quota, int dynamic_limit,
    const std::vector<std::uint8_t>* vram_resident = nullptr);

struct MacroChunkPlan {
    int prompt_tokens = 0;
    int macro_tokens = 0;
    int sub_chunk = 0;
    int chunks = 0;
    int sub_chunks_per_macro = 0;
};

// Splits a prompt into layer-major macro-chunks and safe sub-chunks for attention/GDN/QSA.
MacroChunkPlan make_macro_chunk_plan(int prompt_tokens, int macro_limit, int sub_chunk);

} // namespace rocminfer::moe
