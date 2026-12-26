#include "moe/moe_group_plan.h"

#include <algorithm>
#include <stdexcept>

namespace rocminfer::moe {

GroupedRoute build_grouped_route(const int* route_ids, int tokens, int topk, int experts) {
    if (!route_ids || tokens <= 0 || topk <= 0 || experts <= 0)
        throw std::invalid_argument("build_grouped_route: invalid geometry");
    const int routes = tokens * topk;
    GroupedRoute out;
    out.tokens = tokens;
    out.topk = topk;
    out.experts = experts;
    out.counts.assign(static_cast<std::size_t>(experts), 0);
    out.active_mask.assign(static_cast<std::size_t>(experts), 0);
    for (int i = 0; i < routes; ++i) {
        const int e = route_ids[i];
        if (e < 0 || e >= experts) throw std::out_of_range("build_grouped_route: route id");
        ++out.counts[static_cast<std::size_t>(e)];
    }
    out.offsets.assign(static_cast<std::size_t>(experts) + 1, 0);
    for (int e = 0; e < experts; ++e) {
        out.offsets[static_cast<std::size_t>(e) + 1] =
            out.offsets[static_cast<std::size_t>(e)] + out.counts[static_cast<std::size_t>(e)];
        if (out.counts[static_cast<std::size_t>(e)] > 0) {
            out.active_experts.push_back(e);
            out.active_mask[static_cast<std::size_t>(e)] = 1;
        }
    }
    std::vector<int> cursor(out.offsets.begin(), out.offsets.end() - 1);
    out.token_rows.assign(static_cast<std::size_t>(routes), 0);
    out.route_slot.assign(static_cast<std::size_t>(routes), 0);
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < topk; ++j) {
            const int idx = t * topk + j;
            const int e = route_ids[idx];
            const int slot = cursor[static_cast<std::size_t>(e)]++;
            out.token_rows[static_cast<std::size_t>(slot)] = t;
            out.route_slot[static_cast<std::size_t>(idx)] = slot;
        }
    }
    return out;
}

std::vector<ExpertWindow> plan_active_windows(
    const GroupedRoute& route, int quota, int dynamic_limit,
    const std::vector<std::uint8_t>* vram_resident) {
    if (quota <= 0) throw std::invalid_argument("plan_active_windows: quota");
    if (dynamic_limit < 0) dynamic_limit = 0;
    std::vector<ExpertWindow> windows;
    std::vector<int> remaining = route.active_experts;
    while (!remaining.empty()) {
        ExpertWindow w;
        w.mask.assign(static_cast<std::size_t>(route.experts), 0);
        std::vector<int> next_remaining;
        int selected = 0;
        int missing = 0;
        for (int e : remaining) {
            const bool resident = vram_resident &&
                                  static_cast<std::size_t>(e) < vram_resident->size() &&
                                  (*vram_resident)[static_cast<std::size_t>(e)] != 0;
            const bool can_take = resident ? (selected < quota)
                                           : (selected < quota && missing < dynamic_limit);
            if (can_take) {
                w.experts.push_back(e);
                w.mask[static_cast<std::size_t>(e)] = 1;
                ++selected;
                if (!resident) ++missing;
            } else {
                next_remaining.push_back(e);
            }
        }
        if (selected == 0) {
            // dynamic_limit == 0 and no resident experts: take one window of quota to make
            // progress, matching the active-only grouped fallback.
            for (int e : remaining) {
                if (selected >= quota) {
                    next_remaining.push_back(e);
                    continue;
                }
                w.experts.push_back(e);
                w.mask[static_cast<std::size_t>(e)] = 1;
                ++selected;
            }
        }
        windows.push_back(std::move(w));
        remaining = std::move(next_remaining);
    }
    return windows;
}

MacroChunkPlan make_macro_chunk_plan(int prompt_tokens, int macro_limit, int sub_chunk) {
    if (prompt_tokens < 0) throw std::invalid_argument("make_macro_chunk_plan: prompt tokens");
    if (macro_limit <= 0) throw std::invalid_argument("make_macro_chunk_plan: macro limit");
    if (sub_chunk <= 0) throw std::invalid_argument("make_macro_chunk_plan: sub chunk");
    MacroChunkPlan plan;
    plan.prompt_tokens = prompt_tokens;
    plan.macro_tokens = std::min(prompt_tokens, macro_limit);
    plan.sub_chunk = std::min(sub_chunk, macro_limit);
    plan.chunks = prompt_tokens == 0 ? 0 : (prompt_tokens + macro_limit - 1) / macro_limit;
    plan.sub_chunks_per_macro =
        plan.macro_tokens == 0 ? 0 : (plan.macro_tokens + plan.sub_chunk - 1) / plan.sub_chunk;
    return plan;
}

} // namespace rocminfer::moe
