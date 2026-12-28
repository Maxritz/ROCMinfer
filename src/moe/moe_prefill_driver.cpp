#include "moe/moe_prefill_driver.h"

#include <algorithm>
#include <stdexcept>

namespace rocminfer::moe {

MoePrefillDriver::MoePrefillDriver(Config config) : config_(config) {
    if (config_.macro_limit <= 0) config_.macro_limit = 1024;
    if (config_.sub_chunk <= 0) config_.sub_chunk = 256;
    if (config_.sub_chunk > config_.macro_limit) config_.sub_chunk = config_.macro_limit;
}

const MacroChunkPlan& MoePrefillDriver::plan(int prompt_tokens) const {
    if (prompt_tokens < 0) throw std::invalid_argument("MoePrefillDriver: negative tokens");
    plan_ = make_macro_chunk_plan(prompt_tokens, config_.macro_limit, config_.sub_chunk);
    return plan_;
}

std::size_t MoePrefillDriver::residual_bytes(int tokens) const {
    if (tokens <= 0 || config_.hidden <= 0) return 0;
    return static_cast<std::size_t>(tokens) * std::size_t(config_.hidden) * sizeof(float);
}

bool MoePrefillDriver::run(int prompt_tokens, int layers, const Callbacks& cb, Result& result) {
    result = Result{};
    const MacroChunkPlan p = plan(prompt_tokens);
    result.tokens = p.macro_tokens;
    result.sub_chunks = p.sub_chunks_per_macro;
    result.layers = layers;
    if (p.macro_tokens <= 0) return true;
    if (layers <= 0) return true;
    if (config_.experts <= 0 || config_.topk <= 0) {
        result.fallback = true;
        result.fallback_reason = "invalid route geometry";
        return false;
    }
    if (!cb.attention || !cb.route || !cb.routed_experts || !cb.shared_and_post) {
        result.fallback = true;
        result.fallback_reason = "missing callback";
        return false;
    }

    std::vector<int> route_ids;
    for (int layer = 0; layer < layers; ++layer) {
        // 1. Attention / GDN / QSA for all tokens of the macro-chunk, in safe sub-chunks.
        for (int s = 0; s < p.sub_chunks_per_macro; ++s) {
            const int tok0 = s * p.sub_chunk;
            const int count = std::min(p.sub_chunk, p.macro_tokens - tok0);
            if (count <= 0) break;
            if (!cb.attention(tok0, count)) {
                result.fallback = true;
                result.fallback_reason = "attention rejected";
                return false;
            }
        }
        // 2. Router + full-macro route plan (one plan per layer, not per sub-chunk).
        route_ids.clear();
        if (!cb.route(route_ids)) {
            result.fallback = true;
            result.fallback_reason = "route rejected";
            return false;
        }
        const std::size_t expected =
            static_cast<std::size_t>(p.macro_tokens) * static_cast<std::size_t>(config_.topk);
        if (route_ids.size() != expected) {
            result.fallback = true;
            result.fallback_reason = "route size mismatch";
            return false;
        }
        GroupedRoute route;
        try {
            route = build_grouped_route(route_ids.data(), p.macro_tokens, config_.topk,
                                         config_.experts);
        } catch (const std::exception&) {
            result.fallback = true;
            result.fallback_reason = "route id out of range";
            return false;
        }
        ++result.route_plans;
        result.active_experts += static_cast<int>(route.active_experts.size());
        // 3+4. Stage/load each active expert once and run grouped gate/up/down for all rows.
        if (!route.active_experts.empty() && !cb.routed_experts(route)) {
            result.fallback = true;
            result.fallback_reason = "routed experts rejected";
            return false;
        }
        // 5. Shared expert and residual/post-processing for all macro tokens.
        if (!cb.shared_and_post(p.macro_tokens)) {
            result.fallback = true;
            result.fallback_reason = "shared expert rejected";
            return false;
        }
    }
    return true;
}

} // namespace rocminfer::moe
