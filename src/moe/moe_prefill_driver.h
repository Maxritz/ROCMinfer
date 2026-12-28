#pragma once

// Layer-major macro-chunk prefill driver (docs/MOE_STREAMING_REDESIGN.md §8.7).
//
// The driver owns the macro-chunk geometry and the layer-major orchestration order:
//
//   for each layer l:
//     1. run attention / GDN / QSA for every sub-chunk of the macro-chunk;
//     2. run the router and build the route plan for the FULL macro-chunk;
//     3. group routes by unique expert (expert-major CSR);
//     4. load/stage each active expert once and run grouped gate/up/down for all of
//        its rows;
//     5. shared expert and post-processing for all macro tokens.
//
// Only the hidden residual [T_macro, hidden] is held at macro width; attention state
// advances sub-chunk by sub-chunk through the caller's callback. The routing, grouping and
// staging decisions stay in the existing moe components (moe_group_plan, moe_grouped_exec,
// tiered_weight_cache). When any callback rejects (MTP / multi-sequence / unsupported
// state), run() reports fallback and the caller uses its existing chunk path.

#include "moe/moe_group_plan.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace rocminfer::moe {

/**
 * @brief Layer-major macro-chunk orchestration for MoE prefill (§8.7).
 */
class MoePrefillDriver {
public:
    struct Config {
        int hidden = 0;          ///< hidden width of the residual held per macro token
        int experts = 0;
        int topk = 0;
        int macro_limit = 1024; ///< maximum tokens held in one macro-chunk
        int sub_chunk = 256;    ///< safe sub-chunk size for attention/GDN/QSA kernels
    };

    /**
     * @brief Callbacks invoked for each phase of each layer.
     *
     * Every callback returns false to request fallback to the existing chunk path.
     */
    struct Callbacks {
        /// Run attention/GDN/QSA for tokens [tok0, tok0 + count) of the current layer.
        std::function<bool(int tok0, int count)> attention;
        /// Fill `route_ids` with `tokens * topk` expert ids (row-major, top-k order).
        std::function<bool(std::vector<int>& route_ids)> route;
        /// Run the routed experts for the full macro-chunk. `route` is the deterministic
        /// expert-major CSR plan: `route.active_experts` is the compact active list and
        /// each active expert's rows are `token_rows[offsets[e] .. offsets[e+1])`.
        std::function<bool(const GroupedRoute& route)> routed_experts;
        /// Shared expert and residual/post-processing for all macro tokens.
        std::function<bool(int tokens)> shared_and_post;
    };

    struct Result {
        int tokens = 0;          ///< macro-chunk tokens processed
        int sub_chunks = 0;      ///< attention sub-chunks per layer
        int layers = 0;
        int route_plans = 0;     ///< number of full-macro route plans built
        int active_experts = 0;  ///< sum of active experts over all route plans
        bool fallback = false;
        const char* fallback_reason = "";
    };

    explicit MoePrefillDriver(Config config);

    /// Plan for a prompt of `prompt_tokens` (first macro-chunk).
    [[nodiscard]] const MacroChunkPlan& plan(int prompt_tokens) const;

    /// Bytes of the FP32 hidden residual held for `tokens` macro tokens.
    [[nodiscard]] std::size_t residual_bytes(int tokens) const;

    /**
     * @brief Runs `layers` layer-major passes over the first macro-chunk of `prompt_tokens`.
     *
     * @return true when all layers completed; false with `result.fallback` set and
     *         `result.fallback_reason` describing the rejected phase otherwise.
     */
    bool run(int prompt_tokens, int layers, const Callbacks& cb, Result& result);

private:
    Config config_;
    mutable MacroChunkPlan plan_;
};

} // namespace rocminfer::moe
