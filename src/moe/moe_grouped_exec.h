#pragma once

// Active-only grouped MoE executor (docs/MOE_STREAMING_REDESIGN.md §8.6).
//
// This is the one place where grouped-MoE kernels are launched. Both the
// host-routed path (the caller read the routes back and built a compact active
// expert list on the host) and the device-routed path (routes stay on the device
// and `moe_group_routes_*` builds counts/offsets/pointers in GPU memory) go
// through it, so there is a single active-only execution path in the runtime
// instead of one launch sequence per caller.
//
// Contract:
//  - Every launch is over a compact active expert list. The gate/up and down
//    stages receive pointer, count and offset tables indexed only by active
//    experts; for the device-routed path the table is `slot_table[active_ids[i]]`.
//    Inactive experts are never given work.
//  - The executor never synchronizes a stream and owns no device memory.
//    Callers own slot pins and event lifetimes around the launches.
//  - All pointer/count/offset arrays passed to the launch functions are DEVICE
//    pointers, because the grouped kernels read them on the device.
//  - `stats()` reports what was launched (active experts, routes, weight bytes,
//    FLOPs) so the runtime can put exact numbers into the trace op records and
//    derive the achieved weight bandwidth from the kernel time.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rocminfer::moe {

/**
 * @brief Compact active-expert list built on the host from a per-expert count array.
 *
 * Mirrors the CSR grouping of `build_grouped_route` but keeps only the expert-major
 * index tables the grouped kernels consume: the ascending active expert ids, their
 * counts, and the per-active-expert starting route slot.
 */
struct CompactActiveSet {
    std::vector<int> expert_ids;  ///< active expert ids, ascending
    std::vector<int> counts;      ///< routes per active expert, parallel to expert_ids
    std::vector<int> slot_offsets;///< first grouped route slot for each active expert
    int total_routes = 0;         ///< sum of counts
    int max_count = 0;            ///< largest per-expert count
};

/**
 * @brief Builds the compact active-expert list from host `counts[experts]` and `offsets`.
 *
 * @param counts   Per-expert route counts, length `experts`.
 * @param offsets  Per-expert route offsets, length `experts` (may be null: prefix sums of
 *                  `counts` are then used).
 * @param experts  Number of experts in the layer.
 * @param max_active Optional cap on the number of active experts (0 = no cap).
 */
[[nodiscard]] CompactActiveSet build_compact_active_set(const int* counts, const int* offsets,
                                                          int experts, std::size_t max_active = 0);

/**
 * @brief The shared active-only grouped-MoE launch path.
 */
class MoeGroupedExecutor {
public:
    /// Activation fused into the gate/up stage.
    enum class Activation : int {
        Silu = 0,         ///< silu(gate) * up
        ClampedSilu = 1, ///< SwiGLU with `swiglu_limit` clamp
        Geglu = 2,        ///< gelu_tanh(gate) * up
        Situ = 3,         ///< DeepSeek-V4.1 SiTU with optional pair scale and caps
    };

    /// Per-layer geometry and format description.
    struct Spec {
        int hidden = 0;            ///< K of gate/up, rows of down
        int expert_ff = 0;         ///< rows of gate/up, K of down
        int topk = 0;
        int experts = 0;
        std::uint32_t gate_type = 0; ///< gate/up GGML type id as decoded by the ops layer
        std::uint32_t up_type = 0;
        std::uint32_t down_type = 0;
        Activation activation = Activation::Silu;
        bool gate_up_combined = false;
        float swiglu_limit = 0.0f;
        float gate_cap = 0.0f;
        float up_cap = 0.0f;
    };

    /// Quantized (int8 dot4) activation inputs. All null = FP32 activation route.
    struct I8Input {
        const std::int8_t* xq = nullptr;   ///< [x_tokens, hidden]
        const float* sx = nullptr;         ///< [x_tokens, hidden/32]
        const std::int32_t* sumq = nullptr; ///< [x_tokens, hidden/32]
        const std::int8_t* xq2 = nullptr;  ///< second residual plane (x2 route)
        const float* sx2 = nullptr;
        const std::int32_t* sumq2 = nullptr;
        bool x2 = false;                    ///< two-plane (x2) quantization is available
        [[nodiscard]] bool enabled() const noexcept { return xq != nullptr; }
    };

    /// One gate/up+activation launch.
    struct GateUpCall {
        const void* const* gate_ptrs = nullptr; ///< device [active_experts]
        const void* const* up_ptrs = nullptr;   ///< device [active_experts]
        const int* counts = nullptr;            ///< device [active_experts]
        const int* slot_offsets = nullptr;      ///< device [active_experts]
        int active_experts = 0;                 ///< grid.y bound (compact list length)
        int max_count = 0;                      ///< largest route count in the launch
        const float* x = nullptr;               ///< device [x_tokens, hidden]
        int x_tokens = 0;
        const int* x_row_ids = nullptr;          ///< device [routes] or null for a single row
        int out_stride = 0;                     ///< usually expert_ff
        float* out = nullptr;                   ///< device [routes, out_stride]
        const float* pair_scale = nullptr;      ///< device [active_experts] (SiTU)
        std::uint64_t gate_slice_bytes = 0;     ///< weight bytes per active expert
        std::uint64_t up_slice_bytes = 0;
        std::uint64_t routes = 0;               ///< routes covered by this launch (stats)
        I8Input i8{};
        bool i8_loop_tiles = false;             ///< GeGLU i8 multi-tile route
    };

    /// One down launch.
    struct DownCall {
        const void* const* down_ptrs = nullptr; ///< device [active_experts]
        const int* counts = nullptr;            ///< device [active_experts]
        const int* slot_offsets = nullptr;      ///< device [active_experts]
        int active_experts = 0;
        int max_count = 0;
        const float* x = nullptr;               ///< device [routes, x_stride] (gate output)
        int x_stride = 0;
        float* out = nullptr;                   ///< device [routes, out_stride]
        int out_stride = 0;
        std::uint64_t down_slice_bytes = 0;     ///< weight bytes per active expert
        std::uint64_t routes = 0;
        I8Input i8{};
        bool i8_loop_tiles = false;
    };

    /// Deterministic top-k route combine.
    struct ReduceCall {
        const float* partial = nullptr;     ///< device [routes, width]
        const float* weights = nullptr;     ///< device [routes]
        const int* token_routes = nullptr;  ///< device [tokens * topk], -1 skips a route
        int tokens = 0;
        int topk = 0;
        int width = 0;
        float* out = nullptr;               ///< device [tokens, width]
        bool add = false;                   ///< accumulate into `out` instead of overwrite
    };

    /// Counters of the launches made through this executor instance.
    struct Stats {
        std::uint64_t gate_up_launches = 0;
        std::uint64_t down_launches = 0;
        std::uint64_t reduce_launches = 0;
        std::uint64_t gate_up_i8_launches = 0;
        std::uint64_t down_i8_launches = 0;
        std::uint64_t active_experts = 0;      ///< sum of active lists over gate/up launches
        std::uint64_t max_active_experts = 0;  ///< longest active list in one launch
        std::uint64_t routes = 0;              ///< sum of routes over gate/up launches
        std::uint64_t gate_up_weight_bytes = 0;
        std::uint64_t down_weight_bytes = 0;
        double gate_up_flops = 0.0;
        double down_flops = 0.0;
        [[nodiscard]] double gate_up_weight_bytes_per_active() const noexcept {
            return gate_up_launches ? static_cast<double>(gate_up_weight_bytes) /
                                            static_cast<double>(active_experts)
                                     : 0.0;
        }
    };

    explicit MoeGroupedExecutor(Spec spec);

    /**
     * @brief Launches gate/up + activation over the compact active expert list.
     *
     * Tries the int8 dot4 route when `call.i8.enabled()` and falls back to the FP32
     * activation kernel when the int8 route rejects the shape. Never synchronizes.
     *
     * @return true when a kernel was launched.
     */
    bool launch_gate_up(const GateUpCall& call, hipStream_t stream);

    /**
     * @brief Launches down over the active expert list (int8 route first when enabled).
     * @return true when a kernel was launched.
     */
    bool launch_down(const DownCall& call, hipStream_t stream);

    /// Launches the deterministic route combine. Never synchronizes.
    void launch_reduce(const ReduceCall& call, hipStream_t stream);

    [[nodiscard]] const Spec& spec() const noexcept { return spec_; }
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = Stats{}; }

private:
    Spec spec_;
    Stats stats_;
};

} // namespace rocminfer::moe
