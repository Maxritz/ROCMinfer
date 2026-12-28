#include "moe/moe_grouped_exec.h"

#include "ops/ggml_kernels.h"

#include <algorithm>
#include <limits>

namespace rocminfer::moe {

CompactActiveSet build_compact_active_set(const int* counts, const int* offsets, int experts,
                                           std::size_t max_active) {
    CompactActiveSet out;
    if (!counts || experts <= 0) return out;
    int running = 0;
    for (int e = 0; e < experts; ++e) {
        const int cnt = counts[e];
        const int off = offsets ? offsets[e] : running;
        running += std::max(0, cnt);
        if (cnt <= 0) continue;
        if (max_active != 0 && out.expert_ids.size() >= max_active) break;
        out.expert_ids.push_back(e);
        out.counts.push_back(cnt);
        out.slot_offsets.push_back(off);
        out.total_routes += cnt;
        out.max_count = std::max(out.max_count, cnt);
    }
    return out;
}

MoeGroupedExecutor::MoeGroupedExecutor(Spec spec) : spec_(spec) {}

bool MoeGroupedExecutor::launch_gate_up(const GateUpCall& c, hipStream_t stream) {
    if (c.active_experts <= 0 || c.max_count <= 0 || c.x_tokens <= 0) return false;
    if (!c.gate_ptrs || !c.counts || !c.slot_offsets || !c.out) return false;
    const int rows = spec_.expert_ff;
    const int k = spec_.hidden;
    bool ok = false;
    bool used_i8 = false;

    if (c.i8.enabled()) {
        using ops::ggml::grouped_moe_gate_up_geglu_i8_f32;
        using ops::ggml::grouped_moe_gate_up_geglu_i8_x2_f32;
        using ops::ggml::grouped_moe_gate_up_silu_i8_f32;
        using ops::ggml::grouped_moe_gate_up_silu_i8_x2_f32;
        if (spec_.activation == Activation::Geglu) {
            if (c.i8.x2)
                ok = grouped_moe_gate_up_geglu_i8_x2_f32(
                    spec_.gate_type, c.gate_ptrs, c.up_ptrs, c.counts, c.slot_offsets,
                    c.active_experts, rows, k, c.i8.xq, c.i8.xq2, c.i8.sx, c.i8.sx2,
                    c.i8.sumq, c.i8.sumq2, c.x_tokens, c.max_count, c.x_row_ids,
                    c.out_stride, c.out, stream);
            else
                ok = grouped_moe_gate_up_geglu_i8_f32(
                    spec_.gate_type, c.gate_ptrs, c.up_ptrs, c.counts, c.slot_offsets,
                    c.active_experts, rows, k, c.i8.xq, c.i8.sx, c.i8.sumq, c.x_tokens,
                    c.max_count, c.x_row_ids, c.out_stride, c.out, stream, c.i8_loop_tiles);
        } else {
            if (c.i8.x2)
                ok = grouped_moe_gate_up_silu_i8_x2_f32(
                    spec_.gate_type, c.gate_ptrs, c.up_ptrs, c.counts, c.slot_offsets,
                    c.active_experts, rows, k, c.i8.xq, c.i8.xq2, c.i8.sx, c.i8.sx2,
                    c.i8.sumq, c.i8.sumq2, c.x_tokens, c.max_count, c.x_row_ids,
                    c.out_stride, c.out, stream);
            else
                ok = grouped_moe_gate_up_silu_i8_f32(
                    spec_.gate_type, c.gate_ptrs, c.up_ptrs, c.counts, c.slot_offsets,
                    c.active_experts, rows, k, c.i8.xq, c.i8.sx, c.i8.sumq, c.x_tokens,
                    c.max_count, c.x_row_ids, c.out_stride, c.out, stream);
        }
        used_i8 = ok;
    }

    if (!ok) {
        switch (spec_.activation) {
        case Activation::Geglu:
            ok = ops::ggml::grouped_moe_gate_up_geglu_f32(
                spec_.gate_type, c.gate_ptrs, c.up_ptrs, c.counts, c.slot_offsets,
                c.active_experts, rows, k, c.x, c.x_tokens, c.max_count, c.x_row_ids,
                c.out_stride, c.out, stream);
            break;
        case Activation::Situ:
            ok = ops::ggml::grouped_moe_gate_up_situ_f32(
                spec_.gate_type, c.gate_ptrs, c.up_ptrs, c.counts, c.slot_offsets,
                c.active_experts, rows, k, c.x, c.x_tokens, c.max_count, c.x_row_ids,
                c.out_stride, c.out, c.pair_scale, spec_.gate_cap, spec_.up_cap, stream);
            break;
        case Activation::ClampedSilu:
            ok = ops::ggml::grouped_moe_gate_up_clamped_f32(
                spec_.gate_type, c.gate_ptrs, c.up_ptrs, c.counts, c.slot_offsets,
                c.active_experts, rows, k, c.x, c.x_tokens, c.max_count, c.x_row_ids,
                c.out_stride, c.out, spec_.swiglu_limit, stream);
            break;
        case Activation::Silu:
        default:
            if (spec_.swiglu_limit > 0.0f)
                ok = ops::ggml::grouped_moe_gate_up_clamped_f32(
                    spec_.gate_type, c.gate_ptrs, c.up_ptrs, c.counts, c.slot_offsets,
                    c.active_experts, rows, k, c.x, c.x_tokens, c.max_count, c.x_row_ids,
                    c.out_stride, c.out, spec_.swiglu_limit, stream);
            else
                ok = ops::ggml::grouped_moe_gate_up_silu_f32(
                    spec_.gate_type, c.gate_ptrs, c.up_ptrs, c.counts, c.slot_offsets,
                    c.active_experts, rows, k, c.x, c.x_tokens, c.max_count, c.x_row_ids,
                    c.out_stride, c.out, stream);
            break;
        }
    }
    if (!ok) return false;

    ++stats_.gate_up_launches;
    if (used_i8) ++stats_.gate_up_i8_launches;
    stats_.active_experts += static_cast<std::uint64_t>(c.active_experts);
    stats_.max_active_experts =
        std::max(stats_.max_active_experts, static_cast<std::uint64_t>(c.active_experts));
    stats_.routes += c.routes;
    stats_.gate_up_weight_bytes +=
        static_cast<std::uint64_t>(c.active_experts) * (c.gate_slice_bytes + c.up_slice_bytes);
    stats_.gate_up_flops +=
        4.0 * static_cast<double>(c.routes) * double(rows) * double(k);
    return true;
}

bool MoeGroupedExecutor::launch_down(const DownCall& c, hipStream_t stream) {
    if (c.active_experts <= 0 || c.max_count <= 0) return false;
    if (!c.down_ptrs || !c.counts || !c.slot_offsets || !c.x || !c.out) return false;
    const int rows = spec_.hidden;
    const int k = spec_.expert_ff;
    bool ok = false;
    bool used_i8 = false;

    if (c.i8.enabled()) {
        if (c.i8.x2)
            ok = ops::ggml::grouped_moe_down_i8_x2_f32(
                spec_.down_type, c.down_ptrs, c.counts, c.slot_offsets, c.active_experts, rows,
                k, c.i8.xq, c.i8.xq2, c.i8.sx, c.i8.sx2, c.i8.sumq, c.i8.sumq2, c.max_count,
                c.out, c.out_stride, stream);
        else
            ok = ops::ggml::grouped_moe_down_i8_f32(
                spec_.down_type, c.down_ptrs, c.counts, c.slot_offsets, c.active_experts, rows,
                k, c.i8.xq, c.i8.sx, c.i8.sumq, c.max_count, c.out, c.out_stride, stream,
                c.i8_loop_tiles);
        used_i8 = ok;
    }
    if (!ok) {
        ok = ops::ggml::grouped_moe_down_f32(spec_.down_type, c.down_ptrs, c.counts,
                                               c.slot_offsets, c.active_experts, rows, k, c.x,
                                               c.x_stride, c.out, c.out_stride, c.max_count,
                                               stream);
    }
    if (!ok) return false;

    ++stats_.down_launches;
    if (used_i8) ++stats_.down_i8_launches;
    stats_.down_weight_bytes +=
        static_cast<std::uint64_t>(c.active_experts) * c.down_slice_bytes;
    stats_.down_flops += 2.0 * static_cast<double>(c.routes) * double(rows) * double(k);
    return true;
}

void MoeGroupedExecutor::launch_reduce(const ReduceCall& c, hipStream_t stream) {
    if (!c.partial || !c.weights || !c.token_routes || !c.out || c.tokens <= 0 ||
        c.topk <= 0 || c.width <= 0)
        return;
    if (c.add) {
        ops::ggml::grouped_moe_reduce_add_window_f32(c.partial, c.weights, c.token_routes,
                                                      c.tokens, c.topk, c.width, c.out, stream);
    } else {
        ops::ggml::grouped_moe_reduce_f32(c.partial, c.weights, c.token_routes, c.tokens,
                                            c.topk, c.width, c.out, stream);
    }
    ++stats_.reduce_launches;
}

} // namespace rocminfer::moe
