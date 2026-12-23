#pragma once
// Kernel-side instrumentation helpers (include only from .hip translation units).
#include "engine/core/trace_slot.h"
#include <hip/hip_runtime.h>

namespace rocminfer::engine {
namespace detail {

__device__ __forceinline__ void trace_slot_begin(TraceSlot* slot) {
    if (slot != nullptr && threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0 &&
        blockIdx.z == 0) {
        slot->start = static_cast<unsigned long long>(wall_clock64());
    }
}

// Each active block's thread 0 writes one unique entry; early-returning inactive blocks leave
// their zero-initialized entry untouched and are ignored by the host max reduction.
__device__ __forceinline__ void trace_slot_end(TraceSlot* slot, unsigned int* block_end) {
    (void)slot;
    if (block_end == nullptr || threadIdx.x != 0) return;
    const unsigned idx =
        (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    block_end[idx] = static_cast<unsigned int>(wall_clock64());
}

// RAII guard: records the block-0 start on construction and the per-block end on every exit
// path (including early returns).
struct TraceBlockGuard {
    TraceSlot* slot;
    unsigned int* block_end;
    __device__ TraceBlockGuard(TraceSlot* s, unsigned int* b) : slot(s), block_end(b) {
        trace_slot_begin(slot);
    }
    __device__ ~TraceBlockGuard() { trace_slot_end(slot, block_end); }
};

} // namespace detail
using detail::trace_slot_begin;
using detail::trace_slot_end;
using detail::TraceBlockGuard;
} // namespace rocminfer::engine
