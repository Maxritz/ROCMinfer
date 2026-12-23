// Instrumentation-floor probe kernels. The traced kernel runs the same wall_clock64
// begin/end slot path as production kernels; the no-op kernel provides the un-instrumented
// launch baseline used by the trace floor row.
#include "engine/core/trace_device.cuh"

namespace rocminfer::engine::detail {

__global__ void trace_floor_kernel(TraceSlot* slot, unsigned int* block_end) {
    trace_slot_begin(slot);
    trace_slot_end(slot, block_end);
}

__global__ void trace_floor_noop_kernel() {}

void trace_floor_kernel_launch(TraceSlot* slot, unsigned int* block_end,
                               hipStream_t stream) {
    trace_floor_kernel<<<1, 32, 0, stream>>>(slot, block_end);
}

void trace_floor_noop_launch(hipStream_t stream) {
    trace_floor_noop_kernel<<<1, 32, 0, stream>>>();
}

} // namespace rocminfer::engine::detail
