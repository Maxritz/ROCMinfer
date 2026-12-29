// HOST-COMPILE HARNESS ONLY — NOT AN IMPLEMENTATION.
//
// Host replacements for src/core/trace_probe.hip (device probe kernels that
// need the HIP toolchain). On a host-only harness the trace floor probes are
// no-ops: with ROCMINFER_CPU_BACKEND=1 nothing launches device kernels, and
// trace.cpp only calls these when a device trace is armed.
#include "core/trace_slot.h"

namespace rocminfer::detail {

void trace_floor_kernel_launch(TraceSlot* /*slot*/, unsigned int* /*block_end*/,
                               hipStream_t /*stream*/) {
    // No device tracing without a device; the trace floor row stays empty.
}

void trace_floor_noop_launch(hipStream_t /*stream*/) {}

}  // namespace rocminfer::detail
