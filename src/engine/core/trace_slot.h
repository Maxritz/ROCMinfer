#pragma once
// Device <-> host shared trace slot layout and host launch-hook declarations.
// Timestamps come from wall_clock64 (100 MHz global steady clock, 10 ns/tick):
//  - start: block 0 thread 0 writes its entry at kernel entry;
//  - end: every block thread 0 writes its completion entry (no atomics/contention) into a
//    per-launch slice of the block-end pool; the host takes the max valid entry.
// The trace therefore avoids WDDM's ~20 us host cost per hipEventRecord and the contention
// cost of an atomicMax over every block.
#include <cstdint>
#include <hip/hip_runtime.h>

namespace rocminfer::engine {

struct alignas(16) TraceSlot {
    unsigned long long start; // block 0 thread 0 arrival timestamp
    unsigned long long pad;
};

namespace detail {

struct TraceLaunchHandle {
    TraceSlot* slot = nullptr;
    unsigned int* block_end = nullptr;
};

// Called immediately before a kernel launch by op launchers. Returns the slot pointer and
// per-block end-timestamp slice to pass as the final two kernel arguments (both nullptr when
// trace is inactive). Records host launch metadata in the currently active Trace op scope.
TraceLaunchHandle trace_begin_kernel(const char* kernel_name, unsigned grid_x, unsigned grid_y,
                                     unsigned grid_z, unsigned block_x, unsigned block_y,
                                     unsigned block_z, unsigned shared_bytes,
                                     std::uint64_t read_bytes, std::uint64_t write_bytes);

// Called immediately after the kernel launch to record host submit duration.
void trace_end_kernel();

// Implemented in core/trace_probe.hip; used for the instrumentation-floor row.
void trace_floor_kernel_launch(TraceSlot* slot, unsigned int* block_end,
                               hipStream_t stream);
void trace_floor_noop_launch(hipStream_t stream);

} // namespace detail
} // namespace rocminfer::engine
