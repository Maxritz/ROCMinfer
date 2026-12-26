#pragma once
#include "core/device.h"
#include "core/trace.h"

namespace rocminfer {

// Writes `value` into `out[0..n)` on the stream. The first kernel of the new
// tree: it proves include paths, the HIP toolchain, launch and stream wiring,
// and the tracing contract (geometry + byte traffic when a trace is given).
void fill(Stream& stream, float* out, int n, float value, rocminfer::Trace* trace = nullptr);

}  // namespace rocminfer
