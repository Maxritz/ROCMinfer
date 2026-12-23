#pragma once
#include "core/device.h"

namespace rocminfer {

// Writes `value` into `out[0..n)` on the stream. The first kernel of the new
// tree: it proves include paths, the HIP toolchain, launch and stream wiring.
void fill(Stream& stream, float* out, int n, float value);

}  // namespace rocminfer
