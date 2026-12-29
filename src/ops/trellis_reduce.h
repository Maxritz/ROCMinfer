#pragma once

#include <hip/hip_runtime.h>

namespace rocminfer::ops::ggml {

// Deterministically reduce routed expert rows in token-major route order. `src` is
// [tokens, n_used, width], `weights` is [tokens, n_used], and `dst` is [tokens, width].
void trellis_reduce_routes_f32(const float* src, const float* weights, int tokens,
                               int n_used, int width, float* dst, hipStream_t stream);

} // namespace rocminfer::ops::ggml
