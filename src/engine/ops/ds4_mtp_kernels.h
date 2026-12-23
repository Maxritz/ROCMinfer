#pragma once
// DeepSeek-V4 MTP companion helpers (preview single-block NextN drafter layout:
// e_proj/h_proj + skewed-block hyper-connection transformer block).
#include <hip/hip_runtime.h>
#include <cstdint>

namespace rocminfer::engine::ops::ds4_mtp {

// x[t][s][d] += e[t][d] for every stream s (in-place stream broadcast of e_proj).
void add_stream_broadcast_f32(float* x, const float* e, int tokens, int streams, int hidden,
                              hipStream_t stream);

} // namespace rocminfer::engine::ops::ds4_mtp
