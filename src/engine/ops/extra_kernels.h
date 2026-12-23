#pragma once
// Auxiliary RDNA2 kernels used by the K2-Horizon, DeepSeek-V4 and Inkling2 runtimes.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace rocminfer::engine::ops::extra {

// attn[i] *= softplus(beta * gate[i]) / beta (beta = ln 2 in K2-Horizon).
void softplus_beta_mul_f32(float* attn, const float* gate, int n, float beta, float inv_beta,
                           hipStream_t stream);
// x[i] = silu(x[i]).
void silu_inplace_f32(float* x, int n, hipStream_t stream);
// x[t][d] += ape[((pos0 + t) % ratio) * width + d]; ape is [ratio][width] row-major.
void add_ape_rows_f32(float* x, const float* ape, int tokens, int width, int pos0, int ratio,
                      hipStream_t stream);

} // namespace rocminfer::engine::ops::extra
