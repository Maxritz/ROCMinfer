// Tiny device-side state-advance kernel for chained HIP Graph decode.
#include "ops/ggml_kernels.h"
#include "core/hip_check.h"
#include <hip/hip_runtime.h>

namespace rocminfer::ops::ggml {
namespace {

__launch_bounds__(1) __global__ void decode_params_advance_kernel(
    std::int32_t* __restrict__ params, std::int32_t* __restrict__ out_ids) {
    const int step = params[6];
    const std::int32_t nxt = params[5];
    out_ids[step] = nxt;
    params[0] = nxt;
    params[1] = params[1] + 1;
    params[2] = params[2] + 1;
    params[6] = step + 1;
}

} // namespace

void decode_params_advance_i32(std::int32_t* params_dev, std::int32_t* out_ids_dev,
                               hipStream_t stream) {
    decode_params_advance_kernel<<<1, 1, 0, stream>>>(params_dev, out_ids_dev);
    ROCMINFER_HIP_CHECK(hipGetLastError());
}

} // namespace rocminfer::ops::ggml
