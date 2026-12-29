#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>

namespace rocminfer::ops::ggml {

int q8_0_prepack_qs_stride(int k);
int q8_0_prepack_d_stride(int k);
void prepack_q8_0_cpu(const void* src, int rows, int k,
                      std::uint8_t* dst_qs, float* dst_d);
void prepack_q8_0_gpu(const void* src_dev, int rows, int k, void* dst_qs_dev,
                      void* dst_d_dev, hipStream_t stream);
void matmul_q8_0_i8_prepacked_dense_f32(const void* qs_dev, const void* d_dev, int rows, int k,
                                        const std::int8_t* xq, const float* sx, int tokens,
                                        int out_stride, float* out, hipStream_t stream);

// Optional standalone gfx1031 HSACO implementation. Returns false when the
// code object or requested schedule is unavailable, allowing the native HIP path.
bool matmul_q8_hsaco_prepacked_dense_f32(const void* qs_dev, const void* d_dev, int rows, int k,
                                         const std::int8_t* xq, const float* sx, int tokens,
                                         int out_stride, float* out, hipStream_t stream);
bool matmul_q8_hsaco_decode_f32(const void* w_dev, const std::int8_t* xq, const float* sx,
                                int rows, int k, int tokens, int out_stride, float* out,
                                hipStream_t stream);
bool q8_hsaco_gate_up_silu_64x64_f32(const void* gate_w, const void* up_w, int rows, int k,
                                     const std::int8_t* xq, const float* sx, int tokens,
                                     int out_stride, float* out, hipStream_t stream);

} // namespace rocminfer::ops::ggml
