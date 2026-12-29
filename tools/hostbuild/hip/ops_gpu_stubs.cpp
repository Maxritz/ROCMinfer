// HOST-COMPILE HARNESS ONLY — NOT AN IMPLEMENTATION.
//
// Link-side replacements for the grouped-MoE dispatch entry points that live in
// src/ops/ggml_ops.hip (device kernels). The moe unit-test binary links the
// whole moe library, whose MoeGroupedExecutor references these symbols even
// though the exercised paths (layout, residency, group planning, logical cache,
// tiered-cache policy) are host-side. If a test ever actually reaches one of
// these, it fails loudly: executing real grouped-MoE kernels requires HIP.
//
// Not part of any CMake target; see tools/hostbuild/README.md.
#include "ops/ggml_kernels.h"

#include <stdexcept>
#include <string>

namespace {
[[noreturn]] void needs_gpu(const char* fn) {
    throw std::runtime_error(std::string("GPU required in host test harness: ") + fn);
}
}  // namespace

namespace rocminfer::ops::ggml {

bool grouped_moe_gate_up_silu_f32(std::uint32_t, const void* const*, const void* const*,
                                  const int*, const int*, int, int, int, const float*, int, int,
                                  const int*, int, float*, hipStream_t) {
    needs_gpu("grouped_moe_gate_up_silu_f32");
}
bool grouped_moe_gate_up_geglu_f32(std::uint32_t, const void* const*, const void* const*,
                                   const int*, const int*, int, int, int, const float*, int, int,
                                   const int*, int, float*, hipStream_t) {
    needs_gpu("grouped_moe_gate_up_geglu_f32");
}
bool grouped_moe_gate_up_clamped_f32(std::uint32_t, const void* const*, const void* const*,
                                     const int*, const int*, int, int, int, const float*, int,
                                     int, const int*, int, float*, float, hipStream_t) {
    needs_gpu("grouped_moe_gate_up_clamped_f32");
}
bool grouped_moe_down_f32(std::uint32_t, const void* const*, const int*, const int*, int, int,
                          int, const float*, int, float*, int, int, hipStream_t) {
    needs_gpu("grouped_moe_down_f32");
}
bool grouped_moe_gate_up_silu_i8_f32(std::uint32_t, const void* const*, const void* const*,
                                     const int*, const int*, int, int, int, const std::int8_t*,
                                     const float*, const std::int32_t*, int, int, const int*,
                                     int, float*, hipStream_t) {
    needs_gpu("grouped_moe_gate_up_silu_i8_f32");
}
bool grouped_moe_gate_up_geglu_i8_f32(std::uint32_t, const void* const*, const void* const*,
                                      const int*, const int*, int, int, int, const std::int8_t*,
                                      const float*, const std::int32_t*, int, int, const int*,
                                      int, float*, hipStream_t, bool) {
    needs_gpu("grouped_moe_gate_up_geglu_i8_f32");
}
bool grouped_moe_gate_up_silu_i8_x2_f32(std::uint32_t, const void* const*, const void* const*,
                                        const int*, const int*, int, int, int,
                                        const std::int8_t*, const std::int8_t*, const float*,
                                        const float*, const std::int32_t*, const std::int32_t*,
                                        int, int, const int*, int, float*, hipStream_t) {
    needs_gpu("grouped_moe_gate_up_silu_i8_x2_f32");
}
bool grouped_moe_gate_up_geglu_i8_x2_f32(std::uint32_t, const void* const*, const void* const*,
                                         const int*, const int*, int, int, int,
                                         const std::int8_t*, const std::int8_t*, const float*,
                                         const float*, const std::int32_t*, const std::int32_t*,
                                         int, int, const int*, int, float*, hipStream_t) {
    needs_gpu("grouped_moe_gate_up_geglu_i8_x2_f32");
}
bool grouped_moe_down_i8_f32(std::uint32_t, const void* const*, const int*, const int*, int, int,
                             int, const std::int8_t*, const float*, const std::int32_t*, int,
                             float*, int, hipStream_t, bool) {
    needs_gpu("grouped_moe_down_i8_f32");
}
bool grouped_moe_down_i8_x2_f32(std::uint32_t, const void* const*, const int*, const int*, int,
                                int, int, const std::int8_t*, const std::int8_t*, const float*,
                                const float*, const std::int32_t*, const std::int32_t*, int,
                                float*, int, hipStream_t) {
    needs_gpu("grouped_moe_down_i8_x2_f32");
}
bool grouped_moe_gate_up_situ_f32(std::uint32_t, const void* const*, const void* const*,
                                  const int*, const int*, int, int, int, const float*, int, int,
                                  const int*, int, float*, const float*, float, float,
                                  hipStream_t) {
    needs_gpu("grouped_moe_gate_up_situ_f32");
}
void grouped_moe_reduce_f32(const float*, const float*, const int*, int, int, int, float*,
                            hipStream_t) {
    needs_gpu("grouped_moe_reduce_f32");
}
void grouped_moe_reduce_add_window_f32(const float*, const float*, const int*, int, int, int,
                                       float*, hipStream_t) {
    needs_gpu("grouped_moe_reduce_add_window_f32");
}

}  // namespace rocminfer::ops::ggml
