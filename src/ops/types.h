#pragma once
#include <cstdint>
#include <string_view>

// GGML tensor type registry: every stored format the engine reads, with its
// block geometry. This is the single place a type id is defined; kernels and
// the artifact layer refer to these names, never to bare integers.
namespace rocminfer::ops {

enum class GgmlType : std::uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    // ROCm-internal packed layouts produced by this engine.
    Q4_0_ROCMFP4 = 100,
    Q4_0_ROCMFP4_FAST = 101,
    Q6_0_ROCMFPX = 102,
    Q8_0_ROCMFPX = 103,
    Q3_0_ROCMFPX = 104,
    Q2_0_ROCMFPX = 107,
    Q4_0_ROCMI4 = 108,
    IQ2_XXS_128 = 116,
    IQ2_XS_128 = 117,
    PQ2_0 = 142,
    PTQ1_0 = 143,
    PQ1_0 = 144,
    PQ2_0M = 145,
    Q4_K_NATIVE = 150,
};

struct TypeInfo {
    GgmlType type;
    std::string_view name;
    std::uint32_t block_elems;  // elements per stored block
    std::uint32_t block_bytes;  // stored bytes per block
    bool quantized;             // false only for the dense float types
};

// nullptr for an unknown type id.
[[nodiscard]] const TypeInfo* type_info(GgmlType type);
[[nodiscard]] const TypeInfo* type_info(std::uint32_t type);
[[nodiscard]] const char* type_name(GgmlType type);

// Stored bytes for `elems` elements. Throws for an unknown type or when
// `elems` is not a multiple of the block size.
[[nodiscard]] std::uint64_t row_bytes(GgmlType type, std::uint64_t elems);

}  // namespace rocminfer::ops
