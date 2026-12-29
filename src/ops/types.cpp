#include "ops/types.h"

#include <stdexcept>
#include <string>

namespace rocminfer::ops {
namespace {

// Block geometry: 32-element blocks for the classic ggml formats, 64 for
// Q2_0, 128 for the ROCm 128-block layouts, 256 for every K-quant/IQ type,
// and 1 for dense floats.
constexpr TypeInfo kTypes[] = {
    {GgmlType::F32, "F32", 1, 4, false},
    {GgmlType::F16, "F16", 1, 2, false},
    {GgmlType::BF16, "BF16", 1, 2, false},
    {GgmlType::Q4_0, "Q4_0", 32, 18, true},
    {GgmlType::Q4_1, "Q4_1", 32, 20, true},
    {GgmlType::Q5_0, "Q5_0", 32, 22, true},
    {GgmlType::Q5_1, "Q5_1", 32, 24, true},
    {GgmlType::Q8_0, "Q8_0", 32, 34, true},
    {GgmlType::IQ4_NL, "IQ4_NL", 32, 18, true},
    {GgmlType::MXFP4, "MXFP4", 32, 17, true},
    {GgmlType::Q2_K, "Q2_K", 256, 84, true},
    {GgmlType::Q3_K, "Q3_K", 256, 110, true},
    {GgmlType::Q4_K, "Q4_K", 256, 144, true},
    {GgmlType::Q5_K, "Q5_K", 256, 176, true},
    {GgmlType::Q6_K, "Q6_K", 256, 210, true},
    {GgmlType::IQ2_XXS, "IQ2_XXS", 256, 66, true},
    {GgmlType::IQ2_XS, "IQ2_XS", 256, 74, true},
    {GgmlType::IQ3_XXS, "IQ3_XXS", 256, 98, true},
    {GgmlType::IQ1_S, "IQ1_S", 256, 50, true},
    {GgmlType::IQ3_S, "IQ3_S", 256, 110, true},
    {GgmlType::IQ2_S, "IQ2_S", 256, 82, true},
    {GgmlType::IQ4_XS, "IQ4_XS", 256, 136, true},
    {GgmlType::IQ1_M, "IQ1_M", 256, 56, true},
    {GgmlType::TQ1_0, "TQ1_0", 256, 54, true},
    {GgmlType::TQ2_0, "TQ2_0", 256, 66, true},
    {GgmlType::NVFP4, "NVFP4", 64, 36, true},
    {GgmlType::Q1_0, "Q1_0", 128, 18, true},
    {GgmlType::Q2_0, "Q2_0", 64, 18, true},
    {GgmlType::Q4_0_ROCMFP4, "Q4_0_ROCMFP4", 32, 18, true},
    {GgmlType::Q4_0_ROCMFP4_FAST, "Q4_0_ROCMFP4_FAST", 32, 17, true},
    {GgmlType::Q6_0_ROCMFPX, "Q6_0_ROCMFPX", 32, 26, true},
    {GgmlType::Q8_0_ROCMFPX, "Q8_0_ROCMFPX", 32, 33, true},
    {GgmlType::Q3_0_ROCMFPX, "Q3_0_ROCMFPX", 32, 14, true},
    {GgmlType::Q2_0_ROCMFPX, "Q2_0_ROCMFPX", 32, 10, true},
    {GgmlType::Q4_0_ROCMI4, "Q4_0_ROCMI4", 32, 17, true},
    {GgmlType::IQ2_XXS_128, "IQ2_XXS_128", 128, 34, true},
    {GgmlType::IQ2_XS_128, "IQ2_XS_128", 128, 38, true},
    {GgmlType::PQ2_0, "PQ2_0", 128, 34, true},
    {GgmlType::PTQ1_0, "PTQ1_0", 128, 28, true},
    {GgmlType::PQ1_0, "PQ1_0", 64, 10, true},
    {GgmlType::PQ2_0M, "PQ2_0M", 128, 36, true},
    {GgmlType::Q4_K_NATIVE, "Q4_K_NATIVE", 256, 148, true},
};

}  // namespace

const TypeInfo* type_info(GgmlType type) {
    for (const TypeInfo& t : kTypes)
        if (t.type == type) return &t;
    return nullptr;
}

const TypeInfo* type_info(std::uint32_t type) {
    return type_info(static_cast<GgmlType>(type));
}

const char* type_name(GgmlType type) {
    const TypeInfo* t = type_info(type);
    return t ? t->name.data() : "UNKNOWN";
}

std::uint64_t row_bytes(GgmlType type, std::uint64_t elems) {
    const TypeInfo* t = type_info(type);
    if (!t) throw std::invalid_argument("row_bytes: unknown GGML type");
    if (elems % t->block_elems != 0)
        throw std::invalid_argument(std::string("row_bytes: element count is not a multiple "
                                                "of the block size for ") +
                                    std::string(t->name));
    return elems / t->block_elems * t->block_bytes;
}

}  // namespace rocminfer::ops
