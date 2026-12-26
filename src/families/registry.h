#pragma once
#include <string_view>

namespace rocminfer::families {

enum class FamilyKind {
    qwen3moe,
    qwen35,
    qwen35moe,
    qwen4exp,
    gemma4,
    flint,
    inkling2,
    deepseek41,
    hy4,
    laguna,
    dense,
    k2,
    deepseek2,
    deepseek4,
    unknown,
};

[[nodiscard]] FamilyKind family_kind(std::string_view architecture) noexcept;

} // namespace rocminfer::families
