#include "families/registry.h"

namespace rocminfer::families {

FamilyKind family_kind(std::string_view architecture) noexcept {
    if (architecture == "qwen3moe") return FamilyKind::qwen3moe;
    if (architecture == "qwen35") return FamilyKind::qwen35;
    if (architecture == "qwen35moe") return FamilyKind::qwen35moe;
    if (architecture == "qwen4exp") return FamilyKind::qwen4exp;
    if (architecture == "gemma4") return FamilyKind::gemma4;
    if (architecture == "flint") return FamilyKind::flint;
    if (architecture == "inkling2_loop") return FamilyKind::inkling2;
    if (architecture == "deepseek41") return FamilyKind::deepseek41;
    if (architecture == "hy_v4_flash") return FamilyKind::hy4;
    if (architecture == "laguna") return FamilyKind::laguna;
    if (architecture == "k2-horizon") return FamilyKind::k2;
    if (architecture == "deepseek2") return FamilyKind::deepseek2;
    if (architecture == "deepseek4") return FamilyKind::deepseek4;
    if (architecture == "llama" || architecture == "qwen2" || architecture == "bitnet" ||
        architecture == "qwen3" || architecture == "phi3" || architecture == "mistral3" ||
        architecture == "muse-glimmer")
        return FamilyKind::dense;
    return FamilyKind::unknown;
}

} // namespace rocminfer::families
