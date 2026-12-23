#pragma once
#include <cstdint>
#include <string>

namespace rocminfer::engine {

enum class LinearPolicy : std::uint8_t {
    A16Only = 0,
    AllowA8 = 1,
};

enum class KvProfile : std::uint8_t {
    Default = 0, // BF16 K, FP16_RNE(BF16 input) V (upstream contract)
    Rot4    = 1, // rotated NVFP4 profile (explicit opt-in, quality-gated)
};

enum class TraceFormat : std::uint8_t { Jsonl, Csv };

struct TraceOptions {
    bool enabled = false;
    std::string path;
    TraceFormat format = TraceFormat::Jsonl;
};

} // namespace rocminfer::engine
