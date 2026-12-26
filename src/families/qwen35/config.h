#pragma once
#include <cstdint>

namespace rocminfer::families::qwen35 {

struct ModelConfig {
    static constexpr int kLayers = 24;
    static constexpr int kHidden = 2048;
    static constexpr int kIntermediate = 6144;
    static constexpr int kVocab = 248320;
    static constexpr int kHeads = 8;
    static constexpr int kKvHeads = 2;
    static constexpr int kHeadDim = 256;
    static constexpr int kGdnHeads = 16;
    static constexpr int kGdnKeyHeads = 16;
    static constexpr int kGdnHeadDim = 128;
    static constexpr int kConvTaps = 4;
    static constexpr int kGdnChannels = 6144;
    static constexpr int kRopeDim = 64;
    static constexpr float kRmsEps = 1.0e-6f;
    static constexpr float kRopeTheta = 10000000.0f;
    static constexpr int kHadamardBlock = 512;
    static constexpr int kSignWidths[2] = {2048, 6144};
    static constexpr int kFullAttentionInterval = 4;
    static constexpr std::uint64_t kFileBytes = 429183456ULL;
    static constexpr std::uint64_t kDataOffset = 10999008ULL;
    static constexpr std::uint64_t kPayloadBytes = 418184448ULL;
    static constexpr std::uint64_t kPtqBytes = 411271168ULL;
    static constexpr std::uint64_t kF32Bytes = 6913280ULL;
    static constexpr const char* kSignsName = "rotation_signs";
};

} // namespace rocminfer::families::qwen35
