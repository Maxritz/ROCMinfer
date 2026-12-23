#pragma once
#include "engine/artifact/gguf.h"
#include "engine/core/device.h"
#include "engine/text/gguf_tokenizer.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rocminfer::engine::models::qwen35 {

struct TensorView {
    std::string name;
    bool ptq1 = false;
    std::uint32_t rows = 0;   // logical output rows (or 1 for vector)
    std::uint32_t width = 0;  // logical input width (fastest stored dimension)
    std::uint64_t numel = 0;
    std::uint64_t bytes = 0;
    std::uint64_t payload_offset = 0;
    const void* host = nullptr;
    const void* dev = nullptr;
};

struct LayerWeights {
    bool full_attention = false;
    int gdn_index = -1;      // 0..17 compact GDN layer index
    int attn_index = -1;     // 0..5 compact full-attention layer index
    TensorView input_norm;
    TensorView post_attention_norm;
    // GDN
    TensorView attn_qkv;     // PTQ [6144, 2048]
    TensorView attn_gate;    // PTQ [2048, 2048]
    TensorView ssm_out;      // PTQ [2048, 2048]
    TensorView ssm_alpha;    // F32 [16, 2048]
    TensorView ssm_beta;     // F32 [16, 2048]
    TensorView ssm_a;        // F32 [16]
    TensorView ssm_dt_bias;  // F32 [16]
    TensorView ssm_conv;     // F32 [6144, 4]
    TensorView ssm_norm;     // F32 [128]
    // full attention
    TensorView attn_q;       // PTQ [4096, 2048] (head-interleaved q/gate)
    TensorView attn_k;       // PTQ [512, 2048]
    TensorView attn_v;       // PTQ [512, 2048]
    TensorView attn_output;  // PTQ [2048, 2048]
    TensorView attn_q_norm;  // F32 [256]
    TensorView attn_k_norm;  // F32 [256]
    // dense FFN
    TensorView ffn_gate;     // PTQ [6144, 2048]
    TensorView ffn_up;       // PTQ [6144, 2048]
    TensorView ffn_down;     // PTQ [2048, 6144]
};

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

class GgufQwen35Model {
public:
    // Validates the folded Bonsai 2 2B GGUF and loads dense payload once into resident host RAM
    // and device VRAM. No tensor expansion or conversion is performed.
    GgufQwen35Model(const artifact::GgufFile& gguf, const Device& device, const Stream& stream);

    [[nodiscard]] const artifact::GgufFile& gguf() const noexcept { return gguf_; }
    [[nodiscard]] const text::GgufTokenizer& tokenizer() const noexcept { return *tokenizer_; }
    [[nodiscard]] const LayerWeights& layer(int index) const { return layers_.at(index); }
    [[nodiscard]] const TensorView& token_embedding() const noexcept { return token_embedding_; }
    [[nodiscard]] const TensorView& final_norm() const noexcept { return final_norm_; }
    [[nodiscard]] const std::vector<float>& signs_host() const noexcept { return signs_host_; }
    [[nodiscard]] const DeviceBuffer& signs_device() const noexcept { return signs_device_; }
    [[nodiscard]] const DeviceBuffer& device_payload() const noexcept { return device_payload_; }
    [[nodiscard]] const std::vector<std::uint8_t>& host_payload() const noexcept {
        return host_payload_;
    }
    [[nodiscard]] std::size_t host_payload_bytes() const noexcept { return host_payload_.size(); }
    [[nodiscard]] std::size_t device_payload_bytes() const noexcept {
        return device_payload_.bytes();
    }
    // Signs for folded input width 2048 occupy [0,2048); width 6144 occupy [2048,8192).
    [[nodiscard]] const float* signs_for_host(int width) const noexcept {
        return width == 2048 ? signs_host_.data() : signs_host_.data() + 2048;
    }
    [[nodiscard]] std::uint64_t signs_device_offset(int width) const noexcept {
        return width == 2048 ? 0 : 2048 * sizeof(float);
    }

private:
    artifact::GgufFile gguf_;
    std::vector<std::uint8_t> host_payload_;
    DeviceBuffer device_payload_;
    DeviceBuffer signs_device_;
    std::vector<float> signs_host_;
    std::unique_ptr<text::GgufTokenizer> tokenizer_;
    TensorView token_embedding_;
    TensorView final_norm_;
    std::vector<LayerWeights> layers_;
};

} // namespace rocminfer::engine::models::qwen35
