#pragma once
#include "artifact/gguf.h"
#include "core/device.h"
#include "families/qwen35/config.h"
#include "families/qwen35/layers.h"
#include "text/gguf_tokenizer.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rocminfer::families::qwen35 {

class GgufQwen35Model {
public:
    GgufQwen35Model(const rocminfer::artifact::GgufFile& gguf, const Device& device, const Stream& stream);

    [[nodiscard]] const rocminfer::artifact::GgufFile& gguf() const noexcept { return gguf_; }
    [[nodiscard]] const text::GgufTokenizer& tokenizer() const noexcept { return *tokenizer_; }
    [[nodiscard]] const LayerWeights& layer(int index) const { return layers_.at(index); }
    [[nodiscard]] const TensorView& token_embedding() const noexcept { return token_embedding_; }
    [[nodiscard]] const TensorView& final_norm() const noexcept { return final_norm_; }
    [[nodiscard]] const std::vector<float>& signs_host() const noexcept { return signs_host_; }
    [[nodiscard]] const DeviceBuffer& signs_device() const noexcept { return signs_device_; }
    [[nodiscard]] const DeviceBuffer& device_payload() const noexcept { return device_payload_; }
    [[nodiscard]] const std::vector<std::uint8_t>& host_payload() const noexcept { return host_payload_; }
    [[nodiscard]] std::size_t host_payload_bytes() const noexcept { return host_payload_.size(); }
    [[nodiscard]] std::size_t device_payload_bytes() const noexcept { return device_payload_.bytes(); }
    [[nodiscard]] const float* signs_for_host(int width) const noexcept {
        return width == 2048 ? signs_host_.data() : signs_host_.data() + 2048;
    }
    [[nodiscard]] std::uint64_t signs_device_offset(int width) const noexcept {
        return width == 2048 ? 0 : 2048 * sizeof(float);
    }

private:
    rocminfer::artifact::GgufFile gguf_;
    std::vector<std::uint8_t> host_payload_;
    DeviceBuffer device_payload_;
    DeviceBuffer signs_device_;
    std::vector<float> signs_host_;
    std::unique_ptr<text::GgufTokenizer> tokenizer_;
    TensorView token_embedding_;
    TensorView final_norm_;
    std::vector<LayerWeights> layers_;
};

} // namespace rocminfer::families::qwen35
