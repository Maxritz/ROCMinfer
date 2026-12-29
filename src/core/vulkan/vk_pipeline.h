#pragma once
// RocmInfer Vulkan compute backend — SPIR-V blobs and compute pipelines.
//
// Shaders live as GLSL sources under src/core/vulkan/shaders/, are compiled
// to SPIR-V with glslangValidator by scripts/build_vulkan_shaders.* into
// src/core/vulkan/spirv/*.spv, and CMake embeds those blobs into the generated
// vk_spirv_blobs.h. Nothing is compiled at runtime, and no Vulkan SDK is
// needed to build RocmInfer itself — the .spv files are committed.
//
// All compute pipelines share one layout:
//   set 0: 8 storage buffer bindings (push descriptors, VK_KHR_push_descriptor)
//   push constants: 64 bytes, compute stage
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace rocminfer::vk {

class Device;

// Max storage buffer bindings in the shared descriptor set layout.
constexpr std::uint32_t kMaxBindings = 8;
// Push constant budget. All shaders declare this exact 64-byte block and read
// the fields they need out of it (remaining words are ignored).
constexpr std::uint32_t kPushBytes = 64;

struct SpirvBlob {
    const char* name;
    const std::uint32_t* words;
    std::size_t word_count;
};

// Generated (CMake → scripts/gen_spirv_header.py).
extern const SpirvBlob kSpirvBlobs[];
extern const std::size_t kSpirvBlobCount;

class Pipelines {
public:
    explicit Pipelines(Device& dev);
    ~Pipelines();

    Pipelines(const Pipelines&) = delete;
    Pipelines& operator=(const Pipelines&) = delete;

    // Lazily creates (and caches) the compute pipeline for a named SPIR-V
    // blob. Throws when the name is not among the embedded blobs.
    [[nodiscard]] VkPipeline get(const std::string& name);

    // Shared pipeline layout (push descriptors + push constants).
    [[nodiscard]] VkPipelineLayout layout() const noexcept { return layout_; }

private:
    Device& dev_;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
    std::unordered_map<std::string, VkPipeline> cache_;
};

} // namespace rocminfer::vk
