#include "core/vulkan/vk_pipeline.h"

#include <stdexcept>

#include "core/vulkan/vk_device.h"
#include "core/vulkan/vk_spirv_blobs.h"

namespace rocminfer::vk {
namespace {

[[noreturn]] void die(const std::string& msg) { throw std::runtime_error("Vulkan pipeline: " + msg); }

void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) die(std::string(what) + " failed (VkResult " + std::to_string(int(r)) + ")");
}

} // namespace

Pipelines::Pipelines(Device& dev) : dev_(dev) {
    auto& f = dev.f();

    // Push-descriptor set layout: 8 storage buffer bindings, no host-side
    // descriptor allocation at dispatch time.
    VkDescriptorSetLayoutBinding bindings[kMaxBindings]{};
    for (std::uint32_t i = 0; i < kMaxBindings; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dlci{};
    dlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dlci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
    dlci.bindingCount = kMaxBindings;
    dlci.pBindings = bindings;
    VkDescriptorSetLayout set0 = VK_NULL_HANDLE;
    check(f.CreateDescriptorSetLayout(dev.device(), &dlci, nullptr, &set0),
          "vkCreateDescriptorSetLayout(push)");

    VkPushConstantRange pc{};
    pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc.offset = 0;
    pc.size = kPushBytes;
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &set0;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pc;
    check(f.CreatePipelineLayout(dev.device(), &plci, nullptr, &layout_), "vkCreatePipelineLayout");
    f.DestroyDescriptorSetLayout(dev.device(), set0, nullptr);

    VkPipelineCacheCreateInfo cci{};
    cci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    check(f.CreatePipelineCache(dev.device(), &cci, nullptr, &pipeline_cache_), "vkPipelineCacheCreate");
}

Pipelines::~Pipelines() {
    auto& f = dev_.f();
    for (auto& [name, pipe] : cache_)
        if (pipe) f.DestroyPipeline(dev_.device(), pipe, nullptr);
    if (pipeline_cache_) f.DestroyPipelineCache(dev_.device(), pipeline_cache_, nullptr);
    if (layout_) f.DestroyPipelineLayout(dev_.device(), layout_, nullptr);
}

VkPipeline Pipelines::get(const std::string& name) {
    auto it = cache_.find(name);
    if (it != cache_.end()) return it->second;

    for (std::size_t i = 0; i < kSpirvBlobCount; ++i) {
        if (name != kSpirvBlobs[i].name) continue;
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = kSpirvBlobs[i].word_count * sizeof(std::uint32_t);
        smci.pCode = kSpirvBlobs[i].words;
        VkShaderModule module = VK_NULL_HANDLE;
        check(dev_.f().CreateShaderModule(dev_.device(), &smci, nullptr, &module),
              "vkCreateShaderModule");

        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = module;
        stage.pName = "main";

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage = stage;
        cpci.layout = layout_;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkResult r = dev_.f().CreateComputePipelines(dev_.device(), pipeline_cache_, 1, &cpci, nullptr,
                                                     &pipe);
        dev_.f().DestroyShaderModule(dev_.device(), module, nullptr);
        check(r, "vkCreateComputePipelines");
        return cache_.emplace(name, pipe).first->second;
    }
    die("unknown SPIR-V blob '" + name + "'");
}

} // namespace rocminfer::vk
