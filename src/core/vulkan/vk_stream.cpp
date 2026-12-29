#include "core/vulkan/vk_stream.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "core/vulkan/vk_device.h"

namespace rocminfer::vk {
namespace {

[[noreturn]] void die(const std::string& msg) { throw std::runtime_error("Vulkan stream: " + msg); }

void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) die(std::string(what) + " failed (VkResult " + std::to_string(int(r)) + ")");
}

} // namespace

CommandStream::CommandStream(Device& dev, VkPipelineLayout layout) : dev_(dev), layout_(layout) {
    const char* env = std::getenv("ROCMINFER_VK_BATCH");
    batch_enabled_ =
        !(env && *env && (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0));
    auto& f = dev.f();
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    // Reset the buffer instead of destroying: one long-lived command buffer.
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = dev.info().compute_families.front().family;
    check(f.CreateCommandPool(dev.device(), &pci, nullptr, &pool_), "vkCreateCommandPool");

    VkCommandBufferAllocateInfo cai{};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = pool_;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    check(f.AllocateCommandBuffers(dev.device(), &cai, &cmd_), "vkAllocateCommandBuffers");

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    check(f.CreateFence(dev.device(), &fci, nullptr, &fence_), "vkCreateFence");
}

CommandStream::~CommandStream() {
    if (recording_) {
        try { flush(); } catch (...) {}
    }
    auto& f = dev_.f();
    if (fence_) f.DestroyFence(dev_.device(), fence_, nullptr);
    if (pool_) f.DestroyCommandPool(dev_.device(), pool_, nullptr);
}

void CommandStream::begin() {
    if (recording_) die("begin while already recording");
    auto& f = dev_.f();
    check(f.ResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo bgi{};
    bgi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bgi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(f.BeginCommandBuffer(cmd_, &bgi), "vkBeginCommandBuffer");
    recording_ = true;
    batched_ = false;
    batch_has_dispatch_ = false;
}

void CommandStream::begin_batch() {
    if (recording_ || !batch_enabled_) return;
    begin();
    batched_ = true;
}

void CommandStream::flush() {
    if (!recording_) return;
    end_submit_wait();
}

void CommandStream::copy_now(const MemView& dst, const MemView& src) {
    flush(); // a bulk transfer never interleaves with a recorded batch
    begin();
    VkBufferCopy region{};
    region.srcOffset = src.offset;
    region.dstOffset = dst.offset;
    region.size = dst.bytes;
    dev_.f().CmdCopyBuffer(cmd_, src.buffer, dst.buffer, 1, &region);
    end_submit_wait();
}

void CommandStream::dispatch(VkPipeline pipeline, std::uint32_t gx, std::uint32_t gy,
                             std::uint32_t gz, const void* push, std::uint32_t push_bytes,
                             const Binding* bindings, std::uint32_t binding_count) {
    if (!recording_) die("dispatch outside begin/end");
    // Inside a batch there is no submit/wait between ops, so fence the
    // previous dispatch's writes before this one reads them.
    if (batched_ && batch_has_dispatch_) barrier();
    auto& f = dev_.f();
    f.CmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    if (push_bytes) f.CmdPushConstants(cmd_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes,
                                       push);
    // Push descriptors: one set of up to 8 storage buffers, no host-side
    // descriptor allocation at dispatch time.
    VkWriteDescriptorSet writes[8]{};
    VkDescriptorBufferInfo infos[8]{};
    const std::uint32_t n = binding_count > 8 ? 8 : binding_count;
    for (std::uint32_t i = 0; i < n; ++i) {
        infos[i].buffer = bindings[i].view.buffer;
        infos[i].offset = bindings[i].view.offset;
        infos[i].range = bindings[i].view.bytes ? bindings[i].view.bytes : VK_WHOLE_SIZE;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = VK_NULL_HANDLE; // push descriptor set
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    f.CmdPushDescriptorSetKHR(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, n, writes);
    f.CmdDispatch(cmd_, gx, gy, gz);
    if (batched_) batch_has_dispatch_ = true;
}

void CommandStream::barrier() {
    if (!recording_) return;
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    dev_.f().CmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0,
                                nullptr);
}

void CommandStream::fill(const MemView& view, std::uint32_t value) {
    if (!recording_) die("fill outside begin/end");
    // vkCmdFillBuffer requires 4-byte-aligned offset/size; the allocator
    // guarantees 256-byte offsets, and callers round sizes up.
    dev_.f().CmdFillBuffer(cmd_, view.buffer, view.offset,
                           (view.bytes + 3u) & ~VkDeviceSize(3u), value);
}

void CommandStream::end_submit_wait() {
    if (!recording_) die("end outside begin/end");
    auto& f = dev_.f();
    check(f.EndCommandBuffer(cmd_), "vkEndCommandBuffer");
    recording_ = false;
    batched_ = false;
    batch_has_dispatch_ = false;

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_;
    check(f.QueueSubmit(dev_.queue(), 1, &si, fence_), "vkQueueSubmit");
    check(f.WaitForFences(dev_.device(), 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    check(f.ResetFences(dev_.device(), 1, &fence_), "vkResetFences");
}

} // namespace rocminfer::vk
