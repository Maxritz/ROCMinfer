#pragma once
// RocmInfer Vulkan compute backend — command recording and submission.
//
// One reusable primary command buffer: begin() → dispatch()/barrier()/fill()
// → end_submit_wait(). Fully synchronous per chunk (v1): the queue is idle
// between chunks, which makes direct host writes to persistently mapped
// tensors safe from the orchestration side.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <cstdint>

#include "core/vulkan/vk_mem.h"

namespace rocminfer::vk {

class Device;

// One SSBO binding for a dispatch. Range may be VK_WHOLE_SIZE.
struct Binding {
    MemView view;
};

class CommandStream {
public:
    CommandStream(Device& dev, VkPipelineLayout layout);
    ~CommandStream();

    CommandStream(const CommandStream&) = delete;
    CommandStream& operator=(CommandStream&) = delete;

    void begin();
    // Records `copies` staging→device copies (discrete-GPU upload path) or a
    // device→staging download, then submits and waits. Used for one-off bulk
    // transfers between chunks; cheap because they happen once per tensor.
    void copy_now(const MemView& dst, const MemView& src);

    void dispatch(VkPipeline pipeline, std::uint32_t gx, std::uint32_t gy, std::uint32_t gz,
                  const void* push, std::uint32_t push_bytes,
                  const Binding* bindings, std::uint32_t binding_count);
    // Global compute→compute memory barrier (after any op whose consumers read
    // the previous op's writes).
    void barrier();
    void fill(const MemView& view, std::uint32_t value);
    void end_submit_wait();

private:
    Device& dev_;
    VkPipelineLayout layout_;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    bool recording_ = false;
};

} // namespace rocminfer::vk
