#pragma once
// RocmInfer Vulkan compute backend — command recording and submission.
//
// One reusable primary command buffer.
//   Legacy mode: begin() → dispatch() → end_submit_wait() per op (fully
//     synchronous, queue idle between ops).
//   Batch mode (default): begin_batch() records a whole forward chunk,
//     flush()/end_batch() submits+waits once. Dispatches inside a batch
//     get an automatic compute→compute barrier between them. Host code
//     that touches mapped buffers MUST flush() first (the GPU work is not
//     submitted yet, so interleaving host writes with recording would
//     race the recorded dispatches), then begin_batch() to resume.
// Batching is the decode fix for Windows: one vkQueueSubmit+wait per
// token instead of one per op (~10-30 submits/layer/token). Disable with
// ROCMINFER_VK_BATCH=0 to reproduce the per-op synchronous behaviour.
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
    // Starts a batched recording (no-op when already recording or when
    // batching is disabled via ROCMINFER_VK_BATCH=0). Pair with flush().
    void begin_batch();
    [[nodiscard]] bool recording() const noexcept { return recording_; }
    [[nodiscard]] bool in_batch() const noexcept { return recording_ && batched_; }
    [[nodiscard]] bool batch_enabled() const noexcept { return batch_enabled_; }
    // Submits and waits for everything recorded so far; no-op when idle.
    // This is the host-touch fence: after flush() the queue is idle and
    // mapped buffers may be read/written by host code.
    void flush();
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
    bool batched_ = false;
    bool batch_enabled_ = true;
    bool batch_has_dispatch_ = false;
};

// RAII batch scope: flushes on destruction (including exception unwind),
// so a throwing forward chunk never leaves the stream recording.
class BatchScope {
public:
    explicit BatchScope(CommandStream& cs) : cs_(cs) { cs_.begin_batch(); }
    ~BatchScope() {
        try { cs_.flush(); } catch (...) {}
    }
    BatchScope(const BatchScope&) = delete;
    BatchScope& operator=(const BatchScope&) = delete;

private:
    CommandStream& cs_;
};

} // namespace rocminfer::vk
