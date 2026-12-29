#pragma once
// RocmInfer Vulkan compute backend — process-wide runtime (device, allocator,
// pipelines, command stream) and the tensor handle the ops layer works with.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <cstdint>
#include <memory>
#include <string>

#include "core/vulkan/vk_mem.h"
#include "core/vulkan/vk_pipeline.h"
#include "core/vulkan/vk_stream.h"

namespace rocminfer::vk {

class Device;

// Device summary consumed by core DeviceFacts and the startup log.
struct RuntimeFacts {
    std::string device_name;
    std::uint32_t vendor_id = 0;
    std::uint32_t device_id = 0;
    std::uint32_t api_version = 0;
    std::uint32_t driver_version = 0;
    std::uint32_t subgroup_size = 0;
    bool unified_memory = false;
    bool discrete = false; // VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    std::uint64_t local_heap_bytes = 0;
    std::string allocator_mode;
    std::uint32_t api_requested = 0;
    std::uint32_t max_storage_buffer_range = 0;
    std::uint64_t max_memory_allocation_size = 0;
    std::uint32_t max_workgroup_invocations = 0;
    std::uint32_t max_compute_shared = 0;
    bool feat_shader_float16 = false;
    bool feat_shader_int8 = false;
    bool feat_integer_dot_product = false;
    bool ext_cooperative_matrix = false;
    bool coop_matrix_usable_shape = false;
    int coop_matrix_policy = 0; // 0=auto, 1=off, 2=on (vk_device.h CoopMatrixPolicy)
};

// A reference-counted tensor allocation. Cheap to copy; released when the
// last handle drops. Buffers default to device-local memory (on UMA devices
// that is host-visible too, so host staging is a memcpy).
class Buffer {
public:
    Buffer() = default;
    Buffer(Allocator* alloc, MemView view);
    ~Buffer();
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    [[nodiscard]] bool valid() const noexcept { return view_.valid(); }
    [[nodiscard]] VkBuffer vk_buffer() const noexcept { return view_.buffer; }
    [[nodiscard]] VkDeviceSize offset() const noexcept { return view_.offset; }
    [[nodiscard]] std::size_t bytes() const noexcept { return std::size_t(view_.bytes); }
    [[nodiscard]] const MemView& view() const noexcept { return view_; }
    // Persistently mapped pointer when the backing memory is host-visible
    // coherent (UMA); nullptr on discrete GPUs (staged transfers instead).
    [[nodiscard]] void* mapped() const noexcept { return view_.mapped; }

    void zero(const std::string& why = {}); // memset or vkCmdFillBuffer + submit

private:
    Allocator* alloc_ = nullptr;
    MemView view_{};
};

// The singleton compute runtime. Initialize once per process; all backends
// share one device/queue.
class Runtime {
public:
    // Creates the runtime; throws with an actionable message when no usable
    // Vulkan device exists. Subsequent calls return the existing instance.
    static Runtime& init();
    // nullptr until init() has succeeded.
    static Runtime* try_get() noexcept { return instance_; }
    static void shutdown();

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    [[nodiscard]] Device& device() noexcept { return *dev_; }
    [[nodiscard]] Allocator& allocator() noexcept { return *alloc_; }
    [[nodiscard]] Pipelines& pipelines() noexcept { return *pipelines_; }
    [[nodiscard]] CommandStream& stream() noexcept { return *stream_; }
    [[nodiscard]] const RuntimeFacts& facts() const noexcept { return facts_; }

    // Uploads host bytes into a buffer. memcpy when mapped (UMA), staging
    // copy otherwise. `view_offset` is relative to the buffer start.
    void upload(const Buffer& dst, const void* host, std::size_t bytes,
                std::size_t view_offset = 0);
    // Downloads buffer bytes to host. memcpy when mapped, staging copy else.
    void download(const Buffer& src, void* host, std::size_t bytes, std::size_t view_offset = 0);

private:
    Runtime();
    // Intentionally leaked (never destroyed): Buffer handles hold a raw
    // Allocator* and may be destroyed after static teardown begins.
    static Runtime* instance_;

    std::unique_ptr<Device> dev_;
    std::unique_ptr<Allocator> alloc_;
    std::unique_ptr<Pipelines> pipelines_;
    std::unique_ptr<CommandStream> stream_;
    Buffer staging_;
    RuntimeFacts facts_{};
};

} // namespace rocminfer::vk
