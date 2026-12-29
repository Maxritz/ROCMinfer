#pragma once
// RocmInfer Vulkan compute backend — memory allocator.
//
// Sub-allocates tensors out of a small number of large VkDeviceMemory blocks,
// each bound to one storage/transfer VkBuffer spanning the whole block. A
// tensor is a (buffer, byte offset, size) MemView; shaders receive the base
// byte offset through push constants and address bytes relative to it.
//
// On unified-memory devices (Intel Arc iGPU) a DEVICE_LOCAL|HOST_VISIBLE|
// HOST_COHERENT type exists: tensors are persistently mapped, so host-side
// staging is a plain memcpy and "uploads" are free.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rocminfer::vk {

class Device;

// A tensor allocation. `mapped` is non-null when the backing memory is
// host-visible + coherent, in which case host code may read/write it directly
// (mapped + offset is the tensor's first byte).
struct MemView {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize bytes = 0;
    void* mapped = nullptr;
    int memory_type = -1;
    bool device_local = false;
    [[nodiscard]] bool valid() const noexcept { return bytes != 0; }
};

class Allocator {
public:
    explicit Allocator(Device& dev);
    ~Allocator();

    Allocator(const Allocator&) = delete;
    Allocator& operator=(const Allocator&) = delete;

    // Round-up sizes are 256 B aligned (covers minStorageBufferOffsetAlignment
    // and vkCmdFillBuffer 4 B granularity on every desktop driver).
    [[nodiscard]] MemView allocate(VkDeviceSize bytes, bool prefer_local, const char* label);
    void release(const MemView& view);

    [[nodiscard]] std::uint64_t live_bytes() const noexcept { return live_bytes_; }
    [[nodiscard]] std::uint64_t peak_bytes() const noexcept { return peak_bytes_; }

private:
    struct FreeRange {
        VkDeviceSize offset;
        VkDeviceSize bytes;
    };
    struct Block {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkBuffer buffer = VK_NULL_HANDLE;
        void* mapped = nullptr;
        VkDeviceSize size = 0;
        VkDeviceSize used = 0;
        int memory_type = -1;
        bool device_local = false;
        bool mapped_coherent = false;
        std::vector<FreeRange> free_list;
        std::string label;
    };

    Block& new_block(VkDeviceSize bytes, int memory_type, bool device_local, const char* label);
    void destroy_block(Block& b);

    Device& dev_;
    std::vector<Block> blocks_;
    std::uint64_t live_bytes_ = 0;
    std::uint64_t peak_bytes_ = 0;
};

} // namespace rocminfer::vk
