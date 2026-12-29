#pragma once
// RocmInfer Vulkan compute backend — instance / physical device / logical device.
//
// Device selection policy (for the intended Intel Arc target and friends):
//   1. ROCMINFER_VK_DEVICE=<index> picks the physical device explicitly.
//   2. Otherwise the device with the largest DEVICE_LOCAL heap wins, so a
//      discrete GPU beats an iGPU when both are present.
//   3. Devices without a compute-capable queue or without VK_KHR_push_descriptor
//      are skipped; a clear error listing the skips is reported when nothing
//      qualifies.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

#include "core/vulkan/vk_loader.h"

namespace rocminfer::vk {

struct QueueFamily {
    std::uint32_t family = 0;
    std::uint32_t queues = 0;
};

// Everything the runtime learns about the selected physical device. Consumed
// by DeviceFacts (core/device.h) for the startup log and by the ops layer for
// allocation strategy.
struct PhysicalDeviceInfo {
    VkPhysicalDevice handle = VK_NULL_HANDLE;
    std::string name;
    std::uint32_t vendor_id = 0;
    std::uint32_t device_id = 0;
    std::uint32_t driver_version = 0;
    std::uint32_t api_version = 0;
    std::uint32_t subgroup_size = 0;          // nominal subgroup size
    VkPhysicalDeviceMemoryProperties mem{};
    std::vector<QueueFamily> compute_families;
    bool push_descriptor = false;
    std::uint32_t max_compute_shared = 0;
    std::uint32_t max_workgroup_invocations = 0;
    // Index of a memory type with DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT
    // (unified memory — Intel iGPU, AMD APU). -1 when none.
    int uma_type = -1;
    // Index of a plain DEVICE_LOCAL type (discrete VRAM). -1 when none.
    int local_type = -1;
    // Index of a HOST_VISIBLE|HOST_COHERENT (not necessarily local) type.
    int host_visible_type = -1;
    std::uint64_t local_heap_bytes = 0;
};

// Creates instance + logical device + compute queue. Throws std::runtime_error
// with an actionable message when no usable Vulkan device is present.
class Device {
public:
    Device();
    ~Device();

    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    [[nodiscard]] VkDevice device() const noexcept { return device_; }
    [[nodiscard]] VkQueue queue() const noexcept { return queue_; }
    [[nodiscard]] const Funcs& f() const noexcept { return f_; }
    [[nodiscard]] const PhysicalDeviceInfo& info() const noexcept { return info_; }

private:
    Funcs f_{};
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    std::uint32_t queue_family_ = 0;
    PhysicalDeviceInfo info_{};
};

} // namespace rocminfer::vk
