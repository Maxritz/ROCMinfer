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

// Cooperative-matrix policy (ROCMINFER_VK_COOP_MATRIX):
//   off/auto - never enable the extension for execution (see below);
//   on       - request it; the tiled-FMA fallback still runs the quantized
//              GEMMs today, so "on" only changes probing/logging until a
//              cooperative-matrix kernel ships for a usable shape.
// `auto` (the default) deliberately does NOT enable it on AMD discrete
// GPUs: the Windows AMD driver is the "may not work" case this port is
// built around, so the portable tiled-FMA GEMM/GEMV path is the shipping
// prefill/decode path on e.g. the RX 9070 XT regardless of what the driver
// advertises. A usable shape is still probed and reported so a future
// cooperative-matrix kernel (or ROCMINFER_VK_COOP_MATRIX=on) can use it
// when a driver proves it.
enum class CoopMatrixPolicy { Auto, Off, On };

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
    VkPhysicalDeviceType device_type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    std::uint32_t subgroup_size = 0;          // nominal subgroup size
    VkShaderStageFlags subgroup_stages = 0;   // stages with subgroups
    VkPhysicalDeviceMemoryProperties mem{};
    std::vector<QueueFamily> compute_families;
    bool push_descriptor = false;
    std::uint32_t max_compute_shared = 0;
    std::uint32_t max_workgroup_invocations = 0;
    std::uint32_t max_storage_buffer_range = 0; // SSBO range cap (0 = unknown)
    VkDeviceSize max_memory_allocation_size = 0;
    // Optional-feature probes (advertised, not necessarily enabled).
    bool ext_shader_float16_int8 = false;
    bool feat_shader_float16 = false;
    bool feat_shader_int8 = false;
    bool ext_integer_dot_product = false;
    bool feat_integer_dot_product = false;
    bool ext_cooperative_matrix = false;
    bool coop_matrix_usable_shape = false; // subgroup 16x16x16 F16/F16->F32
    CoopMatrixPolicy coop_matrix_policy = CoopMatrixPolicy::Auto;
    std::uint32_t api_requested = 0; // version asked for at instance/device creation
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
