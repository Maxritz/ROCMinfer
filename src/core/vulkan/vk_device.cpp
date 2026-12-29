#include "core/vulkan/vk_device.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace rocminfer::vk {
namespace {

[[noreturn]] void die(const std::string& msg) { throw std::runtime_error("Vulkan: " + msg); }

void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) die(std::string(what) + " failed (VkResult " + std::to_string(int(r)) + ")");
}

bool type_has(VkMemoryPropertyFlags props, VkMemoryPropertyFlags want) {
    return (props & want) == want;
}

// Fills the per-type convenience indices (UMA / local / host-visible).
void classify_memory(const VkPhysicalDeviceMemoryProperties& mem, PhysicalDeviceInfo& info) {
    for (std::uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
        const auto p = mem.memoryTypes[i].propertyFlags;
        if (type_has(p, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
            info.uma_type < 0)
            info.uma_type = int(i);
        if (type_has(p, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && info.local_type < 0)
            info.local_type = int(i);
        if (type_has(p, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
            info.host_visible_type < 0)
            info.host_visible_type = int(i);
    }
    for (std::uint32_t h = 0; h < mem.memoryHeapCount; ++h) {
        const auto& heap = mem.memoryHeaps[h];
        if (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            info.local_heap_bytes += heap.size;
    }
}

} // namespace

Device::Device() {
    std::string err;
    if (!load_loader(f_, err)) die(err);

    std::uint32_t api = VK_API_VERSION_1_1;
    if (f_.EnumerateInstanceVersion)
        check(f_.EnumerateInstanceVersion(&api), "vkEnumerateInstanceVersion");

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "rocminfer";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName = "rocminfer-vulkan";
    app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    check(f_.CreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");

    auto ip = [this](const char* name) -> PFN_vkVoidFunction {
        return f_.GetInstanceProcAddr(instance_, name);
    };
#define LOAD_I(name) \
    f_.name = reinterpret_cast<PFN_vk##name>(ip("vk" #name)); \
    if (!f_.name) die("instance function vk" #name " missing")
    LOAD_I(EnumeratePhysicalDevices);
    LOAD_I(GetPhysicalDeviceProperties);
    LOAD_I(GetPhysicalDeviceMemoryProperties);
    LOAD_I(GetPhysicalDeviceQueueFamilyProperties);
    LOAD_I(GetPhysicalDeviceFeatures);
    LOAD_I(EnumerateDeviceExtensionProperties);
    LOAD_I(CreateDevice);
    LOAD_I(DestroyInstance);
#undef LOAD_I

    std::uint32_t count = 0;
    check(f_.EnumeratePhysicalDevices(instance_, &count, nullptr), "vkEnumeratePhysicalDevices");
    if (count == 0) die("no Vulkan physical devices found (is a GPU driver installed?)");
    std::vector<VkPhysicalDevice> pd(count);
    check(f_.EnumeratePhysicalDevices(instance_, &count, pd.data()), "vkEnumeratePhysicalDevices");

    // Score candidates; skip anything without a compute queue or push
    // descriptors. The intended targets are desktop iGPUs (Intel Arc) and
    // discrete GPUs.
    struct Candidate {
        VkPhysicalDevice handle;
        PhysicalDeviceInfo info;
        std::uint64_t score;
    };
    std::vector<Candidate> candidates;
    std::string skipped;
    for (VkPhysicalDevice p : pd) {
        PhysicalDeviceInfo info;
        info.handle = p;
        VkPhysicalDeviceProperties props{};
        f_.GetPhysicalDeviceProperties(p, &props);
        if (props.apiVersion < VK_API_VERSION_1_1) {
            skipped += props.deviceName + std::string(" (API < 1.1); ");
            continue;
        }
        info.name = props.deviceName;
        info.vendor_id = props.vendorID;
        info.device_id = props.deviceID;
        info.driver_version = props.driverVersion;
        info.api_version = props.apiVersion;
        // Subgroup size lives in VkPhysicalDeviceSubgroupProperties (1.1+).
        info.subgroup_size = 32u;
        if (f_.GetPhysicalDeviceProperties2) {
            VkPhysicalDeviceSubgroupProperties sub{};
            sub.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &sub;
            f_.GetPhysicalDeviceProperties2(p, &p2);
            if (sub.subgroupSize != 0) info.subgroup_size = sub.subgroupSize;
        }
        info.max_compute_shared = props.limits.maxComputeSharedMemorySize;
        info.max_workgroup_invocations = props.limits.maxComputeWorkGroupInvocations;
        f_.GetPhysicalDeviceMemoryProperties(p, &info.mem);
        classify_memory(info.mem, info);

        std::uint32_t qf = 0;
        f_.GetPhysicalDeviceQueueFamilyProperties(p, &qf, nullptr);
        std::vector<VkQueueFamilyProperties> qprops(qf);
        f_.GetPhysicalDeviceQueueFamilyProperties(p, &qf, qprops.data());
        for (std::uint32_t i = 0; i < qf; ++i)
            if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
                info.compute_families.push_back({i, qprops[i].queueCount});
        if (info.compute_families.empty()) {
            skipped += props.deviceName + std::string(" (no compute queue); ");
            continue;
        }

        std::uint32_t ec = 0;
        f_.EnumerateDeviceExtensionProperties(p, nullptr, &ec, nullptr);
        std::vector<VkExtensionProperties> ext(ec);
        if (ec) f_.EnumerateDeviceExtensionProperties(p, nullptr, &ec, ext.data());
        for (const auto& e : ext)
            if (std::strcmp(e.extensionName, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0)
                info.push_descriptor = true;
        if (!info.push_descriptor) {
            skipped += props.deviceName + std::string(" (no VK_KHR_push_descriptor); ");
            continue;
        }

        // Prefer the biggest device-local heap; an iGPU-only machine (Arc)
        // picks its single device anyway.
        candidates.push_back({p, info, info.local_heap_bytes});
    }
    if (candidates.empty())
        die("no usable Vulkan compute device" +
            (skipped.empty() ? std::string("") : " — skipped: " + skipped));

    std::size_t pick = 0;
    const char* env_idx = std::getenv("ROCMINFER_VK_DEVICE");
    if (env_idx && *env_idx) {
        const long idx = std::atol(env_idx);
        if (idx < 0 || std::size_t(idx) >= candidates.size())
            die("ROCMINFER_VK_DEVICE=" + std::string(env_idx) + " out of range (" +
                std::to_string(candidates.size()) + " usable device(s))");
        pick = std::size_t(idx);
    } else {
        for (std::size_t i = 1; i < candidates.size(); ++i)
            if (candidates[i].score > candidates[pick].score) pick = i;
    }

    physical_ = candidates[pick].handle;
    info_ = candidates[pick].info;
    queue_family_ = info_.compute_families.front().family;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    const char* dev_exts[] = {VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME};
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = dev_exts;
    check(f_.CreateDevice(physical_, &dci, nullptr, &device_), "vkCreateDevice");

    load_device_funcs(f_, device_);
    f_.GetDeviceQueue(device_, queue_family_, 0, &queue_);
}

Device::~Device() {
    if (device_ && f_.DestroyDevice) f_.DestroyDevice(device_, nullptr);
    if (instance_ && f_.DestroyInstance) f_.DestroyInstance(instance_, nullptr);
}

} // namespace rocminfer::vk
