#include "core/vulkan/vk_loader.h"

#include <stdexcept>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace rocminfer::vk {
namespace {

#if defined(_WIN32)
using LibHandle = HMODULE;
LibHandle open_lib(const char* name) { return LoadLibraryA(name); }
void close_lib(LibHandle h) { if (h) FreeLibrary(h); }
void* get_sym(LibHandle h, const char* name) {
    return reinterpret_cast<void*>(GetProcAddress(h, name));
}
#else
using LibHandle = void*;
LibHandle open_lib(const char* name) { return dlopen(name, RTLD_NOW | RTLD_LOCAL); }
void close_lib(LibHandle h) { if (h) dlclose(h); }
void* get_sym(LibHandle h, const char* name) { return dlsym(h, name); }
#endif

LibHandle g_lib = nullptr;

} // namespace

bool load_loader(Funcs& f, std::string& err) {
    if (g_lib) return true; // already loaded

    // Windows: the Intel/AMD/NVIDIA drivers install vulkan-1.dll into
    // System32. Linux: the Mesa/ICD loader lives in the usual lib dirs.
    const char* candidates[] = {
#if defined(_WIN32)
        "vulkan-1.dll",
#else
        "libvulkan.so.1",
        "libvulkan.so",
#endif
    };
    for (const char* name : candidates) {
        g_lib = open_lib(name);
        if (g_lib) break;
    }
    if (!g_lib) {
        err = "Vulkan loader not found (install a GPU driver; expected "
#if defined(_WIN32)
              "vulkan-1.dll"
#else
              "libvulkan.so.1"
#endif
              ")";
        return false;
    }
    auto sym = [&](const char* name) -> void* { return get_sym(g_lib, name); };
    f.GetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(sym("vkGetInstanceProcAddr"));
    if (!f.GetInstanceProcAddr) {
        err = "vulkan loader missing vkGetInstanceProcAddr";
        close_lib(g_lib);
        g_lib = nullptr;
        return false;
    }
#define LOAD_I(name) f.name = reinterpret_cast<PFN_vk##name>(f.GetInstanceProcAddr(VK_NULL_HANDLE, "vk" #name))
    LOAD_I(CreateInstance);
    LOAD_I(EnumerateInstanceVersion);
    LOAD_I(EnumerateInstanceExtensionProperties);
    LOAD_I(EnumeratePhysicalDevices);
    LOAD_I(GetPhysicalDeviceProperties);
    LOAD_I(GetPhysicalDeviceProperties2);
    LOAD_I(GetPhysicalDeviceMemoryProperties);
    LOAD_I(GetPhysicalDeviceQueueFamilyProperties);
    LOAD_I(GetPhysicalDeviceFeatures);
    LOAD_I(EnumerateDeviceExtensionProperties);
    LOAD_I(CreateDevice);
    LOAD_I(DestroyInstance);
    // Optional core-1.1 entry point: tolerated when absent (a 1.1 ICD must
    // expose it, but we would rather probe nothing than fail to start).
    f.GetPhysicalDeviceFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        f.GetInstanceProcAddr(VK_NULL_HANDLE, "vkGetPhysicalDeviceFeatures2"));
#undef LOAD_I
    return true;
}

void load_device_funcs(Funcs& f, VkDevice device) {
    // vkGetDeviceProcAddr itself comes from the instance chain.
    f.GetDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
        f.GetInstanceProcAddr(VK_NULL_HANDLE, "vkGetDeviceProcAddr"));
    // Prefer the device chain: direct dispatch, no trampoline.
#define LOAD_D(name) \
    f.name = reinterpret_cast<PFN_vk##name>(f.GetDeviceProcAddr(device, "vk" #name)); \
    if (!f.name) f.name = reinterpret_cast<PFN_vk##name>(f.GetInstanceProcAddr(VK_NULL_HANDLE, "vk" #name))
    LOAD_D(DestroyDevice);
    LOAD_D(GetDeviceQueue);
    LOAD_D(CreateBuffer);
    LOAD_D(DestroyBuffer);
    LOAD_D(GetBufferMemoryRequirements);
    LOAD_D(AllocateMemory);
    LOAD_D(FreeMemory);
    LOAD_D(MapMemory);
    LOAD_D(UnmapMemory);
    LOAD_D(FlushMappedMemoryRanges);
    LOAD_D(InvalidateMappedMemoryRanges);
    LOAD_D(BindBufferMemory);
    LOAD_D(CreateFence);
    LOAD_D(DestroyFence);
    LOAD_D(ResetFences);
    LOAD_D(WaitForFences);
    LOAD_D(QueueSubmit);
    LOAD_D(QueueWaitIdle);
    LOAD_D(CreateCommandPool);
    LOAD_D(DestroyCommandPool);
    LOAD_D(ResetCommandPool);
    LOAD_D(AllocateCommandBuffers);
    LOAD_D(FreeCommandBuffers);
    LOAD_D(BeginCommandBuffer);
    LOAD_D(EndCommandBuffer);
    LOAD_D(ResetCommandBuffer);
    LOAD_D(CmdBindPipeline);
    LOAD_D(CmdPushConstants);
    LOAD_D(CmdDispatch);
    LOAD_D(CmdPipelineBarrier);
    LOAD_D(CmdFillBuffer);
    LOAD_D(CmdCopyBuffer);
    LOAD_D(CreateShaderModule);
    LOAD_D(DestroyShaderModule);
    LOAD_D(CreateDescriptorSetLayout);
    LOAD_D(DestroyDescriptorSetLayout);
    LOAD_D(CreatePipelineLayout);
    LOAD_D(DestroyPipelineLayout);
    LOAD_D(CreateComputePipelines);
    LOAD_D(DestroyPipeline);
    LOAD_D(CreatePipelineCache);
    LOAD_D(DestroyPipelineCache);
#undef LOAD_D
    // Push descriptors are an extension: only present in the device chain when
    // the physical device advertises VK_KHR_push_descriptor.
    f.CmdPushDescriptorSetKHR = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(
        f.GetDeviceProcAddr(device, "vkCmdPushDescriptorSetKHR"));
}

} // namespace rocminfer::vk
