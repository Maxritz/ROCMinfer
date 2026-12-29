#include "core/vulkan/vk_mem.h"

#include <algorithm>
#include <stdexcept>

#include "core/vulkan/vk_device.h"

namespace rocminfer::vk {
namespace {

constexpr VkDeviceSize kAlignment = 256;
constexpr VkDeviceSize kBlockBytes = 256ull << 20; // 256 MiB sub-allocation blocks

[[noreturn]] void die(const std::string& msg) { throw std::runtime_error("Vulkan allocator: " + msg); }

void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) die(std::string(what) + " failed (VkResult " + std::to_string(int(r)) + ")");
}

} // namespace

Allocator::Allocator(Device& dev) : dev_(dev) {}

Allocator::~Allocator() {
    for (Block& b : blocks_) destroy_block(b);
}

Allocator::Block& Allocator::new_block(VkDeviceSize bytes, int memory_type, bool device_local,
                                       const char* label) {
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = bytes;
    mai.memoryTypeIndex = std::uint32_t(memory_type);

    Block b;
    b.size = bytes;
    b.memory_type = memory_type;
    b.device_local = device_local;
    b.label = label ? label : "block";

    VkMemoryPropertyFlags props =
        dev_.info().mem.memoryTypes[std::uint32_t(memory_type)].propertyFlags;
    const bool host_visible = (props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    b.mapped_coherent = host_visible && (props & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;

    check(dev_.f().AllocateMemory(dev_.device(), &mai, nullptr, &b.mem), "vkAllocateMemory");

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(dev_.f().CreateBuffer(dev_.device(), &bci, nullptr, &b.buffer), "vkCreateBuffer");

    VkMemoryRequirements req{};
    dev_.f().GetBufferMemoryRequirements(dev_.device(), b.buffer, &req);
    if (req.size > bytes || (req.memoryTypeBits & (1u << std::uint32_t(memory_type))) == 0) {
        // Should not happen: storage buffers from freshly allocated dedicated
        // memory always satisfy their own requirements. Fail loudly if not.
        die("memory block does not satisfy buffer requirements");
    }
    check(dev_.f().BindBufferMemory(dev_.device(), b.buffer, b.mem, 0), "vkBindBufferMemory");

    if (host_visible) {
        void* mapped = nullptr;
        check(dev_.f().MapMemory(dev_.device(), b.mem, 0, VK_WHOLE_SIZE, 0, &mapped),
              "vkMapMemory");
        b.mapped = mapped;
    }
    blocks_.push_back(b);
    return blocks_.back();
}

void Allocator::destroy_block(Block& b) {
    auto& f = dev_.f();
    if (b.buffer) f.DestroyBuffer(dev_.device(), b.buffer, nullptr);
    if (b.mem) {
        if (b.mapped) f.UnmapMemory(dev_.device(), b.mem);
        f.FreeMemory(dev_.device(), b.mem, nullptr);
    }
    b = Block{};
}

MemView Allocator::allocate(VkDeviceSize bytes, bool prefer_local, const char* label) {
    if (bytes == 0) return MemView{};
    const VkDeviceSize aligned = ((bytes + kAlignment - 1) / kAlignment) * kAlignment;
    const auto& info = dev_.info();

    int local_type = info.uma_type >= 0 ? info.uma_type : info.local_type;
    int host_type = info.uma_type >= 0 ? info.uma_type : info.host_visible_type;
    if (local_type < 0) local_type = host_type;
    if (host_type < 0) die("no host-visible coherent memory type available");

    const bool want_local = prefer_local || info.uma_type >= 0;
    const int primary_type = want_local ? local_type : host_type;

    // First-fit search across existing blocks of the right memory type.
    for (Block& b : blocks_) {
        if (b.memory_type != primary_type) continue;
        FreeRange* best = nullptr;
        for (FreeRange& fr : b.free_list)
            if (fr.bytes >= aligned && (!best || fr.offset < best->offset)) best = &fr;
        if (!best) continue;
        const VkDeviceSize off = best->offset;
        best->offset += aligned;
        best->bytes -= aligned;
        if (best->bytes == 0) b.free_list.erase(std::remove_if(b.free_list.begin(), b.free_list.end(),
                                         [](const FreeRange& fr) { return fr.bytes == 0; }),
                                           b.free_list.end());
        live_bytes_ += aligned;
        peak_bytes_ = std::max(peak_bytes_, live_bytes_);
        MemView v;
        v.buffer = b.buffer;
        v.offset = off;
        v.bytes = bytes;
        v.mapped = b.mapped ? static_cast<char*>(b.mapped) + off : nullptr;
        v.memory_type = b.memory_type;
        v.device_local = b.device_local;
        return v;
    }

    // One allocation cannot exceed the driver's single-allocation cap
    // (probed maxMemoryAllocationSize; the weight pool on a discrete GPU
    // is the usual victim). Fail with the numbers, not a bare VkResult.
    const VkDeviceSize max_alloc = dev_.info().max_memory_allocation_size;
    if (max_alloc != 0 && aligned > max_alloc)
        die(std::string("single allocation of ") + std::to_string(aligned) +
            " B exceeds device maxMemoryAllocationSize " + std::to_string(max_alloc) +
            " B (label '" + (label ? label : "") +
            "'); lower the VRAM/weight budget or pick another device");

    // No fit: allocate a new block of the primary type sized max(kBlockBytes, aligned).
    Block& b = new_block(std::max(kBlockBytes, aligned), primary_type, want_local, label);
    live_bytes_ += aligned;
    peak_bytes_ = std::max(peak_bytes_, live_bytes_);
    MemView v;
    v.buffer = b.buffer;
    v.offset = 0;
    v.bytes = bytes;
    v.mapped = b.mapped ? static_cast<char*>(b.mapped) : nullptr;
    v.memory_type = b.memory_type;
    v.device_local = b.device_local;
    if (aligned < b.size) b.free_list.push_back({aligned, b.size - aligned});
    return v;
}

void Allocator::release(const MemView& view) {
    if (!view.valid()) return;
    for (Block& b : blocks_) {
        if (b.buffer != view.buffer) continue;
        const VkDeviceSize aligned = ((view.bytes + kAlignment - 1) / kAlignment) * kAlignment;
        const VkDeviceSize off = view.offset;
        // Insert into the free list and coalesce with the neighbours.
        VkDeviceSize begin = off;
        VkDeviceSize end = off + aligned;
        std::vector<FreeRange> merged;
        bool inserted = false;
        for (FreeRange& fr : b.free_list) {
            if (fr.offset + fr.bytes == begin) {
                begin = fr.offset;
                inserted = true;
            } else if (end == fr.offset) {
                end = fr.offset + fr.bytes;
                inserted = true;
            } else {
                merged.push_back(fr);
            }
        }
        merged.push_back({begin, end - begin});
        if (inserted) std::sort(merged.begin(), merged.end(),
                                [](const FreeRange& a, const FreeRange& c) { return a.offset < c.offset; });
        b.free_list = std::move(merged);
        live_bytes_ = live_bytes_ >= aligned ? live_bytes_ - aligned : 0;
        return;
    }
    die("release: MemView does not belong to any block");
}

} // namespace rocminfer::vk
