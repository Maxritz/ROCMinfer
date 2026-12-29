#include "core/vulkan/vk_runtime.h"

#include <cstring>
#include <stdexcept>

#include "core/vulkan/vk_device.h"

namespace rocminfer::vk {
namespace {

constexpr std::size_t kStagingBytes = 32u << 20; // 32 MiB staging window

} // namespace

Runtime* Runtime::instance_ = nullptr;

Runtime& Runtime::init() {
    if (!instance_) instance_ = new Runtime();
    return *instance_;
}

void Runtime::shutdown() {
    delete instance_;
    instance_ = nullptr;
}

Runtime::Runtime() {
    dev_ = std::make_unique<Device>();
    alloc_ = std::make_unique<Allocator>(*dev_);
    pipelines_ = std::make_unique<Pipelines>(*dev_);
    stream_ = std::make_unique<CommandStream>(*dev_, pipelines_->layout());

    const auto& info = dev_->info();
    facts_.device_name = info.name;
    facts_.vendor_id = info.vendor_id;
    facts_.device_id = info.device_id;
    facts_.api_version = info.api_version;
    facts_.driver_version = info.driver_version;
    facts_.subgroup_size = info.subgroup_size;
    facts_.unified_memory = info.uma_type >= 0;
    facts_.local_heap_bytes = info.local_heap_bytes;
    facts_.allocator_mode = facts_.unified_memory
                                ? "uma (device-local host-visible)"
                                : "discrete (device-local + staged transfers)";

    // Persistent staging window for transfers on non-UMA devices.
    staging_ = Buffer(alloc_.get(), alloc_->allocate(kStagingBytes, false, "vk_staging"));
}

Buffer::Buffer(Allocator* alloc, MemView view) : alloc_(alloc), view_(view) {}

Buffer::~Buffer() {
    if (alloc_ && view_.valid()) alloc_->release(view_);
}

Buffer::Buffer(Buffer&& other) noexcept : alloc_(other.alloc_), view_(other.view_) {
    other.view_ = MemView{};
}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        if (alloc_ && view_.valid()) alloc_->release(view_);
        alloc_ = other.alloc_;
        view_ = other.view_;
        other.view_ = MemView{};
    }
    return *this;
}

void Buffer::zero(const std::string& why) {
    (void)why;
    if (!valid()) return;
    if (mapped()) {
        std::memset(mapped(), 0, bytes());
        return;
    }
    Runtime* rt = Runtime::try_get();
    if (!rt) throw std::runtime_error("Vulkan: zero before runtime init");
    rt->stream().begin();
    rt->stream().fill(view_, 0);
    rt->stream().end_submit_wait();
}

void Runtime::upload(const Buffer& dst, const void* host, std::size_t bytes,
                     std::size_t view_offset) {
    if (bytes == 0) return;
    if (view_offset + bytes > dst.bytes())
        throw std::runtime_error("Vulkan: upload out of bounds");
    void* m = dst.mapped();
    if (m) {
        std::memcpy(static_cast<char*>(m) + view_offset, host, bytes);
        return;
    }
    // Discrete path: bounce through the persistent staging window in chunks.
    const auto* src = static_cast<const std::uint8_t*>(host);
    std::size_t done = 0;
    while (done < bytes) {
        const std::size_t chunk = std::min(bytes - done, kStagingBytes);
        std::memcpy(staging_.mapped(), src + done, chunk);
        MemView s = staging_.view();
        MemView d = dst.view();
        s.bytes = VkDeviceSize(chunk);
        d.offset = dst.offset() + view_offset + done;
        d.bytes = VkDeviceSize(chunk);
        stream().copy_now(d, s);
        done += chunk;
    }
}

void Runtime::download(const Buffer& src, void* host, std::size_t bytes,
                       std::size_t view_offset) {
    if (bytes == 0) return;
    if (view_offset + bytes > src.bytes())
        throw std::runtime_error("Vulkan: download out of bounds");
    void* m = src.mapped();
    if (m) {
        std::memcpy(host, static_cast<char*>(m) + view_offset, bytes);
        return;
    }
    auto* dst = static_cast<std::uint8_t*>(host);
    std::size_t done = 0;
    while (done < bytes) {
        const std::size_t chunk = std::min(bytes - done, kStagingBytes);
        MemView s = src.view();
        MemView d = staging_.view();
        s.offset = src.offset() + view_offset + done;
        s.bytes = VkDeviceSize(chunk);
        d.bytes = VkDeviceSize(chunk);
        stream().copy_now(d, s);
        std::memcpy(dst + done, staging_.mapped(), chunk);
        done += chunk;
    }
}

} // namespace rocminfer::vk
