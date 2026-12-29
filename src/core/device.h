#pragma once
#include "core/hip_check.h"
#include "types.h"
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rocminfer {

namespace vk {
class Buffer;
} // namespace vk

// CPU backend mode: when ROCMINFER_CPU_BACKEND=1, all "device" allocations are
// host memory, streams are no-ops, and HIP calls are bypassed. The forward path
// uses the existing host (Zen3 AVX2) kernels for dequant + matmul. This enables
// running models on CPU-only machines without a ROCm-capable GPU.
[[nodiscard]] bool cpu_backend_enabled() noexcept;

// Vulkan compute backend mode: when ROCMINFER_VULKAN_BACKEND=1, "device"
// allocations live in Vulkan memory (host-visible + coherent on unified-memory
// devices such as Intel Arc iGPUs, so DeviceBuffer::data() is a directly
// addressable mapped pointer), streams/events are no-ops (every dispatch is
// submitted and waited synchronously), and the dense forward path dispatches
// SPIR-V compute kernels. Takes precedence over the CPU backend when both
// environment variables are set.
[[nodiscard]] bool vulkan_backend_enabled() noexcept;

struct DeviceFacts {
    int device = 0;
    std::string name;
    std::string gfx;
    int hip_runtime_version = 0;
    int hip_driver_version = 0;
    int compute_units = 0; // hip multiProcessorCount (40 CUs reported as 20 WGP? HIP returns 20)
    int warp_size = 32;
    std::uint64_t vram_total = 0;
    std::uint64_t vram_free = 0;
    int l2_bytes = 0;
    int shared_block_bytes = 0;
    int max_threads_block = 0;
    int regs_block = 0;
    bool can_map_host = false;
    bool cooperative_launch = false;
    long long clock_khz = 0;
    long long mem_clock_khz = 0;
    int bus_width_bits = 0;
    std::string hsa_override;
};

class Stream;
class Event;

class Device {
public:
    explicit Device(int device_id = 0);
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    [[nodiscard]] int id() const noexcept { return id_; }
    [[nodiscard]] const DeviceFacts& facts() const noexcept { return facts_; }
    [[nodiscard]] hipStream_t raw_stream() const ;

    // Allocates a non-blocking stream owned by the caller through Stream.
    [[nodiscard]] std::unique_ptr<Stream> create_stream() const;

private:
    int id_ = 0;
    DeviceFacts facts_{};
};

class Stream {
public:
    explicit Stream(const Device& device);
    ~Stream();
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    [[nodiscard]] hipStream_t handle() const noexcept { return stream_; }
    void synchronize() const;
    void wait_event(const Event& event) const;
private:
    hipStream_t stream_ = nullptr;
    friend class Event;
};

class Event {
public:
    Event();
    explicit Event(const Device& device);
    ~Event();
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    Event(Event&& other) noexcept;
    Event& operator=(Event&& other) noexcept;
    void record(const Stream& stream) const;
    void record(hipStream_t stream) const;
    void synchronize() const;
    [[nodiscard]] bool ready() const;
    [[nodiscard]] float elapsed_ms(const Event& start) const;
private:
    friend class Stream;
    hipEvent_t event_ = nullptr;
};

// Device allocation that is always explicitly initialized before use. Fresh HIP allocations
// are not guaranteed zeroed (G0 probe: reused pages retain old bytes).
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer();
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    static DeviceBuffer allocate(std::size_t bytes, const char* label);
    // Vulkan discrete GPUs (RX 9070 XT class): device-local allocation that
    // is NOT host-mapped (data() may be nullptr). Used for the weight pool,
    // which is uploaded once through staging and only ever read by shaders.
    // On UMA Vulkan devices and in CPU/HIP modes this is allocate().
    static DeviceBuffer allocate_local(std::size_t bytes, const char* label);
    void release();
    void zero(const Stream& stream) const;
    [[nodiscard]] void* data() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] const std::string& label() const noexcept { return label_; }
    template <class T> [[nodiscard]] T* as() const noexcept { return static_cast<T*>(ptr_); }
    // Vulkan backend: the backing Vulkan buffer when this allocation is
    // Vulkan-resident (always in Vulkan mode), nullptr otherwise. Ordinary
    // allocations are host-mapped (UMA or discrete BAR) so data() is a
    // usable host pointer; allocate_local() on a discrete GPU is the one
    // exception (data() == nullptr, shaders only).
    [[nodiscard]] const vk::Buffer* vk_buffer() const noexcept { return vk_buf_.get(); }
    [[nodiscard]] bool is_vulkan() const noexcept { return vk_buf_ != nullptr; }
private:
    void* ptr_ = nullptr;
    std::size_t bytes_ = 0;
    std::string label_;
    std::shared_ptr<vk::Buffer> vk_buf_;
};

// Pinned host buffer for bounded H2D staging / output ring probes.
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    ~PinnedBuffer();
    PinnedBuffer(PinnedBuffer&& other) noexcept;
    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept;
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    static PinnedBuffer allocate(std::size_t bytes, unsigned flags = 0);
    void release();
    [[nodiscard]] void* data() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] void* device_pointer() const noexcept { return device_ptr_; }
private:
    void* ptr_ = nullptr;
    void* device_ptr_ = nullptr;
    std::size_t bytes_ = 0;
    bool mapped_ = false;
};

void memcpy_h2d(void* dst, const void* src, std::size_t bytes, hipStream_t stream, bool async);
void memcpy_d2h(void* dst, const void* src, std::size_t bytes, hipStream_t stream, bool async);
void memcpy_d2d(void* dst, const void* src, std::size_t bytes, hipStream_t stream, bool async);

struct DeviceAllocationStats {
    std::uint64_t calls = 0;
    std::uint64_t bytes_allocated = 0;
    std::uint64_t live_allocations = 0;
    std::uint64_t live_bytes = 0;
};
[[nodiscard]] DeviceAllocationStats device_allocation_stats() noexcept;

// Simple device workspace bump allocator with explicit scope semantics for one routed | chunk
// or a whole weight arena. No hidden allocations during a step.
class DeviceArena {
public:
    DeviceArena() = default;
    DeviceArena(DeviceArena&&) noexcept;
    DeviceArena& operator=(DeviceArena&&) noexcept;
    explicit DeviceArena(std::size_t bytes, const char* label);
    [[nodiscard]] void* alloc(std::size_t bytes, std::size_t alignment = 256);
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t used() const noexcept { return cursor_; }
    [[nodiscard]] void* base() const noexcept { return buffer_.data(); }
    void reset() noexcept { cursor_ = 0; }
private:
    DeviceBuffer buffer_;
    std::size_t capacity_ = 0;
    std::size_t cursor_ = 0;
};

} // namespace rocminfer
