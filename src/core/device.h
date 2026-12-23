#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

// RocmInfer core: device, streams, memory tiers, error handling.
// This layer owns physical primitives and raw transfers only; it has no model
// knowledge. Everything above it builds on these types.
namespace rocminfer {

struct HipError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void hip_check(hipError_t error, const char* what, const char* file, int line);
#define ROCMINFER_HIP_CHECK(expr) \
    ::rocminfer::hip_check((expr), #expr, __FILE__, __LINE__)

struct DeviceFacts {
    std::string name;
    std::string gfx;
    int compute_units = 0;
    std::uint64_t vram_bytes = 0;
};

class Stream;

// The process's single GPU. Construction selects the device; all work is
// submitted to explicit streams.
class Device {
public:
    Device();
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    [[nodiscard]] const DeviceFacts& facts() const noexcept { return facts_; }
    [[nodiscard]] Stream create_stream() const;

private:
    int id_ = 0;
    DeviceFacts facts_;
};

class Stream {
public:
    Stream() = default;
    explicit Stream(const Device& device);
    ~Stream();
    Stream(Stream&& other) noexcept;
    Stream& operator=(Stream&& other) noexcept;
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    [[nodiscard]] hipStream_t handle() const noexcept { return stream_; }
    void synchronize() const;

private:
    hipStream_t stream_ = nullptr;
};

// Device memory (VRAM). Movable, non-copyable, frees on destruction.
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer();
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    static DeviceBuffer allocate(std::size_t bytes, const char* label);
    void release();

    [[nodiscard]] void* data() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    template <class T>
    [[nodiscard]] T* as() const noexcept {
        return static_cast<T*>(ptr_);
    }

private:
    void* ptr_ = nullptr;
    std::size_t bytes_ = 0;
};

// Pinned (page-locked) host memory for H2D/D2H staging.
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    ~PinnedBuffer();
    PinnedBuffer(PinnedBuffer&& other) noexcept;
    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept;
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    static PinnedBuffer allocate(std::size_t bytes);

    [[nodiscard]] void* data() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

private:
    void* ptr_ = nullptr;
    std::size_t bytes_ = 0;
};

}  // namespace rocminfer
