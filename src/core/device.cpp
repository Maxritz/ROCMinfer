#include "core/device.h"

#include <sstream>

namespace rocminfer {

void hip_check(hipError_t error, const char* what, const char* file, int line) {
    if (error == hipSuccess) return;
    std::ostringstream os;
    os << "HIP error " << static_cast<int>(error) << " (" << hipGetErrorString(error)
       << ") at " << file << ":" << line << " in " << what;
    throw HipError(os.str());
}

Device::Device() {
    int count = 0;
    ROCMINFER_HIP_CHECK(hipGetDeviceCount(&count));
    if (count <= 0) throw HipError("no HIP device found");
    ROCMINFER_HIP_CHECK(hipSetDevice(id_));
    hipDeviceProp_t props{};
    ROCMINFER_HIP_CHECK(hipGetDeviceProperties(&props, id_));
    facts_.name = props.name;
    facts_.gfx = props.gcnArchName;
    facts_.compute_units = props.multiProcessorCount;
    facts_.vram_bytes = props.totalGlobalMem;
}

Device::~Device() = default;

Stream Device::create_stream() const { return Stream(*this); }

Stream::Stream(const Device&) { ROCMINFER_HIP_CHECK(hipStreamCreate(&stream_)); }

Stream::~Stream() {
    if (stream_) (void)hipStreamDestroy(stream_);
}

Stream::Stream(Stream&& other) noexcept : stream_(other.stream_) { other.stream_ = nullptr; }

Stream& Stream::operator=(Stream&& other) noexcept {
    if (this != &other) {
        if (stream_) (void)hipStreamDestroy(stream_);
        stream_ = other.stream_;
        other.stream_ = nullptr;
    }
    return *this;
}

void Stream::synchronize() const { ROCMINFER_HIP_CHECK(hipStreamSynchronize(stream_)); }

DeviceBuffer DeviceBuffer::allocate(std::size_t bytes, const char* label) {
    (void)label;
    DeviceBuffer buffer;
    if (bytes) ROCMINFER_HIP_CHECK(hipMalloc(&buffer.ptr_, bytes));
    buffer.bytes_ = bytes;
    return buffer;
}

void DeviceBuffer::release() {
    if (ptr_) (void)hipFree(ptr_);
    ptr_ = nullptr;
    bytes_ = 0;
}

DeviceBuffer::~DeviceBuffer() { release(); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(other.ptr_), bytes_(other.bytes_) {
    other.ptr_ = nullptr;
    other.bytes_ = 0;
}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        release();
        ptr_ = other.ptr_;
        bytes_ = other.bytes_;
        other.ptr_ = nullptr;
        other.bytes_ = 0;
    }
    return *this;
}

PinnedBuffer PinnedBuffer::allocate(std::size_t bytes) {
    PinnedBuffer buffer;
    if (bytes) ROCMINFER_HIP_CHECK(hipHostMalloc(&buffer.ptr_, bytes, hipHostMallocDefault));
    buffer.bytes_ = bytes;
    return buffer;
}

PinnedBuffer::~PinnedBuffer() {
    if (ptr_) (void)hipHostFree(ptr_);
}

PinnedBuffer::PinnedBuffer(PinnedBuffer&& other) noexcept : ptr_(other.ptr_), bytes_(other.bytes_) {
    other.ptr_ = nullptr;
    other.bytes_ = 0;
}

PinnedBuffer& PinnedBuffer::operator=(PinnedBuffer&& other) noexcept {
    if (this != &other) {
        if (ptr_) (void)hipHostFree(ptr_);
        ptr_ = other.ptr_;
        bytes_ = other.bytes_;
        other.ptr_ = nullptr;
        other.bytes_ = 0;
    }
    return *this;
}

}  // namespace rocminfer
