#include "core/device.h"
#include "core/hip_check.h"
#include "core/vulkan/vk_runtime.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace rocminfer {
namespace {
std::atomic<std::uint64_t> g_alloc_calls{0};
std::atomic<std::uint64_t> g_alloc_bytes{0};
std::atomic<std::uint64_t> g_alloc_live{0};
std::atomic<std::uint64_t> g_alloc_live_bytes{0};

bool g_cpu_backend_initialized = false;
bool g_cpu_backend = false;
bool g_vulkan_backend_initialized = false;
bool g_vulkan_backend = false;

bool env_truthy(const char* name) {
    const char* env = std::getenv(name);
    return env && *env && env[0] != '0';
}

void init_backends() {
    if (g_cpu_backend_initialized) return;
    g_cpu_backend_initialized = true;
    g_vulkan_backend_initialized = true;
    g_vulkan_backend = env_truthy("ROCMINFER_VULKAN_BACKEND");
    // Vulkan takes precedence: its buffers are host-mapped like CPU mode, but
    // the forward path must not take the CPU-only branches.
    g_cpu_backend = !g_vulkan_backend && env_truthy("ROCMINFER_CPU_BACKEND");
}

// Everything is synchronous and host-addressable in both non-HIP backends.
bool sync_backend() noexcept {
    if (!g_cpu_backend_initialized) init_backends();
    return g_cpu_backend || g_vulkan_backend;
}
} // namespace

bool cpu_backend_enabled() noexcept {
    if (!g_cpu_backend_initialized) init_backends();
    return g_cpu_backend;
}

bool vulkan_backend_enabled() noexcept {
    if (!g_vulkan_backend_initialized) init_backends();
    return g_vulkan_backend;
}

DeviceAllocationStats device_allocation_stats() noexcept {
    DeviceAllocationStats s;
    s.calls = g_alloc_calls.load(std::memory_order_relaxed);
    s.bytes_allocated = g_alloc_bytes.load(std::memory_order_relaxed);
    s.live_allocations = g_alloc_live.load(std::memory_order_relaxed);
    s.live_bytes = g_alloc_live_bytes.load(std::memory_order_relaxed);
    return s;
}

Device::Device(int device_id) : id_(device_id) {
    if (vulkan_backend_enabled()) {
        // Vulkan backend: bring up the compute runtime (throws with an
        // actionable message when no usable device — e.g. no Vulkan driver —
        // is present) and mirror its facts into DeviceFacts. Requires a
        // host-visible coherent memory type (unified memory, as on Intel Arc
        // iGPUs): DeviceBuffer::data() must be host-addressable.
        vk::Runtime& rt = vk::Runtime::init();
        const vk::RuntimeFacts& vf = rt.facts();
        // Discrete GPUs (RX 9070 XT) are first-class: activations live in a
        // host-visible coherent type (BAR/ReBAR on discrete AMD), the weight
        // pool in device-local VRAM (DeviceBuffer::allocate_local). A device
        // with no host-visible coherent type at all cannot back the
        // host-addressable activation buffers this engine expects.
        (void)rt;
        facts_.device = 0;
        facts_.name = vf.device_name;
        facts_.gfx = "vulkan";
        facts_.hip_runtime_version = 0;
        facts_.hip_driver_version = int(vf.driver_version);
        facts_.compute_units = 0;
        facts_.warp_size = int(vf.subgroup_size ? vf.subgroup_size : 32u);
        // UMA heap is shared system RAM; some drivers report 0 for iGPUs, in
        // which case fall back to a conservative floor for budget planning.
        facts_.vram_total = vf.local_heap_bytes ? vf.local_heap_bytes : (8ull << 30);
        facts_.vram_free = facts_.vram_total;
        facts_.l2_bytes = 0;
        facts_.shared_block_bytes = int(vf.max_compute_shared);
        facts_.max_threads_block = int(vf.max_workgroup_invocations);
        facts_.regs_block = 0;
        facts_.can_map_host = true;
        facts_.cooperative_launch = false;
        facts_.clock_khz = 0;
        facts_.mem_clock_khz = 0;
        facts_.bus_width_bits = 0;
        facts_.hsa_override = "";
        return;
    }
    if (cpu_backend_enabled()) {
        // CPU backend: no GPU required. Populate facts for a "virtual" device
        // so the rest of the engine (budget planning, trace) can proceed.
        facts_.device = 0;
        facts_.name = "CPU (Zen3 AVX2)";
        facts_.gfx = "cpu";
        facts_.hip_runtime_version = 0;
        facts_.hip_driver_version = 0;
        facts_.compute_units = 0;
        facts_.warp_size = 64;
        // Use available system RAM as "VRAM" (capped at 48 GB for planning).
        std::size_t ram = 48ull * (1ull << 30);
        facts_.vram_total = ram;
        facts_.vram_free = ram;
        facts_.l2_bytes = 0;
        facts_.shared_block_bytes = 0;
        facts_.max_threads_block = 0;
        facts_.regs_block = 0;
        facts_.can_map_host = true;
        facts_.cooperative_launch = false;
        facts_.clock_khz = 0;
        facts_.mem_clock_khz = 0;
        facts_.bus_width_bits = 0;
        facts_.hsa_override = "";
        return;
    }
    int count = 0;
    ROCMINFER_HIP_CHECK(hipGetDeviceCount(&count));
    if (count <= 0) throw std::runtime_error("no ROCm-capable device detected");
    if (device_id < 0 || device_id >= count)
        throw std::runtime_error("requested HIP device is out of range");
    ROCMINFER_HIP_CHECK(hipSetDevice(device_id));
    hipDeviceProp_t p{};
    ROCMINFER_HIP_CHECK(hipGetDeviceProperties(&p, device_id));
    std::size_t free_b = 0, total_b = 0;
    ROCMINFER_HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    facts_.device = device_id;
    facts_.name = p.name;
    facts_.gfx = p.gcnArchName;
    if (facts_.gfx != "gfx1031")
        throw std::runtime_error("rdna2 target requires gfx1031, got '" + facts_.gfx + "'");
    ROCMINFER_HIP_CHECK(hipRuntimeGetVersion(&facts_.hip_runtime_version));
    ROCMINFER_HIP_CHECK(hipDriverGetVersion(&facts_.hip_driver_version));
    facts_.compute_units = p.multiProcessorCount;
    facts_.warp_size = p.warpSize;
    facts_.vram_total = total_b;
    facts_.vram_free = free_b;
    facts_.l2_bytes = p.l2CacheSize;
    facts_.shared_block_bytes = int(p.sharedMemPerBlock);
    facts_.max_threads_block = p.maxThreadsPerBlock;
    facts_.regs_block = p.regsPerBlock;
    facts_.can_map_host = p.canMapHostMemory != 0;
    facts_.cooperative_launch = p.cooperativeLaunch != 0;
    facts_.clock_khz = p.clockRate;
    facts_.mem_clock_khz = p.memoryClockRate;
    facts_.bus_width_bits = p.memoryBusWidth;
    const char* env = std::getenv("HSA_OVERRIDE_GFX_VERSION");
    facts_.hsa_override = env ? env : "";
}

Device::~Device() = default;

hipStream_t Device::raw_stream() const { return nullptr; }

std::unique_ptr<Stream> Device::create_stream() const {
    return std::make_unique<Stream>(*this);
}

Stream::Stream(const Device&) {
    if (!sync_backend())
        ROCMINFER_HIP_CHECK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
}
Stream::~Stream() {
    if (stream_ && !sync_backend()) (void)hipStreamDestroy(stream_);
}
void Stream::synchronize() const {
    if (sync_backend()) return; // everything is synchronous
    ROCMINFER_HIP_CHECK(hipStreamSynchronize(stream_));
}
void Stream::wait_event(const Event& event) const {
    if (sync_backend()) return; // no-op
    ROCMINFER_HIP_CHECK(hipStreamWaitEvent(stream_, event.event_, 0));
}

Event::Event() {
    if (sync_backend()) {
        event_ = nullptr; // CPU mode: events are no-ops (everything is synchronous)
    } else {
        ROCMINFER_HIP_CHECK(hipEventCreateWithFlags(&event_, hipEventDefault));
    }
}
Event::Event(const Device&) : Event() {}
Event::~Event() {
    if (event_ && !sync_backend()) (void)hipEventDestroy(event_);
}
Event::Event(Event&& other) noexcept : event_(other.event_) { other.event_ = nullptr; }
Event& Event::operator=(Event&& other) noexcept {
    if (this != &other) {
        if (event_ && !sync_backend()) (void)hipEventDestroy(event_);
        event_ = other.event_;
        other.event_ = nullptr;
    }
    return *this;
}
void Event::record(const Stream& stream) const { record(stream.handle()); }
void Event::record(hipStream_t stream) const {
    if (sync_backend()) return; // no-op
    ROCMINFER_HIP_CHECK(hipEventRecord(event_, stream));
}
void Event::synchronize() const {
    if (sync_backend()) return;
    ROCMINFER_HIP_CHECK(hipEventSynchronize(event_));
}
bool Event::ready() const {
    if (sync_backend()) return true;
    hipError_t e = hipEventQuery(event_);
    if (e == hipSuccess) return true;
    if (e == hipErrorNotReady) return false;
    throw_hip(e, "hipEventQuery", __FILE__, __LINE__);
}
float Event::elapsed_ms(const Event& start) const {
    if (sync_backend()) return 0.0f;
    float ms = 0.0f;
    ROCMINFER_HIP_CHECK(hipEventElapsedTime(&ms, start.event_, event_));
    return ms;
}

DeviceBuffer::~DeviceBuffer() { release(); }
DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : ptr_(other.ptr_), bytes_(other.bytes_), label_(std::move(other.label_)),
      vk_buf_(std::move(other.vk_buf_)) {
    other.ptr_ = nullptr;
    other.bytes_ = 0;
}
DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        release();
        ptr_ = other.ptr_;
        bytes_ = other.bytes_;
        label_ = std::move(other.label_);
        vk_buf_ = std::move(other.vk_buf_);
        other.ptr_ = nullptr;
        other.bytes_ = 0;
    }
    return *this;
}
DeviceBuffer DeviceBuffer::allocate(std::size_t bytes, const char* label) {
    DeviceBuffer b;
    b.label_ = label ? label : "";
    b.bytes_ = bytes;
    if (bytes) {
        if (vulkan_backend_enabled()) {
            // Vulkan backend: host-mapped sub-allocation. prefer_local=false
            // selects the HOST_VISIBLE|HOST_COHERENT type — the unified type
            // on UMA devices, the BAR/ReBAR type on discrete GPUs (9070 XT).
            // ptr_ stays a usable host pointer for the host fallback kernels
            // and staging writes. Weight-pool storage uses allocate_local().
            vk::Runtime& rt = vk::Runtime::init();
            vk::MemView view = rt.allocator().allocate(bytes, false, label);
            if (!view.mapped)
                throw std::runtime_error(
                    "Vulkan backend: allocation is not host-mapped (no "
                    "HOST_VISIBLE|HOST_COHERENT memory type on this device)");
            b.vk_buf_ = std::make_shared<vk::Buffer>(&rt.allocator(), view);
            b.ptr_ = view.mapped;
        } else if (sync_backend()) {
            // CPU backend: aligned host allocation (64-byte for AVX2 alignment).
            b.ptr_ = std::aligned_alloc(64, ((bytes + 63) & ~std::size_t(63)));
            if (!b.ptr_) throw std::runtime_error("CPU backend: allocation failed");
        } else {
            ROCMINFER_HIP_CHECK(hipMalloc(&b.ptr_, bytes));
        }
    }
    g_alloc_calls.fetch_add(1, std::memory_order_relaxed);
    g_alloc_bytes.fetch_add(bytes, std::memory_order_relaxed);
    g_alloc_live.fetch_add(1, std::memory_order_relaxed);
    g_alloc_live_bytes.fetch_add(bytes, std::memory_order_relaxed);
    return b;
}
DeviceBuffer DeviceBuffer::allocate_local(std::size_t bytes, const char* label) {
    DeviceBuffer b;
    b.label_ = label ? label : "";
    b.bytes_ = bytes;
    if (bytes) {
        if (vulkan_backend_enabled()) {
            // Device-local pool: VRAM-resident weights on discrete GPUs,
            // the mapped unified type on UMA devices. ptr_ is the mapped
            // pointer when there is one, and nullptr on discrete GPUs —
            // host code must go through vk::Runtime::upload/download or
            // the pinned-tensor offset API, never data().
            vk::Runtime& rt = vk::Runtime::init();
            vk::MemView view = rt.allocator().allocate(bytes, true, label);
            b.vk_buf_ = std::make_shared<vk::Buffer>(&rt.allocator(), view);
            b.ptr_ = view.mapped;
        } else if (sync_backend()) {
            b.ptr_ = std::aligned_alloc(64, ((bytes + 63) & ~std::size_t(63)));
            if (!b.ptr_) throw std::runtime_error("CPU backend: allocation failed");
        } else {
            ROCMINFER_HIP_CHECK(hipMalloc(&b.ptr_, bytes));
        }
    }
    g_alloc_calls.fetch_add(1, std::memory_order_relaxed);
    g_alloc_bytes.fetch_add(bytes, std::memory_order_relaxed);
    g_alloc_live.fetch_add(1, std::memory_order_relaxed);
    g_alloc_live_bytes.fetch_add(bytes, std::memory_order_relaxed);
    return b;
}
void DeviceBuffer::release() {
    if (vk_buf_) {
        // Vulkan backend: dropping the last handle returns the sub-allocation
        // to the Vulkan allocator (the runtime singleton outlives us).
        vk_buf_.reset();
        ptr_ = nullptr;
    } else if (ptr_) {
        if (sync_backend()) {
            std::free(ptr_);
        } else {
            (void)hipFree(ptr_);
        }
        ptr_ = nullptr;
    }
    if (bytes_) {
        g_alloc_live.fetch_sub(1, std::memory_order_relaxed);
        g_alloc_live_bytes.fetch_sub(bytes_, std::memory_order_relaxed);
    }
    bytes_ = 0;
}
void DeviceBuffer::zero(const Stream& stream) const {
    if (vk_buf_ && !ptr_ && bytes_) {
        // Discrete device-local Vulkan allocation: fill on the GPU.
        vk_buf_->zero(label_);
        return;
    }
    if (ptr_ && bytes_) {
        if (sync_backend()) {
            std::memset(ptr_, 0, bytes_);
        } else {
            ROCMINFER_HIP_CHECK(hipMemsetAsync(ptr_, 0, bytes_, stream.handle()));
        }
    }
}

PinnedBuffer::~PinnedBuffer() { release(); }
PinnedBuffer::PinnedBuffer(PinnedBuffer&& other) noexcept
    : ptr_(other.ptr_), device_ptr_(other.device_ptr_), bytes_(other.bytes_),
      mapped_(other.mapped_) {
    other.ptr_ = nullptr;
    other.device_ptr_ = nullptr;
    other.bytes_ = 0;
    other.mapped_ = false;
}
PinnedBuffer& PinnedBuffer::operator=(PinnedBuffer&& other) noexcept {
    if (this != &other) {
        release();
        ptr_ = other.ptr_;
        device_ptr_ = other.device_ptr_;
        bytes_ = other.bytes_;
        mapped_ = other.mapped_;
        other.ptr_ = nullptr;
        other.device_ptr_ = nullptr;
        other.bytes_ = 0;
        other.mapped_ = false;
    }
    return *this;
}
PinnedBuffer PinnedBuffer::allocate(std::size_t bytes, unsigned flags) {
    PinnedBuffer b;
    if (sync_backend()) {
        b.ptr_ = std::aligned_alloc(64, ((bytes + 63) & ~std::size_t(63)));
        if (!b.ptr_) throw std::runtime_error("CPU backend: pinned allocation failed");
        b.device_ptr_ = b.ptr_; // same pointer — no device/host split
        b.bytes_ = bytes;
        b.mapped_ = true;
        return b;
    }
    ROCMINFER_HIP_CHECK(hipHostMalloc(&b.ptr_, bytes, flags));
    b.bytes_ = bytes;
    if (flags & hipHostMallocMapped) {
        ROCMINFER_HIP_CHECK(hipHostGetDevicePointer(&b.device_ptr_, b.ptr_, 0));
        b.mapped_ = true;
    }
    return b;
}
void PinnedBuffer::release() {
    if (ptr_) {
        if (sync_backend()) {
            std::free(ptr_);
        } else {
            (void)hipHostFree(ptr_);
        }
        ptr_ = nullptr;
        device_ptr_ = nullptr;
        bytes_ = 0;
        mapped_ = false;
    }
}

void memcpy_h2d(void* dst, const void* src, std::size_t bytes, hipStream_t stream, bool async) {
    if (!bytes) return;
    if (sync_backend()) { std::memcpy(dst, src, bytes); return; }
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream));
    if (!async) ROCMINFER_HIP_CHECK(hipStreamSynchronize(stream));
}
void memcpy_d2h(void* dst, const void* src, std::size_t bytes, hipStream_t stream, bool async) {
    if (!bytes) return;
    if (sync_backend()) { std::memcpy(dst, src, bytes); return; }
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream));
    if (!async) ROCMINFER_HIP_CHECK(hipStreamSynchronize(stream));
}
void memcpy_d2d(void* dst, const void* src, std::size_t bytes, hipStream_t stream, bool async) {
    if (!bytes) return;
    if (sync_backend()) { std::memcpy(dst, src, bytes); return; }
    ROCMINFER_HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream));
    if (!async) ROCMINFER_HIP_CHECK(hipStreamSynchronize(stream));
}

DeviceArena::DeviceArena(DeviceArena&&) noexcept = default;
DeviceArena& DeviceArena::operator=(DeviceArena&&) noexcept = default;
DeviceArena::DeviceArena(std::size_t bytes, const char* label)
    : buffer_(DeviceBuffer::allocate(bytes, label)), capacity_(bytes), cursor_(0) {}
void* DeviceArena::alloc(std::size_t bytes, std::size_t alignment) {
    if (!bytes) return nullptr;
    const std::size_t aligned = (cursor_ + alignment - 1) & ~(alignment - 1);
    if (aligned > capacity_ || bytes > capacity_ - aligned)
        throw std::runtime_error(std::string("device arena '") + buffer_.label() +
                                 "' exhausted: request " + std::to_string(bytes) + " at " +
                                 std::to_string(aligned) + "/" + std::to_string(capacity_));
    void* p = static_cast<unsigned char*>(buffer_.data()) + aligned;
    cursor_ = aligned + bytes;
    return p;
}

} // namespace rocminfer
