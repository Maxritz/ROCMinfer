// HOST-COMPILE HARNESS ONLY — NOT AN IMPLEMENTATION.
//
// Symbol definitions matching tools/hostbuild/hip/hip_runtime.h so that test
// binaries which transitively link core/device.cpp can *link* on machines
// without ROCm.
//
// Semantics under ROCMINFER_CPU_BACKEND=1 (the intended harness mode): all
// "device" buffers are host memory, streams are no-ops, everything is
// synchronous. The memory-copy/memset entries therefore perform the real
// host-memory operation — identical to what HIP does for host-resident
// buffers — and everything that genuinely needs a device throws.
//
// Not part of any CMake target; see tools/hostbuild/README.md.
#include <hip/hip_runtime.h>

#include <cstring>
#include <stdexcept>
#include <string>

namespace {
[[noreturn]] void no_hip(const char* fn) {
    throw std::runtime_error(std::string("HIP unavailable in host test harness: ") + fn +
                             " (set ROCMINFER_CPU_BACKEND=1 or run on a ROCm machine)");
}
}  // namespace

const char* hipGetErrorName(hipError_t) { return "hostbuild_stub"; }
const char* hipGetErrorString(hipError_t) { return "hostbuild stub (no HIP runtime)"; }

hipError_t hipGetDeviceCount(int* count) { no_hip("hipGetDeviceCount"); }
hipError_t hipSetDevice(int) { no_hip("hipSetDevice"); }
hipError_t hipGetDeviceProperties(hipDeviceProp_t*, int) { no_hip("hipGetDeviceProperties"); }
hipError_t hipMemGetInfo(std::size_t*, std::size_t*) { no_hip("hipMemGetInfo"); }
hipError_t hipRuntimeGetVersion(int*) { no_hip("hipRuntimeGetVersion"); }
hipError_t hipDriverGetVersion(int*) { no_hip("hipDriverGetVersion"); }

hipError_t hipMalloc(void**, std::size_t) { no_hip("hipMalloc"); }
hipError_t hipFree(void*) { no_hip("hipFree"); }
hipError_t hipHostMalloc(void**, std::size_t, unsigned int) { no_hip("hipHostMalloc"); }
hipError_t hipHostFree(void*) { no_hip("hipHostFree"); }
hipError_t hipHostGetDevicePointer(void**, void*, unsigned int) { no_hip("hipHostGetDevicePointer"); }

// ── Host-memory operations (CPU-backend contract) ───────────────────────────
hipError_t hipMemset(void* ptr, int value, std::size_t bytes) {
    if (!ptr && bytes) return hipErrorInvalidValue;
    if (ptr) std::memset(ptr, value, bytes);
    return hipSuccess;
}
hipError_t hipMemsetAsync(void* ptr, int value, std::size_t bytes, hipStream_t) {
    return hipMemset(ptr, value, bytes);  // everything is synchronous
}
hipError_t hipMemcpy(void* dst, const void* src, std::size_t bytes, hipMemcpyKind) {
    if ((!dst || !src) && bytes) return hipErrorInvalidValue;
    if (dst && src && bytes) std::memcpy(dst, src, bytes);
    return hipSuccess;
}
hipError_t hipMemcpyAsync(void* dst, const void* src, std::size_t bytes, hipMemcpyKind,
                          hipStream_t) {
    return hipMemcpy(dst, src, bytes, hipMemcpyHostToHost);  // synchronous
}
hipError_t hipMemcpy2DAsync(void* dst, std::size_t dpitch, const void* src, std::size_t spitch,
                            std::size_t width, std::size_t height, hipMemcpyKind, hipStream_t) {
    if (height == 0 || width == 0) return hipSuccess;
    if (!dst || !src) return hipErrorInvalidValue;
    auto* d = static_cast<unsigned char*>(dst);
    auto* s = static_cast<const unsigned char*>(src);
    for (std::size_t r = 0; r < height; ++r)
        std::memcpy(d + r * dpitch, s + r * spitch, width);
    return hipSuccess;
}
hipError_t hipMemcpyDtoHAsync(void* dst, const void* src, std::size_t bytes, hipStream_t) {
    return hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost);
}

hipError_t hipStreamCreateWithFlags(hipStream_t*, unsigned int) { no_hip("hipStreamCreateWithFlags"); }
hipError_t hipStreamDestroy(hipStream_t) { no_hip("hipStreamDestroy"); }
hipError_t hipStreamSynchronize(hipStream_t) { no_hip("hipStreamSynchronize"); }
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned int) { no_hip("hipStreamWaitEvent"); }
hipError_t hipStreamBeginCapture(hipStream_t, hipStreamCaptureMode) { no_hip("hipStreamBeginCapture"); }
hipError_t hipStreamEndCapture(hipStream_t, hipGraph_t*) { no_hip("hipStreamEndCapture"); }
hipError_t hipStreamIsCapturing(hipStream_t, hipStreamStatus_t*) { no_hip("hipStreamIsCapturing"); }

hipError_t hipEventCreate(hipEvent_t*) { no_hip("hipEventCreate"); }
hipError_t hipEventCreateWithFlags(hipEvent_t*, unsigned int) { no_hip("hipEventCreateWithFlags"); }
hipError_t hipEventDestroy(hipEvent_t) { no_hip("hipEventDestroy"); }
hipError_t hipEventRecord(hipEvent_t, hipStream_t) { no_hip("hipEventRecord"); }
hipError_t hipEventSynchronize(hipEvent_t) { no_hip("hipEventSynchronize"); }
hipError_t hipEventQuery(hipEvent_t) { no_hip("hipEventQuery"); }
hipError_t hipEventElapsedTime(float*, hipEvent_t, hipEvent_t) { no_hip("hipEventElapsedTime"); }

hipError_t hipModuleLoad(hipModule_t*, const char*) { no_hip("hipModuleLoad"); }
hipError_t hipModuleUnload(hipModule_t) { no_hip("hipModuleUnload"); }
hipError_t hipModuleGetFunction(hipFunction_t*, hipModule_t, const char*) { no_hip("hipModuleGetFunction"); }
hipError_t hipModuleLaunchKernel(hipFunction_t, unsigned int, unsigned int, unsigned int,
                                 unsigned int, unsigned int, unsigned int, unsigned int,
                                 hipStream_t, void**, void**) { no_hip("hipModuleLaunchKernel"); }
hipError_t hipGraphInstantiate(hipGraphExec_t*, hipGraph_t, unsigned long long) {
    no_hip("hipGraphInstantiate");
}
hipError_t hipGraphInstantiate(hipGraphExec_t*, hipGraph_t, hipGraphNode_t*, char*, std::size_t) {
    no_hip("hipGraphInstantiate(legacy)");
}
hipError_t hipGraphLaunch(hipGraphExec_t, hipStream_t) { no_hip("hipGraphLaunch"); }
