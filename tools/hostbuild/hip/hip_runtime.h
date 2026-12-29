// HOST-COMPILE HARNESS ONLY — NOT AN IMPLEMENTATION.
//
// Purpose: allow the host-side translation units of RocmInfer (everything that
// transitively includes <hip/hip_runtime.h> through core/device.h) to be
// *syntax- and semantic-checked* with plain GCC/clang on machines that have no
// ROCm installation (CI containers, sandboxed audits). Only declarations are
// provided; there is no runtime here and nothing may be LINKED against this
// header. Real compilation and execution of HIP sources requires the ROCm
// toolchain (see CMakeLists.txt: clang++ with -x hip --offload-arch).
//
// The API surface below mirrors the subset of HIP that RocmInfer actually uses
// (verified by `grep -rhoE "\bhip[A-Z][A-Za-z0-9_]*" src include`). Keep it in
// sync when new HIP APIs are adopted. Signatures follow the public HIP docs.
#pragma once

#include <cstddef>
#include <cstdint>

// ── Error codes ─────────────────────────────────────────────────────────────
typedef enum hipError_t {
    hipSuccess = 0,
    hipErrorNotReady = 600,
    hipErrorInvalidValue = 1,
    hipErrorOutOfMemory = 2,
    hipErrorUnknown = 999,
} hipError_t;

inline const char* hipGetErrorName(hipError_t) { return "hostbuild_stub"; }
inline const char* hipGetErrorString(hipError_t) { return "hostbuild stub (no HIP runtime)"; }

// ── Handles ─────────────────────────────────────────────────────────────────
struct ihipStream_t;  struct ihipEvent_t;
struct ihipModule_t;  struct ihipFunction_t;
struct ihipGraph_t;   struct ihipGraphExec_t;
struct ihipGraphNode_t;
typedef ihipStream_t*   hipStream_t;
typedef ihipEvent_t*    hipEvent_t;
typedef ihipModule_t*   hipModule_t;
typedef ihipFunction_t* hipFunction_t;
typedef ihipGraph_t*    hipGraph_t;
typedef ihipGraphExec_t* hipGraphExec_t;
typedef ihipGraphNode_t* hipGraphNode_t;

// ── Enums / flags ───────────────────────────────────────────────────────────
typedef enum hipMemcpyKind {
    hipMemcpyHostToHost = 0, hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2, hipMemcpyDeviceToDevice = 3,
} hipMemcpyKind;
typedef enum hipStreamCaptureMode {
    hipStreamCaptureModeGlobal = 0, hipStreamCaptureModeRelaxed = 1,
} hipStreamCaptureMode;
typedef enum hipStreamCaptureStatus {
    hipStreamCaptureStatusNone = 0, hipStreamCaptureStatusActive = 1,
} hipStreamCaptureStatus;
// ROCm exposes the capture status under both spellings in different headers.
typedef hipStreamCaptureStatus hipStreamStatus_t;

#define hipEventDefault          0x0u
#define hipEventDisableTiming    0x1u
#define hipHostMallocMapped      0x2u
#define hipStreamNonBlocking     0x1u

// ── Device properties ───────────────────────────────────────────────────────
struct hipDeviceProp_t {
    char name[256];
    char gcnArchName[64];
    int major, minor;
    int multiProcessorCount;
    int warpSize;
    int maxThreadsPerBlock;
    std::size_t sharedMemPerBlock;
    int regsPerBlock;
    int l2CacheSize;
    std::size_t totalGlobalMem;
    int canMapHostMemory;
    int cooperativeLaunch;
    int clockRate;
    int memoryClockRate;
    int memoryBusWidth;
};

// ── Device / memory management ──────────────────────────────────────────────
hipError_t hipGetDeviceCount(int* count);
hipError_t hipSetDevice(int device_id);
hipError_t hipGetDeviceProperties(hipDeviceProp_t* props, int device_id);
hipError_t hipMemGetInfo(std::size_t* free_b, std::size_t* total_b);
hipError_t hipRuntimeGetVersion(int* version);
hipError_t hipDriverGetVersion(int* version);

hipError_t hipMalloc(void** ptr, std::size_t bytes);
hipError_t hipFree(void* ptr);
hipError_t hipHostMalloc(void** ptr, std::size_t bytes, unsigned int flags);
hipError_t hipHostFree(void* ptr);
hipError_t hipHostGetDevicePointer(void** dev_ptr, void* host_ptr, unsigned int flags);
hipError_t hipMemset(void* ptr, int value, std::size_t bytes);
hipError_t hipMemsetAsync(void* ptr, int value, std::size_t bytes, hipStream_t stream);
hipError_t hipMemcpy(void* dst, const void* src, std::size_t bytes, hipMemcpyKind kind);
hipError_t hipMemcpyAsync(void* dst, const void* src, std::size_t bytes,
                          hipMemcpyKind kind, hipStream_t stream);
hipError_t hipMemcpy2DAsync(void* dst, std::size_t dpitch, const void* src,
                            std::size_t spitch, std::size_t width, std::size_t height,
                            hipMemcpyKind kind, hipStream_t stream);
// Legacy alias that appears in ROCm samples; kept for source compatibility.
inline hipError_t hipMemcpyDtoHAsync(void* dst, const void* src, std::size_t bytes,
                                     hipStream_t stream) {
    return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream);
}

// ── Streams / events ────────────────────────────────────────────────────────
hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned int flags);
hipError_t hipStreamDestroy(hipStream_t stream);
hipError_t hipStreamSynchronize(hipStream_t stream);
hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event, unsigned int flags);
hipError_t hipStreamBeginCapture(hipStream_t stream, hipStreamCaptureMode mode);
hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t* graph);
hipError_t hipStreamIsCapturing(hipStream_t stream, hipStreamStatus_t* status);

hipError_t hipEventCreate(hipEvent_t* event);
hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned int flags);
hipError_t hipEventDestroy(hipEvent_t event);
hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream);
hipError_t hipEventSynchronize(hipEvent_t event);
hipError_t hipEventQuery(hipEvent_t event);
hipError_t hipEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop);

// ── Modules / graphs (code loading + replay capture) ────────────────────────
hipError_t hipModuleLoad(hipModule_t* module, const char* fname);
hipError_t hipModuleUnload(hipModule_t module);
hipError_t hipModuleGetFunction(hipFunction_t* function, hipModule_t module,
                                const char* kname);
hipError_t hipModuleLaunchKernel(hipFunction_t function,
                                 unsigned int gridDimX, unsigned int gridDimY,
                                 unsigned int gridDimZ, unsigned int blockDimX,
                                 unsigned int blockDimY, unsigned int blockDimZ,
                                 unsigned int sharedMemBytes, hipStream_t stream,
                                 void** kernelParams, void** extra);
hipError_t hipGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph,
                               unsigned long long flags = 0);
// Legacy CUDA-style overload still used by some ROCm call sites.
hipError_t hipGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph,
                               hipGraphNode_t* error_node, char* error_buffer,
                               std::size_t error_buffer_size);
hipError_t hipGraphLaunch(hipGraphExec_t exec, hipStream_t stream);
