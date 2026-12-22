# ROCmInfer: pure-ROCm port inventory

Companion of [`RDNA2_FIRST_INFERENCE_FLOW.md`](RDNA2_FIRST_INFERENCE_FLOW.md) (native
RDNA2-first architecture), [`CUDA_INFERENCE_FLOW.md`](CUDA_INFERENCE_FLOW.md) (the
upstream CUDA flow being replaced) and [`RDNA2_FUNCTION_TABLE.md`](RDNA2_FUNCTION_TABLE.md)
(function-level CUDA-to-RDNA2 map). This page adds the measured CUDA surface and the port
order. Counts were taken on the current tree (2026-12-22), `src/rdna2` excluded.

ROCmInfer is the ROCm counterpart of the `nvinfer` idea (NVIDIA's TensorRT C++ API): a
native AMD GPU inference engine. It is a new codebase, not NInfer with another backend -
the CUDA identity is erased, not aliased: no CUDA toolkit, CUDA headers or shadow headers,
PTX translation, WMMA/Volta emulation, or CUDA-named abstractions in its build.

It is ROCm-first and also runs on CPU: the CPU executor and the CPU expert kernels are
first-class parts of the ROCm build (host paths need no GPU), and the GPU paths are HIP.

## What ROCmInfer keeps and what it erases

Kept as product contracts (they are backend-independent):

- The public Engine route: generation, offline CausalScoring, the `.ninfer` artifact
  semantics, CLI, serving (OpenAI/Anthropic protocols), perplexity and benchmarks.
- The layering and ownership boundaries: Core owns physical primitives and raw transfers;
  Artifact owns generic framing and materialization; Ops own closed mathematical and
  state-transition implementations; Models own fixed mathematics, config interpretation
  and logical binding; Program owns mutable state, workspace, context stores and graphs,
  and Programs share no mutable state.
- As-stored execution: weights arrive in the artifact's stored representation and are
  validated, uploaded and bound; no runtime requantization or repacking is introduced.
- Explicit implementations: no generic model graphs, plugin discovery, string-driven
  execution or placeholders for hypothetical targets.
- The execution contract: startup-fixed concurrency, bounded FIFO ingress, one compact
  decode batch per round, optional pipeline stages and tensor parallelism.

Erased (the CUDA identity):

- `project(... LANGUAGES ... CUDA)`, `find_package(CUDAToolkit)`, `CMAKE_CUDA_ARCHITECTURES`,
  `CUDA::cudart`, `CUDA::nvtx3` and every `CUDA::` link.
- `<cuda_runtime.h>` and the CUDA type names (`cudaStream_t`, `cudaEvent_t`,
  `cudaError_t`, `cudaDeviceProp`, `cudaGraph*`) anywhere in the include graph.
- The `Cuda*` core abstractions (`CudaExecutionView`, `CudaDeviceScope`, `CudaStream`,
  `CudaEventTimer`, `CudaCompletionEvent`, `CudaHostRegistration`, `CudaHostView`).
- `.cu`/`.cuh` sources, `__nv_*` builtins, `cuda_bf16.h`/`cuda_fp8.h`, nvtx, cub, cuBLAS and
  PTX inline assembly.

## Measured CUDA surface today

| Module | CUDA surface | Count |
|---|---|---|
| Build | CUDA language, `CUDAToolkit REQUIRED`, `sm_120a`/`sm_121a`, `CUDA::cudart`, `CUDA::nvtx3` | top-level `CMakeLists.txt`, `cmake/NinferPlatform.cmake`, `cmake/Dependencies.cmake` |
| Sources | `.cu`/`.cuh` outside `src/rdna2` | 1,110 (971 in `src/ops`, 121 in `bench/ops`, 5 in `tests/ops`, 6 in `src/core`, 5 elsewhere) |
| CUDA API | `cudaStream_t` 1,891 / `CudaExecutionView` 1,730 / `cudaMemcpy*` 485 / `cudaGraph*` 337 / `cudaEvent*` 111 / `nvtx*` 194 | across shared sources and headers |
| Compiler builtins | `__nv_*` math 3,067 / `__shfl*` 312 / `cuda_bf16.h` 160 / `__ballot*` 30 / inline `asm` 36 / `cooperative_groups` 20 | kernels |
| Libraries | cub 18, cuBLAS 17, cuDNN 0, CUTLASS 0, thrust 0 | host-side |

Already ROCm-native: all of `src/rdna2` - the HIP engine and runtime
(`runtime/engine.cpp`, `runtime/gguf_runtime.cpp`) and its Op modules (`ggml_ops`,
`qwen35_ops`, `qwen4_ops`, `inkling2_ops`, `ds41_ops`, `dflash2_ops`, `ds4_mtp_ops`,
`hy4_ops`, `extra_ops`, `linear_ptq`, `linear_a16fast`, `linear_a8`, `producer_fused`),
built for `gfx1031` with `hipcc`.

## The CUDA to ROCm map

| CUDA | ROCm | Notes |
|---|---|---|
| `nvcc`, CMake `CUDA` language, `CUDAToolkit` | `hipcc`, CMake `HIP` language, `find_package(hip)` | `cmake/Rdna2.cmake` already configures the HIP SDK |
| `cuda_runtime.h` (`cudaMalloc`, `cudaMemcpy*`, `cudaMemset*`) | `hip/hip_runtime.h` (`hipMalloc`, `hipMemcpy*`, `hipMemset*`) | mechanical |
| `cudaStream_t`, `cudaEvent_t` | `hipStream_t`, `hipEvent_t` | mechanical |
| `cudaGraph*` / `cudaGraphExec*` | `hipGraph*` / `hipGraphExec*` | nearly 1:1; capture differs on some releases |
| `cudaDeviceProp`, `cudaGetDeviceProperties` | `hipDeviceProp_t`, `hipGetDeviceProperties` | field names mostly match |
| `nvtx*` | `roctx*` (roctracer) | marker ranges |
| cuBLAS | rocBLAS / hipBLAS | 17 references |
| cub | rocPRIM / hipCUB | 18 references |
| `cooperative_groups` | HIP cooperative groups | supported by hipcc |
| `__shfl*`, `__ballot*` | same intrinsics | portable as-is |
| `cuda_bf16.h`, `cuda_fp8.h` | `hip_bf16.h`, `hip_fp8.h` | `__nv_bfloat16` becomes `__hip_bfloat16` |
| `__nv_*` libdevice math | `__hip_*` / standard math | 3,067 uses; many are BF16 conversions |
| PTX inline `asm` | GCN/RDNA inline `asm` or intrinsics | 36 uses; native RDNA2 alternatives exist for the hot ones |

## Port order

1. **Core header split**: move the CUDA-only declarations out of `core/device.h` (and the
   graph/event headers) behind a backend boundary, with a HIP implementation beside the
   CUDA one. CPU-only consumers (the shared CPU MoE kernels) then compile under `hipcc`
   without any CUDA compatibility shim.
2. **CPU Ops**: pure CPU code is backend-neutral - reuse the shared CPU MoE kernels
   (`src/ops/moe/routed_swiglu/cpu`, AVX2/AVX512) once step 1 lands.
3. **GPU Ops**: the RDNA2 equivalents already exist for the main families under
   `src/rdna2/ops`; the remaining shared Op sources are the MoE kernel family.
4. **Models and runtime**: converge the RDNA2 runtime on the public Engine contract (it
   already is the product route).
5. **Apps, serving, benchmarks**: already consumed through the Engine API.

Once everything compiles as HIP, every kernel is in one backend and can be tuned against
[`rdna2-shader-instruction-set-architecture.txt`](../../../rdna2-shader-instruction-set-architecture.txt)
at instruction granularity - packed math, LDS access patterns, the `v_dot` families -
instead of being split across two toolchains.
