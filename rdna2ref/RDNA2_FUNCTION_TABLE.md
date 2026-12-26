# NInfer latest upstream on RDNA2 (gfx1031, RX 6700 XT): CUDA -> native RDNA2 function table

Basis: fresh `Neroued/ninfer` `master` `06013e643` (2026-12-16), inspected in
`C:\Users\rr\Desktop\RocmInfer\ninfer-latest` (clean clone).
Companion documents:
[`CUDA_INFERENCE_FLOW.md`](CUDA_INFERENCE_FLOW.md) (fresh upstream CUDA flow) and
[`RDNA2_FIRST_INFERENCE_FLOW.md`](RDNA2_FIRST_INFERENCE_FLOW.md) (native RDNA2-first
architecture, direct-GGUF path, three-engine debate).

Legend:

- **Verified**: compiled for `--offload-arch=gfx1031` with the local ROCm 10.x clang
  (AMD clang 24.0.0git) and the emitted gfx1031 SASS was inspected, or executed on the
  RX 6700 XT. These probe results were established on the same toolchain/card in the prior
  bring-up tree; the fresh upstream tree itself has **no** RDNA2 backend yet.
- **Documented**: present in `rdna2-shader-instruction-set-architecture.txt` / local hardware
  references but not yet probed in this toolchain.
- **Proposed**: a design choice to implement and verify, not a measured result.
- **Absent / rejected**: not available on gfx1031 or rejected by this clang / unusable here.

No performance claim in this document is a measured result for the fresh upstream tree; the
fresh tree has not been built or benchmarked for RDNA2.

## 1. Fresh upstream snapshot (what changed versus the old port)

| Item | Fresh upstream `06013e643` | Consequence for the RDNA2 backend |
|---|---|---|
| Build | `CMakeLists.txt` `project(ninfer LANGUAGES C CXX CUDA)`, C++20, CMake >= 3.28, `NINFER_TARGET` only `rtx5090` or `dgx_spark` | Add an isolated native HIP/gfx1031 platform target; do not reuse `hip_compat/` CUDA shadow headers for backend kernels |
| OS / arch | `NinferPlatform.cmake` rejects anything except Linux `x86_64` (`rtx5090`) or Linux `aarch64` (`dgx_spark`) | Platform abstraction needed for Windows 11 / WDDM; GPU-less host paths need not be forced through CUDA |
| CUDA architecture | `rtx5090` = `sm_120a`, `dgx_spark` = `sm_121a`; exact `CMAKE_CUDA_ARCHITECTURES` enforced | No sm70/sm80/sm90 compatibility tier in upstream; RDNA2 is a new target, not a lower CUDA tier |
| Dependencies | CUDA Toolkit; `hwloc>=2.5`, `liburing>=2.5`; optional NCCL; FFmpeg/JPEG; pinned third-party `llama-jinja`, `xgrammar`, `toml++`, `cpp-httplib`, `spdlog`, `libcurl>=7.85` | Linux-only packages (`liburing`, NCCL) are absent/optional on Windows; RDNA2 single-GPU path must not depend on NCCL/cooperative launch |
| Source scale | `src/` 2,269 files: 571 `.cu`, 406 `.cuh`, 651 `.cpp`, 641 `.h`; `include/ninfer` 76 headers | Ops own almost all GPU code; model code composes Ops |
| Ops scale | `src/ops/linear`: 355 `.cu`, 158 `.cuh`, 60 `.cpp`, 71 `.h`; `softmax_attention`: 36/87/33/53; `linear_attention`: 59/31/29/31; `moe`: 37/46/65/39; `gated_residual`: 12/20/12/12; `mhc`: 1/15/3/1 | Largest replacement surface is linear/projection quantized kernels, then attention/linear-attention, then MoE/epilogue ops |
| Target split | Target path tags: 290 `dgx_spark`, 200 `rtx5090` file references | Routes are selected per target and per shape; RDNA2 needs its own selector/launch tables, not reuse of Blackwell launch constants |
| Models | `qwen3_5`, `qwen4`, `glm5next`, `inkling2` under `src/models` (310 `.cpp`, 266 `.h`, no `.cu`) | Model code is mostly host orchestration over Ops; first RDNA2 target should be Qwen3.5 dense 2B |
| Weight source | Fresh artifact loader (`src/artifact`) with QType formats (BF16/FP32/FP8/MXFP8/NVFP4/Q4/Q5/Q6/Q8 etc.); **no GGUF loader in the fresh tree** | Direct-GGUF support is a new first-class module; old-fork converter code is only a format reference |
| New Blackwell-era machinery | TMA tensor maps + `mbarrier` pipelines, PDL launch attributes, cluster launch attributes, `setmaxnreg`, `cp.async`, WMMA/MMA FP8/NVFP4/TF32/INT8, `mma.sync` BF16/FP16, `ldmatrix`, swizzled shared tiles, cooperative launch collective, `cudaMemcpyBatchAsync` | RDNA2 has native substitutes for some data movement and all arithmetic, but no TMA/PDL/clusters/cooperative launch/matrix cores; native kernels must be RDNA2-shaped |
| Documentation | `docs/maintainer/engine-architecture.md` and others exist (Chinese UTF-8); README English | This doc and the two flow docs are the English RDNA2 reference set |

Preserved upstream ownership: Frontend -> Engine/`EngineCore` -> Session/ContextDirectory ->
Executor (`LocalExecutor`/`DistributedExecutor`) -> `RankProgram` -> Qwen3.5 `TextRun`/Program ->
public Ops (`include/ninfer/ops/*.h`) -> Core/target kernels. The RDNA2 backend replaces the device,
stream/event/graph, transfer, target-selector and kernel layers while keeping logical
session/commit/context contracts and model mathematics.

## 2. Target hardware and verified toolchain facts

Local references: `rdna2-shader-instruction-set-architecture.txt` (283-page ISA, RDNA2),
`rdna2_arch_summary.txt`, `6700xt box and ref.txt`, `VPU_CELL_RDNA2_MAPPING_SPEC.md`,
`VPU_CELL_RDNA4_MAPPING_SPEC.md` (RDNA4 is not a guide for RDNA2).

| Property | RX 6700 XT / gfx1031 | Consequence |
|---|---|---|
| Architecture | RDNA2 Navy Flounder, unofficial on Windows HIP SDK; `HSA_OVERRIDE_GFX_VERSION=10.3.1` | Toolchain quirks must be isolated in the new platform layer; test on card, not compile-only |
| Compute units | 40 CUs = 20 WGPs, 80 SIMD32 (HIP `multiProcessorCount = 20`) | Grids/tiles sized for 20 WGPs; 40 CUs is not 40 CUDA SMs |
| Wave | gfx1031/HIP compiles wave32 (`warpSize = 32`); wave64 is not a usable optimization here | All warp reductions/shuffles assume 32 lanes; DPP/DS/permlane are 32-lane tools |
| Threads | 2048 max threads/WGP, max workgroup 1024 | Occupancy depends on VGPR/SGPR/LDS; target modest workgroups |
| VGPR / SGPR | 256 VGPRs max/thread, allocated in 16-DWORD granules; separate scalar ALU/SGPRs and scalar memory cache | Put row pointers/strides/scales/loop counters in SGPRs; control vector register pressure; do not use `setmaxnreg` (Blackwell/Hopper feature) |
| LDS | 64 KiB per workgroup, 128 KiB per WGP (64 banks x 4 B, 64 atomic units); CU/WGP allocation modes | Tile + double-buffer budget <= 64 KiB; bank-conflict-free swizzles; no >64 KiB dynamic shared-memory launch |
| Memory | 12 GB GDDR6, 384 GB/s peak; reported 3 MB L2 + 96 MB Infinity Cache | Decode is bandwidth bound; stream large weights, keep KV/state/scales/reused tiles cache-friendly; payload 418,184,448 B does not fit cache; stored layer weights are 13,222,528 B (GDN) / 11,487,232 B (full attention) (12.6/11.0 MiB) plus per-layer state/workspace; IC capacity fits, retention under streaming is a probe |
| Matrix cores | None: no WMMA/MFMA/HMMA, no tensor cores | Matrix math is vector-ALU dot/packed math + LDS/register tiling |
| Native hardware codecs | No hardware FP8, FP4, block-scaled MMA, TF32 MMA, sparsity | All FP8/FP4/NVFP4/MXFP8 paths are software codecs over integer/FP16/FP32 ALU |
| TMA / PDL / clusters | No TMA/tensor maps, no programmatic launch completion, no clusters, no cooperative launch/grid sync | Replace `cp.async*`/TMA staging with direct-to-LDS buffer loads or register+DS; PDL becomes stream order; no grid-wide sync |
| Compiler/OS | ROCm 10.x (10.3 line; `C:\Rocm10` path only; installed `hipcc --version` reports HIP 7.18.26491-24f2d5fc1e), AMD clang 24.0.0git, Windows 11 WDDM; stage ROCm runtime DLLs next to each executable (including `rocm_kpack.dll`), do not rely on cwd/PATH | Use HIP stream/event/graph APIs carefully; event polling on WDDM; bounded host transfers; verify each runtime API and import table |

Corrections to older local notes:

- `VPU_CELL_RDNA2_MAPPING_SPEC.md` says "no matrix cores -> no fast-build FP8/FP16 packed paths".
  Half right: no FP8/FP4 and no matrix MMA, but native packed FP16 vector math exists
  (`V_DOT2_F32_F16/C`, `V_PK_FMA_F16`, `V_FMA_MIX_F32`), not just matrix cores.
- `6700xt box and ref.txt` lists `sudot4/sudot8` and omits `sdot4/sdot8`, while this clang accepts
  `sdot4/udot4/sdot8/udot8` and rejects `sudot4/sudot8` for gfx1031 ("needs target feature
  dot8-insts"); `fdot2_bf16_bf16` is rejected ("needs dot9-insts"). Use verified builtins or a
  signed/unsigned formulation; do not assume `sudot*`.
- `DS_READ_TR` is **not** an RDNA2 instruction in the local ISA: RDNA2 has `DS_READ_B32/B64/B96/B128`,
  `DS_READ_U8/I8/U16/I16`, `DS_READ2_*`, `DS_READ_ADDTID_B32`, etc. Transposes must be expressed
  through layout/swizzle/permutes, not an assumed transposed-read instruction.
- `rdna2_arch_summary.txt` describes both wave32 and wave64 shader hardware generally, but the
  gfx1031 target used by HIP here is wave32; there is no wave64 speed shortcut.
- `readme`/older docs mentioning small-BF16 artifact conversion refer to the **old fork's**
  stopgap; the fresh upstream has no GGUF path, and the new RDNA2 design loads GGUF as stored.

## 3. Build / platform layer mapping

| Fresh CUDA build construct | Proposed native RDNA2 target | Notes |
|---|---|---|
| `project(... CUDA)` + `CMAKE_CUDA_ARCHITECTURES=120a/121a` | New CMake option/backend target (for example an RDNA2 platform target) enabling HIP language or HIP compiler directly, `--offload-arch=gfx1031` | Do not fake CUDA via shadow headers; backend sources use HIP headers and native builtins explicitly |
| Linux-only check and `platform.h.in` | New platform adapter for Windows/Linux; device capability/type structure extended with HIP/RDNA2 identity | Keep generated platform contract but include backend-neutral device properties |
| `CUDAToolkit` dependency and CUDA::cudart/CUDA::cuda_driver | HIP runtime (`amdhip64`) and HIP compiler; no cuBLAS/cuCUTLASS dependency (upstream has none in this tree) | Link only what the backend uses; avoid ROCm math libs not needed by custom kernels |
| `hwloc`, `liburing`, NCCL optional | Windows equivalents / host fallbacks; single-GPU path must build without NCCL/liburing | FFmpeg/JPEG host media may stay optional; direct GGUF path should not require model conversion tools |
| Target route selection (`rtx5090`/`dgx_spark` path tags) | Backend route selector keyed by `(GGUF/artifact block type, N/K shape, T width, KV format, precision policy)` | No hidden fallback to emulated CUDA/Volta code; unsupported format/shape returns explicit unsupported error until native route exists |
| `src/core/device.{h,cu}` CUDA device/stream/event | HIP device context + WDDM-safe stream/event wrapper (compute stream + transfer stream) | On Windows, event waits may need query/poll rather than blocking HIP event sync; verify mapped host coherency and stream capture restrictions |
| `src/core/decode_graph.{h,cu,cpp}` CUDA graphs | HIP graph capture/replay where semantics are equivalent; fallback to replayable eager/persistent schedule where graph node features are unsupported | Do not rely on CUDA-only kernel-node attributes/cooperative graph nodes/programmatic edges |
| `src/core/nvtx.h` profiling ranges | Optional HIP/ROCTracer or internal timing spans, no CUDA NVTX dependency | Execution instrumentation must be independent of external profiler availability |
| `src/core/buffer.cu`, `transfer.cu`, `src/artifact/materializer.cpp` host/device memory & copies | HIP allocations, pinned/mapped host memory, bounded staging ring, async copies, 2D copies; GGUF loader can map/read file ranges directly into bounded staging/device memory | Respect Windows WDDM behavior: bounded in-flight transfers, mapped-host fences, test error paths; avoid giant transient BF16 expansions |

## 4. CUDA Runtime / Driver API mapping (fresh upstream usage)

Counts below are occurrences in fresh `src/` + `include/` (not all are unique call sites; target
kernels dominate the CUDA helper counts). "RDNA2 handling" is the proposed native backend mapping.

### 4.1 Device, streams, events, profiling

| Fresh CUDA API / symbol | Main fresh locations | RDNA2 handling / status |
|---|---|---|
| `cudaGetDeviceCount`, `cudaSetDevice`, `cudaGetDevice`, `cudaGetDeviceProperties`, `cudaGetDeviceFlags`, `cudaSetDeviceFlags`, `cudaDeviceSchedule*` | `src/core/device.cu` | HIP equivalents; query real gfx1031 properties (20 WGP, 64 KiB LDS, warp 32, memory). `NINFER_CUDA_SYNC` spin default must be revisited for WDDM/HIP (proposed WDDM-safe option) |
| `cudaRuntimeGetVersion`, `cudaDriverGetVersion` | `src/serve/request_log.cpp` | HIP runtime/version queries for report/logging |
| `cudaStreamCreateWithFlags`, `cudaStreamDestroy`, `cudaStreamSynchronize`, `cudaStreamQuery`, `cudaStreamWaitEvent`, `cudaStreamGetDevice` | `src/core/device.cu`, distributed/transfer helpers | HIP streams/events; compute + transfer streams; WDDM-safe polling/synchronization; verify borrowed-stream/capture invariants |
| `cudaEventCreate/CreateWithFlags/Destroy/Record/RecordWithFlags/Query/Synchronize/ElapsedTime` | `src/core/device.cu`, `src/artifact/materializer.cpp` | HIP events; timing uses device events, keep instrumentation floor visible; external event record/wait semantics (`cudaEventRecordExternal`, `cudaEventWaitExternal`) have no assumed HIP equivalent -> reject/isolate |
| `cudaProfilerStart/Stop` | `src/runtime/executor/measurement.cpp` | Optional; GPU timing must not depend on profiler capture; use the required always-on trace/timers |
| `cudaStreamIsCapturing`, `cudaStreamGetCaptureInfo` | `src/core/device.cu`, `decode_graph.cpp`, ops | HIP graph capture-state equivalents; check semantics before admitting borrowed streams during capture |

### 4.2 Memory, pinned host, transfers

| Fresh CUDA API / symbol | Main fresh locations | RDNA2 handling / status |
|---|---|---|
| `cudaMalloc`, `cudaFree`, `cudaMemset`, `cudaMemsetAsync`, `cudaMemGetInfo` | `src/core/buffer.cu`, `device_memory.cpp`, many ops/artifact | HIP allocations/memsets/free-memory; track device allocations with backend-neutral arena/tensor; check allocation failures (no over-allocation assumptions) |
| `cudaMallocHost`, `cudaHostRegister`, `cudaHostUnregister`, `cudaHostGetDevicePointer` | `src/core/buffer.cu` | HIP pinned/mapped host memory; verify host==device pointer/coherency on WDDM; needed for bounded staging and possibly mapped mailbox |
| `cudaMemcpy`, `cudaMemcpyAsync`, `cudaMemcpy2D`, `cudaMemcpy2DAsync` | `src/core/buffer.cu`, `artifact/materializer.cpp`, `core/transfer.cu`, models | HIP memcpy/2D async; bounded transfer queues; direct GGUF loader uses explicit H2D staged copies or mapped/unmapped ranges |
| `cudaMemcpyBatchAsync`, `cudaMemcpyAttributes`, `cudaMemcpySrcAccessOrderStream` | `src/core/transfer.cu` | No assumed one-to-one HIP batch-copy API; implement a bounded batch descriptor ring issuing async HIP copies on the transfer stream, with completion/error tracking; verify throughput and WDDM behavior |
| `cudaMemcpyKind` hosts-to/from/device, `cudaMemcpyDefault` | artifact/core/models | Explicit direction per copy; no pointer-attribute magic assumptions |

### 4.3 Graphs, launches, shared memory, occupancy, cooperative, TMA/PDL

| Fresh CUDA API / symbol | Main fresh locations | RDNA2 handling / status |
|---|---|---|
| `cudaStreamBeginCapture`, `cudaStreamEndCapture`, `cudaStreamGetCaptureInfo`, `cudaStreamUpdateCaptureDependencies`, `cudaStreamSetCaptureDependencies` | `src/core/decode_graph.cpp` | HIP stream capture; verify capture-info/dependency APIs available in ROCm 10.x; if child-graph dependency patching is missing, use standalone captured section graphs or eager replay |
| `cudaGraphAddChildGraphNode`, `cudaGraphExecChildGraphNodeSetParams` | `src/core/decode_graph.cpp` | HIP child graph support to probe; otherwise flatten/inline or eager replay |
| `cudaGraphInstantiate`, `cudaGraphExecUpdate`, `cudaGraphExecUpdateResultInfo`, `cudaGraphLaunch`, `cudaGraphUpload`, `cudaGraphDestroy`, `cudaGraphExecDestroy` | `src/core/decode_graph.cpp` | HIP graph instantiate/exec/update/launch; verify update semantics and error reporting |
| `cudaGraphGetNodes`, `cudaGraphGetRootNodes`, `cudaGraphNodeGetType`, `cudaGraphNodeGetDependentNodes`, `cudaGraphNodeSetEnabled`, `cudaKernelNodeParams`, `cudaGraphKernelNodeGetParams/GetAttribute`, `cudaGraphKernelNodeSetParams` | `src/core/decode_graph.cpp` | Exact node inspection may be limited on HIP; design RDNA2 decode path so host-visible node bookkeeping does not depend on CUDA node-query quirks; test selective enable/disable |
| `cudaGraphKernelNodeAttributeCooperative`, `cudaKernelNodeAttributeCooperative`, `cudaGraphEdgeData` | `src/core/decode_graph.cpp` | Cooperative nodes/graph attributes are CUDA-specific; RDNA2 lightweight kernels should not be cooperative; reject/omit cooperative node paths |
| `cudaLaunchKernel`, `cudaLaunchKernelEx`, `cudaLaunchConfig_t`, `cudaLaunchAttribute` | ops/common launch helpers, target kernels | HIP launches; PDL/cluster launch attributes are removed/emulated as plain stream launches (no hidden behavior change); launch config validates LDS <= 64 KiB |
| `cudaFuncSetAttribute` (`MaxDynamicSharedMemorySize`), `cudaFuncGetAttributes` | ops/linear, gated_delta_net, etc. | HIP equivalents; cap dynamic LDS at 64 KiB; expose per-kernel VGPR/SGPR/scratch/occupancy audit |
| `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, `cudaOccupancyMaxActiveClusters` | ops/linear_attention, mhc | Occupancy API supported for blocks on HIP; clusters absent -> routes requiring clusters are unavailable on RDNA2 |
| `cudaGetLastError`, `cudaPeekAtLastError`, `cudaGetErrorName`, `cudaGetErrorString` | core/artifact/ops (`cudaGetLastError` in 243 files) | HIP error names/strings; backend-specific error context (grid/block/dynamic LDS) |
| `cudaGridDependencySynchronize`, `cudaTriggerProgrammaticLaunchCompletion`, `cudaLaunchAttributeProgrammaticStreamSerialization` | `src/core/pdl.cuh`, mhc/softmax_attention routes | No PDL on RDNA2: replace with ordinary stream-ordered launches (producer completes before consumer starts). Keep semantics, accept lost PDL overlap; only implement fused alternatives where measured |
| `cudaLaunchCooperativeKernel` | `src/distributed/communication/native/collective.cu` | gfx1031 reports no cooperative launch; single-GPU path has no grid sync. Distributed collective path is a future/unsupported target |
| `cuTensorMapEncodeTiled`, `CUtensorMap`, `cuGetErrorName` | TMA pipelines in linear/gated_residual/dynamic_grouped_conv/softmax_attention | No TMA/tensor maps. Replace 2D/3D/4D tiled async loads with direct-to-LDS `BUFFER_LOAD_DWORD ... lds` + explicit sync, or register vector loads + `DS_WRITE_*` staging; use 64-bank swizzles and LDS budgets <= 64 KiB |
| `cudaMemcpyBatchAsync` (also see 4.2) | `src/core/transfer.cu` | Bounded batch ring on transfer stream |

## 5. PTX inline assembly / intrinsics mapping

Fresh source contains ~71 files with ~178 `asm` blocks and ~70 distinct real PTX mnemonics/forms,
concentrated in target kernels and shared CUDA helpers. Below are the constructs that matter for
porting, plus the intrinsics used widely.

### 5.1 Matrix/tensor core instructions -> RDNA2 matrix substitutes

RDNA2 has no matrix instructions. Replace each fragment-layout MMA route with wave32-native
dot/packed-math microkernels; never emulate `mma.sync` fragments or use `ldmatrix` emulation.

| Fresh PTX / construct | Where in fresh tree | Native RDNA2 replacement (proposed) |
|---|---|---|
| `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` | `ops/common/cuda/mma.cuh`, linear BF16/attention/GEMM routes | No BF16 dot instruction. Widen BF16 pairs to FP32 exactly (bit shift/width ops) and use FP32 FMA or `V_FMA_MIX_F32` where operands fit FP16; if an explicitly qualified FP16 route is used, convert to FP16 with range handling and use `V_DOT2_F32_F16`/`V_FMA_MIX_F32`. Keep exact-range fallback. |
| `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` | `mma.cuh`, BF16/FP16 linear/attention | `V_DOT2_F32_F16`/`V_DOT2C_F32_F16` (`fdot2_f16_f16`/`fdot2`, verified) + `V_FMA_MIX_F32` (baseline pattern verified; OPSEL/NEG probe) + verified packed forms `V_PK_FMA_F16`/`V_PK_MAX_F16` (other packed forms documented-only/probe); tile in registers/LDS, no fragment layout constraint. Caveat: dot2 rounding differs from serialized FMA; qualify against oracle and keep exact op boundary where required. |
| `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` | `mma.cuh` INT8 routes/MoE | `sdot4`/`udot4` -> `V_DOT4_I32_I8`/`V_DOT4_U32_U8` (verified via builtins `v_dot4c_i32_i8`, `v_dot4_u32_u8`); accumulate INT32 per K-group, apply scales in FP32 per contract |
| FP8 block-scale/fp8 MMA (`kind::mxf8f6f4...e4m3...ue8m0`) | `mma.cuh`, FP8/MXFP8 linear/moe | No FP8 hardware. Software FP8 decode to FP16/FP32 or integer (explicit precision policy) then dot2/dot4; decode scales per block. Do not claim speed without measured route |
| NVFP4 MMA (`kind::mxf4nvf4...e2m1...ue4m3`) | `mma.cuh`, NVFP4 linear/moe/attention | No FP4 hardware. Software E2M1 decode plus block scale then FP16/FP32 dot or packed INT4 dot8 if activation quant policy permits; explicit qualification |
| TF32 `mma.sync...tf32` | `mma.cuh` | No TF32 hardware. Use FP32 FMA/FP16 dot2 if accuracy contract allows; otherwise FP32 FMA path |
| `ldmatrix.sync.aligned.m8n8.x2/x4[.trans].shared.b16` | `mma.cuh` + 103 files (linear, attention, gated delta net, etc.) | Replace with wave32 layouts and native LDS access: `DS_READ_B32/B64/B96/B128`, `DS_READ_U16/I16`, `DS_WRITE_*`, bank-conflict-free swizzles; use `DS_SWIZZLE_B32`/`DS_PERMUTE`/`DS_BPERMUTE`/`V_PERMLANE16_X16`/DPP for lane redistribution. No assumed `DS_READ_TR` |
| `ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8` | target attention/quant route | Software byte/nibble packing with `V_PERM_B32`/permutes + integer dot4/dot8 |
| `movmatrix.sync.aligned.m8n8.trans.b16` | gated_delta_net chunk recurrence | `V_PERMLANE16_B32`/DPP/DS swizzle/register transpose, or design head/state layout to avoid transpose |
| `wmma`-named paths | `ops/moe/swiglu/kernel/bf16_down.cuh` (only occurrence in file names/mentions) | No WMMA; route to native dot microkernels |
| `fma.rn.f32.bf16` | BF16 kernels | RDNA2 has no native BF16 FMA form in this clang path: widen BF16 to FP32 bit-exact then FMA, or FP16 qualified path (`V_FMA_MIX_F32` / packed) |
| `mul.rn.bf16x2`, `sub.rn.bf16x2` | BF16 epilogues | Widen + FP32/packed FP16 math; explicit BF16 rounding boundary at store |
| `fma.rn.f32.f16`, `mul.rn.f16x2` | FP16 math | `V_FMA_MIX_F32`, `V_DOT2_F32_F16`, `V_PK_FMA_F16`/`V_PK_MUL_F16`; verify operand lane ordering with SASS probes |

### 5.2 Data movement, shared memory, pipeline, cache hints, barriers

| Fresh PTX / intrinsic | Where | RDNA2 mapping / status |
|---|---|---|
| `cp.async.ca/cg.shared.global`, `cp.async.commit_group`, `cp.async.wait_group`, `L2::cache_hint` | `ops/common/cuda/pipeline.cuh` and linear/quant/attention routes | No cp.async; native direct-to-LDS MUBUF `__builtin_amdgcn_raw_ptr_buffer_load_lds` (`BUFFER_LOAD_* ... lds`, verified; RDNA2 supports 1/2/4 bytes per lane, not 16B bulk) or synchronous vector global loads + `DS_WRITE_*`; manage `S_WAITCNT`/barriers and LDS <= 64 KiB |
| `cp.async.bulk.tensor.*`, `cp.async.bulk.prefetch.tensor.*` | `pipeline.cuh`, TMA kernels (BF16/FP8/MXFP8/NVFP4/Q4/Q5/Q6/Q8, gated_residual, dynamic_grouped_conv, attention) | No TMA. Stage tiles via direct-to-LDS buffer loads with explicit descriptors/bounds and cache policy, or vector VGPR loads + LDS stores; prefetch via scheduler/cache hints where useful |
| `mbarrier.init/arrive/expect_tx/try_wait.parity`, `fence.mbarrier_init.release.cluster` | `pipeline.cuh`, TMA pipelines (26 files) | No mbarrier/TMA transaction barriers. Use `S_BARRIER`/`s_waitcnt` + LDS/global fences (`__syncthreads`/`__syncwarp`/fence builtins) and explicit tile readiness; cluster fence is meaningless on single-GPU RDNA2 |
| `setmaxnreg.dec/inc.sync.aligned.u32` | NVFP4 linear/MoE/attention warp-specialized routes | Not available on RDNA2; design uniform/simple control flow and tune VGPR via launch bounds/compile flags and measured occupancy |
| `bar.sync`, `barrier.sync`, `__syncthreads*`, `__syncwarp` | many kernels | `s_barrier`/workgroup barriers through HIP; verify named/partial barrier semantics if used; wave32 lockstep assumptions must not replace required memory fences |
| `ld.global.cg.v4.u32`, `ld.global.cs.v4.u32`, `ld.global.nc.*`, `__ldg/__ldcg`, `st.global.cs.*`, `prefetch.global.L2`, `createpolicy.fractional.L2::evict_first/last` | ops/common/cuda/memory.cuh, GEMM/quant kernels | RDNA2 native MUBUF/global cache policies GLC/DLC/SLC (documented; implement and measure). Streaming weight reads should avoid L1/L2 pollution where beneficial; retain KV/state/scales in cache. Verify generated load forms and policy bits with probes; SLC/DLC exact mapping needs testing on Windows WDDM |
| `__cvta_generic_to_shared`, `smem_addr`, `ld.shared.*`, `st.shared.*` | all tiled kernels | HIP LDS pointers/`address_space(3)`; `DS_READ*`/`DS_WRITE*`; remember LDS is per-workgroup 64 KiB |
| `red.global.add.v4.f32` | split-K/reduction epilogues | Native global atomics/vector add reduction or deterministic partials + combine kernel (prefer partials where parity/determinism matters) |
| `ex2.approx.ftz.f32`, `ex2.approx.f32`, `rcp.approx.ftz.f32`, `rsqrt.approx.ftz.f32`, `tanh.approx.f32` | normalization/activation/attention/sampling | Native `v_exp_f32`, `v_rcp_f32`, `v_rsqrt_f32`, `v_tanh_f32` via compiler/intrinsics; verify SASS and accuracy against contract |
| `cvt.rn.bf16x2.f32`, `cvt.rn.f16x2.f32`, BF16/FP16 conversions | quantization/norm/attention | Native conversion instructions via HIP `__float2bfloat162_rn`/`__floats2half2_rn`; BF16 host/device round-trip verified exact on this toolchain |
| `cvt.rn.satfinite.e2m1x2.f32`, `cvt.rn.bf16x2.e4m3x2`, `cvt.rn.bf16x2.e2m1x2`, `cvt.rn.f16x2.e4m3x2`, `cvt.rn.f16x2.e2m1x2`, `cvt.rn.bf16x2.e2m1x2`, `cvt.u8.u32` | FP8/FP4 quant/dequant helpers | No hardware FP8/FP4 conversion; software bit-exact codecs verified against GGUF/artifact reference. Keep exact codec contracts |
| `__dp4a` / integer dot builtins | quantization/INT8/MoE | Signed: `__builtin_amdgcn_sdot4` -> `v_dot4c_i32_i8` (verified). Unsigned: `__builtin_amdgcn_udot4` -> `v_dot4_u32_u8` (verified; ensure unsigned route uses `udot4`, not `sdot4`). INT4 packed nibbles: `sdot8/udot8` -> `v_dot8_i32_i4`/`v_dot8_u32_u4` (verified). `V_DOT2_I32_I16/U32_U16` documented, verify with probe |
| `__shfl_sync`, `__shfl_up/down/xor_sync` (~320 occurrences), `__ballot_sync`, `__activemask` | many kernels | Wave32 lane exchange via DPP (`mov_dpp`), `DS_SWIZZLE_B32`, `DS_PERMUTE_B32`/`DS_BPERMUTE_B32`, `V_PERMLANE16_B32`/`V_PERMLANEX16_B32`, `V_PERM_B32`; compiler/HIP shfl lowers via DS bpermute but may add mask checks; replace proven full-wave patterns with direct native ops. Do not blindly ignore partial-mask divergence |
| `__syncthreads_or`, `__syncthreads_and`, `__syncthreads_count`, `__ballot_sync` -> masks | reductions/MoE/attention | `v_cmp` + EXEC/VCC + `V_MBCNT_LO_U32_B32`/`_HI` (verified) and native reductions; keep deterministic reduction order where contract requires |
| `0xffffffff`/`__activemask()` masks | warp ops | Wave32 full mask is valid; audit any code assuming 64-lane wave or cross-half behavior |
| `__trap()` | guards | `__builtin_trap`/debug trap equivalent; preserve error reporting |

### 5.3 Fresh intrinsics/headers to replace explicitly

- `#include <cuda_runtime.h>` (60 files), `<cuda_bf16.h>` (144), `<cuda_fp16.h>` (26),
  `<cuda_fp8.h>` (9), `<cuda_fp4.h>` (1), `<cuda.h>` (11), `<cuda_pipeline.h>` (1),
  `<cooperative_groups.h>` (10), `<cub/...>` (11), `<mma.h>` (1) — fresh source is deep CUDA.
- The new RDNA2 backend must define its own native headers/wrappers (for example
  `rdna2/primitive.cuh`, `rdna2/lds.cuh`, `rdna2/cache.cuh`) and its own kernel sources; do **not**
  recreate the old `hip_compat/` shadow-CUDA layer for backend code. Host-side product/frontend
  code that is CUDA-free stays portable.

## 6. Fresh NInfer component/function mapping

| Fresh component / paths | Current CUDA/implementation | RDNA2 target design / work |
|---|---|---|
| `src/runtime/engine`, `src/runtime/executor` | Model-agnostic request/executor contracts; `LocalExecutor<Qwen35>`, `DistributedExecutor` | Keep logical contracts and request/decision/commit flow. `LocalExecutor` talks to a backend-neutral `RankProgram`; device timing/resource observations hook HIP events/queries. Distributed ranks/NCCL are out of initial scope (single RX 6700 XT) |
| `src/models/qwen3_5` (`TextRun`, `attention`, `gdn`, `dense_mlp`, `program/*`, `session/*`, `load/*`) | 54 `.cpp`/`runtime_types.h`; calls public Ops with `CudaExecutionView` and workspace `MemoryArena` | Replace execution view with backend-neutral device/stream view (or RDNA2 view) while keeping `TextRun` math/update/fusion order and Op contracts; build Qwen3.5-2B GGUF binding + direct parameter tables first |
| `src/models/qwen4`, `glm5next`, `inkling2` | Host execution/session code composing Ops | Future: reuse same backend Ops as routes exist; no RDNA2 support claim yet |
| `src/models/common` | Context/KV helpers, MoE offload, sampling, graph preparation, shared execution | Port backend-neutral helpers; adapt device-only pieces (KV storage/graph/copy) to HIP/RDNA2 |
| `src/core/device.*`, `buffer.*`, `transfer.*`, `decode_graph.*`, `tensor.*`, `arena.*`, `weight*`, `paged_kv_cache.*`, `linear_attention_state.*`, `expert_cache.*` | CUDA streams/events/graphs/allocations, tensor descriptors, workspace, weights, caches | New RDNA2 core backend: HIP device/stream/event/graph, bounded pinned staging, workspace allocator, tensor/weight binding, KV/state storage, WDDM-safe copy/event paths; keep public `ninfer` headers/contracts where backend-neutral |
| `src/artifact` (24 files) | `.ninfer` artifact schema/reader/binder/materializer, QType/format/layout tables | Keep artifact path working as reference/fallback; add direct GGUF provider with its own schema/metadata/tensor directory/block decoders and model binding into the same logical parameter descriptors |
| `src/ops/linear` (355 `.cu`, 158 `.cuh`, 60 `.cpp`, 71 `.h`) | Target-split BF16/FP8/FP8-block/MXFP8/NVFP4/Q4/Q5/Q6/Q8 kernels: GEMV/GEMM/sliced-K MMA/TMA/register-B/rowsplit, fused linear_add/swiglu/pair/projection epilogues, top-k/head | Highest priority native kernels. Build RDNA2 GEMV (T=1), tiled GEMM (prefill T>1), quantized dot4/dot8/dot4+dot2 routes, packed folded-ternary direct GGUF route; fuse epilogues/residual/SwiGLU/projection groups; selectors by `(format, N, K, T, policy)` |
| `src/ops/softmax_attention` (36 `.cu`, 87 `.cuh`, 33 `.cpp`, 53 `.h`) | Causal/noncausal/context-query paged KV attention; tiled MMA, quantized cache formats, split-KV, context buckets, graph profiles | Native wave32 prompt tiled attention + decode split-KV attention + KV append; use QK/PV dot2/int-dot microkernels, LDS <= 64 KiB, GQA grouping (2B: 8 Q / 2 KV heads), DPP/DS reductions/online softmax, cache policy for KV |
| `src/ops/linear_attention` (59 `.cu`, GDN/KDA) | GDN control projections, input proj+conv, chunked recurrence, gated RMSNorm/SiLU, replay records, KDA | Native GDN control/projection/conv/recurrence kernels using FP32 state, packed FP16/FP32 math, DPP reductions; preserve state/conversion boundaries; 18/24 layers of 2B are GDN |
| `src/ops/moe` (37 `.cu`, 46 `.cuh`, 65 `.cpp`, 39 `.h`) | Router/grouped GEMM/block-scaled NVFP4/FP8/BF16 SwiGLU/expert offload | Not needed for dense 2B first; later native INT4/INT8/BF16 routed expert kernels + token compaction via ballot/`V_MBCNT`, no matrix cores |
| `src/ops/gated_residual` (12 `.cu`), `mhc` (1 `.cu`, 15 `.cuh`), `ple`, `block_attn_res`, `dynamic_grouped_conv` | Specialized model ops with TMA/MMA/cluster/warp-specialized routes | Port only when a target model requires them; each needs its own native route/oracle; do not fake with emulation |
| Other ops (`normalization`, `rope`, `elementwise`, `embedding`, `indexing`, `kv_cache`, `reduction`, `sampling`, `sequence`, `short_conv`, `loop_message`, `collective`) | Elementwise/reduction/embedding/sampling/quant codecs and KV codecs | Straightforward native ports: packed FP16/FP32 math, native `ex2/rsqrt/tanh`, DPP reductions, vector loads; keep exact codecs and sampling/grammar contracts; `collective` multi-rank out of initial scope |
| `src/ops/quant` helpers (`fp8.cuh`, `nvfp4.cuh`, `integer.cuh`, `csf32.cuh`) | Software or hardware-PTX FP8/FP4/quant helpers | Reimplement software codecs directly over RDNA2 integer/packed FP16 ops; verify exactness against CPU/oracle; no unsupported instructions |
| `src/distributed` | NCCL/collective and native cooperative launch | Out of scope for single-GPU RX 6700 XT initial delivery; do not link/hard-require NCCL on Windows |
| `src/serve`, `src/product`, `src/text`, `src/media`, `src/artifact` host parts | Host protocols/frontend/media/artifact parsing | Mostly portable host code; direct GGUF path adds a host reader + tokenizer/template source; media optional in initial text-only delivery |

## 7. RDNA2 ISA / extension-set evaluation for AI inference

The RDNA2 manual has hundreds of opcodes/variants (graphics, interpolation, media, memory
formats, etc.), not 1000+ independently useful ML extensions. Only a small verified subset moves
inference; the rest is either irrelevant graphics surface or unavailable on gfx1031. The table
below evaluates the inference-relevant categories and states verification status.

### 7.1 Wave, control, scalar state

| Capability | RDNA2 detail / ISA anchor | Status on gfx1031 | AI inference use |
|---|---|---|---|
| Wave32 | RDNA2 native width; gfx1031 HIP warp = 32 | Verified by device query / compilation | All reductions, softmax, MoE masks, warp-tiled kernels target 32 lanes |
| EXEC/VCC masks, ballot, `V_MBCNT_LO/HI_U32_B32` | Per-lane execute/compare masks; `v_mbcnt` documented | `mbcnt` builtin emitted native instruction (verified); ballot/masks standard HIP lowering | Predicated loops, token compaction for MoE, masks, prefix counts, index generation |
| Scalar ALU / SGPRs / scalar memory | First-class scalar unit, scalar memory cache; VALU takes SGPR/literal operands directly | Available through compiler; inspect SGPR usage | Pointers, strides, loop counters, quant block scales, descriptors kept out of VGPRs to raise occupancy |
| `S_CLAUSE` / `S_WAITCNT` VMCNT/VSCNT/LGKMCNT | Hand-scheduling clauses and separate wait counters in ISA | Documented; compiler emits `s_waitcnt`; explicit inline-asm scheduling proposed for hot loops | Latency hiding in GEMV/attention; explicit waits around LDS/global loads |
| Branch/loop scalar control | SALU handles control flow | Available | Uniform layer/row/tile loops |
| Wave64 | ISA describes both wave32/wave64 hardware generally; gfx1031 target/HIP wave32 | Not a usable option here (absent as compiled target choice) | Rejected; do not design 64-lane reductions |

### 7.2 Vector ALU, packed FP16/FP32, lane exchange

| Capability | RDNA2 native instruction | Status | AI inference use / caveat |
|---|---|---|---|
| FP32 FMA / integer ALU | VOP1/VOP2/VOP3/VOP3P/VOPC families | Verified via ordinary compiled kernels/SASS inspection | Norms, RoPE, exp/sigmoid/softmax, GDN state, sampling, fallback exact paths |
| FP16 dot2 -> FP32 | `V_DOT2_F32_F16`, `V_DOT2C_F32_F16` | Verified (`fdot2_f16_f16` emits dot2; `fdot2` emits dot2c) | Core FP16 GEMM/GEMV/attention QK/PV/GDN matvec substitute for MMA. Rounding differs from serialized FMA: qualify per op; no BF16 dot2 |
| Mixed FP16*FP16 + FP32 FMA | `V_FMA_MIX_F32` | Documented; compiler can emit for mixed FMA patterns; add explicit probe before hot use | Accumulate FP16 operands into FP32 without conversion instructions; epilogues/attention/GDN |
| Packed FP16 arithmetic | `V_PK_FMA_F16`, `V_PK_ADD_F16`, `V_PK_MUL_F16`, `V_PK_MAX_F16`, `V_PK_MIN_F16` (verified forms: `__hfma2` -> `v_pk_fma_f16`, half2 max via `__builtin_elementwise_max` -> `v_pk_max_f16`; other packed integer/min forms documented-only/probe; avoid scalarized half min/max) | Packed elementwise/max/scale/gate/epilogue ops where the contract permits; FP32 accumulation remains mandatory for softmax sums, RMSNorm, GDN recurrence, attention QK/PV accumulators and weight-scale combines; never use packed-FP16 accumulation for contract reductions |
| Integer dot4 (dp4a) | `V_DOT4_I32_I8`, `V_DOT4C_I32_I8`, `V_DOT4_U32_U8` | `sdot4`/`udot4` builtins verified (`v_dot4c_i32_i8`, `v_dot4_u32_u8`); mixed-sign `sudot4` rejected by clang | INT8/Q8/W8A8 GEMM, token routing, quantized projections; scales applied per block in FP32 |
| Integer dot8 (4-bit) | `V_DOT8_I32_I4`, `V_DOT8_U32_U4` | `sdot8`/`udot8` builtins verified (`v_dot8_i32_i4`, `v_dot8_u32_u4`); `sudot8` rejected | Only for genuinely nibble-packed INT4 weights with explicit int4 activation policy (`AllowA4`, currently absent/unqualified) after unpack and A4 oracle qualification; PTQ1_0 (5 base-3 trits/byte) and PQ2_0 (2-bit) are not default V_DOT8 inputs; no speed claim until measured/traced |
| Integer dot2 (16-bit) | `V_DOT2_I32_I16`, `V_DOT2_U32_U16` | Documented; not yet probed in backend | 16-bit quant/control accumulations where useful |
| Packed 16-bit integer ops | Packed add/min/max/shift/compare forms in VOP3P | Documented, compiler-lowered where patterns match | Quant packing/unpacking, clamp, scale/zero-point math |
| Byte permute | `V_PERM_B32` / `__builtin_amdgcn_perm` | Verified byte-exact | Unpack ternary/PQ2/Q4/Q8 bytes, PTX `prmt`-style byte selects, codec transforms |
| DPP8/DPP16 | DPP operand modifier on VALU (`mov_dpp`, etc.) | `mov_dpp` -> `v_mov_b32_dpp` (verified) | Quad/row broadcasts in dot microkernels, reductions, avoiding explicit shuffles |
| `V_PERMLANE16_B32` / `V_PERMLANEX16_B32` | 16-lane row/quad crossbar | Builtin exists (verified emission in prior probe; confirm 6-arg order before use) | Lane grouping, 16-lane transpose/reduction for tile fragments and attention rows |
| `DS_SWIZZLE_B32` | LDS-lane-index swizzle/broadcast | `ds_swizzle` verified | Warp reduction broadcast, pattern exchanges without register-indexed shuffles |
| `DS_PERMUTE_B32` / `DS_BPERMUTE_B32` | Arbitrary 32-lane permute through DS crossbar | `ds_bpermute` verified; `ds_permute` documented | Arbitrary gathers/scatters, warp transpose, layout conversion, MoE compaction; prefer DPP/permlane when simpler/faster |
| Conditional select / min/max / bit ops | VOP1/2/3/C | Standard compiler lowering | Elementwise ops, sampling, masks |
| `V_FMA_MIXLO/HI_F16` | Mixed-precision FP16 output forms | Documented; probe if used | Packed conversion/epilogue variants |
| `V_MBCNT`, `V_CVT_F32_U32`, FW conversions | VOP families | Standard compiler lowering; verify emitted form when hot | Indexing, quantization, sampling |

### 7.3 LDS, memory hierarchy, cache policy, async staging

| Capability | RDNA2 detail | Status | AI inference use / caveat |
|---|---|---|---|
| LDS vector/typed reads/writes | `DS_READ_B32/B64/B96/B128`, `DS_READ2_*`, `DS_READ_U8/I8/U16/I16`, `DS_WRITE_*`, `DS_READ_ADDTID_B32`; 64 banks x 4 B | Documented; compiler emits ds_read/ds_write from `address_space(3)` (verified on probe) | Tile staging, attention/GDN/GEMM shared memory, bank-conflict-free layout |
| LDS capacity / allocation modes | 64 KiB/workgroup, 128 KiB/WGP; WGP mode shares full LDS, CU mode splits by CU | Hardware fact | Keep workgroup tiles <= 64 KiB; WGP mode may enable cross-CU sharing within workgroup; 64 KiB cap is the hard per-block budget |
| LDS atomics | 64 integer atomic units per WGP | Documented | Split-K/claim counters, reductions where allowed; prefer partials + combine for deterministic results |
| Global vector loads/stores | `BUFFER_LOAD_*`, `GLOBAL_LOAD_*`, `FLAT_*`: `BUFFER_LOAD_DWORDX4` 16B vector loads etc. | Standard compiler lowering; inspect coalescing/tile layout | Weight/KV/activation streaming, register-tile GEMV, loads for prefill |
| Buffer MUBUF/MTBUF descriptors | Untyped/typed buffer ops with bounds/format, `BUFFER_LOAD_DWORD ... lds` direct-to-LDS; `S_BUFFER_LOAD` scalar buffer loads | Direct-to-LDS verified via `raw_ptr_buffer_load_lds` -> `buffer_load_dword ... lds` (1/2/4 B/lane on RDNA2; not 16B bulk) | Stage reused tiles/KV/Q tiles bypassing VGPRs; descriptor-based row/paged accesses with bounds; direct-to-LDS not automatically best for one-use T=1 weights |
| Direct-to-LDS buffer loads | `__builtin_amdgcn_raw_ptr_buffer_load_lds` / `struct_ptr_buffer_load_lds`: MUBUF destination LDS bit | Verified emission; requires address/descriptor setup, `s_waitcnt`/sync, and LDS budget | Substitute for TMA/`cp.async` in tiled GEMM/attention; measure against register staging |
| Cache policy bits | GLC/DLC/SLC on MUBUF/MTBUF; global cache modifiers; L0 read/write persistence and L2/system coherence policies | Documented in ISA 8.1.10; implemented via builtins/asm proposed + measure | Streaming weights with L1/L2 evict policy; retain KV/state/scales in Infinity Cache; verify exact policy control available in this clang/WDDM |
| Prefetch | Buffer/global prefetch/L2 hints; scalar memory cache | Documented; compiler may emit; explicit prefetch probe proposed | Prefetch next quant block/tile in decode/prefill loops; avoid extra LDS pressure |
| GDS | 64 KiB global data share, 32 banks, 32 atomic units, append/consume hardware | Documented hardware; exposure from HIP/user compute unverified/reserved | Potentially cross-WGP reduction/compaction; do not rely on it until verified accessible; atomic global reductions are the fallback |
| Image/MIMG | Texture/sampler/image ops, possible format conversion | Documented; not useful/needed for dense compute | Not on critical path; no TMA replacement assumption; avoid unless a specific gather/format case is measured |
| TMA / tensor maps | Not present on RDNA2 | Absent | Use direct-to-LDS/vector loads |
| `global_load_async_to_lds` | gfx1250-only builtin | Verified rejected/unavailable on gfx1031 | Absent |
| Async `cp.async`/mbarrier pipeline | CUDA/Blackwell mechanism; no RDNA2 equivalent | Absent | Use direct-to-LDS + explicit waits/sync or double-buffered register/LDS pipeline |

### 7.4 Matrix substitutes and explicit gaps

| Capability | gfx1031 reality | Decision |
|---|---|---|
| WMMA/MFMA/HMMA/tensor core MMA | None | Rejected; matrix tiles are SIMT vector-dot microkernels |
| BF16 dot/FMA hardware | No native BF16 dot in this toolchain (`fdot2_bf16` rejected); BF16 converted/widened | Exact FP32 widen+FMA default; qualified FP16 dot2 fast route with range handling |
| Hardware FP8/FP4/block-scale MMA | None | Software codecs only; no hardware speed claim |
| TF32 MMA | None | FP32 FMA / qualified FP16 dot path |
| Sparsity acceleration | None | Explicit sparse formats via compaction/indexing |
| TMA/tensor maps/mbarrier | None | Direct-to-LDS/vector load + LDS barriers |
| PDL / clusters / cooperative launch | None (`cooperativeLaunch=0`) | Stream order/fused kernels; single-GPU launches only |
| Wave64 | Not a usable target choice | Rejected |

## 8. RDNA2-first inference flow summary and direct-GGUF design

Full design and the three-engine debate are in
[`RDNA2_FIRST_INFERENCE_FLOW.md`](RDNA2_FIRST_INFERENCE_FLOW.md). The mapping that matters for
this function table:

1. **Load GGUF as stored, no `.ninfer` expansion.** For PrismML Ternary-Bonsai-2-2B
   (`429,183,456` bytes; dense Qwen3.5-2B; 24 layers = 18 GDN + 6 full attention; hidden 2048,
   intermediate 6144; 8 Q / 2 KV heads, head_dim 256; GDN 16/16 heads x128; tied head), the stored
   tensors are validated against the GGUF header/tensor list. Projection/token-table/embedding tensors
   use **PTQ1_0** (28-byte block per 128 weights: 24 `qs` staged 5-trit bytes + 2 `qh` tail bytes +
   binary16 scale `d`; `PQ2_0` is 34-byte 2-bit blocks); all 169 small tensors (norms, controls,
   conv, `ssm_a`/`dt_bias`, qk norms, `output_norm`) are stored F32 and consumed as F32 (no
   BF16/F16 tensors). The old stopgap converter materialized a 3.52 GiB BF16 `.ninfer`; the new path
   loads the 429,183,456 B file (409.3 MiB) / 418,184,448 B tensor payload (398.8 MiB) once into
   host RAM and device VRAM and stays resident (only MoE routed experts may be disk-tiered). Fresh
   upstream has no GGUF loader, so this is a new first-class module (host parser + model binding +
   device format + kernels + tests), not a hidden conversion.
2. **Folded 512-wide Hadamard ternary blocks stay folded.** Define `F_512` as the unnormalized
   9-stage Sylvester butterfly and `H_512 = F_512/sqrt(512)`. Projection rows/embeddings are stored
   with `z = w D H_512`; logical row `w = (z H_512) D`. Forward producers emit normalized
   `R(x) = (x D) H_512` (signs D first, 1/sqrt(512) applied once inside producer/FWHT512); folded
   linear/head postscale is `d_f32` only (A16-fast `d_f32*2^-p`; A8 `scale_f32*d_f32` with normalization
   in producer scale). Rotate each activation width once per token/column in FP32 and reuse across
   all projections sharing it (attention Q/K/gate/V or GDN Q/K/V/Z or MLP gate/up share hidden;
   MLP down rotates the 6144 intermediate). Embedding gather runs `F_512` on decoded FP32 row blocks
   then multiplies by `D/sqrt(512)` (equivalently normalized H then D only; H then D, no second
   factor); tied head dots normalized `R(h)` against stored rows directly. Never factor one per-128
   block scale outside the 512 FWHT; a lone basis vector must scale by exactly 1/sqrt(512).
3. **Native kernels per hot Op** (local PTQ1_0 default is A16Only; A8 opt-in via `LinearPolicy::AllowA8`):
   - decode T=1 projections: block-per-lane wave32 GEMV reading stored PTQ1_0 bytes; A16 default uses
     exact FP32 rotation + FP32 FMA (or probe-gated per-32 power-of-two scaled FP16 + 81-entry ternary
     LUT + `V_DOT2_F32_F16` with exact FP32 fallback); A8 opt-in uses per-32 signed q8 with FP32
     scale + exact int32 sum correction (`V_DOT4_I32_I8` on decoded trit bytes); no weight LDS staging;
     no BF16 matrix materialization. `V_DOT8` is not a default PTQ/ternary route; only for genuinely
     nibble-packed INT4 weights with explicit `AllowA4` policy after unpack/qualification.
   - prefill T>1: tiled GEMM-like kernels reusing decoded weights across token columns;
     direct-to-LDS/vector staging within <=64 KiB LDS; 64-bank swizzles; A16/A8 routes as above;
     cache policies to keep a 13.2 MB GDN / 11.5 MB full-attention stored layer working set (plus
     state/workspace) cache-friendly (Infinity Cache retention under streaming is a probe).
   - attention: GQA-grouped prompt tiled attention + decode split-KV over paged KV; default BF16
     Q/K + `FP16_RNE(BF16 input)` V contract with exact widening to FP32 + FP32 FMA/softmax;
     optional range-safe scaled-FP16 dot2 route only after qualification; deterministic fixed-order
     split merge; DPP/DS/permlane reductions; native KV append and ROT4 profile templates; no
     `ldmatrix`/`mma.sync` fragment emulation.
   - GDN: native control projection (primal F32 FMA), conv+SiLU on stored `[C,4]` F32 weights,
     FP32 state recurrence, gated RMSNorm/SiLU, output projection residual fusion; 18/24 layers make
     GDN a primary optimization target.
   - norms/RoPE/activations/sampling/head: fused wave32 kernels using native FP32 and packed
     max/elementwise math, DPP reductions, scalar SGPR metadata; FP32 accumulation is mandatory for
     contract reductions (softmax sums, norms, GDN recurrence, attention accumulators, weight-scale
     combines).
4. **Runtime integration.** Keep Engine/Executor/Session request-decision-commit protocol; adapt
   device/stream/event/graph/transfer to HIP WDDM-safe paths; target behind explicit selector keyed
   by stored format/shape/T/precision policy; no fallback to emulated CUDA/Volta fragments for
   supported routes. Unsupported formats/shapes fail explicitly until qualified.

Rough roofline anchors (to measure, not claims): actual dense payload 418,184,448 B read once at
theoretical 384 GB/s gives 1.089 ms/token weight-only floor (~918 tok/s theoretical, not achievable),
before state/KV/unpack/instruction costs; expected sustained 280-330 GB/s gives ~1.27-1.49 ms floor.
Useful compute is 1.896 GMAC/token including tied head = 3.792 GFLOP/token (layers 1.387 GMAC +
tied head 0.509 GMAC); 24-token prefill is ~91.0 GFLOP if head is computed for all tokens, or ~67.6
GFLOP if head is computed only where the Engine consumes logits (e.g. last token per sequence).
Stored layer weights are 13,222,528 B GDN / 11,487,232 B full-attention (12.6/11.0 MiB) plus
per-layer state/workspace; 26.4 TFLOP/s FP16 vector peak is an upper bound real occupancy will not
reach. Existing old-port baseline for comparison is 24-token prefill ~0.10 s and decode ~44-46
tok/s on the emulation path; the fresh RDNA2 backend has not been built or measured yet.

## 9. Backend architecture, verification gates, instrumentation, current status

Proposed modules in fresh tree:

1. **RDNA2 platform/backend target**: new CMake target/HIP gfx1031 backend, device/stream/event/
   graph/memory adapters, WDDM-safe synchronization, no CUDA shadow headers in backend code.
2. **Native primitive library**: verified wrappers/SASS probes for `fdot2`, `sdot4/udot4`, `sdot8/udot8`, `V_PK_FMA_F16`/`V_PK_MAX_F16` (other packed forms documented-only/probe), `V_FMA_MIX_F32` (baseline pattern verified; OPSEL/NEG variants probe), `V_PERM_B32`, DPP, DS swizzle/permute/bpermute, permlane, `v_mbcnt`, vector loads, direct-to-LDS buffer load, cache policy bits, waits/barriers. Each wrapper gets a compile/SASS probe and execution test on RX 6700 XT.
   `sdot8/udot8`, `V_PK_FMA_F16`/`V_PK_MAX_F16` (verified; other packed forms probe), `V_FMA_MIX_F32`, `V_PERM_B32`, DPP, DS swizzle/permute/bpermute,
   permlane, `v_mbcnt`, vector loads, direct-to-LDS buffer load, cache policy bits, waits/barriers.
   Each wrapper gets a compile/SASS probe and execution test on RX 6700 XT.
3. **GGUF module**: header/KV/tensor-directory parser, PTQ1_0/PQ2_0 and standard GGML block
   decoders, metadata-driven Qwen3.5-2B geometry/binding, folded-row metadata (block size 512,
   sign vectors, inverse-rotated token table, tied output), tokenizer/chat-template sourcing from
   GGUF metadata or explicit sidecar frontend directory, validation against stored header/tensors.
4. **RDNA2 ops/kernels**: native routes for linear/GEMV/GEMM + epilogues, embedding/rotation/head,
   attention, GDN, norms/RoPE/conv, sampling, KV append/state operations; explicit selector and
   workspace-capacity contract per route.
5. **Runtime/Engine adapter**: backend-neutral execution view or RDNA2 view; decode graph replay
   with HIP graphs or replayable eager schedule where graph features are unsupported; direct-GGUF
   model provider; existing artifact path stays unchanged for `.ninfer` targets only, not a fallback for direct-GGUF 2B.
6. **Instrumentation** (required for every performance/correctness change): always-on discoverable
   CLI flag producing per-op trace table (component, ops, %device, device us, idle us, host us),
   per-kernel events (launch count, grid/block, bytes read/written, time), transfers/allocations,
   and instrumentation floor; traps for dispatch/memory/synchronization/allocation/transfer/
   dependency/accuracy/regression; preserved measured baseline and before/after on identical
   workloads with correctness rerun.

Verification gates: primitive SASS/execution tests; independent FP32/FP64/CPU naive oracles for
every op/route and exact oracles for codecs; direct GGUF vs converted-artifact/reference logits and
greedy tokens; tail/non-multiple/block-edge/scale-extreme/NaN-Inf/masked-width cases; WDDM
transfer/event/error tests; kernel microbenchmarks then whole-model prefill/decode at multiple
lengths with per-kernel attribution. Do not claim lossless parity or speed before the relevant
gate runs.

Every GPU test also asserts kernel dispatch count >0 (trace/runtime launch-count audit or deterministic dispatch-table comparison) so skipped or CPU-fallback tests cannot PASS. Benchmark comparisons use in-process warm-up, interleaved A/B rounds, median of per-run medians, and an identical-code noise-floor metric; never compare cold idle-GPU processes. Measure trace-off/on floor with the same method.

Current status (honest):

- Fresh upstream `infer-latest` is clean except the new docs under `docs/rdna2/` (this table,
  CUDA flow, converged RDNA2-first flow, Basalt MoE notes, long-context KV notes). No RDNA2/HIP
  build target or kernels have been implemented in the fresh tree yet; no fresh-tree
  build/test/benchmark has been run.
- Native instruction probes listed as verified were obtained during the earlier old-fork bring-up
  on the same toolchain/card (`clang 24.0.0git`, gfx1031, ROCm 10.x, Windows WDDM). They must be
  rerun/reproduced inside the new backend probe suite before serving as acceptance evidence.
- Old-fork port remains separate in `C:\Users\rr\Desktop\RocmInfer\ninfer-all-RDNA` and is not
  overwritten; its converted 3.78 GB BF16 artifact and `run_model.exe` measurements are reference
  data only, not results of the new backend.

## 10. Rejected and explicitly unverified items

Rejected for the RDNA2 path:

- CUDA shadow-header emulation / PTX translation / Volta `sm_70` fragment emulation.
- Mandatory GGUF-to-`.ninfer` conversion and 3.52 GiB BF16 expansion for GGUF models.
- WMMA/MFMA/tensor-core assumptions; `mma.sync`/`ldmatrix`/`movmatrix` emulation in new kernels.
- `sudot4/sudot8`, `fdot2_bf16`, hardware FP8/FP4/TF32 MMA on gfx1031.
- TMA/tensor maps, `mbarrier`, `cp.async` bulk, PDL, clusters, cooperative launch/grid sync,
  `setmaxnreg`, `global_load_async_to_lds`, wave64.
- Unverified `DS_READ_TR` (does not exist in the RDNA2 ISA list) and unprobed GDS/image-format
  shortcuts on the critical path.

To probe before adopting: exact `V_FMA_MIX_F32` operand/lane lowering in this clang; `V_DOT2_I32_I16/
U32_U16`; `V_PERMLANE16/X16` argument order/emission; cache-policy builtins/asm (GLC/DLC/SLC)
for global/MUBUF loads; direct-to-LDS variants for 2/4-byte lane sizes and synchronization cost;
per-kernel VGPR/SGPR/scratch occupancy with a HIP-safe launch-bounds form; WDDM/HIP behavior of
graphs, external events, batch transfers, mapped host memory and event polling.

## 11. Converged ROCmInfer backend decisions (after the three-engine internal debate)

The final RDNA2-first flow is in [`RDNA2_FIRST_INFERENCE_FLOW.md`](RDNA2_FIRST_INFERENCE_FLOW.md);
supporting notes are [`BASALT_MOE_STREAMING_NOTES.md`](BASALT_MOE_STREAMING_NOTES.md) and
[`LONG_CONTEXT_KV_NOTES.md`](LONG_CONTEXT_KV_NOTES.md).

- **Target/toolchain:** pure native `NINFER_TARGET=rdna2` HIP/ROCm build for `gfx1031`; no CUDA
  Toolkit, CUDA headers/shadow headers, PTX translation or WMMA/Volta emulation in the ROCm build.
  Current tuple: HIP 7.18.26491-24f2d5fc1e / AMD clang 24.0.0git (ROCm 10.3 line; `C:\Rocm10` is
  only a path). Windows CMake/HIP follows MOAT one-clang-driver rules and runtime DLL staging; all
  MOAT RDNA/WDDM traps (64 KiB static+dynamic LDS guard, aligned dynamic LDS, actual-block
  `__launch_bounds__`, non-zeroed allocations, packed builtins, event-query polling, `wall_clock64`,
  `__launch_bounds__`/VGPR/spill metadata) are G0 probes.
- **Dense direct-GGUF:** actual Bonsai file is 429,183,456 B (409.3 MiB), header 10,998,978 B,
  payload 418,184,448 B = 151 PTQ1_0 (411,271,168 B) + 169 F32 (6,913,280 B), no BF16/F16.
  Dense weights load once into host RAM + device VRAM and stay resident. Stored zero-centred norms
  are already `1+w` (`unit_offset=false`); `ssm_norm`/QK norms are direct F32 gains; `ssm_a` is used
  directly as stored negative; `ssm_conv1d.weight` stays stored F32 `[C,4]`; `attn_q` stays
  head-interleaved q/gate by descriptor; gate/up stay separate descriptors; no weight transforms.
  Folded math: forward `R(x)=(xD)H512` (D then H), embedding restore `(zH512)D` (H then D), tied
  head `R(h) * Z^T`, PTQ1_0 28 B/128 values with embedded FP16 scale, exact `Walk` decode.
- **Precision policy:** `LinearPolicy::A16Only` is the default for folded PTQ1 projections; A8/q8
  is explicit opt-in via `--linear-policy allow-a8` / TOML `linear_activation_policy` -> `LinearPolicy::AllowA8`; `AllowA4` rejected until an A4 route exists. A16-exact FP32-FMA folded route is always available; A16-fast
  `LinearPolicy::AllowA8`; `AllowA4` rejected until an A4 route exists. A16-exact FP32-FMA folded
  route is the always-available baseline; A16-fast (power-of-two scaled FP16 activations, 81-entry
  ternary FP16 LUT, `V_DOT2_F32_F16`, exact FP32 fallback) is probe-gated on A16 extreme-range
  oracles. A8 uses FP32 scale + exact int32 sum correction (`{f32 scale,i32 sum}` per 32-slice) and
  `V_DOT4_I32_I8` on decoded trit bytes; separate A16/A8 oracle criteria and accuracy/perf reports;
  no cross-route bitwise equality or artifact bit-parity claims. Default attention/KV uses BF16
  Q/K/V boundaries, BF16 K + `FP16_RNE(BF16 input)` V cache, FP32 FMA/softmax baseline; optional
  range-safe scaled-FP16 dot2 or explicit FP16/ROT4 KV profiles require separate qualification.
- **Kernel rules:** one lane owns whole 128-value PTQ1_0 blocks (no 32-slice split without shared
  staging; seven dword loads/block, never unaligned `dwordx2/x4`); register-only warp FWHT512
  (`ds_bpermute` + sign butterfly, no LDS allocation); no weight LDS staging for PTQ1 GEMV/GEMM;
  GEMV lanes-per-row 8/16 and N=8/16 column tiles are tuning variants; fixed-order reductions, no
  split-K/atomics for PTQ projections; fused producers `norm_rotate_pack`, `swiglu_rotate_pack_6144`,
  `gdn_gate_norm_rotate_pack`, attention merge+gate+rotate; GDN FP32 state (18 MiB) in VGPRs across
  T with measured 512-thread/4-lanes-per-row vs 128-thread/row-per-lane occupancy; decode conv+
  SiLU+history fused; prefill conv uses stored F32 `[C,4]`; attention D256/H8/KV2 GQA group 4,
  deterministic split-KV decode/flash prefill tile within <=64 KiB LDS, no `DS_READ_TR`, 64-bank
  swizzle; graph replay via stable device `StepArgs` + device-written next token/positions + async
  output ring; host StepArgs uploads only at request/prompt/context boundaries and decode-round batch-membership/row-slot rebinding/bucket crossings; zero per-token H2D/sync/alloc with exactly one bounded async output-ring transfer per step (sole permitted steady-state transfer, classified in trace); no persistent/
  cooperative megakernel. Always-compiled CLI `--trace` with per-op/per-kernel grid/block/bytes/
  device-idle-host split, all eight traps, MoE tier counters, instrumentation floor, preserved
  baseline, honest graph timing, correctness rerun after every change.
- **Disk-backed MoE tier (Basalt-adapted, native HIP/ROCm):** dense tensors and shared experts/
  router/norms/attention/GDN/embeddings/head/dense MLP/KV/state stay RAM+VRAM resident; only routed
  expert extents are disk-backed, derived from GGUF tensor metadata with no conversion/repack.
  Tiers: VRAM expert bank/cache with per-layer quotas, admission hysteresis, decayed-usage victims,
  claim caps, non-evicting fetch scratch, side-stream promotions at safe gaps; bounded pinned host
  staging ring/cache with probed WDDM pinning/large-page/registration fallbacks; Windows aligned
  overlapped/random-access IOCP reads (4 KiB alignment, cached-vs-unbuffered NTFS measured,
  fallback); CPU AVX2 worker share with cost-based CPU/GPU split, grouped rows per expert, release-
  fenced combine and placement-rounding reporting vs FP64 oracle; prefill grouping/staging ring with
  lookahead; zero host routing readback on resident fast path, async request ring when misses need
  I/O; deterministic placement/profile save-load given routing history; storage-policy trace proves
  dense never disk-read. Requires a named concrete MoE GGUF target before G7 code.
- **Optional later KV directions:** ROT4 rotated 4-bit KV profile (first implement existing upstream rotated `nvfp4`, `Nvfp4Group16Ue4m3`: 3,072 B/token E2M1 codes + 384 x 1 B UE4M3 scales per 16 values = 3,456 B/token vs default 12,288 B for 2B; 1,048,576 tokens ~3.62 GB vs ~12.88 GB; never alias optional symmetric INT4 per-32 FP16-scale profile; coherence contract for rotation/merge/split/prefix/snapshot/quantize-once paths; byte-for-byte codec test vs upstream; after G4 dense baseline without delaying G4/G7; quality gates before opt-in) and MFlashKV/Strata-inspired native Windows KV disk tier only after G7 (MFlashKV
  `nvfp4`: E2M1+E4M3/16 after D256 Hadamard; coherence contract for rotation/merge/split/prefix/
  snapshot/deterministic quantize-once paths; 3,456 B/token vs 12,288 B FP16 for 2B; quality gates
  before opt-in) and MFlashKV/Strata-inspired native Windows KV disk tier only after G7 (MFlashKV
  itself requires Linux ROCm XIO/RoCEv2 + dedicated NVMe kernel module and sparse-attention model
  co-design; not adopted). Strata 1M benchmark informs prefill-chunk/cache borrow/refill accounting,
  bounded aligned streaming checkpoint writes/atomic publish, learned expert profile persistence,
  and provenance-heavy benchmarking; its RTX 5090 numbers are not RDNA2 evidence.


## 12. Implementation status (2026-12-20)

Implemented in the fresh upstream tree: native RDNA2/HIP `NINFER_TARGET=rdna2` build and direct
GGUF loader (stored PTQ1_0/F32 weights, no mandatory `.ninfer` conversion or BF16 expansion),
A16Only default and opt-in A8 routes, default BF16/FP16 KV attention, GDN fused recurrence,
fused decode projections, multi-warp rotate producers, and always-compiled device-timestamp
`--trace`. Current dense-2B results and the full component map/traps/negative result record are
in `docs/rdna2/DEEP_TRACE_MAP.md`; raw evidence is in `profiles/rdna2/traces/` and
`profiles/rdna2/baselines/`. The trace mechanism is `wall_clock64` slots + per-block 32-bit end
entries with a measured +0.48% prefill / +0.88% decode trace-on floor, replacing the rejected
per-op WDDM event path (24-54 us/event host/device floor). Remaining gaps: CUDA no-regression
compile unavailable here, ROT4 KV / HIP graph / G7 MoE not implemented, direct-to-LDS raw copy
probe reads zeros on this toolchain (ordinary LDS staging used), and quality/perplexity sweeps
for the A16-fast/A8 model-logprob delta remain open.

Streaming GGUF models (non-`qwen35` architectures) now run through `GenericRuntime` on the same
RDNA2 backend: `qwen3moe` (Qwen3-Coder-53B-A3B), `deepseek2` (DeepSeek-Coder-V2-Lite, absorbed
MLA) and `deepseek41` (DeepSeek-V4.1-Flash split 6-shard 191 GB GGUF, hyper-connections, Engram,
compressed/indexer/sparse attention, sparse MoE), plus direct NVFP4 (type 40) and MXFP4 (type 39)
decode. Weights stay in read-only mapped shards and stream through a `vram_weight_cache_mib`
bounded tile cache (default 2048 MiB); host RAM stays model-independent. All `ggml_ops` and
`ds41_ops` kernels carry the same always-compiled timestamp trace, and every logical op has a
trace row; see `docs/rdna2/STREAMING_MODELS.md` for memory evidence, commands, test results,
attribution (Nibbler MIT NVFP4 math; llama.cpp MIT GGUF/DeepSeek-V4.1 references) and remaining
gaps (single-sequence only, no GPU head argmax/grouped MoE jobs yet, DeepSeek-V4.1 verified up to
271-token prompts; long-context candidate path covered by unit selection tests).
