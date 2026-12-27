# RocmInfer

AMD-native LLM inference engine for ROCm/HIP on RDNA2-class GPUs (developed on
the RX 6700 XT, gfx1031). C++20 + HIP, built with the ROCm LLVM toolchain.

This is a from-scratch codebase. The verified behavior of the earlier RDNA2
engine is the source of truth for what gets migrated, and every stage is
verified before the next one is merged (see `docs/ARCHITECTURE.md`, section 8).

## Build

Requires ROCm (default `C:/Rocm10`), CMake >= 3.24 and Ninja.

```
cmake -S . -B build -G Ninja -DROCM_PATH=C:/Rocm10 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

## Test

```
build/rocminfer_test_device.exe
```

For the complete validation suite:

```powershell
ctest --test-dir build --output-on-failure
```

The suite (21 CTest targets) includes quant dispatch coverage,
matmul and attention oracles, grouped-MoE oracles, trace schema checks, the
gfx1031 SDOT4 GEMV probe, the WGP-local SCMU diagnostic, kernel-policy tests,
MoE streaming tests, and the pure-ROCm source check.

## Layout

```
src/core       device, streams, memory tiers, tracing
src/ops        HIP kernels (quant formats, attention, GDN, MoE, sampling)
src/kv         KV codecs and paged pools
src/artifact   GGUF / .ninfer readers
src/runtime    weight cache, envelope planner, batching, drafting
src/families   one directory per model family, registered in one table
src/text       tokenizer and chat templates
apps           CLI and server
tests          oracles and benchmarks
docs           architecture and design notes
```

## Options

| option | default | meaning |
|---|---|---|
| `ROCM_PATH` | `C:/Rocm10` | ROCm installation root |
| `ROCMINFER_GPU_ARCHS` | `gfx1031` | HIP offload architectures |
| `ROCMINFER_USE_ROCBLAS` | OFF | link rocBLAS for dense GEMM |
| `ROCMINFER_USE_HIPBLASLT` | OFF | link hipBLASLt for dense GEMM |
| `ROCMINFER_USE_HIPCUB` | OFF | hipCUB device reductions |
| `ROCMINFER_USE_ROCRAND` | OFF | rocRAND sampling |
| `ROCMINFER_BUILD_TESTS` | ON | build test executables |

## RDNA2 status

The primary target is an AMD Radeon RX 6700 XT (`gfx1031`) using pure HIP/ROCm.
GGUF weights remain the source of truth: the engine does not require CUDA,
dequantized weight sidecars, or lossy routing changes.

The current verified baseline is **21/21 CTest tests passing**. A sequential
smoke matrix across 13 locally available representative artifacts also passes
with finite greedy IDs and both prefill and decode measurements. The exact
commands, IDs, traces, model-family table, and before/after measurements are
maintained in [`docs/RDNA2_OPTIMIZATION_WORKLOG.md`](docs/RDNA2_OPTIMIZATION_WORKLOG.md);
the complete module/function audit and open-defect list are in
[`FULL_CODE_REVIEW.MD`](FULL_CODE_REVIEW.MD).

The 2026-12-28 pass fixed all four correctness defects from the independent
deep review (Inkling2 pair-scale ordering, DeepSeek4/4.1 per-layer and
shared-expert SwiGLU clamps plus `shared_ff`, IQ2_XS/IQ3_XXS grouped INT8
route truncation beyond 48, and `non_causal` attention propagation), plus the
Release-disabled MoE test assertions, the static-only quant coverage test, the
stale tile2 test environment variable, tile4s K-alignment guards, the
Q4_K_NATIVE/NVFP4 registry mismatches, and several trace accounting defects.
Trace output now records host spans, HIP-event timed transfers, and measured
route synchronization waits.

Qwen3.5-35B-A3B p12/tg16 on this RX 6700 XT with `--vram-mib 8000 --host-mib
30000 --warmup 1 --ids`: **prefill 122.0 tok/s / decode 32.62 tok/s** with
`ROCMINFER_RDNA2_MXFP4_PREFILL=1` (identical 16 greedy IDs across routes), vs
median prefill 92.9 tok/s at `--vram-mib 10000`. The machine-readable dispatch
matrix tool is `build/rocminfer_bench_matmul_dispatch.exe`.

Example smoke run:

```powershell
.\build\rocminfer_run.exe 'E:\Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf' `
  'Write a short story about a robot learning to paint.' `
  --tokens 8 --context 512 --host-mib 8192 --warmup 1 --ids `
  --trace "$env:TEMP\opencode\muse_trace.jsonl"
```

Latest measured results on this RX 6700 XT (one GPU process at a time, 15-second
spacing between benchmark requests):

- **Llama-3.2-1B Q8_0, p28/tg16:** 2424.3 tok/s prefill / 227.96 tok/s decode.
- **Qwen3.5-9B Q4_K_M, p28/tg16:** 312.1 tok/s prefill / 48.51 tok/s decode.
- **Muse-Glimmer-1.5-30B Ora 2.5bpw:** 41.4 tok/s prefill / 18.81 tok/s decode.
- **Qwen3.5-35B-A3B Q4_K_XL, p12/tg100:** 82.4 / 27.96 tok/s baseline;
  91.3 / 34.14 tok/s with the stream-ordered grouped-MoE handoff (identical
  100 greedy IDs). The final default build measured 76.7 / 31.50 tok/s on the
  same case, showing run-to-run WDDM variance.
- **Ornith-1.5-35B-A3B Q4_K_XL:** supported as `qwen35moe`; 60.9 tok/s prefill
  / 29.86 tok/s decode on the 100-token request (stopped after 36 tokens).

RG16 is the production prefill mapping; RG32 is retained only as an explicit
diagnostic override via `ROCMINFER_RDNA2_F16_RG=32`. Multirow decode remains
enabled because disabling it regressed the measured decode rate. Per-batch
grouped-MoE synchronization is deferred by default on the same-stream path;
`ROCMINFER_RDNA2_FORCE_GROUPED_SYNC=1` restores the old wait.
`ROCMINFER_RDNA2_MXFP4_PREFILL=1` opts into the 64x128 FP16-operand MXFP4
multi-token prefill tile; `ROCMINFER_RDNA2_PREFILL_TILE=decode|tile4s|64x128`
is the diagnostic route selector used by the dispatch-matrix benchmark.

### SCMU and synchronization policy

SCMU work follows a hierarchical design rather than attempting to replace GDS
with GWS. The first implemented experiment is diagnostic-only:

```text
tests/ops/test_rdna2_wgp_local_scmu.hip
```

It uses four wave32s in one bounded workgroup, workgroup-local LDS, explicit
local barriers, and a CPU correctness oracle. It does not use GDS, GWS,
cooperative launch, a GPU-wide barrier, or a persistent worker. Its measured
gfx1031 result is recorded as a synthetic diagnostic, not a model throughput
claim. Production dispatch is unchanged until a candidate passes exact
correctness and end-to-end before/after gates.

GDS remains disabled on the Windows/WDDM path. A KFD/Linux GDS implementation
would be a separate platform backend. GWS is a future bounded work-distribution
experiment with an explicit fallback; it is not currently used as a global
synchronization mechanism.

Hy4 is intentionally out of the current validation scope. DeepSeek4.1 remains
an artifact/resource validation gap on this 12 GB WDDM target because the local
six-shard artifact is about 170 GiB. These limitations are documented rather
than represented as successful coverage.
