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
cmake --build build -j
```

## Test

```
build/rocminfer_test_device.exe
```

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
