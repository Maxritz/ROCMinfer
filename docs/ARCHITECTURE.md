# RocmInfer architecture

RocmInfer is an AMD-native LLM inference engine for ROCm/HIP on RDNA2-class GPUs
(developed on the RX 6700 XT, gfx1031). It is organized around explicit
implementations, measured defaults and per-family mechanisms that live in one
ordered place. This document is the authority for the layer boundaries; every
directory in the tree maps to exactly one layer below.

## 1. Principles

- **Explicit over generic.** No model graphs, no family base classes, no plugin
  discovery, no string-driven execution. A family's mathematics is written out.
- **Flexibility at the seams, rigidity inside.** Backends (rocBLAS/hipBLASLt vs
  custom kernels), drafters and memory tiers are interchangeable interfaces;
  the arithmetic inside a kernel or a family is fixed and testable.
- **Every default is measured.** A change that can affect speed, memory or
  correctness lands with its instrumentation and a before/after comparison on
  the same workload.
- **The envelope is the contract.** `--vram-mib` is the process's whole VRAM
  envelope: weights, KV, recurrent/indexer state and scratch are all planned
  inside it. Allocation outside the envelope is a bug, not a tuning choice.
- **Per-sequence by construction.** Anything that carries state (KV, GDN,
  QSA indexer, drafter history) is indexed by sequence from the first line of
  code. A "single-sequence only" shortcut is a defect that must be visible.

## 2. Layers and ownership

| layer | directory | owns | must not |
|---|---|---|---|
| Core | `src/core` | device, streams, events, memory tiers (VRAM/pinned/pageable), tracing, error types | know about models or tensors |
| Ops | `src/ops` | closed mathematical kernels (quant formats, dot products, matmul tiles, attention, GDN, MoE, sampling) | acquire memory or decide placement |
| KV | `src/kv` | KV codecs (BF16/INT8/ROT2-8/KIVI/NVFP4/...), paged pools, per-sequence page tables | know model weights |
| Artifact | `src/artifact` | GGUF and `.ninfer` framing, tensor metadata, materialization | execute kernels |
| Runtime | `src/runtime` | weight cache and planning, the VRAM envelope, batching/scheduling, family dispatch, drafting orchestration | contain family-specific mathematics |
| Families | `src/families` | one directory per family: config interpretation, parameter binding, layer forward composition | acquire media or own transport |
| Frontend | `src/text` | tokenizer, chat templates, tool-call dialects | touch the GPU |
| Product | `apps` | CLI and server, request handling | implement model math |

## 3. ROCm library map

Everything below is installed under `C:/Rocm10`; each is either used with a
stated role or deliberately unused.

| library | role in RocmInfer |
|---|---|
| HIP runtime (`amdhip64`) | execution: streams, events, memory, the only runtime dependency of Core |
| clang / lld from ROCm LLVM | the toolchain for C++ and HIP (`-x hip`), no CUDA anywhere |
| rocBLAS | dense GEMM backend for prefill-shaped matmuls (`ROCMINFER_USE_ROCBLAS`) |
| hipBLASLt | alternate dense GEMM backend, selected per shape when faster (`ROCMINFER_USE_HIPBLASLT`) |
| hipCUB / rocPRIM | device reductions, scans, radix selects: router top-k, sampling, norm reductions (`ROCMINFER_USE_HIPCUB`) |
| rocRAND | sampling (temperature/top-p draws) (`ROCMINFER_USE_ROCRAND`) |
| comgr / hipRTC | optional JIT specialization of kernels by shape at startup, cached on disk |
| rocWMMA | not used: RDNA2 has no matrix cores, so a WMMA fragment path cannot beat the packed-integer dot kernels |
| MIOpen / hipDNN | not used: no convolutions beyond the tiny causal short-convs, which are direct kernels |
| rocFFT / rocSPARSE / rocSOLVER / hipTensor | not used: no FFT, sparse or tensor-contraction workloads in this engine |
| rocProfiler / amd-dbgapi | development only: external profiling and debugging; the engine's own trace is the in-product instrumentation |
| rocDecode | not used: media decoding belongs to the frontend, not the engine |
| hipCCL | reserved for multi-GPU tensor parallelism; single-GPU runs do not link it |
| Tensile / CK | weight-layout references for rocBLAS/hipBLASLt; no direct dependency |

## 4. Families in one ordered place

Every family is a directory under `src/families`, registered in one table
(`families/registry.cpp`) mapping the artifact's `general.architecture` string to
its config parser and executor. Nothing else in the tree may branch on an
architecture string.

The Qwen order is fixed by generation:

| family | arch strings | shape | mechanisms |
|---|---|---|---|
| Qwen3 MoE | `qwen3moe` | MoE, no GDN | MoE |
| Qwen3.5/3.6 dense | `qwen35` | dense + GDN hybrid | GDN, Prism rotation (optional), dense MLP |
| Qwen3.5/3.6 MoE | `qwen35moe` | MoE + GDN hybrid | GDN, MoE, MTP (embedded/companion), DFlash2, CPU expert share |
| Qwen3.8/4 | `qwen4exp` | HC streams, GDN + sparse QSA, MoE, PLE/ngram | GDN, QSA, MoE, PLE, MTP, DFlash2, multi-sequence, TP, pipeline |

A family's directory contains `config.*` (metadata interpretation), `layers.*`
(parameter binding), `forward.*` (execution composition) and `capabilities.h`
(what the family supports, as compile-time constants - not runtime discovery).
Non-Qwen families (Gemma, Flint, Inkling, DeepSeek, Laguna, ...) follow the same
layout in the same table.

## 5. Drafting: one per-sequence protocol

All speculative decoding is one protocol with interchangeable drafters:

```
drafter.prepare(seq, context)        -> draft tokens for sequence seq
verify(batch rows across seqs)      -> one main-model forward for all rows
commit(seq, accepted_rows)          -> restore every stateful component of seq
```

The drafter interface has one implementation per mechanism - `mtp`, `dflash2`,
`dspark`, `dspine`, `lookup` - and the commit step is owned by the runtime, not
the drafter. Commit iterates the sequence's stateful components in a fixed order
(GDN conv, GDN recurrent, PLE conv, QSA indexer tail, drafter KV/history) and
each component exposes `snapshot(row)/restore(row, accepted)`. Because the
protocol takes a sequence id at every entry point, a drafter cannot be
single-sequence by accident; the old "MTP is wired only into the single-sequence
loop" limitation is structurally impossible here.

MTP's economics are measured, not assumed: on this card MTP is neutral to
slower on Qwen3.8/Qwen4 and +57% on Qwen3.6-35B-A3B, so drafting stays opt-in
and per-artifact.

## 6. Memory and the envelope

Three tiers: VRAM (`DeviceBuffer`), pinned host (`PinnedBuffer`) and the
artifact's mapped files (OS page cache). The planner computes, at startup:

```
envelope = --vram-mib (or free VRAM - reserve)
weights_resident + kv(max_context, max_sequences) + recurrent_state(max_sequences)
  + indexer_state(max_sequences, max_context) + drafter_state(max_sequences) + scratch
```

Every term is reserved for the configured maximum, never allocated lazily
outside the envelope - lazy allocation is how multi-sequence state previously
ended up outside VRAM and ran 14x slow. The runtime asserts the sum against the
envelope at startup and reports each term.

## 7. Measurement

The in-product instrumentation is the authority: every kernel records launch
count, grid/block, bytes read/written, and the op table reports device, idle and
host time separately (`ROCMINFER_TRACE=<file>`). Claims in the register require
warm runs, interleaved A/B where the delta is under the measured noise band, and
the same workload for before/after.

## 8. Migration from the verified RDNA2 engine

The engine in `infer-latest` is the source of truth for verified behavior (314
format oracles, measured model results). Migration is staged, each stage
verified before the next:

1. Core (this commit): device, stream, buffers, the first kernel - `rocminfer_test_device` passes.
2. Artifact + text frontend: GGUF reader and tokenizer, verified against the same GGUFs.
3. Ops: quant formats and dot kernels, verified by the format oracle suite.
4. KV: codecs and paged pools, verified by the codec oracles.
5. Families: qwen4exp first (largest surface), then qwen35moe, qwen35, qwen3moe.
6. Drafting: the per-sequence protocol with MTP, then DFlash2/DSpark/DSpine.
7. Product: CLI and server.

No stage is merged with a failing oracle, and no "temporary" single-sequence
shortcut is allowed in any stage.
