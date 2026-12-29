# RocmInfer Architecture

> **Consolidated reference** — engine architecture, codebase structure, model family
> flowcharts, MoE streaming design, and dataflow graph. Deep-dive source docs are in
> `docs/archive/`.

## 1. Principles

- **Explicit over generic.** No model graphs, no family base classes, no plugin discovery.
  A family's mathematics is written out in full.
- **Flexibility at the seams, rigidity inside.** Backends (rocBLAS/hipBLASLt vs custom
  kernels), drafters and memory tiers are interchangeable interfaces; the arithmetic inside
  a kernel or family is fixed and testable.
- **Every default is measured.** A change that affects speed, memory or correctness lands
  with instrumentation and a before/after comparison.
- **The envelope is the contract.** `--vram-mib` is the process's whole VRAM envelope:
  weights, KV, recurrent/indexer state and scratch are all planned inside it.
- **Per-sequence by construction.** Anything carrying state (KV, GDN, QSA indexer, drafter
  history) is indexed by sequence from the first line of code.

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

## 3. Codebase flowchart

```
apps/cli (rocminfer_cli)
  └─ runtime/engine.cpp: generate_tokens()
       ├─ runtime/gguf_runtime_impl.h: forward_chunk()
       │    ├─ family dispatch (15 families, switch on arch string)
       │    │    ├─ dense_forward_chunk      (llama, qwen2, bitnet, muse)
       │    │    ├─ qwen35d_forward_chunk    (qwen3.5 dense)
       │    │    ├─ qwen35moe_forward_chunk  (qwen3.5-35B MoE + GDN)
       │    │    ├─ qwen3moe_forward_chunk   (qwen3 MoE)
       │    │    ├─ qwen4_forward_chunk      (qwen4 expert, MLA+QSA)
       │    │    ├─ gemma4_forward_chunk     (gemma4 MoE, SWA+global)
       │    │    ├─ flint_forward_chunk      (flint MoE+shared)
       │    │    ├─ inkling_forward_chunk    (inkling2 MoE+v-route)
       │    │    ├─ deepseek2_forward_chunk  (DS v2 MLA+MoE)
       │    │    ├─ deepseek4_forward_chunk  (DS v4 MLA+MoE)
       │    │    ├─ deepseek41_forward_chunk (DS v4.1 MLA+MoE)
       │    │    ├─ laguna_forward_chunk     (laguna sigmoid MoE)
       │    │    ├─ k2_forward_chunk         (k2 horizon RotHostKv+MoE)
       │    │    └─ hy4_forward_chunk        (hy4 flash, 4-stream+MLA+MoE)
       │    │
       │    ├─ per-layer: RMSNorm → attention → PLE → MoE → residual
       │    │    ├─ ops/ggml_ops.hip: 150+ HIP kernels
       │    │    │    ├─ matmul_q8_mmq_kernel    (Q8_0 tiled GEMM, prefill)
       │    │    │    ├─ matmul_decode_kernel    (decode GEMV, T=1)
       │    │    │    ├─ rmsnorm_f32             (RMSNorm)
       │    │    │    ├─ attention kernels       (GQA, MLA, SWA, absorbed)
       │    │    │    ├─ route_sigmoid_topk_kernel (MoE routing)
       │    │    │    ├─ grouped_gate_up_r2_kernel (grouped MoE gate/up)
       │    │    │    ├─ grouped_down_r2_kernel   (grouped MoE down)
       │    │    │    ├─ silu_mul_f32            (SwiGLU activation)
       │    │    │    ├─ trellis_rotate_quant_kernel (Neutrino-2 decode)
       │    │    │    └─ trellis_moe_reduce_kernel (deterministic MoE reduction)
       │    │    │
       │    │    └─ ops/ggml_host.h: CPU kernels (AVX2)
       │    │         ├─ dot_stored_row()        (quantized dot, all formats)
       │    │         ├─ moe_swiglu_host()       (CPU MoE FFN)
       │    │         ├─ dequant_row_host()      (fallback dequant)
       │    │         └─ linear_host()           (CPU linear layer)
       │    │
       │    └─ trace infrastructure:
       │         ├─ trace_begin_kernel / trace_end_kernel (131072-slot ring buffer)
       │         ├─ section timers: sec_attn_ms, sec_moe_ms, sec_ple_ms, sec_hc_ms
       │         └─ ROCMINFER_RDNA2_SECTION_TIMER=1, ROCMINFER_RDNA2_TRACE=1
       │
       └─ text/frontend: tokenizer (SieveTok fast path), chat templates (llama-jinja)
```

## 4. Model family registry

Every family is a directory under `src/families`, registered in one table
(`families/registry.cpp`) mapping the artifact's `general.architecture` string to its config
parser and executor.

| family | arch strings | shape | key mechanisms |
|---|---|---|---|
| **dense** | llama, qwen2, bitnet, muse-glimmer | dense | Q8 GEMM, SWA (muse), QK norm (muse) |
| **qwen35** | qwen35 | dense + GDN | GDN, Prism rotation, dense MLP |
| **qwen35moe** | qwen35moe | MoE + GDN | GDN, MoE (64E/8k), MTP, DFlash2, CPU expert share |
| **qwen3moe** | qwen3moe | MoE | MoE, no GDN |
| **qwen4exp** | qwen4exp | HC streams + QSA + MoE | GDN, QSA, MoE, PLE, MTP, DFlash2, TP |
| **gemma4** | gemma4 | MoE | SWA+global hybrid, per-layer embedding |
| **flint** | flint | MoE | shared expert, dense blocks |
| **inkling2** | inkling2 | MoE | v-route (separate value routing) |
| **deepseek2** | deepseek2 | MLA + MoE | MLA absorption, shared expert |
| **deepseek4** | deepseek4 | MLA + MoE | DS v4, shared expert |
| **deepseek41** | deepseek41 | MLA + MoE | DS v4.1, index heads |
| **laguna** | laguna | MoE | sigmoid-biased routing |
| **k2** | k2 | RotHostKv + MoE | host-backed flat ROT KV |
| **hy4** | hy4 | 4-stream + MLA + MoE | hyper-connections, absorbed MLA, Engram |

A family's directory contains `config.*` (metadata), `layers.*` (parameter binding),
`forward.*` (execution composition) and `capabilities.h` (compile-time capabilities).

## 5. MoE streaming design

The MoE execution path has two implementations — a legacy inline path (live) and a
scaffolded streaming tier (not yet wired):

**Legacy path (live):** `WeightCache` + `run_grouped_moe_layer`/`run_grouped_moe_device`
(11 call sites in `gguf_runtime_impl.h`). Per-layer: D2H route readback → sync → host
grouping → H2D staging → grouped GEMM. This is 60% of decode wall time.

**Streaming tier (scaffolded in `src/moe/`):** active-only, layer-major, non-blocking MoE
execution. Components: `moe_grouped_exec`, `moe_prefill_driver`, `tiered_weight_cache`.
Compiled but zero production call sites — referenced only by `tests/moe/test_moe_streaming.cpp`.

**Bridge features now live:**
- `ROCMINFER_RDNA2_DEVICE_MOE=1` — device-side routing bypasses host grouping
- `ROCMINFER_RDNA2_FATE_PREFETCH=1` — inter-layer expert prefetch (arXiv:2502.12224)
- `ROCMINFER_RDNA2_SAKI=1` — adaptive routing calibration (EMA frequency prediction)

## 6. Memory tiers and the envelope

Three tiers: VRAM (`DeviceBuffer`), pinned host (`PinnedBuffer`), and artifact mapped files
(OS page cache). A fourth tier (disk, `DiskKVCache`) is available for KV overflow.

```
envelope = --vram-mib (or free VRAM - reserve)
weights_resident + kv(max_context, max_sequences) + recurrent_state(max_sequences)
  + indexer_state(max_sequences, max_context) + drafter_state(max_sequences) + scratch
```

Every term is reserved for the configured maximum, never allocated lazily outside the
envelope. The runtime asserts the sum against the envelope at startup.

**KV cache tiers:**
1. VRAM — hot layers, device-resident
2. Host RAM — `RotHostKv` / `KV_HOST` (full-capacity host-backed KV)
3. Disk — `DiskKVCache` (KVFetch cold tier, `ROCMINFER_RDNA2_KVFETCH=1`, Linux only)

## 7. Drafting protocol

All speculative decoding is one protocol with interchangeable drafters:

```
drafter.prepare(seq, context)   → draft tokens for sequence seq
verify(batch rows across seqs)  → one main-model forward for all rows
commit(seq, accepted_rows)      → restore every stateful component of seq
```

Drafter implementations: `mtp`, `dflash2`, `dspark`, `dspine`, `lookup`. Commit iterates
stateful components in fixed order (GDN conv, GDN recurrent, PLE conv, QSA indexer tail,
drafter KV/history).

MTP economics (measured): neutral-to-slower on Qwen4, +57% on Qwen3.6-35B-A3B. Drafting
stays opt-in and per-artifact.

## 8. ROCm library map

Installed under `C:\Rocm10` on Windows. Each is used with a stated role or deliberately unused.

| library | role |
|---|---|
| HIP runtime (`amdhip64`) | execution: streams, events, memory — the only runtime dependency of Core |
| clang/lld from ROCm LLVM | toolchain for C++ and HIP (`-x hip`), no CUDA |
| rocBLAS | dense GEMM backend for prefill (`ROCMINFER_USE_ROCBLAS`) |
| hipBLASLt | alternate dense GEMM backend (`ROCMINFER_USE_HIPBLASLT`) |
| hipCUB/rocPRIM | device reductions, radix selects (`ROCMINFER_USE_HIPCUB`) |
| rocRAND | sampling (`ROCMINFER_USE_ROCRAND`) |
| comgr/hipRTC | optional JIT kernel specialization |
| rocWMMA | **not used** — RDNA2 has no matrix cores |
| MIOpen/hipDNN | **not used** — no convolutions beyond tiny causal short-convs |
| rocFFT/rocSPARSE/rocSOLVER/hipTensor | **not used** |
| rocProfiler/amd-dbgapi | development only |

## 9. Key source files

| file | purpose | size |
|---|---|---|
| `src/runtime/gguf_runtime_impl.h` | Runtime: family dispatch, forward_chunk, WeightCache, MoE paths | ~25000 lines |
| `src/ops/ggml_ops.hip` | HIP kernels: 150+ kernels (matmul, attention, MoE, routing, trellis) | ~20700 lines |
| `src/ops/ggml_kernels.h` | Kernel declarations | ~620 lines |
| `src/ops/ggml_host.h` | CPU kernels: dot_stored_row, moe_swiglu_host, AVX2 dispatch | ~1150 lines |
| `src/runtime/engine.cpp` | Engine: generate_tokens, forward_chunk, graph capture, prefill chunking | — |
| `src/core/device.h` | Device/Stream/Event/DeviceBuffer/PinnedBuffer classes | ~172 lines |
| `src/core/trace.h/.cpp` | TraceSlot ring buffer, section timers | — |
| `tools/bench_kernel.cpp` | Kernel test harness (10 kernel benchmarks, HIP+CPU) | ~524 lines |

## 10. Migration status

The engine migrated from the verified RDNA2 engine (`infer-latest`) in stages:
1. Core — device, stream, buffers ✓
2. Artifact + text frontend — GGUF reader, tokenizer ✓
3. Ops — quant formats, dot kernels ✓
4. KV — codecs, paged pools ✓
5. Families — all 15 families ported ✓
6. Drafting — per-sequence protocol with MTP, DFlash2/DSpark/DSpine ✓
7. Product — CLI and server ✓

> **See also:** `docs/archive/MOE_STREAMING_REDESIGN.md` for the full streaming tier design,
> `docs/archive/CODEBASE_FLOWCHART_AND_HIP_TRACE.md` for the detailed HIP trace flowchart,
> `docs/archive/LLM_COMPONENT_MAP.md` for the component dependency map.
