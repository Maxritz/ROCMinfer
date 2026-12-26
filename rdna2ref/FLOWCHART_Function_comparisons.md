# FLOWCHART Function Comparisons (RocmInfer vs references)

Date: 2026-12-25  
Scope: RDNA2 ROCm/HIP inference path (`C:\Users\rr\Desktop\RocmInfer-Max`) compared against local reference sources in `C:\Users\rr\Desktop\sources\`:
- `llama.cpp` (confirmed by source)
- `veltra-public` (confirmed by source)
- `basalt` (confirmed by source)
- `Strata` (confirmed by source)

Legend: **CONFIRMED** = observed in source/trace/command output in this session. **INFERRED** = likely from code shape but not fully traced/benchmarked. **NOT MEASURED** = no evidence here.

## 0. Measured baseline (our code)

Model: `C:\Users\rr\.unsloth\.cache\stories260K.gguf` (llama, 260K, F32, gfx1031 RX 6700 XT).

One-shot CLI (cold process, includes first-call overhead):
- `prefill 20.0 tok/s  decode 2030.87 tok/s (6+2)`  (rocminfer_run)

Warm same-process (3 runs, after warmup, prompt 13 tokens, gen 32):
- RocmInfer: prefill **41.6 tok/s** mean (41.1/42.0/41.7), decode **2764 tok/s** mean (2877/2563/2851)

llama.cpp HIP (`llama-bench.exe -m stories260K.gguf -p 13 -n 32 -r 3`, ROCm backend gfx1031):
- prefill pp13 **9633.10 ± 3752.83 tok/s**
- decode tg32 **1453.23 ± 40.15 tok/s**

Delta vs llama.cpp (mean): decode **+90%** (PASS vs +20%). Prefill **-99.6%** (FAIL).

Trace root cause (`trace9.json`, one-shot):
- prefill `gather.dequant_rows` tokens=13 host_ms=310.7762 device_ms=0.00224
- decode  `gather.dequant_rows` tokens=1 host_ms=0.0106/0.0084/0.0027 device_ms~=0.0003

Interpretation (**CONFIRMED**): first-call/cold embedding gather path dominates one-shot prefill; steady-state gather is fast. But overall prefill throughput is still far below llama.cpp for this workload.

## 1. Component flowcharts

### 1.1 Our code (RocmInfer, confirmed)

```mermaid
flowchart TD
  A[CLI rocminfer_run] --> B[engine.cpp load GGUF]
  B --> C[GenericRuntime::build / gguf_runtime_impl.h]
  C --> C1[Parse GGUF + tensor metas]
  C --> C2[Build WeightCache (VRAM budget + host budget)]
  C --> C3[Allocate runtime buffers/streams/trace]
  C --> D[forward(ids,pos0)]
  D --> E{family_kind(arch)}
  E -->|dense/llama/qwen2/bitnet| F[dense_forward_chunk]
  F --> G[lookup_rows_dequant: CPU mmap host_ptr -> memcpy pinned -> H2D -> GPU dequant kernel]
  G --> H[per-layer: rmsnorm + linear + rope/kv + attention + mlp + add]
  H --> I[linear() -> cache.acquire() -> ggml::matmul_f32 kernel]
  H --> J[attention kernels (ggml ops)]
  H --> K[kv store / paged kv]
  D --> L[logits -> sample]
  L --> M[decode loop repeats forward per token]
```

Key confirmed files/symbols:
- `src/runtime/engine.cpp` (engine run, tracing, generate/score path)
- `src/runtime/gguf_runtime_impl.h` (`GenericRuntime`, `lookup_rows_dequant`, `linear`, `dense_forward_chunk`, `forward`)
- `src/ops/ggml_ops.hip` (dequant/matmul/attention kernels)
- `src/core/device.cpp` (HIP alloc/copy/stream; fixed `memcpy_d2d` async honor)

### 1.2 llama.cpp (reference, confirmed by source)

```mermaid
flowchart TD
  A[llama_decode/encode] --> B[build_graph / llm_graph_params]
  B --> C[ggml tensor graph: get_rows(tok_embd)->norm->mul_mat->rope->attn->ffn]
  C --> D[ggml_backend_sched alloc/plan]
  D --> E[graph_compute -> ggml_backend_sched_graph_compute_async]
  E --> F[backend kernels (CUDA/HIP/Vulkan/CPU) execute graph]
  F --> G[outputs/logits readback as needed]
  G --> H[KV cache managed by llama-memory/slots]
```

Confirmed source anchors:
- `src/llama-context.cpp`: `decode()`, `graph_compute()`, `ggml_backend_sched_graph_compute_async`, Hadamard/lookup verification.
- `src/llama-graph.cpp`: uses `ggml_get_rows` for embeddings/experts/latent tables, builds graph nodes.
- `src/llama-model.cpp`: `build_graph()`.

Design property: graph + backend scheduler keeps tensors resident in backend memory; ops are fused/scheduled by ggml backend, not ad-hoc host loops per op.

### 1.3 veltra-public (reference, confirmed by source)

```mermaid
flowchart TD
  A[CPU engine / apex_eagle.h] --> B[mmap/model store + host memory]
  B --> C[embed row lookup (host)]
  C --> D[quantized GEMV/GEMM kernels (i3/nibble/binary) on CPU SIMD]
  D --> E[attention/ffn in CPU path + threadpool]
  E --> F[speculative draft (EAGLE) + verify accept/reject]
  F --> G[decode loop]
```

Confirmed anchors: `engine/apex_eagle.h` (EagleDrafter, host embed, gemm/mat_gemm, nibble/i3 kernels, threadpool, mmap). Veltra is CPU-first; it wins by CPU SIMD kernel quality, memory locality, and speculative decoding - not by GPU.

### 1.4 basalt (reference, confirmed by source)

```mermaid
flowchart TD
  A[bench/program] --> B[model load + expert tiers]
  B --> C[ExpertTier: VRAM slots + RAM/host tiers + copy streams]
  C --> D[prefill/decode kernels (CUDA-focused codebase)]
  D --> E[expert selection -> copy/hydrate -> compute]
  E --> F[async events/streams synchronize at boundaries]
```

Confirmed anchors: `src/core/expert_tier.cpp` (open/allocate slots, host RAM pin/aligned alloc, CUDA streams/events, copy/fetch/transfer logic). Basalt is CUDA-oriented with explicit memory tiering for MoE experts.

### 1.5 Strata (reference, confirmed by source)

```mermaid
flowchart TD
  A[engine + bench kernels] --> B[HIP/CUDA compat layer (hip_compat headers)]
  B --> C[prefill/decode kernels incl. GDN/attention]
  C --> D[chunked recurrence / A-B timed kernels]
  D --> E[cuda/hip events + malloc/copy + sync]
```

Confirmed anchors: `engine/bench/gdn_chunk_bench.cpp` (chunked GDN recurrence benchmark, CUDA events, memcpy/sync), `engine/include/strata/hip_compat/*` (CUDA->HIP compatibility). Strata is measurement-driven and has explicit kernel benches.

## 2. GGUF loader deep dive (line-read evidence)

Our loader (gguf.cpp/mapped_file.cpp): parse is functional (bounds/overlap/split checks). Real defect is contract: runtime does CPU mmap row gather + memcpy + H2D per lookup (lookup_rows_dequant), no device-resident tensor ownership, no multi/parallel tensor reads, no async DMA pipeline. MappedFile::read_at creates an event per call and reads sequentially; prefetch_ranges is only a hint. llama.cpp uses gguf_reader + backend-buffer graph tensors (ggml_get_rows). basalt uses mmap header reader + explicit tier/copy streams. Fix: device-resident embeddings/weights, GPU gather kernel, queued async multi-range reads, double-buffered H2D, and remove CPU hot-path staging.

## 2. Per-component comparison (what is wrong / why stuck)

| Component | Our code (CONFIRMED) | llama.cpp (CONFIRMED) | veltra/basalt/strata (CONFIRMED where noted) | Why we are stuck |
|---|---|---|---|---|
| Execution model | Imperative per-op host loop in `GenericRuntime::forward()` / family chunk functions; manual trace/op scopes. | GGML graph built then executed by backend scheduler (`graph_compute`). | veltra: CPU imperative + threadpool; basalt/strata: kernel/stream oriented. | Hard to fuse/schedule; host-side overhead and per-op synchronization bugs are easy (seen). |
| GGUF loading / tensor access | GGUF parsed; tensors accessed via mmap (`files.at/host_ptr`) and copied into staging/pinned buffers. | ggml loader maps/loads tensors into backend buffers; graph references tensors. | basalt reads GGUF/mmap for expert data; strata similar host staging. | We touch CPU-mapped GGUF in hot paths (embedding gather) instead of device-resident tensor access. |
| Embedding lookup | `lookup_rows_dequant()` does CPU row gather from mmap -> pinned memcpy -> H2D -> dequant kernel per call. Cold first call 310ms; steady 0.008ms (trace). | `ggml_get_rows(tok_embd, tokens)` in graph; runs on backend. | veltra CPU embed row lookup directly in host memory (intended). | CPU/mmap/H2D path is wrong for GPU prefill; cold-start dominates one-shot prefill. Need device-resident embedding + GPU gather kernel. |
| Prefill matmul | `linear()` -> `cache->acquire()` -> `ggml::matmul_f32` (generic). Trace shows small device_ms but not tuned for prefill shapes. | ggml mul_mat with backend-optimized kernels/scheduling; graph batches prompt tokens. | veltra uses tuned CPU GEMV/GEMM variants; strata has kernel benches. | Generic matmul path, unclear tiling/wave32 tuning, no proven prefill GEMM throughput vs HW ceiling. |
| Attention | Generic ggml attention kernels; BF16 KV/FP16 paths present; paged KV exists. | Graph attention ops + backend kernels + KV cache mgmt. | strata has specialized GDN/chunk kernels; basalt expert-tier oriented. | No evidence of RDNA2-tuned prefill attention (LDS, wave32, MFMA-like packing not applicable; but block tiling/occupancy not proven). |
| KV cache | Device buffers / paged KV structures exist. | Mature KV cache/slot mgmt in llama-memory. | basalt has host/device state handling. | Correctness/placement OK not fully proven for multi-seq; perf not measured. |
| Weight residency | `WeightCache` with VRAM/host budgets; `acquire()` for linear. | Backend buffer assignment by scheduler. | basalt explicit VRAM/RAM tiers and async copies. | Good direction, but embedding path bypasses it; host mmap still in hot path. |
| Transfers/sync | HIP streams/events exist; we fixed `memcpy_d2d` async. Trace shows host sync/launch behavior. | Scheduler minimizes sync; async backend compute. | strata/ basalt use explicit streams/events. | Too many sync points historically; one-shot cold init still large; need overlap/warmup strategy. |
| CPU/GPU boundary | Host does row gathering and some staging work. | Host builds graph; GPU executes. | veltra is intentionally CPU. | For GPU target, host-side gather is a design bug. |
| Instrumentation | In-house trace (op/kernel/transfer) - good. | ggml perf/profiling + bench tools. | strata has focused benches. | Need per-kernel ISA/occupancy/bandwidth counters and apples-to-apples bench mode. |

## 3. Why prefill is stuck (evidence-backed)

1. **CONFIRMED**: One-shot prefill is dominated by cold `gather.dequant_rows` (310ms host, 0.002ms device) on first call; decode calls are 0.003-0.011ms. (`trace9.json`)
2. **CONFIRMED**: `lookup_rows_dequant` is CPU mmap row read + memcpy to pinned + H2D + GPU dequant (`src/runtime/gguf_runtime_impl.h`). This is host-driven and bad for GPU prefill.
3. **CONFIRMED**: Despite decode beating llama.cpp (+90%), prefill is -99.6% on the same model in our measured runs. So the gap is prefill-path specific.
4. **INFERRED**: On real dense models, prefill will also be limited by generic `matmul_f32` / attention kernel efficiency and launch/sync overhead; needs measurement.
5. **INFERRED**: llama.cpp wins prefill by graph batching + backend-resident tensors + optimized mul_mat kernels; veltra "beats our GPU" by being CPU-optimized (SIMD GEMV/GEMM + threading + spec decode), not by using our GPU.

## 4. Fix plan (ROCm/RDNA2, prioritized)

### P0 - correctness of measurement (before tuning claims)
- Add in-process warm benchmark mode (warmup N, then measure M) in `rocminfer_run`/bench tool. Report prefill/decode separately, same prompt/gen counts as llama-bench.
- Record GPU name, clocks, driver, HIP version, VRAM, model, prompt tokens, gen tokens.
- Keep existing trace; add per-op GPU time and bytes.

### P0 - embedding/prefill data path (remove CPU from hot path)
- Make embedding table device-resident (upload once into VRAM / WeightCache-managed buffer).
- Implement GPU `gather_dequant_rows` (row_ids device buffer -> gather+dequant kernel) and use it in `lookup_rows_dequant`.
- Remove per-row CPU memcpy/H2D for token rows; only upload row_ids.
- Prewarm HIP kernels at load (tiny dummy dispatch) to avoid first-token 300ms cliff.

### P1 - prefill GEMM/matmul (RDNA2)
- Add prefill-specific matmul path (tiled GEMM) for M>1 tokens; keep GEMV for decode.
- Use wave32-friendly tile sizes, LDS staging, vectorized loads, and avoid per-row global loads.
- Consider rocBLAS/hipBLASLt only for shapes where it wins on RDNA2; keep fallback.
- Measure achieved GB/s/TFLOPs vs 6700XT limits.

### P1 - attention/KV
- Fuse KV write + attention where possible.
- Ensure KV layout is contiguous/coalesced for prefill and decode.
- Verify paged KV overhead; use flat KV for small contexts.

### P1 - GGUF loading / weight residency
- Keep weights device-resident when budget allows; avoid mmap reads during forward.
- Async prefetch for host->device tiered weights (like basalt tier idea) but only when proven.
- Remove repeated metadata/tensor lookup in hot path.

### P2 - MoE (after dense prefill fixed)
- Expert pinning/tiering + async copy overlap (basalt-style), but measured on ROCm.
- Avoid CPU gather; use device-resident routing buffers.

### P2 - graph/dispatch
- Reduce per-op launch overhead (batch/fuse small ops).
- Optional HIP graph capture for steady decode.

## 5. What I changed this session (evidence)

- `src/core/device.cpp`: fixed `memcpy_d2d` to honor `async` (sync when async==false).
- Attempted GPU gather kernel + runtime wiring, but broke untracked `src/ops/ggml_ops.hip`; restored a compatible ggml_ops/ggml_kernels and kept build green. (**This means the GPU gather fix is NOT landed.**)
- Benchmarks/traces captured (commands above).

## 6. Next concrete step

1. Restore canonical `src/ops/ggml_ops.hip` for this tree (or confirm the adapted one is acceptable).
2. Land GPU gather-dequant kernel + runtime wiring safely.
3. Add warm in-process bench mode.
4. Re-run apples-to-apples prefill/decode vs llama.cpp hip on a real dense model and gate on +20%.
