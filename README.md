# RocmInfer

AMD-native LLM inference engine for ROCm/HIP on RDNA2-class GPUs (developed on
the RX 6700 XT, gfx1031). C++20 + HIP, built with the ROCm LLVM toolchain.

This is a from-scratch codebase — not a llama.cpp fork. GGUF weights are the
source of truth; the engine does not require CUDA, dequantized weight sidecars,
or lossy routing changes. Every optimization is measured before/after on the
same workload and verified with identical greedy IDs before merging.

---

## Build

Requires ROCm (default `C:/Rocm10`), CMake >= 3.24 and Ninja.

```
cmake -S . -B build -G Ninja -DROCM_PATH=C:/Rocm10 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

## Test

```powershell
ctest --test-dir build --output-on-failure
```

The suite (25 CTest targets) includes quant dispatch coverage, matmul and
attention oracles, grouped-MoE oracles, trace schema checks, the gfx1031 SDOT4
GEMV probe, the WGP-local SCMU diagnostic, kernel-policy tests, MoE streaming
tests, the tiered weight cache test, trellis decode correctness, tokenizer
fast-path exactness, and the pure-ROCm source check.

## Quick start

```powershell
.\build\rocminfer_run.exe 'path\to\model.gguf' 'Write a short story about a robot learning to paint.' `
  --tokens 100 --context 512 --host-mib 8192 --warmup 1 --ids
```

Or serve an OpenAI/Anthropic-compatible API:

```powershell
.\build\rocminfer_serve.exe 'path\to\model.gguf' --port 8080
```

---

## Model families

| Family | Directory | Examples |
|---|---|---|
| dense (Llama/Mistral/Qwen2/Gemma) | `src/families/dense` | Llama-3.2-1B, Mistral-7B |
| qwen35 | `src/families/qwen35` | Qwen3.5-9B |
| qwen35moe | `src/families/qwen35moe` | Qwen3.5-35B-A3B, Ornith-1.5-35B |
| qwen3moe | `src/families/qwen3moe` | Qwen3-MoE |
| qwen4exp | `src/families/qwen4exp` | Qwen3.8-Flash |
| deepseek2 | `src/families/deepseek2` | DeepSeek-Coder-V2-Lite |
| deepseek4 / deepseek_v41 | `src/families/deepseek4`, `deepseek_v41` | DeepSeek-V4 |
| gemma4 | `src/families/gemma4` | Gemma-3 |
| inkling2 | `src/families/inkling2` | Neutrino-2 (trellis-coded experts) |
| hy4 | `src/families/hy4` | Hybrid attention (MLA) |
| flint | `src/families/flint` | Flint recurrent |
| laguna | `src/families/laguna` | Laguna |
| k2 | `src/families/k2` | K2 |

## Quant formats

Q2_0, Q2_K, Q3_K, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0,
IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS,
MXFP4 (E2M1 + E8M0 scale), NVFP4, TQ1_0, TQ2_0 (trellis),
plus ROCm-native variants (ROCMFPX, ROCMFP4, ROCMI4, Q4_K_NATIVE).

---

## Layout

```
src/core       device, streams, memory tiers, tracing, DecodeParams
src/ops        HIP kernels (quant, attention, GDN, MoE, trellis, sampling)
src/moe        grouped MoE executor, tiered weight cache, prefill driver
src/kv         KV codecs (BF16/INT8/ROT2-8/KIVI/NVFP4), paged pools
src/artifact   GGUF / .ninfer readers
src/runtime    weight cache, envelope planner, batching, drafting, KV_HOST
src/families   one directory per model family
src/text       tokenizer (BPE/SPM), chat templates, decode_single
src/adaptive   11-subsystem adaptive engine (MIP, AIRS, URIM, KIAE, ...)
tools          CLI (run), server (serve), retile, tokenize
tests          oracles and benchmarks (26 files, 25 CTest targets)
docs           architecture, design notes, research analysis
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

---

## Research and references

ROCmInfer's optimization work is grounded in published research and external
projects. The full index — every paper, what was taken, and what remains open —
is in [`docs/research/IMPLEMENTATION_INDEX.md`](docs/research/IMPLEMENTATION_INDEX.md).
Key highlights:

### Diagnostic methodologies

Analysis was structured using four reference frameworks (applied as
methodologies, not literal execution modes):

- **sherlock-it** — Baseline → Decompose → Instrument → Investigate. Used to
  trace critical paths and separate the real bottleneck from the apparent one.
- **goli-mat-de** — Pipeline decomposition into independently measurable stages.
- **ponytail-diag** — Pulling apart tight inner loops to find serial dependencies.
- **demoscene** — Cycle-counting, kernel-fusing, allocation-eliminating mindset.

### Papers implemented (selection)

| Paper | arXiv | Implementation |
|---|---|---|
| FreeToken | 2608.16157 | Bandwidth-adaptive CPU/GPU MoE split + async overlap |
| N-gram expert prefetch | 2612.13265 | Predict next-token experts, prefetch into host tier |
| Elbow routing | 2608.04401 | Per-token dynamic top-K via Kneedle criterion |
| Inner Loop | 2602.14759 | Training-free block re-application on frozen models |
| Mira hot-set | 2609.38090 | Per-layer expert hot-set auto-protection |
| SieveTok | 2612.28884 | Whole-token vocab lookup before BPE merges + GPU kernel |
| HorizonKV | [ashhart/HKV](https://github.com/ashhart/HKV) | Double-buffered async KV prefetch |
| llama.cpp expert cache | #29887/#30112/#29949 | Tiered GPU expert cache + device-side dispatch |
| SSD-LLaMA | 2609.18110 | Aligned per-(layer,expert) cold storage |

### Papers rejected

| Paper | Reason |
|---|---|
| BlockBPE (2507.11941) | Drops regex pre-tokenization → not bit-exact → breaks prefix-cache hashing |

---

## Implemented optimizations

### PR #1 — FreeToken, n-gram prefetch, env fixes, CPU optimizations

Host-side optimizations from 60+ reviewed papers. All behind opt-in env flags,
default behavior unchanged.

- **FreeToken** (`ROCMINFER_RDNA2_FREE_TOKEN=1`): bandwidth-adaptive CPU/GPU MoE
  split via `q* = round(m × B_Host / (B_PCIe + B_Host))`, with async overlap so
  CPU compute runs concurrently with GPU instead of stalling it.
- **N-gram expert prefetch** (`ROCMINFER_RDNA2_MOE_PREFETCH=1`): ~90%
  next-token routing predictability → prefetch into host tier after GPU commands
  are queued (disk read overlaps attention execution).
- Fixed 12 `NINFER` → `ROCMINFER` env var typos (IQ2_XS/IQ3_XXS tiled MoE NT
  override was completely non-functional).
- `amdgpu_waves_per_eu` occupancy hints on 3 grouped MoE kernels.

### PR #2 — Inner loop, adaptive engine, Neutrino-2, elbow routing

- **Inner Loop** (`ROCMINFER_RDNA2_INNER_LOOP=3`): training-free re-application
  of middle block range R times with regularized interpolation. Autotune cycle
  finds the best (start, end, R) config, persisted to adaptive MIP.
- **Adaptive engine**: all 11 subsystems wired (CapabilityManifest, Observer,
  MIP, AIRS, URIM, MERM, KIAE, IVAC, ARLS, EventBus, AsyncWorker).
- **Elbow routing** (`ROCMINFER_RDNA2_ELBOW_ROUTING=1`): per-token dynamic
  top-K.
- Trellis decode kernels (rotate_quant, mul_mat_id_tb, scatter_add).
- 5 additional papers deep-dived and evaluated.

### PR #3 — Trellis decode wiring + V3 reimagined architecture (13 items)

- Wired trellis kernels into inkling2 MoE expert forward path (GPU + CPU).
- **Fused SiLU** into gate_up matmul (`trellis_mul_mat_id_tb_fused_silu_kernel`):
  grid (EF, n_groups) instead of (2*EF, n_groups), pipeline 5→4 launches.
- **Fused scatter**: `atomicAdd` in down matmul kernel, pipeline 6→5.
- **Offline retiling** (`tools/retile.cpp`): lossless word→lane-major transpose.
- **Device param block** (`src/core/decode_params.h`): 32-byte consolidated.
- **HIP graph capture** (`ROCMINFER_RDNA2_GRAPH_CAPTURE=1`): single-token decode
  kernel sequence captured into a HIP graph.
- **Trace instrumentation**: `trace_begin_kernel`/`trace_end_kernel` on trellis.
- **Correctness test**: `tests/ops/test_trellis_decode.cpp`.
- P1 fixes: separate `tb_data_dn`/`tb_index_dn`, int8 scaling `sc→sc/127`.

**Final trellis pipeline: 4 kernel launches** — rotate_quant(input) → fused
gate_up+SiLU → rotate_quant(activation) → fused down+scatter.

### PR #4 — GPU tokenization analysis + streaming detokenization

- Analyzed SieveTok, BlockBPE, vLLM #8295 against ROCmInfer's architecture.
- `decode_single()` method: eliminates per-token vector+string allocation in
  streaming SSE path. SPM path fully inlined.
- Tokenization timing report in `tools/run.cpp`.

### PR #5 — SieveTok fast path + GPU vocab kernel + HorizonKV async KV prefetch

- **CPU whole-token fast path**: try vocab lookup before BPE merges for ALL
  models (was gated on `ignore_merges=true`). Eliminates O(n log n) merge loop
  for ~90% of words.
- **GPU vocab lookup kernel** (`gpu_vocab_lookup_kernel`): parallel FNV-1a
  hash-table lookups for large-prompt batch tokenization.
- **Correctness test**: validates fast path produces bit-exact IDs.
- **HorizonKV double-buffered async KV prefetch**: dedicated copy stream +
  second stage buffer so H2D copy[N+1] overlaps attention compute[N]. Applied
  to both `RotHostKv` and `Bf16HostKv`.

---

## RDNA2 status

The primary target is an AMD Radeon RX 6700 XT (`gfx1031`) using pure HIP/ROCm.
The current verified baseline is **25/25 CTest tests passing**.

Benchmark results on this RX 6700 XT (one GPU process at a time, 15-second
spacing):

| Model | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| Llama-3.2-1B Q8_0 | 2424.3 | 227.96 |
| Qwen3.5-9B Q4_K_M | 312.1 | 48.51 |
| Qwen3.5-35B-A3B Q4_K_XL (device-routed) | 47.73 | 47.12 |
| DeepSeek-Coder-V2-Lite Q4_K_M | 150.5 | 41.81 |
| Muse-Glimmer-1.5-30B Ora 2.5bpw | 41.4 | 18.81 |

Per-kernel trace evidence: dense Q8_0 prefill reaches 379.5 GB/s, dense
Q6_K/Q5_K decode 155–335 GB/s, MXFP4 grouped gate/up 63–74 GB/s (prefill) /
116–118 GB/s (decode). The machine-readable dispatch matrix tool is
`build/rocminfer_bench_matmul_dispatch`.

Full measurement tables, before/after comparisons, and per-kernel trace
analysis are in [`docs/RDNA2_OPTIMIZATION_WORKLOG.md`](docs/RDNA2_OPTIMIZATION_WORKLOG.md).
The complete module/function audit and open-defect list are in
[`FULL_CODE_REVIEW.MD`](FULL_CODE_REVIEW.MD).

### SCMU and synchronization policy

SCMU work follows a hierarchical design rather than attempting to replace GDS
with GWS. The implemented experiment (`tests/ops/test_rdna2_wgp_local_scmu.hip`)
is diagnostic-only: four wave32s in one bounded workgroup, workgroup-local LDS,
explicit local barriers, CPU correctness oracle. It does not use GDS, GWS,
cooperative launch, or a persistent worker. Production dispatch is unchanged
until a candidate passes exact correctness and end-to-end before/after gates.

GDS remains disabled on the Windows/WDDM path. GWS is a future bounded
work-distribution experiment with an explicit fallback.

---

## Environment variables

The engine exposes 130+ opt-in environment variables for tuning. Key ones:

| Variable | Default | Effect |
|---|---|---|
| `ROCMINFER_RDNA2_KV_HOST` | 0 | Host-backed KV cache (offload KV to RAM) |
| `ROCMINFER_RDNA2_GRAPH_CAPTURE` | 0 | HIP graph capture for decode |
| `ROCMINFER_RDNA2_FREE_TOKEN` | 0 | Bandwidth-adaptive CPU/GPU MoE split |
| `ROCMINFER_RDNA2_MOE_PREFETCH` | 0 | N-gram expert prefetch |
| `ROCMINFER_RDNA2_INNER_LOOP` | 0 | Training-free inner loop (R applications) |
| `ROCMINFER_RDNA2_ELBOW_ROUTING` | 0 | Per-token dynamic top-K |
| `ROCMINFER_RDNA2_HOT_SET` | 0 | Mira per-layer hot-set auto-protection |
| `ROCMINFER_RDNA2_NO_DEV_ROUTE` | 0 | Disable device-routed MoE decode |
| `ROCMINFER_RDNA2_NO_TIERED_MOE` | 0 | Disable tiered expert cache |
| `ROCMINFER_RDNA2_MXFP4_PREFILL` | 0 | 64x128 FP16-operand MXFP4 prefill tile |
| `ROCMINFER_CPU_BACKEND` | 0 | CPU fallback backend (keeps quants, AVX2) |
| `ROCMINFER_RDNA2_F16_RG` | 16 | Prefill FP16 register mapping (16=RG16, 32=RG32) |

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Layer boundaries and ownership |
| [`docs/research/IMPLEMENTATION_INDEX.md`](docs/research/IMPLEMENTATION_INDEX.md) | Full paper/project index — what was taken from each |
| [`docs/RDNA2_OPTIMIZATION_WORKLOG.md`](docs/RDNA2_OPTIMIZATION_WORKLOG.md) | §43–44: per-kernel trace tables and measurements |
| [`docs/MOE_STREAMING_REDESIGN.md`](docs/MOE_STREAMING_REDESIGN.md) | §8: shared MoE tier redesign |
| [`docs/research/GPU_TOKENIZATION_ANALYSIS.md`](docs/research/GPU_TOKENIZATION_ANALYSIS.md) | SieveTok/BlockBPE analysis |
| [`docs/research/HORIZONKV_KV_PREFETCH_ANALYSIS.md`](docs/research/HORIZONKV_KV_PREFETCH_ANALYSIS.md) | HorizonKV async KV prefetch analysis |
| [`docs/research/INNER_LOOP_EVALUATION.md`](docs/research/INNER_LOOP_EVALUATION.md) | Inner Loop paper evaluation |
| [`docs/research/ADAPTIVE_ENGINE_EVALUATION.md`](docs/research/ADAPTIVE_ENGINE_EVALUATION.md) | 11-subsystem adaptive engine |
| [`docs/research/CPU_BACKEND_DESIGN.md`](docs/research/CPU_BACKEND_DESIGN.md) | CPU fallback design |
| [`docs/research/LLM_COMPONENT_MAP.md`](docs/research/LLM_COMPONENT_MAP.md) | 702-paper component survey |
| [`FULL_CODE_REVIEW.MD`](FULL_CODE_REVIEW.MD) | Full module/function audit |
