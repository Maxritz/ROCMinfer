# RocmInfer

AMD-native LLM inference engine for ROCm/HIP on RDNA2-class GPUs (developed on
the RX 6700 XT, `gfx1031`). C++20 + HIP, built with the ROCm LLVM toolchain.

**Not a llama.cpp fork.** This is a from-scratch codebase. GGUF weights are the
source of truth — no CUDA dependency, no dequantized sidecars, no lossy routing
changes. Every optimization is measured before/after on the same workload and
verified with identical greedy token IDs before merging.

---

## Table of contents

- [Features](#features)
- [Platform & build](#platform--build)
- [Quick start](#quick-start)
- [CLI reference](#cli-reference)
- [HTTP server](#http-server)
- [Performance tuning guide](#performance-tuning-guide)
  - [Tuning by model type](#tuning-by-model-type)
  - [Key environment variables](#key-environment-variables)
- [How to test](#how-to-test)
- [How to optimize](#how-to-optimize)
- [Model families](#model-families)
- [Quant formats](#quant-formats)
- [Architecture](#architecture)
- [Benchmark results](#benchmark-results)
- [Credits & references](#credits--references)

---

## Features

### Core inference

- **Pure HIP/ROCm** — no CUDA, no cuBLAS. Every kernel is hand-written HIP
  targeting `gfx1031` (RDNA2) with SDOT4 dot-product int8 and FP16 dual-issue.
- **GGUF-native** — weights are memory-mapped directly from `.gguf` files. No
  conversion step, no sidecar files, no host-copy of the full model.
- **Streaming weight cache** — bounded VRAM tile cache with an LRU pool and
  pinned-host staging ring. Models larger than VRAM stream through a small
  pinned buffer, overlapping H2D copies with compute.
- **CPU fallback** — `ROCMINFER_CPU_BACKEND=1` runs the full engine on Zen3 AVX2
  with the same quant formats and dequant kernels. No GPU required.
- **Vulkan backend** — `ROCMINFER_VULKAN_BACKEND=1` runs the dense and
  qwen35 (incl. Prism Bonsai) families on any Vulkan 1.1+ compute device
  via SPIR-V compute shaders — discrete GPUs (RX 9070 XT/RDNA4 on
  Windows, Vulkan 1.3/1.4, weights in VRAM) and unified-memory devices
  (Intel Arc iGPUs) alike. Cooperative matrix is probed but never
  required (it crashes in the AMD Windows driver): prefill uses a
  tiled-FMA GEMM and decode an integer-dot (DP4A/SDOT4) GEMV with an
  exact float-GEMV fallback. No Vulkan SDK needed at build time.
- **Bit-exact greedy decode** — token IDs are deterministic for a given prompt +
  seed. Every optimization is verified against the unoptimized baseline before
  merge.

### MoE (Mixture-of-Experts)

- **Tiered expert cache** — GPU VRAM hot tier + pinned host RAM warm tier + disk
  cold tier. LRU eviction with dirty tracking and async prefetch.
- **Device-routed MoE decode** — routing histograms and expert dispatch run
  entirely on-device for decode (no host readback per token).
- **Grouped MoE GEMM** — fused gate-up + SiLU, fused down + scatter, deterministic
  reduction (no atomicAdd + memset).
- **15 dispatch hub methods** — every routing, cache, attention, and quantization
  decision flows through a central dispatch hub with 236 env-var knobs.

### Attention

- **GQA BF16/FP16 attention** with sliding window and global sink support.
- **Dot2 FP16 attention** (`ROCMINFER_RDNA2_ATTN_DOT2=1`) — FP16 operand
  dot-product attention using `dot2_f16` for QK and PV.
- **Sparse attention** (`ROCMINFER_RDNA2_SPARSE_ATTN=1`) — sliding window + global
  sinks + block-sparse mask compiled into the attention inner loop.
- **ATFlash** (`ROCMINFER_RDNA2_ATFLASH=1`) — adaptive tile-level sparse
  attention that skips irrelevant QK tiles.
- **Pre-attention predictor** (`ROCMINFER_RDNA2_ATTN_PREDICTOR=1`) — learned
  weights predict which KV positions to attend to, reducing the attention width.

### KV cache

- **Paged KV pool** (`src/kv/paged_kv_pool.h`) — 4 KiB pages, LRU eviction,
  dirty tracking, host backing, async prefetch, refcount + copy-on-write, fork
  and restore tables for multi-sequence generation.
- **KV quantization** — INT8, ROT2-8, KIVI (per-channel INT8 K + BF16 V),
  NVFP4, and VQ codecs. Selectable per-layer.
- **Host-backed KV** (`ROCMINFER_RDNA2_KV_HOST=1`) — offloads KV to host RAM
  with bounded GPU staging for cards with limited VRAM.
- **Disk KV tier** (`ROCMINFER_RDNA2_KVFETCH=1`) — cross-platform (Windows
  `CreateFileW` + POSIX) spill-to-disk for long-context low-VRAM scenarios.

### Speculative decoding

- **Context-lookup speculation** (`--lookup N`) — lossless greedy n-gram
  speculation from the prompt context. Every draft is verified by the target.
- **MTP drafting** (`--spec N`, `--mtp FILE`) — multi-token prediction head
  drafting with the embedded or standalone MTP block.
- **DFlash block diffusion** (`--dflash FILE`) — drafter-encoder block-diffusion
  speculative decoding with confidence gating.

### Quantization & weight formats

- **28 GGUF quant formats** — Q2_0 through Q8_0, Q_K family, IQ family, MXFP4,
  NVFP4, TQ1_0/TQ2_0 (trellis), plus ROCm-native variants.
- **Runtime requantization** (`--requant N`) — convert dense weights to a
  smaller format at load time (4→Q4_0, 8→Q8_0, 16→F16).
- **2-bit packed GEMV** (type 200) — bitpacked weight format with a dedicated
  `bitpacked_gemv_2bit_kernel` for ternary/2-bit model decode, dispatched in
  `ggml_ops.hip` when weights already carry the packed type-200 layout.
- **Ternary LUT GEMV** (type 201) — lookup-table-based decode for ternary
  (-1/0/+1) weight models (BitNet 1.58b, Ternary Bonsai).
  Types 200/201 are consumed by the dispatch path only; the runtime does not
  convert GGUF tensors into them at load time (use `--requant` for Q-family
  targets, or produce packed weights offline).

### Adaptive engine

11-subsystem self-improving inference layer (`src/adaptive/`):

| Subsystem | Role |
|-----------|------|
| CapabilityManifest | Device + model capability profile |
| Observer | Routes, tokens, timing telemetry |
| MIP | Mixed-Integer Programming profile (persisted as JSON/MDBX) |
| AIRS | Error classification + signature routing |
| URIM | Unified resource inference model (VRAM/host budget) |
| MERM | Model evaluation reward module |
| KIAE | Kernel instrumentation and adaptation engine |
| IVAC | Inference verification and correctness (device-vs-host comparison) |
| ARLS | Adaptive reinforcement learning state |
| EventBus | Cross-subsystem event publishing |
| AsyncWorker | Background profile update + prefetch |

### Performance tooling

Three dedicated tools for finding and measuring optimization opportunities
(see [How to optimize](#how-to-optimize)):

| Tool | Binary | Level | Needs model? |
|------|--------|-------|--------------|
| Perf Chase | `rocminfer_perf_chase` | Kernel | No |
| Perf A/B | `rocminfer_perf_ab` | Engine (E2E) | Yes |
| Trace Analyzer | `scripts/analyze_trace.py` | Trace | Yes (trace file) |

### Research integration

**117+ papers** implemented across 8 categories (MoE routing, KV cache,
attention, quantization, speculative decoding, scheduling, tokenization,
hardware). Every paper is behind an opt-in env flag — default behavior is always
unchanged. See [`docs/CONSOLIDATED_PAPER_ANALYSIS.md`](docs/CONSOLIDATED_PAPER_ANALYSIS.md)
for the full index.

---

## Platform & build

**Windows first.** Developed and tested on Windows 11 with the ROCm LLVM
toolchain (`C:/Rocm10`) targeting the AMD Radeon RX 6700 XT (`gfx1031`) via the
WDDM driver. The build auto-stages ROCm runtime DLLs (`amdhip64_7.dll`,
`amd_comgr.dll`, `rocm_kpack.dll`) next to every executable, so the `build\`
directory is self-contained — no system PATH changes.

All commands use PowerShell. Backtick (`` ` ``) is the line continuation.

### Requirements

- [ROCm](https://rocm.docs.amd.com/) (default `C:/Rocm10`)
- CMake >= 3.24
- Ninja

### Build

```powershell
cmake -S . -B build -G Ninja -DROCM_PATH=C:/Rocm10 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

If ROCm is elsewhere:
```powershell
cmake -S . -B build -G Ninja -DROCM_PATH=D:/ROCm -DCMAKE_BUILD_TYPE=Release
```

### Executables

| Binary | Purpose |
|--------|---------|
| `rocminfer_run.exe` | CLI inference — generate text, benchmark, perplexity |
| `rocminfer_serve.exe` | HTTP server — OpenAI & Anthropic-compatible API |
| `rocminfer_tokenize.exe` | Tokenizer probe — encode/decode/roundtrip |
| `rocminfer_retile.exe` | Offline trellis tile retiling (Neutrino-2) |
| `rocminfer_bench_kernel.exe` | Kernel-level benchmark harness |
| `rocminfer_perf_chase.exe` | Roofline, sweeps, A/B, kernel ranking |
| `rocminfer_perf_ab.exe` | End-to-end engine A/B env-var comparison |

### Build options

| Option | Default | Meaning |
|--------|---------|---------|
| `ROCM_PATH` | `C:/Rocm10` | ROCm installation root |
| `ROCMINFER_GPU_ARCHS` | `gfx1031` | HIP offload architectures |
| `ROCMINFER_USE_ROCBLAS` | OFF | Link rocBLAS for dense GEMM |
| `ROCMINFER_USE_HIPBLASLT` | OFF | Link hipBLASLt for dense GEMM |
| `ROCMINFER_USE_HIPCUB` | OFF | hipCUB device reductions |
| `ROCMINFER_USE_ROCRAND` | OFF | rocRAND sampling |
| `ROCMINFER_BUILD_TESTS` | ON | Build test executables |

---

## Quick start

**Generate text:**
```powershell
.\build\rocminfer_run.exe 'C:\Models\Llama-3.2-1B-Instruct-Q8_0.gguf' `
  'Write a short story about a robot learning to paint.' `
  --tokens 100 --context 512 --warmup 1 --ids
```

**Run a MoE model that exceeds VRAM** (host RAM expert cache):
```powershell
.\build\rocminfer_run.exe 'C:\Models\Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf' `
  'Explain quantum computing in one paragraph.' `
  --tokens 100 --context 512 --vram-mib 8000 --host-mib 30000 --warmup 1 --ids
```

**Benchmark prefill and decode:**
```powershell
.\build\rocminfer_run.exe 'C:\Models\model.gguf' benchmark `
  --seed 1,2,3,4,5,6,7,8 --tokens 128 --context 2048 --chunk 512 `
  --warmup 1 --bench-runs 5 --ids
```

**Serve an API:**
```powershell
.\build\rocminfer_serve.exe 'C:\Models\Llama-3.2-1B-Instruct-Q8_0.gguf' --port 8080
```

---

## CLI reference

### `rocminfer_run`

```
rocminfer_run <model.gguf> <prompt|benchmark|-> [options]
```

| Option | Default | Description |
|--------|---------|-------------|
| `<model.gguf>` | (required) | Path to GGUF model file |
| `<prompt>` | (required) | Text prompt, `benchmark` for bench mode, or `-` with `--prompt-file` |
| `--tokens N` | 32 | Number of tokens to generate |
| `--context M` | 4096 | Maximum context window |
| `--chunk C` | auto | Prefill chunk size (0 = per-family auto) |
| `--vram-mib N` | auto | VRAM weight cache budget in MiB |
| `--host-mib N` | auto | Host RAM expert cache budget in MiB |
| `--warmup N` | 0 | Warmup runs (not measured) |
| `--bench-runs N` | 1 | Measured benchmark runs |
| `--requests N` | 1 | Sequential requests (multi-sequence) |
| `--a8` | off | Allow A8 linear policy (int8 weights) |
| `--ids` | off | Print generated token IDs |
| `--seed IDS` | none | Comma-separated seed token IDs for reproducible output |
| `--trace FILE` | off | Write JSONL per-kernel trace to FILE |
| `--prompt-file FILE` | off | Read prompt from file |
| `--requant N` | 0 | Runtime requantize dense weights to N bits (4/8/16) |
| `--ppl` | off | Perplexity evaluation mode |
| `--ppl-file FILE` | off | Perplexity on a text file |
| `--bos N` | off | Generate starting from BOS token ID N |

**Speculative decoding:**

| Option | Description |
|--------|-------------|
| `--spec N` | MTP draft tokens to verify per step |
| `--mtp FILE` | Path to MTP draft model |
| `--dflash FILE` | Path to DFlash draft model |
| `--dflash-tokens N` | DFlash draft token count |
| `--lookup N` | Context-lookup speculation draft token count |

### `rocminfer_serve`

```
rocminfer_serve <model.gguf> [--port N] [--context M] [--chunk C] [--a8]
```

| Endpoint | API | Streaming |
|----------|-----|-----------|
| `POST /v1/chat/completions` | OpenAI Chat | Yes (`"stream": true`) |
| `POST /v1/completions` | OpenAI Completions | — |
| `POST /v1/messages` | Anthropic Messages | — |
| `GET /v1/models` | Model list | — |

**Streaming example:**
```powershell
curl.exe -N http://localhost:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"rocminfer","messages":[{"role":"user","content":"Hello!"}],"stream":true,"max_tokens":64}'
```

### `rocminfer_perf_chase`

```
rocminfer_perf_chase <command> [options] [--json]
```

| Command | Description |
|---------|-------------|
| `roofline` | Print device theoretical peak limits |
| `scan` / `all` | Bench all kernels, rank by roofline gap |
| `sweep <kernel> <dim> <lo> <hi> <step>` | Sweep one dimension to find cliffs |
| `ab <env_var> <kernel>` | A/B compare env=0 vs env=1 |
| `kernel <name>` | Single kernel benchmark |

### `rocminfer_perf_ab`

```
rocminfer_perf_ab <model.gguf> --env <VAR> [--env2 <VAR2>] [--tokens N] [--runs R] [--json]
```

---

## Performance tuning guide

### General approach

1. **Measure first.** Run `rocminfer_perf_chase scan` to see which kernels are
   farthest from the device roofline. Run `rocminfer_run ... --trace trace.jsonl`
   then `python3 scripts/analyze_trace.py trace.jsonl` to find the bottleneck in
   the real workload.

2. **Change one knob at a time.** Use `rocminfer_perf_ab` to A/B test each env
   var. The tool reports the exact tok/s delta and speedup.

3. **Verify correctness.** After any optimization, run with `--ids` and compare
   token IDs against the baseline. If IDs differ, the optimization is lossy.

4. **One GPU process at a time.** The WDDM driver does not time-slice VRAM well.
   Wait ~15 seconds between benchmark runs.

### Tuning by model type

#### Dense models (Llama, Mistral, Qwen2, Gemma)

Dense models fit entirely in VRAM (at Q8_0 for 1-7B on 12 GB). The bottleneck is
matmul bandwidth — weight streaming for decode and tiled GEMM for prefill.

```powershell
# Optimal for Llama-3.2-1B Q8_0 on 12 GB VRAM
.\build\rocminfer_run.exe model.gguf 'prompt' --tokens 128 --context 4096 --chunk 512

# A8 int8 decode (faster decode, slight quality loss)
.\build\rocminfer_run.exe model.gguf 'prompt' --tokens 128 --a8

# FP16 dot2 attention
$env:ROCMINFER_RDNA2_ATTN_DOT2 = "1"
```

| Knob | Effect | When to use |
|------|--------|-------------|
| `--a8` | Int8 weight decode GEMV | Decode-bound, Q8_0 or larger |
| `--chunk 512` | Prefill chunk size | Balance prefill throughput vs. latency |
| `ROCMINFER_RDNA2_ATTN_DOT2=1` | FP16 dot2 attention | Long context (>1024) |
| `ROCMINFER_RDNA2_GRAPH_CAPTURE=1` | HIP graph for decode | Single-sequence decode |
| `ROCMINFER_RDNA2_INNER_LOOP=3` | Inner loop re-application | Quality improvement (slower) |
| `--requant 4` | Requantize to Q4_0 at load | Trade quality for VRAM/speed |

#### MoE models (Qwen3.5-35B-A3B, DeepSeek-V2-Lite, Qwen3-MoE)

MoE models have many experts that don't fit in VRAM. The bottleneck is expert
weight streaming — H2D transfers and cache management.

```powershell
# Large MoE on 12 GB VRAM + 32 GB host RAM
.\build\rocminfer_run.exe 'Qwen3.5-35B-A3B.gguf' 'prompt' `
  --tokens 128 --vram-mib 8000 --host-mib 30000 --chunk 512

# Enable expert prefetch + tiered cache
$env:ROCMINFER_RDNA2_FATE_PREFETCH = "1"     # inter-layer expert prefetch
$env:ROCMINFER_RDNA2_SAKI = "1"              # routing frequency EMA
$env:ROCMINFER_RDNA2_FREE_TOKEN = "1"        # CPU/GPU MoE split
$env:ROCMINFER_RDNA2_COPY_STREAM = "1"       # dedicated copy stream
$env:ROCMINFER_RDNA2_CACHE_DEBUG = "1"       # print hit/miss stats
```

| Knob | Effect | When to use |
|------|--------|-------------|
| `--vram-mib 8000` | VRAM budget for weights+KV+scratch | 12 GB cards (leave room for OS) |
| `--host-mib 30000` | Host RAM expert cache | 32+ GB system RAM |
| `ROCMINFER_RDNA2_FATE_PREFETCH=1` | Inter-layer expert prefetch | Multi-layer MoE |
| `ROCMINFER_RDNA2_SAKI=1` | Score-aware routing EMA | Stable workloads |
| `ROCMINFER_RDNA2_FREE_TOKEN=1` | Bandwidth-adaptive CPU/GPU split | CPU has spare bandwidth |
| `ROCMINFER_RDNA2_HOT_SET=8` | Protect K hot experts per layer | Repeated queries |
| `ROCMINFER_RDNA2_ELBOW_ROUTING=1` | Dynamic top-K per token | Variable difficulty |
| `ROCMINFER_RDNA2_DEVICE_MOE=1` | Device-routed MoE decode | Decode-bound (avoids host readback) |
| `ROCMINFER_RDNA2_COPY_STREAM=1` | Dedicated async copy stream | Expert streaming |
| `ROCMINFER_RDNA2_CECAR=1` | Reuse-distance-aware routing | Large expert count |
| `ROCMINFER_RDNA2_LAYERSCOPE=1` | Cross-layer expert scheduling | Multi-layer prefetch |
| `ROCMINFER_RDNA2_ACCEPTMOE=1` | Residency-aware expert sizing | Limited VRAM |

#### Long-context models (Laguna, K2, HY4)

Long context means large KV cache. The bottleneck shifts to KV management and
attention width.

```powershell
# Long context with host-backed KV
$env:ROCMINFER_RDNA2_KV_HOST = "1"
$env:ROCMINFER_RDNA2_KV_INT8 = "1"           # INT8 KV quantization
$env:ROCMINFER_RDNA2_ANCHORKV = "1"          # anchor KV retention
$env:ROCMINFER_RDNA2_HISPARSE = "1"          # HiSparse attention
$env:ROCMINFER_RDNA2_ATFLASH = "1"           # adaptive tile sparse attention
```

| Knob | Effect | When to use |
|------|--------|-------------|
| `ROCMINFER_RDNA2_KV_HOST=1` | KV offload to host RAM | VRAM-constrained |
| `ROCMINFER_RDNA2_KV_INT8=1` | INT8 KV quant | 50% KV reduction |
| `ROCMINFER_RDNA2_KV_PAGED=1` | Paged KV pool (4 KiB pages) | Multi-sequence |
| `ROCMINFER_RDNA2_ANCHORKV=1` | Retain anchor positions | Long context quality |
| `ROCMINFER_RDNA2_HISPARSE=1` | HiSparse sliding window attention | Long context |
| `ROCMINFER_RDNA2_ATFLASH=1` | Adaptive tile sparse attention | Long context |
| `ROCMINFER_RDNA2_ATTN_PREDICTOR=1` | Pre-attention position prediction | Very long context |
| `ROCMINFER_RDNA2_KVFETCH=1` | Disk KV spill | Extreme low VRAM |

#### Ternary / low-bit models (BitNet 1.58b, Ternary Bonsai)

Ternary (-1/0/+1) and 2-bit models use dedicated LUT-based GEMV kernels.

```powershell
# BitNet 1.58b — ternary weights
.\build\rocminfer_run.exe 'bitnet-1.58b.gguf' 'prompt' --tokens 128

# The engine auto-detects ternary format and dispatches ternary_lut_gemv
# No special env vars needed — the LUT kernel is the default for type 201
```

| Knob | Effect | When to use |
|------|--------|-------------|
| `ROCMINFER_RDNA2_CASCADE_LUT=1` | Cascade LUT decode | Ternary decode |
| `ROCMINFER_RDNA2_EXAGEMM=1` | Exact GEMM for small tokens | Prefill T≤8 |
| `ROCMINFER_RDNA2_BITNEST=1` | Nested bit-packed attention | Ternary models |

#### Trellis-coded models (Neutrino-2, inkling2)

Trellis models use a word-major → lane-major tile layout. Retile offline for
coalesced GPU access.

```powershell
# Retile (lossless, one-time)
.\build\rocminfer_retile.exe 'neutrino2.gguf' 'neutrino2_retiled.gguf'

# Run with retiled model — auto-detected from GGUF metadata
.\build\rocminfer_run.exe 'neutrino2_retiled.gguf' 'prompt' --tokens 128
```

The trellis pipeline is 4 fused kernel launches: rotate_quant → fused
gate_up+SiLU → rotate_quant(activation) → fused down+scatter.

#### CPU-only mode

```powershell
$env:ROCMINFER_CPU_BACKEND = "1"
.\build\rocminfer_run.exe 'model.gguf' 'prompt' --tokens 32
```

Runs the full engine on Zen3 AVX2 with the same quant formats. No GPU required.
The CPU path uses `dot_stored_row` (AVX2 DP4A-equivalent) for Q8_0 matmul.

#### Vulkan mode (RX 9070 XT Windows, Intel Arc iGPU & friends)

```powershell
$env:ROCMINFER_VULKAN_BACKEND = "1"
.\build\rocminfer_run.exe 'model.gguf' 'prompt' --tokens 32
```

Runs the dense family (llama, qwen2, bitnet, muse-glimmer) and qwen35
(incl. Prism Bonsai, see `BONSAI.md`) on a Vulkan 1.1+ compute device
through SPIR-V kernels: tiled-FMA GEMM for prefill + integer-dot
(DP4A/SDOT4) GEMV for decode with float-GEMV fallback
(Q4_0/Q5_0/Q5_1/Q8_0, Q3_K/Q4_K/Q5_K/Q6_K, IQ4_NL, MXFP4, F16/BF16/F32
and the Bonsai/ternary TQ1_0, TQ2_0, Q1_0, PQ1_0, Q2_0, PQ2_0, PQ2_0M,
PTQ1_0; RMSNorm, RoPE, GQA attention with sliding window up to
head_dim 256, FFN activations, logits), batched into one submit per
chunk. qwen35's GDN scan and Hadamard rotations run on the host over
mapped buffers (exact mirrors of the HIP kernels).
Targets discrete GPUs (9070 XT: weights in VRAM, activations BAR-mapped)
and unified-memory devices (Intel Arc iGPUs/APUs) — cooperative matrix is
probed and logged but not required (and crashes on the AMD Windows
driver; SDOT4 is the decode path there). The loader is resolved
dynamically (`vulkan-1.dll` / `libvulkan.so.1`), so no Vulkan SDK is
needed to build. MoE experts, unpinned tensors, and tensors over the
device SSBO range fall back to the host kernels.
`ROCMINFER_VK_DEVICE=<n>` selects among usable devices (default:
largest device-local heap). See `VULKAN_BACKEND.md`.

### Key environment variables

The engine exposes **236 opt-in environment variables**. All default to off (0)
— default behavior is always the unoptimized baseline.

**Most impactful knobs** (measure with `rocminfer_perf_ab`):

| Variable | Category | Effect |
|----------|----------|--------|
| `ROCMINFER_RDNA2_KV_HOST` | KV | Offload KV cache to host RAM |
| `ROCMINFER_RDNA2_GRAPH_CAPTURE` | Decode | HIP graph capture for single-token decode |
| `ROCMINFER_RDNA2_FREE_TOKEN` | MoE | Bandwidth-adaptive CPU/GPU MoE split |
| `ROCMINFER_RDNA2_FATE_PREFETCH` | MoE | Inter-layer expert prefetch |
| `ROCMINFER_RDNA2_DEVICE_MOE` | MoE | Device-routed MoE decode (no host readback) |
| `ROCMINFER_RDNA2_ATTN_DOT2` | Attention | FP16 dot2 attention |
| `ROCMINFER_RDNA2_SPARSE_ATTN` | Attention | Sliding window + sinks + block-sparse |
| `ROCMINFER_RDNA2_INNER_LOOP` | Quality | Training-free block re-application (R times) |
| `ROCMINFER_RDNA2_ELBOW_ROUTING` | MoE | Per-token dynamic top-K |
| `ROCMINFER_RDNA2_HOT_SET` | MoE | Mira per-layer expert hot-set protection |
| `ROCMINFER_RDNA2_A8_DECODE` | Quant | Int8 decode GEMV |
| `ROCMINFER_RDNA2_COPY_STREAM` | Transfer | Dedicated async copy stream |
| `ROCMINFER_CPU_BACKEND` | Backend | CPU fallback (AVX2) |
| `ROCMINFER_VULKAN_BACKEND` | Backend | Vulkan compute backend (dense + qwen35 families; discrete + UMA) |
| `ROCMINFER_VK_DEVICE` | Backend | Index of the Vulkan device to use |

**Diagnostic knobs:**

| Variable | Effect |
|----------|--------|
| `ROCMINFER_RDNA2_CACHE_DEBUG` | Print cache hit/miss stats on shutdown |
| `ROCMINFER_RDNA2_SECTION_TIMER` | Print per-section timing (attn/moe/ple/hc) |
| `ROCMINFER_RDNA2_DISPATCH_LOG` | Log dispatch hub decisions |
| `ROCMINFER_RDNA2_SPEC_LOG` | Log speculative decoding acceptance |
| `ROCMINFER_RDNA2_CHAIN_STATS` | Print expert chain statistics |

---

## How to test

### Unit tests (25 CTest targets)

```powershell
ctest --test-dir build --output-on-failure
```

| Category | Tests |
|----------|-------|
| Core | `core_device`, `core_trace` (schema + accounting) |
| Artifact | `artifact_gguf` (GGUF reader against real files) |
| Text | `text_tokenizer`, `text_tokenizer_fast_path`, `text_grammar`, `text_unicode`, `text_jinja`, `text_chat_template` |
| Ops | `ops_types`, `ops_quant_coverage`, `ops_q8_tiled`, `ops_attention_oracles`, `ops_grouped_moe_oracles`, `ops_matmul_oracles`, `ops_batch_invariance`, `ops_kernel_policy`, `ops_trellis_decode` |
| MoE | `moe_streaming`, `moe_tiered_cache` |
| Adaptive | `adaptive`, `riscv` |
| RDNA2 probes | `ops_rdna2_gemv_probe` (SDOT4), `ops_rdna2_wgp_local_scmu` (diagnostic) |
| Source | `pure_rocm` (no CUDA contamination check) |

### Correctness verification

Every optimization is verified with **identical greedy token IDs**:

```powershell
# Baseline
.\build\rocminfer_run.exe model.gguf 'prompt' --tokens 32 --seed 1,2,3 --ids > baseline.txt

# With optimization
$env:ROCMINFER_RDNA2_SOME_KNOB = "1"
.\build\rocminfer_run.exe model.gguf 'prompt' --tokens 32 --seed 1,2,3 --ids > optimized.txt

# Compare (must be identical)
Compare-Object (Get-Content baseline.txt) (Get-Content optimized.txt)
```

### Perplexity evaluation

```powershell
.\build\rocminfer_run.exe model.gguf --ppl --prompt-file eval.txt --context 2048
```

Computes causal log-probabilities in non-overlapping windows (matching
`llama-perplexity -c N`). Reports tokens, NLL, and PPL.

### Benchmarking

**Standalone benchmark (matches llama-bench pp/tg):**
```powershell
.\scripts\benchmark-gfx1031.ps1 -Model 'C:\Models\model.gguf'
```

Sweeps prefill lengths (32, 128, 512, 1024, 2048, 4096) and decode lengths
(128, 256, 512) with warmup and multiple runs. Checks GPU is idle before
starting. Results saved to `artifacts/benchmarks/`.

**Model matrix benchmark:**
```powershell
.\scripts\benchmark-model-matrix.ps1 -ModelPaths @('C:\Models\m1.gguf','C:\Models\m2.gguf')
```

**Kernel benchmark:**
```powershell
.\build\rocminfer_bench_kernel.exe --kernel all --json
```

**Matmul dispatch matrix:**
```powershell
.\build\rocminfer_test_matmul_dispatch.exe
```

---

## How to optimize

### Step 1: Find the bottleneck

```powershell
# Kernel-level: which kernel is farthest from the device roofline?
.\build\rocminfer_perf_chase scan

# End-to-end: where does time go in the real workload?
.\build\rocminfer_run.exe model.gguf 'prompt' --tokens 128 --trace trace.jsonl
python3 scripts\analyze_trace.py trace.jsonl
```

The trace analyzer reports:
- Top ops by device time (with % of total)
- Idle breakdown (GPU gaps = host starvation)
- Transfer overhead (H2D/D2H bandwidth)
- Host spans (where host time goes)
- Automatic bottleneck verdict

### Step 2: Understand shape sensitivity

```powershell
# Find scaling cliffs (L2 spill, dispatch path switches)
.\build\rocminfer_perf_chase sweep matmul_decode K 512 8192 512 --json
.\build\rocminfer_perf_chase sweep attention ctx 256 4096 256
```

### Step 3: Implement the optimization

Modify the kernel in `src/ops/ggml_ops.hip` or the runtime dispatch in
`src/runtime/gguf_runtime_impl.h`. Gate it behind an env var so the default
behavior is unchanged.

### Step 4: Measure the impact

```powershell
# Kernel-level A/B (for ops-layer knobs)
.\build\rocminfer_perf_chase ab EXAGEMM matmul_decode

# End-to-end A/B (for runtime-layer knobs)
.\build\rocminfer_perf_ab model.gguf --env ATTN_DOT2 --tokens 128 --runs 5
```

### Step 5: Verify correctness

```powershell
# Token IDs must be identical
.\build\rocminfer_run.exe model.gguf 'prompt' --tokens 32 --seed 1,2,3 --ids > base.txt
$env:YOUR_KNOB = "1"
.\build\rocminfer_run.exe model.gguf 'prompt' --tokens 32 --seed 1,2,3 --ids > opt.txt
Compare-Object (Get-Content base.txt) (Get-Content opt.txt)
```

### Step 6: Regression check

```powershell
.\scripts\benchmark-gfx1031.ps1 -Model model.gguf
ctest --test-dir build --output-on-failure
```

### Roofline reference

The `rocminfer_perf_chase roofline` command prints the device's theoretical
peaks. For the RX 6700 XT (gfx1031), the key hardware constants:

| Constant | Value | Source |
|----------|-------|--------|
| Memory bandwidth | ~512 GB/s | 16 Gbps × 256-bit bus |
| Compute units (WGPs) | 20 | HIP `multiProcessorCount` (40 CUs / 2) |
| Core clock | ~2.4–2.6 GHz | `hipDeviceProp::clockRate` |
| L2 cache | 3 MiB | `hipDeviceProp::l2CacheSize` |

Peak INT8 TOPS and FP16/FPLOPS are derived from CU count × dual-issue pipes ×
MACs/clock × core clock. A kernel at 80%+ of peak bandwidth is well-optimized.
Below 50% has significant headroom. Run the tool for exact numbers on your
hardware.

Full guide: [`docs/PERFORMANCE_CHASE_GUIDE.md`](docs/PERFORMANCE_CHASE_GUIDE.md).

---

## Model families

| Family | Architecture | Examples | Notes |
|--------|-------------|----------|-------|
| `dense` | llama/mistral/qwen2/gemma | Llama-3.2-1B, Mistral-7B, Gemma-2 | Standard transformer, GQA |
| `qwen35` | qwen35 | Qwen3.5-9B | GDN attention, static config |
| `qwen35moe` | qwen35moe | Qwen3.5-35B-A3B, Ornith-1.5 | GDN + MoE + NextN |
| `qwen3moe` | qwen3moe | Qwen3-MoE | Standard MoE |
| `qwen4exp` | qwen4exp | Qwen3.8-Flash | Index-head routing, 256 experts |
| `deepseek2` | deepseek2 | DeepSeek-Coder-V2-Lite | MLA attention, shared experts |
| `deepseek4` / `deepseek_v41` | deepseek41 | DeepSeek-V4, V4.1 | Next-gen DeepSeek MoE |
| `gemma4` | gemma4 | Gemma-3, Gemma-4 | Per-layer KV heads, SWA |
| `inkling2` | inkling2 | Neutrino-2 | Trellis-coded experts |
| `hy4` | hy4 | Hybrid attention (MLA) | Engram n-gram routing |
| `flint` | flint | Flint recurrent | Hybrid dense/recurrent blocks |
| `laguna` | laguna | Laguna-XS | Sliding window + sparse attention |
| `k2` | k2-horizon | K2-Horizon-MoVA | MoVA value experts |

---

## Quant formats

**28 GGUF quant formats supported:**

Q2_0, Q2_K, Q3_0, Q3_K, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_0, Q6_K, Q8_0,
IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS,
MXFP4 (E2M1 + E8M0 scale), NVFP4, TQ1_0, TQ2_0 (trellis),
plus ROCm-native variants (ROCMFPX, ROCMFP4, ROCMI4, Q4_K_NATIVE).

**ROCm-native weight formats:**

| Type code | Format | Kernel |
|-----------|--------|--------|
| 200 | 2-bit packed (16 weights per uint32) | `bitpacked_gemv_2bit_kernel` |
| 201 | Ternary (-1/0/+1, 4 per byte) | `ternary_lut_gemv_kernel` |

**KV cache codecs:** BF16, INT8, ROT2-8, KIVI (INT8 K + BF16 V), NVFP4, VQ.

---

## Architecture

```
src/core       device, streams, memory tiers, tracing, DecodeParams
src/ops        HIP kernels (quant, attention, GDN, MoE, trellis, sampling)
               — 21+ __global__ kernels, 236 env-var dispatch knobs
src/moe        grouped MoE executor, tiered weight cache, prefill driver
src/kv         KV codecs, paged KV pool (4 KiB pages, LRU, CoW, prefetch)
src/artifact   GGUF reader, memory-mapped file
src/runtime    weight cache, envelope planner, batching, drafting, KV_HOST
               — 117+ paper integrations, 15 dispatch hub methods
src/families   one directory per model family (13 families)
src/text       tokenizer (BPE/SPM), chat templates, Jinja, grammar, decode_single
src/adaptive   11-subsystem adaptive engine (MIP, AIRS, URIM, KIAE, ...)
tools          CLI tools (run, serve, retile, tokenize, bench, perf_chase, perf_ab)
tests          27 test files, 25 CTest targets
scripts        benchmark scripts, trace analyzer, perf chase workflow
docs           architecture, tuning guide, research analysis, paper index
third_party    cpp-httplib, libmdbx, llama-jinja, nlohmann/json, utf8proc, xgrammar
```

### Key source files

| File | Lines | Contents |
|------|-------|----------|
| `src/ops/ggml_ops.hip` | ~21,500 | All HIP kernels: matmul, attention, MoE, trellis, quant, sampling |
| `src/runtime/gguf_runtime_impl.h` | ~24,000 | Runtime: dispatch hub, 117+ papers, cache, batching, drafting |
| `src/ops/ggml_kernels.h` | ~680 | Kernel launch declarations |
| `src/kv/paged_kv_pool.h` | ~884 | Paged KV: LRU, dirty tracking, CoW, fork/restore |
| `src/core/device.h` | ~173 | Device/Stream/Event/DeviceBuffer/PinnedBuffer/DeviceArena |

### HIP kernels

| Kernel | Purpose |
|--------|---------|
| `matmul_q8_0_i8_f32` | Q8_0 tiled GEMM (prefill) |
| `matmul_f32` | Dispatch GEMM (all types, prefill + decode) |
| `attention_gqa_f32` | GQA attention (BF16/FP16 KV) |
| `attention_gqa_bf16_dot2` | FP16 dot2 attention |
| `attention_gqa_async_doublebuf` | Double-buffered async attention |
| `bitpacked_gemv_2bit` | 2-bit packed decode GEMV (type 200) |
| `ternary_lut_gemv` | Ternary LUT decode GEMV (type 201) |
| `stream_k_matmul` + `stream_k_reduce` | Stream-K parallel matmul |
| `rmsnorm_f32` | RMSNorm + weight |
| `silu_mul_f32` | Fused SiLU×Up (SwiGLU) |
| `route_sigmoid_topk_f32` | MoE router (sigmoid + top-k) |
| `grouped_moe_reduce_f32` | Grouped MoE weighted reduction |
| `trellis_rotate_quant` | Trellis rotate R^T + quantize |
| `trellis_moe_reduce` | Deterministic MoE reduction |
| `kv_dequant_kivi_bf16` | KIVI KV dequantization |

---

## Benchmark results

### RX 6700 XT (gfx1031) — standalone benchmark (5-run median)

Llama-3.2-1B Q8_0, standalone prefill (pp512, context 2048) and decode (tg128,
context 512) — directly comparable to `llama-bench`:

| Metric | RocmInfer | llama.cpp ref | Delta |
|--------|----------:|--------------:|-------|
| Prefill pp512 | 5,799.9 tok/s | 6,369 tok/s | -8.9% |
| Decode tg128 | 221.5 tok/s | 108.75 tok/s | +103.7% |

Full prefill sweep (context 2048): p32 3,437 — p128 4,415 — p512 5,800 —
p1024 5,379 — p2048 4,594 — p4096 3,532 tok/s.

Full decode sweep (context 512): tg128 221.5 — tg256 211.1 — tg512 194.7 tok/s.

Evidence: [`docs/research/GFX1031_VALIDATION_STATUS.md`](docs/research/GFX1031_VALIDATION_STATUS.md),
`artifacts/benchmarks/benchmark-gfx1031-separated/`.

### Other models (benchmark runs)

| Model | Prefill tok/s | Decode tok/s |
|-------|-------------:|-------------:|
| Qwen3.5-9B Q4_K_M | 312 | 49 |
| Qwen3.5-35B-A3B Q4_K_XL (device-routed) | 48 | 47 |
| DeepSeek-Coder-V2-Lite Q4_K_M | 151 | 42 |
| Muse-Glimmer-1.5-30B Ora 2.5bpw | 41 | 19 |

### Per-kernel trace evidence

| Kernel | Bandwidth | Notes |
|--------|-----------|-------|
| Dense Q8_0 prefill | 379.5 GB/s | ~74% of peak |
| Dense Q6_K/Q5_K decode | 155–335 GB/s | Memory-bound |
| MXFP4 grouped gate/up (prefill) | 63–74 GB/s | |
| MXFP4 grouped gate/up (decode) | 116–118 GB/s | |

### Model matrix (42 models, screening run)

A one-run-per-model screening with a fixed 512-token prompt, context 2048,
chunk 512, 128 requested tokens. These are screening numbers, not a stable
leaderboard. Full results in
[`artifacts/benchmarks/RESULTS_2026-12-29.md`](artifacts/benchmarks/RESULTS_2026-12-29.md).

| Model | Prefill tok/s | Decode tok/s |
|-------|-------------:|-------------:|
| Bitnet-SmolLM 135M Q8_0 | 54,340 | 993 |
| BitNet 1.58 2B TQ2_0 | 2,521 | 123 |
| Llama-3.2 1B Q8_0 | 5,711 | 166 |
| Ternary Bonsai 2 2B PTQ1_0 | 1,864 | 362 |
| MiniCPM5 2B Q4_K_M | 732 | 52 |
| Qwen3.5 9B Q4_K_M | 425 | 19 |
| Qwen3.5 35B-A3B Q4_K_XL | 50 | 27 |
| Gemma-4 26B-A4B Q2_K_XL | 96 | 38 |

---

## Credits & references

### Third-party libraries

| Library | Purpose | License |
|---------|---------|---------|
| [cpp-httplib](https://github.com/yhirose/cpp-httplib) | HTTP server for `rocminfer_serve` | MIT |
| [libmdbx](https://github.com/erthink/libmdbx) | MDBX key-value store for adaptive MIP profiles | OpenLDAP |
| [llama-jinja](https://github.com/ggerganov/llama.cpp) | Jinja2-subset chat template engine (extracted) | MIT |
| [nlohmann/json](https://github.com/nlohmann/json) | JSON parsing/serialization | MIT |
| [utf8proc](https://github.com/JuliaStrings/utf8proc) | Unicode normalization for tokenizer | MIT |
| [xgrammar](https://github.com/mlc-ai/xgrammar) | Grammar-constrained sampling | Apache 2.0 |

### Papers implemented (117+)

The full index with every paper, what was taken, and env switch is in
[`docs/CONSOLIDATED_PAPER_ANALYSIS.md`](docs/CONSOLIDATED_PAPER_ANALYSIS.md).
Key papers by category:

**MoE routing & expert prefetch:**

| Paper | arXiv | Implementation |
|-------|-------|----------------|
| FATE | 2502.12224 | Inter-layer expert prefetch |
| SAKI | 2608.03228 | Score-aware routing frequency EMA |
| SeqMoE | 2609.12978 | Forecast eviction |
| Mira HOT+STAGE | 2609.38090 | Two-tier cache + telemetry rebalance |
| ExpertFlow | 2410.17954 | Eviction with correction |
| AcceptMoE | 2608.02989 | Residency-aware expert sizing |
| LayerScope | 2509.23638 | Cross-layer scheduling |
| CECAR | 2611.20119 | Reuse-distance-aware routing |
| Edge0 | 2609.18063 | Trained prerouter + recovery |
| Elbow routing | 2608.04401 | Dynamic top-K (Kneedle criterion) |
| FreeToken | 2608.16157 | Bandwidth-adaptive CPU/GPU MoE split |
| MonoMoE | 2609.04244 | Fused mega-kernel MoE |

**KV cache compression & eviction:**

| Paper | arXiv | Implementation |
|-------|-------|----------------|
| AnchorKV | 2608.02901 | Anchor position retention |
| QEvict | 2608.05326 | Quantization-aware eviction |
| ReadKV | 2610.11245 | Read-aware KV management |
| TempoKV | 2609.35065 | Temporal KV scheduling |
| OasisKV | 2608.08097 | Oasis KV cache |
| DeferKV | — | Deferred KV eviction (host-backed) |
| PagedAttention | 2309.06180 | Paged KV pool (vLLM) |
| KIVI | 2402.02750 | INT8 K + BF16 V KV quantization |

**Attention optimization:**

| Paper | arXiv | Implementation |
|-------|-------|----------------|
| HiSparse | 2608.07009 | Hierarchical sparse attention |
| LongCat | 2608.01662 | Long-context sparse attention |
| ATFlash | 2608.02947 | Adaptive tile sparse attention |
| LLM in a Flash | 2609.16161 | Flash as compute tier |
| Dual-QK | — | Dual query-key attention |

**Quantization:**

| Paper | arXiv | Implementation |
|-------|-------|----------------|
| Duorate | 2610.13328 | Dual-rate quantization |
| PolyQ | 2607.14618 | Polynomial quantization |
| VLCQ | 2610.15092 | Variable-length code quantization |
| ArcQuant | 2608.14150 | Arc quantization |
| ResidualQuant | — | Residual quantization |
| RotaryQuant | — | Rotary quantization |

**Speculative decoding:**

| Paper | arXiv | Implementation |
|-------|-------|----------------|
| SpecStream | 2609.33184 | Speculative streaming |
| AMTP | 2610.28619 | Adaptive multi-token prediction |
| BitNest | 2610.02800 | Nested bit-level speculation |
| SwitchSD | 2609.20186 | Smart copy/retrieval speculative decoding |
| BoleTree | 2608.01651 | Tree speculation for hybrids |
| DLoop | 2610.07659 | Verify less often |

**Tokenization:**

| Paper | arXiv | Implementation |
|-------|-------|----------------|
| SieveTok | 2612.28884 | Whole-token vocab lookup fast path |

### Papers rejected

| Paper | Reason |
|-------|--------|
| BlockBPE (2507.11941) | Drops regex pre-tokenization → not bit-exact → breaks prefix-cache hashing |
| GPU tokenization for decode | Decode is memory-bound; tokenization is one-time prefill cost |
| BlockBPE for decode path | Bit-ordering mismatch, >10% token ID drift |

### Repository references

| Project | What was adapted |
|---------|------------------|
| [llama.cpp](https://github.com/ggerganov/llama.cpp) | Expert cache design (#29887, #30112, #29949), GGUF format, Jinja template engine |
| [vLLM](https://github.com/vllm-project/vllm) | PagedAttention concept, continuous batching |
| [ashhart/HKV](https://github.com/ashhart/HKV) | HorizonKV double-buffered async KV prefetch |
| [joshuaswarren/neuralsplice](https://github.com/joshuaswarren/neuralsplice) | Adaptive engine architecture, Neural Reflex/Conductor concept |

### Diagnostic methodologies

Analysis was structured using four reference frameworks (applied as
methodologies, not literal execution modes):

- **sherlock-it** — Baseline → Decompose → Instrument → Investigate
- **goli-mat-de** — Pipeline decomposition into measurable stages
- **ponytail-diag** — Pulling apart tight inner loops for serial dependencies
- **demoscene** — Cycle-counting, kernel-fusing, allocation-eliminating mindset

---

## Documentation

| Document | Contents |
|----------|----------|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Layer boundaries and ownership |
| [`docs/PERFORMANCE_CHASE_GUIDE.md`](docs/PERFORMANCE_CHASE_GUIDE.md) | Performance chase toolkit guide |
| [`docs/CONSOLIDATED_PAPER_ANALYSIS.md`](docs/CONSOLIDATED_PAPER_ANALYSIS.md) | Full paper index (117✅ / 29🚫) |
| [`docs/HIP_KERNEL_OPPORTUNITIES.md`](docs/HIP_KERNEL_OPPORTUNITIES.md) | Kernel optimization roadmap |
| [`docs/IMPLEMENTATION_STATUS.md`](docs/IMPLEMENTATION_STATUS.md) | Implementation status summary |
| [`docs/MODEL_SUPPORT.md`](docs/MODEL_SUPPORT.md) | Model family support matrix |
| [`docs/PERFORMANCE_AND_OPTIMIZATION.md`](docs/PERFORMANCE_AND_OPTIMIZATION.md) | Optimization analysis |
| [`docs/RESEARCH_EVALUATION.md`](docs/RESEARCH_EVALUATION.md) | Research evaluation summary |
| [`docs/research/IMPLEMENTATION_INDEX.md`](docs/research/IMPLEMENTATION_INDEX.md) | Detailed paper/project index |
| [`docs/research/GFX1031_VALIDATION_STATUS.md`](docs/research/GFX1031_VALIDATION_STATUS.md) | gfx1031 validation status |
| [`artifacts/benchmarks/RESULTS_2026-12-29.md`](artifacts/benchmarks/RESULTS_2026-12-29.md) | Model matrix results |

### Windows notes

- **One GPU process at a time.** WDDM does not time-slice VRAM well between
  processes. ~15-second spacing between benchmark runs.
- **Paths with spaces.** Always quote model paths: `'C:\My Models\model.gguf'`.
- **UTF-8 prompts.** PowerShell may mangle non-ASCII. Use `--prompt-file` or
  pipe to `rocminfer_tokenize` via stdin.
- **VRAM envelope.** `--vram-mib` is the whole VRAM budget (weights + KV +
  scratch). For 12 GB cards, `--vram-mib 8000` is safe. `--host-mib` controls
  host RAM expert cache.
- **GDS disabled on WDDM.** GPU Dispatch System is not available on Windows.
  The SCMU diagnostic is workgroup-local only. A future Linux/KFD backend would
  enable GDS.

---

## License

This project is developed by Maxritz. See the repository for license details.
Third-party libraries retain their respective licenses (see
`third_party/*/LICENSE` where bundled; libmdbx carries its OpenLDAP license
notice in the source headers).
