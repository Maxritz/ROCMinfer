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

- **Pure HIP/ROCm** — no CUDA, no cuBLAS. Hand-written HIP kernels target
  `gfx1031` (RDNA2) with SDOT4 dot-product int8 and FP16 dual-issue.
- **rocBLAS HH_HPA Tensile FP16 GEMM** (`src/ops/rocblas_gemm.hip`, built with
  `-DROCMINFER_USE_ROCBLAS=ON`) — direct-to-FP16 dequant with 4096-row strip
  tiling and `f16` in/out + `f32` accumulate (`HH_HPA`), hitting tuned
  `gfx1031` Tensile assembly for high-throughput prefill (`tokens >= 768` or
  non-SDOT4/x2 paths).
- **GGUF-native** — weights are memory-mapped directly from `.gguf` files. No
  conversion step, no sidecar files, no host-copy of the full model.
- **Streaming weight cache** — bounded VRAM tile cache with an LRU pool and
  pinned-host staging ring. Models larger than VRAM stream through a small
  pinned buffer, overlapping H2D copies with compute.
- **CPU fallback** — `ROCMINFER_CPU_BACKEND=1` runs the full engine on Zen3 AVX2
  with the same quant formats and dequant kernels. No GPU required.
- **Bit-exact greedy decode** — token IDs are deterministic for a given prompt +
  seed. Every optimization is verified against the unoptimized baseline before
  merge.

### MoE (Mixture-of-Experts)

- **Tiered expert cache with ReBAR / Smart Access Memory** — GPU VRAM hot tier +
  zero-copy ReBAR-mapped pinned host RAM warm tier + disk cold tier. The host
  expert cache auto-sizes up to 75% of available RAM (capped to model expert
  footprint + 512 MiB, up to 32 GiB), delivering zero host evictions on 48 GB
  systems. LRU eviction with dirty tracking, `begin_host_expert_pass` eviction
  guards, and async prefetch.
- **Async prefill pump** — overlaps host-to-device expert prefetching with
  compute during multi-chunk MoE prefill (disable via
  `ROCMINFER_RDNA2_NO_PREFILL_PUMP=1`).
- **Device-routed MoE decode** — routing histograms and expert dispatch run
  entirely on-device for decode (no host readback per token), with single-window
  ReBAR zero-copy dispatch and shared `prepare_a8_activation` across windows.
- **Tiled INT8 & grouped MoE GEMM** — fused gate-up + SiLU/GeGLU and fused down
  + scatter with deterministic reduction (no atomicAdd + memset). Tiled INT8
  MoE kernels cover `Q4_0`, `Q4_K`, `MXFP4`, and `Q6_K`, automatically selecting
  `NT=64` for `tokens >= 1024`.
- **15 dispatch hub methods** — every routing, cache, attention, and quantization
  decision flows through a central dispatch hub with 236 env-var knobs.

### Attention

- **GQA BF16/FP16 attention** with sliding window and global sink support.
- **Split-KV decode** (`split_chunks=8`, enabled by default across `dense`,
  `qwen35`, `qwen35moe`, `qwen3moe`, `qwen4exp`, `gemma4`, and `laguna`) —
  prevents low-CU under-occupancy on long-context FP16/BF16 KV decode (nearly
  doubling `Qwen3.5-35B` FP16 decode at `ctx=32768`). Disable with
  `ROCMINFER_RDNA2_NO_SPLIT_KV=1`.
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
- **KV quantization codecs** (`ROCMINFER_RDNA2_KV_ROT_MODE`) — `rot4`, `rot8`,
  `rot2`, `k8v4`, `k4v8`, `nvfp4`, `nvfp4-qjl`, `kivi`, `kivi-k2v1`, `kvlinc`,
  `kvlinc-qjl`, `flagrot`, `flagrot-qw`, `saw-int4`, and `off`.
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
  `bitpacked_gemv_2bit_kernel` for ternary/2-bit model decode.
- **Ternary LUT GEMV** (type 201) — lookup-table-based decode for ternary
  (-1/0/+1) weight models (BitNet 1.58b, Ternary Bonsai).
- **Weight format conversion** (`src/ops/weight_format_convert.h`) — converts
  float weights to 2-bit packed or ternary at load time.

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
toolchain (`<ROCM_PATH>`) targeting the AMD Radeon RX 6700 XT (`gfx1031`) via the
WDDM driver. The build auto-stages ROCm runtime DLLs (`amdhip64_7.dll`,
`amd_comgr.dll`, `rocm_kpack.dll`) next to every executable, so the `build/`
directory is self-contained — no system PATH changes.

All PowerShell examples use backtick (`` ` ``) for line continuation and
`<MODELS_DIR>` / `<ROCM_PATH>` placeholders so paths stay portable across
machines and drives.

### Requirements

- [ROCm](https://rocm.docs.amd.com/) (pass via `-DROCM_PATH=<ROCM_PATH>`)
- CMake >= 3.24
- Ninja

### Build

```powershell
# Recommended build (enables rocBLAS HH_HPA Tensile FP16 prefill GEMM)
cmake -S . -B build -G Ninja -DROCM_PATH=<ROCM_PATH> -DCMAKE_BUILD_TYPE=Release -DROCMINFER_USE_ROCBLAS=ON
cmake --build build -j 8
```

HIP device LTO is explicitly disabled by default. Keep it off for routine gfx1031
builds; enabling it can make HIP device linking much slower without a measured
inference benefit. The generated HIP commands include `-fno-offload-lto` unless
`-DROCMINFER_HIP_OFFLOAD_LTO=ON` is deliberately selected.

For gfx1031, CMake also builds `src/ops/q8_hsaco_kernels.hip` as a standalone
device-only HSACO and stages `rocminfer_q8_gfx1031.hsaco` beside the executables.
That code-object path has no device link/LTO step. The kernel source is excluded
from the main ops library so it is compiled once, and edits to it regenerate the
HSACO instead of leaving the runner to load an old code object from the build
directory.

To build without rocBLAS (pure hand-written HIP kernels only):
```powershell
cmake -S . -B build -G Ninja -DROCM_PATH=<ROCM_PATH> -DCMAKE_BUILD_TYPE=Release -DROCMINFER_USE_ROCBLAS=OFF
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
| `ROCM_PATH` | `<ROCM_PATH>` | ROCm installation root |
| `ROCMINFER_GPU_ARCHS` | `gfx1031` | HIP offload architectures |
| `ROCMINFER_HIP_OFFLOAD_LTO` | OFF | HIP device LTO; leave off for normal Windows builds |
| `ROCMINFER_USE_ROCBLAS` | OFF | Link rocBLAS (`src/ops/rocblas_gemm.hip`) for `HH_HPA` FP16 prefill GEMM (**recommended ON**) |
| `ROCMINFER_USE_HIPBLASLT` | OFF | Link hipBLASLt for dense GEMM |
| `ROCMINFER_USE_HIPCUB` | OFF | hipCUB device reductions |
| `ROCMINFER_USE_ROCRAND` | OFF | rocRAND sampling |
| `ROCMINFER_BUILD_TESTS` | ON | Build test executables |

---

## Quick start

**Dense text generation:**
```powershell
./build/rocminfer_run.exe "<MODELS_DIR>/Llama-3.2-1B-Instruct-Q8_0.gguf" `
  "Write a short story about a robot learning to paint." `
  --tokens 100 --context 512 --warmup 1 --ids
```

**Large MoE hybrid VRAM + RAM offload (12 GB VRAM + ReBAR/SAM):**
```powershell
./build/rocminfer_run.exe "<MODELS_DIR>/Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf" `
  "Explain quantum computing in one paragraph." `
  --tokens 64 --context 32768 --chunk 2048 --vram-mib 9000 --warmup 1 --ids
```

**Long-context quantized KV (`rot8` / `rot4` / `k8v4`):**
```powershell
$env:ROCMINFER_RDNA2_KV_ROT_MODE = "rot8"
./build/rocminfer_run.exe "<MODELS_DIR>/Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf" `
  "Summarize the key tradeoffs in sparse MoE architectures." `
  --tokens 64 --context 32768 --chunk 2048 --vram-mib 9000 --warmup 1 --ids
Remove-Item Env:ROCMINFER_RDNA2_KV_ROT_MODE
```

**Benchmark prefill and decode (dense or MoE):**
```powershell
./build/rocminfer_run.exe "<MODELS_DIR>/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf" benchmark `
  --seed 1,2,3,4,5,6,7,8 --tokens 32 --context 2048 --chunk 512 `
  --warmup 1 --bench-runs 3 --ids
```

**Speculative decoding (`--lookup`, `--spec`/`--mtp`, `--dflash`):**
```powershell
# Lossless context-lookup n-gram speculation
./build/rocminfer_run.exe "<MODELS_DIR>/gemma-4-26B_q4_0-it.gguf" `
  "Repeat the exact sequence and continue..." --lookup 4 --tokens 64 --vram-mib 9000 --ids

# MTP head speculation (embedded or standalone --mtp file)
./build/rocminfer_run.exe "<MODELS_DIR>/Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf" `
  "Write a concise binary search in C++." --spec 3 --tokens 64 --vram-mib 9000 --ids

# DFlash block-diffusion drafter
./build/rocminfer_run.exe "<MODELS_DIR>/model.gguf" `
  "Prompt text" --dflash "<MODELS_DIR>/dflash-draft.gguf" --dflash-tokens 4 --tokens 64 --ids
```

**Serve an OpenAI / Anthropic-compatible HTTP API:**
```powershell
./build/rocminfer_serve.exe "<MODELS_DIR>/Llama-3.2-1B-Instruct-Q8_0.gguf" --port 8080 --context 4096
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
| `--stats` | off | Print final runtime/cache statistics |
| `--seed IDS` | none | Comma-separated seed token IDs for reproducible output |
| `--trace FILE` | off | Write JSONL per-kernel trace to FILE |
| `--adaptive FILE` | off | Path to persistent adaptive profile (JSON/MDBX) |
| `--capability-manifest FILE` | off | Path to device/model capability manifest JSON |
| `--prompt-file FILE` | off | Read prompt from file |
| `--requant N` | 0 | Runtime requantize dense weights to N bits (4/8/16) |
| `--ppl` | off | Perplexity evaluation mode |
| `--ppl-bos N` | off | Prepend BOS token ID N for perplexity scoring |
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

# Expert prefetch knobs; experimental tiered cache is opt-in pending parity fix
$env:ROCMINFER_RDNA2_FATE_PREFETCH = "1"     # inter-layer expert prefetch
$env:ROCMINFER_RDNA2_SAKI = "1"              # routing frequency EMA
$env:ROCMINFER_RDNA2_FREE_TOKEN = "1"        # CPU/GPU MoE split
$env:ROCMINFER_RDNA2_COPY_STREAM = "1"       # dedicated copy stream
$env:ROCMINFER_RDNA2_CACHE_DEBUG = "1"       # print hit/miss stats
$env:ROCMINFER_RDNA2_TIERED_MOE = "1"        # experimental; current Qwen35 parity issue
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

### Key environment variables

The engine exposes **236 opt-in environment variables**. Most tuning variables
default to off. `ROCMINFER_RDNA2_TIERED_BATCH_READ=1` opts into batched,
bounded host-tier reads; it remains off by default until cold-storage testing
shows a repeatable win over the sequential fallback.

**Most impactful knobs** (measure with `rocminfer_perf_ab`):

| Variable | Category | Effect |
|----------|----------|--------|
| `ROCMINFER_RDNA2_NO_ROCBLAS=1` | GEMM | Opt out of rocBLAS `HH_HPA` Tensile FP16 prefill GEMM (on by default when built with `-DROCMINFER_USE_ROCBLAS=ON`) |
| `ROCMINFER_RDNA2_NO_SPLIT_KV=1` | Attention | Opt out of split-KV decode (`split_chunks=8` is on by default for FP16/BF16 KV) |
| `ROCMINFER_RDNA2_NO_PREFILL_PUMP=1` | MoE | Opt out of async MoE prefill prefetch pump |
| `ROCMINFER_RDNA2_KV_ROT_MODE=<mode>` | KV | Quantized/rotated KV codec: `rot4`, `rot8`, `rot2`, `k8v4`, `k4v8`, `nvfp4`, `nvfp4-qjl`, `kivi`, `kivi-k2v1`, `kvlinc`, `kvlinc-qjl`, `flagrot`, `flagrot-qw`, `saw-int4`, `off` |
| `ROCMINFER_RDNA2_KV_ROT4=1` | KV | Shorthand for `ROCMINFER_RDNA2_KV_ROT_MODE=rot4` |
| `ROCMINFER_RDNA2_NO_A8_X2=1` | Quant | Disable double-pass A8 activation scaling |
| `ROCMINFER_RDNA2_NO_TILED_MOE=1` | MoE | Disable tiled INT8 MoE GEMM (`Q4_0`, `Q4_K`, `MXFP4`, `Q6_K`) |
| `ROCMINFER_RDNA2_KV_HOST` | KV | Offload KV cache to host RAM |
| `ROCMINFER_RDNA2_GRAPH_CAPTURE` | Decode | HIP graph capture for single-token decode (experimental) |
| `ROCMINFER_RDNA2_FREE_TOKEN` | MoE | Bandwidth-adaptive CPU/GPU MoE split |
| `ROCMINFER_RDNA2_TIERED_BATCH_READ=1` | MoE/SSD | Batch current active experts' stored GGUF reads within the bounded host tier (experimental; default off) |
| `ROCMINFER_RDNA2_TIERED_ASYNC_READ=1` | MoE/SSD | Opt-in async batch of stored expert reads into reserved bounded host slots; joins before consumption (experimental; default off) |
| `ROCMINFER_RDNA2_TIERED_MOE=1` | MoE/SSD | Opt-in `ExpertStore`/`TieredWeightCache` path; disabled by default while Qwen35 cross-process parity is investigated |
| `ROCMINFER_RDNA2_FATE_PREFETCH` | MoE | Inter-layer expert prefetch |
| `ROCMINFER_RDNA2_DEVICE_MOE` | MoE | Device-routed MoE decode (no host readback) |
| `ROCMINFER_RDNA2_DEV_ROUTE=1` | MoE | Experimental Qwen3.5 device-resident route path; opt-in pending cross-process greedy-ID parity validation |
| `ROCMINFER_RDNA2_ATTN_DOT2` | Attention | FP16 dot2 attention |
| `ROCMINFER_RDNA2_SPARSE_ATTN` | Attention | Sliding window + sinks + block-sparse |
| `ROCMINFER_RDNA2_INNER_LOOP` | Quality | Training-free block re-application (R times) |
| `ROCMINFER_RDNA2_ELBOW_ROUTING` | MoE | Per-token dynamic top-K |
| `ROCMINFER_RDNA2_HOT_SET` | MoE | Mira per-layer expert hot-set protection |
| `ROCMINFER_RDNA2_A8_DECODE` | Quant | Int8 decode GEMV |
| `ROCMINFER_RDNA2_COPY_STREAM` | Transfer | Dedicated async copy stream |
| `ROCMINFER_CPU_BACKEND` | Backend | CPU fallback (AVX2) |

**Diagnostic knobs:**

| Variable | Effect |
|----------|--------|
| `ROCMINFER_RDNA2_MOE_DEBUG=1` | Print MoE cache, prefetch, and graph diagnostics |
| `ROCMINFER_RDNA2_CACHE_DEBUG` | Print cache hit/miss stats on shutdown |
| `ROCMINFER_RDNA2_SECTION_TIMER` | Print per-section timing (attn/moe/ple/hc) |
| `ROCMINFER_RDNA2_DISPATCH_LOG` | Log dispatch hub decisions |
| `ROCMINFER_RDNA2_SPEC_LOG` | Log speculative decoding acceptance |
| `ROCMINFER_RDNA2_CHAIN_STATS` | Print expert chain statistics |

---

## How to test

### Unit tests (28 CTest targets)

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
./scripts/benchmark-gfx1031.ps1 -Model "<MODELS_DIR>/model.gguf"
```

Sweeps prefill lengths (32, 128, 512, 1024, 2048, 4096) and decode lengths
(128, 256, 512) with warmup and multiple runs. Checks GPU is idle before
starting. Results saved to `artifacts/benchmarks/`.

**Model matrix benchmark:**
```powershell
./scripts/benchmark-model-matrix.ps1 -ModelPaths @("<MODELS_DIR>/m1.gguf","<MODELS_DIR>/m2.gguf")
```

**Kernel benchmark:**
```powershell
.\build\rocminfer_bench_kernel.exe --kernel all --json
```

**Matmul dispatch matrix:**
```powershell
.\build\rocminfer_bench_matmul_dispatch.exe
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
| Memory bandwidth | 384 GB/s peak external DRAM | 16 Gbps × 192-bit bus |
| Compute units | 40 CUs | AMD product specification; HIP may expose 20 WGPs |
| Core clock | up to 2.581 GHz boost | AMD product specification; sustained clocks vary |
| FP32 / FP16 peak | 13.21 / 26.43 TFLOPS | AMD product specification |
| L2 cache | 3 MiB reported by HIP | `hipDeviceProp::l2CacheSize` |

The external-memory roof is 384 GB/s; AMD lists 96 MiB Infinity Cache and up to
1,278 GB/s effective bandwidth for cache-resident traffic. Keep those two roofs
separate when interpreting traces. The `perf_chase roofline` estimates are
architecture-dependent and should not be treated as measured hardware limits.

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
tests          28 CTest targets
scripts        benchmark scripts, trace analyzer, perf chase workflow
docs           architecture, tuning guide, research analysis, paper index
third_party    cpp-httplib, libmdbx, llama-jinja, nlohmann/json, utf8proc, xgrammar
```

### Key source files

| File | Lines | Contents |
|------|-------|----------|
| `src/ops/ggml_ops.hip` | ~22,120 | All HIP kernels: matmul, attention, MoE, trellis, quant, sampling |
| `src/ops/rocblas_gemm.hip` | ~430 | rocBLAS `HH_HPA` Tensile FP16 prefill GEMM + direct-to-FP16 dequant |
| `src/runtime/gguf_runtime_impl.h` | ~30,570 | Runtime: dispatch hub, 117+ papers, cache, batching, drafting |
| `src/ops/ggml_kernels.h` | ~700 | Kernel launch declarations |
| `src/kv/paged_kv_pool.h` | ~884 | Paged KV: LRU, dirty tracking, CoW, fork/restore |
| `src/ops/weight_format_convert.h` | ~184 | Float → 2-bit/ternary weight conversion |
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

### Latest verified end-to-end results (RX 6700 XT, `gfx1031`)

All runs below are untraced, exclusive-GPU measurements with `--warmup 1 --ids`
and **exact greedy token ID parity** verified against baseline. Test platform:
AMD Radeon RX 6700 XT (`gfx1031`, 12 GB VRAM, 384 GB/s, 40 CUs, ReBAR / Smart
Access Memory enabled), Ryzen 5 5600X, 48 GB system RAM, Windows 11, ROCm 10,
built with `-DROCMINFER_USE_ROCBLAS=ON`. Test suite: **28/28 CTest PASS**.

| Model | Quant | Workload | KV / VRAM | Prefill (tok/s) | Decode (tok/s) | Speedup vs prior baseline |
|-------|-------|----------|-----------|----------------:|---------------:|---------------------------|
| Llama-3.2-1B-Instruct | Q8_0 | `p512 / tg64` | FP16 | **6,033.1** | **166.76** | +10.5% prefill (from 5,461.7) |
| Qwen3.5-9B | Q4_K_M | `p512 / tg16` | FP16 | **828.7** | **47.29** | +0.4% prefill, +2.2% decode (from 825.1 / 46.26) |
| Qwen3.5-9B | Q4_K_M | `p1024 / tg32` | FP16 | **928.3–934.3** | **45.14–46.13** | +8.7% prefill (from 859.5) |
| DeepSeek-Coder-V2-Lite-Instruct | Q4_K_M | `p512 / tg16` | FP16 | **1,017.1** | **81.93** | **1.79× prefill** (from 567.2), parity decode |
| Gemma-4-26B-it | Q4_0 | `p512 / tg16` | FP16, `--vram-mib 9000` | **275.7** | **15.00** | **+32.0% prefill** (from 208.9) |
| Qwen3.5-35B-A3B | UD-Q4_K_XL | `p2048 / tg32` | FP16, `ctx=2560`, `--vram-mib 9000` | **1,123.1–1,136.9** | **53.90** | **2.19× prefill, 1.83× decode** (from 512.9 / 29.40) |
| Qwen3.5-35B-A3B | UD-Q4_K_XL | `p2048 / tg32` | FP16, `ctx=32768`, `--vram-mib 9000` | **1,095.5** | **56.05** | **+13.5% prefill, 1.99× decode** (from 964.8 / 28.14) |
| Qwen3.5-35B-A3B | UD-Q4_K_XL | `p2048 / tg32` | `ROT8`, `ctx=32768`, `--vram-mib 9000` | **926.2** | **52.24** | — |
| Qwen3.5-35B-A3B | UD-Q4_K_XL | `p2048 / tg32` | `ROT4`, `ctx=32768`, `--vram-mib 9000` | **881.4** | **53.97** | — |

Key drivers behind these gains:
- **rocBLAS `HH_HPA` Tensile FP16 GEMM** (`src/ops/rocblas_gemm.hip`) + **tiled INT8 MoE GEMM** (`Q4_0`, `Q4_K`, `MXFP4`, `Q6_K`).
- **Auto-sized ReBAR host expert cache** (`host_cache_slots=10240`, `host_evictions=0` on `Qwen3.5-35B-A3B`), **async prefill pump**, and **single-window ReBAR zero-copy dispatch** with `begin_host_expert_pass` eviction protection.
- **Split-KV decode** (`split_chunks=8`) wired across all primary attention families (`Qwen3.5-35B-A3B` `ctx=32768` FP16 decode jumped from `28.14` to `56.05 tok/s`).

### Historical reference: Llama-3.2-1B vs llama.cpp (pp512 / tg128)

Earlier Windows gfx1031 no-device-LTO reference run (one warm-up and five
measured runs, pooled throughput; exact 512 seed IDs `1..512`, `ctx=2048`,
`chunk=512` for prefill; seed ID `1`, 128 generated tokens, `ctx=512` for
decode).

| Metric | RocmInfer (historical) | llama.cpp ref | Delta |
|--------|-----------------------:|--------------:|-------|
| Prefill pp512 | 4,576.7 tok/s | 6,369 tok/s | -28.1% |
| Decode tg128 | 224.12 tok/s | 108.75 tok/s | +106.1% |

The earlier stretch targets against these references were 7,642.8 tok/s prefill
(+20%) and 163.13 tok/s decode (+50%). Evidence:
[`docs/research/GFX1031_VALIDATION_STATUS.md`](docs/research/GFX1031_VALIDATION_STATUS.md),
[`docs/research/SHERLOCK_TRACE_Q8_PREFILL.md`](docs/research/SHERLOCK_TRACE_Q8_PREFILL.md).

### Historical pre-optimization baseline (prior run)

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

### Model matrix (42 models, historical screening run)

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
- **Paths with spaces.** Always quote model paths: `"<MODELS_DIR>/my model.gguf"`.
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
