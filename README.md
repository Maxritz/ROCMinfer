# RocmInfer

AMD-native LLM inference engine for ROCm/HIP on RDNA2-class GPUs (developed on
the RX 6700 XT, gfx1031). C++20 + HIP, built with the ROCm LLVM toolchain.

This is a from-scratch codebase — not a llama.cpp fork. GGUF weights are the
source of truth; the engine does not require CUDA, dequantized weight sidecars,
or lossy routing changes. Every optimization is measured before/after on the
same workload and verified with identical greedy IDs before merging.

For a consolidated review map, CPU-only test guidance, and the ready-to-paste
Arena.ai audit prompt, see [`docs/CPU_ONLY_AGENT_PACKET.md`](docs/CPU_ONLY_AGENT_PACKET.md).
Benchmark logs and JSONL traces are organized under [`artifacts/`](artifacts/README.md).

## Current status and scores

The repo is active, but the requested performance goal is **not yet met in a
matched comparison**. The best supplied same-command Llama 1B Q8_0 `llama-bench`
OFF-route result is 7,082.61 tok/s prefill and 108.58 tok/s decode. It is ahead
of the user-provided 6,369 tok/s prefill reference by 11.2%, but decode is
essentially flat versus the 108.75 tok/s reference (-0.2%). The targets are
7,642.8 tok/s prefill (+20%) and 163.13 tok/s decode (+50%).

| Llama 3.2 1B Instruct Q8_0 | Prefill | Decode | Meaning |
|---|---:|---:|---|
| User-provided llama.cpp reference | 6,369 | 108.75 | Reference; original command/environment not independently reproduced here |
| Fast reference binary `06a0bf671` | 6,851.34 | 109.40 | User-reported matched `llama-bench` command |
| ROCmInfer OFF route | **7,082.61** | **108.58** | User-reported same command; +3.4% / -0.7% vs fast reference |
| Requested threshold vs llama.cpp reference | **7,642.8** | **163.13** | +20% prefill / +50% decode; neither met by the matched OFF result |

The full readable **45-model results list** (42 successful screens, 3
pre-inference failures), including per-model rates and caveats, is in
[`artifacts/benchmarks/RESULTS_2026-12-29.md`](artifacts/benchmarks/RESULTS_2026-12-29.md).

The `llama-bench` figures above were pasted into the project conversation; that
exact output is not a standalone file under `artifacts/`. Separate ROCmInfer
runner logs record 5,742.2 tok/s prefill and 221.19 tok/s decode for five-run
tests, but those use different timing paths and prompt/context conditions and
must not be presented as a matched `llama-bench` win. The recalled 224–225
tok/s decode peak has not been reproduced in the latest comparable run. See
[`docs/research/GFX1031_VALIDATION_STATUS.md`](docs/research/GFX1031_VALIDATION_STATUS.md)
and the [benchmark artifacts](artifacts/benchmarks/) for scope and raw logs.

**Implementation/validation snapshot:** the standalone gfx1031 HSACO currently
covers the Q8 kernel family; it is not a complete precompiled replacement for
all HIP kernels, which remain in the runtime DLL. CPU cache-budget, CPU pool,
sampler, host-Q8, trellis decoder, GGUF/mapped-file, and tokenizer/template
tests passed in the latest CPU-safe run (12/12). The full registered CTest set
contains GPU-dependent tests and was not rerun as part of that CPU-only check.
MoE/SSD streaming, Rot4 long-context operation, Neutrino GPU execution, and
other model families have logs and some successful smoke runs, but do not yet
have a complete, controlled, all-model validation matrix. Treat their existing
one-run results as diagnostic evidence, not settled performance scores.

---

## Platform

**Windows first.** RocmInfer is developed and tested on Windows 11 with the
ROCm LLVM toolchain (`C:/Rocm10`) targeting the AMD Radeon RX 6700 XT
(`gfx1031`) via the WDDM driver. The build system auto-stages the ROCm runtime
DLLs (`amdhip64_7.dll`, `amd_comgr.dll`, `rocm_kpack.dll`) next to every
executable at build time, so the `build\` directory is self-contained — no
system PATH changes required.

All commands below use PowerShell syntax. Backtick (`` ` ``) is the line
continuation in PowerShell (not `\`). Paths use backslashes.

## Build

Requires [ROCm](https://rocm.docs.amd.com/) (default `C:/Rocm10`), CMake >= 3.24
and Ninja, all on Windows.

```powershell
cmake -S . -B build -G Ninja -DROCM_PATH=C:/Rocm10 `
  -DCMAKE_BUILD_TYPE=Release -DROCMINFER_GPU_ARCHS=gfx1031 `
  -DROCMINFER_BUILD_TESTS=OFF
cmake --build build --parallel 6
```

Device offload LTO is deliberately **hard-disabled**. It has caused the large
`ggml_ops.hip` translation unit to invoke a roughly 1.7 GB `ld.lld` optimization
step on gfx1031. CMake now forces it off even when an existing build directory
contains a stale `ROCMINFER_HIP_OFFLOAD_LTO=ON` cache entry. The standalone Q8 HSACO
is compiled directly for `gfx1031` and loaded through the installed HIP module
ABI; it does not require rebuilding ROCm DLLs or enabling LTO. Tests and
benchmarks are excluded from the normal build so they do not trigger dozens of
extra executables and links.

If ROCm is installed elsewhere, point to it:

```powershell
cmake -S . -B build -G Ninja -DROCM_PATH=D:/ROCm `
  -DCMAKE_BUILD_TYPE=Release -DROCMINFER_GPU_ARCHS=gfx1031 `
  -DROCMINFER_BUILD_TESTS=OFF
```

The build produces four executables in `build\`:

| Executable | Purpose |
|---|---|
| `rocminfer_run.exe` | CLI inference — generate text from a prompt |
| `rocminfer_serve.exe` | HTTP server — OpenAI & Anthropic-compatible API |
| `rocminfer_tokenize.exe` | Tokenizer probe — encode/decode/roundtrip check |
| `rocminfer_retile.exe` | Offline trellis tile retiling tool |

## Test

Tests are opt-in. Configure them explicitly, then build the one needed target
instead of rebuilding every test and benchmark executable:

```powershell
cmake -S . -B build -G Ninja -DROCMINFER_BUILD_TESTS=ON `
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target rocminfer_test_q8_i8_matmul --parallel 6
ctest --test-dir build -R '^ops_q8_i8_matmul$' --output-on-failure
```

The suite currently registers 33 CTest targets, including quant dispatch coverage, matmul and
attention oracles, grouped-MoE oracles, trace schema checks, the gfx1031 SDOT4
GEMV probe, the WGP-local SCMU diagnostic, kernel-policy tests, MoE streaming
tests, the tiered weight cache test, trellis decode correctness, tokenizer
fast-path exactness, and the pure-ROCm source check.

---

## How to use

### 1. Generate text (`rocminfer_run`)

```powershell
.\build\rocminfer_run.exe <model.gguf> <prompt> [options]
```

**Basic generation:**

```powershell
.\build\rocminfer_run.exe 'C:\Models\Llama-3.2-1B-Instruct-Q8_0.gguf' `
  'Write a short story about a robot learning to paint.' `
  --tokens 100 --context 512 --warmup 1 --ids
```

**MoE model with host RAM expert cache** (for models that don't fit entirely in VRAM):

```powershell
.\build\rocminfer_run.exe 'C:\Models\Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf' `
  'Explain quantum computing in one paragraph.' `
  --tokens 100 --context 512 --vram-mib 8000 --host-mib 30000 --warmup 1 --ids
```

**With trace output** (per-kernel timing, transfers, route synchronization):

```powershell
.\build\rocminfer_run.exe 'C:\Models\Llama-3.2-1B-Instruct-Q8_0.gguf' `
  'Hello, world!' --tokens 16 --context 256 --warmup 1 `
  --trace "$env:TEMP\rocminfer_trace.jsonl"
```

**Seeded generation** (reproducible token IDs for testing):

```powershell
.\build\rocminfer_run.exe 'C:\Models\model.gguf' 'Tell me a joke.' `
  --tokens 32 --seed 271,248068,198 --ids
```

**Prompt from file** (for long prompts, avoids shell escaping issues):

```powershell
.\build\rocminfer_run.exe 'C:\Models\model.gguf' - --prompt-file prompt.txt --tokens 100
```

#### `rocminfer_run` options

| Option | Default | Description |
|---|---|---|
| `<model.gguf>` | (required) | Path to GGUF model file |
| `<prompt>` | (required) | Text prompt (use `-` with `--prompt-file`) |
| `--tokens N` | 32 | Number of tokens to generate |
| `--context M` | 4096 | Maximum context window |
| `--chunk C` | auto | Prefill chunk size (0 = per-family auto) |
| `--vram-mib N` | auto | VRAM weight cache budget in MiB |
| `--host-mib N` | auto | Requested host expert-cache budget in MiB; capped at 40 GiB and available RAM minus an 8 GiB reserve |
| `--seed-repeat IDS COUNT` | none | Repeat a comma-separated token-ID pattern to build a deterministic long prompt |
| `--warmup N` | 0 | Number of warmup runs (not measured) |
| `--bench-runs N` | 1 | Number of measured benchmark runs |
| `--requests N` | 1 | Number of sequential requests |
| `--a8` | off | Allow A8 linear policy (int8 weights) |
| `--ids` | off | Print generated token IDs (for verification) |
| `--seed IDS` | none | Comma-separated seed token IDs for reproducible output |
| `--trace FILE` | off | Write JSONL per-kernel trace to FILE |
| `--prompt-file FILE` | off | Read prompt from file |
| `--requant N` | 0 | Runtime requantize dense weights to N bits |
| `--ppl` | off | Perplexity evaluation mode |
| `--ppl-file FILE` | off | Perplexity on a text file |
| `--bos N` | off | Generate starting from BOS token ID N |

**Speculative decoding options:**

| Option | Description |
|---|---|
| `--spec N` | Multi-token prediction (MTP) draft tokens |
| `--mtp FILE` | Path to MTP draft model |
| `--dflash FILE` | Path to DFlash draft model |
| `--dflash-tokens N` | DFlash draft token count |
| `--lookup N` | Lookup speculation draft token count |

### 2. Serve an API (`rocminfer_serve`)

```powershell
.\build\rocminfer_serve.exe <model.gguf> [options]
```

```powershell
.\build\rocminfer_serve.exe 'C:\Models\Llama-3.2-1B-Instruct-Q8_0.gguf' --port 8080
```

This starts an HTTP server with three API surfaces:

| Endpoint | API | Streaming |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI Chat | Yes (`"stream": true`) |
| `POST /v1/completions` | OpenAI Completions | — |
| `POST /v1/messages` | Anthropic Messages | — |
| `GET /v1/models` | Model list | — |

**Streaming example** (OpenAI SSE):

```powershell
curl.exe -N http://localhost:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"rocminfer","messages":[{"role":"user","content":"Hello!"}],"stream":true,"max_tokens":64}'
```

**Non-streaming example:**

```powershell
curl.exe http://localhost:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"rocminfer","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":32}'
```

#### `rocminfer_serve` options

| Option | Default | Description |
|---|---|---|
| `<model.gguf>` | (required) | Path to GGUF model file |
| `--port N` | 8080 | HTTP listen port |
| `--context M` | 4096 | Maximum context window |
| `--chunk C` | auto | Prefill chunk size |
| `--a8` | off | Allow A8 linear policy |

### 3. Tokenizer probe (`rocminfer_tokenize`)

```powershell
.\build\rocminfer_tokenize.exe <model.gguf> [text...]
```

Encodes text arguments and prints token IDs + roundtrip verification. With no
text arguments, reads raw UTF-8 from stdin (the lossless way to hand UTF-8 to a
Windows process):

```powershell
Get-Content prompt.txt -Raw -Encoding UTF8 | .\build\rocminfer_tokenize.exe 'C:\Models\model.gguf'
```

### 4. Trellis retiling (`rocminfer_retile`)

For trellis-coded expert models (Neutrino-2 / inkling2), retiles the GGUF from
word-major to lane-major tile layout for coalesced GPU access. Lossless —
round-trip verified.

```powershell
.\build\rocminfer_retile.exe 'C:\Models\neutrino2.gguf' 'C:\Models\neutrino2_retiled.gguf'
```

The original GGUF remains canonical; the retiled layout is opt-in and detected
from GGUF metadata `trellis.layout_version`.

---

### Environment variables

The engine exposes 130+ opt-in environment variables for optimization features.
Set them in PowerShell before launching:

```powershell
$env:ROCMINFER_RDNA2_KV_HOST = "1"          # host-backed KV cache
$env:ROCMINFER_RDNA2_FREE_TOKEN = "1"       # bandwidth-adaptive CPU/GPU MoE split
$env:ROCMINFER_RDNA2_MOE_PREFETCH = "1"     # n-gram expert prefetch
.\build\rocminfer_run.exe 'C:\Models\model.gguf' 'Hello!' --tokens 32
```

Key variables:

| Variable | Default | Effect |
|---|---|---|
| `ROCMINFER_RDNA2_KV_HOST` | 0 | Offload KV cache to host RAM (bounded GPU staging) |
| `ROCMINFER_RDNA2_GRAPH_CAPTURE` | 0 | HIP graph capture for single-token decode |
| `ROCMINFER_RDNA2_GRAPH_CAPTURE_STEPS` | 8 | Dense device-chain graph group size (opt-in values: 16, 32, 64) |
| `ROCMINFER_RDNA2_FREE_TOKEN` | 0 | Bandwidth-adaptive CPU/GPU MoE split + async overlap |
| `ROCMINFER_RDNA2_MOE_PREFETCH` | 0 | N-gram expert prefetch into host tier |
| `ROCMINFER_RDNA2_INNER_LOOP` | 0 | Training-free inner loop (R re-applications) |
| `ROCMINFER_RDNA2_ELBOW_ROUTING` | 0 | Per-token dynamic top-K (Kneedle criterion) |
| `ROCMINFER_RDNA2_HOT_SET` | 0 | Mira per-layer expert hot-set auto-protection (K experts) |
| `ROCMINFER_RDNA2_PREFIX_CACHE` | unset | Multi-entry exact prompt prefix cache |
| `ROCMINFER_RDNA2_NO_DEV_ROUTE` | 0 | Disable device-routed MoE decode (host fallback) |
| `ROCMINFER_RDNA2_NO_TIERED_MOE` | 0 | Disable tiered expert cache (legacy inline logic) |
| `ROCMINFER_RDNA2_MXFP4_PREFILL` | 0 | 64×128 FP16-operand MXFP4 prefill tile |
| `ROCMINFER_CPU_BACKEND` | 0 | CPU fallback backend (keeps quants, AVX2 dot product) |
| `ROCMINFER_RDNA2_F16_RG` | 16 | Prefill FP16 register mapping (16=RG16, 32=RG32 diagnostic) |
| `ROCMINFER_RDNA2_COPY_STREAM` | unset | Enable dedicated copy stream for expert transfers |
| `ROCMINFER_RDNA2_CACHE_DEBUG` | unset | Print cache hit/miss stats on shutdown |
| `ROCMINFER_RDNA2_SECTION_TIMER` | unset | Print per-section timing (attn/moe/ple/hc) on shutdown |

### Windows notes

- **One GPU process at a time.** The WDDM driver does not time-slice VRAM well
  between processes. Run one `rocminfer_run` or `rocminfer_serve` at a time, with
  ~15-second spacing between benchmark runs.
- **Paths with spaces.** Always quote model paths: `'C:\My Models\model.gguf'`.
- **UTF-8 prompts.** PowerShell may mangle non-ASCII in arguments. For UTF-8
  prompts, use `--prompt-file` or pipe to `rocminfer_tokenize` via stdin.
- **VRAM envelope.** `--vram-mib` is the process's whole VRAM budget (weights +
  KV + scratch). For 12 GB cards, `--vram-mib 8000` is a safe default leaving
  room for the OS/desktop. `--host-mib` controls how much host RAM is used for
  the expert cache tier. It is a ceiling request, not an unconditional pinning
  amount: the runtime clamps it to 40 GiB and to currently available physical
  RAM minus an 8 GiB reserve (or 16 GiB if the Windows memory query fails).
  Host expert slabs remain lazy, so the configured ceiling is not allocated up
  front.
- **GDS is disabled on WDDM.** GPU Dispatch System (device-side global
  synchronization) is not available on Windows. The SCMU diagnostic is
  workgroup-local only. A future Linux/KFD backend would enable GDS.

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
tests          correctness oracles (33 registered CTest targets; some require HIP/GPU)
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
| `ROCMINFER_BUILD_TESTS` | OFF | opt in to test/benchmark executables |
| `ROCMINFER_HIP_OPT_LEVEL` | 3 | HIP optimization level (1, 2, or 3) |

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
- **HIP graph capture** (`ROCMINFER_RDNA2_GRAPH_CAPTURE=1`): captures decode kernel
  sequences into HIP graphs. The dense device-chain group defaults to 8 steps;
  `ROCMINFER_RDNA2_GRAPH_CAPTURE_STEPS=16`, `32`, or `64` opts into larger groups.
  Unsupported geometries or graph-capture failures retain the device-chain fallback.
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
Current score and validation scope are summarized at the top of this README
and in [`docs/research/GFX1031_VALIDATION_STATUS.md`](docs/research/GFX1031_VALIDATION_STATUS.md).
The latest matched Llama OFF-route result is +11.2% prefill and -0.2% decode
against the supplied llama.cpp reference, so the requested +20%/+50% goal is
still open. The remembered 224–225 tok/s decode peak is not reproduced by the
latest matched command. A separate ROCmInfer runner test logged 221.19 tok/s;
its conditions differ and it must not be treated as the same llama-bench case.

The local model-matrix logs are broad one-run smoke/performance screens, not a
controlled leaderboard: prompt-conditioned decode, OS cache state, and some
model-specific token counts differ. They show wide variation across families
and highlight that Qwen, DeepSeek, Neutrino, and large streamed MoE paths still
need per-family diagnosis. Historical high-throughput scores remain in the
dated worklog/validation report with their original test conditions.

Qwen MoE needs a dedicated expert-placement and cache sweep rather than one
global “best” setting; see the externally sourced caveats and ROCmInfer test
plan in [`docs/research/QWEN_8GB_PLACEMENT_NOTES.md`](docs/research/QWEN_8GB_PLACEMENT_NOTES.md).

The standalone gfx1031 HSACO covers the Q8 kernel family only; it does not
package every project kernel. Other HIP kernels remain in the runtime DLL. For
the latest documentation work, 12 CPU-safe CTests passed; GPU-dependent tests
were not rerun. Existing GPU traces and model smoke logs are preserved under
[`artifacts/`](artifacts/README.md), but their presence does not establish that
every feature works or is fast.

Full measurement tables, before/after comparisons, and per-kernel trace
analysis are in [`docs/RDNA2_OPTIMIZATION_WORKLOG.md`](docs/RDNA2_OPTIMIZATION_WORKLOG.md).
The detailed 2026-12-27 audit is preserved as a historical snapshot at
[`docs/archive/FULL_CODE_REVIEW_2026-12-27.md`](docs/archive/FULL_CODE_REVIEW_2026-12-27.md);
it is not the current implementation status or backlog.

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

## Documentation

| Document | Contents |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Layer boundaries and ownership |
| [`docs/CPU_ONLY_AGENT_PACKET.md`](docs/CPU_ONLY_AGENT_PACKET.md) | CPU test guidance, current doc map, Arena.ai review prompt |
| [`docs/research/GFX1031_VALIDATION_STATUS.md`](docs/research/GFX1031_VALIDATION_STATUS.md) | Current evidence and GPU validation boundaries |
| [`docs/research/REMAINING_IMPLEMENTATIONS.md`](docs/research/REMAINING_IMPLEMENTATIONS.md) | Research backlog; verify every item against source |
| [`docs/research/QWEN_8GB_PLACEMENT_NOTES.md`](docs/research/QWEN_8GB_PLACEMENT_NOTES.md) | External Qwen MoE placement context and ROCmInfer test plan |
| [`artifacts/benchmarks/RESULTS_2026-12-29.md`](artifacts/benchmarks/RESULTS_2026-12-29.md) | Readable 45-model screen, conditions, and caveats |
| [`docs/research/IMPLEMENTATION_INDEX.md`](docs/research/IMPLEMENTATION_INDEX.md) | Full paper/project index — what was taken from each |
| [`docs/RDNA2_OPTIMIZATION_WORKLOG.md`](docs/RDNA2_OPTIMIZATION_WORKLOG.md) | §43–44: per-kernel trace tables and measurements |
| [`docs/MOE_STREAMING_REDESIGN.md`](docs/MOE_STREAMING_REDESIGN.md) | §8: shared MoE tier redesign |
| [`docs/research/GPU_TOKENIZATION_ANALYSIS.md`](docs/research/GPU_TOKENIZATION_ANALYSIS.md) | SieveTok/BlockBPE analysis |
| [`docs/research/HORIZONKV_KV_PREFETCH_ANALYSIS.md`](docs/research/HORIZONKV_KV_PREFETCH_ANALYSIS.md) | HorizonKV async KV prefetch analysis |
| [`docs/research/INNER_LOOP_EVALUATION.md`](docs/research/INNER_LOOP_EVALUATION.md) | Inner Loop paper evaluation |
| [`docs/research/ADAPTIVE_ENGINE_EVALUATION.md`](docs/research/ADAPTIVE_ENGINE_EVALUATION.md) | 11-subsystem adaptive engine |
| [`docs/research/CPU_BACKEND_DESIGN.md`](docs/research/CPU_BACKEND_DESIGN.md) | CPU fallback design |
| [`docs/research/LLM_COMPONENT_MAP.md`](docs/research/LLM_COMPONENT_MAP.md) | 702-paper component survey |
| [`docs/archive/FULL_CODE_REVIEW_2026-12-27.md`](docs/archive/FULL_CODE_REVIEW_2026-12-27.md) | Historical module/function audit; superseded |
