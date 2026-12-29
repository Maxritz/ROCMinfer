# Model Support Guide

> **Consolidated reference** — model family support matrix, Neutrino-2 guide, family-specific
> notes, and 8 GB VRAM placement. Deep-dive source docs are in `docs/archive/`.

## Table of Contents

1. [Supported Model Families](#supported-model-families)
2. [Neutrino-2 Guide](#neutrino-2-guide)
3. [8 GB VRAM Placement Notes](#8-gb-vram-placement-notes)
4. [Running Models (Windows)](#running-models-windows)
5. [CPU Backend](#cpu-backend)

---

## Supported Model Families

All 15 families are natively supported. The family is auto-detected from GGUF metadata
(`general.architecture` string).

| Family | Arch strings | Example models | Status |
|---|---|---|---|
| **dense** | llama, qwen2, bitnet, muse-glimmer | Llama-3.2-1B, Qwen2, BitNet, Muse-Glimmer | ✅ Full GPU + CPU |
| **qwen35** | qwen35 | Qwen3.5 dense (24L) | ✅ Full GPU |
| **qwen35moe** | qwen35moe | Qwen3.5-35B-A3B | ✅ Full GPU |
| **qwen3moe** | qwen3moe | Qwen3 MoE | ✅ Full GPU |
| **qwen4exp** | qwen4exp | Qwen4 Expert | ✅ Full GPU |
| **gemma4** | gemma4 | Gemma 4 MoE | ✅ Full GPU |
| **flint** | flint | Flint MoE | ✅ Full GPU |
| **inkling2** | inkling2_loop | Inkling-2, Neutrino-2 | ✅ Full GPU |
| **deepseek2** | deepseek2 | DeepSeek V2 | ✅ Full GPU |
| **deepseek4** | deepseek4 | DeepSeek V4 | ✅ Full GPU |
| **deepseek41** | deepseek41 | DeepSeek V4.1 | ✅ Full GPU |
| **laguna** | laguna | Laguna MoE | ✅ Full GPU |
| **k2** | k2 | K2 Horizon | ✅ Full GPU |
| **hy4** | hy4 | HY4 Flash | ✅ Full GPU |

---

## Neutrino-2 Guide

**Model:** Neutrino-2 (Fermion Research) — Inkling-2-Mini variant
**Architecture:** 24 layers, layers 6–17 loop ×3 (48 visits), 128 experts / 8 active,
hybrid full+SWA attention, trellis-coded experts (1.34 bpw)

### Architecture match

| Neutrino-2 | RocmInfer `inkling2_loop` | Status |
|---|---|---|
| 24 layers | `ink.layers = 24` | ✅ |
| Layers 6–17 loop ×3 | `loop_start=6, loop_end=18, passes=3` | ✅ Exact match |
| 128 experts, 8 active | `experts=128, top_k=8` | ✅ |
| Hybrid full + SWA attention | `full` / `sliding` per layer | ✅ |
| Loop control gates | `ctrl_down/gain/forget[4]` | ✅ |
| Relative position bias | `attn_rel`, `rel_clip` | ✅ |
| Trellis-coded experts (1.34 bpw) | `trellis_decode_tile_host` / `trellis_mul_mat_id_tb` | ✅ Kernels implemented |

### Running the dense version (18.6 GB)

The `dense` mode unpacks to Q8_0 attention/output and Q5 expert weights:

```powershell
.\build\rocminfer_run.exe 'E:\neutrino-2-dense.gguf' `
  'Say only hello.' `
  --tokens 32 --context 256 --warmup 1 --ids `
  --vram-mib 8000 --host-mib 8192
```

### Running the packed version (5.2 GB, trellis-coded)

The packed format uses Fermion's trellis codebook compression (1.34 bpw):

```powershell
.\build\rocminfer_run.exe 'E:\neutrino-2-packed.gguf' `
  'Say only hello.' `
  --chat-template-file 'E:\neutrino-2-chat_template.jinja' `
  --tokens 32 --context 256 --chunk 64 --warmup 1 --ids `
  --vram-mib 6000 --host-mib 8000
```

**Note:** Numerical parity against a trusted reference remains open for the trellis path.

### Trellis MoE optimization (committed)

The trellis decode path has been optimized:
- Eliminated 48 `hipMemsetAsync` calls per decode step
- Eliminated 48 atomicAdd scatter operations
- New `trellis_moe_reduce_kernel`: deterministic fixed-order reduction
- Uses existing `ink_group_partial [T, TOPK, H]` buffer — no new VRAM
- Fixes batch-invariance issue (up to 0.015625 abs error)

> Full guide: `docs/archive/research/NEUTRINO2_RUN_GUIDE.md`
> Support details: `docs/archive/research/NEUTRINO2_SUPPORT.md`

---

## 8 GB VRAM Placement Notes

For RX 6700 XT (8 GB VRAM) and similar cards:

**Envelope budget (`--vram-mib 8000`):**
```
weights_resident + kv(max_context) + recurrent_state + indexer_state + scratch ≤ 8000 MiB
```

**Typical allocation for Qwen3.5-35B-A3B:**
- Shared expert weights: ~500 MiB (always resident)
- Active expert weights: ~2-3 GiB (top-k routed, cached)
- KV cache: ~1-2 GiB (depends on context length)
- Scratch/buffers: ~500 MiB
- Remaining: ~2-3 GiB for expert staging

**Key env switches for 8 GB:**
```powershell
$env:ROCMINFER_RDNA2_FATE_PREFETCH = "1"   # prefetch next layer's experts
$env:ROCMINFER_RDNA2_SAKI = "1"            # predict active experts (reduce cache pressure)
$env:ROCMINFER_RDNA2_DEVICE_MOE = "1"      # device-side routing (reduces staging overhead)
```

> Full notes: `docs/archive/research/QWEN_8GB_PLACEMENT_NOTES.md` (in uploads)

---

## Running Models (Windows)

**Prerequisites:** ROCm 10 installed at `C:\Rocm10`, built with CMake.

```powershell
# Basic generation
.\build\bin\rocminfer_cli --model model.gguf --prompt "Hello, world" --vram-mib 8000

# With chat template
.\build\bin\rocminfer_cli --model model.gguf --prompt "Tell me a joke" `
  --chat-template-file template.jinja --tokens 128 --vram-mib 8000

# With trace (for profiling)
$env:ROCMINFER_RDNA2_SECTION_TIMER = "1"
$env:ROCMINFER_RDNA2_TRACE = "1"
.\build\bin\rocminfer_cli --model model.gguf --prompt "Test" --vram-mib 8000

# Kernel benchmark (no model needed)
.\build\bin\rocminfer_bench_kernel --kernel all --json
```

**Build (Windows PowerShell):**
```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DROCM_PATH="C:/Rocm10" -DROCMINFER_GPU_ARCHS="gfx1031"
cmake --build build --config Release
```

---

## CPU Backend

Run models on CPU-only machines (AMD Zen 3, AVX2):

```powershell
$env:ROCMINFER_CPU_BACKEND = "1"
.\build\bin\rocminfer_cli --model model.gguf --prompt "Hello" 
```

**Supported:** Only the dense family (llama, qwen2, bitnet, muse-glimmer) has a CPU forward
path. Other families need host forward implementations.

**Key principle:** The CPU backend keeps quants — uses `dot_stored_row()` AVX2 path, never
fully dequantizes weight matrices. This gives 4-8× cache density vs FP32.

> Full design: see PERFORMANCE_AND_OPTIMIZATION.md § CPU Backend Design Summary
