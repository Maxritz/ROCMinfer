# Neutrino-2 Run Guide

**Date:** 2026-12-29
**Model:** Neutrino-2 (Fermion Research) — Inkling-2-Mini variant
**Architecture:** 24 layers, layers 6–17 loop ×3 (48 visits), 128 experts / 8 active,
hybrid full+SWA attention, trellis-coded experts (1.34 bpw)

---

## What works today

### Dense version (18.6 GB, standard GGUF quants)

The neutrino2-vulkan converter's `dense` mode unpacks to Q8_0 attention/output
and Q5 expert weights. This loads and runs on any standard ROCmInfer build:

```powershell
.\build\rocminfer_run.exe 'E:\neutrino-2-dense.gguf' `
  'Say only hello.' `
  --tokens 32 --context 256 --warmup 1 --ids `
  --vram-mib 8000 --host-mib 8192
```

No code changes required — the `inkling2_loop` architecture is auto-detected
from GGUF metadata.

### Packed version (5.2 GB, trellis-coded experts)

The packed format uses Fermion's trellis codebook compression (1.34 bpw). The
trellis kernels are implemented (HIP + CPU) and wired into the expert forward
path. A short GPU generation smoke test ran successfully but **numerical
parity against a trusted reference remains open**.

```powershell
.\build\rocminfer_run.exe 'E:\neutrino-2-packed.gguf' `
  'Say only hello.' `
  --chat-template-file 'E:\neutrino-2-chat_template.jinja' `
  --tokens 32 --context 256 --chunk 64 --warmup 1 --ids `
  --vram-mib 6000 --host-mib 8000
```

### Sampling mode

Neutrino-2 recommends temperature 0.6 (chat) / 0.4 (agent):

```powershell
.\build\rocminfer_run.exe 'E:\neutrino-2-packed.gguf' `
  'Write a short story about a robot learning to paint.' `
  --chat-template-file 'E:\neutrino-2-chat_template.jinja' `
  --temperature 0.6 --top-p 0.9 --rng-seed 1 `
  --tokens 128 --context 512 --chunk 128 --warmup 1 `
  --vram-mib 8000 --host-mib 8192
```

---

## Execution path trace (Neutrino-2)

When you run the packed model, here is exactly what happens:

```
rocminfer_run.exe model.gguf prompt
  │
  ├── EngineOptions parsed (model_path, context, vram-mib, host-mib, chunk)
  │
  ├── Rdna2Engine(opt) constructed
  │   ├── GgufFile::parse() — reads GGUF header + metadata
  │   ├── family_kind("inkling2_loop") → FamilyKind::inkling2
  │   ├── inkling2 config loaded:
  │   │   ├── layers=24, loop_start=6, loop_end=18, passes=3
  │   │   ├── experts=128, top_k=8, hidden=2304, expert_ff=1152
  │   │   ├── head_dim=128, kv_heads, full/SWA per layer
  │   │   └── trellis tensors detected (ffn_gate_up_exps.tb_data, etc.)
  │   ├── Trellis metadata pinned to VRAM:
  │   │   ├── trellis_codebook (65536×4 int8)
  │   │   ├── tb_data, tb_index, tb_scale (gate_up + down, per layer)
  │   │   └── rotation params (rot_sign, rot_q)
  │   ├── KV cache allocated (BF16 or ROT4, per layer)
  │   ├── Expert cache initialized (trellis layers excluded — always resident)
  │   └── Startup report printed
  │
  ├── engine.tokenize(prompt) → prompt_ids
  │   (SieveTok fast path: whole-token lookup before BPE merges)
  │
  ├── engine.generate_tokens(prompt_ids, options)
  │   │
  │   ├── PREFILL phase (chunk loop):
  │   │   for each chunk of chunk_capacity tokens:
  │   │     inkling_forward_chunk(ids, pos0)
  │   │       │
  │   │       ├── Embedding: lookup_rows_dequant(ink_tok_embd, ids)
  │   │       ├── RMSNorm: rmsnorm_rows_f32(x, ink_tok_norm, T, H)
  │   │       │
  │   │       └── VISIT LOOP (48 visits):
  │   │           for vi in 0..47:
  │   │             ├── Loop control: control_inputs_kernel, mix_kernel
  │   │             ├── RMSNorm: rmsnorm_rows_f32
  │   │             ├── Attention:
  │   │             │   ├── route_kernel → route IDs + weights
  │   │             │   ├── attention_rot_f32 (full) or attention_f32 (SWA)
  │   │             │   └── kv_finalize_rot / kv_finalize_f16
  │   │             │
  │   │             └── MoE Expert Forward (TRELLIS PATH):
  │   │                 Step 1: trellis_rotate_quant_f32<2304,9>
  │   │                   (rotate R^T + quantize ffn_normed → int8)
  │   │                 Step 2+3: trellis_mul_mat_id_tb_fused_silu
  │   │                   (gate_up: tile decode + DP4A + SiLU inline)
  │   │                 Step 4: trellis_rotate_quant_f32<1152,9>
  │   │                   (rotate + quantize activation → int8)
  │   │                 Step 5+6: trellis_mul_mat_id_tb
  │   │                   (down: tile decode + DP4A + atomicAdd scatter)
  │   │                 [hipMemsetAsync zeros ink_moe_out before step 5]
  │   │
  │   ├── argmax_rows_f32 → first decoded token ID
  │   │
  │   └── DECODE phase (token loop):
  │       for each generated token:
  │         inkling_forward_chunk({token}, pos)
  │           [same visit loop, T=1]
  │         argmax → next_token_id
  │         decode_single(id) → text piece (streaming)
  │
  └── Output: generated text + token IDs + timing
```

### Kernel launch count per decode step

For Neutrino-2 decode (T=1, 48 visits, trellis path):

| Kernel | Launches/visit | × 48 visits |
|---|---|---|
| control_inputs + mix | 2 | 96 |
| rmsnorm_rows | 2 | 96 |
| route_kernel | 1 | 48 |
| attention (rot or full) | 1 | 48 |
| kv_finalize | 1 | 48 |
| trellis_rotate_quant (input) | 1 | 48 |
| trellis_mul_mat_id_tb_fused_silu | 1 | 48 |
| trellis_rotate_quant (activation) | 1 | 48 |
| trellis_mul_mat_id_tb (down+scatter) | 1 | 48 |
| hipMemsetAsync (zero moe_out) | 1 | 48 |
| **Total per decode step** | | **~624** |

At ~5-10µs/launch on WDDM, that's 3-6ms of launch overhead alone per decode
step. This is why **HIP graph capture** would be valuable for Neutrino-2 —
but the loop control kernels have host-side dependencies that prevent capture
currently.

---

## Known issues and open work

### 1. Trellis numerical parity (OPEN)

The trellis expert path produces correct-looking output but has not been
validated against a trusted reference (llama.cpp with the neutrino2-vulkan
patch). The `ops_trellis_batch` test found and fixed an atomic accumulation
ordering issue in the down projection (now uses ordered reduction), but
full-model parity across multiple prompts/contexts is not established.

**To validate:**
1. Run the same prompt through llama.cpp (with neutrino2-vulkan patch) and
   ROCmInfer with `--ids` — compare token ID sequences.
2. Use `ROCMINFER_RDNA2_LOGIT_LOG` and `ROCMINFER_RDNA2_ARGMAX_COMPARE` to
   compare host vs GPU argmax at each position.
3. Use `--trace` to identify which layer/visit first diverges.

### 2. DFlash speculative decoding (DISABLED)

The supplied Eagle3-v2 draft head is detected but not activated. Target+draft
output IDs diverged at the first speculative verification position. The
runtime now uses an ordered reduction (fixing the atomic issue), and a
follow-up run did not reproduce the mismatch, but this is not sufficient
parity evidence.

**To re-enable:**
```powershell
$env:ROCMINFER_RDNA2_NEUTRINO_DFLASH_VALIDATE = "1"
.\build\rocminfer_run.exe 'E:\neutrino-2-packed.gguf' 'Hello.' `
  --chat-template-file 'E:\neutrino-2-chat_template.jinja' `
  --spec 3 --tokens 32 --context 256 --chunk 64 `
  --vram-mib 6000 --host-mib 8000 --ids
```

DFlash remains **disabled by default** until parity is demonstrated.

### 3. Performance (LOW)

Measured decode rates for Neutrino-2 packed were 1.2-1.56 tok/s. This is very
low compared to dense models (Llama-3.2-1B at 221 tok/s). The bottleneck is
the 48-visit loop (2× the layers of a standard 24-layer model) combined with
trellis tile decode overhead.

**Optimization opportunities:**
- Fuse the loop control + mix + rmsnorm into fewer kernels
- HIP graph capture (if loop control can be made device-side)
- The trellis tile decode (scramble + codebook lookup) could be precomputed
  for common expert routes
- The `hipMemsetAsync` before each down+scatter could be eliminated by having
  the kernel zero its own output region

### 4. Chat template

The packed model's chat template must be supplied externally:
```powershell
--chat-template-file 'E:\neutrino-2-chat_template.jinja'
```

Without it, the raw text prompt is used directly (4 tokens for "Say only hello."
vs 39 tokens with the template).

---

## VRAM budget guidance (12 GB RX 6700 XT)

| Component | Approximate VRAM |
|---|---|
| Trellis codebook (65536×4) | ~256 KB |
| Trellis tile data (all layers, resident) | ~3-4 GB |
| Native-bit attention weights | ~0.5-1 GB |
| KV cache (24 layers × BF16) | ~0.5-1 GB (context 256) |
| Workspace/staging buffers | ~0.5 GB |
| **Total** | **~5-6 GB** |

Recommended settings:
```powershell
--vram-mib 6000 --host-mib 8000 --context 256 --chunk 64
```

For longer context:
```powershell
--vram-mib 8000 --host-mib 8192 --context 512 --chunk 128
```

---

## Diagnostic environment variables

| Variable | Effect |
|---|---|
| `ROCMINFER_RDNA2_LOGIT_LOG` | Log logits at each decode position |
| `ROCMINFER_RDNA2_ARGMAX_COMPARE` | Compare host vs GPU argmax |
| `ROCMINFER_RDNA2_SPEC_LOG` | Log speculative decode acceptance |
| `ROCMINFER_RDNA2_NEUTRINO_DFLASH_VALIDATE` | Enable DFlash validation mode |
| `ROCMINFER_RDNA2_INK_DUMP` | Dump inkling2 layer state |
| `ROCMINFER_RDNA2_MOE_DEBUG` | Print MoE timing per layer |
| `ROCMINFER_RDNA2_TRACE` | Enable per-kernel trace (JSONL) |

## Reference

- [neutrino2-vulkan](https://github.com/danslo/neutrino2-vulkan) — llama.cpp patches + converter
- [FORMAT.md](https://github.com/danslo/neutrino2-vulkan/blob/main/FORMAT.md) — trellis weight format spec
- [Neutrino-2 research](https://www.fermionresearch.com/research/neutrino-2/) — model page
- Fermion draft head: [HuggingFace](https://huggingface.co/FermionResearch/Neutrino-2-Draft)
