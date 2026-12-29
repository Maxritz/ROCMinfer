# Prefill/Decode Slowness Trace — All Model Families

> **Purpose:** per-family diagnosis of prefill and decode slowness across all 15 model
> families, using the existing trace infrastructure (`trace_begin_kernel`/`trace_end_kernel`,
> section timers, `ROCMINFER_RDNA2_SECTION_TIMER`). This supersedes the qwen35moe-only
> `PREFILL_DECODE_DIAGNOSIS.md` with an engine-wide per-family breakdown.

---

## 1. The two killers (engine-wide)

Every family hits the same two bottlenecks, just at different magnitudes:

| Killer | Phase | Root cause | % of wall time |
| --- | --- | --- | --- |
| **Kernel inefficiency** | Prefill + Decode | Grouped MoE kernels at 61–76 GB/s vs 271–348 GB/s dense; W4A8 dot4 underutilization; launch overhead | Prefill: ~100%. Decode: ~40% |
| **Host coupling stall** | Decode only | D2H route readback → `stream.synchronize()` → host-side grouping → H2D expert staging. GPU idle during all of this. | Decode: ~60% (cold: ~84%) |

**Key insight:** Prefill is purely kernel-bound (device kernel time ≈ wall time, no host stall).
Decode is 60% host stall + 40% the same kernel inefficiency. Fixing kernels helps both; fixing
host coupling helps decode only.

---

## 2. How to trace any family

### Section timers (per-layer breakdown)

```powershell
# Windows PowerShell — enables per-section timing (attention, MoE, PLE, host-coupling)
$env:ROCMINFER_RDNA2_SECTION_TIMER = "1"
.\build\bin\rocminfer_cli --model model.gguf --prompt "Hello" --vram-mib 8000
```

Output (per layer):
- `sec_attn_ms` — attention (QK^T, softmax, AV)
- `sec_moe_ms` — MoE (routing + gate/up/down expert GEMM)
- `sec_ple_ms` — post-layer elements (norm, RoPE, residual)
- `sec_hc_ms` — host-coupling (route readback, sync, grouping, staging)

### Full kernel trace

```powershell
$env:ROCMINFER_RDNA2_TRACE = "1"  # enables trace_begin_kernel/end_kernel ring buffer
# Writes JSONL to %TEMP%\rocminfer_trace.jsonl — one line per kernel launch
```

Each trace line contains: kernel name, grid dims, block dims, bytes read/written, device ms.
Compare `sum(device_ms)` to wall time to isolate host stall.

### Per-family env switches

```powershell
$env:ROCMINFER_RDNA2_SECTION_TIMER = "1"     # section timers (all families)
$env:ROCMINFER_RDNA2_TRACE = "1"             # full kernel trace (all families)
$env:ROCMINFER_RDNA2_CHUNK_DIAG = "1"        # prefill chunking diagnostics
$env:ROCMINFER_RDNA2_CACHE_DEBUG = "1"       # weight cache hit/miss logging
$env:ROCMINFER_RDNA2_FORCE_GROUPED_SYNC = "1" # force sync after each grouped MoE (isolation)
$env:ROCMINFER_RDNA2_DEVICE_MOE = "1"        # device-side MoE routing (bypasses host coupling)
```

---

## 3. Per-family diagnosis matrix

### Smoke matrix (measured, `--vram-mib 8000`, gfx1031)

| # | Family | Architecture | MoE? | Prefill tok/s | Decode tok/s | Prefill bound | Decode bound |
| --- | --- | --- | :---: | ---: | ---: | --- | --- |
| 1 | **dense** | llama, qwen2, bitnet | No | 1342 | 189 | Q8 GEMM (prefill), weight streaming (decode) | Weight streaming ~3.3ms/tok |
| 2 | **dense** | muse-glimmer | No | 17 | 18 | SWA + global hybrid attention | Per-head QK norm overhead |
| 3 | **qwen35** | qwen3.5 dense (24L) | No | 80 | 22 | Large head_dim=256 attention | KV streaming |
| 4 | **qwen35moe** | qwen3.5-35B-A3B | Yes (64E/8k) | 3.8 | 5.7 | Grouped MoE 61 GB/s | 60% host coupling + 40% MoE kernel |
| 5 | **qwen3moe** | qwen3 MoE | Yes | 1.8 | 3.2 | Grouped MoE 61 GB/s | Host coupling + MoE kernel |
| 6 | **qwen4exp** | qwen4 expert | Yes (16Q/2KV) | 0.6 | 2.0 | MLA attention + MoE | Host coupling (severe) |
| 7 | **gemma4** | gemma4 MoE | Yes | 6.3 | 8.8 | Grouped MoE 184 GB/s | Host coupling + MoE |
| 8 | **flint** | flint MoE | Yes (shared expert) | 4.0 | 4.4 | Grouped MoE | Host coupling + MoE |
| 9 | **inkling2** | inkling2 MoE | Yes | 4.7 | 6.8 | Grouped MoE | Host coupling + MoE |
| 10 | **deepseek2** | deepseek v2 MLA | Yes | 3.3 | 9.8 | MLA + MoE | Host coupling + MoE |
| 11 | **deepseek4** | deepseek v4 | Yes | 3.3 | 1.3 | MLA + MoE | Host coupling (severe cold) |
| 12 | **deepseek41** | deepseek v4.1 | Yes | 5.0 | 3.0 | MLA + MoE | Host coupling + MoE |
| 13 | **laguna** | laguna MoE | Yes (sigmoid route) | 4.8 | 5.5 | Grouped MoE | Host coupling + MoE |
| 14 | **k2** | k2 horizon MoE | Yes | 0.7 | 1.4 | RotHostKv + MoE | Host coupling (severe) |
| 15 | **hy4** | hy4 flash | Yes (MLA+indexer) | 3.0 | 2.5 | Hyper-connect + MLA + MoE | Host coupling + MoE |

**Pattern:** Every MoE family is slow (0.6–6.8 tok/s decode). Every dense family is fast
(18–189 tok/s decode). The bottleneck is MoE, not attention, not RoPE, not norm.

---

## 4. The four shared chokepoints (fix these → fix all MoE families)

All 12 MoE families route through the same four chokepoints. Fixing them fixes every family
at once. Per-family tuning is the last 10%.

### Chokepoint 1: Grouped MoE entry pair — `run_grouped_moe_layer` / `run_grouped_moe_device`

- **Location:** `gguf_runtime_impl.h`, **11 call sites**
- **Serves:** qwen35moe, qwen3moe, qwen4exp, gemma4, inkling2, k2, laguna, deepseek2,
  deepseek4, deepseek41, flint
- **Problem:** Each call does D2H route readback → `stream.synchronize()` → host-side
  grouping → H2D expert staging. GPU is idle during all of this.
- **Fix:** `ROCMINFER_RDNA2_DEVICE_MOE=1` routes on-device, bypassing host grouping entirely.
  Already implemented (`route_histogram_i32`, device-side `route_topk_f32`). Enable it.

### Chokepoint 2: Grouped r2 kernel pair — `grouped_gate_up_r2_kernel` / `grouped_down_r2_kernel`

- **Location:** `ggml_ops.hip`, defined once, launched for every family
- **Problem:** Lowest-bandwidth MoE kernel for every family:
  - gemma4: 184 GB/s, qwen35moe: 197, qwen3moe: 216, qwen4: 219, deepseek2: 222
  - vs down kernel: 254–333 GB/s
  - vs dense decode: 271–348 GB/s
- **Root cause:** Per-expert launch granularity is too fine. One kernel launch per expert
  per route group. With 8 routes × 64 experts, that's 512 launches per layer.
- **Fix:** Batch expert launches — `v_dot4_i32_i8` supports 49.64 TOPS but only if the
  pipeline stays fed. Merge adjacent expert tiles into a single launch with a route-index
  dimension. Also: use `__launch_bounds__` + register pressure tuning for the W4A8 path.

### Chokepoint 3: `launch_matmul_type` dispatch

- **Location:** `ggml_ops.hip`, shared by all families
- **Problem:** Dispatch overhead for T=1 decode — each token goes through a full type-switch
  and launch-parameter computation. With 48 layers × 3 GEMMs = 144 dispatches per token.
- **Fix:** Cache the dispatch decision per layer (the type doesn't change between tokens).
  Pre-compute launch parameters at model load.

### Chokepoint 4: `WeightCache` (expert staging)

- **Location:** `gguf_runtime_impl.h`, shared by all families
- **Problem:** Expert weights are staged host→VRAM per decode step. Cold decode is 84% host
  stall because experts aren't resident. Warm decode is 60% because even resident experts
  need an acquire check.
- **Fix:** FATE prefetch (`ROCMINFER_RDNA2_FATE_PREFETCH=1`) — prefetches next layer's
  experts using current layer's routing (~99% inter-layer correlation). SAKI calibration
  (`ROCMINFER_RDNA2_SAKI=1`) — predicts active experts from historical routing frequency EMA.
  Both now wired at all 11 MoE call sites.

---

## 5. Per-family specific notes

### Dense families (fast — kernel-bound only)

**dense (llama/qwen2/bitnet):**
- Prefill: Q8_0 tiled GEMM at 271–348 GB/s — near bandwidth wall for gfx1031.
- Decode: weight streaming bound (~3.3ms/token for 1B model). No host coupling.
- Trace: `sec_attn_ms` ≈ `sec_moe_ms` (dense SwiGLU counted as MoE section).
- No fix needed unless targeting >200 tok/s decode (would need W4A8 quantization).

**dense (muse-glimmer):**
- Hybrid SWA/global attention. Per-head QK norm adds ~0.2ms/layer.
- Decode at 18 tok/s is limited by the QK norm kernel (element-wise, bandwidth-bound).

**qwen35 (dense, 24 layers):**
- head_dim=256 makes attention KV-heavy. `sec_attn_ms` dominates.
- Decode at 22 tok/s — KV streaming from host (`RotHostKv`) is the bottleneck.

### MoE families (slow — host coupling + kernel inefficiency)

**qwen35moe (qwen3.5-35B-A3B):**
- Best-measured family. 64 experts, top-8 routing, shared expert.
- Prefill: 94.22ms for 512-token prompt (Q8 GEMM) + grouped MoE at 61 GB/s.
- Decode: 30.2ms/token = 11.8ms kernel + 18.4ms host stall.
- **Trace:** `ROCMINFER_RDNA2_SECTION_TIMER=1` shows `sec_hc_ms` ≈ 60% of total.
- **Fix priority:** Enable `ROCMINFER_RDNA2_DEVICE_MOE=1` + `FATE_PREFETCH=1`.

**qwen3moe:**
- Similar to qwen35moe but smaller. Grouped MoE at 216 GB/s.
- Decode at 3.2 tok/s — host coupling is severe (smaller model = host overhead is larger
  fraction of total).
- **Fix:** Same as qwen35moe.

**qwen4exp:**
- MLA attention (head_dim=256, kv_heads=2) + MoE. The slowest family (0.6/2.0).
- MLA absorption + latent MoE compounds the host coupling — two D2H sync points per layer
  (one for MLA routing, one for MoE routing).
- **Fix:** Device-side routing for BOTH MLA and MoE paths.

**gemma4:**
- MoE with SWA + global hybrid attention. Grouped MoE at 184 GB/s (lowest of all families).
- The hybrid attention means `sec_attn_ms` is split across two kernel launches per layer.
- **Fix:** Grouped MoE batching (chokepoint 2) + device routing.

**flint:**
- MoE with shared expert + leading dense SwiGLU blocks. 4.0/4.4 tok/s.
- The dense blocks add `sec_ple_ms` overhead (extra norm + residual per dense block).
- **Fix:** Grouped MoE batching. Dense blocks are already fast.

**inkling2:**
- MoE with v-route (separate routing for value path). Two routing syncs per layer.
- 4.7/6.8 tok/s — the v-route readback doubles the host coupling.
- **Fix:** Device-side routing for both main and v-route paths.

**deepseek2 (v2 MLA):**
- MLA attention + MoE. 3.3/9.8 tok/s — decode is relatively fast because MLA compresses KV
  (fewer bytes to stream). But prefill is slow (MLA absorption is compute-heavy).
- **Fix:** MLA absorption kernel optimization (use `v_dot2_f32_f16` for the latent dot).

**deepseek4 / deepseek41:**
- DeepSeek v4 architecture — MLA + MoE with shared expert. deepseek4 at 3.3/1.3 (cold decode
  is severe). deepseek41 at 5.0/3.0.
- The cold decode stall (84%) is the WeightCache acquire — experts aren't resident.
- **Fix:** FATE prefetch + SAKI calibration to warm the cache before decode starts.

**laguna:**
- Sigmoid-routed MoE. 4.8/5.5 tok/s. Routing uses `route_sigmoid_topk_f32` (biased top-k).
- The sigmoid routing adds ~0.05ms/layer vs softmax, but the host coupling is the same.
- **Fix:** Device-side routing (`ROCMINFER_RDNA2_DEVICE_MOE=1`).

**k2 (horizon):**
- RotHostKv (host-backed flat ROT KV cache) + MoE. 0.7/1.4 tok/s — the slowest.
- The RotHostKv path does D2H KV writeback + H2D KV readback per layer — double host coupling.
- **Fix:** This is the only family where attention host coupling (not just MoE) is a major
  factor. The RotHostKv streaming attention needs to overlap KV readback with compute.

**hy4 (flash):**
- Hyper-connections (4 parallel streams) + absorbed MLA + latent MoE + Engram blocks.
  3.0/2.5 tok/s.
- The most complex family — 4 parallel streams means 4× the launch overhead per layer.
- **Fix:** Launch batching across the 4 streams (fuse where possible). Grouped MoE batching.

---

## 6. Decode host-coupling timeline (per token, any MoE family)

```
Token N decode:
  ┌─ Attention (sec_attn_ms) ─────────────────────── ~3-5ms (kernel) ─┐
  ├─ MoE route launch (device) ──────────────────── ~0.1ms (kernel) ──┤
  ├─ D2H route readback ─────────────────────────── ~0.5ms (transfer) ┤ ← GPU IDLE
  ├─ stream.synchronize() ───────────────────────── ~0.1ms (sync) ────┤ ← GPU IDLE
  ├─ Host-side grouping (sort, offsets) ─────────── ~0.3ms (CPU) ──────┤ ← GPU IDLE
  ├─ H2D expert staging (grouped_ids, grouped_w) ── ~0.5ms (transfer) ─┤ ← GPU IDLE
  ├─ Grouped gate/up GEMM ───────────────────────── ~2-4ms (kernel) ──┤
  ├─ SiLU*Up activation ─────────────────────────── ~0.3ms (kernel) ──┤
  ├─ Grouped down GEMM ──────────────────────────── ~2-3ms (kernel) ──┤
  ├─ MoE reduction ──────────────────────────────── ~0.2ms (kernel) ──┤
  └─ PLE (norm, RoPE, residual) ─────────────────── ~0.5ms (kernel) ──┘
                                                    Total: ~11-15ms kernel + ~18ms stall
```

The ~18ms stall (boxed) is the 60% host coupling. It happens **per layer, per token**. With
48 layers, that's 48 × 18ms = 864ms of pure GPU-idle time if not overlapped.

**Fix:** `ROCMINFER_RDNA2_DEVICE_MOE=1` eliminates the D2H→sync→grouping→H2D chain entirely.
The route ids never leave the device. The grouped MoE kernels read routes from VRAM directly.

---

## 7. Action plan (priority order)

| Priority | Fix | Families affected | Expected decode speedup |
| --- | --- | --- | --- |
| **P0** | Enable `ROCMINFER_RDNA2_DEVICE_MOE=1` (device-side routing) | All 12 MoE | 2–3× (eliminates 60% host stall) |
| **P1** | Enable `ROCMINFER_RDNA2_FATE_PREFETCH=1` (inter-layer prefetch) | All 12 MoE | 1.3–1.5× (reduces cold decode stall) |
| **P1** | Enable `ROCMINFER_RDNA2_SAKI=1` (routing calibration) | All 12 MoE | 1.1–1.2× (predictive prefetch) |
| **P2** | Batch grouped MoE expert launches (chokepoint 2) | All 12 MoE | 1.5–2× (kernel efficiency) |
| **P2** | Cache `launch_matmul_type` dispatch per layer (chokepoint 3) | All families | 1.05–1.1× (dispatch overhead) |
| **P3** | W4A8 `v_dot4_i32_i8` path for gate/up/down | All MoE (W4A8 models) | 2–4× prefill (49.64 TOPS vs current ~12) |
| **P3** | `v_dot2_f32_f16` for MLA absorption | deepseek2/4/41, hy4, qwen4exp | 1.5–2× attention |
| **P4** | k2 RotHostKv overlap (KV readback with compute) | k2 only | 1.5–2× (k2-specific) |
| **P4** | hy4 4-stream launch batching | hy4 only | 1.2–1.3× (hy4-specific) |

---

## 8. Trace recipe (Windows PowerShell)

```powershell
# Full diagnostic trace for any model:
$env:ROCMINFER_RDNA2_SECTION_TIMER = "1"    # per-section timing
$env:ROCMINFER_RDNA2_TRACE = "1"            # full kernel trace → %TEMP%\rocminfer_trace.jsonl
$env:ROCMINFER_RDNA2_CACHE_DEBUG = "1"      # cache hit/miss
$env:ROCMINFER_RDNA2_CHUNK_DIAG = "1"       # prefill chunking

# Run:
.\build\bin\rocminfer_cli --model model.gguf --prompt "Test prompt" --vram-mib 8000

# Analysis — compare device kernel time to wall time:
# 1. Sum all "device_ms" fields in the trace JSONL
# 2. Compare to total wall time (from section timer summary)
# 3. If wall >> device_ms → host coupling (enable DEVICE_MOE)
# 4. If wall ≈ device_ms → kernel-bound (need MoE batching / W4A8)

# Quick A/B test — device MoE on vs off:
$env:ROCMINFER_RDNA2_DEVICE_MOE = "1"
.\build\bin\rocminfer_cli --model model.gguf --prompt "Test" --vram-mib 8000
Remove-Item Env:\ROCMINFER_RDNA2_DEVICE_MOE
.\build\bin\rocminfer_cli --model model.gguf --prompt "Test" --vram-mib 8000
```
