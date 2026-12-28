# Post-`16dce79` optimization batch: papers implemented

Branch `arena/0180b4fb-rocminfer`. Three commits on top of `16dce79` (V_PERM LUT).

## Summary of implemented changes

| Source | Change | Files | Safe by inspection? |
| --- | --- | --- | --- |
| arXiv:2608.16157 FreeToken | Bandwidth-adaptive `q*` split + async CPU/GPU overlap | `gguf_runtime_impl.h` | Yes — merge order unchanged, host-side only |
| arXiv:2612.13265 MoE routing predictability | N-gram expert prefetch (temporal locality) | `gguf_runtime_impl.h` | Yes — host-tier prefetch only, never VRAM |
| AMD HIP Programming Guide | `amdgpu_waves_per_eu` occupancy hints on 3 grouped MoE kernels | `ggml_ops.hip` | Yes — compiler hint, no algorithm/numerics change |
| Bug fix | 12 `NINFER` → `ROCMINFER` env var typos | `ggml_ops.hip` | Yes — fixes broken env overrides |
| Worklog priority #1 | Env-tunable ring_slots + io_threads | `gguf_runtime_impl.h` | Yes — makes hardcoded values configurable |
| KERNEL_OPTIMIZATION_DEBATE verdict | Env-tunable `max_count_launch` (NT cap) | `gguf_runtime_impl.h` | Yes — makes hardcoded value configurable |

## Detailed change descriptions

### 1. FreeToken (arXiv:2608.16157) — commit `ab538f9`

**What:** Bandwidth-adaptive CPU/GPU expert split + async overlap.

**Two parts:**

- **`q*` formula** (`ROCMINFER_RDNA2_FREE_TOKEN=1`): replaces the fixed
  `ROCMINFER_RDNA2_CPU_SHARE=P` percent with `q* = round(m × B_Host / (B_PCIe + B_Host))`
  where `m` = count of active experts missing from VRAM. Bandwidths configurable via
  `ROCMINFER_RDNA2_FREE_TOKEN_BPCIE` (default 27.6 GB/s) and
  `ROCMINFER_RDNA2_FREE_TOKEN_BHOST` (default 12.0 GB/s).

- **Async overlap**: `run_cpu_moe_share` is dispatched via `std::async` after the norm D2H
  copy + event record, BEFORE the GPU routed/shared expert work. The CPU computes
  concurrently with the GPU. Result merged after GPU shared expert via `future.get()` →
  upload → `add_inplace_f32`. Merge order unchanged → greedy IDs identical.

**Root cause of prior fixed-percent net loss** (39.5→24.4 tok/s at 25%): the CPU sync +
compute ran AFTER all GPU MoE work, leaving the GPU idle. The async dispatch fixes this.

**A/B:**
```bash
ROCMINFER_RDNA2_FREE_TOKEN=1 rocminfer_run --tokens 100 --context 512 --warmup 1 --ids
```

### 2. N-gram expert prefetch (arXiv:2612.13265) — commit `64a2f5c`

**What:** ~90% next-token expert routing predictability → temporal-locality prefetch.

After each decode token's MoE routing is computed, the active expert set per layer is
recorded. On the next decode step, after the attention GPU commands are queued (so the
disk read overlaps with GPU attention execution), the previously-active experts are
prefetched into the host tier via `cache->prefetch_host(l, e)`.

- Only prefetches experts NOT already in VRAM (`cache->vram_has` check).
- Host-tier only — never speculative VRAM copies.
- `prefetch_host` is a no-op if already host-resident.
- Behind `ROCMINFER_RDNA2_MOE_PREFETCH=1`.

**A/B:**
```bash
ROCMINFER_RDNA2_MOE_PREFETCH=1 rocminfer_run --tokens 100 --context 512 --warmup 1 --ids
```

### 3. Env var typo fix (NINFER → ROCMINFER) — commit `64a2f5c`

**What:** 12 occurrences of `NINFER_RDNA2_*` in `ggml_ops.hip` were missing the `ROCM`
prefix, silently breaking env var overrides for:
- Tiled MoE: `ROCMINFER_RDNA2_MOE_NT`, `ROCMINFER_RDNA2_NO_TILED_MOE` (IQ2_XS/IQ3_XXS/IQ4_NL)
- Dense: `ROCMINFER_RDNA2_NO_TILE64`, `ROCMINFER_RDNA2_TILE32`
- Attention: `ROCMINFER_RDNA2_NO_TILE_ATTN`, `ROCMINFER_RDNA2_NO_FLASH_ATTN`,
  `ROCMINFER_RDNA2_TILE_ATTN_MODE`

The IQ2_XS/IQ3_XXS/IQ4_NL tiled MoE NT override was completely non-functional.

### 4. `amdgpu_waves_per_eu` occupancy hints — commit `64a2f5c`

**What:** Added the second-parameter occupancy hint to 3 grouped MoE kernels:

| Kernel | Hint | Why |
| --- | --- | --- |
| `grouped_gate_up_geglu_i8_tiled_kernel` | `(4, 8)` | Paired down kernel already had `(6, 8)`; this was the NT=32 regression kernel. 4 waves for 2-bit types (matches `A8Tiled64Waves`). |
| `grouped_gate_up_r2_kernel` | `(6, 8)` | MXFP4 prefill dominant cost (42.4%). |
| `grouped_down_r2_kernel` | `(6, 8)` | Paired MXFP4 down kernel. |

These are compiler hints that cap register usage to guarantee wave occupancy. They don't
change the kernel algorithm or numerics.

### 5. Configurable staging ring + I/O threads — commit `113ccb7`

**What:** Makes hardcoded PrefillStager parameters env-tunable:
- `ROCMINFER_RDNA2_MOE_RING_SLOTS=N` (default 2) — larger ring = more concurrent disk reads
- `ROCMINFER_RDNA2_MOE_IO_THREADS=N` (default 2) — more threads = parallelized disk reads

Targets the 23.3s host-staging idle / 93 GB H2D gap (worklog priority #1).

### 6. Configurable MoE NT cap — commit `113ccb7`

**What:** `ROCMINFER_RDNA2_MOE_MAX_COUNT=N` (default 48) overrides the grouped MoE NT cap
(`max_count_launch`). Lower values (16, 32) reduce register pressure; higher values maximize
weight reuse. Enables the NT experiments from the KERNEL_OPTIMIZATION_DEBATE verdict.

## New env var reference

| Env var | Default | Purpose |
| --- | ---: | --- |
| `ROCMINFER_RDNA2_FREE_TOKEN` | 0 | FreeToken bandwidth-adaptive CPU/GPU split |
| `ROCMINFER_RDNA2_FREE_TOKEN_BPCIE` | 27.6 | PCIe H2D bandwidth (GB/s) for q* formula |
| `ROCMINFER_RDNA2_FREE_TOKEN_BHOST` | 12.0 | CPU expert compute bandwidth (GB/s) for q* formula |
| `ROCMINFER_RDNA2_MOE_PREFETCH` | 0 | N-gram expert prefetch into host tier |
| `ROCMINFER_RDNA2_MOE_RING_SLOTS` | 2 | PrefillStager ring slot count |
| `ROCMINFER_RDNA2_MOE_IO_THREADS` | 2 | PrefillStager I/O worker count |
| `ROCMINFER_RDNA2_MOE_MAX_COUNT` | 48 | Grouped MoE NT cap (max routes/expert tile) |
| `ROCMINFER_RDNA2_MOE_NT` | auto | Tiled MoE NT override (now fixed — was broken by NINFER typo) |
| `ROCMINFER_RDNA2_NO_TILED_MOE` | unset | Disable tiled MoE (now fixed) |
| `ROCMINFER_RDNA2_NO_TILE64` | unset | Disable tile64 dense path (now fixed) |
| `ROCMINFER_RDNA2_TILE32` | unset | Force tile32 dense path (now fixed) |
| `ROCMINFER_RDNA2_NO_TILE_ATTN` | unset | Disable tile attention (now fixed) |
| `ROCMINFER_RDNA2_NO_FLASH_ATTN` | unset | Disable flash attention (now fixed) |
| `ROCMINFER_RDNA2_TILE_ATTN_MODE` | unset | Tile attention mode (now fixed) |
| `ROCMINFER_RDNA2_DEV_ROUTE_MAX_TOKENS` | 8 | Device-routed MoE token threshold |
| `ROCMINFER_RDNA2_CPU_SHARE` | 0 | Fixed-percent CPU expert share (legacy) |

## Papers NOT implemented (and why)

| Paper | Reason |
| --- | --- |
| arXiv:2509.02408 LLRU | `ExpertResidency` is structurally per-layer; cross-layer LLRU needs shared-pool refactor of slot ownership invariants. Component exists and is tested (`llru_policy.*`), but wiring requires compile/test. |
| arXiv:2609.15627 expert sorting | Hot-experts-first changes FP scatter-add reduce order (non-associative) → potential greedy ID change. Not safe without ID-parity A/B. |
| arXiv:2401.18079 KVQuant | Per-channel K / pre-RoPE / outlier split changes KV numerics. Engine already has BF16/INT8/rotated KV. Needs exact-ID gate. |
| arXiv:2611.09722 FOSCAR | Affine folding for 2/4-bit KV. Engine is BF16 by default; only relevant if low-bit KV caches are added. |
| arXiv:2603.05451 FlashAttention-4 | LPT scheduling + exp emulation are kernel changes needing compile/test. RDNA2 has no TMEM/TMA/2-CTA. |
| arXiv:2609.14864 roofline | Useful guidance only; the trace already reports GB/s per component. A summary roofline metric would be nice-to-have instrumentation. |
| §8.7 moe_prefill_driver | Macro-chunk orchestration, complex multi-window staging. Needs compile/test. |
| O-07 repeated A8 quant | Per-family change; `activation_prequantized` flag exists but wiring across 9 families is complex and risky blind. |
| Phase 6 dense dispatch holes | New kernels needed (Block64/128 multi-token, Block32 tile8s). Compile/test required. |

## Acceptance gates (all need user build + A/B)

1. **ctest 22/22 pass** — no kernel algorithm change; only compiler hints + host-side flow.
2. **MXFP4 oracle PASS** — `max_abs` unchanged (no numerics change).
3. **Identical greedy IDs** — all changes are behind opt-in flags or are compiler hints;
   default behavior is unchanged.
4. **Median kernel time** — the `amdgpu_waves_per_eu` hints should improve or maintain
   grouped MoE kernel time (especially NT=32 tiled path).
