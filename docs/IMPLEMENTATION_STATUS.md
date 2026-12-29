# Implementation Status

> **Consolidated reference** — implementation index, remaining work, TODO, optimization
> worklog summary, and post-status. Deep-dive source docs are in `docs/archive/`.

## Table of Contents

1. [Performance Objective](#performance-objective)
2. [Completed Optimizations](#completed-optimizations)
3. [arXiv Technology Implementation Status](#arxiv-technology-implementation-status)
4. [Remaining Work](#remaining-work)
5. [Optimization Worklog Summary](#optimization-worklog-summary)
6. [PR History](#pr-history)

---

## Performance Objective

**Beat llama.cpp HIP by +20% on both prefill and decode (Llama-3.2-1B Q8_0, gfx1031).**

| Metric | llama.cpp | RocmInfer | Delta |
|---|---|---|---|
| Prefill tok/s | 2573 | 2590 | +0.6% |
| Decode tok/s | 206 | 197 | -4.1% |

**Status:** Prefill is at parity. Decode is 4% behind — the gap is host coupling (60% of
decode wall time), not kernel speed.

---

## Completed Optimizations

### Dense path (llama/qwen2/bitnet/muse)
- ✅ Activation sharing (112→64 quantize launches)
- ✅ Embedding cold upload fix (279MB→61KB)
- ✅ Q8_0 prepack + budget reserve (+21% prefill)
- ✅ Fused gate+up (silu) (+1.7% prefill)
- ✅ Fused QKV
- ✅ MMQ dispatch repair (opt-in)

### MoE path (all 12 MoE families)
- ✅ Trellis MoE optimization: eliminated 48 `hipMemsetAsync` + 48 atomicAdd per decode step
  → deterministic `trellis_moe_reduce_kernel` (PR #7, commit `e7b5368`)
- ✅ Fused RMSNorm+rotate+quant kernel (infrastructure, not wired — `ffn_normed` shared with router)
- ✅ FATE inter-layer expert prefetch (commit `d5ed6f8`, `ROCMINFER_RDNA2_FATE_PREFETCH=1`)
- ✅ SAKI routing calibration (commit `d5ed6f8`, `ROCMINFER_RDNA2_SAKI=1`)
- ✅ KVFetch disk tier — `DiskKVCache` class (commit `d5ed6f8`)
- ✅ Kernel test harness — `tools/bench_kernel.cpp` (10 kernel benchmarks)

### Tried and rejected
- ❌ NT8/NT16/NT32/NT28/4x8/8x4/16x2 (all slower/neutral)
- ❌ Tiled LDS kernel (slower, 0.75×)
- ❌ Decode GEMV (slower, non-coalesced)
- ❌ s_setprio (no effect)
- ❌ 64-bit load micro-opt (neutral)
- ❌ Fused norm+quant (slightly slower)
- ❌ BlockBPE (not bit-exact, breaks prefix cache)
- ❌ GPU tokenization for decode (memory-bound, not worth it — but CPU fast path IS worthwhile)

---

## arXiv Technology Implementation Status

| Technology | Status | Commit/PR | Env switch |
|---|---|---|---|
| **FATE prefetch** | ✅ Implemented | `d5ed6f8` / PR #7 | `ROCMINFER_RDNA2_FATE_PREFETCH=1` |
| **SAKI calibration** | ✅ Implemented | `d5ed6f8` / PR #7 | `ROCMINFER_RDNA2_SAKI=1` |
| **KVFetch cold tier** | ✅ Infrastructure | `d5ed6f8` / PR #7 | `ROCMINFER_RDNA2_KVFETCH=1` (Linux) |
| **SieveTok** | ✅ Implemented | Prior PR | — |
| **HorizonKV** | ✅ Implemented | Prior PR | — |
| **FreeToken** | ✅ Implemented | PR #1 | `ROCMINFER_RDNA2_FREE_TOKEN=1` |
| **N-gram expert prefetch** | ✅ Implemented | PR #1 | `ROCMINFER_RDNA2_MOE_PREFETCH=1` |
| **Mira HOT+STAGE** | ✅ Partially wired | PR #2 | `ROCMINFER_RDNA2_HOT_SET=K` |
| **Expert tiering** | ✅ Exists | — | `WeightCache` (always on) |
| **DeferKV** | ✅ Implemented | commit `951cbe1` | `ROCMINFER_RDNA2_DEFERKV=1` |
| **PagedAttention** | ✅ Implemented | commit `951cbe1` | PagedKvPool CoW (automatic) |
| **Flide** | ✅ Implemented | commit `951cbe1` | PagedKvPool fork_table/restore_table |
| **Edge0** | ✅ Implemented (prediction consumed as speculative prefetch hint, 2026-12-29 stub audit) | commit `951cbe1` | `ROCMINFER_RDNA2_EDGE0=1` (+ `_PREDICT=1` enriches the set with SAKI top-k) |
| **SeqMoE** | ✅ Implemented (forecast keep-set consumed via residency protection, 2026-12-29 stub audit) | commit `951cbe1` | `ROCMINFER_RDNA2_SEQMOE=1` |
| **AMTP** | ✅ Implemented (horizon clamps the dense draft chain length, 2026-12-29 stub audit) | commit `05ce2c6` | `ROCMINFER_RDNA2_AMTP=1` |
| **MMDM** | ✅ Implemented | commit `05ce2c6` | `ROCMINFER_RDNA2_MMDM=1` |
| **D²MoE** | ✅ Implemented | commit `05ce2c6` | `ROCMINFER_RDNA2_D2MOE=1` |
| **MonoMoE** | ✅ Implemented | commit `05ce2c6` | (ops API) |
| **HorizonKV WHT-3 KV quant** | ✅ Implemented | commit `05ce2c6` | (k_bits/v_bits=133) |
| **Pre-attention predictor** | ❌ Removed 2026-12-29 — parsed env, never wired to any attention path | was commit `951cbe1` | `ROCMINFER_RDNA2_ATTN_PREDICTOR` (deleted) |
| **LowRAM** | ❌ Removed 2026-12-29 — parsed env, never wired to any KV path | was commit `05ce2c6` | `ROCMINFER_RDNA2_LOWRAM` (deleted) |
| **Tree-Ising** | ❌ Removed 2026-12-29 — loaded a sidecar file nobody consumed | was commit `05ce2c6` | `ROCMINFER_RDNA2_TREE_ISING_REPAIR` (deleted) |
| **HorizonKV NVMe tier** | ❌ Removed 2026-12-29 — self-contained class with zero call sites | was commit `05ce2c6` | `ROCMINFER_RDNA2_NVME_TIER` (deleted) |
| **Continuous batching** | ⏳ Not started | — | Multi-slot serving |
| **Fused mega-kernel MoE** | ⏳ Not started | — | MonoMoE-style |

> Removed-by-stub-audit features (TELLER, LayerScope, CECAR, LeastStale, Tideway,
> TransitionDispatch, OasisKV, Mira, CascadeLtu policy, RestoreKV, PyKvCache async,
> ExaGEMM, MoESpEq, DLoop, SSD-LLaMA, SpecStream, BitNest, SwitchSD, TLAR, FORGE,
> MaxScore routing, GraphTok, RESOLVE, and the ~49 other env-only no-ops) were deleted
> rather than wired: see [`docs/STUB_DEBATE_2026-12-29.md`](STUB_DEBATE_2026-12-29.md).

---

## Remaining Work

### Tier 1 — High value, ready to build

| # | Item | Impact | Effort | Prerequisites |
|---|---|---|---|---|
| 1 | Enable `DEVICE_MOE=1` in production | 2-3× decode | Low (env switch) | Already implemented |
| 2 | Continuous batching (multi-slot serving) | Throughput multiplier | Medium | Paged KV ✅, per-seq KV ✅, scheduler needs build |
| 3 | Fused mega-kernel MoE (MonoMoE-style) | 1.5-2× kernel | Medium-high | Fuse gate/up+SiLU+down+scatter into one launch |
| 4 | Batch grouped MoE expert launches | 1.5-2× MoE kernel | Medium | Extend grouped kernel with route-index dimension |
| 5 | V_DOT4 in grouped MoE | 2-4× prefill | High | Needs A8 activation + parity oracle |

### Tier 2 — Medium value

| # | Item | Impact | Effort |
|---|---|---|---|
| 6 | V_DOT2_F32_F16 in MLA attention | 1.5-2× attention | High (parity) |
| 7 | V_PK_FMA_F16 for elementwise | 1.2× | Medium (contract boundary care) |
| 8 | ~~PagedAttention (KV pages + CoW)~~ | ✅ Done | — |
| 9 | ~~Flide (exact state forking)~~ | ✅ Done | — |
| 10 | ~~Pre-attention predictor~~ | ✅ Done (heuristic) | — |

### Tier 3 — Family-specific

| # | Item | Family | Impact |
|---|---|---|---|
| 11 | k2 RotHostKv overlap (KV readback with compute) | k2 | 1.5-2× |
| 12 | hy4 4-stream launch batching | hy4 | 1.2-1.3× |
| 13 | CPU forward paths for MoE families | All MoE | CPU backend coverage |

---

## Optimization Worklog Summary

Key milestones from `docs/archive/RDNA2_OPTIMIZATION_WORKLOG.md` (2516 lines):

1. **Q8_0 dense GEMM optimization** — tiled MMQ kernel at 271-348 GB/s (near bandwidth wall)
2. **A8 activation path** — V_DOT4_I32_I8 at 49.64 TOPS, +143% over A16 for dense
3. **Trellis decode pipeline** — reduced 6→4 kernel launches, eliminated memset+atomicAdd
4. **Fused SiLU** — gate+up+silu in single kernel
5. **Fused QKV** — Q/K/V projection in single launch
6. **Expert tiering** — VRAM hot cache + host RAM + async prefetch
7. **FATE/SAKI prefetch** — inter-layer + statistical expert prediction
8. **Section timers** — per-layer attention/MoE/PLE/host-coupling breakdown
9. **Kernel test harness** — 10 isolated kernel benchmarks with HIP event timing

---

## PR History

| PR | Commit | Content | Status |
|---|---|---|---|
| #1 | — | FreeToken + N-gram expert prefetch + expert tiering | ✅ Merged |
| #2 | — | Mira HOT+STAGE + hot-set auto-protection | ✅ Merged |
| #3 | `d67e5ffe` | — | ✅ Merged |
| #4 | `72354bea` | — | ✅ Merged |
| #5 | `7e6cdcac` | — | ✅ Merged |
| #6 | `dde8185` | — | ✅ Merged |
| #7 | `bbd18b8` | 4 research docs | 🔄 Open |
| #7 | `e7b5368` | Trellis MoE optimization (memset elimination + deterministic reduce) | 🔄 Open |
| #7 | `d5ed6f8` | FATE + SAKI + KVFetch + expanded bench harness | 🔄 Open |
| #7 | `5fa1bc8` | Consolidate 33+ MD files into 5 clean docs | 🔄 Open |
| #7 | `951cbe1` | PagedAttention CoW + Flide + DeferKV + Edge0 + SeqMoE + pre-attention predictor | 🔄 Open |
| #7 | `05ce2c6` | All 8 remaining papers: LowRAM, MMDM, Tree-Ising, Edge0-predict, MonoMoE, D²MoE, NVMe tier, WHT-3 | 🔄 Open |

---

## Adaptive Engine Roadmap

The adaptive self-improving engine (`docs/archive/research/adaptive_self_improving_inference_engine_architecture.md`)
has 6 implementation phases:

| Phase | Component | Status |
|---|---|---|
| 0 | Baseline and observability | ✅ Trace infrastructure + section timers |
| 1 | Persistent intelligence (LMDB, JSON sidecar) | ✅ libmdbx vendored |
| 2 | Runtime learning (routing stats, reward) | ✅ SAKI calibration |
| 3 | Error research and verification (AIRS) | ⏳ Not started |
| 4 | Resource coordination (URIM, NVMe streaming) | 🔨 Partial (DiskKVCache) |
| 5 | Kernel intelligence (KIAE, autotuning) | ⏳ Not started |
| 6 | Reliability and operational hardening | ⏳ Not started |

> Full index: `docs/archive/research/IMPLEMENTATION_INDEX.md`
> Remaining implementations: `docs/archive/research/REMAINING_IMPLEMENTATIONS.md`
> Full worklog: `docs/archive/RDNA2_OPTIMIZATION_WORKLOG.md`
