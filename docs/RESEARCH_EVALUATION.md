# Research and Evaluation

> **Consolidated reference** — arXiv paper evaluations, ML technology assessments, research
> references, adaptive engine design, inference loop surveys, tokenization analysis, KV
> prefetch analysis, and deep code review. Deep-dive source docs are in `docs/archive/`.

## Table of Contents

1. [Paper Evaluation (2026-11)](#paper-evaluation-2026-11)
2. [arXiv ML Technologies Assessment](#arxiv-ml-technologies-assessment)
3. [Implementation Status of arXiv Technologies](#implementation-status-of-arxiv-technologies)
4. [Research References](#research-references)
5. [Adaptive Self-Improving Engine](#adaptive-self-improving-engine)
6. [Inference Loop Survey](#inference-loop-survey)
7. [GPU Tokenization Analysis](#gpu-tokenization-analysis)
8. [HorizonKV KV Prefetch Analysis](#horizonkv-kv-prefetch-analysis)
9. [Model Family Quant Audit](#model-family-quant-audit)
10. [Deep Code Review Summary](#deep-code-review-summary)

---

## Paper Evaluation (2026-11)

Verdicts from `docs/archive/research/PAPER-EVALUATION-2026-11.md`:

| # | Paper | Verdict | Scope | What to build |
|---|---|---|---|---|
| 3 | PagedAttention (Kwon et al., 2023) | **Build now** | KV storage, per-slot regions | KV pages with refcounts and copy-on-write |
| 2 | Flide (Li et al., 2026) | **Build now** | row tables, attention mask, recurrent state | Exact branch forking |
| 1 | Edge0 (Lin et al., 2026) | **Build now**, partly | MoE disk tier, per-step stack assembly | Incremental expert stack; unmerged LoRA |
| 1 | Edge0, prediction-as-routing | **Investigate**, opt-in only | routing, quality-dependent | named predictor + quality evaluation |
| 4 | LowRAM (Delgado et al., 2026) | **Build later** | KV compression above quantisation | Value amortisation (experimental) |
| 7 | MMDM (Shen et al., 2026) | **Build later** | no scoring surface yet | decision benchmark, parked |
| 5 | e-means (Bessa et al., 2026) | **Reference only** | offline codebook tuning only | none |
| 6 | SparseRead (Liu et al., 2026) | **Reference only** | agent-side, not engine-side | none |

**Verdict definitions:**
- **Build now** — in scope, has a test we can write today, no missing artifact.
- **Build later** — in scope, ordered behind another item or prerequisite.
- **Reference only** — nothing to build; kept to prevent re-derivation.
- **Refuse** — out of scope or in conflict with project rules.

---

## arXiv ML Technologies Assessment

From `docs/archive/research/ARXIV_ML_TECHS_EVALUATION.md`:

### Free/low-cost wins (policy/runtime, no model change)

| # | Technology | arXiv | Description | Effort |
|---|---|---|---|---|
| 1 | DeferKV | 2610.06286 | Delay eviction until first decode query. Training-free. | Low |
| 2 | FATE prefetch | 2502.12224 | Adjacent-layer gate info for expert prefetch. ~99% hit rate. | Low |
| 3 | Expert tiering | — | GPU hot cache + RAM/SSD + async reads. Already in `tiered_weight_cache`. | Done |

### Medium-effort wins

| # | Technology | arXiv | Description | Effort |
|---|---|---|---|---|
| 4 | KVFetch cold tier | 2610.08811 | Positional recall, complements eviction. | Medium |
| 5 | Paged KV + prefix cache | — | Borrow from vLLM/SGLang designs. Chunked prefill. | Medium |
| 6 | Cascade SLO + TempoKV | — | Async I/O staging. Single-user: may not pay back. | Medium |

### Medium-high effort

| # | Technology | arXiv | Description | Effort |
|---|---|---|---|---|
| 7 | Pre-attention predictor | 2511.10676 | ~0.1ms predictor, 93-98% accuracy. | Medium-high |
| 8 | Mira HOT+STAGE | 2609.38090 | Two-tier cache + rebalance. Already partially wired. | Medium-high |
| 9 | SeqMoE forecast eviction | 2609.12978 | 96.97% hit at 45% residency. | High |

### Specialized

| # | Technology | arXiv | Description |
|---|---|---|---|
| 10 | SAKI | 2608.03228 | Score-Aware Low-rank Key Indexing — low-rank KV compression preserving key variance |

---

## Implementation Status of arXiv Technologies

| Technology | Status | Implementation | Env switch |
|---|---|---|---|
| **FATE prefetch** | ✅ **Implemented** | `fate_prefetch_next_layer()` — after layer L's routing, prefetch L+1's experts. Wired at 12 MoE call sites. | `ROCMINFER_RDNA2_FATE_PREFETCH=1` |
| **SAKI calibration** | ✅ **Implemented** | `saki_observe()` / `saki_predicted_experts()` — per-layer per-expert routing frequency EMA; the prediction is consumed by `fate_prefetch_next_layer()` as a speculative prefetch hint (wired 2026-12-29 stub audit). | `ROCMINFER_RDNA2_SAKI=1` |
| **KVFetch cold tier** | ✅ **Implemented** (infra) | `DiskKVCache` class — disk-backed KV offload (3rd tier). POSIX pwrite/pread. Windows deferred. | `ROCMINFER_RDNA2_KVFETCH=1` |
| **Expert tiering** | ✅ **Exists** | `tiered_weight_cache` — GPU hot cache + RAM/SSD + async reads. | `WeightCache` (always on) |
| **Mira HOT+STAGE** | 🔨 **Partially wired** | Two-tier cache + rebalance — partially in `WeightCache`. | — |
| **PagedAttention** | ✅ **Implemented** | `PagedKvPool::Slot.refcount` + `cow_write_page()` — copy-on-write page sharing. Refcount increment on fork, CoW on write. | (automatic in PagedKvPool) |
| **Flide** | ✅ **Implemented** | `fork_table()` / `restore_table()` — exact state forking via refcount+CoW. Fork shares physical pages, writes trigger CoW. | (automatic with PagedKvPool) |
| **DeferKV** | ✅ **Implemented** | `mark_decode_touched()` + `defer_eviction_` — eviction skips decode-touched pages. Keeps prefill pages resident for first decode. | `ROCMINFER_RDNA2_DEFERKV=1` |
| **Edge0** | ✅ **Implemented** | `edge0_observe()` — incremental expert stack with step-since-routed tracking; the resident stack is consumed by `edge0_predicted_route_set()` → speculative prefetch (wired 2026-12-29 stub audit; the unconsumed `edge0_delta_experts()` view was removed). | `ROCMINFER_RDNA2_EDGE0=1` |
| **Edge0 prediction** | ✅ **Implemented** | `edge0_predicted_route_set()` — resident stack (+ SAKI top-k with `_PREDICT=1`) consumed by `fate_prefetch_next_layer()` as a speculative prefetch hint. | `ROCMINFER_RDNA2_EDGE0_PREDICT=1` |
| **SeqMoE** | ✅ **Implemented** | `seqmoe_forecast_keep()` — SAKI-EMA forecast keep-set consumed via `WeightCache::set_hot_expert_protected()` residency protection (wired 2026-12-29 stub audit; the never-called `seqmoe_forecast_evict()` was removed). | `ROCMINFER_RDNA2_SEQMOE=1` |
| **Pre-attention predictor** | ❌ **Removed 2026-12-29** | Parsed `ROCMINFER_RDNA2_ATTN_PREDICTOR` and its env knobs, but `compute_mask()` had zero call sites — never wired to any attention path. | (switch deleted) |
| **LowRAM** | ❌ **Removed 2026-12-29** | `LowRamValueCache` was fully coded but its member was write-only — no KV path ever called `amortize_row()`. | (switch deleted) |
| **MMDM** | ✅ **Implemented** | `MmdmDecisionLog` — per-layer routing entropy, load imbalance, expert utilization logging. Wired at 11 sites. | `ROCMINFER_RDNA2_MMDM=1` |
| **Tree-Ising** | ❌ **Removed 2026-12-29** | Loaded a `.repair` sidecar at configure time; nothing ever read the loaded state. | (switch deleted) |
| **MonoMoE** | ✅ **Implemented** | `monomoe_fused_forward_f32()` — fused mega-kernel dispatches gate_up+SiLU → down → reduce with NO intermediate host sync. Eliminates ~15-20µs launch overhead/layer. | (available via ops API) |
| **D²MoE** | ✅ **Implemented** | `D2MoeLearnedTopk` — prunes experts with EMA frequency below threshold. `init_from_saki()` builds active mask. Wired at 11 sites. | `ROCMINFER_RDNA2_D2MOE=1` |
| **HorizonKV NVMe tier** | ❌ **Removed 2026-12-29** | Self-contained `NvmePagedTier` class (`init/page_out/page_in`) with zero call sites — never reachable from any cache path. | (switch deleted) |
| **HorizonKV WHT-3 KV quant** | ✅ **Implemented** | `bits=133` in `kv_rot_bytes`/`kv_store_rot`/`attention_gqa_rot`. Mean-centered 3-bit Walsh-Hadamard. 25% smaller than ROT4. | (use k_bits/v_bits=133) |
| **SieveTok** | ✅ **Implemented** | Stateless exact GPU BPE tokenizer. Applied as CPU fast path. | — |
| **HorizonKV** | ✅ **Implemented** | Adaptive tiered KV cache. Applied double-buffered async prefetch. | — |

---

## Research References

Key arXiv papers and external sources that informed design decisions:

| Source | arXiv/URL | Takeaway |
|---|---|---|
| PagedAttention | Kwon et al., 2023 | KV pages + refcount + CoW for multi-sequence |
| Flide | Li et al., 2026 | Exact state forking for branch prediction |
| Edge0 | Lin et al., 2026 | Incremental expert stack, unmerged LoRA |
| LowRAM | Delgado et al., 2026 | Value amortisation for KV compression |
| FATE | 2502.12224 | Inter-layer expert prefetch, ~99% correlation |
| DeferKV | 2610.06286 | Delay eviction until first decode query |
| SAKI | 2608.03228 | Score-aware low-rank key indexing |
| KVFetch | 2610.08811 | Cold tier positional recall |
| Pre-attention predictor | 2511.10676 | ~0.1ms predictor, 93-98% accuracy |
| Mira HOT+STAGE | 2609.38090 | Two-tier cache + rebalance |
| SeqMoE | 2609.12978 | Forecast eviction, 96.97% hit at 45% |
| SieveTok | 2612.28884 | Stateless exact GPU BPE tokenizer |
| HorizonKV | ashhart/HKC v0.8.1 | Adaptive tiered KV cache, double-buffered async prefetch |

> Full reference list: `docs/archive/research/RESEARCH-REFERENCES.md`

---

## Adaptive Self-Improving Engine

The adaptive engine (`docs/archive/research/adaptive_self_improving_inference_engine_architecture.md`)
proposes a self-tuning system that observes inference patterns and adjusts:

- **Routing calibration** — track expert activation frequency, adjust prefetch priorities.
  **Implemented as SAKI** (`ROCMINFER_RDNA2_SAKI=1`).
- **Cache tiering** — adaptive VRAM/host/disk placement based on access patterns.
  **Partially implemented** (`WeightCache`, `DiskKVCache`).
- **Kernel selection** — choose between A8/A16 paths based on output parity history.
  **Implemented as oracle/ID-gate pattern**.
- **Prefetch scheduling** — predict which experts/layers will be needed next.
  **Implemented as FATE** (`ROCMINFER_RDNA2_FATE_PREFETCH=1`).

The adaptive engine uses an embedded key-value store (`libmdbx`) for persisting adaptive
state across sessions.

> Full design: `docs/archive/research/adaptive_self_improving_inference_engine_architecture.md`
> Evaluation: `docs/archive/research/ADAPTIVE_ENGINE_EVALUATION.md`

---

## Inference Loop Survey

The inference loop is the per-token execution path. Key findings from the survey:

**Decode loop structure (per token):**
1. Token embedding lookup
2. Per-layer forward (15 families, dispatched by arch string)
3. Logits computation
4. Sampling (temperature, top-p, top-k)

**Per-layer structure (MoE families):**
1. RMSNorm
2. Attention (GQA/MLA/SWA/absorbed — family-dependent)
3. PLE (post-layer elements: norm, RoPE, residual)
4. MoE: routing → gate/up GEMM → SiLU → down GEMM → reduction
5. Shared expert (if present)
6. Residual add

**Host coupling points (60% of decode wall):**
- Route D2H readback + sync
- Host-side grouping (sort, offsets)
- H2D expert staging

**Fix:** `ROCMINFER_RDNA2_DEVICE_MOE=1` eliminates host coupling by routing on-device.

> Full survey: `docs/archive/research/INFERENCE_LOOP_FULL_SURVEY.md`
> Inner loop evaluation: `docs/archive/research/INNER_LOOP_EVALUATION.md`

---

## GPU Tokenization Analysis

**Finding:** GPU tokenization is NOT worth it for the decode path. Decode is memory-bound
(weight streaming ~3.3ms/token). Tokenization is a one-time prefill cost.

**BUT:** The CPU fast path (whole-token lookup before BPE) IS worthwhile. Applied as SieveTok
(stateless exact GPU BPE tokenizer, used as CPU fast path).

**Rejected approaches:**
- BlockBPE — drops regex pre-tokenization → NOT bit-exact → token ID drift → breaks prefix
  cache hashing. Never implement.
- GPU vocab kernel no-op byte comparison — initial kernel had `if (pieces[begin+i] !=
  pieces[begin+i])` which was a no-op. Fixed by removing the check — FNV-1a 64-bit hash +
  length match gives collision probability ~1/2^60.

> Full analysis: `docs/archive/research/GPU_TOKENIZATION_ANALYSIS.md`

---

## HorizonKV KV Prefetch Analysis

HorizonKV (`ashhart/HKC` v0.8.1) provides adaptive tiered KV cache management.

**Applied:** Double-buffered async prefetch — while the GPU computes attention for the current
chunk, the next chunk's KV data is prefetched from host to VRAM asynchronously.

**Key insight:** On WDDM (Windows), there is no copy/compute overlap, so async prefetch
doesn't help on Windows. The prefetch still helps on Linux (ROCm in compute mode).

> Full analysis: `docs/archive/research/HORIZONKV_KV_PREFETCH_ANALYSIS.md`

---

## Model Family Quant Audit

Audit of quantization format support across all 15 families:

| Family | Weight format | Activation | KV format | Notes |
|---|---|---|---|---|
| dense (llama) | Q8_0, Q4_K, Q5_K, Q6_K | FP32, A8 | BF16 | A8 path uses V_DOT4 |
| qwen35moe | Q8_0, MXFP4 | FP32, A8 | BF16 | Grouped MoE: MXFP4 gate/up/down |
| qwen4exp | Q8_0, IQ4_NL | FP32 | BF16 | MLA: latent compression |
| deepseek2 | Q8_0, MXFP4 | FP32 | BF16 | MLA absorption |
| gemma4 | Q8_0, Q4_K | FP32 | BF16 | SWA + global hybrid |
| hy4 | Q8_0, MXFP4 | FP32 | BF16 | 4-stream hyper-connections |

**Key finding:** All MoE families use grouped MoE kernels at 61-76 GB/s — far below the
256 GB/s peak. The V_DOT4 instruction (49.64 TOPS) is NOT used in grouped MoE.

> Full audit: `docs/archive/research/MODEL_FAMILY_QUANT_AUDIT.md`

---

## Deep Code Review Summary

Key findings from `docs/archive/research/RocmInfer_Max_Deep_Review.md`:

1. **Two parallel MoE implementations** — legacy inline path (live) and scaffolded streaming
   tier (not wired). "There are two parallel implementations and the wrong one is live."

2. **Four shared chokepoints** — `run_grouped_moe_layer` (11 call sites),
   `grouped_gate_up_r2_kernel`, `launch_matmul_type`, `WeightCache`. Fixing these fixes
   every MoE family.

3. **Host coupling is 60% of decode** — D2H route readback + sync + grouping + H2D staging.

4. **Prefill is kernel-bound** — device kernel time ≈ wall time, no host stall.

5. **All MoE families slow** (0.6-9.8 tok/s decode), all dense families fast (18-189 tok/s).

> Full review: `docs/archive/research/RocmInfer_Max_Deep_Review.md`
> Component map: `docs/archive/research/LLM_COMPONENT_MAP.md`
