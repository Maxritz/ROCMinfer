# LLM Component Map — Engine Applicability Review

**Source:** `LLM_COMPONENT_MAP.md` — 702 arXiv papers classified into 16 engine components.
**Date:** 2026-12-27
**Scope:** Papers whose techniques apply to ROCMinfer's trellis MoE integration, expert caching, and RDNA2 backend.

---

## Summary

The map covers 16 components. Five are directly relevant to the current trellis work
and near-term engine improvements:

| Component | Papers | Relevance |
|---|---|---|
| Expert store + LRU hot cache | 109 | WeightCache prefetch/eviction, trellis tile pinning |
| MoE router | 95 | Routing, load balancing, expert prediction |
| MTP / speculative decoding | 60 | DSpark drafter, speculative decode |
| Vulkan/backend kernels | 48 | HIP kernel patterns, fused MoE |
| Quantization & low-bit | (in Other) | Trellis decode, int8 DP4A |

Zero papers for: GGUF loader, Expert FFN, RMSNorm — these are infrastructure
components where academic work is scarce; the engine's implementations are
grounded in format specs (GGUF, Fermion) rather than papers.

---

## Tier 1 — Directly Applicable Now

### MonoMoE: Fused Mega-kernel for Quantized MoE Decoding
[2609.04244](https://arxiv.org/abs/2609.04244) · Component 59 (Quantization)

**What it does:** A single fused GPU mega-kernel that performs expert decode +
matmul + activation for quantized MoE layers, eliminating intermediate memory
round-trips between decode, matmul, and activation kernels.

**Applicability:** This is exactly what the trellis integration achieves —
`trellis_mul_mat_id_tb_kernel` fuses tile decode → int8 DP4A → accumulate in one
kernel launch per (row, expert-group). The current pipeline has 6 kernel launches
(rotate_quant, mul_mat_id_tb_gu, situ_mul, rotate_quant_dn, mul_mat_id_tb_dn,
scatter_add). MonoMoE's approach suggests fusing the situ_mul into the gate_up
matmul kernel and the scatter_add into the down matmul kernel, reducing to 2-3
launches. **Future optimization candidate.**

### ExFlow: Inter-Layer Expert Affinity
[2401.08383](https://arxiv.org/abs/2401.08383) · Component 54 (Expert prediction)

**What it does:** Predicts which experts layer L+1 will activate based on layer L's
routing, enabling speculative expert prefetching across layers.

**Applicability:** The engine's WeightCache already supports expert prefetching
(`preload_all_experts_vram`, `prefetch_active_experts`). ExFlow's inter-layer
affinity model could improve prefetch accuracy — instead of prefetching all
recently-hot experts, predict the next layer's experts from the current layer's
route ids. For trellis layers, this is less critical (all tile data is resident),
but for mixed trellis/dense layers it could reduce VRAM pressure. **Medium-term
enhancement to the prefetch policy.**

### PowerInfer: Consumer-Grade GPU MoE
[2312.12456](https://arxiv.org/abs/2312.12456) · Component 68 (Schedule)

**What it does:** Runs MoE inference on consumer GPUs by offloading cold experts
to CPU and overlapping transfers with computation. Uses a neuron-level hot/cold
classification.

**Applicability:** The engine's CPU backend (`ROCMINFER_CPU_BACKEND=1`) and the
trellis CPU fallback (`trellis_moe_matmul_host`) provide the infrastructure for
CPU-GPU split execution. PowerInfer's transfer-compute overlap pattern could be
applied when VRAM is insufficient to pin all trellis tile data — offload some
experts' tiles to host memory and overlap H2D transfers with GPU decode of
resident experts. **Relevant if the model exceeds VRAM capacity.**

---

## Tier 2 — Applicable to Future Engine Work

### D²MoE: Dual Routing for On-Device MoE
[2504.15299](https://arxiv.org/abs/2504.15299) · Component 54

**What it does:** A secondary lightweight router that selects a subset of experts
for full computation, reducing the number of experts that need to be decoded.

**Applicability:** For trellis-coded experts, the decode cost is proportional to
the number of routed experts × rows. A dual-routing scheme that prunes to fewer
experts before decode would reduce the `trellis_mul_mat_id_tb` grid size. The
engine already supports `moe_topk_override()` for reducing TOPK at runtime;
D²MoE's approach is more principled (learned secondary router vs. env-var
override). **Future: learned TOPK reduction.**

### Fiddler: CPU-GPU Orchestration
[2402.07033](https://arxiv.org/abs/2402.07033) · Component 55

**What it does:** Pre-computes expert outputs on CPU while GPU handles other
layers, using a dependency-aware scheduler.

**Applicability:** The trellis CPU fallback path (`trellis_moe_matmul_host` in
`ggml_host.h`) could be used as a pre-compute engine for cold experts while the
GPU handles hot experts. Fiddler's scheduler could orchestrate this split.
**Relevant for very large expert counts (>128) where VRAM can't hold all tiles.**

### BitMTP: Multi-Token Prediction with Low-Bit LLMs
[2610.28500](https://arxiv.org/abs/2610.28500) · Component 33 (Speculative)

**What it does:** MTP heads that operate on low-bit (quantized) representations,
reducing the overhead of speculative drafting.

**Applicability:** The DSpark drafter already supports MTP. BitMTP's approach of
keeping the drafter in low-bit format aligns with the engine's "keep quants"
constraint. Could inform a trellis-coded drafter path. **Long-term: trellis MTP.**

---

## Tier 3 — Background / Patterns

### Expert Caching & Eviction (109 papers)
Papers in this cluster (ZipMoE, SliceMoE, ReMoE, OD-MoE, APEX) study expert
caching policies. The engine's WeightCache already implements LRU hot cache with
route-profile seeding and heat decay. Key patterns confirmed by the literature:
- **Route-profile seeding** (APEX, OD-MoE): preload hot experts from historical
  route data. Engine does this via `load_route_profile()`.
- **Cache-affinity scheduling** (ZipMoE): reorder token batches to maximize
  expert reuse. Engine's grouped MoE path groups tokens by expert.
- **Bit-sliced caching** (SliceMoE): cache partial expert weights at different
  precisions. Could apply to trellis — cache decoded tiles at int8 instead of
  re-decoding each forward.

### Vulkan Backend Kernels (48 papers)
This cluster includes GPU kernel optimization papers. The trellis HIP kernels
already use the patterns common in this literature:
- Template specialization on problem dimensions (`trellis_rotate_quant_kernel<N_COLS, N_Q>`)
- Shared memory for tile data (`__shared__ float sx[N_COLS]`)
- Workgroup-level reductions
- int8 DP4A for fused decode+matmul

The Vulkan reference (`neutrino2-vulkan`) uses `dotPacked4x8EXT` for the same
int8 dot product. The HIP equivalent uses manual `int8_t* wp, yp; isum += wp[b]*yp[b]`
which the ROCm compiler maps to `dot4` instructions.

---

## Not Applicable / Out of Scope

- **Training-time papers** (majority of "Other", 248 papers): the engine is
  inference-only.
- **Dense model papers** (RMSNorm, dense FFN): the engine already has mature
  implementations; no new techniques needed.
- **Distributed serving papers**: the engine targets single-GPU consumer hardware.

---

## Action Items

| Priority | Paper | Action |
|---|---|---|
| Future | MonoMoE | Fuse situ_mul into trellis gate_up kernel; fuse scatter_add into down kernel |
| Future | ExFlow | Add inter-layer expert prefetch to WeightCache |
| Conditional | PowerInfer | Implement CPU-GPU split for trellis when VRAM < tile data size |
| Future | D²MoE | Learned TOPK reduction before trellis decode |
| Future | SliceMoE | Cache decoded trellis tiles (int8) to avoid re-decode |
