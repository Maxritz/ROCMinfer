# Remaining Implementations — What Can Add Value

This document catalogues optimizations and features that are **not yet
implemented** but have been researched, evaluated, and identified as adding
value to ROCmInfer. Each item includes the rationale, effort estimate, and
prerequisites.

Items are ordered by **expected impact / effort ratio** (highest value first).

---

## Tier 1 — High value, ready to build

### 1. Continuous batching with multi-slot serving

**What:** Process multiple inference requests concurrently in a single GPU
forward pass, with in-flight batching (join new requests mid-generation, evict
finished ones).

**Why it matters:** The server (`tools/serve.cpp`) currently processes one
request at a time. The infrastructure exists — `MultiSeqPagedKvScheduler`
(`src/runtime/multi_seq_kv.h`), paged KV pools (`src/kv/paged_kv_pool.h`), and
per-sequence block tables — but the serve path doesn't use it for concurrent
requests. Enabling it would multiply throughput under concurrent load.

**Prerequisites:** Paged KV (✅ exists), per-sequence KV indexing (✅ exists),
request queue + scheduling policy (needs build).

**Effort:** Medium. The GPU kernels already support multi-token batches; the
work is in the server's request handling loop and slot management.

**Paper:** PagedAttention (Kwon et al., SOSP'23, arXiv:2309.06180) — verdict
"Build now" in `docs/research/PAPER-EVALUATION-2026-11.md`.

---

### 2. Fused mega-kernel MoE (MonoMoE-style)

**What:** Fuse the entire MoE layer — gate/up matmul + SiLU + down matmul +
scatter-add — into a single kernel launch. Currently the trellis path is 4
launches; the standard MoE path is gate_up + situ_mul + down + scatter.

**Why it matters:** Each kernel launch has ~5-10µs host overhead on WDDM. For
decode at 47 tok/s (~21ms/step), eliminating 2-3 launches saves 10-30µs/step.
More importantly, fusing eliminates intermediate buffer writes/reads — the
activation never round-trips through VRAM.

**Prerequisites:** Trellis fused SiLU kernel (✅ exists), fused scatter (✅
exists). The remaining fusion is down_matmul + scatter_add into the gate_up
kernel's output.

**Effort:** High (kernel-level). Requires careful LDS management and may
reduce occupancy. Should be gated behind an env flag and benchmarked.

**Source:** MonoMoE (from `docs/research/LLM_COMPONENT_MAP_REVIEW.md`).

---

### 3. DeferKV — delay KV eviction until first decode query

**What:** Instead of evicting KV blocks based on position recency alone, delay
eviction until a decode query actually needs the block. Training-free.

**Why it matters:** For long contexts with KV_HOST, the current eviction is
position-based (oldest chunks spilled first). DeferKV keeps blocks resident
until attention actually queries them, improving recall on long contexts with
sparse access patterns.

**Prerequisites:** KV_HOST (✅ exists), KV eviction policy (needs modification).

**Effort:** Low. Host-side policy change, no kernel modifications.

**Paper:** arXiv:2610.06286 — verdict "Free/low-cost win" in
`docs/research/ARXIV_ML_TECHS_EVALUATION.md`.

---

### 4. FATE-style adjacent-layer expert prefetch

**What:** Use the current layer's gate routing to predict which experts the
*next* layer will need, and prefetch them before that layer executes. ~99%
hit rate reported.

**Why it matters:** The n-gram prefetch (PR #1) predicts *next-token* experts
across decode steps. FATE predicts *next-layer* experts within the same step,
which is a tighter loop and higher hit rate. The two are complementary: n-gram
prefetches across time, FATE across depth.

**Prerequisites:** N-gram prefetch infrastructure (✅ exists), host-tier
expert cache (✅ exists).

**Effort:** Low-medium. Host-side, extend the existing prefetch worker.

**Paper:** arXiv:2502.12224 — verdict "Free/low-cost win".

---

### 5. SAKI — Score-Aware Low-Rank Key Indexing

**What:** Low-rank KV compression that preserves *attention scores* (q^T k)
rather than key variance (PCA). Derives an asymmetric rank-r projection from
the whitened query-key operator. Training-free, computable from two calibration
covariances per head.

**Why it matters:** Standard PCA-based KV compression preserves key variance
but not what attention actually uses. SAKI removes 13-30% of remaining recall
error at r=32. Gains concentrated in deep layers.

**Prerequisites:** Calibration pass to collect Σ_q, Σ_k per head during prefill.
SVD of the whitened operator. Projection applied at KV store time, reconstruction
at attention time.

**Effort:** Medium. Needs calibration infrastructure + modified KV store/attention
path. Design is ready.

**Paper:** arXiv:2608.03228 — "Design ready" in
`docs/research/ARXIV_ML_TECHS_EVALUATION.md`.

---

## Tier 2 — High value, larger effort

### 6. NVMe KV offload tier (HorizonKV pillar 4 extension)

**What:** Extend the KV_HOST system to spill cold KV blocks to NVMe when host
RAM is exhausted, enabling 1M-token contexts. Uses the `.blk` file format with
aligned per-layer records.

**Why it matters:** Currently `max_context` is bounded by host RAM capacity
(`host_bytes = layers × (k_layer_bytes + v_layer_bytes)`). An NVMe tier would
allow contexts far beyond RAM capacity — the HorizonKV lab demonstrated 1M
tokens in 10MB VRAM. The async double-buffered prefetch implemented in PR #5
is the foundation: the same pattern applies (NVMe → pinned host → GPU stage
buffer), just with file I/O instead of memcpy.

**Prerequisites:** Async KV prefetch (✅ implemented PR #5), KV_HOST (✅ exists),
KV quantization (✅ rot4/int8/KIVI). Needs: file I/O layer, paging policy,
eviction + recall.

**Effort:** High. New subsystem (file-backed KV paging, eviction policy,
recall correctness).

**Source:** HorizonKV ([ashhart/HKV](https://github.com/ashhart/HKV)),
SSD-LLaMA (arXiv:2609.18110).

---

### 7. HorizonKV moment residuals for evicted KV blocks

**What:** When a cold KV block is evicted entirely (not just quantized), keep
a first-order moment summary (mean value vector) so the attention denominator
isn't biased to zero. "Zero-drop" eviction.

**Why it matters:** Only relevant once NVMe offload with eviction is
implemented (item 6 above). Without moment residuals, evicted blocks bias the
softmax denominator, causing perplexity collapse on dense attention. With them,
eviction is near-lossless.

**Prerequisites:** NVMe KV offload tier (item 6). Not needed while KV_HOST
keeps full KV in host RAM (no eviction).

**Effort:** Medium. Fused into the FlashDecode kernel (HorizonKV's approach)
or applied as a post-processing correction.

**Source:** HorizonKV v0.8.0 technical report.

---

### 8. Sub-4-bit WHT KV quantization (HorizonKV WHT-3)

**What:** Mean-centered Walsh-Hadamard Transform for 3-bit cold KV. The WHT
rotates key channels so the mean offset (which dominates quantization error)
is removed, enabling sub-4-bit quantization without quality collapse.

**Why it matters:** ROCmInfer has rot4 (4-bit) and int8 KV quantization. WHT-3
gives ~1.33× more compression at comparable quality. For 1M-token contexts,
this is the difference between fitting in 12GB vs 16GB of host RAM.

**Prerequisites:** KV quantization infrastructure (✅ exists). Needs: streaming
WHT codec, per-group mean centering, Lloyd-Max 3-bit quantizer.

**Effort:** Medium-high. Kernel-level codec + modified KV store/attention path.

**Source:** HorizonKV v0.8.0 — "streaming mean-centered Fast Walsh-Hadamard +
Lloyd-Max 2/3/4-bit".

---

### 9. ExFlow — inter-layer expert prefetch

**What:** Predict which experts the *next layer* will route to, based on the
current layer's routing pattern, and prefetch them before the next layer's
MoE executes.

**Why it matters:** Different from FATE (item 4) — ExFlow uses learned
inter-layer routing correlations rather than adjacent-layer gate info. ~99%
hit rate reported. Complementary to n-gram (temporal) prefetch.

**Prerequisites:** N-gram prefetch (✅ exists), tiered weight cache (✅ exists).

**Effort:** Medium. Needs routing correlation collection + prefetch scheduling.

**Source:** `docs/research/LLM_COMPONENT_MAP_REVIEW.md`.

---

### 10. Pre-attention predictor for KV eviction

**What:** A lightweight (~0.1ms) predictor that estimates which KV blocks a
query will attend to, and evicts/prefetches accordingly. 93-98% accuracy
reported.

**Why it matters:** For long contexts with KV_HOST, the attention reads ALL
history chunks sequentially. A predictor could skip chunks the query won't
attend to, reducing H2D transfers by 50-90%.

**Prerequisites:** KV_HOST (✅ exists), async prefetch (✅ exists). Needs:
predictor model (small MLP or attention-score approximation).

**Effort:** Medium-high.

**Paper:** arXiv:2511.10676 — "Medium-high effort" in
`docs/research/ARXIV_ML_TECHS_EVALUATION.md`.

---

## Tier 3 — Medium value, specialized

### 11. Graph-level kernel fusion (QKV+O, gate+up+down)

**What:** Fuse the QKV projection + attention output projection into fewer
kernel launches. Similarly fuse gate+up+down FFN into fewer launches.

**Why it matters:** Reduces kernel launch overhead. The trellis path already
fused gate_up+SiLU+down+scatter (PR #3); the dense path could benefit similarly.

**Prerequisites:** Existing attention/FFN kernels.

**Effort:** High. Kernel-level fusion with occupancy tradeoffs.

**Source:** `TODO.md` — "Graph-level batching: fuse more ops".

---

### 12. Better-tiled GEMM with higher occupancy

**What:** A dense GEMM kernel that reads weights once with high occupancy
(>200 GB/s). The current dispatch matrix shows Q8_0 prefill at 379.5 GB/s but
decode at lower rates.

**Why it matters:** Decode is memory-bound (weight streaming). A better-tiled
GEMM that achieves >200 GB/s on decode would directly improve tok/s.

**Prerequisites:** Existing MMQ dispatch infrastructure.

**Effort:** High. ISA-level kernel optimization, may need RDNA2-specific
register/LDS tuning.

**Source:** `TODO.md` — "Better-tiled GEMM".

---

### 13. D²MoE — learned TOPK reduction

**What:** Learn which experts can be safely dropped per-token, reducing the
effective top-K without quality loss.

**Why it matters:** Elbow routing (PR #1) does this heuristically (Kneedle
criterion). D²MoE would learn the reduction from routing statistics, potentially
achieving better quality/speed tradeoff.

**Prerequisites:** Elbow routing (✅ exists), adaptive MIP (✅ exists for
storing learned stats).

**Effort:** Medium.

**Source:** `docs/research/LLM_COMPONENT_MAP_REVIEW.md`.

---

### 14. Cross-model KV transfer

**What:** Transfer KV cache between model sizes (e.g., Qwen3 14B → 32B) to
avoid recomputing prefill when switching models.

**Why it matters:** Niche — only useful if serving multiple model sizes and
switching between them for the same conversation.

**Prerequisites:** KV_HOST (✅ exists).

**Effort:** Medium.

**Paper:** arXiv:2608.03893 — "Reference only".

---

### 15. GDS / Linux KFD backend

**What:** A Linux backend that enables GPU Dispatch System (GDS) for
device-side global synchronization, currently disabled on Windows/WDDM.

**Why it matters:** GDS would enable global barrier-based MoE dispatch without
host round-trips. The SCMU diagnostic (`tests/ops/test_rdna2_wgp_local_scmu.hip`)
is ready to validate any GDS-based approach.

**Prerequisites:** Linux + KFD (not Windows/WDDM). The SCMU diagnostic exists.

**Effort:** High. New platform backend.

**Source:** `docs/ARCHITECTURE.md` — "GDS remains disabled on the Windows/WDDM
path. A KFD/Linux GDS implementation would be a separate platform backend."

---

## Explicitly rejected (do not re-propose)

| Item | Reason |
|---|---|
| BlockBPE (2507.11941) | Drops regex pre-tokenization → not bit-exact → breaks prefix-cache hashing. Parallel to "keep quants" constraint. |
| PS5LM-Plus | Console appliance wrapping llama.cpp — nothing to port. |
| llama.cpp plain LRU | Rejected on measurement (LFU performs better for expert locality). |

---

## Summary table

| # | Item | Tier | Effort | Prerequisite |
|---|---|---|---|---|
| 1 | Continuous batching / multi-slot serving | 1 | Medium | Paged KV ✅ |
| 2 | Fused mega-kernel MoE | 1 | High | Trellis fusion ✅ |
| 3 | DeferKV | 1 | Low | KV_HOST ✅ |
| 4 | FATE adjacent-layer prefetch | 1 | Low-Med | N-gram prefetch ✅ |
| 5 | SAKI score-aware KV compression | 1 | Medium | Calibration infra |
| 6 | NVMe KV offload tier | 2 | High | Async prefetch ✅ |
| 7 | Moment residuals for eviction | 2 | Medium | NVMe tier (#6) |
| 8 | WHT-3 sub-4-bit KV quant | 2 | Med-High | KV quant ✅ |
| 9 | ExFlow inter-layer prefetch | 2 | Medium | Tiered cache ✅ |
| 10 | Pre-attention predictor | 2 | Med-High | KV_HOST ✅ |
| 11 | Graph-level kernel fusion | 3 | High | Existing kernels |
| 12 | Better-tiled GEMM | 3 | High | MMQ dispatch ✅ |
| 13 | D²MoE learned TOPK | 3 | Medium | Elbow routing ✅ |
| 14 | Cross-model KV transfer | 3 | Medium | KV_HOST ✅ |
| 15 | GDS / Linux KFD backend | 3 | High | Linux platform |
