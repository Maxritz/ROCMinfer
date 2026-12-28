# arxiv-ML-Techs Paper Evaluation

Deep-dive of papers from the [Maxritz/arxiv-ML-Techs](https://github.com/Maxritz/arxiv-ML-Techs)
repo (Aug 2026 cs.LG batch + implementation recommendations). Evaluated for
RocmInfer (RX 6700 XT, gfx1031, frozen models, HIP/C++, 12 GB VRAM).

## Implemented from this batch

| Paper | arXiv | Feature | Status |
|---|---|---|---|
| Elbow-Based MoE Routing | 2608.04401 | Per-token dynamic top-k | ✅ Coded |
| Temperature sampling | — | temperature/top_k/top_p/seed | ✅ Coded |

## High-priority papers (deep-dived, design ready)

### Elbow-Based MoE Routing (arXiv:2608.04401) — IMPLEMENTED

**Problem:** Fixed top-K routing wastes compute on easy tokens that need fewer
experts, and under-routes hard tokens that need more.

**Method:** Sort router probabilities descending, find the "elbow" (Kneedle
criterion: max deviation from the diagonal after normalization). Keep only
experts before the elbow, capped at K. Training-free, no hyperparameter tuning.

**Signal-noise interpretation:** High-confidence experts form the "head" (signal),
low-confidence ones form the flat "tail" (noise). The elbow separates them.

**Results:** 5.3% average latency reduction, accuracy maintained across 6 benchmarks.

**RocmInfer implementation:** Host-side post-filter on route weights. After the
device router selects top-K, for each token find the elbow in the sorted weights
and zero weights beyond it. The zeroed routes contribute nothing to the scatter-add
output. `ROCMINFER_RDNA2_ELBOW_ROUTING=1` to enable, `ROCMINFER_RDNA2_ELBOW_DEBUG=1`
for per-layer stats. Full compute savings (skipping zero-weight expert matmuls
entirely) requires a kernel-level change to the grouped MoE dispatch — documented
as future work.

### SAKI — Score-Aware Low-Rank Key Indexing (arXiv:2608.03228)

**Problem:** Low-rank KV compression preserves key variance (PCA) or model weights
— neither is what attention actually uses (scores = q^T k).

**Method:** Derive the expected attention-score distortion from key-side rank-r
compression: `L(P) = ||Σ_q^{1/2} A (I-P) Σ_k^{1/2}||_F^2` where A = W_Q^T W_K,
Σ_q/Σ_k are query/key covariance. The rank-r optimum is an asymmetric
factorization from SVD of the whitened query-key operator. Training-free,
computable from two calibration covariances per head.

**Results:** Beats key-PCA at every rank on every model (13-30% of remaining
recall error removed at r=32). Gains concentrated in deep layers. Predicted
score-MSE matches measurement at Pearson r=0.997.

**RocmInfer status:** Design ready. This is the advanced version of LowRAM's
key compression. Implementation needs:
1. Calibration pass: collect Σ_q, Σ_k per head during prefill
2. Compute A = W_Q^T W_K from the model weights
3. SVD of Σ_q^{-1/2} A Σ_k^{-1/2} → rank-r projection
4. Apply projection to keys at store time, reconstruct at attention time
Future priority — complements LowRAM value amortisation.

## Implementation recommendation summary (from IMPLEMENTATION_RECOMMENDATION.md)

The repo recommends ggml/llama.cpp as the substrate (which RocmInfer already
uses via its GGUF loading + HIP kernels). Key ranked items:

### Free/low-cost wins (policy/runtime, no model change)
1. **DeferKV (2610.06286)** — delay eviction until first decode query. Training-free.
2. **FATE-style prefetch (2502.12224)** — adjacent-layer gate info for prefetch. ~99% hit.
3. **Expert-tiering prototype** — GPU hot cache + RAM/SSD + async reads. Already in RocmInfer (tiered_weight_cache).

### Medium-effort wins
4. **KVFetch cold tier (2610.08811)** — positional recall, complements eviction.
5. **Paged KV + prefix cache + chunked prefill** — borrow from vLLM/SGLang designs.
6. **Cascade SLO + TempoKV + py-kvcache** — async I/O staging. (Single-user: may not pay back.)

### Medium-high effort
7. **Pre-attention predictor (2511.10676)** — ~0.1ms predictor, 93-98% acc.
8. **Mira HOT+STAGE (2609.38090)** — two-tier cache + rebalance. Already partially wired.
9. **SeqMoE forecast eviction (2609.12978)** — 96.97% hit at 45% residency. High effort.

### High-effort/specialized
10. **Aggressive KV compression** — TaSQ 1-bit, Dual-QK, AnchorKV 20×. Pick ONE.
11. **Speculative decoding** — RocmInfer already has DSpark/DFlash/MTP/lookup.

## Other notable papers from the batch

| Paper | arXiv | Relevance |
|---|---|---|
| KV VQ with attention-preserving transforms | 2608.04074 | 2-bit KV via VQ, raises decode throughput |
| QEvict recoverable eviction | 2608.05326 | Three-tier recoverable KV eviction |
| RestoreKV | 2608.01247 | LoRA-adapted restore cache under eviction |
| Cross-Model KV Transfer | 2608.03893 | Transfer KV between model sizes (Qwen3 14B→32B) |
| Bole tree speculation | 2608.01651 | Tree speculation for hybrid attention |
| LiveMem | 2608.02515 | State continuity under context turnover |
| DART decoded attention | 2608.02032 | Attention over recurrent states (Mamba-2) |
| AcceptMoE | 2608.02989 | Commitment-weighted verifier expert sets |
| Approximate Speculative Decoding | 2608.03447 | Budgeted longest-prefix selection (training-free) |
| Expert reduction determinism | 2607.28097 | Equivalent reductions produce different outputs — hazard |

## Neutrino-2 support (separate task)

Neutrino-2 uses the `inkling2_loop` architecture, which RocmInfer already supports
natively (24 layers, loop 6-17×3, 128 experts/8 active). The dense GGUF loads
today. The draft head uses the existing DSpark multi-tap mechanism. Full details
in `docs/research/NEUTRINO2_SUPPORT.md`.
