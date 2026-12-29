# Research References & Methodologies

This document catalogues every paper, project, and diagnostic methodology
referenced during ROCmInfer's optimization work, what was taken from each,
and what remains open. It is the single index for the research under
`docs/research/`.

---

## Diagnostic Methodologies

User-attached diagnostic frameworks were used as **reference methodologies**
(not literal execution modes) to structure analysis:

| Framework | Role | Applied In |
|---|---|---|
| **sherlock-it** | Baseline → Decompose → Instrument → Investigate. Used to trace critical paths and find the real bottleneck vs the apparent one. | GPU tokenization analysis, HorizonKV KV-prefetch analysis |
| **goli-mat-de** | Matrix decomposition of the inference pipeline into discrete, independently measurable stages. | V3 reimagined architecture (13-item audit) |
| **ponytail-diag** | Diagnostic flow that pulls apart a tight inner loop to find serial dependencies and pipeline stalls. | Trellis decode pipeline reduction (6→4 launches) |
| **demoscene** | Extreme optimization mindset — count every cycle, fuse every kernel, eliminate every allocation. | decode_single() streaming path, fused SiLU, fused scatter |

---

## Papers Evaluated and Implemented

### MoE Streaming & Expert Residency

| Paper | arXiv/Source | What we took | Status |
|---|---|---|---|
| **FreeToken** | 2608.16157 | Bandwidth-adaptive CPU/GPU split via `q* = round(m × B_Host / (B_PCIe + B_Host))`; async overlap so CPU MoE runs concurrently with GPU | ✅ PR #1 (`ROCMINFER_RDNA2_FREE_TOKEN=1`) |
| **N-gram expert prefetch** | 2612.13265 | ~90% next-token routing predictability → record active experts, prefetch into host tier on next step after GPU commands queued | ✅ PR #1 (`ROCMINFER_RDNA2_MOE_PREFETCH=1`) |
| **llama.cpp GPU expert cache** | #29887, #30112, #29949 | Device-side LRU decision + in-graph expert fill; stable slot addresses for dispatch | ✅ Tiered weight cache (`src/moe/tiered_weight_cache`) |
| **SSD-LLaMA** | 2609.18110 | Aligned per-(layer,expert) records, manifest, checksums for cold tier | ✅ Expert storage layout |
| **ExFlow** | (LLM_COMPONENT_MAP) | Inter-layer expert prefetch — adjacent layer's routing informs next prefetch | 📋 Future (fuse with n-gram prefetch) |
| **MonoMoE** | (LLM_COMPONENT_MAP) | Fused mega-kernel — single kernel for entire MoE layer | 📋 Future (fuse situ_mul/scatter into trellis) |
| **PowerInfer** | (LLM_COMPONENT_MAP) | CPU-GPU split when VRAM insufficient (hot/cold expert bifurcation) | ✅ FreeToken supersedes |
| **D²MoE** | (LLM_COMPONENT_MAP) | Learned TOPK reduction | 📋 Future |
| **Mira HOT+STAGE** | 2609.38090 | Two-tier expert cache + rebalance; per-layer hot-set auto-protection | ✅ PR #2 (`ROCMINFER_RDNA2_HOT_SET=K`) |

### Inner Loop & Recurrence

| Paper | arXiv/Source | What we took | Status |
|---|---|---|---|
| **Inner Loop** | 2602.14759 | Training-free re-application of selected block range (middle ~40-60% of depth) R times with regularized interpolation. Works on frozen models. | ✅ PR #2 (`ROCMINFER_RDNA2_INNER_LOOP=3`) |
| **ELR (Efficient Layer Recurrence)** | 2610.12582 | Evaluated — Inner Loop chosen instead | 📄 Reference only |
| **Sparse Layers** | 2605.09165 | Evaluated — complementary to Inner Loop | 📄 Reference only |
| **UpLoop** | 2610.25004 | Evaluated — loop direction variant | 📄 Reference only |

### Routing

| Paper | arXiv/Source | What we took | Status |
|---|---|---|---|
| **Elbow-Based MoE Routing** | 2608.04401 | Per-token dynamic top-K via Kneedle criterion on sorted router weights | ✅ PR #1 (`ROCMINFER_RDNA2_ELBOW_ROUTING=1`) |
| **AcceptMoE** | 2608.02989 | Commitment-weighted verifier expert sets | 📄 Reference only |

### KV Cache

| Paper/Project | arXiv/Source | What we took | Status |
|---|---|---|---|
| **HorizonKV** | [ashhart/HKV](https://github.com/ashhart/HKV) | 1-step-ahead double-buffered async KV prefetch: dedicated copy stream + double-buffered stage so H2D copy[N+1] overlaps attention compute[N] | ✅ PR #5 (`RotHostKv` + `Bf16HostKv`) |
| **PagedAttention** | 2309.06180 (Kwon et al., SOSP'23) | Block-level KV with sharing, refcounts, copy-on-write | 📋 Build later |
| **DeferKV** | 2610.06286 | Delay eviction until first decode query — training-free | 📋 Free/low-cost win |
| **FATE prefetch** | 2502.12224 | Adjacent-layer gate info for prefetch, ~99% hit | 📋 Free/low-cost win |
| **KVFetch** | 2610.08811 | Positional recall for cold tier, complements eviction | 📋 Medium effort |
| **SAKI** | 2608.03228 | Score-aware low-rank key indexing — asymmetric QK factorization | 📋 Design ready |
| **LowRAM** | (PAPER-EVALUATION) | Value amortisation KV compression | 📋 Build later |
| **QEvict** | 2608.05326 | Three-tier recoverable KV eviction | 📄 Reference only |
| **RestoreKV** | 2608.01247 | LoRA-adapted restore cache under eviction | 📄 Reference only |
| **HorizonKV moment residuals** | HKV v0.8.0 | Zero-drop first-order moment summaries for evicted blocks | ❌ Not needed (ROCmInfer keeps full KV in host RAM, no eviction) |
| **HorizonKV NVMe tier** | HKV v0.8.1 | `.blk`/`.mbox` NVMe paging for 1M-token contexts | 📋 Future (async prefetch is the foundation) |
| **HorizonKV WHT-3 KV quant** | HKV v0.8.0 | Mean-centered Walsh-Hadamard 3-bit cold KV | 📋 Lower priority (have rot4/int8/KIVI) |

### Tokenization

| Paper | arXiv/Source | What we took | Status |
|---|---|---|---|
| **SieveTok** | 2612.28884 | ">90% of regex-split pieces are single vocab tokens" → whole-token lookup before BPE merge loop, verified bit-exact against the merge loop (per-id verdict cache; see `src/text/tokenizer.cpp`) | ✅ Implemented (`whole_token_fast_path_`); the unwired GPU lookup kernel was removed (dead code) |
| **BlockBPE** | 2507.11941 | ❌ **Rejected**: drops regex pre-tokenization → not bit-exact → breaks prefix-cache hashing | ❌ Refuse |
| **vLLM async tokenize/detokenize** | vLLM #8295 | ROCmInfer already does this (tokenize before prefill, detokenize after decode) | ✅ Already existed |

### Attention & Decode

| Paper | arXiv/Source | What we took | Status |
|---|---|---|---|
| **Online softmax streaming attention** | (existing) | Per-warp online-softmax merge across staged KV chunks | ✅ Already existed |
| **Flash decode (split-K)** | HKV / FlashAttention | Split-K attention combine kernel for long-context decode | ✅ Already existed |
| **GQA/MHA/MLA attention** | (per-family) | Per-family attention implementations including MLA (DeepSeek) | ✅ Per-family |

### Speculative Decoding

| Method | Source | Status |
|---|---|---|
| **DSpark (multi-tap draft)** | Internal | ✅ Implemented |
| **DFlash** | Internal | ✅ Implemented |
| **MTP (multi-token prediction)** | Internal | ✅ Implemented |
| **Lookup speculation** | Internal | ✅ Implemented |
| **Bole tree speculation** | 2608.01651 | 📄 Reference only |
| **Approximate speculative decoding** | 2608.03447 | 📄 Reference only |

### Sampling

| Feature | Status |
|---|---|
| Greedy | ✅ |
| Temperature / top_k / top_p / min_p | ✅ |
| Seeded RNG | ✅ |

### V3 Reimagined Architecture (13 items)

All 13 items from the V3 reimagined architecture document, implemented in PR #3:

| § | Item | Status |
|---|---|---|
| §1.1 | Device param block (`DecodeParams`, 32-byte consolidated) | ✅ `src/core/decode_params.h` |
| §3 | Native K-quant (no F16 expansion) | ✅ Already existed |
| §3 | Fused SiLU into gate_up matmul | ✅ `trellis_mul_mat_id_tb_fused_silu_kernel` |
| §3 | Fused scatter into down matmul | ✅ `atomicAdd` in down kernel |
| §3 | Offline lossless retiling | ✅ `tools/retile.cpp` |
| §4 | Attention online softmax merge | ✅ Already existed |
| §4/§9 | HIP graph capture | ✅ `capture_decode_graph()` (`ROCMINFER_RDNA2_GRAPH_CAPTURE=1`) |
| §5 | GDN recurrent state | ✅ Already existed |
| §6 | Prefix cache state bundle | ✅ Already existed |
| §7 | Expert bounded work | ✅ Already existed |
| §10 | Correctness validation | ✅ `tests/ops/test_trellis_decode.cpp` |
| §10.1 | FP16 gate | ✅ Already existed |
| §11 | Trace instrumentation | ✅ `trace_begin_kernel`/`trace_end_kernel` |

### Trellis Decode (Neutrino-2)

| Component | Status |
|---|---|
| `trellis_rotate_quant_f32` — rotate + quantize to int8 | ✅ `src/ops/ggml_ops.hip` |
| `trellis_mul_mat_id_tb` — fused tile decode + int8 DP4A matmul | ✅ |
| `trellis_mul_mat_id_tb_fused_silu_kernel` — gate+up+SiLU in one kernel | ✅ |
| Fused scatter (atomicAdd into down matmul) | ✅ |
| CPU fallback (`trellis_moe_matmul_host`, AVX2 dot_stored_row) | ✅ `src/ops/ggml_host.h` |
| TQ1_0/TQ2_0 trellis quant dequant | ✅ |
| Offline retiling tool (`rocminfer_retile`) | ✅ `tools/retile.cpp` |

**Critical constraint**: Trellis decode is fused with matmul — the GPU kernel
decodes tiles on-the-fly during int8 DP4A, never dequanting to F32 first.
The CPU path decodes tiles inline during the float dot product.

### Adaptive Self-Improving Inference Engine (11 subsystems)

All 11 subsystems from the adaptive architecture, wired in PR #2:

| Subsystem | Role | Status |
|---|---|---|
| CapabilityManifest | Declares what the engine can do | ✅ |
| Observer | Execution trace/metrics collection | ✅ |
| MIP (Model Intelligence Profile) | Persistent JSON sidecar of per-model stats | ✅ |
| AIRS | Automated Intelligence, Research & Self-Correction (error reporting) | ✅ |
| URIM | Unified Resource Intelligence Manager (VRAM/host/disk telemetry) | ✅ |
| MERM | Model Execution Reward Mechanism (routing stats) | ✅ |
| KIAE | Kernel Intelligence and Autotuning Engine (dispatch observability) | ✅ |
| IVAC | Independent Verification and Audit Component (device-vs-host MoE check) | ✅ |
| ARLS | Adaptive Reward and Learning System | ✅ |
| EventBus | InferenceStarted/Completed event publishing | ✅ |
| AsyncWorker | Background telemetry sync | ✅ |

---

## External Projects Referenced

| Project | URL | What we took |
|---|---|---|
| **veltra-public** | (CPU optimizations) | Borrowed CPU-side optimization techniques (compiler hints, memory layout) |
| **HorizonKV** | [github.com/ashhart/HKV](https://github.com/ashhart/HKV) | Async KV prefetch pattern (see KV Cache section above) |
| **HorizonKV Lab** | [github.com/47thtechcorner/RayCodes_HorizonKV](https://github.com/47thtechcorner/RayCodes_HorizonKV) | Reproducible lab methodology for NVMe KV-cache benchmarking |
| **llama.cpp** | (upstream) | GPU expert cache design (#29887/#30112/#29949); GGUF format |
| **vLLM** | (upstream) | Async tokenize/detokenize pattern (#8295) |
| **PS5LM-Plus** | [github.com/abhi245y/PS5LM-Plus](https://github.com/abhi245y/PS5LM-Plus) | ❌ Nothing to port — console appliance, not an engine |
| **arxiv-ML-Techs** | [github.com/Maxritz/arxiv-ML-Techs](https://github.com/Maxritz/arxiv-ML-Techs) | Paper batch evaluation source (see `docs/research/ARXIV_ML_TECHS_EVALUATION.md`) |

---

## Analysis Documents

| Document | Topic |
|---|---|
| `docs/research/GPU_TOKENIZATION_ANALYSIS.md` | SieveTok/BlockBPE analysis → whole-token fast path + GPU vocab kernel |
| `docs/research/HORIZONKV_KV_PREFETCH_ANALYSIS.md` | HorizonKV analysis → double-buffered async KV prefetch |
| `docs/research/INNER_LOOP_EVALUATION.md` | Inner Loop / ELR / Sparse Layers / UpLoop evaluation |
| `docs/research/ADAPTIVE_ENGINE_EVALUATION.md` | 11-subsystem adaptive engine design |
| `docs/research/CPU_BACKEND_DESIGN.md` | CPU fallback backend (keep quants, AVX2 dot product) |
| `docs/research/MODEL_FAMILY_QUANT_AUDIT.md` | Per-family quant format support audit |
| `docs/research/NEUTRINO2_SUPPORT.md` | Neutrino-2 (inkling2) trellis model support |
| `docs/research/LLM_COMPONENT_MAP.md` | 702-paper component survey across 16 LLM components |
| `docs/research/LLM_COMPONENT_MAP_REVIEW.md` | Review of the component map |
| `docs/research/PAPER-EVALUATION-2026-11.md` | 8-paper evaluation (PagedAttention, Flide, Edge0, etc.) |
| `docs/research/RESEARCH-REFERENCES.md` | Historical research and measurement notes |
| `docs/research/INFERENCE_LOOP_FULL_SURVEY.md` | Full inference loop survey |
| `docs/research/INFERENCE_LOOP_SURVEY.md` | Inference loop survey summary |
| `docs/research/RocmInfer_Max_Deep_Review.md` | Independent deep review (correctness defects fixed) |
| `docs/RDNA2_OPTIMIZATION_WORKLOG.md` | §43–44: full per-kernel trace tables and measurements |
| `docs/RDNA2_ISA_OPPORTUNITIES.md` | RDNA2 ISA-level optimization opportunities |
| `docs/MOE_STREAMING_REDESIGN.md` | §8: shared MoE tier redesign |
| `docs/ARCHITECTURE.md` | Layer boundaries and ownership |
