# MoE Expert Tier Research for ROCmInfer on RDNA2 (RX 6700 XT 12 GB / 48 GB RAM / Windows 11)

Status: research and design note. No source code was changed and no GPU tests were run for
this document. All numbers marked **measured** come from the cited papers, Basalt documents,
the existing NInfer trace documents, or the GGUF headers inspected on this machine; numbers
marked **estimate** are derived from those bytes with explicitly stated bandwidth assumptions.

Target machine: Radeon RX 6700 XT (`gfx1031`, 12 GB GDDR6, 192-bit, 384 GB/s theoretical,
96 MB Infinity Cache, PCIe 4.0 x16), Ryzen 5 5600X (6C/12T, Zen 3, AVX2 only, no AVX-512),
48 GB DDR4 dual-channel (51.2 GB/s theoretical), NVMe SSD on CPU PCIe 4.0 x4, Windows 11
WDDM. Existing engine state: `src/rdna2/` generic streaming runtime (`WeightCache` in
`src/rdna2/runtime/gguf_runtime.cpp`, `MappedFile`/`MappedFiles` in
`src/rdna2/artifact/mapped_file.cpp`).

Units: `MiB = 2^20 B`, `GiB = 2^30 B`, `MB = 10^6 B` where it matters; byte counts are exact
where they come from GGUF tensor headers.

---

## 1. Annotated findings from web/arXiv, Basalt, and local model files

Each entry: citation, measured result, and applicability/limits for our 12 GB VRAM / 48 GB
RAM / Windows WDDM / RDNA2 target. Papers that were already listed in
`docs/rdna2/ARXIV_RDNA2_OPTIMIZATION_PLAN.md` are summarized here with the numbers that
matter for the expert tier, not repeated wholesale.

### 1.1 Expert caching, replacement, and routing behavior

- **SpecMD: A Comprehensive Study On Speculative Expert Prefetching** -
  [arXiv:2602.03921](https://arxiv.org/abs/2602.03921), ICML 2026 (Apple).
  **Measured (A100 80 GB, software-limited 1/5/25% cache, OLMoE/Mixtral/Qwen1.5-MoE/Phi-3.5-MoE):**
  expert access violates LRU/LFU temporal-locality assumptions; standard LRU and score-based
  policies evict future-layer experts ("collision misses"). At 5% cache, Least-Stale (two
  queues: stale experts from previous forward passes evicted first, FIFO by layer position;
  current-pass experts protected) reduces collision misses to 1.6–1.9% vs LRU 4.5–12.6% and
  score-based 42.6–60.9% (up to 85x fewer collision misses; 2.6–8.6x vs LRU). 88% hit rate at
  5% / 0.6 GB cache on OLMoE; 34.7% TTFT reduction on OLMoE; as a drop-in eviction replacement
  in other systems 10.7–34.7% TTFT improvement on OLMoE, 10–44% across models (one negative:
  −4.3% for Phi-3.5-MoE under Zhu et al. prefetch). Top-k prefetch precision 1.0 still gave
  less benefit than adaptive score-percentile prefetch for most models; Mixtral's large
  experts (≈336 MB) preferred simpler top-k.
  **Applicability:** strong evidence for (a) deterministic LFU-style frequency retention +
  admission hysteresis, (b) Least-Stale ordering as a replayable policy candidate. With
  per-layer VRAM quotas, cross-layer collision misses mostly disappear, so Least-Stale is
  mainly relevant for shared/global windows (prefill window, cross-layer pool) and batched
  passes. **Limits:** CUDA/A100, int8/int4 experts, software cache caps, no IQ1/IQ2 GGUF, no
  Windows/WDDM or SSD path; prefetch and routing tricks not part of our exact-routing contract.

- **FlashMoE: Reducing SSD I/O Bottlenecks via ML-Based Cache Replacement for MoE Inference
  on Edge Devices** - [arXiv:2601.17063](https://arxiv.org/abs/2601.17063).
  **Measured (RTX 5070 Ti 16 GB, Ryzen 5 9600X, NVMe 7.4 GB/s, OLMoE-1B-7B and
  Qwen3-30B-A3B, ~1 GB DRAM deliberately):** Belady oracle 86% hit vs LRU 73%; LRU evicted
  experts were re-fetched within 5 steps 34.2% of the time vs 0.1% for Belady; LRU made the
  better eviction choice than LFU only ~56% of the time. A tiny per-layer FFN (~113 KB) taking
  normalized recency/frequency approximates Belady: +21% hit rate vs LRU and +51% vs LFU
  (OLMoE), +28% vs ARC; −22% I/O vs LRU; decode throughput +22% OLMoE, +7% Qwen3. One
  SSD expert load ≈3 ms; FFN ≈158 µs; cache policy ≈0.1 ms overlapped. Up to 2.6x speedup vs
  existing systems in its setting; a careful review notes FlashMoE's Qwen3 panel at 12 cached
  experts plotted below LRU/LeCaR, so claims are cache-size dependent.
  **Applicability:** shows recency-only and frequency-only both lose; a deterministic hybrid
  (decayed LFU + recency tie-break + admission margin) is the right default before learned
  policies. **Limits:** learned policy needs per-model training (512 TriviaQA samples) and
  overfits out-of-distribution (CECAR measured FlashMoE's policy at 44.84% hit vs LRU 65.50%
  on HumanEval cache-24); don't ship as default.

- **CECAR: Cache & Expert Co-Aware Routing Accelerates On-Device Inference of MoE LLMs** -
  [arXiv:2611.20119](https://arxiv.org/abs/2611.20119), NeurIPS 2026.
  **Measured (RTX 5070 Ti 16 GB, ~1 GB DRAM, experts from PCIe 5 SSD, Qwen3-30B-A3B, 24
  experts/layer, 128 experts/layer):** Belady-optimal cache alone with 24/128 experts hit
  only 84.2%; LRU baseline 2.8 tok/s (68.3% hit, 2.62 ms per expert miss); CECAR (ML reuse
  scorer + routing bonus + cache-conditioned pruning) 12.5 tok/s, 96.6% hit; average routing
  top-k 7.13 vs 8; mean accuracy change −0.5 points over 12 model/benchmark pairs (HumanEval
  67.9 vs 67.7 on Qwen3). FlashMoE ML policy transferred worse than LRU out-of-distribution.
  **Applicability:** confirms the fundamental capacity law: when cache capacity is small,
  cache policy alone hits a Belady ceiling; disk traffic dominates decode; routing
  modification is what breaks the ceiling. **Reject** routing modification/pruning for our
  exact-routing default; use their per-miss cost (2.62 ms/expert) and cache-bound argument,
  and the insight that a lightweight recency+frequency scorer is cheap (5.27 ms/token scorer
  overhead in their runtime is NOT negligible on our CPU — keep policy O(1)/expert).

- **MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert
  Cache** - [arXiv:2401.14361](https://arxiv.org/abs/2401.14361), ICML 2025.
  **Measured (single A5000 24 GB, PCIe 4.0; DeepSeek-V2-Lite, Mixtral, Switch, NLLB, Arctic):**
  DeepSeek-V2-Lite TPOT 155 ms vs vLLM 485 ms, DeepSpeed 737 ms, Mixtral-Offloading 1250 ms,
  Ollama 2590 ms (3.1–16.7x; GPU idle 51 ms vs 254 ms for vLLM). Table 5 hit rates at small
  buffer slots: Switch 953 slots LRU 31%, model-tracing 39%, MoE-Infinity 52%, ideal 63%;
  Mixtral 39 slots LRU 2%, tracing 5%, MoE-Infinity 17%, ideal 21%. Request-level expert
  activation matrices + history-similarity prefetch + LFU-style cache; global frequency alone
  loses the current prompt's hot set; Mixtral is worst case (large experts, fewer of them).
  **Applicability:** profile/seed should be per-workload or adapted online, not only global;
  supports hot-set adaptation after prompts; GPU-idle table shows transfer latency dominates.
  **Limits:** GPU+DRAM offload, not SSD; trace collection/prediction adds state; A5000
  PCIe4.0 24 GB/s similar to our PCIe4.0 x16 but 24 GB VRAM vs our 12 GB.

- **In-depth Analysis on Caching and Pre-fetching in Mixture of Experts Offloading** -
  [arXiv:2511.05814](https://arxiv.org/abs/2511.05814).
  **Measured (A100/A6000/L40/RTX3090):** expert activation is uneven; LFU beat LRU on all four
  GPUs, notably 2.34 → 4.32 tok/s on A6000 (+84.6%), with only small precision/recall changes
  (LRU 29.1/58.2 vs LFU 29.9/59.8); long-lived popular experts are favored; speculative
  preloading introduced swap overhead on mispredictions. **Applicability:** decayed LFU (not
  pure permanent LFU — the paper warns "we cannot allow an expert to be unevictable just
  because it is popular") and caution against speculative preloading. **Limits:** single
  prompt, small traces; GPU only.

- **Fast Inference of Mixture-of-Experts Language Models with Offloading** -
  [arXiv:2312.17238](https://arxiv.org/abs/2312.17238).
  **Measured (Mixtral-8x7B, T4/RTX3060/3080 Mobile, 2-bit/3-bit HQQ):** RTX 3060 2-bit full
  algorithm 2.278 tok/s vs no pre-loading 2.051, without LRU+preload 1.547, naive offloading
  0.919; T4 3-bit 1.603 tok/s. Per-layer LRU cache k=2 (12 GB) / k=4 (16 GB); speculative
  next-layer gate prefetch adds a little; LRU hit rate ~40% at k=2, ~60%+ at k=4 (figure);
  prefetch recall ~80% one layer ahead. **Applicability:** historical baseline showing LRU is
  mediocre and prefetch gains are modest/model-specific; do not copy as default. **Limits:**
  old Mixtral geometry (2 large experts/top-2), HQQ not GGUF, GPU RAM only; public code lacks
  speculative prefetching per README.

- **Accelerating Offloading-Based MoE Inference by Interleaving Concurrent Requests
  (Bevy)** - [arXiv:2611.04794](https://arxiv.org/abs/2611.04794).
  **Measured (Apple M6 Mac mini and Jetson AGX Thor; Qwen3.6-35B-A3B, Gemma4-26B-A4B; chat and
  agentic coding):** prefetching can be harmful when an expert cache exists because
  prediction precision falls as cache hit rate rises; prefetchers fetched 1.4–1.5x as many
  experts per step as no-prefetch LFU and 51–64% of prefetched experts went unused. Bevy's
  runahead scheduling (ready requests advance to later layers to expose demand; no expert
  prediction) got 1.26–3.46x decode throughput vs llama.cpp and 1.01–1.55x vs the fastest
  prefetch baseline; GPU+link overlap 77% of step vs 36–40% for prefetch baselines; 4+
  concurrent requests 1.15–1.38x over prefetch; requires cache capacity to hold all active
  requests' experts to avoid deadlock (128 entries = 1.25% of experts for 16×8 on 35B).
  **Applicability:** single-request interactive decode should be demand-driven, no speculative
  expert prefetch default. For later multi-slot/concurrent serving (the product allows up to
  64 slots), runahead interleaving is a better lever than prediction. **Limits:** unified-memory
  Apple/Thor focus; discrete GPU less tested; requires concurrent requests to help.

- **HybriMoE: Hybrid CPU-GPU Scheduling and Cache Management for Efficient MoE Inference** -
  [arXiv:2504.05897](https://arxiv.org/abs/2504.05897), DAC 2025.
  **Measured (RTX A6000 + 10 cores of Xeon Gold 5220R; Qwen2-57B-A14B, DeepSeek-V2-Lite,
  Mixtral):** dynamic intra-layer CPU/GPU scheduling + impact-driven inter-layer prefetch +
  score-based caching; 1.33x prefill and 1.70x decode vs kTransformers. Ablation at 25% GPU
  cache on Qwen2: prefill latency 1.47 s baseline → 1.13 s all; decode 0.21 s → 0.11 s
  (scheduling 1.46x, prefetch alone 1.15x, caching 1.38x). They note greedy per-layer
  prefetching can contend with on-demand loads and hurt small batches. **Applicability:**
  dynamic per-layer row-aware CPU/GPU split and score-based cache are useful patterns; avoid
  blind next-layer prefetch. **Limits:** A6000 48 GB and 10 fast Xeon cores not comparable to
  6-core Zen3 + RX 6700 XT; kTransformers base.

- **Two-Stage Expert Offloading / ADEPT** - IEEE 2026 (search hit, not fully inspected;
  [IEEE 11397596](https://ieeexplore.ieee.org/document/11397596)): reports simulated 3.45x
  speedup over HF Accelerate and >83% hit rate with K=6 predictor, ~0.92 micro-precision.
  **Applicability:** another domain-aware prefetch/lookahead data point; not adopted.

### 1.2 SSD / disk / Windows streaming and tiered memory systems

- **Capacity-Law Serving of a 235B MoE on 32 GB Host Memory: Routing Traces and Union Demand
  on a Consumer SSD** - [arXiv:2612.15529](https://arxiv.org/abs/2612.15529) (v2 2026-12-14).
  **Measured (Windows 11 + WSL2, i9-12900, ~32 GB host, 22 GB WSL, NVMe ext4 VHDX, RTX 3070
  idle; Qwen3-235B-A22B Q4_K_M 132.4 GiB 3-way split; llama.cpp PR#25294 CPU-only):**
  fio 20 s same VHDX: mmap QD1 10 MiB 0.064 GB/s; pread QD1 16 MiB 1.377 GB/s; `O_DIRECT` QD1
  1.856 GB/s; `O_DIRECT` QD8 at 3.5/10/16 MiB 2.368/2.339/2.354 GB/s; buffered pread QD1 16 MiB
  peaked 4.22 GB/s but was partly page-cache served (guest 21 GiB RAM, 18.6 GB file). Greedy
  CPU decode 16 tokens: 8-slot page-cache 0.26 tok/s; 8-slot O_DIRECT 0.29 tok/s; 12-slot
  O_DIRECT 0.38 tok/s (peak RSS 16.70 GiB). Traces (94 layers×2048×top-8, 4 domains):
  mean unique experts in 4-token window U(4)=18.98 > 16 slots; lag-1 identical expert set only
  0.26%; 8-slot admission T=1.003; 12-slot per-layer-mean oracle T=1.54 for k=2 but min over
  94 layers T=1.001 (p(T≥2)=0.12%). v2 withdraws v1 prefetch claims (v1 oracle next-prefetch
  increased total loads; its LRU baseline was not set-level). 30B check: mmap 1.71 tok/s vs
  streaming config 3.41 tok/s (flags differed; not isolated I/O comparison).
  **Applicability:** directly relevant Windows evidence: (1) mmap demand paging on random
  expert slabs collapses bandwidth (~0.064 GB/s; page-fault serialization) — our current
  `MappedFile` fault path must not be the streaming mechanism; (2) explicit direct I/O with
  queue depth 8 reaches ~2.35 GB/s on a consumer NVMe (use as planning number until our drive
  measured); (3) speculative prefetch/lookahead is not a reliable win for fine-grained
  top-k MoE; (4) 4-bit 235B CPU-only ~0.3–0.4 tok/s with 12 slots shows why CPU/GPU split +
  larger RAM slot counts matter. **Limits:** CPU-only inference, 235B geometry, WSL2 ext4 VHDX
  not native NTFS; buffered numbers contaminated by page cache; trace is teacher-forced
  prefill, not self-generated decode; one prompt/seed.

- **SSD-LLaMA: SSD-Native Inference for Trillion-Parameter MoE at 1+ Token/s on a Consumer
  PC** - [arXiv:2609.18110](https://arxiv.org/abs/2609.18110), Sep 2026.
  **Measured (Intel Ultra5 230F, RTX 5090 32 GB, 16 GB host DRAM, 4 TB NVMe 9 GiB/s sequential,
  PCIe 5.0 x16; DeepSeek-V4-Flash 145.4 GiB quantized / 11.6 GiB active per token,
  Kimi-K2.7-Code >1T params, GLM-5.2; batch 1, MMLU/Alpaca):** offline lossless "expert pack"
  puts gate/up/down back-to-back in one aligned block per (layer, expert); one direct-I/O
  request can fetch a whole expert; bounded concurrent reads via `io_uring` into reusable
  pinned buffers; as each read finishes it H2D's without waiting for others; optional rANS
  lossless compression decoded on GPU; three-tier cache (VRAM↔RAM↔SSD) caches complete
  experts, prefers frequent + recent, LRU in RAM; CPU-GPU placement cost model. Reported:
  expert pack layout vs original layout 2.6x throughput on DeepSeek-V4-Flash and 4.1x on
  Kimi-K2.7-Code; complete-expert VRAM cache vs no cache 2.78x (partial caching gives higher
  nominal hit rate but more transfers); 77.7% of peak SSD sequential read (~7 GiB/s) vs best
  baseline 43.2% (3.89 GiB/s); prefill 1.52–4.19x, decode 2.10–15.58x over baselines
  (author-reported aggregate ranges; a secondary review notes Section 5.4 baseline-specific
  ranges differ — 1.90–3.61x prefill / 1.35–3.44x decode vs llama.cpp, 1.57–15.61x decode vs
  KTransformers — so treat multipliers as approximate); Kimi-K3 (2.8T) 1.217 prefill and
  0.465 decode tok/s with 32 GB VRAM/16 GB RAM; Kimi-K2.7-Code ~1.03 decode tok/s with 32 GB
  RAM. **Applicability:** strongest 2026 validation of: whole-expert cache units (not
  sub-expert tiles), pinned bounded buffer ring, concurrent direct reads, one-expert delivery;
  our GGUF cannot repack (as-stored contract) but we can emulate contiguous expert requests
  per projection and **coalesce consecutive expert IDs within each projection tensor** (experts
  are contiguous in GGUF tensors) and issue all 3 projection extents as one batch; this targets
  the same 2.6x layout penalty without a new file format. **Limits:** Linux `io_uring`,
  CUDA rANS, 16 GB RAM + 32 GB VRAM + 9 GiB/s SSD far above our I/O budget; compression and
  repacking not allowed for us by default (could be an offline optional derived pack, never
  required); no Windows numbers.

- **SGLang Expert Pack / SSD offload (LMSYS blog 2026-08-29)** -
  [lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack](https://www.lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack)
  and a secondary summary with an SGLang v1.0 results table
  ([nexforce.ai](https://nexforce.ai/en/blog/sglang-v1-ssd-experts-consumer-gpu)).
  **Reported (secondary table; RTX 5090, 16 GB host?:** DeepSeek-V4-Flash 155.10 GB weights /
  147.18 GB expert pack: prefill 2.532 vs 1.108 tok/s (2.28x) Alpaca, 4.141 vs 1.223 (3.39x)
  MMLU; decode 1.992 vs 0.288 (6.92x) Alpaca, 1.846 vs 0.282 (6.55x) MMLU; VRAM cache hit
  54.2%/46.4%. Expert Pack = contiguous layer/expert block + `O_DIRECT` + aligned pinned
  buffers + byte-budgeted LFU/LRU GPU cache. **Applicability:** directly comparable family
  (DeepSeek-V4-Flash); shows ~2 tok/s decode is what a 32 GB card-class machine achieves
  when experts stream from SSD with cache (their cache is larger than ours); we should expect
  our DS4 to need RAM+VRAM+CPU share to reach similar. **Limits:** software stack and quant
  details differ from our GGUF; secondary summary numbers should be verified against primary
  paper/blog.

- **PagedMoE: Cross-Precision Expert Caching for Token-Level Dynamic Precision in SSD-Resident
  MoE Inference** - [arXiv:2611.03173](https://arxiv.org/abs/2611.03173).
  **Measured (Ryzen 9 9950X, RTX 5090 32 GB, 64 GB DDR5-6400, 4 TB PCIe5 NVMe; routed experts
  SSD-resident/CPU-computed; Qwen3.5-397B-A17B):** with fixed 4-bit precision and a 24 GiB
  DRAM expert cache, 57.08% of requested expert bytes hit cache, yet 1.53 GiB/token must still
  be read from SSD; after async I/O-compute overlap, 87.16 ms/token of SSD stall remains
  (49.28% of decode latency), limiting throughput to 5.65 tok/s. Their progressive
  bitplane scheme reaches 8.89 tok/s at 2.5 avg bits (1.33x vs independent precision, 1.56x
  vs uniform 4-bit) with 24 GiB cache. **Applicability:** quantitative anchor for the
  bandwidth law: `disk_bytes_per_token / disk_GBps` is the floor; 24 GiB cache + 100+ GB/s
  CPU memory still leaves tens of ms of exposed SSD stall. **Limits:** requires a special
  progressive checkpoint; rejected under as-stored contract; PCIe5 SSD and 16-core Zen5 much
  faster than our machine.

- **APRO-MoE: Adaptive Precision Offloading for Efficient SSD-backed MoE Serving** -
  [arXiv:2612.16084](https://arxiv.org/abs/2612.16084).
  **Reported (Qwen3.5-122B-A10B, Qwen3.5-397B-A17B):** keeps an executable low-precision base
  of every expert in RAM/VRAM; SSD supplies only higher-precision refinement bytes chosen by
  accumulated gating weight; 10.0–20.9x prefill and 2.1–2.6x decode vs fastest evaluated SSD
  offloading baselines; 16 concurrent requests 19.75x/9.86x aggregate throughput; MMLU/HellaSwag
  within 0.3 points of uniform high precision. Notes prefill/concurrency load more experts
  than the cache; concurrent requests evict each other's experts and throughput can fall
  below single-request. **Applicability:** validates (a) keeping a non-evicting scratch /
  layer window so prefill bursts do not thrash decode slots, (b) concurrency cache pressure
  risk. **Reject** nested precision (changes numerics, needs alternate stored weights).

- **Edge0: The Other Half of the Memory Wall: Serving 35B MoEs from SSD with Trained Routing
  Prediction** - [arXiv:2609.18063](https://arxiv.org/abs/2609.18063).
  **Measured (single 24 GB machine, int4 35B ≈19.5 GB, 3 GiB peak active memory):** per-layer
  prerouter predicts next layer's routing one token ahead and the prediction IS the routing
  (no dropped experts), plus unmerged recovery LoRA; ≈20 tok/s, +80–84% decode over on-demand
  streaming, within a few points of FP16 teacher on five benchmarks. **Applicability:** shows
  how big the prize is if routing can be predicted/trained (expert reads overlap compute with
  no misprediction); rejects as engine default because it changes model outputs and requires
  a trained model release. Also confirms that without prediction, layer N+1 routing depends on
  layer N output and streaming stalls once per layer per token — exactly our sequential
  barrier; our overlap must therefore come from CPU share + I/O within a layer (+ multi-slot
  runahead if concurrency exists), not next-layer prefetch.

- **ZipMoE: Efficient On-Device MoE Serving via Lossless Compression and Cache-Affinity
  Scheduling** - [arXiv:2601.21198](https://arxiv.org/abs/2601.21198), ICML 2026.
  **Reported:** lossless compression + cache-affinity scheduling; 72.77% latency reduction,
  up to 6.76x throughput. **Applicability:** cache-affinity scheduling ideas only; lossless
  recompression requires repacking stored tensors and is outside our direct-GGUF-as-stored
  contract (and GPU decode of compressed blocks is extra compute on RDNA2).

- **LLM in a flash: Efficient Large Language Model Inference with Limited Memory** -
  [arXiv:2312.11514](https://arxiv.org/abs/2312.11514), ACL 2024 (Apple).
  **Measured (OPT-6.7B 16-bit, half weights in DRAM, Apple M1 Max/M2 Ultra SSD, RTX 4090):**
  reads of ≥32 KiB across multiple threads (32 in their setup) are needed for useful random
  flash throughput; small reads collapse; row-column bundling pairs up/down weights for one
  neuron into ~32 KiB chunks. Latency OPT-6.7B: naive CPU 3182 ms → full method 669 ms
  (I/O 2196 → 105 ms); GPU 2218 → 84 ms (I/O 30 ms); flash reads 13.4 GB → 0.2 GB/token
  (exploits activation sparsity, which is lossy/predictor-based and rejected for us). 4–5x CPU
  and 20–25x GPU vs naive loading. **Applicability:** our per-expert projection extents are
  0.59–3.41 MB (already >>32 KiB); minimum read granularity is satisfied by whole projections;
  coalesce consecutive experts in prefill into multi-MB reads; use multiple in-flight reads.
  **Reject** activation predictors/skipping (lossy).

- **FlexGen: High-Throughput Generative Inference of Large Language Models with a Single
  GPU** - [arXiv:2303.06865](https://arxiv.org/abs/2303.06865), ICML 2023.
  **Measured (T4 16 GB, 208 GB RAM, 1.5 TB SSD; OPT-6.7/30/175B, batch tuned large):**
  OPT-175B generation throughput 0.69 tok/s (FP16) and 1.12 tok/s (4-bit) with effective batch
  144–256; ablations: no policy search 0.27, no CPU compute 0.62, no overlap 0.59; 30B:
  7.32 full vs 4.03 without CPU compute / 5.86 without overlap. **Applicability:** placement
  and overlap matter, CPU compute is a real contributor; but this is throughput-oriented
  large-batch blocking schedule, orthogonal to our interactive batch-1 latency target.
  Their LP/offline policy-search framing supports building a small cost-model planner.
  **Limits:** 208 GB RAM, no expert sparsity (dense OPT), compression/skipping changes math.

- **DAOP: Data-Aware Offloading and Predictive Pre-Calculation for Efficient MoE Inference** -
  [arXiv:2501.10375](https://arxiv.org/abs/2501.10375).
  **Reported:** DAOP 4.52 tok/s Mixtral-8x7B and 8.21 tok/s Phi-3.5-MoE at [256,512],
  ~40.4% over Fiddler; up to 8.2x vs caching/prefetching baselines; scenario-aware CPU/GPU
  expert allocation and predictive CPU precomputation with graceful degradation.
  **Applicability:** per-layer CPU/GPU split and running CPU experts concurrently with GPU is
  the right principle; our CPU share runs on **actual** routed misses after the gate (no
  prediction error, exact), so we get the benefit without a predictor. **Limits:** DRAM-based,
  unclear Windows/low-core-CPU transfer; "graceful degradation" (dropping work) not allowed.

- **Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models** -
  [arXiv:2402.07033](https://arxiv.org/abs/2402.07033), ICLR 2025.
  **Measured (Mixtral-8x7B FP16 >90 GB; env1 Quadro RTX 6000 24 GB + Xeon Gold 6126 48 cores,
  PCIe3 x16; env2 RTX 6000 Ada 49 GB + Xeon Platinum 8480+ 112 cores, PCIe4 x16):** per-expert
  decision between transferring weights to GPU vs computing on CPU from input token count
  (CPU time linear in rows; GPU time dominated by transfer), popularity-based static expert
  placement, AVX512-BF16 CPU kernel; >3 tok/s on 24 GB; 1.26x single-batch vs llama.cpp,
  1.30x long prefill, 11.57x beam search; TTFT 1.13x, ITL 1.43x; popularity hot placement
  only lifted expected hit 21.9→25.2% (env1) and 48.8→53.0% (env2). **Applicability:** direct
  blueprint for per-expert CPU-vs-GPU selection based on `rows`, `cpu_us`, `bus_us`; hot
  placement alone is modest, dynamic per-row scheduling is the main win. **Limits:** AVX512-BF16
  not available on 5600X (use AVX2 Q4_K/Q5_K/Q6_K/Q8_0/IQ2/IQ1); 48–112 core Xeons make CPU
  side much faster than 6 cores; PyTorch prototype overhead.

- **KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models** -
  SOSP 2025, [DOI:10.1145/3731569.3764843](https://doi.org/10.1145/3731569.3764843).
  **Measured (dual Xeon Platinum 8452Y 36 cores each, 220 GB/s socket local / 125 GB/s cross,
  A100 40 GB and RTX 4080 16 GB; DeepSeek-V3 0324, DeepSeek-V2.5, Qwen2-57B-A14B):**
  AMX-specialized CPU expert kernels + asynchronous CPU-GPU scheduling: 4.62–19.74x prefill
  and 1.25–4.09x decode vs existing systems; Expert Deferral delays some routed expert
  outputs to layer k+2 to overlap CPU with next GPU attention: CPU/GPU util 74%/28% →
  100%/37%, +33% decode on DS-3, up to +45% scenarios (1.66–2.56x over llama.cpp), average
  accuracy drop ≤0.5% (table shows benchmark deltas of a few points; DS-3 (2+6) HumanEval
  83.0 same, MBPP 70.2 vs 71.2). **Applicability:** async scheduling, CPU kernels for
  RAM-resident experts, overlap of CPU routed experts with GPU shared/attention work (our
  GPU can do shared expert + dense projection while CPU computes host experts — no output
  change). **Reject Expert Deferral** (changes semantics/accuracy) and AMX assumptions.
  **Limits:** server CPUs with AMX, 220 GB/s bandwidth; our 6-core AVX2 is far weaker.

- **PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU** -
  [arXiv:2312.12456](https://arxiv.org/abs/2312.12456), SOSP 2024.
  **Measured (RTX 4090 24 GB and RTX 2080 Ti 11 GB; OPT/LLaMA/Falcon FP16 and INT4):**
  MLP neuron activation is power-law skewed (26–43% of neurons contribute 80% activation
  depending on ReLU/SwiGLU); hot neurons on GPU, cold on CPU with predictors and neuron-aware
  sparse operators; up to 11.69x vs llama.cpp on Falcon-40B FP16 (avg 7.23x), OPT-30B reaches
  82% of A100 speed; INT4 avg 2.89x, up to 4.28x; PC-Low avg 4.71x/5.01x; for batch <32
  computing cold neurons on CPU with AVX2 is faster than moving weights to GPU (their
  §3.2/Fig. 6). **Applicability:** confirms (a) computing host-resident experts on CPU with
  AVX2 can beat H2D for small batches, (b) activation locality is strong, (c) predictors and
  sparse skipping are optional and lossy for us. **Limits:** dense FFN neuron sparsity, not
  MoE routing; 4090 bandwidth 1 TB/s vs our 384 GB/s; no SSD/Windows.

- **Mixtral offloading / MoE-Infinity / Fiddler / KTransformers** are also summarized in
  ARXIV_RDNA2 plan §D. Additional related systems for context (not deeply evaluated here):
  HOBBIT [arXiv:2411.01433](https://arxiv.org/abs/2411.01433) (mixed-precision expert
  substitution, reject), AdapMoE [arXiv:2408.10284](https://arxiv.org/abs/2408.10284),
  ExpertFlow [arXiv:2410.17954](https://arxiv.org/abs/2410.17954), Specter
  [arXiv:2511.14102](https://arxiv.org/abs/2511.14102), FreeToken
  [arXiv:2608.16157](https://arxiv.org/abs/2608.16157), MoE-Gen
  [arXiv:2503.09716](https://arxiv.org/abs/2503.09716), static grouped MoE batching
  [arXiv:2501.16103](https://arxiv.org/abs/2501.16103), GC-MoE
  [arXiv:2611.04222](https://arxiv.org/abs/2611.04222), OD-MoE
  [arXiv:2512.03927](https://arxiv.org/abs/2512.03927), PACER
  [arXiv:2612.02987](https://arxiv.org/abs/2612.02987) (HBF hardware, not our memory),
  ExpertFetch [arXiv:2612.27039](https://arxiv.org/abs/2612.27039) (on-chip L2 caching unit,
  simulation), PreScope/LayerScope [arXiv:2509.23638](https://arxiv.org/abs/2509.23638)
  (predictive scheduling, claims +58.7%/37.6%/55.1% over HybriMoE and +71/59.6/97.4% over
  Fiddler), and SMOE [IPDPS 2026 PDF](https://zeyiwen.github.io/papers/ipdps26-smoe.pdf)
  (token-wise prefetch/scheduling on DeepSeek-V3/Qwen3; up to 20.9%/16.2% TPS over
  KTransformers). Treat unverified benchmark numbers as secondary.

### 1.3 CPU quantized GEMV / low-bit acceleration

- **T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge** -
  [arXiv:2407.00088](https://arxiv.org/abs/2407.00088), EuroSys 2025 (Microsoft).
  **Measured (Apple M2 Ultra, Snapdragon Surface, Jetson Orin, x86 AVX2/ARM NEON):** bitwise
  LUT-based mixed-precision GEMV/GEMM using `tbl`/`pshufb`; up to 4x throughput and 70% less
  energy vs llama.cpp for low-bit models (2-bit 7B ~30 tok/s on Surface; 4-bit 7B ~20 tok/s;
  linear speedup as bitwidth drops). **Applicability:** technique for our CPU AVX2 share
  kernels (LUT in registers, bit-serial sums), especially IQ1_M/IQ2_XXS/Q4_K families where
  dequant math is the bottleneck; **limits:** T-MAC requires its own offline weight layout;
  our as-stored GGUF blocks cannot be repacked, so implement block-native AVX2 kernels with
  LUT/shuffle inside block decode (llama.cpp-style) and measure; 6-core Zen3 is much weaker
  than the paper's platforms.

### 1.4 Speculation / drafter interaction evidence

- **Basalt DeepSeek-V4.1 DSpark notes** (`basalt/docs/models/deepseek41.md`, local):
  **Measured (RTX 5090 400 W + 180 W, 121 GiB RAM, UD-IQ1_M, `--pool-workers 8`, greedy 800
  tokens):** with 32 drafter experts per stage (2.41 GiB VRAM), `--spec 3`: code 82.6 tok/s
  (2.64 tokens/window) vs plain 62.2; conversation 78.1 (2.26) vs 64.7; prose 69.6 (1.96) vs
  65.2. With **all 128** drafter experts (7.47 GiB VRAM), code dropped to 56.4 tok/s despite
  slightly higher 2.69 tokens/window because the larger drafter left only 28–29 target experts
  per layer in VRAM/file (more target spilling). Long conversation 125–141K tokens: plain
  62.15 vs spec3 32 experts 63.15. A drafter block takes 1.4 ms on that GPU.
  **Applicability:** directly supports a **small fixed VRAM reservation for the drafter**
  (top-32 ranked experts) and confirms speculation's gain is highly workload-dependent, with
  bandwidth/spill interplay. On our 12 GB card, reserving drafter VRAM must trade against
  target expert slots and dense; enable spec only when measured acceptance × amortized target
  pass wins.

- **Speculative decoding evidence in ARXIV_RDNA2 plan §E** (SpecLA [2607.16673], Twig
  [2608.01651], REST [2311.08252], SSSD [2411.05894], Cacheback [2511.21699], Goose
  [2604.02047], "Performance or Illusion?" [2601.11580]): verification cost and acceptance
  length dominate real gains; 1.9–4.3x lossless claims are on specific workloads; a production
  vLLM study found gains far below theoretical bounds. For GDN/QSA hybrid models, accepted
  state rollback/recovery is an additional hard requirement (0.6–1.5 MB per layer state, not
  per-token snapshots).

- **Capacity-Law / SpecMD / Bevy** (above): target union of routed experts over k draft tokens
  grows faster than k; e.g., our models: Qwen4 top-8 union at T=4 ≈30.5 experts/layer vs 8
  at T=1 (3.8x bytes for at most 4 tokens if all miss to slow memory); DS4/DS41 top-6 union
  at T=4 ≈22.7–22.9 experts vs 6 (3.8x). With cache hits the incremental experts are often
  already cached, which is why speculation pays when VRAM/RAM cache is large (Basalt 5090
  resident case) and hurts when each extra expert triggers SSD/CPU work.

### 1.5 Basalt source findings (local reference, MIT)

Read: `basalt/include/basalt/core/expert_cache.hpp`, `expert_tier.hpp`, `tier_policy.hpp`,
`src/core/expert_tier_lookup.cpp`, `src/core/ram_load.cpp`, `src/models/deepseek41/model.cpp`,
`src/models/qwen4exp/...`, `docs/models/{qwen4-35b-a3b,deepseek41}.md`,
`docs/configuration/{index,adaptive}.md`, `docs/running.md`, `docs/changelog/0.4.0.md`.
Concrete mechanics worth adapting:

1. **Per-layer admission quotas**: shared arrival-order filling put all slots in the first
   layers seen; per-layer ranges `q = slots/n_layers` (last layer gets remainder) fixed hit
   distribution. DeepSeek41 uses measured decode-demand `kLayerSlotWeights[40]` (dense 0.5 +
   0.5×ratio, range 0.868–1.259; layers 0–2, 19, 23, 37–39 weighted hotter; valleys 6–10,
   24–29 cooler); `layer_slots()` spreads total slots with weights and bounds `[lo, hi]`
   (`lo = min(per_layer, top_k)` in one path). Qwen4exp uses per-layer base quotas too.
2. **VRAM eviction = decayed lookups with hysteresis**: `victim_half_life = 256` tokens:
   per-expert lookup counts (capped at 15) are halved every 256 tokens; `oldest_slot()` picks
   fewest recent lookups, LRU tie-break; `admit_margin = 2`: a miss is promoted only if its
   lookup count ≥ victim count + 2 (avoids swapping equally hot experts; don't protect slots
   with count 0 after prompt/clear so they warm immediately). `forget_use()` clears counts at
   prompt start (with `victim_half_life`, slots keep experts, counts restart).
   `claims_per_row = 128`: a window may claim at most 128×rows promotions (default 128).
3. **Admission from SSD/RAM**:
   - When the RAM tier caches the file: `admit_uses` thresholds per-expert uses (half-life 128
     tokens; DeepSeek41 uses 0, meaning "repeat miss within last 64 tokens earns a slot"
     `kPromoteWindow=64`; other models Ernie/Hy4 use 2; with file caching RAM tier, promote
     after `kPromoteUses=12` CPU uses, counts halved every 128 tokens).
   - `fetch_scratch`: optional flat byte-packed non-evicting scratch arena (1 or 2 banks,
     double-buffered with per-bank completion events); cold misses stage there without
     evicting warm LRU slots. On `admit_uses==0` tiers narrow/medium windows (T≤3) warm
     permanent slots first and use scratch as overflow; wide speculative bursts (T≥4) gate
     permanent admission behind `earns_slot` so they don't thrash. `release_fetch` records
     event when scratch bank consumed; next bank flips.
   - `protect_lru = admit_uses > 0 || win_tok >= 4`; single-miss short windows use scratch on
     cold first misses; repeat misses admit.
4. **File misses into RAM tier**: `read_misses` assigns a file expert the RAM place of the
   layer's least-recently-used pinned expert outside the current lookup's ids and reads the
   whole blob (around OS file cache) asynchronously; CPU computes RAM experts while reads run,
   then computes newly read ones. Pinned RAM tier `cover_ + 1` slots per layer (one spare for
   homes leaving GPU), exact compact per-expert packing in v8 mode (saves 35–45% RAM), large
   pages if available, report actual backing (pinned vs pageable) — never silently accept.
   Basalt RAM tier is **pinned**; on Windows/WSL2 auto complement capped at **45% of total
   RAM** and WDDM shared system memory at **50% of physical RAM** (their `ram_load.cpp` comment
   and MS docs); whole-range registration may fail, they slice-register by page bounds, then
   fall back to locks; WDDM host VMM allocation used where CUDA registration fails (#297).
   Windows/NTFS positional reads run on **concurrent unbuffered handles** (#296 added in 0.4.0
   — the earlier serialization issue was fixed); they avoid unbuffered for files/paths where
   it fails and fall back to the file cache.
5. **Promotions on side stream at bus-idle gaps**: `promote()` queues a copy for repeat-miss
   pinned experts into VRAM (`home_to` victim copied out to RAM first) in `kPieceBytes = 1
   MiB` pieces on `copy_stream_` behind `mark_gap`/`pump` (at most 3 pieces per layer for peer
   exchanges, `kPeerGapPieces`), so promotions do not compete with a layer's critical-path
   bus fetch or CPU RAM bandwidth. `fetch()` copies critical misses on high-priority
   `fetch_stream_`, records `fetch_ev_`; `await_fetch` makes main wait; `finish_cpu` observes
   the event non-blocking to learn the CPU-vs-bus split.
6. **Adaptive CPU vs PCIe split**: `bus_by_rows`: experts with most rows go over the bus; bus
   takes `cpu_us/(cpu_us+bus_us)` share of misses in groups (all with `all_bus`); per-expert
   `cpu_us` vs `bus_us = blob_bytes / (bus_gbps*1e3)` (default assumed 25 GB/s when unknown,
   qwen4exp probe measures link). Adaptive bus share: 2 regimes (`T<=2` small vs longer),
   starts 0.50, bounds [0.15,0.95], step 0.025 for first 24 paired observations then 0.005,
   increases if bus not busy when CPU joined, decreases if busy; every 32nd all-bus layer
   sends one miss to CPU to re-probe. `adaptive_bus_count` floors/rounds; file-backed misses
   always go to CPU (only pinned sources fetch over bus); with scratch, every pinned RAM miss
   is eligible for PCIe.
7. **Prefill / prompt**: Qwen4exp/DeepSeek docs: prompt chunks up to 16,384 halved to 256 to
   fit; reads >2048 tokens give back main-card copies (from 4096 tokens all slots if no
   homes) and reopen/refill after; short prompts/tails <48 tokens use batched decode windows
   without lending; pinned ring of file reads (DeepSeek41 at most 240 experts; Qwen4exp ring
   up to 256/384 slots) with async reads and `advise_willneed` up to 64 jobs ahead; prompt-only
   experts staged through ring; `prefill_cpu_share` default 0.6 (fixed deterministic share of
   streamed prompt experts computed on CPU); DeepSeek41 prompt skips rows >2,668 positions
   from read end at layer 20 (lossy shortcut, off with `--no-prompt-skip`; not allowed for our
   default if we promise exact math—keep off).
8. **Qwen4exp adaptive tier** (`docs/configuration/adaptive.md`, `tier_rank.hpp`):
   counts routing usage per conversation, every `adapt_every` windows (default 1 server, 4
   split) swaps up to `adapt_swaps=96` most-routed missing experts for least-routed resident
   ones on a side stream (copy out, copy in, then use in a later window); counts decayed by
   `adapt_decay=0.85` (0.7 split). Swap threshold `cand.usage >= victim.usage + 1.5` (and
   once-bar 1.0 up to 16 swaps when base share not filled); peer promotes only if usage exceeds
   victim by `kPromoteMargin=10`; protected experts skipped. RAM copy keeps `4×N` free places
   for evicted experts; warns if cannot. `--expert-profile-save` persists learned ranking
   (resident first, then heat, then prior) atomically; `data/profiles/qwen4exp-40x256.prof`
   (81,940 B) and `deepseek41-40x384.prof` (122,900 B) are shipped ranked profiles; DSpark
   ranking `deepseek41-dspark-3x128.prof` (3,092 B). DSpark keeps 32 of 128 experts per stage
   by default.
9. **MTP / spec policy**: verify windows ≤6 rows (DSpark, default spec 6), per-window choice
   priced by calibrated acceptance probability × measured round time; drafter on GPU 0;
   draft KV window default 32768 cells; `--spec 0` off; slow/unclear outputs off default for
   our hardware until measured.
10. **Basalt documentation caveats**: placement changes rounding/output text; "Without lossy
    flags, output still depends on which experts are resident, so a different RAM tier size
    can change the text" (`deepseek41.md`); KLD differences CPU vs GPU expert rounding (0.01
    on reference picks); prompt CPU share deterministic per tier; quantized terse cuts
    reports.

### 1.6 Windows / WDDM platform facts

- **Microsoft, File Buffering**: `FILE_FLAG_NO_BUFFERING` requires file access sizes and
  optional file offsets to be integer multiples of the volume sector size (typically 4,096 B
  on modern "Advanced Format" disks; query physical sector with `IOCTL_STORAGE_QUERY_PROPERTY`
  `BytesPerPhysicalSector`), and buffer addresses sector-aligned (page-aligned VirtualAlloc
  works). [learn.microsoft.com/windows/win32/fileio/file-buffering](https://learn.microsoft.com/en-us/windows/win32/fileio/file-buffering)
- **Microsoft, GPUs in Task Manager**: Windows policy lets the GPU use at most **half of
  physical RAM** as shared system memory at any instant; VidMm locks/releases DRAM pages
  dynamically; shared memory in Task Manager is consumption against this limit.
  [devblogs.microsoft.com/directx/gpus-in-the-task-manager](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager)
- **Microsoft, WDDM 2.0 GPU virtual memory / GPU segments / GPUVA**: allocations have stable
  GPU virtual addresses; page tables translate 4 KB/64 KB pages; system memory pages are
  4 KB granularity; CPU-accessible allocations need aperture support; virtualization and
  paging happen under VidMm.
  [learn.microsoft.com/.../gpu-virtual-memory-in-wddm-2-0](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/gpu-virtual-memory-in-wddm-2-0),
  [gpu-segments](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/gpu-segments),
  [gpu-virtual-address](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/gpu-virtual-address),
  [calculating-graphics-memory](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/calculating-graphics-memory).
- **Basalt's Windows lessons** (from its source/docs): page-locked RAM copy auto-capped at
  45% of total RAM on Windows/WSL2; WDDM shared system-memory commit cap 50% of physical RAM;
  register whole range may fail → slice registration by page → working-set lock; prefer WDDM
  host VMM allocation when registration fails; `--vram-reserve-mib` floor 256 MiB on Windows
  (below it driver pages device memory), Qwen4 default 700 MiB on Windows/WSL2 vs 544 Linux;
  4 KB-aligned unbuffered reads with misaligned pieces through staging; per-layer host routing
  readbacks cost ~32 ms each on Windows/WSL2 and are disabled there (avoid hot-path D2H sync).
  These are CUDA-on-WDDM observations; **HIP/ROCm under WDDM must be probed** rather than
  assumed identical.

### 1.7 Local GGUF inspection (measured from headers, not from running inference)

Headers parsed with `C:\Users\rr\AppData\Local\Temp\opencode\gguf_dump.py` via Python 3.11 on
the real files under `E:\` and `C:\models\`. Key exact findings (details in §3):

- **Qwen4-35B-A3B-Uncensored-AD-Q4_K_M** (`E:\`, 2 shards: 38,576,714,016 + 14,080,315,584 B):
  `qwen4exp`, 41 blocks (40 main + 1 MTP block 40), 256 experts top-8, hidden 2048, expert
  width 512; 30 layers (3–32) Q4_K gate/up + Q5_K down = **1,900,544 B/expert**; 10 layers
  (0–2, 33–39) Q5_K gate/up + Q6_K down = **2,301,952 B/expert**; MTP block 40 all Q8_0 =
  **3,342,336 B/expert**. Expert pools: main 20,489,175,040 B (19.082 GiB), MTP 855,638,016 B
  (0.797 GiB). Dense non-expert/non-PLE 3,140,578,816 B including token_embd Q8_0
  540,344,320 B and output head Q8_0 540,344,320 B; MTP block dense 59,530,240 B. PLE table
  **14,080,315,392 B** (160,003,584 rows ×128 values Q5_0, 88 B/row) appears in **both**
  shard 1 (offset 544,833,536) and shard 2 (offset 0) — verify duplicate semantics; treat as
  disk-only either way. `qwen4exp.ple.layers=[1]`, `ngram_size=3`, 16 heads.
- **DeepSeek-V4-Flash-0731-K160** (`E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf`,
  57,468,758,784 B): `deepseek4`, 43 blocks, 160 experts top-6, hidden 4096, expert width
  2048, `hash_layer_count=3` (first 3 layers hash routing), `reap.enabled=true` (`reap.layout
  ds4-compact-v1`, keep_count 160 from 256). All 43 layers identical: gate IQ2_XXS 2,162,688
  B + up IQ2_XXS 2,162,688 B + down Q2_K 2,752,512 B = **7,077,888 B (6.75 MiB)/expert**;
  expert pool 48,695,869,440 B (45.352 GiB). Dense (all non-expert incl. shared expert,
  embedding, head) 8,767,552,860 B (8.165 GiB): token_embd F16 1,059,061,760 B (0.986 GiB),
  output Q8_0 562,626,560 B, shared experts 3×383,254,528 = 1,149,763,584 B over 43 layers.
  Separate drafter GGUF `DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf`
  (1,311,598,048 B): `deepseek4-dspark`, 1 stage (`dspark.n_layers=1`, `block_size=5`,
  `target_layer_ids=[40,41,42]`, `markov_rank=256`), 160 experts with same per-expert
  7,077,888 B = 1,132,462,080 B experts + 179,135,968 B dense projections.
- **DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS** (`C:\models\`, 6 shards): shard 1
  5,780,704 B metadata only (0 tensors); shards 2–5 contain 40 layers ×192 experts top-6,
  hidden 5120, expert width 2304, `hash_layer_count=0`, mixed per-layer IQ1_M/IQ2_XXS/IQ2_XS
  experts; total expert bytes **66,036,695,040 B (61.501 GiB)**, average 8,598,528 B/expert
  (range 7,741,440–10,229,760 B; per-layer table in Appendix A). Dense non-Engram 6,081,024,448
  B (5.663 GiB): token_embd Q5_K 455,065,600, output Q5_K 455,065,600, engram_kv Q5_K
  108,134,400×2 layers (layers 1 and 14) = 216,268,800, shared experts Q5_K ~24.3 MB/layer.
  Shard 6: `per_layer_token_embd.weight` IQ4_NL **110,595,290,400 B (103.000 GiB)**,
  768,022,850 rows ×256 values, 144 B/row; `ple.layers=[1,14]`, `ngram_size=4`, 48 heads
  total (`heads_per_ngram=8`); 48 row reads/token across two layers.
- **Alignment facts from headers**: `data_start % 4096` = 781 (Qwen4), 1727 (DS4), vary per
  DS41 shard; expert tensor offsets mod 4096 are multiples of 128/256/512/2048; projection
  per-expert strides are multiples of 4096 for Qwen4/DS4 and 60 of 120 DS41 projections
  (other 60 are 2048 mod 4096). So no expert projection starts at a 4 KB boundary in general;
  unbuffered reads need ≤4 KB head/tail padding per extent (see §2.6).
- **Routing probe artifact**: `E:\Qwen4-...gguf.krakenexperts.json` (`kraken-expert-index`,
  `mode=full-forward`, `positions_scanned=62`, 40 layers ×256 experts, hits total
  19,840 = 40×8×62): each layer had 75–132 distinct experts active in 62 positions; static
  per-layer top-q frequency sets capture: q=8 (3.1% slots) 36.7% mean of routed hits (min
  19.0%), q=16 53.9%, q=32 74.2%, q=64 92.6%, q=106 (41.4% slots) 99.7% (min 94.8%), q=128
  100%. **Label:** measured on this model by an external index present on disk; methodology
  not audited, only 62 positions, and same trace used for ranking and coverage → optimistic
  upper-bound-like signal, not a substitute for live traces; still a strong indication of
  power-law routing skew and why profile-ranked placement matters. Use to design experiment,
  not as guaranteed hit rate.

---

## 2. Concrete tier design for ROCmInfer

### 2.1 What the current engine does and why it must change

Current `src/rdna2` generic runtime (see `STREAMING_MODELS.md`):

- `WeightCache` has **one 1 MiB tile pool** shared by pinned dense tensors and routed experts;
  expert tensors are sliced into 1 MiB tiles at arbitrary boundaries (an expert is 3–9 tiles
  cut across projection/expert boundaries). Eviction is decayed heat (×0.95 per 1024 notes)
  with LRU tie-break; `pinned_` dense tiles protected; host cache is also 1 MiB tiles,
  LRU, 4 GiB default (`host_expert_cache_mib=4096`), lazy allocated; no per-layer quotas, no
  admission hysteresis, no non-evicting scratch, no CPU compute, no grouping.
- Disk path: `MappedFiles` maps entire shards read-only (including 103 GB Engram table and
  38 GB / 57 GB shards) and reads dense/expert data through `MappedFile::at` (page faults on
  mapped pages) or `read_at` (synchronous `SetFilePointerEx`+`ReadFile` under a per-file
  mutex, buffered, `FILE_FLAG_RANDOM_ACCESS` only). No overlapped I/O, no IOCP, no sector
  alignment. Trace from `STREAMING_MODELS.md` (DeepSeek-V4.1, 2 prompt + 2 decode tokens,
  chunk 64, 512 MiB cache): weight bytes 17.3 GB, H2D 16.78 GB across 17,431 copies, device
  span 6.41 s but kernel sum 0.61 s; host staging/disk/sync = 90% of time; 124 syncs; per-
  expert linear launches with per-expert routing D2H sync. Measured prompt 271 tokens:
  121.5 s prefill (0.45 s/token) + 1.84 s/decode step (~0.54 tok/s) with 2048 MiB cache on
  this machine. This is the baseline to beat.

Target change: dedicated **ExpertTier** separate from dense pinned weights; exact per-expert
blob slots per layer in VRAM and RAM; asynchronous unbuffered IOCP I/O; grouped rows per
expert; CPU AVX2 share + GPU resident share overlapped; no per-expert/per-layer blocking
readback in the hot path where avoidable; page-cache-safe table reads.

### 2.2 Tier topology and data flow

```
GGUF shards (disk, as-stored, no repack)
   │  overlapped unbuffered 4K-aligned reads, IOCP, QD 8–16
   ▼
Pinned staging ring (e.g. 24–32 slots × max blob, 256–512 MiB):
   │  raw aligned extents [gate|up|down] with ≤4 KiB head/tail pad
   ├──► Host expert cache (pageable, per-layer exact slots; whole expert blobs;
   │       LRU/LFU + admission; evict on miss; optional pin subset later)
   ├──► CPU AVX2 expert workers (compute directly from host slot or staging)
   └──► H2D (async, per-expert events) → VRAM expert cache slots
                                             (copies; per-layer quotas)
VRAM resident (immutable): dense trunk + output head + shared experts + routers/norms
                           + KV/state/workspace + drafter (if enabled)
```

- **VRAM expert cache is a cache of copies**, never the only home on graphics when host
  holds the expert; no write-back on eviction. For tight models (DS4, DS41) make VRAM and
  host hotsets **disjoint** to maximize distinct cached bytes: VRAM holds the hottest
  `q_vram` experts; host holds the next hottest `h_l` experts; promotion from host to VRAM
  frees the host slot for the next coldest/lazy refill. For Qwen4 host holds the entire pool,
  so VRAM duplicates the hottest subset and eviction is free.
- **RAM cache is pageable anonymous memory** (VirtualAlloc per-layer arenas, 2 MiB-aligned
  ideally; optional `MEM_LARGE_PAGES` only if privilege available and reported). Most of it
  is NOT pinned: pinned memory under WDDM is capped (Basalt caps auto pinned at 45% total RAM;
  Windows shared-memory policy 50%; GPU page tables and commit overhead) and our host cache
  is read by CPU kernels without DMA. Keep only the staging ring (256–512 MiB) and optionally
  a bounded hot subset pinned for direct H2D; default pinned ≤1 GiB, expose `--pin-expert-gib`.
- **Dense pinned weights never go through the expert tier** and never get evicted; load once
  at startup with unbuffered sequential reads directly to VRAM (so OS page cache does not
  fill with 3–8 GiB of dense pages competing with the RAM cache).
- **Token embeddings are lookup-only**: keep token_embd on disk (or mapped) and copy one row
  (2–8 KB) per token to device; saves 0.42–0.99 GiB VRAM and RAM. Measure row-read latency;
  for `max_context` small or batch>1 still only T rows. Output head stays VRAM (used on every
  token). If a future design needs host RAM for something hotter, embedding row reads are a
  few KB/token (~0.1–0.5 ms worst cold disk, usually page-cache hit after first use); cache
  hot rows optionally.
- **PLE/Engram tables never resident**: Qwen4 table 14.08 GB, DS41 Engram 110.6 GB. Use a
  bounded **4 KB page cache** owned by the engine (not OS page cache), e.g. 64–256 MiB LRU of
  4 KB pages, filled by unbuffered aligned reads; payload is only 88 B/row (Qwen4, 16 rows =
  1,408 B/token) and 144 B/row (DS41, 48 rows = 6,912 B/token) but each row touches a 4 KB
  page (≤64 KB / ≤192 KB page traffic per token). Alternatively keep OS file cache (baseline
  `--ple-io direct` reads 4 KiB rows) but on Windows it is unbounded and will eventually fill
  free RAM and force trimming of our pageable host cache — this is a concrete risk for long
  sessions on 48 GB. Default: unbuffered page reads + engine page cache (Qwen4 64 MiB default,
  DS41 128–256 MiB because 48 rows/token), measure hit rate; use `FILE_FLAG_OVERLAPPED` for
  parallel row prefetch (all rows for a token are independent once token IDs are known).

### 2.3 VRAM slot sizing, layout, and exact per-projection bytes

Store each whole expert blob as one slot per (layer, expert), with the three projections
contiguous in the order `[gate | up | down]` (or `[gate | up | down]` matching kernel order),
each sub-block aligned to 64 B (AVX2/GPU vector alignment), slot base aligned to 64 KiB (or
2 MiB for largest layers; page-size rounding for HIP allocations). All three models have
uniform blob sizes within a layer, so a layer has a single `slot_bytes_l` and `n_layers`
quotas.

Per-expert layout from the actual GGUF tensors:

| Model / layer class | gate | up | down | Blob bytes | MiB | 4 KiB pages |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 layers 3–32 (30 layers) | Q4_K 589,824 | Q4_K 589,824 | Q5_K 720,896 | **1,900,544** | 1.8125 | 464 exact |
| Qwen4 layers 0–2, 33–39 (10 layers) | Q5_K 720,896 | Q5_K 720,896 | Q6_K 860,160 | **2,301,952** | 2.1953 | 562 exact |
| Qwen4 MTP blk 40 (1 layer) | Q8_0 1,114,112 | Q8_0 1,114,112 | Q8_0 1,114,112 | **3,342,336** | 3.1875 | 816 exact |
| DeepSeek4 layers 0–42 (43 layers) | IQ2_XXS 2,162,688 | IQ2_XXS 2,162,688 | Q2_K 2,752,512 | **7,077,888** | 6.7500 | 1,728 exact |
| DeepSeek4 DSpark (1 stage) | IQ2_XXS 2,162,688 | IQ2_XXS 2,162,688 | Q2_K 2,752,512 | **7,077,888** | 6.7500 | 1,728 exact |
| DeepSeek41 layers: 8 blob classes (Appendix A) | IQ1_M 2,580,480 or IQ2_XXS 3,041,280 or IQ2_XS 3,409,920 | same variants | IQ1_M/IQ2_XXS/IQ2_XS | **7,741,440–10,229,760** | 7.383–9.756 | e.g. L00 1,890 exact; L07 8,202,240 +2 KB pad |

Notes:
- Qwen4/DS4 projection sizes are exact multiples of 4,096 B, so slot bases at 4 KiB align
  projections; DS41 IQ2_XXS/IQ2_XS are 2,048-B multiples (not 4 KiB), so round each slot up
  to 4 KiB (`align_up(blob,4096)`, adds ≤1–2 KiB) and record internal offsets; do not rely
  on implicit padding.
- **Per-layer quotas**: VRAM bytes for experts `B_e`; layer weights `w_l` (start `w_l=1`
  or from profile demand; DS41 has Basalt's measured decode weights table — use as initial
  prior; Qwen4/DS4 derive from profile later); initial slot counts
  `q_l = min(E_l, floor(B_e * w_l / (W * s_l)))` where `W=Σ w_l`, `s_l` is slot bytes.
  Distribute leftover bytes greedily: build all `(l,e)` candidates ranked by normalized
  frequency-per-byte `p_{l,e} / s_l` (profile prior; uniform 1/E if no profile), allow
  adding one more slot to layer `l` only if `q_l < E_l` and marginal prior × bytes fits;
  cap per-layer share to avoid one layer hogging (e.g., `q_l <= min(E_l, max(2*k, 1.5*uniform))`
  until other layers have at least `k` slots or `min(1, ...)`). Keep `q_l` fixed for the run
  (no per-token resizing); adaptive swaps exchange experts inside quotas (or move slots only
  at window boundaries if needed). Minimum: if `B_e` allows, give every layer at least 1 slot
  to capture hot experts; with our budgets all layers get 11–106 slots.
  Example with uniform weights and a single slot size: `q = floor(B_e / s_avg)`;
  `q_l = q` for uniform layers (DS4/DS41), for Qwen4 allocate slots weighted so byte share of
  larger-blob layers is proportional to demand `w_l` (10 hot layers 2.2 MiB slots cost more;
  decide via profile normalized frequency per byte).
- Device layout: one `hipMalloc` (or 2 MiB-segment virtual arena) of `Σ_l q_l * slot_bytes_l`
  split into per-layer contiguous ranges. `slot_off[global_slot]`, `residency[l*E + e]`
  (int16 slot or -1) in host + device copies; per-layer `slot_base` array device pointer for
  kernels. `kReadPast = 4096` B guard after arena (Basalt does this for vector over-read).
- Host layout: per-layer arenas of `h_l` slots × `align_up(s_l, 4096)`; host slot base
  64 B aligned for AVX2, 4 KiB aligned for optional direct I/O paths; index
  `host_slot[l*E + e]`. Keep `h_l` per-layer quotas (same marginal fill as VRAM but ranked
  independently for the disjoint set). Slot metadata arrays are tiny (`E×L` ~7,680 entries).
- Dense/VRAM reservation: compute at start from actual `hipMemGetInfo` free bytes:
  `B_e = free_bytes - dense_resident - workspace_reserved(chunk, max_context) - kv_bytes(max_context) - vram_reserve`.
  `vram_reserve` default 700 MiB on Windows (Basalt uses 700 for Qwen4 on Windows/WSL2,
  512–544 Linux; floor 256 MiB because below that WDDM pages GPU memory). Subtract drafter
  VRAM if speculation enabled. Do not assume total VRAM 12 GiB; use measured free bytes and
  log the arithmetic and exact slot counts (Basalt refuses an exact `--expert-cache` that
  does not fit rather than trimming silently).

### 2.4 Dense residency priority (per model, exact bytes)

Priority order for VRAM (highest first; never evicted during decode):

1. **Routers, norms, small attention/connection weights, shared experts** (used every token
   or every layer).
2. **Dense trunk projections** (attention/GDN/QSA/HC/compressor), owner of most per-token
   bandwidth: Qwen4 main dense excluding token_embd & MTP = 2,540,704,256 B (2.366 GiB, incl.
   output head 540,344,320 B; main trunk 2,000,359,936 B = 1.863 GiB); MTP dense 59,530,240 B
   if spec enabled. DS4 dense per token excluding token_embd = 7,708,491,100 B (7.179 GiB,
   incl. output 562,626,560 B and shared experts 1,149,763,584 B total, layer trunk
   5,996,100,956 B). DS41 dense per token excluding token_embd = 5,625,958,848 B (5.240 GiB,
   incl. output 455,065,600 B, engram_kv 216,268,800 B, shared experts, trunk).
3. **KV cache / recurrent state / workspace**: reserve based on `max_context` and chunk.
   Anchor from Basalt docs: Qwen4 full attention int8 KV ≈11.8 KB/position (nvfp4 7.0 KB;
   fp16 ~23.6 KB), so 8K context ≈92 MiB (int8), 32K ≈369 MiB, 128K ≈1.44 GiB; GDN state
   fixed ~tens of MiB/state + prefill workspace scales with chunk. DS41 fp8 cache ≈920 B/
   position (~57 MiB at 64K; ~920 MB = 0.86 GiB at 1M plus compressed caches/overhead,
   Basalt docs cite ~0.97 GiB at 1M), FP16 3,200 B/position. DS4 caches
   configured by its own metadata; budget conservatively and measure. Do not let a large
   `max_context` silently take expert slots: compute KV/workspace first, or make context
   elastic/reduced if expert cache is prioritized; log both plans.
4. **Drafter** if enabled: DS4 DSpark dense 179,135,968 B + selected drafter experts:
   top-32 experts = 32×7,077,888 = 226,492,416 B (216 MiB) → total ≈405.6 MB (0.378 GiB);
   all 160 = 1,132,462,080 B (1.055 GiB) + dense = 1.25 GiB (likely too much; Basalt showed
   all-experts drafter hurts target placement). Qwen4 MTP block dense 59,530,240 B + MTP
   expert slots (e.g., 32–64 experts of 3,342,336 B = 102–204 MiB; all 256 = 0.797 GiB).
5. **Embedding table**: DO NOT pin in VRAM/RAM; read row from file (or mapped) on demand.
   Saves token_embd: Qwen4 540,344,320 B, DS4 1,059,061,760 B, DS41 455,065,600 B (frees
   +149 DS4 expert slots at 6.75 MiB each, +76 Qwen4 slots average, +53 DS41 slots).
6. **Expert cache** gets all remaining VRAM.

Output head: keep in VRAM even on DS4 where it costs 0.524 GiB; moving it to host costs
~16–20 ms/token CPU at 35 GB/s vs ~1.5–2 ms GPU; not worth it unless a measurement shows
otherwise (not default). Shared experts: keep VRAM (DS4 1.071 GiB total, Qwen4 ~137 MB,
DS41 ~0.9 GiB) — they are activated for every token and are part of dense per-token traffic;
never move shared experts to the expert tier.

### 2.5 Host RAM cache: budgets, placement, OS page cache

- **Sizing formula** (auto, evaluated at start):
  ```
  TotalPhys = GlobalMemoryStatusEx().ullTotalPhys (or equivalent)
  OS_floor  = max(6 GiB, min(8 GiB, 0.125 * TotalPhys))  // Windows 11 desktop/browser; configurable --ram-reserve-mib (default 6144)
  EngineHostFixed = pinned staging ring + prompt/checkpoint buffers + PLE/Engram page cache + small framework/workspace host buffers
  B_host_auto = min(expert_pool_bytes, max(0, TotalPhys - OS_floor - EngineHostFixed))
  ```
  For a 48 GiB kit (`TotalPhys≈47.8 GiB`), `EngineHostFixed≈1 GiB` (512 MiB pinned ring +
  256–512 MiB page cache/workspace) → `B_host_auto≈40.8 GiB`. For Qwen4 cap at its full
  expert pool 19.879 GiB (no reason to allocate beyond; leave rest to OS). If the machine
  reports 44.7 GiB usable (48×10^9 B), the same formula gives 37.7 GiB; the table in §3.5
  notes both.
  Do not subtract dense weights from `B_host_auto` because dense is loaded unbuffered into
  VRAM and not kept in RAM; do not count mapped file pages as free (they are OS cache).
- **OS page cache interaction**:
  - Dense weights: load with unbuffered aligned reads directly into VRAM (not `MappedFile::at`
    faults) so no page cache is populated; if using mapped file for dense, fence/trim pages
    after upload or use direct reads for the 2–7 GiB dense bytes.
  - Expert disk reads: use unbuffered I/O by default; own host cache is the cache. If you
    use buffered reads (A/B option), the OS file cache is an uncontrolled shadow cache that
    can be evicted/re-faulted; capacity-law shows page cache "speed" measurements can be
    misleading; recommend unbuffered for expert mass reads.
  - PLE/Engram tables: bounded engine page cache (4 KB pages) filled with unbuffered reads;
    default sizes Qwen4 64 MiB (~16K pages), DS41 128–256 MiB (~32K–64K pages); optional
    set-associative index with LRU per 8-slot group (Basalt uses `--ple-row-cache` 1,048,576
    rows of 90 B ≈90 MiB default on Linux; direct 4 KiB reads; ours should be page-granular
    because rows are 88/144 B and tiny reads under 4 KiB cannot be unbuffered directly).
  - Working-set protection: because host cache is pageable anonymous memory, Windows may
    trim it if other processes or OS cache grow. Reserve OS floor above (6 GiB) and expose
    `--ram-reserve-mib`; optionally pin a hot subset (e.g., 8–12 GiB) only if measurements
    show trimming faults; Basalt auto-caps pinned at 45% RAM; Windows shared-memory policy
    caps at 50%; keep pinned total ≤45% total and leave 1–2 GiB headroom for driver tracking.
    Large pages: try `MEM_LARGE_PAGES` for host arenas if `SeLockMemoryPrivilege` available;
    fallback to pageable with a reported note (never silently claim pinned/huge pages).
- **Host slot granularity**: whole experts only (no 1 MiB sub-expert tiles). Host slot layout
  same `[gate|up|down]` as VRAM, 4 KiB aligned; this makes CPU kernels single contiguous
  reads and H2D one contiguous copy; optional separate projection buffers per CPU kernel
  can be views into slot. For DS41 layers with 2,048-B-aligned projections, pad to 4 KiB.

### 2.6 Disk I/O strategy

Replace `MappedFile::at`/`read_at` in the expert path with a dedicated async reader:

1. **Handles**: one handle per shard opened with
   `CreateFileW(path, GENERIC_READ, FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE, ...,
   OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, ...)`.
   (FILE_FLAG_RANDOM_ACCESS is a hint; if it conflicts with desired caching behavior or
   NTFS behavior, A/B with/without on target drive; `FILE_FLAG_OVERLAPPED` is required for
   async). Associate handles with an I/O completion port (one global IOCP, worker/completion
   thread or WaitForMultipleObjects/GetQueuedCompletionStatus). Fallback: if
   `NO_BUFFERING` fails on a path/volume (e.g., unsupported), open buffered overlapped handle
   and log the fallback; never fall back to mapped page faults for expert streaming without
   logging/telemetry. Note Basalt changelog 0.4.0: Windows positional reads were moved to
   concurrent unbuffered handles (#296) and WDDM host VMM allocation fallback (#297); earlier
   NTFS unbuffered serialization must be re-tested with our QD sweep.
2. **Sector alignment**: query volume logical sector (`GetDiskFreeSpaceW`) and physical sector
   (`IOCTL_STORAGE_QUERY_PROPERTY`, `STORAGE_ACCESS_ALIGNMENT_DESCRIPTOR.BytesPerPhysicalSector`
   recommended by Microsoft; typically 4,096 B). Use `A = max(4096, physical_sector)`.
   For each projection extent `(file_offset, len)`:
   `aligned_start = floor(off/A)*A; aligned_end = ceil((off+len)/A)*A; io_len = aligned_end - aligned_start`;
   allocate pinned staging slot of `io_len` aligned to A (or large power-of-two page), issue
   `ReadFile(handle, staging, io_len, &ov)` at offset `aligned_start`; the useful bytes begin
   at `staging + (off - aligned_start)`. Overhead ≤ `2A` per projection (≤8 KiB on 4K media;
   ≤0.24–1.3% of 0.59–3.41 MB projections; for Qwen4/DS4/DS41 offsets mod 4096 are
   multiples of 128/256/512/2048 and per-expert strides exact multiples of 4096 except
   half of DS41 projections are 2048 mod 4096, so at most one 4 KB padding block per extent).
   Copy to 64 B-aligned host slot or pass pointer offset to H2D (alignment 4 B/64 B suffices
   for HIP copy; if the staging buffer holds multiple pieces, keep per-slot 4 KB padding).
3. **Requesting whole experts**:
   - Decode (T=1 or verify window): for each distinct missing expert, issue its 3 projection
     extents (0.59–3.41 MB each; total 1.9–10.2 MB) as one logical request with a completion
     counter (3 I/Os; all can be in flight concurrently). If multiple distinct missing experts
     in a layer, sort by (shard, file_offset) and coalesce adjacent/contiguous extents:
     within a projection tensor, expert slices are contiguous `(e*stride)`; consecutive expert
     IDs `e..e+j` form one extent of `(j+1)*stride` bytes (e.g., Qwen4 Q4_K 8 consecutive
     experts = 4.7 MB; DS4 IQ2_XXS 8 experts = 17.3 MB; cap coalesced read at e.g. 8–16 MB
     to keep latency/fairness and staging ring bounded).
   - Prefill (T=chunk): per layer, determine distinct needed experts `S_l` (device or host
     routing); sort by ID per projection; coalesce runs of consecutive experts into reads up
     to `max_io` (8–16 MiB) or whole runs; if `|S_l|` is most of `E` (chunk ≥256 for DS4,
     ≥512 for Qwen4/DS41), consider reading the entire projection tensor for that layer as 3
     large sequential reads (184–655 MB per layer across 40–43 layers = 48–66 GB per chunk
     only once for cold experts — but only for the missing cold fraction; warm experts come
     from host RAM). Never read experts not routed in the layer/chunk.
   - Queue depth: default 8 per active shard (cap 16 total for decode; 16–32 for prefill
     coalesced large reads); `capacity-law` measured QD1 1.856 GB/s → QD8 2.35 GB/s on
     `O_DIRECT`; tune QD ∈ {1,2,4,8,16,32} per drive. At QD8 × ~2.3 GB/s and 2–10 MB
     experts, each expert ~1–4 ms; with 6 missing experts per layer a layer can overlap all
     reads; disk bandwidth is the floor.
4. **Staging ring**: pinned buffers (VirtualAlloc page-aligned + `hipHostRegister` or
   equivalent pinned allocation; probe pinning support/caps; heap fallback). Size default:
   `max(256 MiB, 24 * max_expert_blob_rounded)` ≈ 256–300 MiB for DS41 (max blob
   10.2 MB → 24×~10.3 MB = 247 MiB) or 32 slots; prefill may use larger 32–64 slots if
   `max_blob` small (Qwen4 32×2.3 MB=74 MB; DS4 32×6.75 MiB=216 MiB). Each slot has state
   FREE → ISSUED → READY → CONSUMED(release event). Never overwrite a slot until CPU/H2D
   consumer completion event fires; `hipEvent` / fence before reuse; no host spin without
   release/acquire ordering (Basalt JoinWord release fence lesson).
5. **Buffered vs unbuffered**: default unbuffered for experts/dense; offer `--expert-io
   buffered|direct|auto` and A/B. Buffered may benefit very small/unaligned reads but
   pollutes RAM; keep `read_at` only as a fallback/small-row path. Avoid memory-mapped demand
   page faults for experts (capacity-law mmap 0.064 GB/s vs O_DIRECT 1.856 GB/s at QD1).
6. **Overlap with compute**: per-layer pipeline: issue reads for all missing experts of layer
   L as soon as routing is known (on host); while reads are in flight, GPU computes resident
   experts and shared expert/dense parts; as each staging slot becomes ready, immediately
   dispatch CPU compute or H2D+GPU scratch compute; next layer starts only after combine of
   layer L (sequential dependency), but H2D for layer L can overlap CPU compute of other
   experts in L and the shared-expert GPU work. Do not prefetch next-layer experts based on
   prediction by default (Bevy/Capacity-Law/SpecMD); however, if routing for next layer is
   knowable? It is not until layer L output is computed; skip speculative prefetch unless a
   profile says a fixed expert is always used in next layer AND memory budget has spare
   non-evicting slot; even then A/B first (Prefix caching of mandatory shared experts is
   already static in VRAM).

### 2.7 Cache replacement, admission, quotas

Recommended default policy (deterministic, replayable, no learned model):

1. **Per-layer quotas** in both VRAM and host RAM (see §2.3 formula), using profile/original
   popularity as prior and optionally measured decode-demand layer weights (DS41
   `kLayerSlotWeights` from Basalt can seed; Qwen4/DS4 derive in Phase 1). Quotas prevent
   early layers from consuming the cache; within each layer all experts compete by heat.
2. **VRAM victim selection = decayed LFU + LRU tie-break**:
   - per-expert `uint16 looks` (saturate at 15–31), incremented on every lookup (both hits
     and misses of resident experts); halved every `victim_half_life=256` tokens (or per
     window rows); clear on prompt start (`forget_use`) while keeping slots. This is Basalt
     DeepSeek41/GLM constants; start with 256, sweep 64/128/256/512 in replay.
   - victim = resident in same layer with smallest `(looks, last_use_tick)`; never choose a
     slot whose expert is in the current lookup's `ids` (prevents same-layer thrash in
     verify window T>1); if all slots busy by current ids, skip admission this token.
   - **Admission hysteresis (`admit_margin=2`)**: promote a miss into a permanent slot only
     if `looks[miss] >= looks[victim] + 2`, unless victim count is 0 (post-prompt/cold slot
     warms immediately). Sweep margin 0/1/2/4.
   - **Claims cap** `claims_per_row=128` (or lower e.g. 8–32 on our slow link) bounds
     permanent admissions/promotions per window; beyond cap, misses stream through
     non-evicting scratch or CPU.
3. **Non-evicting scratch**: allocate 1–2 VRAM scratch slots banks of size = max blob (or
   several slots for verify windows) outside the per-layer quota arena. Cold single-use
   misses in decode (and any T≥4/verify burst misses) fetch/upload into scratch and never
   evict warm slots; only experts that pass `admit_margin`/repeat rule get promoted to
   permanent slots on a side stream at layer gaps (Basalt `fetch_scratch` semantics). For
   our tight models scratch budget 1–2 experts of max layer size: DS4 2×6.75 MiB=13.5 MiB,
   DS41 2×10.2 MiB=20.4 MiB, Qwen4 2×3.19 MiB=6.4 MiB; but for multi-row verify windows
   needing e.g. up to 24 distinct missing experts per layer, scratch should hold
   `scratch_slots = max(2, verify_union_cap)` or fall back to CPU/host for overflow; cap
   scratch VRAM ~128–256 MiB and check against budget.
4. **Host RAM cache replacement**: per-layer quotas; LRU is the baseline (Basalt RAM tier is
   LRU; DeepSeek41 file-backed RAM tier uses LRU slots); better default is **decayed LFU +
   LRU tie** with `admit_margin` (same counters) because host cache is the main eviction
   boundary to disk for DS4/DS41 and FlashMoE/MoE-Infinity/LFU evidence favors frequency;
   keep a lightweight O(1) or heap victim picker per layer (E≤256, linear scan is fine:
   256 comparisons per miss, negligible). On every miss assign a host slot: if hit in
   VRAM/host, stamp heat; for disk miss, read into staging; if cache not full or admission
   passes (`looks >= victim + margin`, or simply victim heat 0/cold count), copy into host
   slot; otherwise compute from staging and discard (non-evicting stream). For Qwen4 host
   fills all experts: simply admit every expert on first touch, no evictions after warm-up.
   Admission/MRU behavior during prefill: prompt-only experts (routed only in this prompt
   chunk) should NOT displace warm decode experts; stream them through staging (or count
   usage only for experts appearing repeatedly within/after prompt); Basalt gates permanent
   admission behind repeats/`admit_uses` for wide windows. Optional `admit_uses=2` (use
   thresholds per expert, half-life 128) if trace shows prefill pollution.
5. **Least-Stale** (SpecMD): implement as an alternative policy for the global/shared/
   prefill window and for cross-layer pools without quotas: each cached expert tagged
   `current` (accessed in this forward pass) vs `stale` (last pass); evict stale first in
   layer-position FIFO order, current only if forced. With per-layer quotas and single
   request sequential layers, collide-free behavior is mostly automatic; still implement as
   a replayable option (cheap) and compare hit/collision counts; also useful if we later add
   a shared VRAM pool or multi-slot batching.
6. **Prompt-start / topic-change policy**: on new prompt, clear `looks` counts (Basalt
   `forget_use`) but keep placement, OR decay counts by `0.85` per adaptive round (Qwen4exp
   adaptive uses 0.85; split 0.7) to follow topic changes. Profile seeding sets initial
   placement; adaptive swaps run at decode window boundaries/idle bus, move only **hot
   RAM/VRAM copies** (promote from host RAM; do not churn disk), capped by bytes (e.g.,
   32–64 MiB per adaptation round one-way = ~2–3 ms at 20 GB/s) rather than 96 experts
   blindly (Basalt's 96 NVFP4 ≈2.6 MiB experts = ~250 MiB each way, acceptable on 5090
   PCIe5 but ~25–50 ms on our card). Prefer swapping on the order of 1–2% of per-token
   traffic cost; test cadence {every 1,4,8} windows and swap counts {8,16,32,96}.
7. **Profile seeding & save**: load Basalt-format `.prof` ranking if compatible (qwen4exp
   40×256, deepseek41 40×384; note DeepSeek41 profile has 384 experts/layer while our GGUF
   is 160/192 experts — format requires exact `n_expert` match! `read_expert_profile` rejects
   a profile whose header dimensions don't match. So we need either our own profile format
   recorded from our GGUF model, or a profile generator; importing Basalt's 384-expert
   profile is not directly usable for the 160/192-expert GGUFs; for Qwen4 40×256 the header
   matches (40 layers, 256 experts) and 10,240 ranked pairs — can be used as initial prior,
   but it was tuned on a different quant/pack; verify/adapt). Implement `--expert-profile-save`
   (rank resident + heat + prior, atomic write) and `.prof` loader matching our geometry;
   initial placement = top experts by profile per layer filled into quotas; when no profile,
   place round-robin or seeded from first prompt's routing after prompt prefill, then adapt.
   First-token/startup: for Qwen4 host all fits; for DS4/DS41 optionally background preload
   top-ranked host experts (bounded by `query_plan_seconds` / startup budget) so first decode
   doesn't pay cold disk for hottest experts; log bytes/time.

### 2.8 Per-layer scheduling, grouped rows, and CPU/GPU handoff

- **Group rows by expert within a layer**: for every token/row (T=1 or verify/batch/prefill)
  collect distinct experts, their row lists, weights. Compute each distinct expert once over
  all its rows (grouped GEMM/GEMV). Dispatch a grouped kernel on GPU over resident/scratch
  experts; CPU pool computes assigned experts' rows over host memory; combine outputs in a
  fixed deterministic order (e.g., row-major token order, route slot order) in FP32 before
  weighted sum/residual; keep the same combine order across placements to minimize
  placement-dependent bit drift; still compare CPU vs GPU expert outputs against the FP64
  oracle and report deltas (Basalt notes placement changes logits/text; our accuracy report
  must state this).
- **Routing data path**: router runs on GPU; for GPU-only resident path keep ids/top-k and
  grouped dispatch device-side (no D2H). When CPU share is enabled, compact routing for the
  layer (int16 ids, float weights, plus hidden row x in FP32 or quantized per-format
  activation) must reach host. Do one async copy per layer into a pinned ring slot
  immediately after router, with a HIP event; CPU waits on event (not busy spin) while GPU
  proceeds with shared expert/dense projections of the same layer; measure WDDM D2H latency.
  Avoid per-expert D2H sync (current runtime's per-expert routing syncs and Basalt's 32 ms
  per-layer readbacks are the failure mode). If WDDM sync cost exceeds CPU share gain,
  disable CPU share for layers/tokens automatically by measured rolling cost, keeping GPU
  path (Basalt adaptive controller).
- **CPU vs GPU split for missed experts**: per layer let `M` distinct missed experts with
  `r_i` rows and blob bytes `b_i`; measured `cpu_us(blob, r_i)` (AVX2 kernel cost model) and
  `bus_us = b_i / h2d_gbps` (measured link; Basalt fallback 25 GB/s; our PCIe4 x16 expected
  effective ~20–25 GB/s, probe), GPU compute `gpu_us(blob, r_i)`; disk `disk_us = b_i /
  disk_gbps`. Assign rows-largest experts first to bus/GPU until predicted CPU finish ≈ bus
  finish: bus share `s = cpu_us / (cpu_us + bus_us)` (Basalt `bus_by_rows`); all-bus when
  CPU saturated; leave disk-only misses on CPU after read (no H2D) unless rows large/prefill.
  With scratch slots limited, overflow goes CPU. Adapt split online: compare predicted
  CPU completion and `hipEventQuery(fetch_ev)`/H2D completion without blocking; adjust share
  ±0.005 (0.025 for first 24 observations), bounds [0.15, 0.95]; if DMA is idle when CPU
  finishes, increase bus share; if DMA still busy, decrease. Keep small probe on all-bus
  layers every 32nd layer to avoid freezing at boundary. This is proven Basalt mechanism;
  implement simplified version first (fixed split 0.5–0.6 then adaptive).
- **Synchronization / fences**: CPU writes to pinned/host results; GPU weighted-sum kernel
  waits on a mailbox/flag published after `std::atomic_thread_fence(release)` (or HIP
  stream wait on event from an H2D copy of a completion token); never rely on host flag
  visibility without release fence; CPU pool joins before publishing; CPU/GPU outputs in
  FP32 separate buffers; no hidden allocations in token path.

### 2.9 CPU AVX2 share feasibility (Ryzen 5 5600X)

- **Per-expert decode math**: Qwen4 expert 3×2048×512×2 = 6.29 MFLOP, blob 1.90–2.30 MB
  (2.5–3.3 FLOP/byte); DS4 3×4096×2048×2 = 50.33 MFLOP, blob 7.08 MB (7.1 FLOP/byte);
  DS41 3×5120×2304×2 = 70.78 MFLOP, blob 7.74–10.23 MB (6.9–9.1 FLOP/byte). Per-token
  expert FLOPs: Qwen4 40×8×6.29M ≈2.01 GFLOP; DS4 43×6×50.33M ≈12.99 GFLOP; DS41
  40×6×70.78M ≈16.99 GFLOP.
- **Bandwidth/compute estimates** (estimates, not measured on 5600X): 5600X practical
  memory read bandwidth ~30–40 GB/s (theoretical 51.2 GB/s; single CCD 6 cores; AVX2 FP32
  peak ~6×32×4 GHz ≈0.77 TFLOP/s, quantized dequant+kernel effective far less). Per-expert
  memory floor at 35 GB/s: Qwen4 54 µs (compute 6.29MFLOP at 100 GFLOP/s =63 µs →
  ~70–120 µs/expert realistically); DS4 202 µs memory (50.3MFLOP at 50–150 GFLOP/s =
  336–1006 µs; IQ2_XXS/Q2_K dequant heavy → likely 250–600 µs/expert); DS41 221–292 µs
  memory (70.8MFLOP at 30–100 GFLOP/s = 708–2360 µs! IQ1_M/IQ2 low-bit dot on AVX2 is the
  risk; measure per format). At 6–8 threads, these are per-expert latencies when workers
  run multiple experts in parallel; per-token CPU time scales with number of host-resident
  experts / ~6 cores.
- **Why CPU share is worth it**: for one-token experts, H2D at 20–25 GB/s costs ~80 µs
  (Qwen4), ~290–350 µs (DS4), ~390–510 µs (DS41) *plus* GPU kernel launch/compute (~10–100 µs),
  while CPU reads from host RAM at 30–40 GB/s without PCIe; for Qwen4 clearly CPU faster;
  DS4 comparable depending on AVX2 IQ kernels; DS41 may be CPU-compute-bound (if IQ kernels
  deliver <80 GFLOP/s, prefer H2D/GPU for most experts when RAM-resident, keep CPU for
  streaming disk misses to avoid extra copy). Also CPU compute and H2D share the same DRAM
  bandwidth (~40–50 GB/s combined), so splitting bytes between CPU and PCIe balances CPU
  cores against link (Basalt/Fiddler) rather than assuming both full rates simultaneously.
- **Kernel implementation**: implement block-native AVX2 kernels for Q4_K, Q5_K, Q6_K, Q8_0,
  Q5_0 (Qwen4/DS4 dense quant too), IQ1_M, IQ2_XXS, IQ2_XS, IQ2?/Q2_K (DS4 down/Q2_K, DS41).
  Use llama.cpp AVX2 block layouts/reference kernels as algorithm reference but independent
  code, exact oracles. Low-bit IQ formats need LUT tables (grid tables per block format) in
  registers/L1; T-MAC-style bit lookup (pshufb) can help but requires layout changes — do
  not repack stored GGUF; if a derived CPU-only packing is considered later, keep it an
  optional startup cache keyed by file hash (memory cost) and validate exact numerics;
  default decode directly from stored blocks. Quantize activations consistently with stored
  block formats (llama.cpp-compatible q8_1/activation quant) or FP32 dequant products;
  validate against naive FP64 oracle, report placement-rounding deltas (Basalt warns CPU vs
  GPU differ; quality report must state).
- **Threading**: 4–6 worker threads pinned to physical cores (Windows affinity masks), leave
  1–2 logical CPUs for main thread/IOCP completion and GPU submission; work-stealing queue of
  expert jobs; per-layer barrier via pool batch; avoid spawning per token; no spin in idle.
  Expose `--cpu-share` (`off|auto|0..1`), worker count, per-format cost table; auto adapts
  to measured tokens/s.

### 2.10 Prefill chunking, grouped rows, layer-window borrowing

- **Chunking**: use configurable chunk T (default 256 for DS4/DS41 first, 512 for Qwen4;
  sweep 64/128/256/512/1024). Larger T amortizes expert reads: uniform union
  `U(T)=E*(1-(1-k/E)^T)` per layer (see table below). Example: DS4 T=64 → ~146/160
  distinct experts/layer, 695 MB/token amortized across 43 layers; T=256 → ~160 experts/layer,
  190 MB/token; T=512 → 95 MB/token (all experts read once per layer). Qwen4 T=512 →
  40 MB/token; DS41 T=512 → 129 MB/token. But larger T increases workspace, KV chunk state,
  and attention compute; with our VRAM, choose largest T whose workspace + layer window fits
  without shrinking expert cache to zero. Existing engine default prefill chunk 512 (options)
  and DeepSeek41 old runtime used 64 due to streaming workspace; with dedicated workspace
  and layer window, 256–512 should fit in ~4–5 GiB VRAM budget (DS4 512 rows × hidden 4096
  × 4 streams FP32 ≈ 32 MB per buffer; even multiple buffers ~hundreds MB; Qwen4/DS41 similar
  with hidden 2048/5120). Measure workspace (latency trap allocation) and cap chunk.
- **Prefill VRAM borrowing**: during a prompt, the decode hot set is idle. Two options:
  (a) **Layer window mode** (recommended for T≥64): repurpose the `B_e` expert arena as a
  double-buffered window holding every distinct expert of the current layer (and prefetching
  next layer): layer bytes `L_l = E*s_l` (or `U(T)*s_l`, which for T≥256 is ~whole layer):
  Qwen4 0.49–0.59 GB/layer; DS4 1.13 GB/layer; DS41 1.49–1.96 GB/layer. With `B_e` 7.9 GiB
  Qwen4 holds >10 layers; DS4 3.12 GiB holds 2 layers (double buffer 2.26 GB fits);
  DS41 5.06 GiB holds 2 layers (max 3.92 GB fits). Stream each layer's needed experts from
  host RAM or disk into window slots, compute all rows grouped by expert on GPU (and/or CPU),
  reuse before overwriting; no evictions into decode cache. At prompt end, restore hot set:
  from host RAM copy into VRAM (Qwen4 all host: ~B_e bytes at 20 GB/s = 0.4 s for 8 GB! Too
  slow to refill entire cache per short prompt); hence do **not** wipe decode cache for
  short prompts. Basalt thresholds: prompts/tails <48 tokens use decode path without
  lending; >2048 borrow main-card copies; ≥4096 all slots if no homes; after prompt slots
  reopen empty and refill in routing order (costly but amortized over long prompt). On our
  slower link choose thresholds by measured break-even: e.g., borrow only when prompt token
  count × estimated per-token savings > refill bytes / H2D GB/s. Keep a protected decode
  hot subset ("homes", e.g., 25–50% of slots, or `keep_homes`) if refill cost is high; or
  let layer-window use only part of arena outside protected quotas. Present defaults:
  `--prefill-window auto|full|homes`; for Qwen4 host all experts and B_e 7.9 GiB, layer
  window inside borrowed slots + refill from host at 20 GB/s; measure. (b) Keep decode cache
  and stream prompt misses into non-evicting scratch/CPU (Basalt short prompts) for prompt
  <~64–128; avoid evicting warm decode slots.
- **Grouped rows per expert**: for each layer, build device-side list of distinct experts
  and their `(row, weight)` lists; one kernel launch (or few) over grouped experts; each
  expert weight loaded once into registers/LDS per group, applied to all its rows (GEMM with
  variable M); rows-to-expert grouping done on GPU (atomic counts/prefix or host if routing
  copied async); no per-expert launch (current runtime launches one linear op per expert and
  D2H sync per expert — this is why kernel sum is small but span is huge). For CPU share of
  prompt experts, group same: one AVX2 GEMM call per expert over its rows.
- **Short prompts/tails**: run through decode batched verify window path without borrowing
  VRAM cache (threshold tune 48–128 tokens); avoids refill and eviction overhead.
- **Union bytes table (estimate, uniform routing)**: total expert bytes per token amortized
  across whole model if every distinct expert per layer is read once for T tokens:

  | T | Qwen4 (top-8/256, avg blob) | DeepSeek4 (top-6/160) | DeepSeek41 (top-6/192) |
  |---:|---:|---:|---:|
  | 1 | 640.3 MB | 1,826.1 MB | 2,063.6 MB |
  | 16 | 510.0 MB | 1,392.4 MB | 1,643.9 MB |
  | 64 | 278.2 MB | 695.0 MB | 896.6 MB |
  | 256 | 80.0 MB | 190.2 MB | 257.9 MB |
  | 512 | 40.0 MB | 95.1 MB | 129.0 MB |
  | 1024 | 20.0 MB | 47.6 MB | 64.5 MB |

  (Exact demand bytes at T=1 from tensor sizes; T>1 assumes uniform IID top-k draws; actual
  routing skew/hash layers reduce union somewhat. DeepSeek4 layers 0–2 are hash-routed and
  near-uniform for the hash draw, which matches this bound closely there.)

### 2.11 Speculation (DSpark / MTP) interaction with the expert cache

- **Cost model**: a target verification pass with `T = 1 + drafts` rows routes to distinct
  experts per layer up to `U(T)` (table above: DS4/DS41 at T=4 ≈22.7/22.9 experts/layer vs
  6 at T=1; Qwen4 T=4 ≈30.5 vs 8). Expert bytes per pass scale with the *miss* subset of the
  union; cached copies serve multiple rows at no extra weight read. Speculation wins when:
  `time_target_pass(T) < accepted_tokens * time_target_pass(1)` including drafter cost
  (DSpark block ~1.4 ms on 5090; on our GPU plus drafter expert misses maybe 2–5+ ms) and
  acceptance length. With high miss rates to SSD/CPU, extra union experts add disk/CPU
  bytes nearly proportional to T while accepted tokens grow sublinearly (Basalt measured
  2.64/2.26/1.96 tokens/window at spec=3 depending workload; Capacity-Law T≈1.001–1.54
  under tight slots), so **default speculation off on our 12 GB card**, especially DS4/DS41
  where target pass is 100+ ms and extra disk/CPU traffic hurts; enable only when measured
  cache is mostly RAM/VRAM-resident (e.g., after a warm prompt) and workload is code/JSON/
  structured output where acceptance is high; dynamic gating:
  enable if rolling `accepted_tokens >1` expectation × measured pass-T speedup >1 with
  margin; price windows by measured round times (Basalt draft policy); report acceptance
  distribution and p50/p95.
- **Drafter budgets** (when enabled):
  - DS4 DSpark: dense 179,135,968 B + 32 hot experts (from profile/rank; 226,492,416 B)
    ≈405.6 MB VRAM dedicated; remaining 128 experts stay host RAM (ranked after target
    experts? drafter pool 1.132 GB fits host RAM; reserve ~1.13 GB host RAM if we want
    all drafter experts cached; otherwise drafter expert misses are 1 layer × top-6 =
    42.5 MB/token pass from disk/RAM; keep top-32 VRAM ~20% capacity; measure hit rate).
    Drafter KV cache small (1 stage, 5-token block, 32K window maybe); reserve under 1 GiB.
    Target verify union: T=4–6 rows per pass; include verify window scratch capacity for
    up to `min(E, 6*T)` distinct experts per layer if all misses (Qwen4 8*T).
  - Qwen4 MTP block (in GGUF): dense 59,530,240 B + MTP experts pool 855,638,016 B
    (256 × 3,342,336 B Q8_0). Enable only if spec chosen; reserve e.g. 32–64 MTP slots in
    VRAM (102–204 MiB) from expert budget (reduce target slots accordingly) or allocate from
    host RAM and CPU/stream; MTP draft pass routes 8 experts per step (26.7 MB/draft step);
    full MTP pool fits host RAM (0.797 GiB). MTP dense 59.5 MB VRAM. Basalt Qwen4 data on
    5090 all-resident: MTP 392 vs 313 conv, 529 vs 313 structured, 346 vs 313 prose; our
    spilled/host-heavy case likely less favorable; measure.
  - DS41: optional DSpark (not in the 6-shard GGUF); if added, Basalt docs say 3 stages ×128
    experts; top-32 per stage ≈2.41 GiB on 5090 for DSpark across stages; on our card that
    is impossible; keep top small subset or run drafter experts from host RAM/CPU; make
    specopt-in and budget-aware. Note Basalt DSpark profile 3×128 does not match our model
    layers (40 layers, 192 experts) unless drafter stages use 128 experts internally.
- **Rejected**: using rejected verification rows to update expert heat? Count all lookups
  for occupancy stats, but for replacement heat count only accepted rows or scale by 1/T
  (otherwise a rejected draft pollutes cache with experts used once); record both in trace.
  Also do not prefetch drafter experts speculatively beyond fixed top-32.

### 2.12 Recommended options / telemetry hooks

Expose (auto by default, explicit override for experiments):
`--vram-expert-cache auto|<MiB>` (separate from dense; log dense/workspace/KV/reserve/derived),
`--host-expert-cache auto|<MiB>`, `--ram-reserve-mib` (default 6144 Windows), `--vram-reserve-mib`
(default 700 Windows), `--expert-io auto|buffered|direct`, `--expert-io-queue N` (default 8),
`--expert-policy decayed-lfu|lru|lfu|least-stale`, `--victim-half-life N` (256),
`--admit-margin N` (2), `--claims-per-row N` (128 or 16), `--expert-scratch-slots N` (2+),
`--prefill-chunk T`, `--prefill-window auto|full|homes|none`, `--cpu-share off|auto|0..1`,
`--expert-profile FILE`, `--expert-profile-save FILE`, `--ple-page-cache-mib` (Qwen4 64,
DS41 128), `--spec`/drafter expert count, `--trace` existing traps. Always compile trace in
and show per-layer counters; trace-on/off floor target ≤1–2%.

---

## 3. Default budgets and expected traffic/latency for 12 GB VRAM + 48 GB RAM

### 3.1 Hardware assumptions used for budgets (estimates; probe before accepting)

| Quantity | Value used | Basis |
|---|---:|---|
| Usable VRAM `U` after driver/desktop/WDDM | 11.25 GiB | 12 GiB nominal minus ~0.75 GiB driver/desktop; measure `hipMemGetInfo` free at start. Basalt uses 700 MiB reserve on Qwen4 Windows/WSL2 |
| VRAM reserve for graphs/scratch/head | 700 MiB (0.684 GiB) | Basalt Qwen4 Windows default; floor 256 MiB |
| Workspace + KV allowance (small context) | 0.25 GiB | 8K context Qwen4 int8 KV ≈0.09 GiB + workspace; scales with `max_context` (128K ≈1.47 GiB Qwen4) and chunk |
| Host physical RAM visible | 47.8 GiB | 48 GiB kit; if `GlobalMemoryStatusEx` reads 44.7 GiB, subtract 3.1 GiB from host cache |
| OS floor / RAM reserve | 6 GiB | Windows 11 desktop + browser/other apps; `--ram-reserve-mib 6144`; Basalt default 2048 Linux, 2560 conversation cache min free |
| Pinned staging + page cache + host misc | 1 GiB | 256–512 MiB staging ring + 64–256 MiB PLE/Engram page cache + buffers |
| Host expert cache available | 40.8 GiB | `47.8 - 6 - 1`; if 44.7 visible → 37.7 GiB |
| GPU VRAM bandwidth effective | 250–320 GB/s | Theoretical 384 GB/s; stream kernels ~70–85% (estimate; measure) |
| H2D PCIe effective | 20–25 GB/s | PCIe 4.0 x16 theoretical 31.5 GB/s; Basalt fallback 25 GB/s; probe (`h2d_gbps` in Basalt) |
| CPU RAM read + decode effective | 20–35 GB/s aggregate | DDR4-3200 dual-channel 51.2 GB/s theoretical; 6 cores Zen3 dequant limits; measure per format |
| NVMe random-large read | 2.5–4.0 GB/s QD8 | Capacity-law O_DIRECT QD8 2.35 GB/s on WSL2/VHDX; native NTFS + our SSD may be 2.5–4+; measure QD1..32. Sequential may be 5–7 GB/s |
| CPU AVX2 effective quant GEMV | 30–150 GFLOP/s depending format | Estimate; Qwen4 Q4_K/Q5_K higher, DS41 IQ1_M/IQ2 likely lower; measure µs/expert |

### 3.2 Exact model sizes (from GGUF headers)

| Model | Params/config | Expert pool | Per-expert blob | Dense per decode token* | Expert demand/token (all misses) | Disk-only table |
|---|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B-Uncensored Q4_K_M** | 40+1 blocks, 256 exp top-8, H=2048, FF=512 | main 20,489,175,040 B (19.082 GiB) + MTP 855,638,016 B (0.797 GiB) = 21,344,813,056 B (19.879 GiB) | 1,900,544 B (30 layers); 2,301,952 B (10); 3,342,336 B (MTP) | 2,540,704,256 B (2.366 GiB) main incl. head; +59,530,240 B MTP | 640,286,720 B (610.5 MiB) | PLE 14,080,315,392 B (13.113 GiB) Q5_0, 88 B/row, ~16 rows/tok (1,408 B payload) |
| **DeepSeek-V4-Flash K160** | 43 blocks, 160 exp top-6, H=4096, FF=2048, hash first 3 | 48,695,869,440 B (45.352 GiB) | 7,077,888 B (6.75 MiB): IQ2_XXS gate/up 2,162,688 each + Q2_K down 2,752,512 | 7,708,491,100 B (7.179 GiB) incl. output head 562,626,560 and shared 1,149,763,584 | 1,826,095,104 B (1.701 GiB) | token_embd 1,059,061,760 B (0.986 GiB; row 8,192 B) disk-backed |
| **DeepSeek-V4.1-Flash-Coder IQ2_XXS** | 40 blocks, 192 exp top-6, H=5120, FF=2304, mixed IQ1_M/IQ2_XXS/IQ2_XS | 66,036,695,040 B (61.501 GiB) | 7,741,440–10,229,760 B, avg 8,598,528 B (8.20 MiB) | 5,625,958,848 B (5.240 GiB) incl. output 455,065,600, engram_kv 216,268,800 | 2,063,646,720 B (1.922 GiB) | Engram 110,595,290,400 B (103.000 GiB) IQ4_NL, 144 B/row, 48 rows/tok (6,912 B payload) |

\* Dense per decode token excludes token_embd lookup row (2–8 KB) because it is read from
disk/host; includes output head (applied once per token/verify pass) and all layer dense
weights/shared experts. In speculative verify with T rows, output head/shared/dense weights
are read once per pass and reused for T rows (GEMM), so dense bytes per accepted token drops
roughly by T while expert union grows; at T=1 the table is per token.

> Note on Qwen4 PLE: both shard 1 (offset 544,833,536) and shard 2 (offset 0) contain the
> same 14,080,315,392-byte `per_layer_token_embd.weight` tensor. Confirm which copy is
> authoritative for the runtime; either way it must be disk-only (never mapped into RAM as a
> whole) and read by bounded page cache.

### 3.3 Default budget formulas (applied at start)

```
dense_resident = sum(selected dense VRAM tensors)   # includes output head, excludes token_embd
kv_ws          = measured/estimated state+KVs+workspace(max_context, chunk)
vram_reserve   = 700 MiB (Windows; floor 256 MiB)
B_e (VRAM expert bytes) = hipMemGetInfo().free_at_start - dense_resident - kv_ws - vram_reserve - drafter_vram
if B_e >= expert_pool_bytes: all experts VRAM (not our models); else per-layer q_l quotas via §2.3
host_cache_target = min(expert_pool_bytes, max(0, TotalPhys - OS_floor - engine_host_fixed))
# for disjoint VRAM/RAM when pool > host+VRAM: host holds next hottest after VRAM slots
```

For Qwen4 host target = expert_pool (all fits); pinned staging ~256 MiB; page cache 64 MiB.
For DS4/DS41 pinned staging ~256–300 MiB (24–32 slots; DS41 max blob 10.23 MB → 24 slots
≈246 MB; use 300 MiB), page cache 128–256 MiB. Total pinned ≤1 GiB, far below 45% cap
(21.6 GiB) and 50% shared-memory policy; keep pageable rest.

### 3.4 Concrete default budgets (using §3.1 assumptions, 47.8 GiB visible RAM)

| Model | Dense VRAM (GiB) | Expert VRAM budget (GiB) | VRAM slots total / per layer | Host cache (GiB) | Host experts / fraction | Distinct cached (VRAM+RAM) | On disk (experts, GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4 (no MTP)** | 2.366 | 7.934 | 4,257 / 106.4/layer (41.6% of 256) | 19.879 (all incl. MTP if present) | 10,240 main (+256 MTP) = 100% | 100% | 0 (after first touch; PLE always disk) |
| **DeepSeek4** | 7.179 | 3.121 | 473 / 11.0/layer (6.9% of 160) | 40.80 | 6,189 / 90.0% | 6,662 / 96.8% | 218 experts, 1.44 GiB (3.2%) |
| **DeepSeek41** | 5.240 | 5.060 | 631 / 15.8/layer (8.2% of 192) | 40.80 | 5,094 / 66.3% | 5,725 / 74.5% | 1,955 experts, 15.66 GiB (25.5%) |

If the machine only exposes 37.7 GiB host (48×10^9 B reading): DS4 host 5,718 experts
(83.1%), distinct 90.0%, disk 10.0% (4.65 GiB); DS41 host 4,708 (61.3%), distinct 69.5%,
disk 30.5% (18.74 GiB). Qwen4 still fits all experts (19.879 GiB) in both cases.

Notes:
- DS4 embedding disk-backed saved 0.986 GiB compared to pinning token_embd: VRAM expert
  budget without that choice would be 2.135 GiB → 324 slots (7.5/layer). With it: 473 slots;
  compare +149 slots worth ~0.986 GiB of expert cache vs row lookup ~8 KB/token.
- Add drafter reserves if enabled: DS4 DSpark ~0.378 GiB VRAM (dense+32 experts) reducing
  B_e to 2.74 GiB (~419 slots, 9.7/layer) and ~0.4 GiB host staging; Qwen4 MTP dense
  0.055 GiB + 32–64 MTP slots 0.10–0.20 GiB VRAM, host 0.797 GiB for MTP pool if fully
  cached (fits in spare RAM).
- Larger `max_context` shrinks expert VRAM: Qwen4 int8 KV 128K ≈1.44 GiB reduces B_e to
  ~6.49 GiB (~87 slots/layer); DS4 unknown exact (measure); DS41 1M fp8 ~0.9–0.97 GiB
  reduces ~111–120 slots. Reserve KV before sizing expert slots or make context elastic.

### 3.5 Expected per-token traffic and latency (estimates with stated hit models)

Let `D` = all-miss expert bytes/token from §3.2, `f_V`, `f_H`, `f_D` routed-byte fractions
served from VRAM, host RAM (CPU or H2D), and disk. `f_V+f_H+f_D=1` under uniform routing
`f_V=q_V/N_E`, `f_H=q_H/N_E`, `f_D=1-f_V-f_H` for disjoint sets. Measure actual fractions
with traces; Qwen4 62-pos probe suggests profile-ranked sets hit much higher than uniform
capacity fraction (power-law skew), so the uniform case is a conservative lower bound for
hit rate/traffic and optimistic for latency.

**Qwen4** (no MTP, warm; D=640.3 MB):
- Caches: VRAM 4,257 slots (41.6% capacity, hottest ranked), host all experts (19.879 GiB).
  With Qwen4 62-position static profile probe, top-106/layer captured 99.7% mean routed hits
  (min 94.8%); top-64 (25%) 92.6%; top-32 74.2%; top-16 53.9%; top-8 36.7%. If live cache
  achieves even 60–95% VRAM hit rate (rank/profile adaptation), traffic:
  - VRAM experts `0.60–0.95 × 640.3=384–608 MB` read from GDDR at 250–320 GB/s → 1.2–2.4 ms.
  - Host RAM experts (rest 5–40% = 32–256 MB) via CPU AVX2 and/or H2D: at 20–35 GB/s →
    0.9–12.8 ms; CPU FLOPs for host experts 8×40×f_H: at 100% host (320 experts) 2.01 GFLOP;
    at 40% host (128 experts) 0.80 GFLOP → 11 ms at 70 GFLOP/s, 5 ms at 150 GFLOP/s; at 5%
    host negligible.
  - Disk: 0 after warm (all experts in host RAM); first-touch reads 240 MB–21 GB depending
    prompt; PLE page reads 16 rows × 4 KB = 64 KB/token page traffic from engine cache; cold
    pages 1–2 ms/token at most, mostly cached.
- Dense per token 2.54 GB (or 2.60 GB with MTP; MTP draft adds 59.5 MB dense + 8×3.34 MB
  =26.7 MB expert per draft step): at 250–320 GB/s → **7.9–10.2 ms** (main), +MTP
  2.7–4.7 ms per draft pass if enabled.
- **Total estimate (main, T=1, no spec): ~12–25 ms/token → 40–80 tok/s** if GPU kernels
  reach 250+ GB/s effective and CPU/sync overhead per layer is low; **practical early
  range 20–50 tok/s** because 40 layers × launches/syncs/attention/GDN overhead add several
  ms; if profile hit rate is poor (e.g., 50% host) CPU compute may add 10–15 ms → ~20–30
  tok/s. Dense-only floor 8.1 ms (123 tok/s). Compare current engine has no Qwen4 path yet;
  Basalt 5090 all-resident 313 tok/s decode with drafting off (392 conversation / 529
  structured / 346 prose with MTP; 445/1080/369 with DFlash2), 5090 has ~4–5x our bandwidth
  and tensor cores, so 20–60 tok/s is plausible but must be measured. Prefill:
  2.0 GFLOP/token active experts + dense compute; at chunk 512 expert union traffic
  40 MB/token amortized from host RAM/H2D (≈1.5–2 ms/token at 20–25 GB/s) and compute
  ~2–5 ms/token at 1–3 TFLOP/s effective → **estimate 100–300 tok/s prefill** (host RAM
  bandwidth/compute bound; GPU kernel efficiency dominant), much better than current
  no-support baseline.

**DeepSeek4** (T=1, D=1,826.1 MB, dense 7.708 GB):
- Uniform disjoint cache fractions: f_V=6.9% (125.5 MB), f_H=90.0% (1,642.7 MB), f_D=3.2%
  (57.9 MB).
  - VRAM expert read 126 MB / 300 GB/s = 0.4 ms.
  - Disk 57.9 MB at 2.5–4 GB/s = **14–23 ms** (uniform; if profile skew means cached 96.8%
    experts cover >99% of routes, disk could fall to <20 MB/token → 5–8 ms; if cold 3.2% of
    experts receive 2–4% of routes → 36–73 MB → 9–29 ms). Disk I/O can overlap CPU/GPU.
  - Host RAM 1.64 GB/token. CPU experts 232×50.3 MFLOP = 11.68 GFLOP; at 50/100/150
    GFLOP/s that is 234/117/78 ms if all on CPU, and effective CPU bandwidth is
    `rate_GF/s / 7.111 FLOP/byte` = 7.0/14.1/21.1 GB/s. H2D-only is 1.64 GB at 20–25 GB/s
    = **66–82 ms**. Splitting bytes between CPU and H2D concurrently gives combined throughput
    `cpu_GB/s + h2d_GB/s` (bounded by ~40–50 GB/s DRAM): time = 1.64 GB / (cpu_GB/s + 22)
    ≈ **38 ms** at 150 GFLOP/s CPU, **46 ms** at 100 GFLOP/s, **57 ms** at 50 GFLOP/s
    (CPU share x = cpu_GB/s/(cpu_GB/s+22) ≈ 0.49/0.39/0.24). GPU dense per token is
    7.71 GB / 300 GB/s = **25.7 ms** (plus attention/kernel overhead; ~35–39 ms at
    200–220 GB/s). Per-layer dependency: attention projections before routing depend on the
    previous layer's combined expert output, so dense attention (~0.4–0.6 ms/layer) and
    routed experts (~0.9–1.5 ms/layer total across CPU+H2D) serialize across layers, while
    shared-expert/GPU resident expert work overlaps CPU experts within a layer. Total rough:
    26–39 ms dense + 38–63 ms host experts + ~14–23 ms disk overlapped with expert movement
    (3.2% cold; uniform) + launch/sync overhead → ~75–130 ms/token → **~6–12 tok/s**.
  - **Expected DeepSeek4 decode estimate: ~6–12 tok/s** depending on AVX2 IQ2_XXS/Q2_K
    throughput (the dominant unknown), effective H2D, and routing skew; dense GPU floor
    25.7 ms → ceiling ~39 tok/s. Without CPU share (H2D all host experts): 82 ms + dense
    26–39 ms + disk overlap ≈110–140 ms → ~7–9 tok/s upper; CPU share helps when AVX2
    reaches ≥80 GFLOP/s. If profile skew lets cached experts cover >99% of routes, disk
    drops below <20 MB/token (5–8 ms) and the estimate moves toward the upper end; if cold
    experts are routed more often, disk 36–73 MB/token adds 9–29 ms. Prefill estimate:
    chunk 512, all 160 experts/layer union = 48.7 GB/chunk = 95 MB/token; only 3.2% (disk
    fraction) cold experts need disk: 1.56 GB/chunk = 3.05 MB/token → at 3 GB/s ~1 ms/token
    (if experts are otherwise cached); host traffic 45.8 GB/chunk = 89.5 MB/token via
    H2D/CPU at effective 18–30 GB/s = 3–5 ms/token; dense weights read once per chunk per
    layer (7.7 GB/512=15 MB/token); compute ~25–35 GFLOP/token at 3–8 TFLOP/s effective =
    3–9 ms/token; **prefill estimate 50–150 tok/s at chunk 512**. Smaller chunks raise
    transfer per token: chunk 64 has union 695 MB/token amortized → at 20–35 GB/s that alone
    is 20–35 ms/token → typically ~25–40 tok/s; chunk 256 has 190 MB/token → ~9–11 ms
    transfer. Large chunks clearly matter for DS4/DS41.

**DeepSeek41** (T=1, D=2,063.6 MB, dense 5.626 GB):
- Uniform disjoint cache fractions: f_V=8.2% (169.6 MB), f_H=66.3% (1,368.8 MB), f_D=25.5%
  (525.3 MB).
  - VRAM 170 MB / 300 GB/s = 0.6 ms (per-layer slot padding may reduce slots slightly).
  - Disk 525 MB/token at 2.5–4 GB/s = **131–210 ms** (uniform). With profile skew, coldest
    25% experts might receive less than 25% of routes; if they receive 8–15% → 165–310 MB →
    41–124 ms; if they receive >25% (anti-skew cold) worse. This is the biggest unknown; a
    62-pos-like probe for DS41 would show top-15/layer (8%) hit fraction; if similar to
    Qwen4 (top-8/256=3.1%→36.7%), top-16/192=8.3% might capture ~45–55% hits, meaning
    VRAM alone could cut expert traffic dramatically; however DS41 IQ1_M/IQ2 mixed and top-6
    may be less skewed; measure.
  - Host RAM 1.37 GB/token: CPU experts 159×70.8MFLOP = 11.27 GFLOP; at 30/50/100 GFLOP/s =
    **376/225/113 ms** (IQ1_M/IQ2 AVX2 decode is heavy; if kernels achieve 100+ GFLOP/s,
    H2D/CPU split: H2D 1.37GB/22GB/s=62ms; balance CPU compute-limited rate 100/70.8=1.41
    expert/ms ×8.6MB = 12.2 GB/s vs H2D 22 GB/s → CPU share ~36%, time ~38 ms; at
    50 GFLOP/s (6.1GB/s) CPU share 22%, time ~85 ms; at 30 GFLOP/s time ~140 ms). H2D-only
    path: 62 ms + GPU compute ~11.27GFLOP at 5–10 TFLOP/s =1–2 ms + launch; so if CPU
    kernels are slow, using GPU for RAM-resident experts (H2D) is better than CPU, leaving
    CPU only for disk-miss experts (staging immediately computed on CPU while GPU handles
    resident; disk 525MB also CPU-compute 25% experts×70.8MFLOP=3.4 GFLOP at 50GFLOP/s=68ms
    overlaps disk 131–210ms). Thus DeepSeek41 likely should default to **GPU compute for
    VRAM+RAM-resident experts via grouped H2D (or CPU only if measured cpu_us beats bus_us)**,
    because CPU IQ1/IQ2 decode could be slower than PCIe.
  - GPU dense 5.626 GB / 300 GB/s = **18.8 ms**; plus attention/indexer/Engram row reads
    and kernel overhead; dense floor ~60 tok/s but experts dominate.
- **Expected DeepSeek41 decode estimate: ~2.5–7 tok/s** with uniform/skewed profile; bottleneck
  disk 130–210 ms (uniform) or 40–124 ms (skew) + host RAM movement 40–100 ms + dense 20 ms,
  overlapping CPU/I/O/GPU → 150–350 ms/token. If trace shows strong skew and disk drops to
  ~100–200 MB/token and AVX2 IQ kernels are decent, ~5–8 tok/s; if disk is ~2 GB/s and CPU IQ
  slow, 1.5–3 tok/s. Current old runtime measured ~0.54 tok/s decode (1.84 s/token) with
  2 GiB tile cache/mmap staging; 4–10x improvement should come from RAM cache + grouped
  layers + direct IOCP + CPU/GPU overlap. Prefill estimate chunk 512, union all 192/layer =
  66.0 GB/chunk =129 MB/token; cold 25.5% on disk =16.8 GB/chunk=32.9 MB/token → at 3 GB/s
  11 ms/token; host warm 92 MB/token via H2D 20–25 GB/s =3.7–4.6 ms/token; compute active
  experts ~17 GFLOP/token at 3–6 TFLOP/s =3–6 ms/token; dense weights amortized 5.6GB/512=
  11 MB/token; **prefill estimate ~25–60 tok/s** at chunk 512; chunk 256 has 2x disk/token
  (~65 MB/token →22 ms) → ~15–40 tok/s; chunk 1024 ~12–30? (disk 16.5MB/token=5.5ms, but
  workspace bigger) → maybe 40–80 tok/s if workspace fits. Old runtime measured 2.2 tok/s
  on 271-token prompt → 10–25x improvement plausible from batching/coalescing/grouping.
  Engram rows: 48 rows/token × 4KB page reads; with 128–256 MiB engine page cache and I/O
  overlapped, adds ~0–2 ms/token when cached; cold 48 random 4KB reads/token at ~2–4 GB/s
  effective small-IO (could be 0.1–1 ms aggregated at QD>1) — small compared to experts but
  measure random 4KB latency separately; don't let buffered page cache steal 20+ GB.

**Prefill / decode baseline and summary table**:

| Model | Current measured | Estimated target (this design) | Main limits |
|---|---:|---:|---|
| Qwen4 (no current runtime) | n/a | decode 20–60 tok/s (optimistic up to 80 with near-100% VRAM hits); prefill 100–300 tok/s | GPU dense bandwidth 2.54 GB/token → 8 ms floor; kernel/sync efficiency; profile hit rate |
| DeepSeek4 | n/a | decode 6–12 tok/s (dense floor 25.7 ms → ≤39 tok/s); prefill 50–150 tok/s (chunk 512) | CPU IQ2/Q2 AVX2 throughput vs H2D; dense 7.7 GB/token; disk 58 MB uniform / less skew; per-layer barriers |
| DeepSeek41 | 0.54 tok/s decode, 2.2 tok/s prefill (271 tok) on old runtime, 2048 MiB cache | decode 2.5–7 tok/s (skew could push higher); prefill 25–60 tok/s chunk 512 | disk 525 MB uniform (skew dependent); host movement 1.37 GB; IQ1/IQ2 CPU decode; 18.8 ms dense floor |

All target numbers are estimates to be validated by the §4 experiments; do not report them
as measured.

---

## 4. Measurable experiment plan and risks

### 4.1 Correctness and contract baseline (before performance work)

- Keep as-stored weights and exact routing (no route-prior/tail-skip/skipping/low-precision
  substitution/expert deferral). For every kernel route (VRAM grouped expert, H2D scratch,
  RAM CPU per format, disk staging CPU) validate against an independent FP64 oracle on
  synthetic and real model shapes; record max abs/rel error/KLD of final logits and greedy
  token agreement vs oracle; report that placement changes rounding (Basalt documents
  KLD 0.01 CPU-vs-GPU expert on its pack and that outputs can change with RAM tier size).
- Unit-test I/O alignment: extents with offsets mod 4096 = 0,128,…,3840 and lengths
  non-multiple of 4K; verify prefix/suffix copied exactly; test both `NO_BUFFERING` and
  buffered fallback; fault injection (short read, truncated file, canceled request) leaves
  staging ring consistent and no slot published before full payload; verify by reading back
  a slot and comparing bytes (Basalt `verify_slot` lesson: a wrong slot table produces
  plausible tokens).
- Deterministic policy tests: synthetic router id streams driving quotas, decay halving,
  admission margin, claims cap, scratch no-evict, profile save/load; exact expected hit/miss
  counts; replay determinism given same trace/profile.
- Existing dense qwen35 regression suite must stay green; dense path untouched.

### 4.2 Phase 0 — microbenchmarks (no end-to-end claims yet)

1. **Disk random-read matrix**: per shard drive (C: DS41, E: Qwen4/DS4), read expert-sized
   extents (real offsets from headers, realistic 3-extent expert requests), modes
   `{buffered overlapped, NO_BUFFERING overlapped, buffered sync read_at, mmap fault}`,
   QD `{1,2,4,8,16,32}`, coalesced runs `{single expert, 2,4,8 consecutive, full tensor}`,
   record GB/s, IOPS, p50/p95 latency, CPU utilization, NTFS cache state (cold vs warm).
   Expect unbuffered QD8 ~2–4 GB/s (capacity-law anchor 2.35 GB/s); record exact numbers
   into performance anchors doc (per local rule: full instrumentation).
2. **Pinned memory / H2D**: probe `hipHostRegister`/pinned allocation limits, large pages
   availability, WDDM page-table/free-VRAM cost of pinning X MiB (test 0.25/0.5/1/2/4/8/16
   GiB slices), H2D copy GB/s vs transfer size (0.5–16 MB) and concurrency (1,2,4 streams),
   D2H routing record latency, event sync latency per layer; pinned vs pageable H2D.
   Record actual caps/backing; never assume CUDA numbers.
3. **CPU AVX2 expert kernels**: per format (Q4_K, Q5_K, Q6_K, Q8_0, Q5_0, Q2_K, IQ2_XXS,
   IQ2_XS, IQ1_M) time for one expert (M=1, grouped M=8/16/64/256 rows) on 1 thread and
   6 threads; measure GB/s, GFLOP/s, µs/expert; compare with GPU grouped expert kernel
   (resident VRAM) time and H2D time; build `cpu_us_expert[fmt][rows]`, `gpu_us_expert`,
   `h2d_us`. This establishes whether DS4/DS41 CPU share is compute- or bandwidth-bound.
4. **GPU grouped expert kernel and dense stream**: current baseline `linear.ggml` per-expert
   measured 3.06 GB/s kernel bandwidth in old trace; target grouped kernel effective
   GB/s on 1, 6–24 distinct experts × 1..512 rows, LDS ≤64 KiB, wave32; measure dense
   trunk achievable GB/s at T=1 and T=512 (roofline anchor). Trace dispatch/memory/sync traps.
5. **PLE/Engram page reads**: 16/48 random 4KB unbuffered reads with QD 1..16 vs buffered
   OS-cache reads; measure page-cache cache-hit/miss cost and memory growth; select engine
   page cache sizes (64/128/256 MiB).
6. **Trace floor**: trace on/off identical runs ≤1–2% overhead; fix trace slot/data
   collection so long decode doesn't grow unbounded per run.

### 4.3 Phase 1 — trace capture + offline replay (fast policy sweeps)

- Add compact routing trace dump (per forward pass: model step id, layer, token row index,
  top-k expert ids, router weights, accepted flag if spec; optional per-layer hidden norm).
  Capture for each model on representative prompts: short chat (~200 tok), long chat/
  agentic code (~2K–8K), structured/JSON output (~2K), reasoning/code generation from
  several seeds/prompts (~50–200 generated tokens each); keep teacher-forced context of
  real generated tokens to study decode routing; also capture prefill routing at chunks
  64/256/512. Confirm routing is independent of expert placement/cache (lossy flags off);
  note logits may fork due to CPU/GPU rounding, so final live A/B required.
- Offline simulator (Python/C++, fast) of two-level cache with exact per-layer sizes,
  quota rules, policies: LRU, LFU-aging, decayed-LFU (half-lives 64/128/256/512), Least-Stale
  (stale/current queues), hybrid recency+frequency (OREO/ARC-like or FlashMoE-style score
  without learned weights), Belady oracle (per-layer and full), admission margins
  {0,1,2,4}, quota weights {uniform, profile/demand, greedy frequency-per-byte}, prefetch
  {none, gate-based next-layer oracle/actual, layer-window prefill}, spec window T
  {1,2,3,4,6} with union bytes. Outputs per config: VRAM hit %, host hit %, disk expert
  bytes/token, H2D bytes/token, CPU-GFLOP/token, per-layer cold-miss burst, predicted
  latency using Phase 0 measured costs with confidence intervals. Compute per-layer-quota
  vs global shared cache, and Qwen4 62-pos probe as sanity check (top-q curve).
- Gate: choose default policy/half-life/margin/quota weights and spec threshold that
  minimize predicted median and p95 decode time, not just hit rate; report the full sweep
  and rejected configurations (policy can be workload-dependent; keep deterministic and
  bounded).

### 4.4 Phase 2 — live end-to-end A/B (once implementation exists)

- Implement minimal **Tier v1**: exact expert slots + per-layer quotas + unbuffered IOCP
  ring + host RAM cache (LRU then decayed-LFU) + grouped decode kernel + GPU dense; CPU share
  off; spec off. Verify correctness vs old runtime and oracle subset; then add CPU share,
  scratch, prefill window, profile seeding, adaptive swaps, spec in separate increments.
- A/B vs baseline (old streaming runtime with existing 1 MiB tile cache / 2 GiB setting)
  on fixed model/workloads; interleaved rounds, warm process, identical binaries for
  baseline+patch, 20 rounds×5 reps or until CI tight; fixed seeds/temperature; report median
  of per-run medians, spread/worst run, exact noise floor from identical-binary interleave;
  correctness outputs compared (greedy tokens may differ by placement; report layerwise/logit
  deltas vs FP64 and old-vs-new agreement where same placement).
- Sweeps (each one variable at a time plus combined defaults): VRAM expert budget
  {1,2,4,6,8 GiB / auto}, host cache {0,8,16,24,32,40 GiB/auto}, IO mode buffered vs
  unbuffered & QD, chunk {32,64,128,256,512,1024}, prefill window {off, homes, full},
  CPU share {off,0.25,0.5,0.75,auto}, policy variants, profile seeded vs unseeded, adaptive
  cadence/swaps, spec {off, DSpark/MTP 2/3/6, drafter experts 32/all}.
- Metrics: prefill tok/s, TTFT, decode tok/s (includes inter-token p50/p95/p99), total
  tokens/s; trace traps: per-layer device span, kernel sum, idle gaps, launch count,
  disk bytes/read latency/QD, H2D bytes/GBps/time, pinned ring waits, hit/miss/eviction/
  promotion counts per layer, CPU vs GPU expert counts/ms, CPU utilization, peak RAM
  working set/page faults (Windows task manager/perf counters), free VRAM minimum;
  placement-dependent accuracy (KLD/PPL on fixed chunks vs FP64/old). Storage-policy proof:
  dense tensors never read from disk during decode (trace read offsets vs dense extents).
- Gates: decode/prefill must beat baseline in interleaved medians beyond noise; no
  unexplained per-op regression >max(variance,5%); no hidden syncs/allocations on token
  path (trace traps); memory budgets never exceed configured; correctness gates pass;
  record negative results (e.g., if Least-Stale doesn't beat decayed-LFU, or if prefill
  window borrow costs more than it saves at short prompts, preserve finding and adjust
  defaults with thresholds).

### 4.5 Risks and mitigations

| Risk | Evidence / why | Mitigation / test |
|---|---|---|
| WDDM per-layer D2H routing sync costs tens of ms and serializes queue | Basalt stream.cpp reports ~32 ms per-layer host readback cost on Windows/WSL2; current runtime has per-expert syncs | async pinned ring copy + event; keep GPU-only path for resident experts; measure; auto-disable CPU share if sync break-even fails |
| Pinned memory cap / page tables / commit | Basalt auto-caps pinned at 45% RAM; MS WDDM shared-memory 50% physical RAM; driver tracking; registration failures under WDDM (#297) | pageable host cache; pinned ≤1–2 GiB staging; probe HIP/WDDM pin limits/free VRAM cost; sliced registration fallback; report actual backing |
| Pageable host cache trimmed to pagefile | 19–41 GiB anonymous memory + OS cache growth (PLE 14 GB / Engram 103 GB buffered reads) | unbuffered dense/expert/table reads; bounded engine page cache; OS floor 6 GiB; optional pin hottest subset; monitor hard faults |
| NTFS unbuffered read serialization / alignment | Basalt notes NTFS serializes unbuffered reads; MS alignment rules; capacity-law QD8 benefit | multiple overlapped handles/IOCP; aligned staging; A/B buffered/direct; QD sweep; sector-aware rounding |
| mmap page-fault collapse for streaming | capacity-law mmap QD1 0.064 GB/s vs O_DIRECT 1.856 GB/s | remove MappedFile fault path from expert/dense streaming; keep mapping only as fallback/row lookup |
| Disk throughput below estimate / 4 KB random Engram reads | consumer NVMe varies; 48 random 4 KB reads/token can cost more than bytes suggest | measure QD1..32 and random 4 KB; engine page cache; coalesce prefill; consider batching Engram rows; do not pin 103 GB |
| CPU AVX2 IQ decode too slow | 5600X 6 cores, no AVX-512/AMX; DS41 IQ1_M/IQ2 70.8 MFLOP/expert + dequant; T-MAC needs repack | measure µs/expert in Phase 0; adaptive CPU vs H2D split; use GPU for RAM experts if CPU slower; optimize block-native kernels; never assume AVX-512 numbers |
| DRAM bandwidth shared by CPU compute and PCIe DMA | both read host cache/pinned buffers; combined ≤40–50 GB/s | cost-based split; avoid double copies (staging→host slot→pinned→VRAM); DMA directly from staging when not admitted; profile memory bus |
| Required cache capacity not met → disk thrash / low hit | DS41 disk 25.5% uniform / DS4 3.2%; if profile skew weak, worse | per-layer quotas + profile seeding + adaptive swaps; trace-guided budgets; report hit/traffic; no learned policy default until verified |
| Speculation adds union experts and disk/CPU traffic | Capacity-Law U(4)=18.98 vs 16 slots; Basalt all-128 drafter dropped 82.6→56.4 tok/s; SpecMD/Bevy prefetch harms | default spec off; small fixed drafter VRAM (top-32); enable only with measured acceptance and warm cache; price per draft window dynamically |
| Placement rounding changes outputs | Basalt docs: different RAM tier size changes text; CPU-vs-GPU KLD 0.01 | fixed combine order; oracle/accuracy report per placement; deterministic seeds/policies; document outputs depend on tier size; don't claim bitwise parity across tiers |
| Prefill borrowing evicts decode cache / refill costs | Basalt gives back slots for >2048/4096 prompt; short prompts avoid lending | threshold by break-even; keep protected hot subset or layer window only in unprotected slots; refill from host RAM async; measure short and long prompts |
| Hallucinated/overfit performance numbers | many 2026 papers use different GPUs, RAM, SSDs (5090/PCIe5/960X/Sapphire Rapids) or repacked formats; some secondary summaries conflict | report measured vs estimate; reproduce microbenchmarks; only claim our own A/B; record hardware/commands/results and negative results |
| Concurrency (future multi-slot) cache pressure | APRO-MoE/ Diff-MoE/Bevy: concurrent requests evict each other; cache must hold union or runahead deadlocks | design per-slot/pinned reference counts now; runahead/batching later; test union capacity for up to `max_running` before enabling |
| Windows driver/OS variability | WDDM page-device-memory below 256 MiB reserve; driver updates change behavior | keep ≥256–700 MiB VRAM reserve; log `hipMemGetInfo`; fail clear on insufficient slots; test with other desktop apps running |
| GPU kernel efficiency much lower than roofline (current 3.06 GB/s trace) | current runtime launches per-expert linear ops; RDNA2 wave32 / LDS / dequant limits | grouped kernels, LDS ≤64 KiB, wave32 `V_DOT` paths, microbench before integration; no claim until measured |
| PLE duplicate tensor confusion (shard1 and shard2) | header inspection shows same 14.08 GB tensor in both files | verify loader tensor resolution; stream from shard2 as intended; never load both copies |

### 4.6 Open decisions to settle with Phase 0/1 data

1. Actual GB/s and latency of our NVMe on C: (DS41) and E: (Qwen4/DS4) at expert-sized
   unbuffered reads, QD sweep, and whether NTFS serializes our unbuffered IOCP handles.
2. Actual HIP/WDDM pinned cap, large-page availability, and VRAM page-table cost of pinned
   buffers on RX 6700 XT / ROCm 10.x (do not assume CUDA Basalt numbers).
3. Per-format AVX2 µs/expert for DS4 IQ2_XXS/Q2_K and DS41 IQ1_M/IQ2_XXS/IQ2_XS: determines
   whether CPU share is compute-bound and how much H2D vs CPU split to use.
4. Real routing skew for DeepSeek4/DeepSeek41 traces: whether VRAM 11–16 slots/layer hits
   ~30–50% (Qwen4 probe suggests strong skew) or only ~7–8% (uniform); this changes disk
   traffic by several times.
5. Actual per-token dense kernel throughput on RDNA2 (2.5–7.7 GB/token floor), including
   output head and shared experts, attention/GDN/QSA overhead per layer.
6. WDDM routing D2H latency per layer when overlapped with GPU work: CPU share viability.
7. Whether `qwen4exp-40x256.prof` matches our Qwen4 GGUF enough to seed (layer/experts
   geometry matches; quant/behavior may differ) — measure live top-q traces vs profile.

---

## Appendix A — DeepSeek-V4.1-Flash IQ2_XXS per-layer expert geometry (measured from shards)

All layers have 192 experts; `blob` is gate+up+down bytes per expert. Slot size in VRAM/RAM
should be `align_up(blob, 4096)` (per-projection 2,048 B alignments noted).

| Layer | gate type/bytes | up type/bytes | down type/bytes | blob bytes | MiB |
|---:|---|---|---|---:|---:|
| 0 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | 7,741,440 | 7.383 |
| 1 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | 7,741,440 | 7.383 |
| 2 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | 7,741,440 | 7.383 |
| 3 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | 7,741,440 | 7.383 |
| 4 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | 7,741,440 | 7.383 |
| 5 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | 7,741,440 | 7.383 |
| 6 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | 7,741,440 | 7.383 |
| 7 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ2_XXS 3,041,280 | 8,202,240 | 7.822 |
| 8 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ2_XXS 3,041,280 | 8,202,240 | 7.822 |
| 9 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | 7,741,440 | 7.383 |
| 10 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | 9,123,840 | 8.701 |
| 11 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ1_M 2,580,480 | 8,663,040 | 8.262 |
| 12 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ1_M 2,580,480 | 8,663,040 | 8.262 |
| 13 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | 7,741,440 | 7.383 |
| 14 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | 7,741,440 | 7.383 |
| 15 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ1_M 2,580,480 | 8,663,040 | 8.262 |
| 16 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | 7,741,440 | 7.383 |
| 17 | IQ2_XS 3,409,920 | IQ2_XS 3,409,920 | IQ1_M 2,580,480 | 9,400,320 | 8.965 |
| 18 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | 9,123,840 | 8.701 |
| 19 | IQ2_XS 3,409,920 | IQ2_XS 3,409,920 | IQ1_M 2,580,480 | 9,400,320 | 8.965 |
| 20 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | 7,741,440 | 7.383 |
| 21 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | 7,741,440 | 7.383 |
| 22 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | 9,123,840 | 8.701 |
| 23 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ2_XS 3,409,920 | 9,492,480 | 9.053 |
| 24 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ1_M 2,580,480 | 8,663,040 | 8.262 |
| 25 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | 9,123,840 | 8.701 |
| 26 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ2_XS 3,409,920 | 9,492,480 | 9.053 |
| 27 | IQ2_XS 3,409,920 | IQ2_XS 3,409,920 | IQ1_M 2,580,480 | 9,400,320 | 8.965 |
| 28 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | 9,123,840 | 8.701 |
| 29 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ1_M 2,580,480 | 8,663,040 | 8.262 |
| 30 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | IQ1_M 2,580,480 | 7,741,440 | 7.383 |
| 31 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ1_M 2,580,480 | 8,663,040 | 8.262 |
| 32 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ1_M 2,580,480 | 8,663,040 | 8.262 |
| 33 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ2_XS 3,409,920 | 9,492,480 | 9.053 |
| 34 | IQ2_XS 3,409,920 | IQ2_XS 3,409,920 | IQ1_M 2,580,480 | 9,400,320 | 8.965 |
| 35 | IQ2_XS 3,409,920 | IQ2_XS 3,409,920 | IQ1_M 2,580,480 | 9,400,320 | 8.965 |
| 36 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ1_M 2,580,480 | 8,663,040 | 8.262 |
| 37 | IQ2_XXS 3,041,280 | IQ2_XXS 3,041,280 | IQ1_M 2,580,480 | 8,663,040 | 8.262 |
| 38 | IQ2_XS 3,409,920 | IQ2_XS 3,409,920 | IQ2_XXS 3,041,280 | 9,861,120 | 9.404 |
| 39 | IQ2_XS 3,409,920 | IQ2_XS 3,409,920 | IQ2_XS 3,409,920 | 10,229,760 | 9.756 |

Sum per-expert across layers = 343,941,120 B; average = 8,598,528 B (8.20 MiB); × top-6 =
2,063,646,720 B/token.

---

## 5. Current implementation and evaluation status (2026-12-21)

This section records what was implemented, measured, rejected, or deferred from the papers in
this note. All measurements are on the RX 6700 XT host above with the build in
`ninfer-latest/build/rdna2-dev`; GPU jobs were run sequentially.

### 5.1 Seppia (sfumato-ai/seppia) observations
- Seppia's RTX 3090 / 4090 Qwen4-35B-A3B numbers use DFlash2+Suffix or Native MTP verification
  on 24 GiB cards and quote 83-98% expert LRU hit rates at 12-16 GiB VRAM budgets. Those cards
  have 2.5-2.7x our measured VRAM read bandwidth (322 GB/s here) and substantially lower
  per-launch/driver overhead; their absolute tok/s rows are not directly portable.
- The mechanisms that map to this runtime are already present in some form: 3-tier expert
  cache (pinned dense VRAM + whole-expert VRAM slots + pinned host slots + disk shards in
  `WeightCache`), profile-driven phase-aware protected pins (`rebuild_protected_pins`,
  `reseed_live_heat`), per-layer host quotas in lazily committed 16-slot pinned slabs, and
  speculative verification paths (Qwen4 embedded MTP, Laguna DFlash, lookup drafting). The
  host cache default cap was raised from 18 GiB to 30 GiB after a controlled consecutive A/B
  on Qwen3.8 short warm decode measured 25.1 tok/s (18 GiB) -> 26.0 tok/s (30 GiB) tool metric
  (+3.5%; separate runs ranged 25-40 tok/s with WDDM/page-cache state). Current 8-token warm
  runs sit at ~28-33 ms/step wall (19.8 ms/step device) except slower outlier runs.
- Not ported yet: Seppia's DFlash2/Suffix drafter, CUDA Mega-Graph, per-expert in-graph GPU
  LRU with W4A8/int8 KV paths and the host-pinned PLE table. Our Qwen3.8 GGUF has no MTP head
  (`mtp=0`), so its speculative path needs either an external drafter or a lossless suffix /
  lookup drafter. Qwen4 MTP is present (`mtp=1`): the final production sweep on a 32-token
  warm cat story gave off 49.8 tool tok/s vs 45.5/38.2/38.6/33.2 at MTP 1/2/3/4 with identical
  output ids, so the default is now **0** (opt-in with `NINFER_RDNA2_MTP_TOKENS`). Laguna
  DFlash attached with `NINFER_RDNA2_DFLASH` works (warm run 16 tokens: verify batches
  accepted 28 of 52 verified rows over both runs, coherent output).
- Host-cache budget tests at 16/30/40 GiB (Qwen3.8 8-token cat, `max_ctx=1024`, `chunk=256`,
  runs=2): cold 4.7/8.3/8.9 tool tok/s, warm 37.7/38.5/37.1 tool tok/s; 40 GiB is capped at
  all 15,360 expert slots (33,100 MiB). Qwen4 warm 32-token: 50.8/51.8/51.5 tool tok/s at
  16/30/40 GiB, with 30/40 GiB identical because all 10,240 slots fit in 19,540 MiB.
  Large-context implementation status is in section 5.7 below.

### 5.2 Tideway (arXiv:2611.14848)
- Implemented the parts useful at our 12 GB/48 GB scale: three memory tiers (VRAM dense pin +
  phase-aware whole-expert slots, bounded pinned host cache, read-only GGUF shards), per-layer
  quotas seeded from routing profiles, prefill/decode phase-aware protected pins, and lazy
  host slab allocation. Warm Qwen3.8 decode H2D was 38.4 MB/step (run 2) vs 276.7 MB/step cold
  (run 1) in the traced 8-token run, with host cache filled 4073 slots / 10.2 GB slab.
- Not implemented: Tideway's cross-request dedup pools, variable phase-aware tensor layouts
  per request, and per-layer dynamic prefill/decode layout re-packing. The current cache uses
  fixed whole-expert slots per layer; layout re-packing would require kernel-side repacking
  and was not justified by the measured miss traffic (warm miss rate ~2-5% of routes).

### 5.3 Speculating Experts (arXiv:2603.19289)
- Implemented an online zero-training cross-layer co-occurrence predictor (layer l routes ->
  layer l+1 routes) plus async predicted-expert prefetch into VRAM on a dedicated copy stream
  (`NINFER_RDNA2_VRAM_PREFETCH=1`; default off). Correctness held (smoke output unchanged), but
  it was a **net regression on RX 6700 XT**: traced/pred-on warm 8-token rule gave 28.58 tok/s
  vs 32.56 tok/s predictor-off (tool metric); cold run 4.38 vs 9.10 tok/s. Causes: the second
  copy stream contends with the main fill stream for the single 27.4 GB/s PCIe path, and the
  per-layer event synchronization/first-use waits serialize WDDM work; only 63 prefetched
  experts (201 MB) were issued in the traced 8-token run. The opt-in code path remains for
  evaluation (`prefetch_vram_experts`, `q4_predictor_observe`), default off; it is not used in
  the default policy.

### 5.4 MoEpic (arXiv:2509.08342)
- Evaluated against the current whole-expert slot cache and measured copy path. Vertical
  expert splitting (column-parallel chunks with cross-chunk reduction) could hide some PCIe
  latency by starting compute on the first chunk, but on this host PCIe H2D is 27.4 GB/s vs
  322 GB/s VRAM, and our warm decode miss traffic is only ~1.4 ms/step of H2D; the dominant
  decode gap is WDDM per-layer route readback/event latency (~48 syncs/token) and device kernels
  (dense 11.5 ms + MoE ~5 ms per token), not transfer-to-compute overlap. Adding split-K
  reductions for every expert matrix would increase launches and partial buffers; deferred as
  not justified until miss traffic dominates (e.g., with a much smaller VRAM budget). ReBAR is
  confirmed active, but direct mapped host reads measured the same 27.1 GB/s as DMA, so a
  ReBAR direct-read vertical split does not remove the bandwidth cost.

### 5.5 MoE-SpeQ (arXiv:2511.14102)
- Not implemented as a lookahead expert buffer. Qwen3.8 has no embedded MTP/DFlash head, and
  the existing Qwen4 MTP verify path already batching T=K routes through grouped MoE kernels;
  a SpeQ-style Expert Lookahead Buffer would need a draft mechanism plus a union-of-expert
  cache reservation policy. On this card Qwen4 MTP=2 was slower than plain decode (see 5.1),
  so adding lookahead buffer pinning on top would currently trade VRAM slots against cold
  experts without an accepted-token win. Laguna DFlash verification does batch draft+target
  routes and is the natural first target once drafter acceptance is improved. Deferred.

### 5.6 ReBAR / Smart Access Memory
- Active per AMD Software and `KMD_RebarControlMode=1`; `hipDeviceProp_t.isLargeBar=0` and
  PnP's 256 MiB memory resource are stale Windows/ROCm reports (confirmed against the AMD
  panel), not evidence of a disabled BAR. Direct host-pinned kernel reads and H2D DMA both
  measure ~27 GB/s on this host.

### 5.7 Large-context and automatic VRAM budgeting (late 2026-12-21)
- Engine `max_context` cap raised to 1,048,576. Automatic weight-cache sizing now estimates
  context-dependent KV/indexer/score/mask state growth over the 1024-token baseline and
  subtracts it before constructing `WeightCache`; at `max_context >= 131072` with
  `prefill_chunk <= 128` the fixed reserve drops from 2 GiB to 1 GiB. Host-backed paged KV
  (`KV_POOL_MIB`) also reserves full-context host backing from the automatic host cache
  budget: BF16 bytes, or the packed ROT page bytes when Qwen4 uses paged ROT (`rot2`/`rot4`/
  `rot8`/`k4v8`/`k8v4`, ~6.14 GB worst case at 1M vs ~21.5 GB BF16).
- Qwen4/Inkling2/DeepSeek4/DeepSeek41/K2/Qwen3.8 declared maxima reached or approached: Qwen4
  1,048,576 with BF16 paged/evict host KV (16/64 MiB VRAM pool; 2,238-token prompt matched
  flat output ids `332 19 332` under 201,140 evictions / 194,026 host loads), or with paged
  ROT4 (packed 576 B token slots, `tpp=7`, 16 MiB pool: auto cache 9,876 MiB,
  `kv_bytes=1,420,045,200`, 3,227-token prompt matched flat ROT4 ids `2064 5686 1040 488`
  with 19,167 evictions / 18,643 host loads / 18.0 MiB pinned host KV; explicit 16/30/40 GiB
  host caches all load/answer `4`); Qwen3.8
  262,144 and a 15,027-token prompt at 185.2 tok/s prefill; DeepSeek-V4 and V4.1 1,048,576;
  GLM-4.7 202,752; Inkling2 1,048,576 ROT4 opt-in (2,038 MiB auto cache, 9.75 GB KV;
  262,144 BF16); Qwen3.5-35B 262,144; Laguna 262,144 ROT4; K2 524,288 opt-in host ROT4
  28.991 GB / ROT2 16.106 GB host KV (64 MiB stage; flat ROT4 131,072/32,768 BF16);
  Qwen3-Coder-53B 262,144 opt-in (flat ROT2 7.046 GB KV / auto 4,554 MiB; or ROT4 +
  KV_HOST 12.684 GB host KV). ROT2/host KV are opt-in and ROT2 is lossy; BF16 default
  limits are unchanged.
- Qwen4 sparse paged attention now loads only selected 4-token block pages + tail + written
  pages in evict mode (previously it ensured the entire layer history and prefetched the next
  layer's full history), and `PagedKvPool` rejects over-capacity batches instead of
  self-evicting. This path serves both BF16 pages and packed paged ROT token slots; the
  paged store/dense/sparse-QSA/MTP kernels are `kv_store_paged_rot_f32`,
  `attention_gqa_paged_rot_f32` and `qsa_sparse_attention_paged_rot_f32` for
  `rot2`/`rot4`/`rot8`/`k4v8`/`k8v4` with slab and per-page tables (`test_qwen4_paged_rot_kv`
  PASS all 20 comparisons `max_abs=0` vs flat ROT). Paged INT8 and paged NVFP4/FlagRot/QJL/
  SAW/KVLinC remain rejected.
- GLM split-MLA fix: `attn_k_b`/`attn_v_b` are loaded into dedicated resident buffers so
  small caches no longer fail with `"attn_k_b is not resident"`; full 202,752 context runs
  with an automatic 831 MiB cache.
- Qwen35-MoE MTP: besides the standalone `qwen35moe-mtp.gguf` companion, a target with an
  embedded nextn block (`qwen35moe.nextn_predict_layers=1` plus
  `blk.<layers>.nextn.{eh_proj,enorm,hnorm,shared_head_norm}.weight`) loads its own block
  automatically when no `MTP_FILE` is given. Tiel-Coder-35B-A3B-MTP-APEX attaches its
  Q8_0 `blk.40` block (`q35m_mtp_embedded=1`; ~956 MiB resident at 1K, 1,466 MiB at 262K),
  matches MTP-off ids across k=1..3 32-token sweeps and answers `4` at 262,144; k=1 is
  only marginally faster (1.324 vs 1.354 s) with modest draft acceptance (9/22 drafts).
  Ornith-1.5-122B (40 GB, 48 layers, hidden 3072, 64 GDN value heads) was also loaded:
  coherent at 1K, declared 262,144 with ROT4 answers `4` (cache 9,526 MiB,
  `kv_bytes=1,968,242,688`), and its embedded `blk.48` Q8_0 block (~2.6 GB, 2-D `[3072,1]`
  `ffn_gate_inp_shexp`) attaches (`q35m_mtp_embedded=1`, 2,748/2,890 MiB); 16-token k=1
  decode 2.643 s vs 3.009 s off, all ids identical. MTP conditioning uses the final-normed
  target hidden and previous final-normed draft output. MTP remains opt-in
  (`mtp_draft_tokens=0`).
- TQ1 artifacts were diagnosed against an independent NumPy forward (corr 0.9999987 with the
  engine) and extended oracle tests at rows=2048; the files themselves are misquantized from
  AWQ (PPL 240,744 vs 10.75 control), not an engine bug.

### 5.8 DeepSeek-V4.1-Flash technical report (arXiv:2609.19969)
- Mechanisms already matched in the runtime/artifact: cross-layer KV/index reuse
  (`kv_source_layers=[2,8,14,20]`, indexer source layers `[2,8,14,20,24,28,32,36]`),
  hierarchical candidate mask (candidate layer 20, block 8, top 2048), FP4 E2M1/E4M3
  latent+key caches (288 B/latent row, 68 B/index row with scale) and FP8 E4M3/E8M0
  sliding-window ring (528 B/row). Measured KV at 1,048,576 tokens is 938,835,968 B =
  895 B/token vs paper 890 B/token (indexer/score buffers account for the 0.6%).
- Implemented (opt-in `NINFER_RDNA2_DS41_REPLAY=1`): **Decoder SWA Bounded Replay**
  (paper §3.2.2). Main prefill runs only the 20 encoder layers over all chunks; at the
  encoder boundary the shared layer-20 global KV/index is generated for every prompt
  token and the last 128 boundary rows (`h` 4 streams + FFN pre-mix) are captured in a
  ring; a replay pass restores those rows and runs layers 20..39 for the last
  `min(P,128)` tokens in chunk slices with the SWA lower bound clamped by `win_start`
  in `ds41_ops.hip::sparse_attention`. Layer-20 compressor work is skipped during
  replay (cache already complete); Engram history/candidate masks/verification
  snapshots are restricted to the right passes; decode runs all 40 layers normally.
- Results (2,048 MiB VRAM cache, 30 GiB host cache, sequential): 91-token prompt
  identical 8 output ids (exact <= window); 352-token prompt identical 8 ids and
  prefill 34.80/34.73 s -> 25.24 s (10.11 -> 13.94 tok/s), weight uploads 205.97 ->
  147.60 GB; 3,294-token needle prompt exact `MERIDIAN-742` ids and prefill 278.60 ->
  126.71 s (11.82 -> 26.00 tok/s, **2.20x**), weight uploads 363,767 -> 202,782 copies.
  Unfavorable: decode after replay was 5.57 s vs 4.55 s for 5 tokens because fewer
  decoder-layer expert touches during prefill leave the host cache less warm. Default
  remains the full pass (approximate local SWA truncation; paper notes post-training
  awareness, not independently verified with a perplexity sweep here).
- Not implemented: DeepSeek-V4-Flash full B=5 DSpark Markov draft stages (the
  on-disk `deepseek4-dspark` companion carries the preview single-block NextN
  payload and is now attached opt-in, section 1.12), Single-Pass mHC fusion,
  encoder SWA bounded replay/prefix caching, and
  overlapped Engram table reads (`lookup_rows_dequant` uses a synchronous page path with
  a `PrefetchVirtualMemory` hint per batch). Inkling2 DSpark (companion
  `dspark-Inkling-2-Mini-Q8_0.gguf`/`-BF16.gguf`) is implemented opt-in: 48-token cat
  sweep k=1..7 ids identical to off, k=1 decode 2.743 s vs 3.239 s off
  (`ink_ds_vram_mib=525`), 262,144 ROT4 k=2 16 ids identical and decode 0.854 s vs
  1.014 s (`ink_ds_vram_mib=1557`, target KV 2,506,948,608 B); 1,048,576 ROT4 + DSpark
  also loads/runs with full-layer draft KV host-backed in mapped pinned memory
  (`ink_ds_host_kv_mib=4097`, `ink_ds_vram_mib=532`, VRAM cache 1,505 MiB,
  KV 9,754,705,920 B; host expert-cache budget reduced by the pinned bytes): 16 cat
  ids identical to off, decode 1.522 s vs 1.628 s off (23-token active context;
  long active-context host-bandwidth cost unmeasured). Ornith-1.5-122B DFlash2
  (`Ornith-1.5-122B-DFlash2-Q4_K_M.gguf`) is implemented opt-in via explicit `MTP_FILE`:
  `test_dflash2_ops` PASS; 16-token ids identical to off, `q35m_df2_vram_mib=791`,
  262,144 ROT4 loads; but k=1..4 are slower than off on the 40 GB host-cache target
  (2.08 s off vs 2.43-3.20 s) so default stays off; Q2_0 type-42 codebooks
  (`-Q2_0.gguf`, 72 B/row) are now decoded too (`q35m_df2_vram_mib=526`, same 16 ids,
  262,144 ROT4 loads, decode 5.35 s vs off 3.64 s sequential).
  Host-cache 16/30/40 GiB budgets re-verified 2026-12-21: Qwen3.8 ids identical, step
  rates cold/warm 4.05/30.37, 7.77/34.83, 8.70/35.00; Qwen4 ids identical, warm steps
  50.56/51.53/51.23 with 30/40 GiB capped at all 10,240 slots / 19,540 MiB.
  DeepSeek-V4-Flash-K160-REAP preview MTP attach (opt-in, auto-discovered
  `deepseek4-dspark` companion or `MTP_FILE`, `ds4_mtp_vram_mib=1306`): 32 exact
  preview NextN tensors validated; k=1 prime-prompt decode 3.515/1.757 s vs off
  4.136/1.750 s, ids identical; k=2/3 slower (chained second draft adds no accepts);
  declared 1,048,576 context + k=1 loads/runs (cache 7,773 MiB, KV 2,024,992,768 B).

---

## Appendix B — Key source/doc references consulted

- `docs/rdna2/ARXIV_RDNA2_OPTIMIZATION_PLAN.md` §D, §E, O11; `docs/rdna2/BASALT_MOE_STREAMING_NOTES.md`;
  `docs/rdna2/STREAMING_MODELS.md`, `DEEP_TRACE_MAP.md`; `docs/maintainer/expert-weight-cache.md`;
  `docs/maintainer/qwen4_exp-model.md`.
- Basalt (MIT): `include/basalt/core/{expert_cache.hpp,expert_tier.hpp,tier_policy.hpp}`,
  `src/core/{expert_tier_lookup.cpp,ram_load.cpp}`, `src/models/deepseek41/model.cpp`,
  `src/models/qwen4exp/serve/tier_rank.hpp`, `docs/models/{qwen4-35b-a3b,deepseek41}.md`,
  `docs/configuration/{index,adaptive}.md`, `docs/running.md`, `docs/changelog/0.4.0.md`.
- Current engine: `include/ninfer/rdna2/engine.h`, `src/rdna2/runtime/gguf_runtime.cpp`,
  `src/rdna2/artifact/mapped_file.{h,cpp}`.
- Local GGUF headers parsed: `gguf_dump.py` output and tensor offset/type inspection (see §1.7
  and Appendix A).
