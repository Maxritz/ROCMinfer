# ROCmInfer RDNA2 literature review and optimization plan

Status: research/planning note, 2026-12-20. Target: native ROCm/HIP engine on RX 6700 XT
(`gfx1031`, 20 WGP / 40 CU / 80 SIMD32, 12 GB GDDR6, 3 MB L2 + 96 MB Infinity Cache,
wave32, 64 KiB LDS/workgroup, no matrix cores, no BF16 dot; Ryzen 5 5600X AVX2, 48 GB DDR4,
Windows 11 WDDM, HIP 7.18 / clang 24). This note does not change the policy or gates in
[`RDNA2_FIRST_INFERENCE_FLOW.md`](RDNA2_FIRST_INFERENCE_FLOW.md); it maps external evidence
onto them. Numbers labelled "expected" are estimates/hypotheses to be decided by trace, not claims.

Baseline anchors used throughout: dense Qwen3.5-2B PTQ1_0 payload 418,184,448 B
(411,271,168 B = 14,688,256 x 28 B PTQ1_0 blocks + 6,913,280 B stored F32 controls);
weight-stream floor 1.124 ms at measured 372 GB/s (1.089 ms at 384 GB/s); 24-token prefill
~88 ms (272 tok/s), decode ~7.15 ms/token (140 tok/s), FP32 FMA probe 7.75 TFLOP/s.
The tied head embedding table is 111,247,360 B (26.6% of payload; ~0.30 ms of the decode
weight floor), so head GEMV is a first-class target, not an afterthought. Non-embedding
ternary projections are ~1.37 B weights => ~2.74 GFLOP/token (65.9 GFLOP for a 24-token
prefill), i.e. ~8.5 ms at the measured FMA issue rate if perfectly issued; prefill at T>=24
is compute-issue-bound, decode is weight-bandwidth-bound. The current eager tree still has
separate `rotate_bf16_to_fp32` producer launches and a `for t<T` loop around the two GDN
recurrence launches (2 x 18 x T = 864 launches from that loop alone at T=24) and no HIP graph
yet; trace must quantify how much of the 6.4x decode gap and 10x prefill gap is launch/gap
overhead before microkernel tuning is judged.

## 0. Ranked executive summary

1. **P0 - GDN chunk/recurrence fusion** (`O3`): a warp-per-row kernel that holds the 128-wide
   FP32 state row in 4 VGPR/lane across all T prompt tokens, computes pred/delta/update/out
   in fixed order, reads/writes the 1 MiB/layer state once, and fuses pred+update for decode.
   Removes up to ~1.3 GiB of state round-trips and 864 launches per 24-token prefill.
2. **P0 - PTQ GEMV/GEMM memory pipeline** (`O1`): coalesced row loads into LDS (row bytes 448 B
   and 1344 B are 64 B multiples), conflict-free lane-per-28 B-block LDS reads (stride 7 dwords,
   gcd(7,32)=1), x staged in LDS, decode-once across T columns, software-pipelined next row/block.
   Target decode <=2.0 ms (stretch <=1.25x floor), 24-token prefill <=25 ms (stretch ~12-15 ms).
3. **P0 - Producer/epilogue fusion and G5 graph/StepArgs/output ring** (`O2`,`O4`): fuse
   norm+rotate, conv+SiLU+state, paired gate/up SwiGLU, residual add, attention merge+gate+rotate,
   final norm+rotate while preserving BF16 public boundaries; capture steady-state decode with
   zero per-token H2D/sync/alloc except the single bounded async output-ring transfer.
4. **P1 - A16-fast scaled FP16 `V_DOT2_F32_F16` probe and LUT bank-conflict work** (`O5`), and
   **A8 opt-in `V_DOT4_I32_I8` with per-32 FP32 scale + exact int32 sum** (`O6`): 2x/4x issue
   reductions if probes and oracles pass; A16-exact stays default, A8 only `--linear-policy allow-a8`.
5. **P1 - Attention GQA-shared flash prefill, split-KV decode, fused gate/rotate, optional
   range-safe scaled-FP16 dot2** (`O7`): up to 4x KV traffic cut by sharing K/V across 4 query
   heads, deterministic fixed-order merge; default stays BF16 K / FP16_RNE V / FP32 FMA.
6. **P1 - Memory-hierarchy, cache-policy and occupancy probes** (`O8`): footprint sweeps on the
   3 MB L2 + 96 MB Infinity Cache, documented-only GLC/DLC/SLC load-hint A/B, LDS/LUT conflict
   and occupancy sweeps; never fabricate Infinity Cache hit counters.
7. **P2 - ROT4 opt-in KV after G4** (`O9`, 3,456 B/token vs 12,288 B/token) and **context-lookup
   speculative decoding with GDN state recovery** (`O10`, post-G4 opt-in, lossless oracle).
8. **P2 - G7 disk-backed MoE tier** (`O11`): demand-paged aligned IOCP ring + grouped rows,
   decayed-LFU / Least-Stale-class cache, CPU AVX2 share, no hot D2H; literature warns that
   naive next-layer/last-token prefetch and LRU are weak and prefetch can hurt with a cache.

## 1. Annotated bibliography

### A. Ternary/low-bit quantization, LUT kernels, weight-streaming GEMM

- **The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits** -
  [arXiv:2402.17764](https://arxiv.org/abs/2402.17764). Defines BitNet b1.58 ternary
  `{-1,0,+1}` weights and ~1.58 bits/weight. Takeaway: ternary matmul reduces to
  add/subtract/zero; training-time recipe (quantized activations) is not the same as our
  direct stored PTQ1_0 FT/PTQ artifact, so do not assume their accuracy numbers transfer.
  -> Justifies exact {-1,0,+1} 4-trit LUT decode and tests against the independent oracle.
- **BitNet b1.58 2B4T Technical Report** - [arXiv:2504.12285](https://arxiv.org/abs/2504.12285).
  First open native 1-bit 2B LLM (4T tokens). Takeaway: 2B ternary is a credible operating
  point, but it was trained ternary with int8 activations; our 2B model is consumed as stored
  and defaults to A16Only. -> Evidence that 2B ternary is not a toy; keeps our default policy
  unchanged.
- **Bitnet.cpp: Efficient Edge Inference for Ternary LLMs** -
  [arXiv:2502.11880](https://arxiv.org/abs/2502.11880). Mixed-precision GEMM for ternary LLMs:
  Ternary LUT (TL) avoids bit-level inefficiency, I2_S keeps lossless scale semantics; reports
  up to 6.25x vs baselines and calls out alignment/format lost in llama.cpp's TQ1_0/TQ2_0.
  -> Our 81-entry LUT + embedded FP16 scale is the same "decode table, not bit twiddling" idea;
  preserve exact stored decode/scale semantics and probe table placement vs arithmetic decode.
- **T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge** -
  [arXiv:2407.00088](https://arxiv.org/abs/2407.00088). LUT-centric mpGEMM for weight-only
  low-bit LLMs; bitwise LUTs kept in registers/on-chip, table quantization/mirror consolidation,
  up to 4x throughput and -70% energy vs llama.cpp. -> Directly supports (a) trit-group LUTs
  in LDS, (b) shrinking/replicating LUTs to fight bank conflicts on RDNA2, (c) LUT/bitwise
  AVX2 kernels for the G7 CPU expert share; not a GPU format.
- **LUT-GEMM: Quantized Matrix Multiplication based on LUTs for Efficient Inference in
  Large-Scale Generative Language Models** - [arXiv:2206.09557](https://arxiv.org/abs/2206.09557).
  Weight-only LUT GEMM (binary-coding form, group scales) eliminates on-the-fly dequantization;
  latency scales with bits and group size. -> Early evidence that LDS-shared LUT matmul is
  viable for weight-only low-bit; warns LUT sharing creates occupancy/bank pressure that our
  LUT-conflict probe must measure.
- **MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models** -
  [arXiv:2408.11743](https://arxiv.org/abs/2408.11743). Weight-only low-bit GEMV/GEMM kernels
  using async memory access, task scheduling and software pipelining; keeps close to 4x
  weight-traffic speedup up to batch 16-32. -> Architecture inspiration for O1: overlap next
  row/block weight loads with current decode/FMA, coalesced staging, and per-T regime
  selection; do not copy CUDA/Tensor-Core mechanics.
- **QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks** -
  [arXiv:2402.04396](https://arxiv.org/abs/2402.04396). Randomized Hadamard incoherence
  processing spreads outliers and makes weights near-sub-Gaussian; lattice codebooks.
  -> Explains why folded `z = w D H_512` weights are well behaved and why our inverse head
  math must match the normalized Hadamard convention; no runtime repack needed.
- **QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs** -
  [arXiv:2404.00456](https://arxiv.org/abs/2404.00456). Hadamard rotations fused into weights/
  activations remove outliers for 4-bit weights/activations/KV with minimal loss. -> Motivates
  rotation invariance as a precision tool, but also warns that 4-bit activations/KV are a
  separate opt-in representation; default stays A16Only and BF16/FP16 KV.
- **SpinQuant: LLM Quantization with Learned Rotations** -
  [arXiv:2405.16406](https://arxiv.org/abs/2405.16406). Learned rotation parameterizations;
  choice of rotation matters (up to 13 points zero-shot). -> Our rotation is fixed by the
  artifact (`prism.hadamard`), so do not tune/rotate at runtime; useful only as a reason to
  keep A8/KV quality gates empirical on real model tensors.
- **FlatQuant: Flatness Matters for LLM Quantization** -
  [arXiv:2410.09426](https://arxiv.org/abs/2410.09426). Learnable per-layer affine transforms
  flatten weight/activation distributions for low-bit PTQ. -> Conversion-side alongside
  QuaRot/SpinQuant; needs calibration and transformed weights, not a runtime transform for
  as-stored PTQ1_0; relevant only if a target artifact already carries the fold.
- **Massive Activations in Large Language Models** -
  [arXiv:2402.17762](https://arxiv.org/abs/2402.17762). Sparse activations 1e4-1e5x larger
  than median, acting as fixed biases/attention sinks. -> Strong motivation for per-32-slice
  power-of-two scaling + flagged fallback in A16-fast and for extreme-range oracle cases
  (overflow, subnormal, wide exponent span), not for silent FP16 activation conversion.
- **SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language
  Models** - [arXiv:2211.10438](https://arxiv.org/abs/2211.10438). Migrates activation outlier
  difficulty to weights with per-channel scaling. -> Conceptual parallel to our A8 route's
  per-slice FP32 scale + exact int32 sum correction (which prevents FP16 scale overflow);
  weights are already stored, so only the activation scale policy is ours.
- **Pretraining Large Language Models with NVFP4** -
  [arXiv:2509.25149](https://arxiv.org/abs/2509.25149). NVFP4 = E2M1 values with E4M3 scale
  per 16, random Hadamard transforms to bound block outliers, selective high-precision layers.
  -> Defines the exact semantics the opt-in ROT4 (`nvfp4`) KV codec must reproduce
  byte-for-byte; do not invent a different E2M1/UE4M3 layout or confuse with symmetric INT4.

### B. Attention, KV compression and long context

- **FlashAttention** - [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) and
  **FlashAttention-2** - [arXiv:2307.08691](https://arxiv.org/abs/2307.08691). IO-aware
  tiling/online softmax and better work partitioning reduce HBM traffic. -> Basis for the
  native LDS-tiled prefill attention (Bq=16 x Bkv=32, <=64 KiB LDS, 64-bank swizzle) and
  decode KV tiling; keep deterministic split-KV merge order.
- **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** -
  [arXiv:2305.13245](https://arxiv.org/abs/2305.13245). Grouped-query attention shares K/V
  heads across groups of query heads with quality near MHA. -> Our 8 Q / 2 KV heads means
  the current per-q-head block re-reads the same K/V up to 4x; one block per (token, KV head)
  reusing K/V across 4 query heads can cut KV traffic up to 4x at long context.
- **FlashDecoding++: Faster Large Language Model Inference on GPUs** -
  [arXiv:2311.01282](https://arxiv.org/abs/2311.01282). Split-KV parallel decode plus
  attention optimizations. -> Supports deterministic split-KV decode blocks + fixed-order
  merge fused with gate+rotate; do not adopt their approximation/synchronization shortcuts.
- **PagedAttention / vLLM** - [arXiv:2309.06180](https://arxiv.org/abs/2309.06180). Block-paged
  KV cache eliminates fragmentation and enables sharing. -> Not needed for dense 2B short
  context, but page-aligned KV blocks are the right shape for future opt-in ROT4/context reuse
  and later KV-tier work; do not make paging a prerequisite for the dense path.
- **KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache** -
  [arXiv:2402.02750](https://arxiv.org/abs/2402.02750). Keys should be quantized per channel
  (along tokens), values per token; 2-bit KV with residual groups; warns MQA/Falcon loses
  quality and needs 4-bit. -> Layout/scale insight for any opt-in low-bit KV profile and
  quality-gate evidence that 2-bit KV can fail on few-KV-head models; our ROT4 must be tested
  on Qwen3.5-2B rather than inferred from others.
- **KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization** -
  [arXiv:2401.18079](https://arxiv.org/abs/2401.18079). Per-channel Key, pre-RoPE Key
  quantization, non-uniform sensitivity-weighted datatypes, dense-and-sparse outlier
  isolation; <0.1 PPL at 3-bit. -> Outlier handling is decisive for low-bit KV; supports
  testing pre-RoPE/rotation placement and attention-sink retention in ROT4 gates, not
  changing the upstream nvfp4 codec.
- **QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving** -
  [arXiv:2405.04532](https://arxiv.org/abs/2405.04532). QoQ progressive group quantization
  for W4A8 and SmoothAttention for KV4; highlights dequantization overhead on CUDA cores
  (20-90%). -> Our A8/dot4 and ROT4 unpack cost must be measured, not assumed; shifting
  quantization difficulty from K to Q is an oracle-gated idea for optional low-bit attention.
- **RotateKV: Accurate and Robust 2-Bit KV Cache Quantization via Outlier-Aware Adaptive
  Rotations** - [arXiv:2501.16383](https://arxiv.org/abs/2501.16383). Outlier-aware rotation,
  pre-RoPE grouped-head rotation, attention-sink-aware protection; <0.3 PPL at 2-bit on
  LLaMA2-13B. -> Provides concrete quality levers (sink protection, rotation placement) to
  evaluate in ROT4 gates; changing the rotation contract requires byte-for-byte tests vs the
  upstream nvfp4 profile, so treat as separate profile only.
- **PolarQuant: Quantizing KV Caches with Polar Transformation** -
  [arXiv:2502.02617](https://arxiv.org/abs/2502.02617). Random preconditioning + recursive
  polar transform quantizes angles; >4.2x KV compression with strong long-context scores.
  -> Research alternative codec (different byte format); reject as alias/default, keep as P2
  only if a distinct opt-in profile is ever justified.
- **SageAttention / SageAttention2** - [arXiv:2410.02367](https://arxiv.org/abs/2410.02367),
  [arXiv:2411.10958](https://arxiv.org/abs/2411.10958). Attention-specific quantization,
  Q/K outlier smoothing (subtract means), finer per-thread scales, and a warning that an
  MMA "FP32" accumulator may actually be lower precision. -> Motivates optional scaled-FP16
  QK smoothing for the qualified dot2 attention route and reinforces exact FP32 accumulation
  requirements; smoothing changes arithmetic and must pass the independent oracle; never default.
- **InfiniGen: Efficient Generative Inference with Dynamic KV Cache Management** -
  [arXiv:2406.19707](https://arxiv.org/abs/2406.19707). Speculatively prefetches only
  "essential" KV entries for the next layer using partial layer computation. -> Future
  long-context KV offload research only; token selection is lossy relative to full KV and
  cannot be a default under our exactness/coherence rules.
- **MFlashKV** - [arXiv:2612.09588](https://arxiv.org/abs/2612.09588) (already assessed in
  `LONG_CONTEXT_KV_NOTES.md`). SSD-backed sparse-attention KV with trained lookahead indexer
  and Linux XIO/RDMA/local-NVMe paths. -> Not adoptable on Windows/WDDM/gfx1031; borrow only
  page sizing, global LRU, prefill tail warming after G7.

### C. GDN / linear-attention recurrence and state handling

- **Gated Linear Attention Transformers with Hardware-Efficient Training** -
  [arXiv:2312.06635](https://arxiv.org/abs/2312.06635). Chunkwise parallel form of gated
  linear attention, trading memory movement for parallelizability. -> Background for optional
  chunk-parallel GDN prefill if a token-sequential fused kernel is still too slow; chunk vs
  token-step arithmetic differs, so it needs a separate oracle criterion.
- **Transformers are SSMs: Structured State Space Duality (Mamba-2)** -
  [arXiv:2405.21060](https://arxiv.org/abs/2405.21060). Unified SSM/attention framework with
  block/chunk algorithms. -> Theoretical basis for chunked recurrence and state-passing
  composition; our default update remains the exact stored GDN formula in FP32 fixed order.
- **Parallelizing Linear Transformers with the Delta Rule over Sequence Length** -
  [arXiv:2406.06484](https://arxiv.org/abs/2406.06484). Hardware-efficient DeltaNet training
  via WY representation/chunkwise parallelism. -> Reference algorithm if GDN prompt chunks
  need more parallelism than warp-per-row sequential-over-T; requires equivalence test vs
  token-step within the documented criterion.
- **Gated Delta Networks: Improving Mamba2 with Delta Rule** -
  [arXiv:2412.06464](https://arxiv.org/abs/2412.06464). Defines the gated delta rule
  `S_t = S_{t-1} (alpha_t (I - beta_t k k^T)) + beta_t v k^T`, chunkwise parallel algorithm,
  and hybrid GDN+attention designs. -> This is the recurrence Qwen3.5's GDN layers implement;
  confirms row-wise independence of the 128x128 state update, which makes the warp-per-row
  state-in-VGPR kernel possible.
- **A Persistent-State Dataflow Accelerator for Memory-Bound Linear Attention Decode on
  FPGA** - [arXiv:2603.05931](https://arxiv.org/abs/2603.05931). Shows batch-1 GDN decode is
  memory-bound because the full recurrent state round-trips HBM every token; all subquadratic
  models have <1 FLOP/B at decode; keeping state on-chip yields 63 us/token. -> Strong
  motivation for fusing pred+update and, for prompt chunks, keeping each 128x128 row in
  VGPRs across all T tokens so state traffic drops from 3 MiB/layer/token to once per chunk.
- **FlashQLA: Efficient Context Parallelism for Gated DeltaNet** -
  [arXiv:2611.32039](https://arxiv.org/abs/2611.32039). Decay-aware boundary-state
  preparation, dual/auto context parallelism; 1.7-3.1x single-GPU forward vs FLA. -> Context
  parallelism is multi-GPU scope; single-GPU takeaway is lower boundary-state preprocessing
  overhead for chunked long prompts (P2).
- **SPARE: State-Aware Recurrent Memory Compression for Efficient Hybrid Language Models** -
  [arXiv:2611.07552](https://arxiv.org/abs/2611.07552). PCA-derived fixed subspace for
  recurrent states; 4x state compression and up to 2x peak decoding throughput, maintaining or
  improving retrieval accuracy in its tests. -> P2 research opt-in profile only; truncating
  the state changes model semantics and needs its own FP64/reference oracle and quality gate.
- **SpecLA: Efficient Speculative Decoding for Linear-Attention Models** -
  [arXiv:2607.16673](https://arxiv.org/abs/2607.16673) and **Twig: Parallel and
  Memory-Efficient Tree Speculative Decoding for Hybrid-Attention LLMs** -
  [arXiv:2608.01651](https://arxiv.org/abs/2608.01651). Stateful verification, topology-aware
  kernels, compact factors to recover only the accepted state; Twig reports 3.4-7.7x faster
  linear-attention tree verification and 82-99x less transient state memory. -> Any later
  speculative/lookup draft on our hybrid GDN model must solve accepted-state recovery; a
  naive 18 MiB snapshot per drafted token is too costly, so borrow factorized state recovery.

### D. MoE inference, expert caching/offloading and CPU-GPU/disk streaming

- **Switch Transformers** - [arXiv:2101.03961](https://arxiv.org/abs/2101.03961) and
  **DeepSeekMoE** - [arXiv:2401.06066](https://arxiv.org/abs/2401.06066). Top-k routing,
  load balancing, fine-grained routed experts plus shared experts. -> Modern MoE keeps
  attention/shared experts hot and makes only routed experts candidates for host/disk tiers,
  matching our tier plan; load balancing is model-side.
- **DeepSeek-V3 Technical Report** - [arXiv:2412.19437](https://arxiv.org/abs/2412.19437).
  671B total / 37B active, MLA + DeepSeekMoE, auxiliary-loss-free balancing, multi-token
  prediction. -> Named-target context for MoE scale and MTP; MTP is a separate model component
  (G8), not implicit runtime scope.
- **Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable MoE Inference** -
  [arXiv:2308.12066](https://arxiv.org/abs/2308.12066). Moves next-block gating into the
  current block to hide transfer; 4.2x memory cut, 23% overhead vs oracle. -> Requires model
  modification/retraining; reject as default, keep only as an explicit model-release change.
- **PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU** -
  [arXiv:2312.12456](https://arxiv.org/abs/2312.12456). Power-law hot/cold neuron activation:
  hot neurons preloaded on GPU, cold neurons computed on CPU with adaptive predictors; up to
  11.69x vs llama.cpp on RTX 4090. -> Supports GPU/CPU split economics for sparse activation;
  MoE routing is token-dependent and switches at layer granularity, so hot-expert prediction
  is harder than static hot-neuron placement; profile then measure.
- **Fast Inference of Mixture-of-Experts Language Models with Offloading** -
  [arXiv:2312.17238](https://arxiv.org/abs/2312.17238). Mixtral-8x7B offloading with LRU
  expert cache and speculative expert prefetching on consumer GPUs. -> Useful baseline and
  historical origin; later work (SpecMD, Bevy, capacity-law trace) shows LRU is a poor model
  of expert locality and prefetch can lose bandwidth; do not copy policy without replay.
- **MoE-Infinity: Activation-Aware Expert Offloading for Efficient MoE Serving** -
  [arXiv:2401.14361](https://arxiv.org/abs/2401.14361). Request-level activation tracing,
  expert prefetching/caching on personal machines; 3.1-16.7x latency vs several baselines in
  v3. -> Trace-driven expert scheduling matters; validate on our named target, not assumed.
- **Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models** -
  [arXiv:2402.07033](https://arxiv.org/abs/2402.07033). Decides CPU vs GPU execution per
  expert from token counts/arithmetic intensity; uses AVX512-BF16 CPU kernels; 1.26x single
  batch, 1.30x long prefill, 11.57x beam search. -> Directly parallels our per-miss
  CPU-vs-GPU choice and CPU share; our 5600X has AVX2 only, so adapt the strategy with
  AVX2 PTQ/K-quant kernels instead of AVX512-BF16.
- **KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE
  Models** - SOSP 2025, [DOI:10.1145/3731569.3764843](https://doi.org/10.1145/3731569.3764843).
  AMX-specialized CPU expert kernels, async CPU-GPU scheduling, NUMA-aware placement, and
  Expert Deferral (delay part of routed-expert residual to overlap next attention; up to
  1.45x extra decode throughput, <=0.5% average accuracy drop). -> Adopt async scheduling and
  hot-expert placement ideas; reject Expert Deferral (changes semantics, lossy vs oracle)
  and AMX assumptions; build AVX2 CPU-share kernels.
- **ExpertFlow: Optimized Expert Activation and Token Allocation for Efficient MoE
  Inference** - [arXiv:2410.17954](https://arxiv.org/abs/2410.17954). Transformer-based
  routing-path predictor for all layers, predictive expert cache with runtime correction,
  token reordering; 93.72% memory savings, 2-10x speedup in its setting. -> Requires a
  predictor model/extra weights; P2 research only for named MoE; token reordering changes
  request batching semantics and is not a default.
- **AdapMoE: Adaptive Sensitivity-based Expert Gating and Management for Efficient MoE
  Inference** - [arXiv:2408.10284](https://arxiv.org/abs/2408.10284). Sensitivity-based
  adaptive gating cuts activated experts 25% plus prefetch/cache management; 1.35x. -> Gating
  replacement changes output semantics; reject for default, keep cache/prefetch evaluation.
- **HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference** -
  [arXiv:2411.01433](https://arxiv.org/abs/2411.01433). Token-level dynamic loading,
  layer-level adaptive prefetch, sequence-level caching; replaces less critical cache-miss
  experts with low-precision versions; up to 9.93x. -> Low-precision substitution requires
  alternate stored representations and changes numerics; reject under as-stored contract,
  use the prefetch/caching structure as an evaluation baseline.
- **DAOP: Data-Aware Offloading and Predictive Pre-Calculation for Efficient MoE
  Inference** - [arXiv:2501.10375](https://arxiv.org/abs/2501.10375). Scenario-aware CPU/GPU
  expert allocation and predictable CPU pre-computation of likely experts, with graceful
  degradation; up to 8.2x vs caching/prefetching. -> Predictive CPU pre-computation aligns
  with our CPU share; never skip/degrade rows in default (must match FP64 oracle/criterion).
- **In-depth Analysis on Caching and Pre-fetching in Mixture of Experts Offloading** -
  [arXiv:2511.05814](https://arxiv.org/abs/2511.05814). Exposes expert-activation traces,
  shows LFU-style caching can substantially beat LRU and quantifies speculative prefetch
  headroom. -> Simple deterministic policy baselines (LFU/decayed-LFU) are mandatory before
  learned policies; prefetch gains are workload-dependent.
- **SpecMD: A Comprehensive Study On Speculative Expert Prefetching** -
  [arXiv:2602.03921](https://arxiv.org/abs/2602.03921). Standardized MoE cache benchmark;
  finds expert access violates LRU/LFU temporal-locality assumptions; proposes Least-Stale
  eviction exploiting layer-sequential structure, up to 85x fewer collision misses vs LRU and
  88% hit rate at ~5% cache on OLMoE, 34.7% TTFT reduction. -> Strong P0 policy candidate for
  G7 evaluation alongside decayed-LFU; verify on the named target's routing trace.
- **FlashMoE: Reducing SSD I/O Bottlenecks via ML-Based Cache Replacement for MoE Inference
  on Edge Devices** - [arXiv:2601.17063](https://arxiv.org/abs/2601.17063). SSD expert
  offloading with adaptive recency+frequency replacement; +51% hit rate vs LRU/LFU, up to
  2.6x speedup in its tests. -> P2; start with lightweight recency/frequency or Least-Stale
  policy and replay harness before adding learned replacement.
- **Specter: Fast MoE Inference via Quantization-Enabled Multi-Step Speculative
  Offloading** - [arXiv:2511.14102](https://arxiv.org/abs/2511.14102). A lightweight quantized
  draft model provides multi-step lookahead for expert movement; 1.50x avg TPOT (up to 1.88x)
  over SOTA in single-request. -> Separate draft weights/compute; P2 combined MoE+speculation
  research only, not default.
- **Accelerating Offloading-Based MoE Inference by Interleaving Concurrent Requests (Bevy)** -
  [arXiv:2611.04794](https://arxiv.org/abs/2611.04794). Finds prefetching can be harmful when
  an expert cache already exists; runahead execution across concurrent requests exposes
  demand without predicting routing; self-balancing batch scheduler; 1.26-3.46x vs llama.cpp,
  up to 1.55x vs fastest prefetch baseline. -> Supports runahead/multi-request overlap if
  concurrency is enabled; for single-request decode do not default to speculative prefetch.
- **FreeToken: Efficient Edge-Native MoE Serving with Bandwidth-Adaptive Execution** -
  [arXiv:2608.16157](https://arxiv.org/abs/2608.16157). Continuously maps model state and
  computation onto measured CPU/GPU/cache resources; supports >20 MoE models across hardware.
  -> Architecture validation of adaptive placement/per-miss cost model (Basalt `bus_by_rows`),
  no code or format adopted.
- **ZipMoE: Efficient On-Device MoE Serving via Lossless Compression and Cache-Affinity
  Scheduling** - [arXiv:2601.21198](https://arxiv.org/abs/2601.21198). Lossless compression
  plus cache-affinity scheduling; 72.77% latency reduction and up to 6.76x throughput (ICML
  2026). -> Compression requires repacking/transcoding stored tensors and is outside the
  direct-GGUF-as-stored contract; borrow only cache-affinity scheduling.
- **APRO-MoE: Adaptive Precision Offloading for Efficient SSD-backed MoE Serving** -
  [arXiv:2612.16084](https://arxiv.org/abs/2612.16084). Keeps a runnable low-precision base
  for every expert in memory, SSD supplies optional refinement bytes; 10.0-20.9x prefill and
  2.1-2.6x decode throughput vs evaluated SSD baselines. -> Requires nested/alternate stored
  precision; reject under as-stored contract, but supports our non-evicting fetch scratch and
  not evicting warm slots for bursty prefill.
- **Edge0: The Other Half of the Memory Wall: Serving 35B MoEs from SSD with Trained Routing
  Prediction** - [arXiv:2609.18063](https://arxiv.org/abs/2609.18063). Per-layer prerouter
  predicts next layer routing one token ahead and the prediction is consumed as the actual
  route; trained head + recovery LoRA; streaming 35B MoE from SSD. -> Model/routing change;
  reject as engine default; only an explicit model-release variant could provide such heads.
- **Capacity-Law Serving of a 235B MoE on 32 GB Host Memory: Routing Traces and Union Demand
  on a Consumer SSD** - [arXiv:2612.15529](https://arxiv.org/abs/2612.15529). Windows/WSL2 +
  RTX 3070 8 GB + NVMe: O_DIRECT random reads ~2.34-2.37 GB/s; lag-1 identical expert sets
  only 0.26% of the time; mean unique experts in a 4-token window U(4)=18.98 > 16 slots;
  oracle admission still limited (layer-min oracle T=1.001). -> Critical counter-evidence to
  naive next-token/last-layer prefetch on fine-grained MoE; use trace replay to size cache
  and set expectations; v2 withdraws earlier prefetch results (treat as pessimistic bounds).
- **Dynamic Expert Quantization for Scalable Mixture-of-Experts Inference** -
  [arXiv:2511.15015](https://arxiv.org/abs/2511.15015). Notes static uniform expert PTQ
  ignores runtime activation frequency and proposes dynamic expert bit allocation. ->
  Requires multiple precisions stored; reject for default as-stored runtime; relevant only to
  conversion-side target preparation.
- **MoE PTQ quality (conversion-side)** - EAQuant [arXiv:2506.13329](https://arxiv.org/abs/2506.13329)
  (smoothing aggregation, routing-consistency alignment, balanced calibration), MoTE
  [arXiv:2506.14435](https://arxiv.org/abs/2506.14435) (ternary routed experts with shared
  high-precision FFN trained from dense), ProQuant [arXiv:2610.30779](https://arxiv.org/abs/2610.30779)
  (prune-or-prioritize mixed precision + routing-consistent norm finetune). -> Not inference
  runtime work for already-stored GGUF; useful only if we ever convert a named MoE target.
- **MoE-Gen: High-Throughput MoE Inference on a Single GPU with Module-Based Batching** -
  [arXiv:2503.09716](https://arxiv.org/abs/2503.09716). Accumulates tokens in host memory to
  form large batches separately for attention and experts, joint batch-size optimization.
  -> Relevant to a throughput-oriented serving mode; batch-1 interactive decode remains
  latency-bound and should not be delayed by token accumulation.
- **Static Batching of Irregular Workloads on GPUs: Framework and Application to Efficient
  MoE Model Inference** - [arXiv:2501.16103](https://arxiv.org/abs/2501.16103). Static task
  mapping for grouped/irregular MoE GEMMs into a single kernel; up to 91-95% tensor-core
  throughput on H800/H20. -> Without dynamic parallelism/grid sync on gfx1031, device-built
  task tables (expert counts, slot mapping) in a preallocated workspace can dispatch grouped
  rows/expert tiles in one launch; precompute on host only at safe points or build on device,
  never hot-path D2H routing readback.
- **GC-MoE** - [arXiv:2611.04222](https://arxiv.org/abs/2611.04222). Overlaps expert-parallel
  dispatch with FP8/FP4 grouped GEMM via CUDA Green Contexts (Hopper/Blackwell). -> Reject:
  CUDA-only green contexts, no analogous native path or FP8/FP4 matrix hardware on gfx1031.

### E. Speculative decoding, drafters, n-gram/context lookup

- **Fast Inference from Transformers via Speculative Decoding** -
  [arXiv:2211.17192](https://arxiv.org/abs/2211.17192). Draft-then-verify with exact target
  distribution / lossless greedy acceptance. -> Frame for any later drafter: target verifies
  k tokens in one pass; our GDN state rollback is the hard part (see SpecLA/Twig).
- **Trained drafters / MTP** - Medusa [arXiv:2401.10774](https://arxiv.org/abs/2401.10774),
  EAGLE-3 [arXiv:2503.01840](https://arxiv.org/abs/2503.01840), Multi-token Prediction
  [arXiv:2404.19737](https://arxiv.org/abs/2404.19737). Extra trained heads/feature
  prediction/MTP objectives improve acceptance. -> Not present in the current 2B artifact;
  only a named artifact component (G8) or product change can bring these; do not fabricate
  draft weights.
- **REST: Retrieval-Based Speculative Decoding** -
  [arXiv:2311.08252](https://arxiv.org/abs/2311.08252). Training-free drafting from suffix/
  context retrieval; 1.62-2.36x on code/text. -> Lowest-risk local drafter: hash/suffix table
  over prompt+generated context, no new weights; verify with existing T>1 GEMM path.
- **SSSD: Simply-Scalable Speculative Decoding** -
  [arXiv:2411.05894](https://arxiv.org/abs/2411.05894). Training-free n-gram matching plus
  hardware-aware speculation. -> Practical starting policy for draft length/threshold on
  our hardware.
- **Cacheback: Speculative Decoding With Nothing But Cache** -
  [arXiv:2511.21699](https://arxiv.org/abs/2511.21699). LRU n-gram cache tables produce draft
  tokens, training-free/EMNLP 2025. -> Simple deterministic implementation of a bounded
  context n-gram table; good first A/B candidate.
- **Goose: Anisotropic Speculation Trees for Training-Free Speculative Decoding** -
  [arXiv:2604.02047](https://arxiv.org/abs/2604.02047). Context-matched tokens have ~6x
  higher median acceptance than statistical predictions; optimal tree is a deep spine of
  high-acceptance context tokens plus wide low-acceptance branches; 1.9-4.3x lossless.
  -> If trees are used later, context matches should form the deep chain; trees require
  GDN state-factor verification (SpecLA/Twig), so start with linear chains.
- **Speculative Decoding: Performance or Illusion?** -
  [arXiv:2601.11580](https://arxiv.org/abs/2601.11580). Production vLLM study of n-gram,
  EAGLE, draft-model and MTP speculation: verification by the target dominates and acceptance
  length varies strongly by position/request/dataset; measured gains remain far below
  theoretical bounds. -> Mandatory workload-level A/B and acceptance-length reporting; no
  speculative speedup claims from paper numbers.
- **STAND: Accelerated Test-Time Scaling with Model-Free Speculative Sampling** -
  [arXiv:2506.04708](https://arxiv.org/abs/2506.04708). Stochastic adaptive n-gram drafting
  with optimized sampling/tree construction; 60-65% latency reduction on reasoning tasks.
  -> P2; relevant to local interactive reasoning/coding workloads, not default.

### F. Systems, scheduling, GPU memory hierarchy and measurement methodology

- **FlexGen: High-Throughput Generative Inference of Large Language Models with a Single
  GPU** - [arXiv:2303.06865](https://arxiv.org/abs/2303.06865). Cost-model search over
  GPU/CPU/disk placement, batching and I/O scheduling for throughput. -> Foundational tier
  design; its batched-latency-insensitive regime is not our interactive decode target, but
  its placement search/LP framing informs G7 offline policy sweeps.
- **LLM in a flash: Efficient Large Language Model Inference with Limited Memory** -
  [arXiv:2312.11514](https://arxiv.org/abs/2312.11514). Flash-backed inference with
  windowing and row-column bundling; 4-5x CPU and 20-25x GPU speedup vs naive loading;
  recommends >=32 KiB random reads and multi-threaded I/O. -> Directly transferable to G7
  disk staging (large aligned reads, group rows by expert); windowing/skipping is lossy and
  not a default.
- **Sarathi-Serve: Taming Throughput-Latency Tradeoff with Chunked Prefills** -
  [arXiv:2403.02310](https://arxiv.org/abs/2403.02310). Chunked prefill with stall-free
  batching. -> Prefill chunk size is a controllable knob for our engine too, especially when
  MoE expert caches are borrowed/refilled (Strata baseline); expose chunk size and evaluate
  prefill+decode jointly.
- **SGLang / RadixAttention** - [arXiv:2312.07104](https://arxiv.org/abs/2312.07104).
  Radix-tree KV prefix reuse for serving. -> Optional later local-session prefix reuse; not
  required for G4 dense 2B and must respect KV format/rotation identity.
- **Dissecting CPU-GPU Unified Physical Memory on AMD MI300A APUs** -
  [arXiv:2508.12743](https://arxiv.org/abs/2508.12743). Characterizes AMD UPM/Infinity Cache
  coherence, allocation/page faults, TLB and Infinity Cache; unified memory can reduce memory
  cost but has performance tradeoffs. -> APU/CDNA, not our dGPU; warns not to assume unified/
  mapped memory or Infinity Cache behavior transfers across AMD parts; probe on gfx1031.
- **Microbenchmark-Driven Analytical Performance Modeling Across Modern GPU Architectures** -
  [arXiv:2605.04178](https://arxiv.org/abs/2605.04178). Calibrated analytical models from
  microbenchmarks for B200 and MI300A (Infinity Cache hierarchy, VGPR constraints, occupancy);
  0.09% MAE on CDNA3 vs >95% error for naive roofline. -> Methodological support for G0
  measured anchors / hierarchical roofline; do not use naive peak roofline for decisions.
- **Stream-K: Work-centric Parallel Decomposition for Dense Matrix Multiplication on the
  GPU** - [arXiv:2301.03598](https://arxiv.org/abs/2301.03598). Evenly partitions aggregate
  inner-loop iterations across CTAs to eliminate wave quantization/tail effects. -> Relevant
  to prefill GEMM tail waves on 20 WGPs; our PTQ policy currently bans split-K/atomics, so
  use only deterministic non-atomic work-balanced tile counts that preserve fixed reduction
  order, or treat as P2 research after oracle proof.
- **Taming Bitwise Behavior in GPU Kernels with Tensor Core** -
  [arXiv:2609.11356](https://arxiv.org/abs/2609.11356). Reduction order/tile shape silently
  changes bitwise output; fixed order can cost up to 20% but 19/27 kernels stay within 10%;
  static checks span NVIDIA PTX and AMD GCN. -> Justifies fixed-order kernel variants and our
  per-route oracle criteria; budget for fixed-order cost when tuning tiles.
- **God Does Not Play Dice: Enforcing Batch Invariance in Agentic Kernel Generation** -
  [arXiv:2610.36623](https://arxiv.org/abs/2610.36623). Finds 19/83 batch-applicable kernels
  violate batch invariance (same input output differs by batch context). -> Add batch
  invariance tests across our T-column bucket sizes and graph widths; never let token
  position in a batch change its logits beyond policy criterion.
- **ROCm Compute Profiler RDNA Roofline** - official docs,
  [roofline.html](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/develop/conceptual/rdna/roofline.html).
  States there is no Infinity Cache (MALL) roof and no counter separates Infinity Cache hits
  from VRAM traffic; GL2 GCEA requests count bytes destined toward memory. -> Our trace must
  infer cache effects from footprint sweeps and measured bandwidth, not invented IC hit rates.
- **AMD Instinct LLM inference benchmark** - [arXiv:2603.10031](https://arxiv.org/abs/2603.10031).
  Architecture-aware vLLM/AITER benchmark on MI325X; MLA vs GQA behavior differs. -> Shows
  architecture-aware choices dominate, but datacenter CDNA findings do not transfer to
  gfx1031; no AITER/MLA assumptions here.

### Official documentation and public references (non-arXiv)

- **GGUF specification** - [ggml/docs/gguf.md](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
  and **llama.cpp quantize docs** -
  [tools/quantize/README.md](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md).
  Framing/tensor alignment, quantization type naming/packing caveats; supports direct
  stored-block loading without conversion (and checking row/block alignment assumptions).
- **AMD RDNA 2 ISA Reference Guide** -
  [GPUOpen PDF](https://gpuopen.com/download/rdna2-shader-instruction-set-architecture.pdf).
  Authoritative instruction encodings/fields (dot2/dot4/dot8, perm, buffer loads, cache
  policy bits); probe documented-only fields (GLC/DLC/SLC, scalar prefetch) before hot use.
- **AMD RDNA Performance Guide and Occupancy Explained** -
  [gpuopen.com/learn/rdna-performance-guide](https://gpuopen.com/learn/rdna-performance-guide),
  [gpuopen.com/learn/occupancy-explained](https://gpuopen.com/learn/occupancy-explained).
  Wave32 wavefronts, VGPR/occupancy tradeoffs, LDS banking/conflict avoidance (32 banks x
  32-bit per LDS partition per guide; verify WGP aggregate view), smaller workgroups for low
  occupancy fills, FP16 reduces VGPR pressure. -> Underpins O1/O8 occupancy/LDS sweep design;
  conflicts with flow doc's 64-bank WGP budget are resolved by direct bank-conflict probe.
- **ROCm HIP hardware implementation and host memory docs** -
  [hardware_implementation.html](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/hardware_implementation.html),
  [host_memory.html](https://rocm.docs.amd.com/projects/HIP/en/docs-7.0.1/how-to/hip_runtime_api/memory_management/host_memory.html).
  VGPR/SGPR/LDS occupancy limits; pinned host memory accessed by kernels traverses PCIe and
  is not recommended for hot reads. -> Dense weights stay in VRAM; mapped pinned memory only
  for MoE staging/output ring, with probe.
- **Microsoft Learn WDDM docs** - [WDDM 2.0](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/wddm-2-0-and-windows-10),
  [Residency Overview](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/residency-overview),
  [Video Memory Management and GPU Scheduling](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/video-memory-management-and-gpu-scheduling).
  Residency lists, VidMm/VidSch preemption/scheduling, video memory budget. -> Explains why
  graph replay, bounded residency, no hot readbacks/blocking waits and pinned caps must be
  probed on this WDDM stack.
- **Chips and Cheese RDNA2 measurements** - ["AMD's RDNA 2: Shooting For the Top"](https://chipsandcheese.com/p/amds-rdna-2-shooting-for-the-top),
  ["GPU Memory Latency's Impact"](https://chipsandcheese.com/p/gpu-memory-latencys-impact-and-updated-test),
  ["Measuring GPU Memory Latency"](https://old.chipsandcheese.com/2021/04/16/measuring-gpu-memory-latency).
  RDNA2 has fast L1/L2 and an Infinity Cache only modestly higher latency than L2 (~150-160 ns
  in their updated tests); cache hit-rate/latency measurements are footprint/microbenchmark
  derived. -> Supports footprint-sweep methodology and expectation that small working sets
  (GDN state 18 MiB, short KV, F32 controls 6.9 MB) can live in L2/IC while 418 MB weights
  stream through; never rely on IC retention for weights.
- **PrismML Ternary Bonsai model/format docs** -
  [docs.prismml.com/models/bonsai-2-4b](https://docs.prismml.com/models/bonsai-2-4b) and
  [bonsai-2-5-27b](https://docs.prismml.com/models/bonsai-2-5-27b). Confirms PTQ1_0 = dense
  trits, ternary g128 with FP16 group scales, blockwise Hadamard rotation folded into stored
  weights, 1.75-1.76 bpw. -> External format documentation consistent with our 28 B/128-value
  stored-block geometry and direct-consumption rule.
- **Qwen3-Next hybrid architecture reference** -
  [Qwen/Qwen3-Next-80B-A3B-Instruct model card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct).
  Hybrid layout of Gated DeltaNet and gated full attention blocks (3:1 pattern). -> Confirms
  the hybrid GDN+attention lineage of Qwen3.5-2B (18 GDN + 6 full-attention layers), and why
  GDN decode/prefill kernels deserve first-class scheduling.

## 2. Ranked optimization backlog

Priority: **P0** needed for G3/G4/G5 gates or to attack the dominant baseline gaps; **P1**
next measured wins; **P2** research/opt-in after G4 or on G7 path; **Reject** in section 4.

### O1 (P0, G3/G4) - PTQ GEMV/GEMM memory pipeline and coalesced LDS staging

- Hypothesis: the 58 GB/s effective decode bandwidth (vs 372 GB/s measured) and prefill
  88 ms are mostly (a) scalar/global `x` reloads per row-block, (b) 28 B-strided global weight
  loads with limited MLP, (c) occupancy/L1 pressure from large row groups, and (d) launch
  overhead (addressed by O2/O4). Even with graphs, O1 is needed to approach the 1.124 ms floor.
- Kernel design (native HIP, wave32):
  1. **GEMV (T=1)**: warp-per-row with warp-private LDS row staging. Load each weight row
     coalesced: K=2048 rows are 448 B and K=6144 rows are 1344 B, both multiples of 64 B and
     every row starts at 64 B alignment when tensor base is 32 B aligned (verify in fixture);
     use masked `dwordx4` per-lane loads (28 active lanes for 448 B; 84 x 16 B for 1344 B) or
     4 B/lane direct-to-LDS (`raw_ptr_buffer_load_lds`, verified 1/2/4 B/lane) into a
     warp-private LDS buffer (double-buffer for next row). Lane l then owns block l in LDS;
     dword stride between blocks is 7 dwords and gcd(7,32)=1, so the 7 `ds_read_b32` per
     block are bank-conflict-free across lanes. (Probe before assuming; per-SIMD bank view
     may differ by 32/64-bank partition.)
  2. Stage activation `x` in LDS once per block (8 KiB for K=2048, 24 KiB for K=6144; one
     token), shared by all row warps; eliminates per-row/per-block global `x` traffic. For
     multi-token T <= 8/16, stage an x tile `[T][128]` per K-block and reuse the decoded block
     across columns. Keep Walk decode + 81-entry x 16 B FP32 LUT as now (or 4 x float
     `ds_read_b32` if b128 conflicts are high); decode once per block, reuse across columns.
  3. Software-pipeline two rows/blocks: issue next row's global loads before decoding current
     row; maintain at least 2-4 outstanding cache lines per warp; unroll over blocks per lane
     with independent accumulators where exact per-column order permits (must match A16-exact
     sequential FMA chain fixed order; do not reassociate within a dot product).
  4. Tune block size 128/256 threads, Group=8/16 (lanes per row), rows per block, rows per
     warp, LUT placement (1 copy vs 2/4 copies vs arithmetic decode), and `__launch_bounds__`
     with measured `.vgpr_count`/occupancy. The tied head (n=248,320, 16 blocks/row, 448 B)
     should use a dedicated 2-rows-per-warp or 16-lane-per-row variant to avoid 4 idle lanes
     and keep all 80 SIMD32 busy (it is ~27% of decode floor).
  5. **Prefill GEMM (T=8/16/24)**: tile columns over T (T bucket selector), keep one lane per
     128-value block and reuse its decoded float4 weights across T accumulators; stage x
     tile in LDS; block covers e.g. 16-32 output rows x 16 token columns. At T=24 compute
     issue dominates: A16-exact floor ~8.5 ms at probe FMA rate plus decode overhead
     (~0.8 instruction/weight amortized over 24 columns); target <=25 ms first, 12-15 ms stretch.
- Expected: decode median <=2.0 ms (G5 P1 initial), stretch <=1.25x floor (~1.4-1.6 ms);
  prefill 24-token <=25 ms initial, 512/2048 chunk reported with effective TFLOP/s. Head
  GEMV contribution up to ~0.2 ms saved at decode if it reaches ~300+ GB/s.
- Correctness/risks: bitwise identical A16-exact per output column vs existing oracle,
  batch invariance across T buckets; row-start/stride alignment; LUT bank conflicts can
  negate gains (probe variants); staged x LDS reduces occupancy at 24 KiB + row buffers
  (64 KiB cap, check static+dynamic via attributes); avoid split-K/atomics.
- Sources: T-MAC/bitnet.cpp/LUT-GEMM/MARLIN [2407.00088, 2502.11880, 2206.09557, 2408.11743];
  RDNA2 docs; [2609.11356, 2610.36623] for fixed order/batch invariance.

### O2 (P0, G3/G4) - Producer/epilogue fusion with preserved boundaries

- Hypothesis: the current per-layer kernel chain has many small launches and intermediate
  BF16/FP32 global round-trips (`rmsnorm` -> `rotate_bf16_to_fp32`; `gdn_norm_control` ->
  rotate; `swiglu` -> rotate; `sigmoid_mul_gate` -> rotate; separate `linear_add`; final
  norm -> rotate; attention merge -> gate -> rotate). Fusing them removes launch gaps and
  intermediate bytes while keeping identical public BF16 rounding.
- Designs: `norm_rotate_pack` (RMSNorm + in-register `f32_to_bf16_rne` boundary then widen
  for sign XOR + FWHT512 + A16 FP32/rotated pack or optional A8), `gdn_control_rotate`
  (norm/alpha/beta control + rotate for GDN qkv/z inputs), `gdn_gated_norm_rotate`,
  `swiglu_rotate_pack_6144` (paired gate/up projections with SiLU*up BF16 boundary then
  rotate 6144), `attn_merge_gate_rotate` (split-KV fixed-order merge -> normalize ->
  inverse-rotate once if ROT4 -> sigmoid gate in primal -> hidden D+FWHT512),
  `linear_add_bf16` epilogue (already exists but verify fused producer/next-layer residual
  opportunities), `conv_silu_state_split` (below). Graph capture covers remaining nodes.
- Expected: cut dozens of launches per token/layer (the rotate kernels alone are 2-3 per
  layer), reduce intermediate traffic by tens of MB/token at prefill, and remove node gaps;
  quantify in trace, don't estimate in report.
- Correctness/risks: each fusion must match unfused oracle bit-for-bit if same policy route
  (in-register BF16 rounding preserves the boundary; if a fused kernel skips BF16 rounding
  at a public boundary it is a policy change, not allowed silently). LDS/register budgets
  must stay <=64 KiB; no workspace bloat; capacity queries updated.

### O3 (P0, G3/G4) - GDN prefill chunk kernel and fused decode recurrence

- Hypothesis: current `for t<T` calling `gdn_recurrent_token` (two launches: pred + update)
  per GDN layer per token causes 36*T launches (864 at T=24) and 3 MiB state traffic per
  layer per token (1,296 MiB per 24-token prefill); state row 128 floats fits 4 VGPR/lane
  in one warp, so it can stay in registers across all T tokens of a chunk.
- Kernel design:
  1. **Fused recurrence, warp = one state row dv of one head**: load `S[head][dv][0..127]`
     into 4 FP32 VGPR/lane once; loop t=0..T-1: `pred = warp_sum(S * k_t)`,
     `alpha = expf(g_t)`, `delta = beta_t * (v_t - alpha*pred)`, `S = alpha*S + delta*k_t`,
     `o_t[dv] = warp_sum(S * q_t)` (keep exact FP32 accumulation order matching existing
     kernels: same lane<c mapping and warp_sum; alpha precomputed once per token/head in
     control kernel or lane 0 broadcast). Stage k_t/q_t (2 x 128 FP32 = 1 KiB) in LDS per
     block/head shared across 8 warps (or rely on L1; probe both). Write state once after the
     T-loop (one prefill) or after t=0 (decode). For decode T=1, this fuses pred+update into
     one kernel.
  2. **Grid/occupancy**: 8 warps (256 threads, 8 dv rows of one head) per block, 16 blocks
     per head x 16 heads = 256 blocks over 80 SIMD32 (or 512 threads/16 warps = 128 blocks);
     tune against `.vgpr_count` (~30-40 VGPR) and LDS 1 KiB. Prefill T=24: 2048 warps total
     vs 80 SIMD32 -> good fill.
  3. **Conv+SiLU+state**: keep decode fused into qkv linear epilogue (flow doc); for prefill,
     avoid the serial-for-T per-channel loop (only 24 blocks = 6144 threads, low occupancy).
     Compute per-token conv outputs in parallel across `(channel, token)` from extended
     input `[last 3 state tokens + T new tokens]` x conv weights [C,4], then update the
     3-token conv state in a small tail step; preserves BF16 state publication semantics.
  4. Optional P2: chunkwise WY/parallel scan for very long prompts (2406.06484, 2412.06464,
     2611.32039) as a separately named route with its own oracle criterion; do not replace
     token-sequential fixed order by default.
- Expected: removes 864 launches and ~1.26 GiB state read/write for T=24 (state traffic
  36 MiB total prefill), likely 20-40 ms off the 88 ms prefill baseline; decode removes 18
  launches and ~18 MiB redundant state read (~0.05 ms) plus gdn control redundancy.
- Correctness/risks: exact same recurrence/order vs token-step oracle (bitwise if same FMA
  order), FP64 oracle on real shapes, zero/edge gating (alpha=0), T=1 vs T=24 equivalence,
  state layout `[head][dv][dqk]` unchanged; expf precision: compute alpha once in existing
  control kernel to avoid mismatch; LDS k/q staging requires barrier if shared across warps.

### O4 (P0, G5) - HIP graph, StepArgs, output ring, and trace decomposition

- Hypothesis: eager launches and per-token ids upload / argmax D2H sync are a large part of
  the 7.15 ms decode; graph capture + device-side next-token/positions + single bounded async
  output ring removes host/launch gaps (traces may show node gaps remain under WDDM).
- Design: capture steady-state decode per `(W, B, ContextBucket, linear-policy, route)` with
  stable buffers; keep `StepArgs` device block and only upload at request/prompt/bucket/
  batch-membership boundary; write next token id/positions/argmax device-side; host polls
  output ring via `hipEventQuery` with backoff or mapped pinned memory with system-scope
  fences (probe). Keep eager path for correctness and trace. Before/after decomposition:
  record `--trace` per-op and gap data for the current eager baseline (24-token prefill,
  128-token decode, 24 prefill chunk) and preserve as baseline JSON. Measure trace-on/off floor.
- Expected: P3 gate (host enqueue < GPU busy, no gap >50 us inside step, or graph launch
  <=200 us); zero steady-state H2D/sync/alloc except one output-ring copy per step
  (classified in transfer trap). Must not hide boundary updates.
- Risks: HIP graphs on WDDM/ROCm 10.x may have instantiation/gap issues; fall back to eager
  with fusions documented; no allocations/handles/library calls inside capture.

### O5 (P1, G3/G5 probe-gated) - A16-fast scaled FP16 `V_DOT2_F32_F16` route and LUT conflict control

- Hypothesis: exact FP16 weights `{0,+-1}` with normalized rotated activations scaled by a
  power of two per 32-slice can use `V_DOT2_F32_F16` (2 MACs/instruction vs 1 FMA) to halve
  FMA issue; LUT can shrink from 81 x 16 B FP32 (1296 B) to 81 x 8 B half4 (648 B), reducing
  bank pressure; flagged slices (wide exponent span, overflow, subnormal, non-finite) fall
  back to exact FP32 FMA.
- Expected: if issue-bound (prefill 24+ tokens; decode only if instruction-bound), up to ~2x
  fewer arithmetic instructions; potential prefill 8.5 -> ~4.5-5 ms compute floor plus prep.
  Adopt only if it beats A16-exact at a measured T regime AND passes the A16 extreme-range
  oracle including flagged-fallback coverage; else record negative and keep A16-exact.
- Risks: FP16 10-bit mantissa/rounding; scale/exponent overflow; extra prep kernel/pack bytes
  and metadata; LUT bank conflicts; mixed-policy dispatch must be explicit per T and traced.

### O6 (P1, G3/G5 opt-in) - A8 route via `V_DOT4_I32_I8` with FP32 per-32 scale and exact int32 sum

- Design as flow doc: producer emits normalized R(x), quantize each 32-slice to int8 with
  FP32 scale (no FP16 overflow for BF16-range activations) + exact int32 sum; decode trit
  bytes to signed int8 via LUT/masks, run `sdot4`/`V_DOT4_I32_I8` across two accumulator
  chains, `net = acc - sum_i32`, contribution `float(net) * scale_f32 * d_f32`, FP32
  accum in fixed order; test natural vs plane weight layout. Zero slice -> zero scale/sum.
- Expected: 4x fewer MAC issue slots vs FP32 FMA; big prefill win (issue-bound), decode only
  if instruction-bound; metadata 512 B/token at K=2048 / 1,536 B at K=6144.
- Gate: explicit `--linear-policy allow-a8`/TOML only; report accuracy vs A16 and FP64
  (KLD/perplexity/top-1/greedy agreement) and performance separately; never default.
  Watch dequant/repack overhead (QServe/QoQ warning) and dot4 instruction throughput
  (probe it: 8-bit dot4 may be full-rate on RDNA2 or half-rate; measure). A4 via dot8 is out
  of policy until an explicit `AllowA4` product decision.

### O7 (P1, G4/G5) - Attention: GQA-shared prefill tiles, split-KV decode, fused epilogue

- Hypothesis: current attention block is per (token, query head), so the 4 query heads in a
  GQA group re-read K/V up to 4x; at 8K context default KV is 100.7 MB across 6 layers and
  attention decode KV traffic becomes comparable to weight streaming. Sharing K/V and tiling
  reduces HBM/L2 traffic and raises occupancy.
- Designs:
  1. Prefill flash tile Bq=16 x Bkv=32, LDS <=64 KiB (Q 8 KiB + K/V 16+16 KiB + scores 2 KiB;
     static+dynamic check, 64-bank swizzle; no DS_READ_TR), one block processes all 4 query
     heads of a KV head (K/V loaded once per tile, reused across 4 Q heads x 16 tokens).
  2. Decode split-KV over 32/64-key blocks with deterministic fixed-order merge fused with
     gate + hidden rotate/pack (O2); no atomics; merge order independent of wave completion.
  3. Keep default BF16 Q/K/V boundaries, BF16 K cache, `FP16_RNE(BF16 input)` V cache, FP32
     FMA/softmax/accumulation; optional range-safe power-of-two scaled FP16 dot2 route is a
     separately probed/qualified fast path (SageAttention-style Q/K smoothing only as a
     separate opt-in route; changes arithmetic, needs extreme-range oracle and fallback).
  4. Optional ROT4 (O9) plugs into the same layout with inverse H256 applied once after merge.
- Expected: up to 4x less KV traffic; large long-context decode gains once KV exceeds L2/IC;
  small prefill gain at T=24 (attention <1 GFLOP there) but P2 prefill 512/2048 benefits.
- Risks: LDS swizzle/bank conflicts, register pressure with 4 Q heads, deterministic merge
  equivalence split vs non-split, GQA group boundary, causal/ragged masks.

### O8 (P1, G0/G5) - Memory-hierarchy, cache-policy, LUT/LDS and occupancy probes

- Hypotheses: (a) streaming 418 MB weights through L2 evicts 18 MiB GDN state, 100 MB KV and
  6.9 MB F32 controls; no-allocate/streaming hints on weight loads (documented-only GLC/DLC/
  SLC modifiers; probe semantics) could preserve state/KV in L2/IC; (b) 81-entry LUT random
  16 B reads cause bank conflicts; (c) occupancy/launch bounds/wave-group shape and direct-
  to-LDS path affect GEMV throughput.
- Probes (G0 extension, trace-visible): sustained read bandwidth vs footprint (4, 8, 16, 32,
  48, 96, 128, 256, 418 MB) for weights/state/KV-sized buffers; decode A/B with hinted
  weight loads vs default (bytes/timing); LDS bank-conflict microbench for LUT index
  patterns/replication factors and stride-7 decode reads; direct-to-LDS coalesced row load
  bandwidth; occupancy/VGPR/spill sweep; verify 32 vs 64 bank WGP view; test state-in-IC
  retention (GDN layer timing with/without interleaved weight streaming).
- Rule: no Infinity Cache hit counters exist [ROCm roofline docs]; infer from footprint
  curves and effective bandwidth. Adopt a hint/tile only on measured gain > noise floor.
- Expected: 0-15% decode/attention improvement from cache retention/hints if state/KV misses
  are real; otherwise negative result recorded and no claim.

### O9 (P2, after G4; G5 opt-in) - ROT4 rotated 4-bit KV profile

- Design: native `nvfp4` rotated codec (E2M1 codes + UE4M3 scale per 16, D256 normalized
  Hadamard after norm/RoPE), exact upstream rounding/nibble/zero rules; 3,456 B/token vs
  12,288 B/token (3.56x) for 2B's 6 attention layers. Encode Q/K/V rotation coherence per
  `LONG_CONTEXT_KV_NOTES.md`; store/merge partials in rotated V domain, inverse H256 once in
  fused decode epilogue; never multiply gate in rotated space; no unchecked BF16->FP16 Q;
  default attention arithmetic FP32 FMA with FP64 oracle on represented stored bytes.
- Gate: byte-for-byte codec test vs upstream reference for identical BF16 inputs; rotation/
  coherence across prompt/ragged/decode-masked/unmasked/replay/context copy/snapshot (reject
  cross-format restore); quality KLD/perplexity/top-1/long-context recall vs default BF16/
  FP16 KV and FP16 profile; explicit `--kv rot4` only; start after G4 and do not delay G7.
- Expected: VRAM/bandwidth savings at long context (8K: 28.3 MB vs 100.7 MB; 1M tokens:
  ~3.62 GB vs 12.88 GB); decode speedup only when attention KV traffic is significant; test
  1K/2K/4K/8K/32K scaling and report optics. Literature [2501.16383, 2401.18079, 2402.02750,
  2405.04532, 2502.02617, 2404.00456, 2509.25149] informs outlier/sink guards and quality
  tests, but codec must match upstream nvfp4 unless a distinct profile is approved.

### O10 (P2, post-G4 opt-in) - Context-lookup speculative decoding with GDN state recovery

- Hypothesis: once decode approaches weight-stream floor (~1.1-1.5 ms), verifying k draft
  tokens in one T>1 pass (weights read once) can raise tokens/s 1.5-2.5x on repetitive/code/
  summarization workloads if acceptance is high; on random text it can regress.
- Design: start with **linear-chain training-free n-gram/lookup drafter** (REST/SSSD/Cacheback;
  bounded hash table over prompt+generated tokens; draft length k <= 4-6, threshold tuned).
  Target verification runs through the same GEMM/prefill kernels at T=1+k. For GDN layers,
  do not snapshot 18 MiB per draft position; use factorized/compact state verification or
  accepted-prefix recomputation of GDN layers only (P2 research per SpecLA/Twig); for KV
  layers append only accepted tokens (masked write) and rollback/reject mask must leave
  cache bytes/state exactly as before verification. Greedy lossless acceptance is exact:
  accept longest matching prefix of target greedy outputs, verify rejected position logits
  from the same pass; next step state equals target-only run within policy criterion (add a
  strong preference for bitwise equality on greedy logits).
- Gate: oracle test for acceptance/rollback/state reconstruction on synthetic fixtures and
  real prompts; A/B tokens/s, p50/p95 latency, acceptance-length distribution, regression
  report on non-repetitive prompts; explicit opt-in; never default before G4/G5; do not
  delay G7. Literature [2211.17192, 2311.08252, 2411.05894, 2511.21699, 2601.11580,
  2604.02047, 2607.16673, 2608.01651] supports lossless design and warns verification cost
  and acceptance variance dominate.

### O11 (P2, G7) - Disk-backed routed-expert MoE tier (Basalt-adapted, named target first)

- Contract reminders: named MoE GGUF target and native block routes required before G7 code;
  dense/backbone/shared experts/router/norm/attention/GDN stay resident in RAM+VRAM as
  stored; only routed-expert GGUF extents are file-backed or host-cached; no repack/alt
  formats; no hot-path per-layer D2H routing readback; no host spin without fence;
  fixed-order combine independent of CPU/IO completion; placement rounding deltas quantified
  vs FP64 oracle.
- Tier/caching design:
  1. **Cache policy**: implement deterministic baselines first: LRU, LFU, decayed-LFU with
     per-layer quotas, admission hysteresis/claim caps (Basalt), and **Least-Stale /
     layer-sequential** (SpecMD) plus recency-frequency hybrid (FlashMoE). Replay routing
     traces offline over budget/cache-size sweeps to select; profile save/load deterministic
     given routing history. Do not default to prefetch: lag-1 identical expert sets 0.26%
     and U(4)=18.98 > 16 slots on Qwen3-235B 4-bit trace [2612.15529]; Bevy warns prefetch
     can hurt when cache hits are high [2611.04794]; SpecMD shows LRU/LFU miss locality
     assumptions [2602.03921]. Keep a small non-evicting fetch scratch for cold single-use
     rows; side-stream promotions at safe gaps; no evicting hot decode slots for prefill
     bursts (borrow/refill budget, per Strata).
  2. **I/O/staging**: bounded pinned host staging ring (e.g. 16-32 slots) with Windows
     `FILE_FLAG_OVERLAPPED|FILE_FLAG_RANDOM_ACCESS` aligned 4 KiB IOCP reads, 32 KiB+
     chunks (LLM-in-a-flash), group all prompt/decode rows by expert so one read/H2D serves
     all; cached vs unbuffered read A/B; probe pinned caps/large pages/sliced registration
     and WDDM page-table cost; never assume CUDA caps. Overlap disk->pinned->VRAM with
     resident-expert compute; per-slot copy events; trace queue depth/waits/bytes.
  3. **Region/placement**: VRAM expert bank with per-layer quota slots, exact per-expert
     extents/alignment from GGUF metadata; pinned host cache of top hotness-ranked experts
     within budget (Basalt/EdgeMoE hot/cold split); disk for remainder; optional CPU share
     computed from pinned stored blocks with AVX2 kernels (T-MAC/bitnet.cpp style LUT/AVX2
     dot, exact and independently tested); per-miss split CPU vs GPU using measured
     `cpu_us` vs `bus_us` (Basalt/Fiddler), fixed combine order; no adaptive gating,
     low-precision substitution, expert skipping, or expert deferral.
  4. **Scheduling/graph**: all-resident layers stay in graph; when a layer may miss, break
     graph at that layer and run host-scheduled eager MoE segment after routing IDs appear
     via async device ring (no blocking D2H, no GPU wait on host flags); stage next layer's
     reads only when prediction is safe/known (e.g. current layer routing complete or
     grouped lookahead from host-visible devices); record node gaps and per-layer idle in
     trace. If multiple concurrent requests are enabled, consider Bevy-style runahead
     interleaving to expose demand without prediction; single-request latency mode stays
     demand-driven.
  5. **Prefill/chunking**: expose configurable prefill chunk; larger chunks can amortize
     expert reads per expert across tokens but borrow/refill cache slots; measure prefill +
     decode jointly (Strata lesson). Use non-evicting staging for prompt-only experts; group
     rows per expert; bounded lookahead I/O ring; avoid tail-evicting warm decode cache.
  6. **Observability**: MoE trace fields per flow doc (per-step/layer expert ids/rows, tier
     hits, disk bytes/latency/queue depth, pinned ring waits, H2D bytes/time, cache
     hits/evictions/promotions/victims, admission swaps, CPU vs GPU time, combine order,
     storage-policy proof that dense tensors never disk-read). Synthetic tiny MoE fixtures
     for unit/oracle/fault injection before named target.
- Expected: literature gains relative to LRU/prefetch/RAM baselines 1.2-3.5x on their
  workloads [2611.04794, 2602.03921, 2501.10375, 2402.07033, 2608.16157]; our decoded
  single-request performance depends on target expert size/cache ratio; judge only by
  measured replay+live A/B. Risks: stickiness of policies, SSD/NTFS contention, WDDM
  sync overhead, CPU share memory bandwidth (~48 GB/s DDR4 dual-channel) and AVX2 peak.

### O12 (P2 research, not default) - State/KV compression and paged long-context tiers

- SPARE [2611.07552] (PCA recurrent-state compression, 4x state), PolarQuant [2502.02617]
  (polar KV), InfiniGen [2406.19707] (KV prefetch/selection), SGLang radix prefix cache
  [2312.07104], and future page-aligned Windows KV tier after G7. All change represented
  tensors or selection; require distinct opt-in profile IDs, explicit coherence/rollback,
  and quality gates; do not let them delay G4 or G7.

## 3. Test and experiment matrix (mapped to flow-doc gates)

Protocol for every A/B below: warm process, interleaved A/B rounds (e.g. 20 rounds x 5
reps, fixed workload/seed, identical baseline code compiled in), report median of per-run
medians, spread/worst run, identical-code noise-floor metric, `--trace` floor (trace
off/on <=1-2%), preserved baseline JSON/anchors; correctness rerun after each change;
every GPU test proves dispatch count >0. Never compare cold idle-GPU processes.

| Change | Unit/oracle proof (G2/G3/G4) | Microbench + trace traps | End-to-end A/B and gate exit |
|---|---|---|---|
| O1 PTQ GEMV layout (direct vs coalesced LDS; Group/block/warp) | FP64 naive decoder on real PTQ tensors; bitwise A16-exact vs current per-column; T=1..24 shapes; subnormal/zero/large FP16 `d`; batch invariance across T buckets | Single-projection microbench (2048x2048, 6144x2048, 6144x6144, head 248320x2048) at T=1,8,24; bytes read/written = 28 B/block + scales, no x-amplification; grid/block/LDS/VGPR; disasm LDS bank patterns; LUT index exhaustive | G4/G5 P1: decode <=2.0 ms median, stretch <=1.25x floor; P2: 24-token prefill <=25 ms, stretch 12-15 ms; 512/2048 chunk TFLOP/s; interleaved A/B + accuracy rerun |
| O1/O2/O7 GEMM/attention tiling | Same oracle; fused-vs-unfused bitwise; split vs non-split attention merge; causal/ragged masks; chunk-vs-step equivalence | LSU/LDS bandwidth, bank-conflict counters via time; LDS <=64 KiB static+dynamic; occupancy; graph node gaps | P2 prefill 24/512/2048; P1 decode; per-op regression <=noise/5% |
| O2 producer/epilogue fusions | Full-formula FP64 oracle; bitwise fused vs unfused for same route (in-register BF16 rounding); zero/tail tokens | Trace dispatch: launch count drops, intermediate bytes drop, no hidden alloc/workspace query, proof rotate kernels zero | A/B same workload; launch/gap counts; P3 host enqueue/gap gate; P5 regression |
| O3 GDN fused recurrence/chunk | Bitwise vs token-step route (fixed lane/FMA order); independent FP64 oracle; T=1..24 chunk vs step; gating alpha=0/1; conv state carry; zero-state | State bytes read/written: 36 MiB/prefill vs current multiples; launches (expect 864 fewer at T=24); grid/block/VGPR/LDS; per-op time | P2 prefill 24/512; P1 decode; accuracy rerun; if chunk-parallel scan route added, separate criterion, no cross-route bitwise claim |
| O4 graph/StepArgs/output ring | Graph vs eager parity; repeat buckets/width changes/context buckets; boundary StepArgs upload tests; zero init/poison | Transfer trap: zero steady-state H2D/sync/alloc except one classified async output-ring transfer; node-gap distribution (<50 us no gap) or graph launch <=200 us; capture retention/snapshot | P3 gate; eager fallback preserved; A/B replay vs eager; WDDM event-poll test with backoff |
| O5 A16-fast scaled FP16 dot2 | A16 extreme-range oracle (wide exponents, overflow/underflow/subnormal, non-finite policy fallbacks); flagged-slice fallback coverage; compare vs A16-exact criterion | Instruction mix/issue count, LUT bytes/conflicts, fallback fraction, prep bytes/time; probe dot2 issue rate/rounding | Per-T selector A/B; adopt only if passes oracle and beats A16-exact at measured regime; otherwise documented negative |
| O6 A8 opt-in dot4 | A8 policy criterion vs FP64; per-32 scale FP32 + int32 sum exact; zero slice/clamp/range overflow; KLD/PPL/top-1/greedy agreement vs A16 and FP64 | Issue count, dot4 rate, layout natural vs plane, metadata bytes (512/1536 B/token), no default path | Separate A16 vs A8 report; opt-in policy recorded in startup/trace; P2 prefill TFLOP/s; never default |
| O7 attention (GQA/flash/split-KV) | Split vs non-split fixed-order merge; default cache bytes asserted (BF16 K/FP16_RNE V); optional scaled-FP16 QK route needs range oracle + fallback; long context recall | KV bytes read vs theoretical; LDS swizzle/bank conflicts; occupancy; 1K/2K/4K/8K context latency scaling | P1 decode at 1K/4K/8K; P2 prefill 512/2048; no silent policy switch; per-op trace |
| O8 cache hints/LUT/LDS/occupancy | Numeric equivalence for any hint-only change; LUT index exhaustive | Footprint bandwidth sweep (4-418 MB), L2/IC working-set A/B, weight-load hint A/B, LDS conflict stride sweep, direct-to-LDS bandwidth, VGPR/spill/occupancy; no fabricated IC hit counters | Adopt only measured >floor gain; record negative results; anchors updated in trace/report |
| O9 ROT4 KV | Byte-for-byte codec vs upstream for identical BF16; FP64 oracle on stored bytes; rotation/coherence prompt/ragged/decode/replay/context/snapshot; reject cross-format restore; KLD/PPL/top-1/long-recall vs default+FP16 | Stored bytes 3,456 vs 12,288 B/token; unpack/rotation issue cost; LDS<=64 KiB; long-context attention bytes/bandwidth | Explicit opt-in only; quality + speed gates after G4; do not delay G7 |
| O10 lookup speculation | Lossless greedy/verification oracle; rollback of KV + GDN conv/recurrent state exactly (bitwise target vs speculative sequence); max draft lengths | Acceptance length distribution; extra verification bytes/time; zero hidden alloc; transfer/sync traps | Opt-in post-G4; A/B tokens/s + p50/p95 on repetitive vs random prompts; report regressions; not in G7 critical path |
| O11 MoE G7 | Tiny synthetic MoE fixtures + named target; FP64 naive expert oracle per placement (VRAM/RAM/disk/CPU) and placement rounding deltas; deterministic routing/cache/profile; fault injection short reads/truncated file/cancel/error; release-fence combine test | Disk random read bandwidth/latency vs chunk size/QD/threads (cached vs unbuffered, 4 KiB aligned); pinned H2D ring overlap; per-layer/expert trace fields; queue depth/waits/evictions/promotions/CPU vs GPU ms; storage-policy proof dense never disk-read; no hot D2H | Replay policies first (LRU/LFU/decayed-LFU/Least-Stale/hybrid; prefetch off/on; CPU share 0..cap; chunk sizes; concurrency 1 vs N); live all-resident vs streamed vs CPU; G7 exit + dense 2B regression suite |
| Cross-cutting policy/regression | A16 oracle + model logits/perplexity/token agreement; A16 vs A8 separate; fused/boundary tests; poisoned memory init | Trace on/off floor; dispatch proof >0 for GPU tests; per-op budget; baseline JSON preserved | P5: no unexplained per-op regression >max(variance,5%); correctness rerun; interleaved medians |

## 4. Explicit rejects and constraints

- **Build purity / no CUDA**: no CUDA code, headers, shadow headers, PTX, cuBLAS/CUTLASS,
  CUDA Green Contexts (GC-MoE [2611.04222]), or `.basalt`/conversion-based runtime. MARLIN,
  LUT-GEMM, T-MAC, QServe, KTransformers and Fiddler are design evidence only; their CUDA/AMX/
  AVX512 implementations are not portable to Windows HIP / gfx1031 / Ryzen 5600X (AVX2 only).
- **Storage as stored**: dense Qwen3.5-2B stays resident in RAM+VRAM with stored 28 B/128-value
  PTQ1_0 blocks, embedded FP16 scales, folded Hadamard layout; no mandatory repack/BF16 or
  FP16 expansion, no disk-streaming dense weights, no runtime weight transposition. For MoE,
  only routed-expert GGUF extents are tiered; dense/backbone/shared stay resident. Reject
  ZipMoE lossless recompression [2601.21198], APRO-MoE nested/dual precision [2612.16084],
  HOBBIT low-precision replacement [2411.01433], Dynamic Expert Quantization [2511.15015],
  QuIP#/QuaRot/SpinQuant/FlatQuant runtime rotations [2402.04396, 2404.00456, 2405.16406,
  2410.09426] for existing stored artifacts (conversion-side only), and any format alias
  (nvfp4 != symmetric INT4 != k8v4 != int8).
- **Precision policy**: default `LinearPolicy::A16Only`; no silent q8/A8 activation quantization;
  A8 only explicit `--linear-policy allow-a8`/TOML with FP32 scale + exact int32 sum and
  accuracy report; `AllowA4` rejected until an A4 route is explicitly approved (dot8 only
  for such a future route). A16-fast scaled FP16 dot2 is probe-gated, must pass A16
  extreme-range oracle/fallback and beat A16-exact, never default silently. Default attention/
  KV is BF16 K + `FP16_RNE(BF16 input)` V with FP32 FMA/softmax; FP16 KV, FP8 KV, INT8 KV,
  ROT4 are explicit profiles. ROT4 starts after G4 baseline, opt-in only, never aliases
  other formats, must pass byte-for-byte codec/coherence/quality gates and not delay G7.
  No unchecked BF16->FP16 Q; no cross-route bitwise equality claims (A16 vs A8 vs FP16 vs
  FP64 oracle distributions reported).
- **Numerical semantics**: no adaptive gating/top-k changes (AdapMoE [2408.10284],
  ExpertFlow [2410.17954]), no expert skipping/deferral (KTransformers Expert Deferral,
  Basalt route-tail-skip), no lossy KV token selection (InfiniGen) or lossy state truncation
  (SPARE) as default, no routing replacement/prerouter trained heads (Pre-gated MoE
  [2308.12066], Edge0 [2609.18063]) unless an explicit model/product change provides them;
  no MTP/vision/trained drafters (Medusa/EAGLE-3 [2401.10774, 2503.01840]) until G8/scope;
  no speculative decoding default before lossless oracle/state rollback tests and measured
  A/B (SpecLA/Twig required for GDN state) [2607.16673, 2608.01651]; no checkpointed 18 MiB
  snapshot per draft token as a hot-path design.
- **MoE policy**: naive next-layer/last-token expert prefetch as default rejected by trace
  evidence [2612.15529: lag-1 identical 0.26%, U(4)=18.98] and by Bevy's finding that
  prefetch can hurt with an expert cache [2611.04794]; LRU alone is a baseline not a final
  policy [2602.03921, 2511.05814, 2601.17063]. No per-layer blocking D2H routing/count
  readbacks or host spin flags; no pausing a captured graph for disk I/O (break at MoE layer
  instead); no generic MoE machinery before a named target (G7). No MFlashKV/XIO/RDMA,
  Linux kernel module, or CUDA local-NVMe path [2612.09588]; no claim of SSD throughput
  from WSL2/ext4 numbers without Windows NTFS/IOCP probes.
- **Execution model / hardware**: no cooperative launch, grid sync, persistent/cooperative
  megakernel or software global barrier (hardware reports `cooperativeLaunch=0`,
  `hasDynamicParallelism=0`); no split-K/atomics for PTQ projections; no reliance on
  `DS_READ_TR`, BF16 dot, mixed-sign `sudot*`, TMA, clusters, wave64, 16 B/lane direct-to-LDS
  or hidden allocations; no fake/assumed cache-policy modifiers before G0 probe; no
  cache-policy or IC hit-rate counters invented (ROCm docs state no counter separates IC
  hits from VRAM traffic); no unaligned 16 B block loads on 28 B blocks; keep 64 KiB LDS
  static+dynamic <= limit; no `ncu`/NVTX/RGP-only instrumentation or env-gated trace.
- **Host/WDDM**: dense weights never zero-copy/host-mapped in hot path (HIP docs: host
  pinned access traverses PCIe); mapped pinned memory only for MoE staging/output ring with
  system-scope fences; bounded pinned/RAM budgets with probe (do not assume CUDA/WDDM
  numbers); no blocking host sync/wait in steady-state decode; no per-token H2D/alloc/
  sync except the single classified output-ring transfer; no large-BAR assumptions; no
  full-host session snapshots (Strata lesson).
- **Reporting**: no unmeasured speedup claims from literature (1.2-3.4x numbers are other
  hardware/workloads); no "Infinity Cache achieved bandwidth" or "peak TOPS" claims;
  preserve baseline JSON and worst-case regressions; report A16/A8/ROT4/placement deltas
  separately; clearly label estimates vs measured results.

## 5. Suggested execution order (next steps)

1. **Now**: run and preserve `--trace` decomposition of 24-token prefill and 128-token decode
   (launch count, host/device gaps, per-op time/bytes, GDN state traffic, D2H/sync); add
   MoE-free trace fields only if missing; save baseline JSON.
2. **Week 1**: implement O3 (fused GDN pred+update decode and warp-per-row T-loop prefill)
   and O2 producer fusions (norm+rotate, conv+SiLU+state, SwiGLU+rotate, attention gate+rotate);
   prove bitwise/oracle equivalence and measure launch/byte reductions.
3. **Week 1-2**: implement and tune O1 GEMV/GEMM variants (coalesced LDS staging, x LDS,
   stride-7 conflict-free decode, pipeline, head 2-row/warp variant); microbench shapes then
   end-to-end A/B against G5 P1/P2 targets.
4. **Week 2**: O4 graph/StepArgs/output ring; verify P3 zero-steady-state-transfer contract;
   tune O7 attention GQA/flash/split-KV as trace shows attention share growing at 1K-8K.
5. **Then**: O5/O6 probes and opt-in reports; O8 cache/LUT/occupancy probes; only after G4
   baseline passes: O9 ROT4 opt-in, O10 lookup-spec opt-in, and G7 target selection + O11
   routing-trace replay for MoE cache policies.
