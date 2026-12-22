# Implementation TODO

Generated from the paper register in [TODO.md](TODO.md). Regenerate after register updates.

- [x] done and verified this phase
- [~] partial
- [ ] not implemented
- [!] rejected by measurement (kept as evidence)
- [R] needs retraining or a different stored format

## Done and verified this phase

- [x] Dense GGUF GEMM split-K for under-filled grids (`matmul_f32` `splitk_scratch`; deterministic fixed-order reduce, 8 MiB `gemm_split_ws`): Qwen3.8-Flash-Next short-prompt prefill 80.6 -> 121.0 tok/s (1.50x), worst shape Q5_K 320x10240 3.0 -> 20.4 GB/s per launch (5.9x), decode unchanged, ids identical; oracle `test_splitk_matmul` (q8_0 vs double host oracle 2.74e-05, split vs unsplit <= 1e-3, scratch guard bitwise)
- [x] Inkling2 device grouped MoE (all visits; grouped gate/up/down/reduce; ids match host path)
- [x] Q2_0 and NVFP4 grouped gate/up/down kernels with FP64 host oracles (`grouped_moe_q2_0`, `grouped_moe_nvfp4`)
- [x] Inkling2 capped-SwiGLU (situ) grouped gate/up with pair scale and caps (`grouped_moe_situ`)
- [x] NT=16 for block-64/NVFP4 grouped down (warm prefill 226.8 -> 239.6 tok/s)
- [x] Inkling2 host grouped fallback at 262K context (118.2 -> 161.6 tok/s, ids match)
- [x] Multi-entry exact prompt prefix cache (`NINFER_RDNA2_PREFIX_CACHE`): Gemma4 40x, Qwen3.5 65x, Inkling2 ~117x, Qwen4 ~670x full-hit; partial-hit 21.7x (Qwen3.5) / 4.6x (Inkling2) with ids matching
- [x] Partial-prefix regression test (`NINFER_RDNA2_PREFIX_TEST`) and the LCP-vs-entry-length restore bug fix
- [x] AVX2 host Q4_K/Q5_K/Q6_K dots with runtime dispatch (`src/rdna2/ops/ggml_host.h`): 5.47x/4.81x/10.57x over the scalar loops (q4_k 7.74 G MAC/s single-core), oracle PASS in `test_gguf_formats`
- [x] Prefill chunk default 512 -> 1024 (the qwen4exp cap): Qwen3.8-Flash-Next 2048-token prefill 59.6 -> 199.0 tok/s (3.3x, each expert read serves twice the tokens), decode unchanged, 2048 adds nothing

## Rejected by measurement

- [!] DirectStorage 1.3.0 / 1.4.0-preview1 for expert reads (`probe_ds`, SATA SSD): bypasses the OS page cache (0.29 vs 14.4 GB/s cached on the same extents) and with `ForceFileBuffering` still 7.7 vs 13.9 GB/s for plain cached reads - deep batched submission cannot beat OS-cache buffering here; overlapped/IOCP reads keeping buffering remain the direction

- [!] Grouped-down NT=32 (warm prefill 203.2 tok/s, Q2_0 72.2 / NVFP4 79.3 ms per visit)
- [!] Grouped-down shared-scale decode (Q2_0 62.9-74.5 ms vs 60.7 baseline)
- [!] Grouped-down float2 activation loads (Q2_0 74.5 ms)
- [!] Grouped-down 4-block register blocking (Q2_0 64.0 -> 74.9 ms)
- [!] Decode GEMV down, 8 rows per warp (decode 28.3 vs 32.7 tok/s)
- [!] DOT4=1 on Inkling2 (no change) and K2 (219 -> 133.8 tok/s)
- [!] Chain graph execution under WDDM (10.83 vs 8.77 ms/step)

## Partial - framework exists, gap remains

- [~] The Era of 1-bit LLMs - Ternary BitNet training recipe (2.1 Quantization, ternary weights and low-bit GEMM)
  - status: P: ternary PTQ1_0/PQ2_0/TQ artifact decode exists; training/int8-activation recipe not implemented
- [~] bitnet.cpp - Ternary LUT GEMM, I2_S (2.1 Quantization, ternary weights and low-bit GEMM)
  - status: P: PTQ1_0 LUT decode implemented; bitnet.cpp I2_S kernel/routes not
- [~] Pretraining LLMs with NVFP4 - NVFP4 training format (2.1 Quantization, ternary weights and low-bit GEMM)
  - status: P: NVFP4 decode (E2M1/E4M3) implemented for weights/KV; training method not
- [~] FlashAttention - IO-aware tiled online-softmax attention (2.2 Attention, KV cache and long context)
  - status: P: native tiled prefill/decode GQA attention exists; training/backward and full original feature set not
- [~] FlashAttention-2 - Better work partitioning (2.2 Attention, KV cache and long context)
  - status: P: some tiling/occupancy work; not full FA2 split/partition schedule
- [~] FlashDecoding++ - Split-KV decode blocks + softmax schedules (2.2 Attention, KV cache and long context)
  - status: P: multi-CTA split-KV + merge for the ROT and BF16 formats (oracles 1.49e-08 / 2.42e-08; 31K Gemma4 decode ROT 32.29 -> 46.1, BF16 36.0/35.7 -> 47.6/54.8 tok/s, ids identical); Inkling2 ROT and F16 default paths split (`attention_rot_split_kernel` / `attention_split_kernel` + finalize, oracles 4.66e-08/5.22e-08/f16 2.24e-07, 8K Inkling-2-Mini decode 9.22 -> 15.12/15.18 tok/s +64%, ids identical); KIVI split done (1.86e-08, 25.0 -> 47.2 tok/s). Remaining: softmax schedule variants
- [~] PagedAttention / vLLM - Block-paged KV and sharing (2.2 Attention, KV cache and long context)
  - status: P: 4 KiB paged/slab/evict pools for Laguna/Qwen4(ROT); no prefix sharing/continuous batching; new families not paged
- [~] FlagRot (ROT/HAV/FlagRot-QW codec reference) - Selective per-32 Hadamard flags in scale sign bits (2.2 Attention, KV cache and long context)
  - status: P: fixed Hadamard ROT4/NVFP4/FlagRot codecs exist flat; adaptive FlagRot selection/quality gate on Qwen4 not implemented; paged FlagRot rejected
- [~] TurboQuant / QJL codec reference - Polar + 1-bit QJL residual estimate (2.2 Attention, KV cache and long context)
  - status: P: flat QJL/KVLinC-QJL codecs implemented; paged variants rejected; no fused 3-bit TQ codec
- [~] LooM: Loop-Invariant Memory for Causal Encoder–Decoder Language Models - Publish loop-invariant KV once per layer; later loop passes reuse it (plus path search/planner/SWA replay in paper) (2.2 Attention, KV cache and long context)
  - status: P: opt-in `NINFER_RDNA2_INK_LOOM=1` KV sharing in `inkling2_loop` with `kv_owner`/`kv_write`, owner-only caches, skipped K/V ops/history on read-only passes, `INK_LOOM_MODE` variants (`publish` paper default, `pair_first`, `pair_last`, `pair_outer`, `overwrite`, `mid`) and `INK_LOOM_LAYERS` filters; kernel oracle and real e2e (1K/262K/1M, chunked, DSpark) verified. NLL pass: `publish` +0.679, best `mid` +0.126, ROT4 KV +0.032 with less memory - approximate on the per-visit-KV checkpoint (not lossless), default off; docs TODO section 1. Remaining NI: random-depth/static path search, skipped-layer publication reuse, learned planner, grouped memory, SWA replay prefill
- [~] Gated Delta Networks - GDN recurrence and chunkwise form (2.3 GDN / linear attention recurrence)
  - status: P: exact recurrence/state update implemented; chunkwise parallel training/prefill algorithm not
- [~] Conditional Memory via Scalable Lookup (Engram) - O(1) N-gram lookup as a complementary sparsity axis (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: P: Engram lookup implemented for `hy_v4_flash` (2/3-gram hash token map, per-layer table lookup, RMS key/value gate, residual update) and n-gram/PLE tables for Qwen4; remaining: deadline-based table tiers, learned MoE/Engram allocation (training-side)
- [~] DeepSeek-V3 Technical Report - MLA, auxiliary-loss-free routing, MTP (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: P: latent MLA/compressed KV and MTP companion paths for DeepSeek4/41; no DeepSeek-V3 model runtime, no auxiliary-free balancing training
- [~] Fast Inference of MoE with Offloading - LRU expert cache + speculative prefetch (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: P: heat-decayed expert cache and prefetch ring exist; no learned/LRU-only policy or speculative prefetch default
- [~] MoE-Infinity - Request-level activation expert prefetch (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: P: `prefetch_active_experts` issues async expert prefetch at 9 call sites (Inkling2/Qwen3.5/Gemma4/K2/DeepSeek/Flint paths); cross-request activation prefetch and its scheduler not
- [~] In-depth Analysis on Caching/Pre-fetching in MoE - LFU vs LRU trace study (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: P: decayed-heat cache exists; trace replay/learned policy harness not
- [~] Static Batching of Irregular Workloads on GPUs - Device-built grouped task tables (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: P: `moe_build_device_jobs_f32` device job table exists for DeepSeek2-style grouped routing and now Inkling2 (grouped gate/up/down/reduce over Q2_0 and NVFP4 block-64 expert weights, oracle-verified); not universal across all runtimes
- [~] Tideway - 3-tier expert storage, heat/pin policies (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: P: 3-tier VRAM/RAM/disk store, heat quotas, pinned host slabs, per-layer host quotas exist; cross-request dedup pools, variable per-phase tensor layouts/repacking not
- [~] Seppia - 3-tier cache + spec verification + codecs (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: P: cache/heat/pin and DFlash/MTP opt-in capabilities exist; remaining DFlash2/Suffix drafter for Qwen4/Inkling2, CUDA Mega-Graph, W4A8/int8 KV default, host-pinned PLE table not ported
- [~] Strata - n-gram hash, expert cache, CPU miss share (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: P: n-gram/context lookup and heat cache exist; CPU miss-share/AVX2 pool and Strata server not ported
- [~] Basalt - 3-tier cache, per-layer quotas, pinned slabs, prefetch, WDDM lessons (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: P: per-layer VRAM/host quotas, decayed heat, protected pins, lazy pinned 16-slot host slabs, overlapped-read prefetch ring, WDDM lessons implemented; CPU expert share/AVX2 kernels, IOCP/direct-read tuning, cross-request borrowing/dedup, `.basalt` format and route-tail skip not
- [~] LookAtMyQuant - KL-measured trellis quantization compiler + flash-split runtime (hot weights resident, cold experts via `os.pread` LRU), two-tier K2V1 KV, prompt prefix cache, paged continuous batching (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: P/EV: heat-decayed expert cache with disk streaming, host-backed/paged KV and streaming n-gram/PLE tables already exist; hot-bucket PLE pinning, 16-way parallel table reads, exact prefix cache and continuous batching not ported; trellis formats (`rtr1-4`, `lm4-8`) and their packed HF checkpoints are conversion-side / not GGUF as-stored, so the model itself is EV methods-only
- [~] DeepSeek-V4.1-Flash report - Compressed latent/indexer KV, SWA bounded replay, DSpark, mHC (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: P: cross-layer KV/index reuse, compressed caches, SWA bounded replay (`NINFER_RDNA2_DS41_REPLAY=1`) implemented; full DSpark Markov/multi-stage drafter, Single-Pass mHC, encoder SWA replay, prefix cache of replay state, overlapped Engram reads not
- [~] Fast Inference from Transformers via Speculative Decoding - Draft-then-verify lossless acceptance (2.5 Speculative decoding and drafting)
  - status: P: target verification of MTP/DSpark/DFlash drafts implemented; sampled rejection-sampling path not universal
- [~] Multi-token Prediction - MTP objective (2.5 Speculative decoding and drafting)
  - status: P: MTP heads supported when artifact carries them (Qwen35/4/DeepSeek4 preview); no MTP training/conversion-side producer
- [~] REST - Retrieval-based suffix drafting (2.5 Speculative decoding and drafting)
  - status: P: context lookup/multi-token drafts exist; full retrieval index/suffix data structure not
- [~] SSSD - N-gram speculative decoding (2.5 Speculative decoding and drafting)
  - status: P: context lookup exists; hardware-adaptive depth/tree policy not
- [~] FlexGen - Cost-model placement/batching/offload (2.6 Systems, scheduling and measurement papers)
  - status: P: 3-tier weight/KV offload exists; offline placement search and batching not
- [~] LLM in a flash - Flash-backed inference, large aligned reads (2.6 Systems, scheduling and measurement papers)
  - status: P: whole-expert grouped reads and bounded staging exist; no window/skip activation (lossy), IOCP/O_DIRECT tuning not complete
- [~] Sarathi-Serve - Chunked prefill + stall-free batching (2.6 Systems, scheduling and measurement papers)
  - status: P: `prefill_chunk` exists; mixed prefill/decode serving scheduler not
- [~] SGLang / RadixAttention - Radix prefix cache (2.6 Systems, scheduling and measurement papers)
  - status: P: multi-entry exact prefix cache (`NINFER_RDNA2_PREFIX_CACHE`, 4 LRU entries, longest full-prefix match) for Gemma4/Qwen3.5/Qwen4/Inkling2 with measured 40-671x full-hit and 4.6-21.7x partial-hit prefill reuse; radix node sharing/dedup of stored state and a serving scheduler not (opaque state snapshots are per entry)
- [~] Taming Bitwise Behavior in GPU Kernels with Tensor Core - Reduction-order invariance checks (2.6 Systems, scheduling and measurement papers)
  - status: P: fixed-order routes/oracle tests exist; no static bitwise checker
- [~] God Does Not Play Dice: Batch Invariance - Batch-invariance kernel audit (2.6 Systems, scheduling and measurement papers)
  - status: P: `test_batch_invariance` covers GQA attention (BF16/ROT4/KIVI), KIVI store chunking, RMSNorm, dense Q4_K matmul and grouped MoE: ROT4/KIVI store/RMSNorm/matmul/grouped MoE bitwise; BF16 1.79e-07, KIVI 0.373 measured and reported; GDN multi-token covered by its own PASS test

- [~] PowerInfer - Hot/cold neuron CPU-GPU split (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: P: AVX2 host expert dots + routed SwiGLU kernel exist in `src/rdna2/ops/ggml_host.h`; no hot/cold split or runtime CPU share
- [~] Fiddler - CPU/GPU per-expert orchestration + CPU kernels (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: P: AVX2 host Q4_K/Q5_K/Q6_K dots + routed SwiGLU in `src/rdna2/ops/ggml_host.h` (5.47x/4.81x/10.57x over scalar, q4_k 7.74 G MAC/s single-core, oracles PASS, MXFP4 too); CPU share wired end to end in the Qwen3.5 MoE path (`NINFER_RDNA2_CPU_SHARE`, route partition + worker pool + H2D merge, ids identical) but measured 1.03 vs 20.43 tok/s at share 50 on the RX 6700 XT + Zen 3 with MXFP4 experts - opt-in only

- [~] KIVI - Asymmetric per-channel K / per-token V 2-bit KV (2.2 Attention, KV cache and long context)
  - status: P: implemented on the generic ROT path and Inkling2, 2-bit V and the K2V1 1-bit V tier (`kivi-k2v1`); oracles PASS (generic packed vs host softmax v1=0/packed_v1=3.85e-07, Inkling2 vs BF16), Gemma4/Qwen3.5 ids match BF16 KV, Inkling2 NLL 1.17402 (2-bit V) / 1.2625 (1-bit V) vs 1.16982 default. QSA sparse (qwen4exp) supports kivi (oracle max_abs=0 vs the dense KIVI kernel; e2e at pruning context: prefill 3.2x faster, decode 3.4x slower, ids diverge on a degenerate baseline). KV_HOST supports kivi (`kv_kivi_store_host`/`kv_kivi_stage_host`; oracle cache bytes exact, streamed parity max_abs=0; K2-Horizon e2e 140.1/6.41 vs rot8 152.2/9.16 tok/s). Paged KV supports kivi (side buffers for the window and group scales; oracle max_abs=0; warm paged A/B decode 25.1 vs rot4 34.0 tok/s, 1.37x, prefill 149 vs 162 - the residual is packed-read ALU, all other components measured equal)

## Opt-in or disabled - implemented but not a default win

- [~] Speculating Experts - Cross-layer route predictor + async VRAM prefetch (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: Opt-in/disabled: `NINFER_RDNA2_VRAM_PREFETCH=1` implemented; measured regression (28.58 vs 32.56 tool tok/s warm) and default off
- [~] CPU expert share - routed experts computed on the CPU from pinned host copies while the GPU streams the rest (`NINFER_RDNA2_CPU_SHARE`, Qwen3.5 MoE)
  - status: Opt-in/disabled: wired end to end (route partition, worker pool, H2D merge; ids identical to GPU-only). AVX2 host dots: Q4_K/Q5_K/Q6_K 5.4x/4.7x/10.2x, MXFP4 109x (4.97 G MAC/s), oracles PASS. 2 GiB VRAM cache A/B: GPU-only 20.43 tok/s vs share 10/25/50 = 18.40/18.00/16.52 tok/s - not competitive on the RX 6700 XT + Zen 3, default off
- [~] Pipelined expert H2D on a copy stream (per-layer guard + per-slot events, host-slot reuse gated)
  - status: Opt-in/disabled: `NINFER_RDNA2_COPY_STREAM=1`, ids identical but measured 20.8 vs 29.7 tok/s on Qwen3.8-Flash-Next - concurrent streams do not overlap on this machine (`probe_h2d` 20.7 vs 20.6 ms), so the event traffic only costs; default off

## Not implemented

- [ ] BitNet b1.58 2B4T Technical Report - Native ternary 2B model recipe (2.1 Quantization, ternary weights and low-bit GEMM)
  - status: NI: only inference over published BitNet GGUFs; no training/activation recipe
- [ ] T-MAC - CPU LUT-centric low-bit mpGEMM (2.1 Quantization, ternary weights and low-bit GEMM)
  - status: NI: no CPU T-MAC/AVX2 LUT kernel in RDNA2 tree
- [ ] LUT-GEMM - Weight-only LUT GEMM (2.1 Quantization, ternary weights and low-bit GEMM)
  - status: NI
- [ ] MARLIN - Async weight-only low-bit GEMV/GEMM (2.1 Quantization, ternary weights and low-bit GEMM)
  - status: NI: RDNA2 uses its own A16/A8/SIMT routes
- [ ] QuIP# - Hadamard incoherence/lattice codebooks (2.1 Quantization, ternary weights and low-bit GEMM)
  - status: NI: rotation comes from artifacts, no QuIP# codebook code
- [ ] QuaRot - Hadamard rotations for 4-bit inference (2.1 Quantization, ternary weights and low-bit GEMM)
  - status: NI
- [ ] SpinQuant - Learned rotations (2.1 Quantization, ternary weights and low-bit GEMM)
  - status: NI
- [ ] FlatQuant - Learnable affine transforms (2.1 Quantization, ternary weights and low-bit GEMM)
  - status: NI
- [ ] SmoothQuant - Per-channel activation smoothing (2.1 Quantization, ternary weights and low-bit GEMM)
  - status: NI: A8 route uses per-slice FP32 scale, not SmoothQuant
- [ ] KVQuant - Per-channel/pre-RoPE low-bit KV, outlier isolation (2.2 Attention, KV cache and long context)
  - status: NI
- [ ] QServe - W4A8KV4, progressive group quantization (2.2 Attention, KV cache and long context)
  - status: NI
- [ ] RotateKV - Adaptive outlier-aware rotations (2.2 Attention, KV cache and long context)
  - status: NI
- [ ] PolarQuant - Polar-transformed KV quantization (2.2 Attention, KV cache and long context)
  - status: NI
- [ ] SageAttention / SageAttention2 - Attention-specific quantized Q/K smoothing (2.2 Attention, KV cache and long context)
  - status: NI: no scaled-FP16 QK smoothing route; FP32 oracle path remains
- [ ] Gated Linear Attention (GLA) - Chunkwise parallel gated linear attention (2.3 GDN / linear attention recurrence)
  - status: NI: Qwen3.5 GDN uses exact token recurrence, not chunkwise GLA
- [ ] Mamba-2 / SSD - SSD block/chunk algorithm (2.3 GDN / linear attention recurrence)
  - status: NI (no Mamba2/SSD kernels; GDN formula implemented directly)
- [ ] Parallelizing Linear Transformers with Delta Rule - WY/chunkwise DeltaNet (2.3 GDN / linear attention recurrence)
  - status: NI: no chunk-parallel prefill; token-sequential fused GDN path only
- [ ] FlashQLA - Context-parallel GDN boundaries (2.3 GDN / linear attention recurrence)
  - status: NI: single-GPU RDNA2 tree has no context parallelism
- [ ] SpecLA - Stateful speculative verification for linear attention (2.3 GDN / linear attention recurrence)
  - status: NI: no factorized accepted-state recovery; GDN rollback snapshots only
- [ ] Twig - Tree speculative decoding for hybrid models (2.3 GDN / linear attention recurrence)
  - status: NI: linear MTP/DSpark verification only; no tree verification
- [ ] Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines (SlackTier) - Tier Engram tables by per-layer prefetch deadline; issue all lookups at step start; split a small GPU row cache across layers (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI/EV: Engram/PLE rows are read per layer on demand through the weight cache; no step-start batched lookup issue, per-layer deadline model or split GPU row cache. Measured on Qwen3.8-Flash-Next decode: the whole PLE section (table lookup included) is 0.07 ms/token of ~90, so the tiering has no headroom on this workload
- [ ] KTransformers - AMX CPU experts, async scheduling, Expert Deferral (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI/R: no AMX/AVX2 CPU expert kernels; deferral rejected as lossy
- [ ] ExpertFlow - Learned routing predictor, token reorder (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI
- [ ] DAOP - Scenario-aware CPU precomputation (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI
- [~] SpecMD - Least-Stale eviction (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: P/!: Least-Stale (LRU) eviction implemented as `NINFER_RDNA2_EXPERT_POLICY=lru`; measured 29.56/29.54 vs 29.65/29.74 tok/s for the heat policy on Qwen3.8-Flash-Next (decode 64) - no change, heat stays the default
- [ ] FlashMoE - ML/adaptive SSD replacement (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI
- [ ] Specter / MoE-SpeQ - Quantized draft lookahead for expert movement (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI: no lookahead expert buffer; Qwen4 MTP default off
- [ ] Bevy - Concurrent-request runahead/prefetch (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI: runtime is single-request except limited Laguna/Qwen4 multi-seq paths
- [ ] EAQuant - Conversion-side MoE PTQ (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI (conversion tooling not part of RDNA2 runtime)
- [ ] MoTE - Ternary routed experts (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI (conversion-side)
- [ ] ProQuant - Prune/prioritize mixed precision (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI (conversion-side)
- [ ] MoE-Gen - Token accumulation/batching (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI: single-request streaming runtime
- [ ] HybriMoE - Hybrid CPU-GPU MoE scheduling/cache (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI: no CPU expert scheduler
- [ ] PreScope / LayerScope - Predictive MoE scheduling (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI
- [ ] SSD-LLaMA - SSD-native trillion-param MoE (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI/EV: Linux/SSD architecture; not ported
- [ ] CECAR - Cache/expert co-aware routing (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI
- [ ] OD-MoE - Offloading/decoding MoE scheduling (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI
- [ ] ExpertFetch - On-chip L2 caching unit simulation (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: NI
- [ ] Medusa - Multiple decoding heads (2.5 Speculative decoding and drafting)
  - status: NI
- [ ] EAGLE-3 - Feature-level drafting head (2.5 Speculative decoding and drafting)
  - status: NI: only artifact-supplied MTP/DSpark/DFlash companions; no EAGLE-3 loader/tree
- [ ] Cacheback - LRU n-gram cache drafts (2.5 Speculative decoding and drafting)
  - status: NI
- [ ] Goose - Anisotropic speculation trees (2.5 Speculative decoding and drafting)
  - status: NI: linear chains only; GDN state recovery for trees not
- [ ] STAND - Stochastic adaptive n-gram drafting (2.5 Speculative decoding and drafting)
  - status: NI
- [ ] DSpine drafter (Tencent) - Standalone drafter artifact (2.5 Speculative decoding and drafting)
  - status: NI in RDNA2 tree
- [ ] DMTP drafter / Qwen4 DFlash2 / Gemma4 DFlash-DSpark - Companion drafters for Qwen4/Gemma4 (2.5 Speculative decoding and drafting)
  - status: NI: Qwen4 embedded MTP only; no Qwen4 DFlash2/DMTP, no Gemma4 assistant/DFlash/DSpark
- [ ] Stream-K - Work-balanced GEMM decomposition (2.6 Systems, scheduling and measurement papers)
  - status: NI

## Requires retraining, a different stored format, or different hardware

- [R] InfiniGen - Dynamic essential-KV prefetch/selection (2.2 Attention, KV cache and long context)
  - status: R/NI: token selection is lossy relative to full KV and cannot be default
- [R] MFlashKV - SSD-backed sparse KV lookahead on Linux RDMA/NVMe (2.2 Attention, KV cache and long context)
  - status: R/EV: Windows/WDDM/gfx1031 does not provide Linux XIO/RDMA; only paged-pool concepts reused
- [R] Paged INT8 / NVFP4 / FlagRot / QJL / SAW / KVLinC - Paged non-ROT KV (2.2 Attention, KV cache and long context)
  - status: R/NI: paged KV only supports ROT 2/4/8 and hybrids; INT8/NVFP4/FlagRot/QJL/SAW/KVLinC paged paths remain rejected
- [R] Persistent-State Dataflow Accelerator for Linear Attention - FPGA persistent-state decode (2.3 GDN / linear attention recurrence)
  - status: R/NI: different hardware; kernel motivation only
- [R] SPARE - PCA recurrent-state compression (2.3 GDN / linear attention recurrence)
  - status: R/NI: state truncation changes semantics; no profile
- [R] Pre-gated MoE - Move next-block gating into current block (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: R/NI: requires model retraining/weight changes
- [R] AdapMoE - Sensitivity-based gating (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: R/NI: changes output semantics
- [R] HOBBIT - Mixed-precision cache-miss substitution (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: R/NI: requires alternate precision representations; as-stored contract forbids default
- [R] ZipMoE - Lossless compression + cache affinity (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: R/NI: repacking/compression outside direct GGUF-as-stored contract
- [R] APRO-MoE - Base precision + SSD refinement bytes (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: R/NI: nested representations not supported
- [R] Edge0 - Trained prerouter / SSD streaming (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: R/NI: model-release-specific head; Edge0 model family also missing
- [R] Dynamic Expert Quantization - Runtime per-expert bit allocation (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: R/NI: requires multiple stored precisions
- [R] GC-MoE - CUDA Green Contexts expert-parallel dispatch (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: R: CUDA-only/Blackwell/Hopper FP8-FP4, no RDNA2 analog
- [R] PagedMoE - Cross-precision expert caching (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: R/NI: multiple precisions not stored
- [R] PACER - HBF-hardware MoE (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: R/NI: HBF memory not present
- [R] Dissecting CPU-GPU Unified Physical Memory on AMD MI300A - MI300A UPM/coherence study (2.6 Systems, scheduling and measurement papers)
  - status: R/EV: APU/CDNA, not gfx1031
- [R] AMD Instinct LLM inference benchmark - MI325X architecture-aware benchmark (2.6 Systems, scheduling and measurement papers)
  - status: R/EV: datacenter CDNA findings not authoritative for gfx1031

## Evidence only - informs design, no runtime feature

- [ ] Massive Activations in LLMs - Outlier/attention-sink analysis (2.1 Quantization, ternary weights and low-bit GEMM)
  - status: EV/NI: informed A16 range tests; no runtime method
- [ ] FreeToken - Adaptive CPU/GPU/cache mapping (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: EV/NI: Basalt-style cost idea referenced; no adaptive placement controller
- [ ] Capacity-Law Serving of a 235B MoE - Trace/union-demand bounds for SSD (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: EV: informs cache sizing/expectations; no runtime implementation
- [ ] MoEpic - Vertical expert split / device staging (2.4 MoE inference, expert caching and CPU-GPU/disk streaming)
  - status: EV/NI: vertical split deferred; host/ReBAR direct read measured same 27.1 GB/s as DMA, PCIe-bound
- [ ] Speculative Decoding: Performance or Illusion? - Workload acceptance/verification study (2.5 Speculative decoding and drafting)
  - status: EV: used for opt-in/default-off discipline; no code
- [ ] Microbenchmark-Driven Analytical Performance Modeling - Calibrated analytical roofline (2.6 Systems, scheduling and measurement papers)
  - status: EV/NI: probes exist; analytical model not adopted
