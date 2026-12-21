# ROCmInfer long-context notes: Strata, MFlashKV and rotated 4-bit KV (ROT4)

Scope: design inputs for native ROCm/RDNA2 KV-cache compression, coherence, and later long-context
storage. This is a design note; no implementation or performance claim yet.

## 1. Strata benchmark report â€” what to reuse

Source: `https://github.com/Niko1221/Strata/blob/main/docs/bench-results/2026-10-09-community-rtx5090-9800x3d-swift-1m/README.md`
(Strata 0.1.41, RTX 5090, 9800X3D, Swift IQ3_XXS 1M context). Basalt is a fork of Strata; the report is
CUDA/Blackwell evidence, so only its methods/lessons transfer to RX 6700 XT.

Useful findings:

- **Prefill chunk size is a real two-sided tradeoff.** Larger chunks (16K/32K) improved fresh prefill
  (32K: about 6.95-7.24K tok/s vs 6.43-6.78K at 8K) but decode varied with chunk/mode (not monotonic).
  Larger chunks temporarily borrow expert-cache slots and refill them before decode; after refill the
  slot count returned to ~11,677-11,678. ROCmInfer should expose a configurable prefill chunk and measure
  prefill + decode together, with a planned borrow/refill budget for expert-cache slots.
- **Native NVMe SAVE/restore is feasible and bounded by I/O and host memory.** 1M-token session image was
  14.445 GiB; SAVE took 7.102 s and RESTORE 6.107 s on NVMe; continuation reused 1,000,166 tokens with 51
  fresh tokens and returned exact answers. A 1M INT8 streamed KV still reserved ~13.4 GiB pinned host RAM;
  restore temporarily held the full host image alongside the engine and dropped MemAvailable to 6.86 GiB.
  Lesson: disk checkpointing is useful for long sessions, but must be bounded/streamed with explicit RAM
  admission and cleanup, not "snapshot in RAM then copy".
- **Write overlap experiment:** copying a completed tmpfs capture to NVMe in 16 MiB aligned direct-I/O
  blocks while the next worker loads reduced combined worker+durable-checkpoint median from 17.21 s to
  14.58 s (15.2%), with the writer fsyncing and atomically publishing the file. It is an external
  supervisor workflow, not a shipped engine feature, and still needs transient full capture. Useful pattern
  for future ROCmInfer session save/load: aligned streaming writes, fsync, atomic publish, recovery from
  incomplete file; avoid requiring a full second RAM image.
- **Learned expert profile:** `expert_profile_save` wrote a 196,632-byte ordering file on clean unload and
  the next start read it; one uncontrolled trial showed 203.5 vs 157.5 tok/s at 128K, explicitly not a
  general gain. Supports our adaptive/profile-persistence metrics and controlled A/B rules.
- **Measurement hygiene:** published raw run records, replay script, hashes/provenance, failures and limits;
  warns not to pool inconsistent workloads or attribute decode variance to one knob without controlled
  measurements. Adopt the same baseline/provenance discipline in ROCmInfer `--trace`.

## 2. MFlashKV â€” usability verdict

Sources: `https://github.com/MiniMax-AI/MFlashKV` (MIT, released 2026-12-05) and
`https://arxiv.org/html/2612.09588v1` ("MFlashKV: LLM Model and Storage Infrastructure Co-Design for
High-Performance Sparse Attention Serving").

What it is:

- SSD-backed KV cache for sparse-attention serving. A trained **two-layer lookahead indexer** (MSA2
  co-design, index branch on `layer l-2` pre-MoE residual) produces the final Top-k block IDs early;
  a learned Softmax Pool + FP4 index keys compress the index; a shared FP8 MQA KV layout maps a
  **16-token block to exactly one 4 KiB SSD page**; one exact-LRU HBM pool per GPU is shared across
  layers/requests and warmed from prefill tail selections; a GPU-driven NVMe/RDMA batch I/O engine
  (`IoBatch`, submit/finish split) issues page reads while computation proceeds.
- Results on MiniMax-M4 (3T-class model) claim HBM-level throughput with SSD-resident KV; the paper's
  numbers are data-center Instinct/Blackwell + disaggregated NVMe over RoCEv2, not consumer hardware.

Why we cannot use it directly for ROCmInfer on the RX 6700 XT:

- **Windows / RDNA2 transport gap.** The AMD path is Linux x86-64, HIP driving RoCEv2 queue pairs through
  ROCm XIO (`rocm-xio` RDMA provider, mlx5/ionic), with DMA-BUF GPU registration; the Linux kernel module
  `mflashkv_target.ko` takes exclusive ownership of a dedicated NVMe controller. There is no Windows
  WDDM path, no local-NVMe AMD GPU-initiated path (local NVMe is CUDA-only per repo), and no gfx1031
  validation. Our target has no RoCE NIC / dedicated SSD kernel takeover.
- **Model co-design dependency.** MFlashKV's latency hiding relies on a model trained/adapted for
  2-layer lookahead selection (MSA2/MiniMax-M4-style sparse attention) and shared-KV 16-token 4 KiB
  layout. Our Qwen3.5-2B and current MoE models are dense/GQA causal attention with standard cached KV;
  retrofitting lookahead selection would require model retraining/adaptation and a different attention
  contract.
- **Scope/benefit.** For 2B, 6 full-attention layers under the default 2-byte/value contract (BF16 K / FP16_RNE V)
  are 12 KiB/token (24 MiB at 2K, 96 MiB at 8K); SSD KV offload is unnecessary at ordinary contexts. The long-context problem we can
  address first is in-VRAM compression/rotation, plus future disk checkpointing/MoE tier.

What we borrow (ideas, not code):

- Page-aligned KV block sizing matching I/O granularity for any future disk KV tier (e.g., 4 KiB pages),
  a global LRU shared across layers/requests, and prefill-tail warming of the decode working set.
- Split I/O submit/complete phases that overlap storage with model computation, with results ready before
  the consumer layer; this maps naturally to our bounded async file/KV staging design.
- Keep cold compressed index/block metadata in fast memory, never fetch selection metadata from storage.
- A future optional native Windows KV tier could implement these ideas over our own aligned IOCP/overlapped
  file I/O (Basalt/Strata patterns), **not** MFlashKV's kernel module or GPU-direct RDMA transport, and only
  after the dense 2B and disk-MoE paths are working. No scope creep now.

## 3. ROT4: rotated 4-bit KV cache with coherence

Goal: smaller KV, lower attention KV bandwidth, and more VRAM headroom for context/expert caches, without
silently corrupting attention across prefill/decode/graphs/context reuse/speculation.

### 3.1 What fresh upstream already has

`include/ninfer/kv_cache_format.h` defines vector formats BF16, FP16, Int8Group64F16,
Fp8E4m3fnGroup128Ue8m0, Nvfp4Group16Ue4m3 and storage profiles `bf16`, `int8`, `fp8`, `nvfp4`, `k8v4`.
The quantized write kernels apply a fixed normalized D256 Hadamard transform
(`ops/kv_cache/kernels/hadamard.cuh`), and the attention oracle/test paths distinguish rotated queries
and values (`tests/ops/softmax_attention/causal/oracle.cpp`) and inverse-rotate the output in merge kernels
where the stored values are rotated (`tiled_merge.inl`). Upstream `nvfp4` is already a rotated 4-bit KV
profile: E2M1 codes with an E4M3 scale per 16 values, after D256 rotation. `k8v4` is rotated FP8 keys +
NVFP4 values. Basalt similarly implements rotated KV profiles (D256/D128 Hadamard + NVFP4/Q4/Q5/Q8
blocks), and its snapshot format includes the rotation in the format ID so a rotated image cannot restore
into an unrotated state.

Therefore "ROT4" should be an explicit **rotated 4-bit KV profile** for ROCmInfer. Implement the existing
upstream `nvfp4` rotated 4-bit codec natively first (preserving contract/format compatibility), and only add
a distinct symmetric INT4-group32/64 profile if a model contract change is justified by measured quality;
do not alias two byte-different formats under one ID.

### 3.2 Coherence contract (must be enforced everywhere)

1. **Exact codec and transform.**
   - Rotation: fixed normalized Sylvester Hadamard `H_256` per KV head vector (`H = H^T`, `H H = I`) with
     the exact factorized rounding order of upstream `normalized_hadamard_d256_inplace`; never mix
     normalized and unnormalized forms, and apply the transform once as defined per writer/query/merge.
   - For K: after per-head RMSNorm and RoPE, rotate `k_rot = H_256 k`; store quantized `k_rot`.
   - For Q: after the same Q norms/RoPE, rotate `q_rot = H_256 q` with the same `H_256` and FP32/rule;
     `q_rot . k_rot = q . k` up to explicit quantization/rounding.
   - For V: rotate `v_rot = H_256 v`; attention accumulates `P v_rot`; the unrotated output is
     `H_256 (P v_rot)` (`H^T = H`), applied **exactly once** after the complete value reduction.
   - Upstream `nvfp4` codec is unchanged (`Nvfp4Group16Ue4m3`): E2M1 4-bit codes + 1-byte UE4M3 scale
     per 16 values, zero-group scale/codes rules, lower feature in low nibble, finite FP32 inputs only;
     K/V scale planes stored alongside codes. Add a byte-for-byte codec test (codes, scales, H256
     rounding order) against the upstream reference for identical BF16 inputs. Optional symmetric
     INT4 per-32 FP16-scale profile is a separate format ID/layout (384 B scales also, but 192 x 2 B)
     and must never be aliased with `nvfp4`; define its clamp/zero semantics separately if adopted.
2. **Path coherence.**
   - Every writer (prompt/ragged append, token step batch masked/unmasked, replay/capture, context copy)
     performs rotation+quantization once at the persistent cache boundary, before any consumer observes it.
   - Every reader (prefill causal attention, split-KV decode, cached/context attention, verify/speculative
     masked paths, graph replay, key/value merge) uses the matching rotated Q and V inverse path. No path
     may mix unrotated Q or add a second inverse rotation.
   - Split-KV partials are stored/merged in the rotated V domain; merge applies inverse `H_256` once to the
     combined normalized output, then gate/O-projection consumes the unrotated result.
   - Context/prefix reuse and state copy copy cache bytes verbatim; they must not decode/re-encode or alter
     scale planes. Prefix reuse across requests works because format/rotation metadata is part of the
     cache view/storage identity.
   - Graph bucket profiles and workspace capacity queries are keyed by `KvCacheStorage`; inverse-rotation
     merge variants are part of the graph kernel selection, never runtime branch-dependent.
3. **Metadata and snapshot coherence.**
   - `KvCacheStorage` profile unambiguously encodes codec + rotation + scale layout; snapshot/session
     serialization stores it and rejects restore into a different/unrotated profile (as Basalt's rotated
     format ID does; tests must include cross-format restore rejection).
   - Page/plane layout includes scale planes; page-table offsets, record strides and workspace queries are
     updated consistently. Misaligned/aliased/overlapping cache regions are rejected at Op entry.
   - State image/host copy preserves exact bytes; debug/optional dequant interfaces keep rotation metadata
     and never silently expose rotated values as primal.

### 3.3 RDNA2-native kernels and expected benefit

- **Append/encode:** one wave32 per (token, kv head) vector; warp holds 256 values (8/lane), runs H256
  with in-register butterflies plus `ds_bpermute`/DPP/`V_PERM_B32` lane stages, computes group absmax with
  DPP/DS reductions, applies upstream `Nvfp4Group16Ue4m3` E2M1 + UE4M3/16 quantization/packing with
  `V_PERM_B32`/packed ops, writes codes+scales coalesced. No CUDA warp layout or scoreboard assumptions;
  keep <=64 KiB LDS (zero LDS for encode where possible).
- **Decode attention:** rotate Q once per head/token in registers (not per key); read packed K/V cells
  coalesced; unpack nibbles to FP16/FP32 registers. Stored E2M1 x UE4M3 K/V dequant values are
  FP16-exact, but Q is BF16-range: default ROT4 attention arithmetic widens Q exactly to FP32 and uses
  FP32 FMA with FP32 softmax/accumulation (or a separately qualified range-safe power-of-two-scaled FP16
  Q path with explicit fallback). FP16 `V_DOT2`, optional integer-Q `V_DOT4/V_DOT8`, and FP32 FMA are
  explicit arithmetic policies independent of the ROT4 storage codec; never use an unchecked
  BF16->FP16 Q. Fused decode epilogue order: merge split partials in rotated V domain -> normalize O ->
  apply inverse H256 exactly once -> multiply by sigmoid(gate) in primal space -> apply hidden-width D
  then normalized FWHT512 and pack for attn_output; gate is never multiplied in rotated V space, and
  hidden-width rotation is separate from the H256 inverse. <=64 KiB LDS.
- **Memory math for 2B (6 full-attention layers, 2 KV heads, D=256):** 6144 cached values/token across
  K+V. Default 2-byte/value contract (BF16 K / FP16_RNE V) = 12,288 B/token. Upstream ROT4 (`nvfp4`,
  `Nvfp4Group16Ue4m3`): E2M1 codes = 3,072 B/token + UE4M3 1-byte scales per 16 values
  (6144/16 = 384 groups) = 384 B/token -> **3,456 B/token** (3.56x reduction). 8K (8192 tokens)
  ~28.3 MB (vs 100.7 MB); 1,048,576 tokens: ROT4 ~3.62 GB (3.38 GiB) vs default ~12.88 GB (12.0 GiB),
  fitting 12 GB VRAM with dense weights/state; "fits Infinity Cache" is capacity only, retention under
  weight streaming is a probe. GDN state is constant 18 MiB/request and unaffected. Scope: ROT4
  implementation begins only after the dense-2B G4 baseline and must not delay G4/G7. This is why
  ROT4 matters most for long context, concurrency, and freeing VRAM for expert caches; decode speed at
  short context is mainly bandwidth within cache, and no gain is claimed before measurement.
- **Precision/coherence expectations:** quantizing K/V to 4 bits is lossy relative to the default
  contract. Keep the upstream default BF16/FP16-contract profile (BF16 K / `FP16_RNE(BF16 input)` V)
  unchanged; `rot4` is an explicit `--kv`/profile selection with an independent FP64 oracle on
  represented stored bytes, byte-for-byte codec/rotation tests, KLD/perplexity/top-1/long-context
  recall and coherence tests, and before/after bandwidth/throughput measurements. Do not claim
  "smaller KV is faster" until per-op bytes/bandwidth, accuracy, and end-to-end measurements exist.
  Note upward evidence from the literature/related engines: block-diagonal rotation recovers INT4
  KV quality (SAW-INT4) and Basalt reports NVFP4 rotated KV costs about +0.004-0.008 KLD vs int8 on
  Qwen4-35B-A3B; this is context, not validation on Qwen3.5-2B/RDNA2.

## 4. Implementation status (2026-12-21)

This section supersedes the design-only status above for the RDNA2 tree.

- **Context cap and automatic VRAM reserve:** `EngineOptions::max_context` is accepted up to
  1,048,576. Before `WeightCache` is created, the automatic VRAM budget estimates
  max_context-dependent state outside the cache (flat/INT8/ROT/paged KV, paged tables and
  pool bytes, Qwen4 QSA indexer pooled/tail/scores/selected buffers, DeepSeek
  `T*max_context` score buffers and candidate mask words, compressed MLA latents, Inkling2
  full/sliding visits) and subtracts growth over the 1024-token baseline. At
  `max_context >= 131072` and `prefill_chunk <= 128`, the fixed reserve drops from 2 GiB to
  1 GiB. Result examples: Qwen3.8 262,144 (auto cache 4,727 MiB, KV 6.96 GB); GLM 202,752
  (auto 831 MiB, KV 10.98 GB); DeepSeek-V4.1 1,048,576 (auto 9,078 MiB, KV 0.94 GB +
  256 MiB score buffer); Qwen4 1,048,576 paged/evict (auto 9,799 MiB, indexer/table/state
  1.45 GB + 64 MiB pool).
- **Qwen4 host-backed paged KV sparse path:** with `NINFER_RDNA2_KV_POOL_MIB` set, evicted
  dirty BF16 pages live in lazily allocated pinned host chunks. Qwen4 sparse QSA attention
  now fetches only selected 4-token block pages, each query's tail pages and the pages
  written in the step, instead of ensuring the entire layer history and prefetching the full
  next-layer history. A 2,238-token prompt at `max_context=1,048,576` with a 16 MiB pool
  caused 201,140 evictions / 194,026 host loads (44 MiB host KV) and produced output ids
  `332 19 332` identical to the flat cache baseline. Automatic host cache sizing reserves
  the full-context BF16 host backing for Qwen4/Laguna evict pools.
- **Pool safety:** `PagedKvPool` permits a bounded resident pool over a larger logical table;
  any ensure/allocate batch larger than `pool_pages` now throws an explicit error instead of
  evicting pages needed by the same batch.
- **Sparse QSA quantized KV (INT8 and all flat ROT/NVFP4/SAW/KVLinC codecs):** added
  sparse-selected-block QSA attention kernels in `qwen4_ops.hip` for the per-(token,
  kv_head) INT8 layout; rotated 2/4/8-bit layouts (`rot2`/`rot4`/`rot8`/`k4v8`/`k8v4`);
  NVFP4 and FlagRot/FlagRot-QW K (16/32/96 with V=16); QJL-corrected NVFP4 K (64/16);
  SAW-INT4 (48/48); and KVLinC/KVLinC-QJL (128/128, 129/128), which reads completed
  128-token quantized groups plus the FP16 residual tail. Each runs when QSA block
  pruning is active (`qsa_pruned`), while unpruned positions keep the dense quantized
  attention path. Sparse-QSA init now accepts every flat quantized mode. `test_qsa_sparse_quantized` verifies
  full selection and contiguous suffix selection against dense quantized attention
  (`max_abs=0` for all 12 flat codecs and completed-group KVLinC q128/q129), plus
  partial selection against the BF16 sparse oracle at quantization tolerance (max_abs
  at mag 1.836: rot2 0.8145, rot4 0.1545, k4v8 0.04765, k8v4 0.1545, rot8 0.009084,
  int8 0.008326, nvfp4/flagrot/flagrot-qw/qjl 0.147, saw 0.1552). Runtime: Qwen4 at
  declared 1,048,576 context loads/runs (exit 0, answers `4`) for all flat modes with
  no host paging: `rot2` cache 6,706 MiB / `kv_bytes` 4,763,504,640; `rot4`/`nvfp4`/
  `flagrot`/`flagrot-qw` 4,149 MiB / 7,447,859,200; `qjl` 3,430 MiB / 8,202,833,920;
  `saw` 4,469 MiB / 7,112,314,880; `kvlinc` 7,026 MiB / 4,430,581,760; `kvlinc-qjl`
  6,307 MiB / 5,185,556,480. At 4,096 context on the 557-token prompt (pruning active
  on the final chunk), all eight new-mode runs exit 0 (prefill 7.04-7.32 s, decode
  0.11-0.19 s): `rot2`/`flagrot`/`saw`/`kvlinc-qjl` ids `2 17775 314 279`, `flagrot-qw`
  `2 36189 19752 279` (= BF16 baseline), `nvfp4` `2 561 69128 13570` (`# The Coastal
  Town`), `qjl` `2 561 3212 294` (`# The Repet`), `kvlinc` `2 357 65209 69128`
  (`# A Quiet Coastal`); earlier ROT4 run `# Analysis of the` (11.17 s) and INT8
  `# Analyzing the` (6.60 s, BF16 ids). Sequential single timings are not controlled
  speed comparisons.
- **Paged ROT KV (ROT 2/4/8 + hybrids in 4 KiB packed slots):** `qwen4_ops.hip`
  adds `kv_store_paged_rot_f32`, `attention_gqa_paged_rot_f32` and
  `qsa_sparse_attention_paged_rot_f32` for both the host-backed evict pool
  (`per_page=1`) and lazy 16-page slab tables (`per_page=0`). A token slot packs
  K/V code data plus per-head block scales (Qwen4 ROT4 geometry: 576 B/token,
  `tpp=4096/576=7` vs BF16 `tpp=2`). Runtime uses the layout for QSA sparse and
  dense chunks and MTP, and sizes evict tables, slab state and host backing from
  the packed page bytes. `test_qwen4_paged_rot_kv` verifies all five ROT pairs,
  both table modes, dense and sparse QSA against the flat ROT kernels (`max_abs=0`,
  20 checks). Runtime at declared 1,048,576 with `KV_ROT_MODE=rot4`,
  `KV_POOL_MIB=16`: auto cache 9,876 MiB, `kv_bytes=1,420,045,200`,
  `kv_paged_rot=1`, `kv_tpp=7`, answers `4`; explicit
  `HOST_CACHE_MIB=16000/30000/40000` all exit 0 and answer `4` (reported
  15,998/19,540/19,540 MiB). A 3,227-token prompt at 1M with the 16 MiB pool
  records 19,167 evictions / 18,643 host loads / 18.0 MiB pinned host KV and
  matches flat ROT4 ids `2064 5686 1040 488` (single runs: prefill 22.68 s vs
  35.06 s flat, decode 0.1197 s vs 0.1734 s). Lazy slab ROT4 (`KV_PAGED=1`) at
  4,096 on the 557-token prompt matches flat ROT4 ids `2 17775 314 279` with
  `kv_segments_used=50`, `kv_pool_bytes=3,276,800`, auto cache 10,201 MiB.
  Paged INT8 and paged NVFP4/FlagRot/QJL/SAW/KVLinC remain rejected.
- **GLM split-MLA fix:** `attn_k_b`/`attn_v_b` (required by the absorbed fused kernels) are
  now dedicated resident buffers (60.6 + 66.1 MiB) rather than cache-pinned tensors; full
  202,752 context works with automatic 831 MiB cache.
- **Inkling2 ROT KV (opt-in):** added `kv_finalize_rot`/`attention_rot_f32` for Inkling2's
  custom relative-bias attention over both full and sliding-ring visits (4/8-bit K/V in the
  `kv_store_rot` layout; other ROT modes rejected) and updated the automatic VRAM estimator
  to size ROT visits. `test_inkling2_rot_kv` PASS for full and sliding ring wrap at
  k4v4/k4v8/k8v4/k8v8. At 1,024 context BF16/ROT4/ROT8 emitted identical 8 ids
  (`The user wants a short story`), `kv_bytes` 242.2/97.5/154.1 MB. At the declared
  1,048,576 context, `KV_ROT_MODE=rot4` loads with automatic 2,038 MiB cache,
  `kv_bytes=9,754,705,920` (9.754 GB), and outputs coherent `The user` ids matching the 1K
  run's first four. ROT4 is lossy and opt-in; BF16 remains default (~333K max).
- **2-bit ROT KV and host-backed ROT KV (opt-in):** `Bits == 2` in
  `rot_store_head`/`rot_load_value` adds four symmetric levels per rotated 32-value block
  (BF16 scale `amax * 2/3`, `KV_ROT_MODE=rot2|2`). `kv_rot 2/2` PASS (max_abs 0.8008,
  mag 1.633 vs ROT4 0.162 at mag 1.688). Qwen3-Coder-53B at its declared 262,144 context
  loads flat with ROT2: automatic 4,554 MiB cache, `kv_bytes=7,046,430,720`, ids in the
  tested run matching the 1K ROT2 run's prefix (`**The neighbor's`; ROT2 is visibly lossy
  vs BF16 `**The midnight visitor**`, opt-in). `NINFER_RDNA2_KV_HOST=1` (scratch MIB env
  default 64) enables `RotHostKv` for `k2-horizon`/`qwen3moe`: per-layer history lives in
  pageable host memory laid out like the flat ROT cache, tokens are written through a
  device staging cache and copied D2H, then re-read H2D in 4-aligned chunks by new
  `attention_gqa_rot_stream_chunk_kernel`/`..._finalize_kernel` online-softmax kernels.
  `kv_rot_stream` PASS with `max_abs=0 slice_abs=0` vs flat ROT for 2/2, 4/4, 4/8, 8/4,
  8/8. K2 at declared 524,288 loads with ROT4+KV_HOST (`kv_host_bytes=28,991,029,248`,
  `stage_rows=58,252`, 64 MiB stage, auto 11,248 MiB VRAM cache / 3,070 MiB host cache,
  8 ids identical to 1K ROT4 `The rain fell in silver sheets, turning`) or ROT2+KV_HOST
  (`kv_host_bytes=16,106,127,360`, `stage_rows=104,856`, 15,255 MiB host cache, ids
  identical to 1K ROT2). Qwen3-Coder-53B at 262,144 with ROT4+KV_HOST
  (`kv_host_bytes=12,683,575,296`, host cache 18,621 MiB) emits ids identical to 1K ROT4.
  VRAM estimator returns the constant staging size in host mode and the automatic host
  cache budget subtracts full-context host KV bytes. Limits: host KV is a full-context
  address-space reservation (pages commit lazily), pageable copy overhead is visible at
  1K (Qwen3moe host vs flat prefill 5.49 vs 4.10 s, decode 1.77 vs 1.10 s for 8 tokens),
  full 524K decode would stream 16-29 GB/token from host (unmeasured), and K2 ROT4 auto
  host cache is only ~3 GiB. BF16 default limits are unchanged.
- **Qwen35-MoE DFlash2 attach (Ornith-1.5-122B, opt-in):** explicit
  `NINFER_RDNA2_MTP_FILE=E:\Ornith-1.5-122B-DFlash2-Q4_K_M.gguf` with
  `MTP_TOKENS=1..7` attaches the 6-layer all-sliding DFlash2 drafter
  (`dflash2_ops.hip`/`dflash2_kernels.h`, `gguf_runtime.cpp`): target residual
  taps at `[2,8,15,21,27,33,40,46]`, `fc` + `enc.output_norm` context, per-layer
  context K/V rings (window 2048), dynamic 2-tap group-16 convs around
  attention/MLP, symmetric ring+block attention, target head top-16, Q4_K
  rank-256 conditional selector, qwen35moe GDN verify snapshots. Unit tests
  PASS (`test_dflash2_ops` conv2 e0=1.49e-8/e1=5.96e-8, top16 exact, selector
  id=19 edge=-87751.6, attention max_abs=5.96e-8 mag=0.266). 16-token cat
  sweep all ids identical to off; decode 2.080 s off vs k=1 2.433 s, k=2
  2.746 s, k=3 2.960 s, k=4 3.198 s; `q35m_df2_vram_mib=791` (cache 9,432 MiB);
  declared 262,144 ROT4 loads/runs (cache 8,734 MiB, KV 1,968,242,688 B).
  Unfavorable: slower than off on this host-cache 122B target short prompts
  (multi-row verify cost exceeds the few accepted drafts); opt-in default off.
  Q2_0 type-42 codebooks (72 B/row) are decoded on the fly too: same 16 cat
  ids (`spec_batches=15 spec_verified=44 spec_accepted=15`), 262,144 ROT4
  load/run works, `q35m_df2_vram_mib=526`; Q2_0 decode 5.35 s vs off 3.64 s in
  its sequential pair (Q4_K_M remains faster).
- **DeepSeek-V4-Flash preview MTP attach (opt-in, 57.5 GB K160-REAP):**
  `E:\DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf`
  (1.31 GB, `deepseek4-dspark`, 32 `mtp.0.*` preview NextN tensors: e/h projects,
  one HC attention + 160-expert MoE block, hc_head; no Markov/confidence
  tensors) auto-discovered next to the target or passed via `MTP_FILE` with
  `MTP_TOKENS=1..7` (`ds4_mtp_vram_mib=1306` deducted from the weight cache;
  `add_stream_broadcast_f32` in new `ds4_mtp_ops.hip`). Target pre-hc_head
  streams seed a 256-row history/window ring and MTP KV via `(token_t, h_{t-1})`
  pairing; accepted verify rows are teacher-fed back and ratio-4/128 compressor
  state snapshots plus post-APE compressor inputs are restored/replayed on
  partial accept. `test_ds4_mtp_ops` PASS (`max_abs=0 exact=1`). Prime-prompt
  16-token off/k=1/k=2/k=3 ids identical (`20 223 21 223 ... 511 223`); k=1
  decode 3.515/1.757 s vs off 4.136/1.750 s (file-active budget 8,917 MiB;
  file inactive 4.543/2.180 s), spec batches 8/run, verified 16/run, accepted
  14/run (first draft 6/8 accepted); k=2/k=3 slower because the chained second
  draft repeats the previous number (0 extra accepts). Declared 1,048,576
  context + k=1 loads/runs (cache 7,773 MiB, `kv_bytes=2,024,992,768`) and
  answers `4`. Target-only greedy flips close calls run-to-run on a creative
  prompt even without drafter; default off.
- **Inkling2 DSpark drafter attach (opt-in):** `dspark-Inkling-2-Mini-Q8_0.gguf`
  (481 MiB) and `-BF16.gguf` (749 MiB) attach to `inkling2_loop` targets via
  `NINFER_RDNA2_MTP_TOKENS=1..7` (auto-discovered next to the target; explicit
  `MTP_FILE` overrides). New kernels in `inkling2_ops.hip` implement the three-layer
  feature mixes, per-head RMSNorm+RoPE, F16 context/block KV storage, split uniform
  GQA attention, BF16 joint projection, recurrent Markov head and top-16384 candidate
  selection; runtime captures target taps after visits 4/22/40 plus final normed
  hidden, reserves weights+caches+workspace from the budget (`ink_ds_vram_mib=525`
  at 1K, `1557` at 262K), injects only accepted target rows, and verifies drafts with
  the target argmax. Measured 48-token cat sweep at 1,024: off 3.239 s; k=1 **2.743 s**
  (17.50 tool tok/s, draft-only acceptance 16/30); k=2 3.163 s (17/57); k=3 3.175 s
  (20/75); k=4 3.529 s; k=7 4.388 s; all 48 ids identical to off. BF16 companion
  override k=3 24-token ids identical to off. At declared 262,144 with ROT4 target KV
  (2,506,948,608 B), cache 7,392 MiB, DSpark k=2 decode 0.854 s vs 1.014 s off, 16 ids
  identical. At declared 1,048,576 ROT4, DSpark Q8_0 k=1 fits/runs with the full-layer
  draft KV (4097 MiB) in mapped pinned host memory (`ink_ds_host_kv_mib=4097`,
  `ink_ds_vram_mib=532`, VRAM cache 1,505 MiB vs 2,038 off, KV 9,754,705,920 B;
  pinned bytes subtracted from host expert-cache budget; `NINFER_RDNA2_INK_DS_HOST_KV`
  overrides auto >2 GiB rule): 16-token cat ids identical to off, decode 1.522 s vs
  1.628 s off; 262,144 stays VRAM-only. Limit: real 1M-active-context draft attention
  over host KV is PCIe-bound and unmeasured. `test_inkling2_dspark_ops` candidates/full/sliding
  attention PASS.
- **Pragmatic maximum contexts on 12 GB with current codecs:** Qwen3.8/GLM/Qwen3.5 262K/
  202,752/262,144; Qwen4 1,048,576 host-backed paged BF16 (or ROT4 flat in VRAM with
  auto 4,149 MiB cache); DeepSeek4/4.1 1,048,576;
  Laguna 262,144 ROT4 opt-in; Qwen3moe 262,144 opt-in (flat ROT2 7.046 GB KV, auto
  4,554 MiB cache; or ROT4 + KV_HOST 12.684 GB host KV, auto 11,248 MiB VRAM / 18,621 MiB
  host cache; BF16 ~131K); K2 524,288 opt-in host ROT4 28.991 GB / ROT2 16.106 GB host KV
  (flat ROT max ~192-230K, BF16 32K tested, 524K BF16 103 GB); Inkling2 1,048,576 ROT4
  opt-in (auto 2,038 MiB cache, 9.75 GB KV) / 262,144 BF16 (auto ~333K; 1M BF16 needs
  32 GiB KV). Lossless BF16 remains the default.
- **Host cache budget measurements (48 GB host, re-run 2026-12-21):** Qwen3.8
  16/30/40 GiB cold decode 4.63/8.88/9.94 tool tok/s (steps 4.05/7.77/8.70),
  warm 34.70/39.80/39.99 (steps 30.37/34.83/35.00); 40 GiB caps at all experts
  (33,100 MiB). Qwen4 16/30/40 GiB warm 32-token 52.20/53.21/52.90 tool tok/s
  (steps 50.56/51.53/51.23; 30/40 identical, all 10,240 slots fit in 19,540 MiB).
- **DeepSeek-V4.1 Decoder SWA Bounded Replay (opt-in, paper arXiv:2609.19969 Â§3.2.2):**
  `NINFER_RDNA2_DS41_REPLAY=1` makes the prefill loop run encoder layers 0..19 only,
  precompute the shared layer-20 global compressed KV/index for every prompt token at
  the encoder boundary, ring-buffer the last 128 boundary stream rows + FFN pre-mix, then
  replay the last `min(P,128)` tokens through layers 20..39 in chunk slices with SWA
  truncated at the replay start (`win_start` added to `ds41::sparse_attention`). Prompt
  <=128 tokens is exact; decode afterwards is the normal full 40-layer path. Measured
  with a 2,048 MiB VRAM weight cache + 30 GiB host cache: 91-token prompt identical ids;
  352-token prompt identical 8 ids and prefill 34.80/34.73 -> 25.24 s (10.11 -> 13.94
  tok/s); 3,294-token needle prompt identical `MERIDIAN-742` ids and prefill 278.60 ->
  126.71 s (11.82 -> 26.00 tok/s, 2.20x; weight uploads 363,767 -> 202,782 copies).
  Decode was slightly slower in the replay runs (4.55 -> 5.57 s for 5 tokens) because
  skipped decoder layers warmed the host expert cache less. KV footprint measured at
  1,048,576 tokens is 938,835,968 B = 895 B/token vs paper's 890 B/token; FP4 E2M1/E4M3
  latent+indexer rows and FP8 SWA ring match the paper. Bounded replay remains opt-in
  (approximate SWA truncation; full pass is the default). Not implemented: DS41 DSpark
  drafter attach, Single-Pass mHC fusion.
