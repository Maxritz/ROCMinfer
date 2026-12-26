# RX 6700 XT â€” trace diagnosis, large-context implementation, model fixes and paper evaluation

Date: 2026-12-21. Host: AMD Radeon RX 6700 XT (gfx1031, 12 GB GDDR6, 96 MB
Infinity Cache), Ryzen 5 5600X, 48 GB DDR4, Windows 11 WDDM, driver
32.0.21045.29003, HIP runtime/driver 71826491, `HSA_OVERRIDE_GFX_VERSION=10.3.1`,
build `infer-latest/build/rdna2-dev`.

**ReBAR / Smart Access Memory is enabled** (AMD Software "SmartAccess Memory:
Enabled", `KMD_RebarControlMode=1`). `hipDeviceProp_t.isLargeBar=0` and PnP/WMI's
256 MiB memory window are stale Windows/ROCm reporting artefacts on this host
(not evidence of a disabled BAR); GPU-Z Advanced -> PCIe Resizable BAR is
authoritative. Memory probe (`probe_rebar2`): pinned H2D DMA **27.4 GB/s**, GPU
kernel direct read of pinned host memory **27.1 GB/s** (host == device pointer,
unified addressing), VRAM read **322.1 GB/s**. Host writes into mapped GPU memory
are not visible to a CPU polling loop until stream flush/sync (tested with
default, mapped, coherent and non-coherent pinned allocations), so ReBAR does not
enable a user-space GPU->CPU flag handshake.

All GPU jobs were run strictly sequentially.

## 1. Qwen3.8 short-context trace (unchanged hot path)

Configuration: prompt `Write a short story about a cat.`, 8 new tokens,
`max_context=1024`, `prefill_chunk=1024`, host expert cache 30 GiB, runs=2,
default policy. (Trace file `q38_cur_trace.jsonl`, earlier in this cycle; the new
context-budget paging/estimator code does not alter the short-context path.)

Warm run 2 trace: wall span **31.55 ms/step**, device kernel sum **19.79 ms/step**,
idle gap **11.76 ms/step**; `trace.flush()` per forward adds a 1.39 ms trace-only
gap. Non-trace warm decode ~28-33 ms/step (latest 32-token run 1.057 s for 31
steps = **29.3 steps tok/s**, 30.3 tool tok/s).

Device component summary per decode step:
- Dense linear ~11.5 ms: Q5_K 9.08, Q5_1 1.09, F32 0.95, Q8_0 0.26.
- Routed MoE grouped ~4.0 ms (IQ2_XS gate_up 1.79, down ~1.2, IQ4/Q6/IQ3 rest).
- Shared expert ~1.0 ms; GDN ~0.7; QSA attention ~0.5; route/topk/HC/PLE ~2.6.
- All 48 MoE layers use the grouped fast path; Q6_K per-token fallbacks are gone
  after the dynamic-slot reservation fix.

Gap attribution (warm run 2, 48 layers):
- After `qwen4.shared_gate` before routed gate_up: **8.81 ms/step** (48 layers x
  ~184 us). ~2.4 ms is WDDM event/D2H wake floor (~50 us/sync), ~1.4 ms warm
  expert H2D (38.4 MB/step at 27.4 GB/s), ~0.6 ms metadata/small copies, ~0.44
  ms measured host dispatch. Cold run 1 H2D is 276.7 MB/step.
- Other kernel-to-kernel gaps ~1.5 ms; lm_head->argmax gap ~0.4-0.6 ms; trace
  flush 1.39 ms.
- Route sync report: ~451-638 ms per run over 672 syncs (route_dispatch ~445-505
  ms with 30 GiB cache; default 18 GiB earlier measured 1388 ms dispatch).

Main residual short-context bottleneck is WDDM per-layer route readback/sync and
expert H2D misses, not kernel arithmetic. Device work is ~19.8 ms/step with dense
matrices already near measured VRAM bandwidth for their quant types.

## 2. Large-context work completed this cycle

### 2.1 Context cap and automatic VRAM budget

- `EngineOptions::max_context` limit raised from 262,144 to **1,048,576**
  (`src/rdna2/runtime/engine.cpp`).
- `GenericRuntime::Impl` now estimates max_context-dependent non-cache VRAM
  before constructing `WeightCache` when the budget is automatic:
  - dense/qwen2/llama/bitnet: layer count x KV width, flat or generic ROT;
  - qwen3moe / qwen35moe / qwen35 / k2-horizon / laguna: attention layers
    (including Laguna 3:1 SWA ring rows and ROT bytes);
  - qwen4exp: flat BF16, INT8, ROT, non-evict paged (reserves full lazy slab
    capacity; pack-size based for paged ROT), evict page tables (tpp from the
    active page layout), QSA pooled/tail indexer state, score and selected
    buffers;
  - deepseek2: 576-wide BF16 latent per layer;
  - deepseek4/deepseek41: compressed latent/key rows by ratio plus
    T*max_context score buffer and DS41 candidate mask words;
  - inkling2_loop: 8 full visits + 40 sliding visits (ring window+chunk).
  The growth over the 1,024-token baseline is subtracted from the automatic
  cache budget. At `max_context >= 131072 && chunk_capacity <= 128` the fixed
  reserve is 1 GiB (was 2 GiB) so nearly-full-VRAM KV caches still load.
- Paged host-backed KV (Qwen4/Laguna `KV_POOL_MIB` evict mode) also reserves the
  full-context host backing from the automatic host expert cache budget: BF16 at
  4 B/element for Qwen4/Laguna, or the packed ROT page bytes when Qwen4 uses
  `KV_ROT_MODE=rot2/rot4/rot8/k4v8/k8v4`; explicit `HOST_CACHE_MIB` overrides as
  before.

Results:
- Qwen3.8 at 262,144: auto cache 4,727 MiB (chunk64) / 3,654 MiB (chunk256),
  BF16 KV 6.96 GB, answers `4`.
- 15,027-token prompt at 65,536 max context (chunk512): auto cache 8,581 MiB,
  prefill **185.2 tok/s**, output `4`.
- Qwen4-35B at 1,048,576 with `KV_POOL_MIB=64`: auto cache 9,799 MiB, indexer/
  tables 1.45 GB, paged evict, answers `4`.
- GLM-4.7 at 202,752: auto cache 831 MiB (1 GiB reserve), KV 10.98 GB, answers
  `4`. DeepSeek-V4/4.1 at 1,048,576: KV 2.02 / 0.94 GB + 256 MiB score buffer,
  answers `4`. K2 ROT4 at 131,072 (auto 3,366 MiB), Qwen3moe ROT4 at 196,608
  (auto 1,199 MiB), Laguna ROT4 at 262,144 (auto 6,781 MiB), Inkling2 at
  262,144 (auto 3,078 MiB), Qwen3.5-35B at 262,144 (auto 5,124 MiB), DS2-Lite at
  163,840 (auto 6,418 MiB) all load and answer/generate. With section 2.9,
  Qwen3-Coder-53B reaches 262,144 (flat ROT2: auto 4,554 MiB, KV 7.046 GB; or
  ROT4 + KV_HOST: 12.684 GB host KV, 11,248 MiB VRAM cache), K2 reaches its
  declared 524,288 with KV_HOST (ROT4 28.991 GB host KV / 3,070 MiB host cache
  or ROT2 16.106 GB host KV / 15,255 MiB host cache), and Inkling2 reaches
  1,048,576 with ROT4 (section 2.8).

### 2.2 Qwen4 sparse paged/evict KV fix

Previously `q4_kv_paged && q4_kv_evict` called `kv_pool.ensure_main(tid, 0,
last_page)` for every QSA layer, forcing the entire context of a layer into the
bounded VRAM pool, and prefetched all pages of the next layer. With a bounded
pool smaller than the logical table this thrashes/corrupts or is unusable.

Changes:
- `q4_kv_paged` sparse path copies the per-token selected block ids/counts to
  pinned host buffers, builds the exact set of pages read by the paged sparse
  attention kernel (selected 4-token blocks + each query's own tail block) plus
  the pages written this step, coalesces ranges, and calls
  `kv_pool.ensure_ranges_main` only for those pages. Next-layer full prefetch is
  disabled in sparse mode.
- `PagedKvPool::add_table` now permits a bounded pool over a larger logical table
  (host backing is per logical page); `allocate_pages_on`/`allocate_range_on`/
  `ensure_ranges_main` reject any batch larger than `pool_pages` with a clear
  error instead of evicting pages of the same batch.
- Verification: Qwen4 at `max_context=1048576`, `KV_POOL_MIB=16`, chunk64,
  2,238-token prompt: 201,140 evictions, 194,026 host loads, 44 MiB pinned host
  KV, prefill 107.6 tok/s, output ids `332 19 332` (`**4**`) bit-for-bit equal to
  the flat-cache baseline on the same prompt. Tiny-prompt 1M load with 64 MiB
  pool also passes.

### 2.3 GLM split-MLA loading bug

GLM-4.7 (`deepseek2.split_mla=true`) forward required `attn_k_b` and `attn_v_b`
to be pinned in the weight cache; at small cache budgets/large context the pin
loop did not reach them and threw `"deepseek2: attn_k_b is not resident"`.
Both tensors (60.6 + 66.1 MiB total) are now loaded once at init into dedicated
resident `ds2_k_b` / `ds2_v_b` buffers and indexed by per-layer offsets, removing
the `WeightCache` dependency. GLM at its full 202,752 context works with a
512 MiB explicit cache and with the automatic 831 MiB budget.

### 2.4 Qwen4 MTP default

Measured warm 32-token cat story (identical output ids for every draft count):
off **48.3 steps tok/s** (49.8 tool), MTP1 44.1 (45.5), MTP2 37.0 (38.2), MTP3
37.4 (38.6), MTP4 32.2 (33.2). Acceptance was flat at 62 tokens while drafts grew
80->166 verified. Drafting runs the full MTP layer + shared output head and
reads ~3x expert routes, a net loss on this card. `mtp_draft_tokens` default is
now 0; opt-in with `NINFER_RDNA2_MTP_TOKENS`.

### 2.5 TQ1/TQ2 artifact diagnosis

TQ1 models load/run but generate gibberish. Fixed-sentence PPL was 240,743.9 vs
10.75 for a working Q4 Qwen2 model. An independent NumPy forward using the
llama.cpp TQ1_0 block layout reproduced the engine logits for the real artifact
with corr 0.9999987 and max logit diff 0.0276 (target logit 2.417 vs 2.419),
while layer hidden norms exploded (94.9 at layer 1, 260.8 at layer 35). Extended
`test_tq_codecs` at real shape rows=2048, k=512, T=1..64 passes for TQ1_0 and
TQ2_0 (max_abs up to 6.6e-6). Conclusion: kernels are correct; the TQ1 files are
misquantized from their AWQ source. `qwen-tq1-fixed`/`qwen-tq2-fixed` also lack
tokenizer metadata and cannot tokenize; `qwen-tq1.gguf` has corrupted tensor
dimensions.

### 2.6 Qwen4 sparse QSA INT8/ROT/NVFP4/SAW/KVLinC KV

Qwen4 sparse QSA originally rejected INT8 and ROT/NVFP4 KV at init, forcing 1M
context through BF16 host-backed paging. Sparse kernels in
`src/rdna2/ops/qwen4_ops.hip` + declarations in `qwen4_kernels.h` now cover
every flat quantized `KV_ROT_MODE`:

- `qsa_sparse_attention_rot_f32` for rotated 2/4/8-bit K/V (`rot2`, `rot4`,
  `rot8`, `k4v8`, `k8v4`), matching `ops::ggml::kv_store_rot` layout (per-row/
  per-kv-head data, per-32-element BF16/FP32 scales) and applying the
  normalized FWHT to Q on load and inverse-transforming accumulated V once.
- `qsa_sparse_attention_int8_f32` for the per-row/per-kv-head INT8 cache layout
  of `kv_store_int8` (aligned int8 data + FP32 scales).
- `qsa_sparse_attention_nvfp4_f32` for NVFP4 K/V (16/16) and FlagRot /
  query-weighted FlagRot K (32/16, 96/16) with per-piece/whole-head query
  transforms.
- `qsa_sparse_attention_nvfp4_qjl_f32` for QJL-corrected NVFP4 K (64/16),
  including the sign mask and norm residual sketch.
- `qsa_sparse_attention_saw_f32` for SAW-INT4 (48/48), block-diagonal H128
  rotation and per-head FP32 scale/zero tails.
- `qsa_sparse_attention_kvlinc_f32` for KVLinC 2-bit (128/128) and KVLinC-QJL
  (129/128), reading completed 128-token quantized groups and the FP16 residual
  tail (plus the QJL sketch when present).

All iterate only the selected complete 4-token blocks plus the query's own
incomplete tail block, with the same 4-warp split/log-sum-exp merge as the BF16
sparse kernel. `gguf_runtime.cpp` dispatches them when `qsa_pruned` is set and
keeps the existing dense quantized attention for unpruned chunks. Sparse-QSA
init now accepts INT8 and every flat ROT/NVFP4/FlagRot/QJL/SAW/KVLinC mode.

- Paged ROT KV (new): `kv_store_paged_rot_f32`, `attention_gqa_paged_rot_f32`
  and `qsa_sparse_attention_paged_rot_f32` in `qwen4_ops.hip` add ROT 2/4/8-bit
  and hybrid paged caches for both the host-backed evict pool (`per_page=1`) and
  16-page lazy slab tables (`per_page=0`). A 4 KiB page holds `tpp` packed token
  slots (Qwen4 geometry: K/V data + per-head scales = 576 B/token, `tpp=7` vs
  BF16 `tpp=2`); `gguf_runtime.cpp` uses the same layout for QSA, dense chunks
  and the MTP paged path, and sizes evict tables, slab reservations and host
  backing from the packed page size. Paged INT8 and paged NVFP4/FlagRot/QJL/
  SAW/KVLinC remain rejected explicitly.

Verification:
- `test_qsa_sparse_quantized` (in `test_gguf_formats`) compares full selection
  and a contiguous suffix against dense quantized attention (`max_abs=0`) for
  all 12 flat codecs (`rot2`/`rot4`/`k4v8`/`k8v4`/`rot8`, `nvfp4`, `flagrot`,
  `flagrot-qw`, `qjl`, `saw`, `kvlinc`, `kvlinc-qjl`), plus partial-selection
  checks against the BF16 sparse oracle. Max_abs at magnitude 1.836: rot2
  0.8145, rot4 0.1545, k4v8 0.04765, k8v4 0.1545, rot8 0.009084, int8 0.008326,
  nvfp4/flagrot/flagrot-qw/qjl 0.147, saw 0.1552, kvlinc tail geometry 0.003399.
  Completed-group KVLinC checks `kvlinc_q128`/`kvlinc_q128_suffix`/
  `kvlinc_q129`/`kvlinc_q129_suffix` match dense with `max_abs=0`.
- Qwen4 at declared `max_context=1,048,576`, `chunk=64`, no host KV backing,
  all flat modes exit 0 and answer `4` (35-token prompt):
  `rot2` cache 6,706 MiB / `kv_bytes=4,763,504,640`;
  `nvfp4`/`flagrot`/`flagrot-qw` 4,149 MiB / 7,447,859,200; `qjl` 3,430 MiB /
  8,202,833,920; `saw` 4,469 MiB / 7,112,314,880; `kvlinc` 7,026 MiB /
  4,430,581,760; `kvlinc-qjl` 6,307 MiB / 5,185,556,480. ROT4 matches the
  earlier 4,149 MiB / 7,447,859,200 B.
- Qwen4 at 4,096 context on the 557-token prompt (pruning active on the final
  chunk, all modes exit 0, sequential single runs): `rot2`/`flagrot`/`saw`/
  `kvlinc-qjl` ids `2 17775 314 279` (`# Analysis of the`), `flagrot-qw`
  `2 36189 19752 279` (`# Analyzing the`, equal to BF16 baseline), `nvfp4`
  `2 561 69128 13570` (`# The Coastal Town`), `qjl` `2 561 3212 294`
  (`# The Repet`), `kvlinc` `2 357 65209 69128` (`# A Quiet Coastal`);
  prefill 7.04-7.32 s, decode 0.11-0.19 s. Earlier ROT4/INT8 sequential run:
  ROT4 prefill 11.17 s, ids `2 17775 314 279`; INT8 prefill 6.60 s, ids
  `2 36189 19752 279` equal to the BF16 baseline. Wall times are not controlled
  speed comparisons; outputs differ by quantization approximation.
- `test_qwen4_paged_rot_kv`: PASS for `rot2`/`rot4`/`k4v8`/`k8v4`/`rot8` on
  both slab tables and per-page tables for dense and sparse QSA (20 checks,
  `max_abs=0` vs flat ROT kernels).
- Qwen4 paged ROT4 runtime: declared 1,048,576 with 16 MiB evict pool loads
  (auto cache 9,876 MiB, `kv_bytes=1,420,045,200`, `kv_paged_rot=1`, `kv_tpp=7`)
  and answers `4`; explicit host caches 16,000/30,000/40,000 MiB all exit 0 and
  answer `4` (reported 15,998/19,540/19,540 MiB). A 3,227-token prompt at 1M
  with the 16 MiB pool records 19,167 evictions, 18,643 host loads and 18.0 MiB
  pinned host KV (prefill 22.68 s vs 35.06 s flat; decode 0.1197 s vs 0.1734 s
  single sequential runs) and matches flat ROT4 ids `2064 5686 1040 488`.
  Non-evict slab ROT4 (`KV_PAGED=1`, 4,096 context, 557-token prompt) exits 0
  with ids `2 17775 314 279` matching flat ROT4, `kv_segments_used=50`,
  `kv_pool_bytes=3,276,800`, auto cache 10,201 MiB.

### 2.7 Qwen35-MoE companion MTP head attach

`EngineOptions::mtp_model_path` / `NINFER_RDNA2_MTP_FILE` (or auto-discovery
of `qwen35moe-mtp.gguf` next to the target when `mtp_draft_tokens > 0`) attaches
the standalone Qwen3.6-35B-A3B MTP head to `qwen35moe` targets. `prepare_`
validates the companion header (`qwen35moe-mtp.layer == target layers`) before
WeightCache sizing and reserves its resident footprint; `load_qwen35moe_mtp`
loads all 21 tensors into dedicated device buffers (BF16/FP32 dense + IQ4_NL
routed experts), allocates an MTP KV cache (BF16 or ROT matching the main KV
mode, `max_context+16` rows), scratch, and GDN state snapshots + `qkvz/ba`
history for verification rollback.

Drafting computes `h = rms(embed, norm_emb) @ fc_emb^T + rms(main_hidden,
norm_hid) @ fc_hid^T`, runs the layer-40 gated attention over the MTP cache
with its own RoPE positions, routed experts (resident fused IQ4_NL MoE) +
shared expert, `output_norm`, and the target's output head; prompt history is
appended in prefill chunks using K/V projections only. Verification uses the
target `forward(batch,pos)` with `q4_record_state` recording GDN snapshots and
`qkvz/ba`; partial acceptance calls `qwen35moe_restore_verified_state`
(restore + GDN replay of accepted rows), and MTP cache rows are trimmed to the
first true draft row then refreshed from accepted target hidden rows.

Verified on `E:\Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf` (20-token chat prompt,
`max_context=1024`, `chunk=64`, `RUNS=1`, auto budgets, all 10,240 host expert
slots in 17,208 MiB):
- 32-token story: MTP off decode 2.6585 s (12.04 tool tok/s); k=1 1.3721 s
  (23.32), k=2 1.7072 s (18.74), k=3 1.7057 s (18.76), k=4 1.8376 s (17.41);
  every run emitted identical 32 ids to off. `spec_batches=16/15/13/13`,
  `spec_verified=32/44/52/65`, `spec_accepted=31/30/31/31`.
- 128-token story: off 7.3453 s (17.43); k=1 4.4697 s (28.64, 71 batches, 142
  verified, 127 accepted); k=2 4.2377 s (30.21, 56/168/127); k=3 4.5083 s
  (28.39, 53/211/127); all 128 ids identical to off.
- Declared `max_context=262,144` with k=1: loads with automatic cache 5,031 MiB,
  `q35m_mtp=1 active=1 layer=40 vram_mib=1116`, `kv_bytes=5,434,572,800`,
  answers `4`.
- `KV_ROT_MODE=rot4` + MTP k=1: 8-token output ids match the ROT4 no-MTP run.
- `Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf` (block_count 40) attaches and
  emits identical 8-token ids (`# The Keeper of the Windowsill`, accepted 7/8);
  single-run decode 0.816 s vs 0.453 s off is warm-order noise, not a speed
  claim.
- Tiel-Coder-35B-A3B-MTP-APEX (`block_count=41`, `nextn_predict_layers=1`):
  embedded nextn block now loads automatically (`q35m_mtp_embedded=1`): the 20
  `blk.40` tensors map `nextn.enorm`/`hnorm`/`shared_head_norm` to the
  standalone `mtp.norm_emb`/`norm_hid`/`output_norm` roles, `nextn.eh_proj`
  runs as one `2H->H` projection over a 2D-copied `[enorm; hnorm]` concat, and
  the BF16 `ffn_gate_inp_shexp` vector is converted to F32 at load. VRAM
  estimate counts only those 20 tensors: 956 MiB at 1,024 context, 1,466 MiB
  at 262,144. 32-token cat sweep (198-token chat prompt): off decode 1.354 s
  (23.64 tool tok/s), embedded k=1 1.324 s (24.17, accepted/verified 31/44 =
  9/22 drafts), k=2 1.428 s (22.41, 31/57), k=3 1.660 s (19.28, 31/75); all
  output ids identical to off. Embedded @ declared 262,144 k=1 loads with
  cache 4,681 MiB, `kv_bytes=5,434,572,800`, `q35m_mtp_vram_mib=1466` and
  answers `4`. Explicit `MTP_FILE=E:\qwen35moe-mtp.gguf` still selects the
  companion (`q35m_mtp_embedded=0`) and matches off ids.
- Ornith-1.5-122B (`E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf`, 40 GB, 48 layers,
  hidden 3072, 64 GDN value heads, 12 attention layers) verified: 1K context
  coherent `# The Cat Who` (ids `2 561 16847 10166`); declared 262,144 with
  ROT4 answers `4` (cache 9,526 MiB, `kv_bytes=1,968,242,688`); embedded
  `blk.48` MTP block loads automatically (`q35m_mtp_embedded=1`,
  `q35m_mtp_vram_mib=2748` at 1K / `2890` at 262K), including its 2-D
  `[3072,1]` `ffn_gate_inp_shexp.weight`. 16-token cat sweep: off 3.009 s ->
  k=1 2.643 s / k=2 2.818 s / k=3 3.152 s (accepted/verified 14/24, 14/29,
  14/37), all 16 ids identical to off.
- MTP conditioning fix: the stem now receives the target's final-normed hidden
  state (prompt history, carry, verified history) and recursive drafts consume
  the previous draft's final-normed MTP output, matching the reference Qwen3.5
  MTP math. Rechecks (Qwen3.5 k=1 32 tokens 1.363 s vs off 1.754 s, 31/32;
  Tiel embedded k=1 31/44) kept identical output ids and accepted/verified
  counts.

Unfavorable/limits: resident standalone MTP head + KV reserves 606 MiB at
1,024 context and 1,116 MiB at 262,144; Tiel's embedded head reserves 956 MiB /
1,466 MiB. MTP remains off by default; no MTP for multi-sequence generation.
Tiel's embedded head is only marginally faster at k=1 (1.324 vs 1.354 s) and
slower at k=2/3 because its Q8_0 MTP MoE draft step is relatively expensive
and draft acceptance is modest; timing variance between sequential runs is
large enough that only within-run comparisons are meaningful.

### 2.8 Inkling2 ROT KV and declared 1,048,576 context

Inkling2 visits previously allocated only FP16 K/V caches (`kv_finalize_f16` +
`attention_f32`) and silently ignored `KV_ROT_MODE`. Added ROT 4/8-bit support
for both full and sliding visits:

- `src/rdna2/ops/inkling2_ops.hip` + `inkling2_kernels.h`: `kv_finalize_rot`
  (per (token, kv_head): K L2 clip, V RMSNorm, normalized FWHT R=4 rotation,
  signed 4/8-bit per-32 block quantization with BF16/FP32 scales in the
  `kv_store_rot` layout) and `attention_rot_f32` (sliding/full relative-bias
  attention over the rotated cache with per-head sinks and gates; Q rotated
  once, accumulated V inverse-rotated once before gating).
- `gguf_runtime.cpp`: per-visit cache allocation uses `kv_rot_bytes` for
  `rot4`/`rot8`/`k4v8`/`k8v4` (other ROT modes rejected for Inkling2), forward
  dispatches to the new kernels, and the automatic VRAM estimator now computes
  ROT visit sizes instead of always BF16.
- `tests/rdna2/test_gguf_formats.cpp`: new `test_inkling2_rot_kv` compares full
  and sliding ring-wrap quantized attention against the FP16 path.

Evidence:
- Unit test PASS for full and sliding ring-wrap at k4v4/k4v8/k8v4/k8v8
  (full max_abs 0.1204/0.01329/0.1216/0.005386 at mag 1.056; sliding
  0.06947/0.01159/0.07169/0.004411 at mag 0.79).
- Runtime at 1,024 context (`E:\Inkling-2-Mini-UD-Q2_K_XL.gguf`, cat prompt,
  8 output tokens): BF16 `kv_bytes=242,221,056`, ROT4 `97,517,568`, ROT8
  `154,140,672`; all three emitted identical ids
  `200001 200008 371 150409 159306 149878 150921 152627` (`The user wants a
  short story`).
- Declared `max_context=1,048,576`, `chunk=64`, `KV_ROT_MODE=rot4`: loads with
  automatic cache 2,038 MiB, `kv_bytes=9,754,705,920` (9.754 GB), prefill
  1.304 s, decode 0.230 s, ids `200001 200008 371 150409` (`The user`) matching
  the 1K run's first 4 ids.
- Unfavorable/limits: ROT4 is lossy and opt-in; the tested short outputs
  matched BF16 but that is not a general guarantee (quantization error visible
  in unit test). ROT8 at 1M would need ~16 GB KV and does not fit 12 GB; BF16
  remains default and reaches ~333K.

### 2.9 2-bit ROT KV and host-backed ROT KV for Qwen3moe 262K and K2 524K

Two pieces close the remaining declared-context gaps (Qwen3-Coder-53B 262,144
and K2-Horizon 524,288):

1. **2-bit ROT KV codec** (`ggml_ops.hip`, `gguf_runtime.cpp`, `engine.cpp`):
   - `rot_store_head`/`rot_load_value` `Bits == 2`: four symmetric levels per
     rotated 32-value block, BF16 scale `amax * 2/3`, reconstruction
     `(code - 1.5) * scale`; dispatch `(2,2)`, `kv_rot_bytes` scale width 2,
     `NINFER_RDNA2_KV_ROT_MODE=rot2|2` accepted in both parsers.
   - `test_gguf_formats`: `kv_rot 2/2 attention max_abs=0.8008 mag=1.633 PASS`
     (2-bit error ~5x the 4-bit 0.162 at mag 1.688; tolerance `0.5+0.5*mag`).
   - Qwen3-Coder-53B (`C:\models\Qwen3-Coder-53B-...Q4_K_M.gguf`) at
     `max_context=262,144`, `chunk=64`: flat ROT2 auto cache 4,554 MiB,
     `kv_bytes=7,046,430,720`, prefill 7.88 s / decode 0.704 s (4 tokens),
     ids `334 785 9565 594` (`**The neighbor's`) matching the 1K ROT2 run's
     first 4 ids. At 1,024: BF16 `**The midnight visitor**` (ids `334 785
     32333 20181 56177 33648 9287 1030`), ROT4 same first 5 ids then coherent
     divergence, ROT2 `**The neighbor's cat</p>` (lossy, opt-in).
2. **Host-backed ROT KV (`NINFER_RDNA2_KV_HOST=1`)** (`ggml_ops.hip`,
   `ggml_kernels.h`, `gguf_runtime.cpp`, `test_gguf_formats.cpp`):
   - `attention_gqa_rot_stream_chunk_kernel` + `..._finalize_kernel`: online
     softmax per (token, q-head, warp) across history chunks staged in a small
     device cache; per-4-aligned chunk starts preserve flat-kernel row order;
     `RotHostKv` stores full `max_context` data/scales in pageable host slices
     (lazily committed), stages new tokens via `kv_store_rot`, copies D2H/H2D
     per slice, and owns the per-warp state buffers.
   - K2 and qwen3moe init/forward/reset use it when enabled; with a ROT mode
     restricted to 2/4/8-bit K/V; VRAM estimator returns the constant staging
     size (so the weight cache gets 11,248 MiB at large context), automatic
     host expert cache subtracts the full-context host KV bytes, and reports
     expose `kv_host`, `kv_host_bytes`, `kv_host_stage_rows`,
     `kv_host_stage_bytes`, H2D/D2H bytes and call counters.
   - Unit test: `kv_rot_stream` for 2/2, 4/4, 4/8, 8/4, 8/8 with 12-row chunks
     over a 37-token prompt and an 8-token slice at pos0=20: `max_abs=0
     slice_abs=0` PASS (bitwise match with flat ROT attention).
   - Runtime (`chunk=64`, cat prompt, 8 output tokens unless noted):
     - Qwen3-Coder-53B 262,144 ROT4 + KV_HOST: `kv_host_bytes=12,683,575,296`,
       `stage_rows=116,508`, `kv_bytes=67,108,608`, cache 11,248 MiB, host
       cache 18,621 MiB, prefill 4.198 s / decode 1.155 s, ids identical to the
       1K ROT4 run (`**The midnight visitor**`). At 1K host vs flat ROT4:
       prefill 5.49 vs 4.10 s, decode 1.77 vs 1.10 s (pageable copy overhead).
     - K2-Horizon-36B 524,288 ROT4 + KV_HOST: `kv_host_bytes=28,991,029,248`,
       `stage_rows=58,252`, `kv_bytes=67,106,304`, cache 11,248 MiB, host
       cache 3,070 MiB, prefill 1.781 s / decode 0.927 s, ids `864 14549 17982
       317 17792 29168 13 21856` (`The rain fell in silver sheets, turning`)
       identical to flat 1K ROT4.
     - K2-Horizon-36B 524,288 ROT2 + KV_HOST: `kv_host_bytes=16,106,127,360`,
       `stage_rows=104,856`, `kv_bytes=67,107,840`, cache 11,248 MiB, host
       cache 15,255 MiB, prefill 2.358 s / decode 0.891 s, ids `864 3318 10249
       803 325 6607 265 3896` (`The user wants me to write a short`) identical
       to flat 1K ROT2 (which differs from BF16 at token 2).
   - Limits: ROT2 is lossy (opt-in); host KV address space is full context
     (16.1/29.0 GB K2, 12.7 GB Qwen3moe) though physical pages commit only as
     written; full-context decode would stream the whole KV per token from host
     (bandwidth-bound, unmeasured beyond short prompts); K2 ROT4 leaves only
     ~3 GiB automatic pinned host expert cache on this 48 GB host; explicit
     `HOST_CACHE_MIB` bypasses the automatic subtraction. BF16 default limits
     are unchanged.

### 2.10 Inkling2 DSpark drafter attach (opt-in)

`dspark-Inkling-2-Mini-Q8_0.gguf` (481 MiB) and `-BF16.gguf` (749 MiB) now
attach to `inkling2_loop` targets with `NINFER_RDNA2_MTP_TOKENS=1..7`
(auto-discovered next to target: Q8_0 then BF16; explicit `MTP_FILE` overrides).
`prepare_inkling_dspark` validates `dflash` metadata and all 58 tensor shapes
against the target's visit schedule (`target_layers=[5,23,41,48]` -> output of
visits 4/22/40 plus the final normed hidden) and computes the exact resident
footprint (weights, per-layer F16 KV caches, 32-slot context ring, joint/Markov
and draft workspace), reserving it from the automatic VRAM budget
(`ink_ds_vram_mib=525` at 1K, `759` BF16, `1557` at 262K, `532` at 1M with
host-backed full-layer KV). When the full-layer draft KV (one of three layers,
pattern `[sliding, full, sliding]`) exceeds 2 GiB, i.e. ~1M context, its K/V
are stored in `hipHostMallocMapped` pinned host memory passed to kernels as
zero-copy device pointers (`NINFER_RDNA2_INK_DS_HOST_KV=0/1` overrides; 4097
MiB at 1M, reported as `ink_ds_host_kv_mib`) and subtracted from the host
expert-cache budget; sliding rings remain in VRAM. New RDNA2 kernels
in `inkling2_ops.hip` implement feature mixes, per-head RMSNorm + NeoX RoPE,
context/block KV store, split uniform GQA attention, BF16/F32 joint projection,
BF16 Markov output scoring and top-16384 candidate selection by BF16 key.
`inkling_forward_chunk` records tap pointers; `ink_ds_inject` runs after
prefill chunks, verified rows and plain decode on accepted rows only;
`ink_ds_draft` runs the 3 non-causal blocks and recurrent Markov head;
`generate_tokens` reuses the existing speculative verify path. BF16
`mask_embd.weight` in the BF16 companion is converted to an F32 mask row at
load.

Results (cat prompt, `max_context=1024`, 48 output tokens, single sequential
same-order runs): off 3.239 s; k=1 **2.743 s** (17.50 tool tok/s, draft-only
acceptance 16/30); k=2 3.163 s (17/57); k=3 3.175 s (20/75); k=4 3.529 s
(20/98); k=7 4.388 s (20/163); all 48 ids identical to off. BF16 companion
explicit override k=3: 24-token run decode 1.280 s vs Q8_0 1.216 s in the
earlier 24-token sweep, ids identical to off. Declared `max_context=262144` with ROT4 target KV
(2,506,948,608 B), cache 7,392/7,529 MiB, DSpark k=2: 16-token run decode
0.854 s vs off 1.014 s, ids identical, spec batches 6/verified 18/accepted 15
(9/12 drafts). At declared 1,048,576 ROT4, DSpark Q8_0 k=1 now loads/runs
with host-backed full-layer draft KV: `ink_ds_host_kv_mib=4097`,
`ink_ds_vram_mib=532`, VRAM cache 1,505 MiB (off target-only 2,038),
`kv_bytes=9,754,705,920`, workspace 70,119,232 B; 16-token cat prompt ids
identical to off (`200001 200008 371 150409 ... 150744`), decode 1.52199 s vs
1.62815 s off, prefill 1.66367 vs 1.48532 s, host cache budget 7,529 MiB.
262,144 stays VRAM-only (`ink_ds_host_kv_mib=0`, estimate 1557 unchanged).
Unfavorable/limits: the 1M path needs ~4 GiB extra pinned host RAM; this test
used a 23-token active context with a 1M allocation, so full 1M-active-context
draft attention (streaming host KV over PCIe, ~27 GB/s measured) is unmeasured.

### 2.11 Qwen35-MoE DFlash2 drafter attach (Ornith-1.5-122B, opt-in)

`Ornith-1.5-122B-DFlash2-Q4_K_M.gguf` (526 MiB) and
`Ornith-1.5-122B-DFlash2-Q2_0.gguf` (`dflash` architecture with DFlash2
conv/selector metadata) attach to `qwen35moe` with explicit
`NINFER_RDNA2_MTP_FILE` and `NINFER_RDNA2_MTP_TOKENS=1..7`. New
`dflash2_ops.hip`/`dflash2_kernels.h` implement tap packing, dynamic grouped
2-tap conv side 0/side 1, block KV store, symmetric-window ring+block attention,
top-16 candidates and Q4_K / Q2_0 conditional selectors. Runtime: validate
metadata and all 96 tensors against the target (hidden 3072, 6 all-sliding
layers, target taps `[2,8,15,21,27,33,40,46]`, block 16, window 2048, codebooks
Q4_K 144 B/row or Q2_0 type-42 72 B/row, mask 248077); reserve weights + 6
context rings + tap capture + GDN snapshot (`q35m_df2_vram_mib=791` Q4_K /
`526` Q2_0, cache 9,432 MiB at 1K Q4_K / 9,697 MiB Q2_0); capture residual
taps after each target layer; project accepted rows into rings; propose W=K+1
block (anchor + masks) with conv/attention/head/selector; verify with existing
speculative path and qwen35moe GDN snapshot restore on partial accept.
`test_dflash2_ops` PASS (conv2 e0=1.49e-8/e1=5.96e-8, top16 exact, selector
id=19 edge=-87751.6, Q2_0 selector id=31 edge=2.44339, attention max_abs=5.96e-8
mag=0.266). 16-token Ornith cat sweep Q4_K_M: off 2.080 s; k=1 2.433 s / k=2
2.746 s / k=3 2.960 s / k=4 3.198 s, all 16 ids identical; spec batches=11,
verified 22/32/41/49, accepted 14 (~3 draft-only acceptances). Q2_0 emits the
same 16 ids (`spec_batches=15 spec_verified=44 spec_accepted=15`) with decode
5.35 s vs off 3.64 s in its sequential pair. Declared 262,144 ROT4 loads/runs
for both (Q4_K cache 8,734 MiB, `kv_bytes=1,968,242,688`; Q2_0 cache 8,999
MiB, answer `4` id 19). Unfavorable: both slower than off on this host-cache
MoE target for short prompts because multi-row verification costs more than
the few accepted drafts save; remains opt-in default off. Host-cache 16/30/40 GiB
runs re-verified (section 3): Qwen3.8 ids identical, cold/warm step rates
4.05/30.37, 7.77/34.83, 8.70/35.00; Qwen4 identical ids, 16 GiB 50.56 warm
steps vs 30/40 GiB 51.53/51.23 (all 10,240 slots fit at 19,540 MiB).

### 2.12 DeepSeek-V4-Flash preview MTP companion attach (opt-in)

`E:\DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf`
(1.31 GB, `deepseek4-dspark`) attaches to the 57.5 GB
`E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf`
(`deepseek4`, 43 layers, hidden 4096, 64 query / 1 KV head x 512, q/o LoRA
1024, 8 output groups, 160 experts top-6, HC 4 streams) with
`NINFER_RDNA2_MTP_TOKENS=1..7`; when `MTP_FILE` is unset the runtime
auto-discovers the unique `*MTP*.gguf` next to the target whose architecture is
`deepseek4-dspark` (explicit `NINFER_RDNA2_MTP_FILE` overrides). The target
has `nextn_predict_layers=1` metadata but no embedded `mtp.*`/`blk.43` tensors.
The companion header carries DSpark metadata (`block_size=5`,
`markov_rank=256`, `noise_token_id=128799`, `target_layer_ids=[40,41,42]`,
`stage_count=1`, `n_layers=1`) while the payload is the preview single-block
NextN layout: 32 `mtp.0.*` tensors (`e_proj`/`h_proj` Q8_0, `enorm`/`hnorm`/
`norm`, one attention + HC + 160-expert IQ2_XXS/Q2_K MoE block, `hc_head_*`)
with no Markov/confidence tensors. Validation requires that exact 32-tensor
set and geometry and rejects other layouts instead of inventing missing heads.

New `src/rdna2/ops/ds4_mtp_ops.hip` / `ds4_mtp_kernels.h` add
`add_stream_broadcast_f32`; `gguf_runtime.cpp` adds
`prepare_deepseek4_mtp` (validation + exact resident estimate
`ds4_mtp_vram_mib=1306` deducted from the WeightCache budget: 10,224 -> 8,917
MiB at 1,024 context, 7,773 MiB at 1,048,576), `load_deepseek4_mtp` (all 32
tensors resident, 256-row window ring, 256-row target-hidden history ring,
64-row KV-feed workspace, 1-token full workspace, per-layer compressor
snapshots), `ds4_mtp_capture_hidden` after each prefill chunk, `ds4_mtp_seed`
(feeds the last 128 prompt positions through the KV-only shortcut),
`ds4_mtp_forward_one` (e_proj(enorm(embed)) broadcast + h_proj(hnorm(h)),
HC attention + window-128 attention via ds41 kernels, routed+shared MoE,
hc_head + MTP norm + shared target output head), `ds4_mtp_draft`,
`ds4_mtp_commit` (teacher-forced KV feed of accepted rows), and
`deepseek4_restore_verified_state` (restores ratio-4/128 compressor
`state_kv/score`, ratio-4 `lid_state`, replays accepted compressor inputs via
`state_update_f32`; stale window/compressed rows beyond the accepted prefix
are hidden until overwritten). Optional `NINFER_RDNA2_MTP_MIN_PROB` stops a
draft chain below a top-1 probability floor; `NINFER_RDNA2_MTP_MIN_ACCEPT`
(default 0.65) tracks observed draft acceptance `(accepted-1)/(K-1)` EMA
(alpha 0.3, start 0.75) and switches the generation to INTACT-style Direct
mode (no drafts, no MTP feed) once verification stops paying. Report adds
`ds4_mtp`, `ds4_mtp_active`, `ds4_mtp_vram_mib`.

Verification: `test_ds4_mtp_ops` PASS (`ds4_mtp_add_stream max_abs=0 exact=1`);
prime prompt 16 tokens runs=2 observed identical ids across off/k=1/k=2/k=3
(`20 223 21 223 23 223 25 223 779 223 907 223 1002 223 511 223`). Decode:
off 4.13589 / 1.75026 s; k=1 3.51485 / 1.75724 s; k=2 3.91919 / 2.10790 s;
k=3 4.37440 / 2.48939 s (MTP file inactive with same 8,917 MiB budget:
4.54357 / 2.18028 s). k=1 per-run spec: 8 batches, 16 verified rows, 14
accepted (base 8 + 6 of 8 first drafts); k=2/k=3 add verified rows with no
extra accepted tokens (the chained second draft repeats the previous number).
Auto-discovery verified `ds4_mtp=1 ds4_mtp_active=1
ds4_mtp_vram_mib=1306` and the same ids. Declared 1,048,576 context + MTP k=1
loads/runs (cache 7,773 MiB, `kv_bytes=2,024,992,768`, workspace
133,784,576 B) and answers `4` (id 22), drafting EOS in one K=2 batch.
Unfavorable: k=1 is neutral warm vs target-only off and k>=2 slower;
target-only greedy outputs themselves flip close-call tokens run-to-run on a
creative cat prompt (disclosed rather than hidden); default remains off.
Adaptive Direct fallback verified: prime k=2 totals dropped from 16/46/28 to
`spec_batches=4 spec_verified=12 spec_accepted=8` with identical ids and
decode 4.62116 / 2.15647 s; cat k=1 totals `4/8/6`, decode 6.08767 / 3.16212 s
(unguarded 6.61688 s single run), still slower than target-only off (5.38 /
2.11 s) because loading MTP alone shrinks the target cache budget from 10,224
to 8,917 MiB.

## 3. Host memory budget experiments (16/30/40 GiB)

Re-run 2026-12-21 (same sequence, 48 GB host). Qwen3.8 cat prompt, 8 tokens,
`max_context=1024`, `chunk=256`, runs=2:
- 16 GiB: cold 4.63 tool tok/s (4.05 steps), warm 34.70 tool (30.37 steps),
  slots 7,793 / budget 15,998 MiB.
- 30 GiB: cold 8.88 tool tok/s (7.77 steps), warm 39.80 tool (34.83 steps),
  slots 14,069 / budget 29,998 MiB.
- 40 GiB: cold 9.94 tool tok/s (8.70 steps), warm 39.99 tool (35.00 steps),
  capped at all 15,360 slots / 33,100 MiB.
- All budgets produced identical 8 ids `33 1820 5923 557 524 15756 264 7993`.

Qwen4-35B 32-token cat prompt, runs=2, default MTP off:
- 16 GiB: cold 9.87 tool tok/s (9.57 steps), warm 52.20 tool (50.56 steps),
  slots 8,374 / budget 15,999 MiB.
- 30 GiB: cold 19.97 tool tok/s (19.34 steps), warm 53.21 tool (51.53 steps),
  all 10,240 slots / 19,540 MiB.
- 40 GiB: cold 21.11 tool tok/s (20.45 steps), warm 52.90 tool (51.23 steps),
  same all-expert capacity (capped at 19,540 MiB).
- All budgets produced identical 32 ids (`2 561 12735 40132 271 44 ... 280`).

Unfavorable results kept: 40 GiB provides no capacity gain over 30 GiB (payload
capped), and warm Qwen3.8/Qwen4 differences between 30 and 40 GiB are within
run noise; the large consistent gain is 16 -> 30 GiB (cold prefill/decode and
Qwen4 warm). Warm Qwen3.8 16 vs 30 shows a consistent small gain.

## 4. Paper / reference evaluations

### 4.1 Tideway (arXiv:2611.14848)
Implemented practical subset: 3-tier expert store (pinned dense VRAM + whole
expert VRAM slots with heat quotas + lazy pinned host 16-slot slabs + read-only
disk shards), phase-aware pins, per-layer host quotas; host auto cap 30 GiB.
Warm Qwen3.8 H2D 38.4 MB/step vs 276.7 MB/step cold. Not implemented:
cross-request dedup pools, variable per-phase tensor layouts/repacking.

### 4.2 Speculating Experts (arXiv:2603.19289)
Online zero-training cross-layer route predictor + async VRAM prefetch on a
copy stream implemented behind `NINFER_RDNA2_VRAM_PREFETCH=1`. Measured
regression on RX 6700 XT (28.58 vs 32.56 tool tok/s warm; 4.38 vs 9.10 cold)
from copy-stream contention and WDDM event serialization. Default off; code
retained for evaluation.

### 4.3 MoEpic (arXiv:2509.08342)
Vertical expert split evaluated against measured constraints. Warm expert H2D
~1.4 ms/step while device kernels ~19.8 ms and WDDM per-layer route sync ~8.8
ms gap dominate. ReBAR direct-address host reads measured 27.1 GB/s, same as
DMA 27.4 GB/s, so vertical split or direct host streaming does not remove the
PCIe bandwidth cost. Deferred pending GPU-side routing or much smaller VRAM
expert budgets where miss traffic dominates.

### 4.4 MoE-SpeQ (arXiv:2511.14102)
Lookahead Expert Lookahead Buffer not implemented. Qwen3.8 has no MTP/DFlash
head; Qwen4 MTP remained a net loss on this card (now default off; sweep above);
Laguna DFlash speculative verification is the natural first candidate if
lookahead pinning is revisited.

### 4.5 Seppia (sfumato-ai/seppia)
Adopted applicable mechanisms: 3-tier cache, heat/pin behavior, host pinned
tier, speculative verify where it wins (Laguna DFlash; Qwen4 MTP capability,
disabled by default), lossless BF16 default. Not ported: DFlash2/Suffix drafter
for Qwen4/Inkling2, CUDA Mega-Graph, W4A8/int8 KV default, host-pinned PLE table.
Seppia's 12/16 GiB Qwen4 results use 24 GiB RTX 3090/4090-class bandwidth
(2.5-2.7x measured 322 GB/s) and lower per-launch/driver overhead; absolute
tok/s rows are not portable.

### 4.6 DeepSeek-V4.1-Flash report (arXiv:2609.19969)
DeepSeek-V4.1-Flash technical report: 552B MoE, CED compressed
encoder/decoder (layers 0..19: SWA at 0..1 + ratio-2 compressed attention at
2..19; layers 20..39: ratio-1 global compressed attention sharing layer 20's
KV/index + 128-token SWA branch), CSA2, FP4 main KV (paper 890 B/token),
hierarchical candidate mask (candidate layer 20, block 8, top 2048), SWA
Bounded Replay (Â§3.2.2), DSpark drafter, Single-Pass mHC.

- **Already matched** by the runtime/artifact without new code: cross-layer
  KV/index reuse (`kv_source_layers [2,8,14,20]`, index source layers
  `[2,8,14,20,24,28,32,36]`), candidate layer 20 / block 8 / top 2048 mask,
  FP4 E2M1+E4M3 latent/key caches (288 B/latent row, 68 B/index key row) and
  FP8 E4M3+E8M0 SWA ring (528 B/row). Measured KV footprint at 1,048,576
  tokens: 938,835,968 B = 895 B/token vs paper 890 B/token (indexer/score
  buffers account for the 0.6%).
- **Implemented this cycle (opt-in): Decoder SWA Bounded Replay.** With
  `NINFER_RDNA2_DS41_REPLAY=1`, the main prefill loop runs only layers 0..19
  for every chunk (`ds41_pass=EncoderSplit`); at the encoder boundary the
  split layer 20's global compressed KV + indexer keys are generated for all
  prompt tokens from encoder hidden state, and the last `window=128` rows of
  the boundary 4-stream `h` and FFN pre-mix are copied to a ring. A second
  pass replays the last `min(P,128)` tokens through layers 20..39 in chunks
  of `chunk_capacity`, restoring those rows and using the new `win_start`
  argument of `ds41_ops.hip::sparse_attention` so its SWA lower bound is
  `max(win_start, p-window+1)`; layer 20's compressor work is skipped in
  replay because its cache is already complete. Engram history, candidate
  masks and verification snapshots are restricted to the appropriate passes;
  subsequent decode runs the normal full 40-layer path. Prompt <= 128 tokens
  is exact (whole prompt replayed with `win_start=0`).
- **Measured (RX 6700 XT, 2,048 MiB VRAM weight cache, 30 GiB host cache):**
  - 91-token prompt, 8 outputs: identical ids/text with replay on/off
    (`The engineers in the quiet coastal town were`); prefill 19.12 vs 18.73 s.
  - 352-token prompt, 8 outputs: identical ids/text (`The passage describes
    engineers in a quiet coastal`); prefill 34.80 / 34.73 s (off, two runs) ->
    25.24 s (on), 10.11 -> 13.94 tok/s; weight uploads 205.97 -> 147.60 GB.
  - 3,294-token needle prompt, 12 outputs: identical ids/text
    (`MERIDIAN-742`, fact at the very beginning retrieved via layer 20 global
    KV); prefill 278.60 -> 126.71 s (11.82 -> 26.00 tok/s, **2.20x**);
    weight uploads 363,767 -> 202,782 copies; decode 4.55 -> 5.57 s for 5
    tokens (fewer decoder expert layers touched during prefill leaves host
    cache less warm â€” unfavorable, stated rather than hidden).
- **Disposition/gaps:** default remains the full 40-layer pass because the
  decoder local SWA branch is truncated at the replay boundary (approximate;
  paper says negligible degradation from post-training awareness) and these
  tests cover exact matches only on three prompts, not a perplexity sweep.
  Not implemented: DSpark drafter attach for DS41 (only a
  `deepseek4-dspark` companion exists on disk), Single-Pass mHC fusion,
  encoder SWA bounded replay/prefix caching (no public prefix-cache route),
  overlapped Engram table reads (current `lookup_rows_dequant` issues a
  Windows `PrefetchVirtualMemory` hint for each 24-row batch, still
  synchronous page-in).

### 4.7 JEPA / world-model references (INTACT, SADL, LeJEPA, LeWorldModel, V-JEPA 2, Platonic, LeVJEPA, 360-JEPA, Chen)

Checked the linked JEPA/representation-learning papers and repositories:
- **INTACT** (arXiv:2607.26056v2) and **open_solved_jepa**
  (`vanwayplus/open_solved_jepa`): shared three-layer MLP action operator
  trained on attached local successor and detached future-goal intents plus a
  6-layer causal Forward predictor; the repo is PyTorch LIBERO/MuJoCo
  training/evaluation code + JSON diagnostics.
- **SADL** (arXiv:2611.21596, `zju3dv/SADL`): one-sided Supply-and-Demand
  regularizer directly on the encoder; BatchNorm projector/demand geometry;
  PyTorch training code and checkpoints.
- **LeJEPA** (arXiv:2511.08544): Sketched Isotropic Gaussian Regularization
  (SIGReg), collapse-avoidance theory for JEPA embeddings.
- **LeWorldModel** (arXiv:2603.19312): end-to-end pixel JEPA with prediction +
  SIGReg; 15M-parameter control world model.
- **V-JEPA 2** (arXiv:2506.09985): video SSL pretraining, V-JEPA 2-AC latent
  action-conditioned planner (Droid robot data).
- **Platonic representations** (arXiv:2610.39302): Platonic representation
  theorem for JEPA good views vs next-token prediction bad views, alignment
  scaling on 940M image-text pairs.
- **LeVJEPA scaling laws** (arXiv:2612.06223): compute/data scaling of video
  JEPA pretraining up to 1.01B parameters / ~170k hours.
- **Chen, "Why JEPA and LeJEPA Can Fail at Every Global Optimum"**
  (arXiv:2612.26987): finite-process impossibility/counterexamples (Lean 4
  verified) for white scalar self-prediction LeJEPA and action-conditioned
  losses; latent predictive loss need not preserve downstream accuracy.
- **360°-JEPA** (arXiv:2612.22573): ray-aligned latent prediction over
  equirectangular panoramas with momentum-teacher DINO-style encoders; 360RepBench.

Applicability: these are representation **training** papers and PyTorch model
code; none supplies C++/HIP inference kernels, GGUF/tokenizer loading, KV-cache
layouts, memory-tier streaming, context extension or serving code usable by
this engine. Direct import is **not applicable**. The reusable analogy already
applied is INTACT's **Direct vs Guarded verification** lesson (paper RQ3 and
SADL's one-sided penalty: optional local verification helps task-specific
models but hurts shared-encoder models, so verification must be opt-in, gated,
and paid only when it pays). We mapped that to the DeepSeek-V4 preview MTP
drafter: opt-in default off, measured useful depth k=1, optional top-1
draft-probability gate `NINFER_RDNA2_MTP_MIN_PROB`, and the default-on
adaptive Direct fallback `NINFER_RDNA2_MTP_MIN_ACCEPT=0.65` (observed
acceptance EMA; stop drafting/feeding when verification stops paying), matching
the existing DFlash `dflash_multi_min_prob` gate. Chen's impossibility result reinforces
keeping the target's real argmax as the only acceptance oracle (we do not
accept drafts on a proxy confidence/loss). SADL/centralized CKA/delta-z
metrics and SIGReg are training-side diagnostics/regularization and were not
imported into the inference runtime; 360°-JEPA/V-JEPA 2/LeWJEPA/Platonic
target unimplemented training or panoramic-encoder workflows outside this
from-scratch inference engine.

## 5. Verification summary

- `ninfer_rdna2_test_gguf_formats.exe`: exit 0, all PASS (includes extended
  TQ1/TQ2 real-shape oracle, grouped attention, F32 rowblock, Q5_1 short-K,
  argmax tie/tail).
- `ninfer_rdna2_test_paged_multi.exe`: exit 0 (host-backed eviction and
  window/ring tests).
- Dense PTQ1 gate: `-6.73554707 -12.9865961`, `next_after_three=0`.
- Large-context/long-prompt runs listed in benchmark-6700xt.m (Qwen4 paged
  1M + 2,238-token prompt matches flat ids; Qwen3.8 15,027-token prompt output
  `4`; all other max-context loads/generations above).
- Model sweep with the new build covered dense/ternary, qwen2/llama/bitnet,
  qwen3moe, qwen35/qwen35moe, qwen4exp, deepseek2, deepseek4, deepseek41,
  k2-horizon, inkling2_loop and Laguna+DFlash; all coherent or expected
  artifacts noted below.
- Full rebuild after replay/dense changes (`cmake --build build/rdna2-dev -j 8`,
  13 targets linked); all three gates above re-run at exit 0.
- DS41 bounded replay checks: 91-token prompt identical 8 ids (exact <= window);
  352-token prompt identical 8 ids at 34.8 -> 25.2 s prefill; 3,294-token
  needle prompt identical `MERIDIAN-742` ids at 278.6 -> 126.7 s prefill
  (2.20x). Default off remains the full pass.
- Qwen4 sparse QSA quantized KV: `test_qsa_sparse_quantized` PASS for every
  flat codec (`rot2`/`rot4`/`k4v8`/`k8v4`/`rot8`, `nvfp4`, `flagrot`,
  `flagrot-qw`, `qjl`, `saw`, `kvlinc`, `kvlinc-qjl` + `int8`); full selection
  and contiguous suffix match dense quantized attention with `max_abs=0`, and
  completed-group KVLinC q128/q129 (+ suffix) match dense with `max_abs=0`.
  Qwen4 1,048,576 flat load/run exit 0 with answer `4` for all modes (cache
  3,430-7,026 MiB, `kv_bytes` 4.43-8.20 GB; ROT4 4,149 MiB/7,447,859,200 B).
  4,096-context 557-token sparse prompt all modes exit 0 with texts/ids in
  section 2.6. Qwen4 paged ROT KV: `test_qwen4_paged_rot_kv` PASS (20 checks,
  `max_abs=0` vs flat ROT); 1M host-backed ROT4 with 16 MiB pool answers `4`
  under auto and 16/30/40 GiB explicit host caches, and a 3,227-token prompt at
  1M matches flat ROT4 ids with 19,167 evictions/18,643 loads/18.0 MiB pinned
  host KV; slab paged ROT4 at 4,096 matches flat ROT4 ids. Final gates after the
  change: build exit 0, `gguf_formats` exit 0, `paged_multi` exit 0, PTQ1 exit
  0 (`scores -6.73554707 -12.9865961`, `next_after_three=0`), `git diff --check`
  exit 0.
- Qwen35-MoE companion MTP attach: Qwen3.5-35B 32-token sweep k=1..4 all
  bit-identical ids to off (decode 2.659 s off -> 1.372 s k=1 / 1.707 s k=2);
  128-token sweep k=1..3 all identical ids (7.345 s off -> 4.470 s k=1 /
  4.238 s k=2 / 4.508 s k=3); full 262,144 context with k=1 loads (auto cache
  5,031 MiB, `q35m_mtp_vram_mib=1116`, `kv_bytes=5,434,572,800`) and answers
  `4`; Ornith and Tiel companion attaches emitted identical 8-token ids.
- Inkling2 ROT KV: `test_inkling2_rot_kv` PASS (full and sliding ring wrap,
  four bit modes); Inkling2 at 1,048,576 declared context loads with ROT4
  auto cache 2,038 MiB and `kv_bytes=9,754,705,920`, emitting coherent ids
  matching the 1K run's leading ids.
- ROT2 + host-backed ROT KV: `kv_rot 2/2` PASS (max_abs 0.8008 mag 1.633);
  `kv_rot_stream` 2/2, 4/4, 4/8, 8/4, 8/8 chunked host parity PASS with
  `max_abs=0 slice_abs=0`. Qwen3-Coder-53B 262,144 flat ROT2 (auto 4,554 MiB,
  7.046 GB KV) matches 1K ROT2 ids; ROT4 + KV_HOST 262,144 matches 1K ROT4
  ids with 12.684 GB host KV; K2 524,288 ROT4 + KV_HOST (28.991 GB host KV)
  and ROT2 + KV_HOST (16.106 GB host KV) match their 1K flat ids. Full build
  (`cmake --build build/rdna2-dev -j 8`) exit 0; `gguf_formats`, `paged_multi`
  and PTQ1 (`-6.73554707 -12.9865961`, `next_after_three=0`) gates exit 0.
- Embedded Qwen35-MoE MTP block + final-normed conditioning: Tiel embedded
  auto-attach (`q35m_mtp_embedded=1`) and companion auto-discovery both load
  with identical output ids to off across 32-token k=1..3 sweeps; Tiel at
  declared 262,144 k=1 answers `4` (cache 4,681 MiB, `q35m_mtp_vram_mib=1466`);
  explicit companion override (`embedded=0`) matches off ids. Ornith-1.5-122B
  loads at 1K and declared 262,144 ROT4 (`4`, cache 9,526 MiB,
  `kv_bytes=1,968,242,688`) with its embedded `blk.48` MTP block attaching
  (2-D `ffn_gate_inp_shexp` accepted, `q35m_mtp_vram_mib=2748/2890`); 16-token
  k=1 decode 2.643 s vs off 3.009 s, all ids identical. Rebuild exit 0 and all
  three gates re-run at exit 0 (`-6.73554707 -12.9865961`,
  `next_after_three=0`).
- Inkling2 DSpark: `test_inkling2_dspark_ops` PASS (candidates rows=2
  vocab=600 count=128 PASS; full attention max_abs=1.192e-07 mag=0.528;
  sliding ring max_abs=1.49e-07 mag=0.5632). 48-token cat sweep k=1..7 all 48
  ids identical to off, k=1 decode 2.743 s vs 3.239 s off
  (`spec_batches=30 spec_verified=60 spec_accepted=46`), k=2/3 ~3.17 s,
  k=4 3.53 s, k=7 4.39 s; auto Q8_0 `ink_ds_vram_mib=525`; BF16 explicit
  override k=3 24-token ids identical to off (`ink_ds_vram_mib=759`). At
  declared 262,144 ROT4 + DSpark k=2: 16 ids identical to off, decode 0.854 s
  vs 1.014 s, `ink_ds_vram_mib=1557`, cache 7,392/7,529 MiB,
  `kv_bytes=2,506,948,608`. At declared 1,048,576 ROT4 + DSpark k=1:
  host-backed full-layer draft KV `ink_ds_host_kv_mib=4097`,
  `ink_ds_vram_mib=532`, cache 1,505 MiB, `kv_bytes=9,754,705,920`; 16 ids
  identical to off (`200001 200008 371 150409 ... 150744`), decode 1.52199 s
  vs 1.62815 s off; 262,144 path host flag 0. Full rebuild exit 0; three gates
  re-run exit 0 (`-6.73554707 -12.9865961`, `next_after_three=0`).
- Ornith-1.5-122B DFlash2: `test_dflash2_ops` PASS (conv2 e0=1.49e-08
  e1=5.96e-08; top16 exact; selector id=19 edge=-87751.60156; Q2_0 selector
  id=31 edge=2.44339; attention max_abs=5.96e-08 mag=0.266). Q4_K_M 16-token
  cat sweep all 16 ids identical to off; off decode 2.080 s vs k=1 2.433 s /
  k=2 2.746 s / k=3 2.960 s / k=4 3.198 s; spec batches 11, verified
  22/32/41/49, accepted 14; `q35m_df2_vram_mib=791`, cache 9,432 MiB. Declared
  262,144 ROT4 Q4_K_M load/run exit 0 (cache 8,734 MiB,
  `kv_bytes=1,968,242,688`). Q2_0 companion now attaches: same 16 ids
  (`spec_batches=15 spec_verified=44 spec_accepted=15`), decode 5.35 s vs off
  3.64 s sequential, `q35m_df2_vram_mib=526`; 262,144 ROT4 load/run exit 0
  (cache 8,999 MiB, answer `4` id 19). Host-cache re-run 16/30/40 GiB: Qwen3.8
  output ids identical across all budgets (`33 1820 5923 557 524 15756 264
  7993`), cold/warm steps 4.05/30.37, 7.77/34.83, 8.70/35.00; Qwen4 32-token
  identical ids across all budgets, warm steps 50.56 / 51.53 / 51.23 (30/40
  capped at 10,240 slots / 19,540 MiB).
- DeepSeek-V4-Flash preview MTP attach: `test_ds4_mtp_ops` PASS
  (`ds4_mtp_add_stream max_abs=0 exact=1`); prime-prompt k=1..3 ids identical
  to off; k=1 8 batches / 16 verified / 14 accepted per run (off 4.13589 /
  1.75026 s decode vs k=1 3.51485 / 1.75724 s; k=2/k=3 slower); auto-discovery
  active (`ds4_mtp_vram_mib=1306`); declared 1,048,576 context + k=1 load/run
  exit 0 (`kv_bytes=2,024,992,768`, cache 7,773 MiB) answers `4`. Full rebuild
  exit 0; `gguf_formats`, `paged_multi`, PTQ1 gates exit 0
  (`-6.73554707 -12.9865961`, `next_after_three=0`).

## 6. Remaining gaps / targets

1. WDDM route sync/readback remains the dominant Qwen3.8 short-context idle gap
   (~8.8 ms/step); GPU-side routing for resident experts or CPU-share MoE is the
   main structural fix for ~30 -> 50+ tok/s.
2. Qwen4 sparse QSA accepts flat INT8 and every flat quantized KV codec
   (ROT 2/4/8 + hybrids, NVFP4, FlagRot/FlagRot-QW, QJL, SAW-INT4, KVLinC,
   KVLinC-QJL): at 1M flat modes fit in VRAM (cache 3,430-7,026 MiB, `kv_bytes`
   4.43-8.20 GB; ROT4 4,149 MiB / 7.45 GB). Paged KV now supports ROT 2/4/8 +
   hybrids in packed 4 KiB slots (host-backed eviction and lazy slabs): ROT4 at
   1M auto cache 9,876 MiB, 16 MiB pool, ~6.14 GB worst-case host backing, and
   matches flat ROT4 ids on a long prompt. Paged INT8 and paged NVFP4/FlagRot/
   QJL/SAW/KVLinC remain rejected.
3. Qwen3moe and K2 now reach declared maxima with opt-in modes (section 2.9):
   Qwen3moe 262,144 via flat ROT2 (7.046 GB KV) or ROT4 + KV_HOST (12.684 GB
   host KV); K2 524,288 via ROT4/ROT2 + KV_HOST (28.991/16.106 GB host KV).
   Remaining limits are disclosed there: ROT2 changes greedy outputs (lossy,
   opt-in), host KV decode at full 524K is bandwidth-bound and unmeasured
   beyond short prompts, K2 ROT4 leaves ~3 GiB automatic pinned host cache,
   and BF16 default flat limits stay ~32K K2 / ~131K Qwen3moe. Inkling2
   reaches its 1,048,576 maximum with opt-in ROT4 (section 2.8); default BF16
   remains ~333K.
4. Companion drafters: Qwen35-MoE companion `qwen35moe-mtp.gguf`, Tiel's
   embedded `blk.40` nextn block and Ornith-1.5-122B's embedded `blk.48` block
   attach (section 2.7); Inkling2 DSpark `dspark-Inkling-2-Mini-Q8_0.gguf`/
   `-BF16.gguf` attaches opt-in (section 2.10) including its 262,144 ROT4
   path and 1,048,576 ROT4 via 4097 MiB mapped-pinned host full-layer draft KV
   (long active-context host-bandwidth cost unmeasured). Ornith-1.5-122B DFlash2
   `Ornith-1.5-122B-DFlash2-Q4_K_M.gguf` and `-Q2_0.gguf` attach opt-in via
   explicit `MTP_FILE` (section 2.11), IDs identical and 262,144 ROT4 loads,
   but both are slower than off on the 40 GB host-cache target (multi-row
   verify cost > accepted drafts); both codebook formats are now supported.
   DeepSeek-V4-Flash
   preview MTP companion attaches opt-in by auto-discovery or `MTP_FILE`
   (section 2.12): k=1 first draft ~75% accepted, ids match off on the
   wide-margin prime prompt, 1M context loads/runs; k>=2 slower because the
   chained second draft adds no acceptances, and Markov/confidence-tensor
   DSpark companions are rejected. Still not implemented: Gemma4
   tokenizer/target absent, DeepSeek-V4-Flash full B=5 DSpark Markov block
   drafting, DS41 drafter attach (no standalone artifact; the `deepseek4-dspark`
   file is the preview NextN block used in 2.12). See benchmark-6700xt.m
   section 5.
5. TQ1/TQ2 files are invalid artifacts as diagnosed; no runtime change can
   repair misquantized weights/missing tokenizer metadata.
6. DS41 bounded replay is opt-in (`NINFER_RDNA2_DS41_REPLAY=1`): it truncates
   the decoder SWA local branch at the last 128 tokens (global layer-20 KV is
   complete). Exact outputs on the tested prompts but no long-context
   perplexity/KLD sweep yet. Remaining paper items are Single-Pass mHC fusion
   and DS41 DSpark attach.

## 7. Reproduction

```powershell
cd C:\Users\rr\Desktop\RocmInfer\ninfer-latest\build\rdna2-dev\bin
$env:HSA_OVERRIDE_GFX_VERSION='10.3.1'; $env:PATH="$pwd;$env:PATH"
$env:NINFER_RDNA2_TRACE='C:\Users\rr\AppData\Local\Temp\opencode\q38_cur_trace.jsonl'
.\ninfer_rdna2_test_smoke.exe 'E:\Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf' 'Write a short story about a cat.' 8
# DeepSeek-V4.1 bounded replay opt-in (needs prompt-file env; see benchmark-6700xt.m)
$env:NINFER_RDNA2_MAX_CONTEXT='4096'; $env:NINFER_RDNA2_CHUNK='64'
$env:NINFER_RDNA2_CACHE_MIB='2048'; $env:NINFER_RDNA2_RUNS='1'
$env:NINFER_RDNA2_PROMPT_FILE='C:\Users\rr\AppData\Local\Temp\opencode\ds41_needle.txt'
$ds41='C:\models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf'
.\ninfer_rdna2_test_smoke.exe $ds41 ignored 12
$env:NINFER_RDNA2_DS41_REPLAY='1'
.\ninfer_rdna2_test_smoke.exe $ds41 ignored 12

# Qwen4 1M context with every flat quantized sparse-QSA KV mode (opt-in)
$env:NINFER_RDNA2_MAX_CONTEXT='1048576'; $env:NINFER_RDNA2_CHUNK='64'
Remove-Item Env:NINFER_RDNA2_PROMPT_FILE -ErrorAction SilentlyContinue
foreach ($m in 'rot2','rot4','nvfp4','flagrot','flagrot-qw','qjl','saw','kvlinc','kvlinc-qjl') {
  $env:NINFER_RDNA2_KV_ROT_MODE=$m
  .\ninfer_rdna2_test_smoke.exe 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' 'What is 2+2? Answer with one number.' 2
}
# Qwen4 4,096-context 557-token prompt exercising sparse QSA pruning across modes
$env:NINFER_RDNA2_MAX_CONTEXT='4096'
$env:NINFER_RDNA2_PROMPT_FILE='C:\Users\rr\AppData\Local\Temp\opencode\q4_sparse_prompt.txt'
foreach ($m in 'rot2','nvfp4','flagrot','flagrot-qw','qjl','saw','kvlinc','kvlinc-qjl') {
  $env:NINFER_RDNA2_KV_ROT_MODE=$m
  .\ninfer_rdna2_test_smoke.exe 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' ignored 4
}
# Qwen4 paged ROT4 (host-backed evict pool, 16 MiB) at declared 1M + host budgets
$env:NINFER_RDNA2_MAX_CONTEXT='1048576'
Remove-Item Env:NINFER_RDNA2_PROMPT_FILE -ErrorAction SilentlyContinue
$env:NINFER_RDNA2_KV_ROT_MODE='rot4'; $env:NINFER_RDNA2_KV_POOL_MIB='16'
foreach ($hb in '16000','30000','40000') {
  $env:NINFER_RDNA2_HOST_CACHE_MIB=$hb
  .\ninfer_rdna2_test_smoke.exe 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' 'What is 2+2? Answer with one number.' 2
}
Remove-Item Env:NINFER_RDNA2_HOST_CACHE_MIB
$env:NINFER_RDNA2_PROMPT_FILE='C:\Users\rr\AppData\Local\Temp\opencode\q4_sparse_prompt_3200.txt'
.\ninfer_rdna2_test_smoke.exe 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' ignored 4
# lazy slab paged ROT4 without a pool (4,096 context, 557-token prompt)
Remove-Item Env:NINFER_RDNA2_KV_POOL_MIB
$env:NINFER_RDNA2_KV_PAGED='1'; $env:NINFER_RDNA2_MAX_CONTEXT='4096'
$env:NINFER_RDNA2_PROMPT_FILE='C:\Users\rr\AppData\Local\Temp\opencode\q4_sparse_prompt.txt'
.\ninfer_rdna2_test_smoke.exe 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' ignored 4
Remove-Item Env:NINFER_RDNA2_KV_PAGED -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_KV_ROT_MODE -ErrorAction SilentlyContinue

# Qwen35-MoE MTP head (auto-discovered companion, or embedded nextn block if present)
$env:NINFER_RDNA2_MAX_CONTEXT='1024'; $env:NINFER_RDNA2_CHUNK='64'; $env:NINFER_RDNA2_RUNS='1'
Remove-Item Env:NINFER_RDNA2_MTP_FILE -ErrorAction SilentlyContinue
$env:NINFER_RDNA2_MTP_TOKENS='2'
.\ninfer_rdna2_test_smoke.exe 'E:\Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf' 'Write a short story about a cat.' 32
# Tiel embedded nextn block (no MTP_FILE; report q35m_mtp_embedded=1)
$env:NINFER_RDNA2_MTP_TOKENS='1'
.\ninfer_rdna2_test_smoke.exe 'E:\Tiel-Coder-35B-A3B-MTP-APEX.gguf' 'Write a short story about a cat.' 32
$env:NINFER_RDNA2_MAX_CONTEXT='262144'
.\ninfer_rdna2_test_smoke.exe 'E:\Tiel-Coder-35B-A3B-MTP-APEX.gguf' 'What is 2+2? Answer with one number.' 2
# explicit companion override still honored (q35m_mtp_embedded=0)
$env:NINFER_RDNA2_MAX_CONTEXT='1024'; $env:NINFER_RDNA2_MTP_FILE='E:\qwen35moe-mtp.gguf'
.\ninfer_rdna2_test_smoke.exe 'E:\Tiel-Coder-35B-A3B-MTP-APEX.gguf' 'Write a short story about a cat.' 8
Remove-Item Env:NINFER_RDNA2_MTP_FILE -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_MTP_TOKENS -ErrorAction SilentlyContinue

# Ornith-1.5-122B: declared 262,144 with ROT4 + embedded MTP k=1, then 1K sweep
$env:NINFER_RDNA2_MAX_CONTEXT='262144'; $env:NINFER_RDNA2_MTP_TOKENS='1'
$env:NINFER_RDNA2_KV_ROT_MODE='rot4'
.\ninfer_rdna2_test_smoke.exe 'E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf' 'What is 2+2? Answer with one number.' 2
Remove-Item Env:NINFER_RDNA2_KV_ROT_MODE -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_MTP_TOKENS -ErrorAction SilentlyContinue
$env:NINFER_RDNA2_MAX_CONTEXT='1024'
.\ninfer_rdna2_test_smoke.exe 'E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf' 'Write a short story about a cat.' 16
$env:NINFER_RDNA2_MTP_TOKENS='1'
.\ninfer_rdna2_test_smoke.exe 'E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf' 'Write a short story about a cat.' 16
Remove-Item Env:NINFER_RDNA2_MTP_TOKENS -ErrorAction SilentlyContinue

# Inkling2 full 1,048,576 context with opt-in ROT4 KV
$env:NINFER_RDNA2_MAX_CONTEXT='1048576'; $env:NINFER_RDNA2_CHUNK='64'; $env:NINFER_RDNA2_RUNS='1'
$env:NINFER_RDNA2_KV_ROT_MODE='rot4'
.\ninfer_rdna2_test_smoke.exe 'E:\Inkling-2-Mini-UD-Q2_K_XL.gguf' 'Write a short story about a cat.' 4
Remove-Item Env:NINFER_RDNA2_KV_ROT_MODE -ErrorAction SilentlyContinue

# Ornith-1.5-122B DFlash2 opt-in (explicit companion; embedded MTP remains default)
$env:NINFER_RDNA2_MAX_CONTEXT='1024'; $env:NINFER_RDNA2_CHUNK='64'; $env:NINFER_RDNA2_RUNS='1'
$env:NINFER_RDNA2_MTP_FILE='E:\Ornith-1.5-122B-DFlash2-Q4_K_M.gguf'
$env:NINFER_RDNA2_MTP_TOKENS='1'
.\ninfer_rdna2_test_smoke.exe 'E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf' 'Write a short story about a cat.' 16
$env:NINFER_RDNA2_MAX_CONTEXT='262144'; $env:NINFER_RDNA2_KV_ROT_MODE='rot4'
.\ninfer_rdna2_test_smoke.exe 'E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf' 'What is 2+2? Answer with one number.' 2
Remove-Item Env:NINFER_RDNA2_MTP_FILE -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_MTP_TOKENS -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_KV_ROT_MODE -ErrorAction SilentlyContinue

# DeepSeek-V4-Flash preview MTP companion (auto-discovery next to target or MTP_FILE)
$env:NINFER_RDNA2_MAX_CONTEXT='1024'; $env:NINFER_RDNA2_CHUNK='64'; $env:NINFER_RDNA2_RUNS='2'
$env:NINFER_RDNA2_MTP_TOKENS='1'
.\ninfer_rdna2_test_smoke.exe 'E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf' 'What are the first ten prime numbers? Reply with only the numbers separated by spaces.' 16
$env:NINFER_RDNA2_MAX_CONTEXT='1048576'; $env:NINFER_RDNA2_RUNS='1'
.\ninfer_rdna2_test_smoke.exe 'E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf' 'What is 2+2? Answer with one number.' 3
Remove-Item Env:NINFER_RDNA2_MTP_TOKENS -ErrorAction SilentlyContinue

# Host-cache budget comparisons (16/30/40 GiB; re-run 2026-12-21)
$env:NINFER_RDNA2_MAX_CONTEXT='1024'; $env:NINFER_RDNA2_CHUNK='256'; $env:NINFER_RDNA2_RUNS='2'
foreach ($h in '16000','30000','40000') {
  $env:NINFER_RDNA2_HOST_CACHE_MIB = $h
  .\ninfer_rdna2_test_smoke.exe 'E:\Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf' 'Write a short story about a cat.' 8
}
$env:NINFER_RDNA2_CHUNK='512'
foreach ($h in '16000','30000','40000') {
  $env:NINFER_RDNA2_HOST_CACHE_MIB = $h
  .\ninfer_rdna2_test_smoke.exe 'E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf' 'Write a short story about a cat.' 32
}
Remove-Item Env:NINFER_RDNA2_HOST_CACHE_MIB -ErrorAction SilentlyContinue

# Inkling2 DSpark drafter (auto-discovers dspark-Inkling-2-Mini-Q8_0.gguf next to target)
$env:NINFER_RDNA2_MAX_CONTEXT='1024'; $env:NINFER_RDNA2_CHUNK='64'; $env:NINFER_RDNA2_RUNS='1'
$env:NINFER_RDNA2_MTP_TOKENS='1'
.\ninfer_rdna2_test_smoke.exe 'E:\Inkling-2-Mini-UD-Q2_K_XL.gguf' 'Write a short story about a cat.' 48
$env:NINFER_RDNA2_MTP_FILE='E:\dspark-Inkling-2-Mini-BF16.gguf'; $env:NINFER_RDNA2_MTP_TOKENS='3'
.\ninfer_rdna2_test_smoke.exe 'E:\Inkling-2-Mini-UD-Q2_K_XL.gguf' 'Write a short story about a cat.' 24
Remove-Item Env:NINFER_RDNA2_MTP_FILE -ErrorAction SilentlyContinue
$env:NINFER_RDNA2_MAX_CONTEXT='262144'; $env:NINFER_RDNA2_KV_ROT_MODE='rot4'; $env:NINFER_RDNA2_MTP_TOKENS='2'
.\ninfer_rdna2_test_smoke.exe 'E:\Inkling-2-Mini-UD-Q2_K_XL.gguf' 'Write a short story about a cat.' 16
# 1,048,576 ROT4 with DSpark k=1, full-layer draft KV mapped-pinned host-backed
$env:NINFER_RDNA2_MAX_CONTEXT='1048576'; $env:NINFER_RDNA2_MTP_TOKENS='1'
.\ninfer_rdna2_test_smoke.exe 'E:\Inkling-2-Mini-UD-Q2_K_XL.gguf' 'Write a short story about a cat.' 16
Remove-Item Env:NINFER_RDNA2_MTP_FILE -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_MTP_TOKENS -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_KV_ROT_MODE -ErrorAction SilentlyContinue

# Qwen3-Coder-53B declared 262,144: flat ROT2, then ROT4 + host-backed KV
Remove-Item Env:NINFER_RDNA2_KV_HOST -ErrorAction SilentlyContinue
$env:NINFER_RDNA2_MAX_CONTEXT='262144'
$env:NINFER_RDNA2_KV_ROT_MODE='rot2'
.\ninfer_rdna2_test_smoke.exe 'C:\models\Qwen3-Coder-53B-A3B-Instruct-TOTAL-RECALL-v2-MASTER-CODER-L.i1-Q4_K_M.gguf' 'Write a short story about a cat.' 8
$env:NINFER_RDNA2_KV_ROT_MODE='rot4'; $env:NINFER_RDNA2_KV_HOST='1'
.\ninfer_rdna2_test_smoke.exe 'C:\models\Qwen3-Coder-53B-A3B-Instruct-TOTAL-RECALL-v2-MASTER-CODER-L.i1-Q4_K_M.gguf' 'Write a short story about a cat.' 8

# K2-Horizon declared 524,288 with ROT4 or ROT2 host-backed KV
$env:NINFER_RDNA2_MAX_CONTEXT='524288'
$env:NINFER_RDNA2_KV_ROT_MODE='rot4'
.\ninfer_rdna2_test_smoke.exe 'E:\K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf' 'Write a short story about a cat.' 8
$env:NINFER_RDNA2_KV_ROT_MODE='rot2'
.\ninfer_rdna2_test_smoke.exe 'E:\K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf' 'Write a short story about a cat.' 8
Remove-Item Env:NINFER_RDNA2_KV_ROT_MODE -ErrorAction SilentlyContinue
Remove-Item Env:NINFER_RDNA2_KV_HOST -ErrorAction SilentlyContinue

.\ninfer_rdna2_test_gguf_formats.exe
.\ninfer_rdna2_test_paged_multi.exe
.\ninfer_rdna2_test_e2e.exe 'E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf' scores
```

## 8. 2026-12-21 update: Gemma 4 and Flint text runtimes (synthetic parity)

Implemented and synthetic-verified (not yet real-artifact verified; see
`benchmark-6700xt.m` section 7 and `TODO.md`):

- **Gemma 4 text (`gemma4`)**: `init_gemma4` / `gemma4_forward_chunk` /
  `gemma4_logits_rows`, per-layer KV heads/dims, sliding ring + linear full
  caches, K=V full layers, proportional RoPE via `rope_freqs.weight`,
  Q/K/V RMS norms, GeGLU dense MLP, softmax top-k MoE with per-expert output
  scales and combined `ffn_gate_up_exps.weight` two-bank WeightCache,
  sandwich norms, per-layer output scale, tied head, logit soft cap, and the
  `gemma4` BPE tokenizer (U+2581 spaces, merges, `<0xXX>` byte fallback).
  Synthetic MoE/dense greedy ids match `tools/reference/gemma4.py`; top-1
  logits differ by 0.0016/0.0011 from BF16 K/V storage.
- **Flint text (`flint`)**: `init_flint` / `flint_forward_chunk` /
  `flint_logits_rows`, GQA with QK RMS norms and per-head learned attention
  sinks implemented by native `attention_gqa_sink_f32` (32-lane warp kernel,
  BF16 K/V caches, causal + sliding ring windows), `rope_pattern` layers with
  NeoX RoPE and full layers without positional encoding, leading dense SwiGLU
  blocks, sigmoid top-k MoE with normalized weights plus always-on shared
  expert, untied head, and `flint` pre-tokenizer split pattern
  (`kFlintSplitPattern`, `BpeSplit::Flint`). Synthetic 3-layer greedy ids
  `29 29 29 29` and top-5 logits match `tools/reference/flint.py`.
- **Ops/tests**: new `gelu_tanh_mul_f32`, `scale_inplace_f32`,
  `scale_cols_f32`, `softcap_f32`, `attention_gqa_sink_f32`; new
  `tests/rdna2/test_families.cpp` oracle test binary (all PASS, max_abs
  <= 4.5e-7 for elementwise, 7.55e-8 for sink attention).
- **Gates**: rebuild exit 0; `test_families`, `test_gguf_formats`,
  `test_paged_multi`, PTQ1 `scores -6.73554707 -12.9865961`,
  `next_after_three=0`, all exit 0; `git diff --check` exit 0.
- **Remaining**: real Gemma 4 26B-A4B/31B QAT and Flint UD-Q4_K_XL artifacts
  are absent locally and network downloads are too slow (Gemma 4 14.44 GB at
  ~0.2-0.3 MB/s; Flint ~23.4 GB); real-tokenizer/tool-call tests, KV codecs,
  drafters, vision and serving for these families remain pending. See
  `TODO.md` for the complete papers/references and model-support register.

## 9. 2026-12-21 update: Hy4-Flash (`hy_v4_flash`) text runtime (synthetic parity)

Implemented Tencent Hy4-Flash's GGUF text runtime and synthetic-verified it
(real artifact unavailable; see `benchmark-6700xt.m` §8 and `TODO.md`):

- **Runtime**: `init_hy4` / `hy4_forward_chunk` / `hy4_logits_rows`, startup
  report and context-budget reserve (BF16 `[kv_lora + rope]` latent cache per
  layer, ring for SWA layers; pooled/tail indexer and score/pick workspace).
  Implements 4-stream iHC pre/post/output collapse, hybrid absorbed gated MLA
  with per-head sinks, per-layer SWA vs sparse layers, compressed k-pool
  indexer with interleaved partial RoPE, leading dense SwiGLU layer, latent
  clamped-SwiGLU MoE top-k sigmoid routing + shared expert, and Engram blocks
  (hash token map + `per_layer_token_embd` Q4_0/IQ4_NL/Q8_0 table lookup +
  RMS gate residual).
- **Kernels** (`hy4_kernels.h`/`hy4_ops.hip`): `ihc_gates_f32`,
  `ihc_collapse_norm_f32`, `ihc_post_f32`, `engram_lookup_norm_f32`,
  `engram_apply_f32`, `swiglu_clamped_f32`, `mla_attention_f32` (ring/window,
  sinks, sparse pick blocks + tail), `indexer_pool_f32`, `indexer_tail_write_f32`
  (latest-token-per-slot, race-free), `indexer_scores_f32`,
  `indexer_select_f32` (radix top-k stable lower-index ties), plus head
  transpose/copy/kv-store helpers.
- **Synthetic parity** (`hy4_tiny.gguf`, 3 layers, hidden 256, 4 experts
  top-2, Engram layer 1, window 16, kpool=4/top-k=8):
  - `ab` → `3 407 335 493` (matches FP64 reference; top-5 `3(1.0182)
    414(0.8865) 345(0.7943) 303(0.7897) 407(0.7575)` vs FP64 `3(1.014727)
    414(0.885703) 345(0.795216) 303(0.793302) 407(0.753315)`).
  - `ababab` chunk=2 and chunk=8 → `329 393 401 369`; BF16-KV reference
    top-5 at q8 matches exactly (`369(0.7983) 114(0.7891) 319(0.7753)
    311(0.7685) 151(0.7647)`), confirming BF16 cache rounding accounts for the
    FP64 difference. Fixed a multi-token indexer tail-ring write race found in
    this check.
  - 24-token prompt over the 16-token window → `355 96 122`; top-5 matches
    BF16 reference within ~0.007.
  - `max_context=4096`, `RUNS=2` → both `3 407`; auto cache 10222 MiB.
- **Permanent tests**: 14 new Hy4 checks in `ninfer_rdna2_test_families.exe`
  all PASS (max_abs ≤ 4.44e-7; exact indexer tail checks; select exact).
- **Gates**: build exit 0; `test_families`/`test_gguf_formats`/
  `test_paged_multi` exit 0; PTQ1 gate `scores -6.73554707 -12.9865961`,
  `next_after_three=0`; `git diff --check` exit 0.
- **Gaps**: real Hy4 release artifact/tokenizer unverified; KV only BF16 (no
  paged/quantized/host-backed KV; 1M context needs >12 GB for sparse latent
  KV); per-head MLA linear launches and indexer radix selection unoptimized;
  no context cache/serving/TP; single-sequence only.


### 9.1 2026-12-22 update: Hy4 host-backed sparse KV and batched MLA/indexer

- **Host-backed sparse KV** (`NINFER_RDNA2_KV_HOST=1` for `hy_v4_flash`):
  pageable host store for sparse-layer BF16 latent rows (~13.5 GiB real 1M
  geometry), per-chunk staging of early causal rows + unique selected complete
  kpool blocks + per-token tails, and `mla_attention_staged_f32`. Automatic
  VRAM reserve excludes sparse KV; configured host cache budget subtracts
  `hy4_host_kv_bytes`; report adds `hy4_host_*` counters and
  `host_cache_budget_cfg_mib`.
- **Measured synthetic 1M parity**: normal vs `KV_HOST=1` on a 32-token prompt
  at `max_context=1048576` both output `303 398 430 101` with identical top-5
  (`diff_count=0`); normal `kv_bytes=402,702,336`, cache 10,728 MiB vs host
  `kv_bytes=49,152`, cache 11,112 MiB (+384 MiB VRAM free, host KV 384 MiB).
  Auto/16000/30000/40000 MiB host budgets report configured
  `30336/15616/29616/39616` MiB (all exit 0).
- **Optimizations**: pinned Q absorption uses batched `mla_absorb_wk_f32`,
  pinned V projection uses new `mla_v_batched_f32` (6/6 fast on synthetic
  prefill+decode, no slow fallbacks); indexer score kernel loads pooled row once
  per warp and reuses across all heads.
- **Tests**: 16 Hy4 checks in `test_families` PASS (new `hy4_mla_staged_host`
  3.523e-08, `hy4_mla_v_batched_q8` 2.415e-05); build and all gates exit 0.
- **Remaining**: real Hy4 artifact/tokenizer; quantized/paged KV; overlapped
  host staging (one sync per sparse layer/chunk currently); unpinned batched
  MLA; faster indexer top-k; serving/TP/prefix cache.


## 10. 2026-12-22 update: Gemma 4/Flint performance attribution, KV/context matrix, rejected variants

> Historical pass: section 11 records the later final build (1,533 prefill,
> ~127.8 tool decode, 635 kernels/step, LooM opt-in); numbers below are
> superseded.

- **Measured state at this pass (High performance, `HSA_OVERRIDE_GFX_VERSION=10.3.1`)**:
  Gemma 4 26B Q2_K_XL warm prefill 614 tok **0.4058 s = 1,513 tok/s**, warm
  decode `Hello` 9 tok median **~120.6 tool / 107.2 steps tok/s** across 8
  warm runs (range 119.7-121.7; ids unchanged `9259 236888 2088 740 564 1601
  611 3124 236881`). Before this pass: 1,479 tok/s, 118.4 tool.
- **What produced the delta**: Q5_K dense 64x128/512-thread prefill tile
  (~149 ms total dense i8 vs 154.4 ms; Q5_K route 95.3 ms at ~14.3 TF/s);
  fused `gemma4_qkv_norm_rope_f32` (norm_heads+RoPE 3.2 -> 1.73 ms prefill,
  0.127 -> 0.100 ms/step decode; two launches -> one per layer); fused
  `gemma4_post_norms_f32` (pair+add_rmsnorm+add_scale ~3.2 -> 1.84 ms prefill,
  ~0.127 -> 0.087 ms/step decode; three launches -> one per layer).
- **Attribution**: prefill device 404 ms: dense Q5_K 95.3, Q6_K 38.0, Q8_0
  17.6, MoE gate/up tiled 128.0 + IQ3_XXS r2 11.0, MoE down 66.3, attention
  28.2 + kv_store 1.25, reduce 3.96, router F32 3.95, quantize 3.50, norms/
  RoPE fused 3.57, other 3.5. Decode device 8.12 ms/step (783 kernels): dense
  matmul 4.70, MoE gate 0.99, MoE down 0.89, Q8_0 0.58, router F32 0.13,
  route_topk 0.13, attention 0.11, qkv_norm_rope 0.10, rmsnorm 0.09, post
  norms 0.09, rest 0.22; plus ~1.2 ms launch/host/sync overhead (~0.1 ms
  softcap+argmax+D2H sync measured separately: 3.2 us + 23.1 us + 50.9 us
  wall).
- **Bottleneck diagnosis**: i8 kernels are issue-bound by stored-format
  decoding/scale arithmetic plus LDS/sync stalls, not raw dot4 peak. Raw
  `v_dot4c_i32_i8` probe 47.4 TOPS; hot Q5_K block 128 dots + 133 non-dot
  instructions, Q6 64+91, gate 48+83, down 96+91 (optimal mix 17-24 TF/s;
  achieved 13-15 dense, 8.8-9.1 MoE, ~0.6 IPC). Attention prefill is ~41% of
  FP32 issue peak (DPP reduction, BF16->F32 shifts and scalar softmax per p).
  Decode is 76% of raw VRAM bandwidth overall (dense 316-334 GB/s, MoE
  282-300 GB/s, output head 363 GB/s) and pays 783 kernel launches/step.
- **Rejected / reverted variants**: 64x128 tile for Q6_K/Q8_0 (bench_i8 14%
  slower: 0.529/0.485 vs 0.470/0.427 ms; VGPR 159/160 vs Q5_K 114); tile128
  `__launch_bounds__(...,2)` register cap (Q5_K 15.0 -> 13.0 TF/s, spills/
  scheduling); 512-thread MoE row-halves (gate 8.79 -> 8.19, down 8.81 ->
  6.13 TF/s; reverted); MoE `launch_bounds`/`waves_per_eu`/unroll(2) variants
  (noise); inline-asm LDS loads without waitcnt (wrong results, timing-only
  artifact rejected).
- **Context/KV verification**: all 13 Gemma 4 KV modes (`off/rot2/rot4/rot8/
  k4v8/k8v4/nvfp4/flagrot/flagrot-qw/saw-int4/qjl/kvlinc/kvlinc-qjl`) plus
  `KV_INT8` pass at 4,096 output `9259`; INT8/ROT2/ROT4/NVFP4/QJL pass at
  262,144 output `9259`; host KV 262,144 and 1,048,576 output `1509` (1,468 /
  1,466 tok/s); 1,215-token chunked prompt device/host `1509 5724`;
  `HOST_CACHE_MIB=16000/30000/40000` at 1M report configured 0/9520/19520 MiB
  after 20,480 MiB host-KV reserve. 26B Q4_0 and 31B Q4_0 reach declared
  262,144 with `KV_HOST=1` (`9259`; 26B 1,215-token prompt `1509 5724` at
  69.7 tok/s prefill, wall 20.0 s), 31B short prompt prefill 3.88 s / wall
  30.4 s. Flint q4_1 reaches declared 262,144 (auto weight cache shrinks to
  4,108 MiB, KV 7.57 GB; `Hello` -> `150006`, warm prefill 0.676 s) and was
  tested at 2K/8K/16K/32K/64K/128K/262K.
- **Tests**: `test_gguf_formats` exit 0 including new fused
  `gemma4_post_norms_f32` and `gemma4_qkv_norm_rope_f32` comparisons; families,
  paged, PTQ1 gate pass; `git diff --check` pass. Remaining gaps: targets
  >2500 prefill / >140 decode not met (1,513 / ~120.6 tool), IQ3_XXS fast path,
  quantize into producer, decode graph/persistent dispatch, Gemma 4
  MTP/vision/unified, Hy4 real artifact, serving/TP/pipeline.

## 11. 2026-12-22 final update: LooM opt-in, final Gemma 4 decode pass, gates

- **LooM (paper [arXiv:2611.06835v1](https://arxiv.org/html/2611.06835v1))**
  implemented as opt-in `NINFER_RDNA2_INK_LOOM=1` in `gguf_runtime.cpp`:
  publish-once loop-invariant KV for `inkling2_loop`. First visit of each
  layer owns the K/V cache (`kv_owner`); later core passes skip K/V
  projections/conv/finalize/history commits and attend on the owner cache.
  `estimate_context_state` counts unique layers once, `reset_state` skips
  shared visits, startup reports `ink_loom=1`. Kernel oracle
  `test_inkling2_loom_publish_once` PASS for `f16_full`, `f16_sliding`,
  `rot4_full` (`untouched=1`, `copy_diff=0`, changed output on altered
  cache). Real `E:\Inkling-2-Mini-UD-Q2_K_XL.gguf`: 1K BF16 `kv_bytes`
  242,221,056 -> 141,557,760 (15.49 -> 16.68 tok/s decode); 262K BF16
  8,809,086,976 -> 4,424,990,720 (17.99 -> 21.01 tok/s; cache 3,078 ->
  7,163 MiB); 1M ROT4 9,754,705,920 -> 4,897,800,192 (14.88 -> 19.64 tok/s;
  cache 2,038 -> 6,643 MiB); chunked 192-token prompt prefill 61.85 -> 71.40
  tok/s; LooM+DSpark k=1 1K BF16 21.34 tok/s with ids matching LooM first 16;
  LooM 1K ROT4 17.04 tok/s. **Unfavorable/limitation**: existing checkpoint
  was trained with per-visit KV, so output is approximate/not lossless; on
  the 48-token cat prompt text stays coherent but diverges after ~12 tokens
  (48/48 ids differ at 48 tokens). No LooM-trained checkpoint exists locally
  to measure true quality. Only cache sharing is implemented (no random-depth/
  static path search, skipped-layer publication reuse, learned planner,
  grouped memory or SWA replay prefill); default off. NLL follow-up pass
  (85-token prose prompt, 84 scored positions, `NINFER_RDNA2_SCORE_ONLY=1`,
  modes via `NINFER_RDNA2_INK_LOOM_MODE`, layers via `_LAYERS`): default
  2.35785; ROT4 KV without LooM 2.38984 (+0.032, kv 2.51 GB at 262K);
  LooM `mid` 2.48388 (+0.126, best LooM, kv 4.42 GB); `pair_first` 2.50279;
  `pair_last` 2.52114; `overwrite` 2.81818; `pair_outer` 2.87366;
  `publish` 3.03709 (+0.679). Same NLL at 1K and 262K; greedy ids can match
  default while NLL degrades. Conclusion: the loss is inherent to sharing on
  a per-visit-KV checkpoint (the paper's fix is Random-Depth training plus
  path search) and KV quantization dominates LooM on quality and memory.
- **Final Gemma 4 26B-A4B UD-Q2_K_XL state**: warm prefill 614 tokens
  **0.4005 s = 1,533 tok/s** (1533.13/1532.45/1532.38; cold 0.667 s / 920.3);
  warm decode `Hello`/9 tokens combined 8 warm runs **median ~127.77 tool /
  ~113.57 steps tok/s** (range 127.22-128.20; 70.3-70.7 ms/8 steps); traced
  decode **8.066 ms/step device, 635 kernels/step**; ids unchanged `9259
  236888 2088 740 564 1601 611 3124 236881`, prefill `1509`; `KV_HOST=1`
  614-token prompt 262,144 = 0.4131 s / 1,486 tok/s, 1,048,576 = 0.4137 s /
  1,484 tok/s, output `1509`.
- **Retained final-build optimizations**: fusions A/B/C
  (`NINFER_RDNA2_NO_FUSE_A/B/C` opt-out: post-norms+next attn norm precompute,
  rmsnorm_add_then_norm, rmsnorm_quantize_i8 MoE prequant), IQ3_XXS i8 fast
  path (grouped gate/up tiled/down; no r2 fallback), IQ2_XS precomputed mask
  table, RPW=2 grouped gate/up, shape-specific Q5_K/Q6_K multirow decode
  dispatch (Q5_K k=2816 rows=4096 RW2 / rows>=16384 RW3; Q6_K k=2816 rows=2048
  RW2 / k=8192 rows=2816 RW3), K-quant x-staging removal (E1).
- **Final decode attribution**: dense Q5_K+Q6_K 3.871 ms (multirow 2.769 +
  decode 1.102), MoE gate/up 1.028 ms (~240-272 GB/s), MoE down 0.893 ms,
  dense gate/up fused 0.770 ms, Q8_0 0.578 ms, F32 router 0.133, route_topk
  0.131, post_norms 0.116, attention 0.107, qkv_norm_rope 0.102, rest ~0.93;
  untraced ~8.8 ms/step incl. ~0.7 ms launch/host overhead (635 launches).
  Rejected after interleaved A/B: IQ2_XS paired-block prefetch / sign-mask E2,
  matmul_decode preload removal, 2/3-row per-warp decode, global multirow
  dispatch, NWARPS 4/16/32, RPW 3/4 grouped gate/up, dense gate/up RPW2,
  128-thread Block256 decode, IQ2_XS 2-block preload.
- **Gates (final build)**: `test_gguf_formats` 283 lines / 277 PASS incl.
  LooM oracle; `test_families` PASS; `test_paged_multi` PASS (`max_abs=0`);
  PTQ1 `scores -6.73554707 -12.9865961`, `next_after_three=0`; synthetic PLE
  `output_ids: 109 88 56`, `text=[hS3]`; all exit 0.
- **Remaining**: >2500 prefill / >140 decode unmet (1,533 / ~127.8 tool);
  MoE gate/up bandwidth deficit and 635 launches/step; LooM path search/
  planner/SWA replay; Gemma 4 Assistant MTP/vision/unified 12B; Flint
  tool-call/KV; Hy4 real artifact; dense Qwen4/Edge0/Dexter `.ninfer`,
  serving/TP/pipeline.
