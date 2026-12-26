# Qwen4 MTP block 40 and cache-tier tuning (RX 6700 XT, Windows 11)

This note records the current Qwen4-35B-A3B / Qwen3.8-Flash-Next MTP
implementation, the exactness fixes, and the cache/pin changes that apply to
the streaming GGUF runtime. All timings below are warm `run=2` in one process
unless stated otherwise.

## 1. Embedded MTP block (block 40)

Qwen4 artifacts with `qwen4exp.nextn_predict_layers=1` carry block 40: one QSA
attention + MoE layer, plus the `nextn` stem and hyper-connection head.

- Stem: token embedding RMSNorm (`nextn.enorm`, width H), conditioning
  hyper-connection stream RMSNorm (`nextn.hnorm`, width W = 4H, global over the
  whole 4H vector per token), per-stream concatenation `[e_norm(H); h_norm(H)]`,
  then `nextn.eh_proj` applied to `T * 4` rows (input 2H, output H). The stored
  norm weights are used directly because the converter folds the zero-centred
  +1 into them.
- Block 40 attention is ordinary QSA with its own BF16 K/V cache at
  `max_context + 32` rows. The MoE uses the same 256-expert topology as the
  main layers and shares the bounded WeightCache as layer index 40.
- Draft step: one full block-40 pass on the carry streams and current token at
  position `pos - 1`, followed by the final `hc_head_norm / hc_head_down /
  hc_head_up` mixer (no inject) and the shared output head. Back-to-back draft
  tokens feed the head's own wide streams forward.
- History/KV invariant: MTP KV row `p` pairs main-model streams at position `p`
  with the token at `p + 1` and predicts token `p + 2`. Prompt prefill feeds
  `L - 1` rows and carries the last stream across chunk boundaries. Before a
  verify pass at `pos`, `q4_mtp_pos = pos - 1`; the first draft writes row
  `pos - 1`. After `accepted` tokens, `j = accepted - 1` history rows
  (`q4_h[0..j-1]` paired with `batch[1..j]`) are appended and `q4_h[j]`
  becomes the carry, giving `q4_mtp_pos = pos + accepted - 1`. Rejected
  speculative rows are overwritten before being read.

### Exact restore on partial acceptance

When verify accepts fewer than `K` rows, `qwen4_restore_verified_state`:

1. restores per-GDN-layer conv and recurrent snapshots plus the PLE conv
   snapshot taken before the verify forward;
2. copies the accepted prefix of the recorded pre-conv `qkvz` and `ba` rows
   per layer and replays them with the production `gdn_prep_f32` and
   `gdn_recurrent_norm_f32` kernels;
3. replays `ple_conv_f32` from the snapshot with the recorded normalized PLE
   input;
4. restores `q4_history` to its pre-verify prefix plus accepted ids.

The kernel-level multi-token vs saved-prefix checks are in
`test_gguf_formats.cpp` (`qwen4 gdn_conv/gdn_recurrent/ple_conv/attention
multi-token`), and end-to-end greedy ids match eager decoding across single
and multi-chunk prompts in both `NINFER_RDNA2_DOT4` modes.

### Correctness bug fixed this cycle: T-dependent A8 MoE

With `NINFER_RDNA2_DOT4=1`, Qwen4's T=1 fast path used the FP32 grouped MoE
kernels while T>1 verify used the int8-activation (A8) grouped kernels. The
logit difference was ~0.1-0.5; after a few partial-accept restores the
accumulated state drift flipped a close top-1 margin (`11` vs `303` at token
14 of the 24-token cat prompt). Two changes address this:

- The T=1 fast path now has the same i8 grouped path when MoE A8 is enabled
  (`NINFER_RDNA2_FORCE_MOE_I8=1` or non-Qwen4 architectures).
- Measurements show Qwen4's Q4_K/Q5_K/Q6_K expert slices are slower with A8
  than with the lossless grouped FP32 kernels (`0.602 s` vs `0.488 s` decode on
  the cat benchmark). `moe_i8_enabled_` is therefore off by default for
  `architecture == "qwen4exp"`; `NINFER_RDNA2_DOT4=1` accelerates only the
  dense Q8_0 linears on Qwen4. `NINFER_RDNA2_NO_MOE_I8=1` disables MoE A8 for
  other architectures as a diagnostic, and `NINFER_RDNA2_FORCE_MOE_I8=1`
  restores it for Qwen4.

With either mode, MTP and lookup verification produce the same greedy ids as
eager decoding (checked with 1-5 drafts, forced partial acceptance, and the
83-token multi-chunk prompt).

### MTP draft-count sweep (final)

Prompt: `Write a short story about a cat.` (31 chat tokens), 24 output tokens,
`DOT4=1`, `chunk=64`, `ctx=512`, `CACHE_MIB=10600`, profile with block-40
counts, warm `run=2`:

| `mtp_draft_tokens` | prefill tok/s | decode tok/s |
|---:|---:|---:|
| 1 | 243.5 | 51.61 |
| 2 (historical) | 225.2 | **53.94** |
| 3 | 203.6 | 48.49 |
| 4 | 194.5 | 43.13 |
| 5 | 173.3 | 39.17 |

All rows produced identical output ids. That early sweep used `DOT4=1`, a
warmed 10.6 GiB cache and a 32K context/64 chunk; it has been superseded by the
production-default measurement below. `EngineOptions::mtp_draft_tokens` now
defaults to **0** (plain decode); values 1..7 remain supported and opt-in via
`NINFER_RDNA2_MTP_TOKENS`. MTP history is skipped when `max_new_tokens <= 1`.

**Production-default MTP sweep (late 2026-12-21, final build):**
`Write a short story about a cat.` (31 tokens), 32 output tokens, warm run 2,
`max_context=1024`, `chunk=512`, default auto cache (10,224 MiB), DOT4 off:

| `mtp_draft_tokens` | decode_steps tok/s (`(N-1)/s`) | tool tok/s (`N/s`) | verified / accepted |
|---:|---:|---:|---:|
| **0 (default)** | **48.25** | **49.80** | 0 / 0 |
| 1 | 44.10 | 45.52 | 80 / 62 |
| 2 | 37.04 | 38.24 | 102 / 62 |
| 3 | 37.44 | 38.65 | 134 / 62 |
| 4 | 32.20 | 33.24 | 166 / 62 |

All rows produced identical output ids. Each draft runs the full MTP layer and
shared head while verification reads multiple expert routes, so MTP is slower on
this 12 GB RDNA2 card; the earlier 53.94 tok/s advantage was specific to the
DOT4/A8-chunked configuration and did not reproduce in the default build.

### Fused T=1 Q8 A8 GEMV (bitwise)

`matmul_q8_0_i8_fused_t1_f32` quantizes the activation into LDS inside the
workgroup using the same per-32-block rounding as `quantize_x_i8_f32`, then
runs the NROW=4 sdot4 GEMV. It is used for `tokens == 1` when the matrix is
narrow in rows or K (rows <= 4096 or K <= 512), avoiding a separate quantize
launch where repeated workgroup quantization is small. `test_gguf_formats`
checks bitwise equality against separate `quantize_x_i8_f32` +
`matmul_q8_0_i8_f32` for `(rows=512, k=2048)` and `(rows=37, k=8192)`,
including a zero activation block.

A wider K scratch (`k=8192`) that enabled A8 for all wide-K projections
improved prefill ~3% but added one quantize launch per such linear per verify
batch and slowed MTP decode by ~10%; it was reverted.

## 2. Cache tiers and phase-aware pins

- Block 40 dense weights and its expert layer are added to the cache only when
  `mtp_draft_tokens > 0`; plain decoding (`MTP_TOKENS=0`) keeps the full main
  40-layer VRAM quota.
- Block-40 experts are Q8_0 (layer slot 3,342,336 B) while main layers are
  Q4_K/Q5_K/Q6_K (1,900,544-2,301,952 B). The host tier used the single
  maximum stride for every slot, cutting host capacity from ~8.4k to 5,782
  slots when MTP was active. Host quotas are now allocated by exact per-layer
  slot bytes and a byte budget; Qwen4 MTP host capacity is 9,472 slots with an
  18 GiB request (now all 10,496 = 41 x 256 experts fit with the 30 GiB default
  cap; `host_capacity_bytes_` reports the exact used capacity).
- Block-40 VRAM quota is capped at 64 slots. Uncapped, the flat block-40 route
  profile claimed 147 slots (~491 MB) and reduced main-layer slots; 64 keeps
  draft misses low while freeing main capacity. (Measured 32 vs 64: 64 was
  slightly better on total decode+prefill time.)
- Protected pins are now phase-aware: during prefill the decode hot set is
  protected first and remaining pin budget is filled from combined
  prompt+decode counts; at decode start the protected set switches back to the
  decode-only hot set. `rebuild_protected_pins` can be disabled with
  `NINFER_RDNA2_NO_PIN_PHASES=1`, and `NINFER_RDNA2_PIN_SOURCE=combined`
  selects the prefill-style union policy at startup (experimental).
- Protected experts are no longer forced into a fixed index sub-range of a
  layer's slots; eviction skips protected residents and in-flight pinned slots
  anywhere in the layer. This makes switching protected sets safe (the earlier
  fixed partition could throw `no expert slot` on a second run).
- `NINFER_RDNA2_CACHE_DEBUG=1` prints the VRAM quota, protected pin quota,
  dynamic slot count and host quota per layer.

### Cache/pin measurements (Qwen4 cat prompt)

| Policy | prefill s (tok/s) | decode s (tok/s) | H2D bytes over 2 runs |
|---|---:|---:|---:|
| Decode-only pins, no phase switch (prior) | 0.164 (189) | 0.519 (46.2) | 9.25 GB |
| Combined pins at startup (earlier policy) | 0.135 (229) | 0.560 (42.9) | 9.39 GB |
| Phase-aware pins (plain, MTP=0) | 0.117 (265) | 0.488 (49.1) | 7.58 GB |
| Phase-aware pins, MTP=2 (historical test) | 0.138 (225) | 0.443 (54.1) | 9.00 GB |

Those early table rows predate the production sweep above; the current default
is MTP=0 (plain decode) after the final 32-token measurements.

Session-start baseline on the same prompt was ~0.955 s prefill / 0.801 s
decode (52.3 / 30.0 tok/s). Run-to-run variance on this WDDM host is a few
percent; the `run=2` warm pairs above were taken in the same OS-cache state.

Laguna-S-2.1 IQ2_XXS + DFlash n=3, 50-token prompt, 24 tokens, `DOT4=1`,
`chunk64`, `ctx1024`, `CACHE_MIB=11200`, `chat_clean.json` profile:
warm run 2 is 0.683 s prefill (73.3 tok/s) / 0.650 s decode (36.9 tok/s).
This matches the prior 0.691 / 0.649 result (decode unchanged, prefill -1%).
For Laguna the decode profile fills the pin budget, so the prefill union
selects the same protected set as decode; the earlier 0.698 / 0.706 regression
came from replacing decode pins with combined pins during prefill and is gone.
Output ids are identical to the baseline run.

## 3. A8 quality closure and int8 KV cache experiment

`tests/rdna2/bench_quality.cpp` (`ninfer_rdna2_bench_quality`) adds a public
`Rdna2Engine::score_logits(tokens, first_target)` method returning causal
full-vocabulary logits over the public token domain. The tool supports:
- `dump <model> <prompt_file> <out.bin>`: teacher-forces raw text lines and
  writes per-position target ids plus logits; and
- `compare <fp32.bin> <a8.bin>`: logit abs error, top-1/top-5 agreement,
  KL(FP32 || A8) and NLL/perplexity deltas.

Qwen4 FP32 vs `NINFER_RDNA2_DOT4=1` dense A8 (16 scored positions from two
short raw prompts, 248,077 public tokens, `cache10600`, `ctx512`):

- logit abs diff: mean 0.15043, max 3.69857
- top-1 agreement: 15/16 (93.75%), top-5 overlap 5.0/5
- KL(FP32 || A8): mean 0.00929 nats (0.01340 bits), max 0.07956
- NLL 2.44334 -> 2.39375 (PPL 11.511 -> 10.954 on this sample; A8 is not
  worse here, but this is a small closure sample and DOT4 stays opt-in).

Opt-in int8 KV cache compression (`NINFER_RDNA2_KV_INT8=1`, Qwen4 QSA + MTP
attention): per-(token, kv_head) symmetric int8 K/V plus FP32 scales stored in
the existing cache buffers; buffers are right-sized at init.
- KV bytes: 77,463,552 -> 71,754,240 (QSA KV roughly halved).
- Quality vs FP32 (same 16 positions): top-1 16/16, KL mean 0.00037 nats
  (0.00053 bits), NLL +0.00391 (PPL ratio 1.0039).
- **Performance is worse**: cat prompt warm run 2 MTP=2 was 0.523 s decode
  (45.9 tok/s) vs 0.443 s (54.1 tok/s) BF16, and the long greedy output
  changed at token ~11 because of lossy rounding; prefill was 0.145 s (214.5
  tok/s) vs 0.138 s. The kernel unit test (`test_kv_int8_attention`) passes
  with max_abs 0.00855 vs the BF16 attention output. It remains opt-in and
  off by default; the default KV format stays BF16.

### 4 KiB paged shared KV pool (opt-in)

`NINFER_RDNA2_KV_PAGED=1` stores Qwen4 QSA/MTP K/V in 4 KiB pages from a
shared lazy slab pool: each page holds `tpp = 4096 / (2 * K/V row bytes) = 2`
tokens, each slot containing K then V (both BF16) in one 4 KiB page.
Per-layer segment tables hold one pointer per 16-page (64 KiB) slab; logical
page `p` lives at `table[p >> 4] + (p & 15) * 4096`. Slabs are allocated on
demand and reused across resets; table H2D copies happen only when a new
16-page segment is first touched.

With `NINFER_RDNA2_KV_ROT_MODE=rot2|rot4|rot8|k4v8|k8v4`, the same paged path
uses packed ROT token slots: per slot, K/V code data plus per-head block scales
(Qwen4 ROT4 geometry: 576 B/token, `tpp=4096/576=7` vs BF16 `tpp=2`). The
store/dense/sparse-QSA/MTP paths dispatch to `kv_store_paged_rot_f32`,
`attention_gqa_paged_rot_f32` and `qsa_sparse_attention_paged_rot_f32` for both
the slab table (`per_page=0`) and the host-backed per-page table (`per_page=1`);
the page-pool, eviction, prefetch and table-staging mechanics are unchanged and
context/host-backing estimates use the packed page bytes. Paged INT8 and paged
NVFP4/FlagRot/QJL/SAW/KVLinC remain rejected.

- Unit test `test_kv_paged_attention` verifies paged attention matches
  contiguous BF16 attention bitwise.
- Cat prompt, MTP=2, `DOT4=1`, warm run 2 output ids are identical to the
  contiguous BF16 path:
  - `kv_bytes` (state + tables): 77,463,552 -> 65,865,096; at 55-token
    context `kv_segments_used=22`, `kv_pool_bytes=1,441,792` (about 10 MB
    less total state than the 77.5 MB contiguous allocation).
  - Performance after the segment-table change: prefill 0.1385 s / 223.9
    tok/s vs 0.1378 s / 225.2 tok/s; decode 0.4343 s / 55.26 tok/s vs
    0.443-0.445 s / 53.9-55.2 tok/s. Paged KV is now at parity (within
    noise) with contiguous BF16. Page slabs are still allocated lazily
    during first use (trace allocation trap shows them), so it remains
    opt-in; default remains contiguous BF16.

### Host-backed 4 KiB LRU KV pool with eviction and async prefetch (opt-in)

`NINFER_RDNA2_KV_POOL_PAGES=N` or `NINFER_RDNA2_KV_POOL_MIB=M` (M*256 pages)
enables an MFlashKV-style evictable paged BF16 KV path for the Qwen4 QSA+MTP
caches and Laguna main caches (Laguna DFlash caches stay contiguous). Setting
`KV_POOL_PAGES`/`KV_POOL_MIB` implies paged mode; `NINFER_RDNA2_KV_PAGED=1`
without a pool cap keeps the earlier Qwen4 lazy segment-slab path.
`NINFER_RDNA2_KV_NO_PREFETCH=1` disables the async lookahead for A/B testing.

- **Pool and page tables**: one 4 KiB-aligned device pool of exactly
  `pool_pages * 4096` bytes (+4 KiB alignment slack) is shared by all layers.
  Each layer has a per-logical-page device table (`uint64_t` page address, 0 =
  nonresident). Pages hold `tpp` tokens with K row then V row; Qwen4 uses
  tpp=2 for BF16 or `tpp=7` for ROT4 (packed 576 B slots), Laguna tpp=1, each
  exactly 4 KiB per page. The pool validates
  `pool_pages >= per-layer logical pages` (Qwen4 MTP needs 144 pages at ctx
  256, 272 at ctx 512; Laguna needs 1024 at ctx 1024).
- **LRU eviction and host backing**: resident pages live in an intrusive LRU;
  eviction of a dirty page copies it D2H to a lazily allocated pinned host
  slot (2 MiB host chunks, bounded by used logical pages), clears its device
  table entry, and reuses the slot. Nonresident pages reload via H2D on the
  next ensure; never-written new pages are zeroed on allocation. Dirty state is
  tracked only for pages covering the current write positions, so clean
  reloaded history is not copied back on eviction. Per-layer table updates
  copy through an 8-slot pinned table-stage ring with per-stage events, and
  host copies start only after a main-stream event recorded after the current
  attention kernel.
- **Async prefetch overlap**: after each attention kernel, the next attention
  layer's historical page range (Qwen4 next QSA layer; Laguna layer l+1 with
  window and ring-wrap page ranges) is prefetched on a dedicated copy stream
  while the main stream executes the remaining FFN/MoE work. The main stream
  waits the copy-stream event before the next paged ensure/store/attention;
  the first prefill chunk has no history to prefetch, subsequent chunks warm
  the next layer's history. All events/table stages are stream-ordered and
  reset clears all page tables, host-slot mappings, slots, and counters.
- **Unit tests**: `test_kv_paged_page_attention` verifies the per-page kernels
  match contiguous BF16 attention bitwise for Qwen4 geometry (hd 256, tpp 2)
  and for Laguna ring/window geometry (hd 128, tpp 1, cache_rows 16, window 4):
  `kv_paged_page attention matches contiguous BF16 bitwise PASS` and
  `kv_paged_page ring/window ... max_abs=0 PASS`.

Measured results (warm run 2, same flags as above; outputs verified against
the BF16 baseline):

| Model / pool | Pool + table bytes | prefill tok/s | decode tok/s | Evictions / loads / prefetch calls |
|---|---:|---:|---:|---|
| Qwen4 ctx512 baseline BF16 | 77,463,552 | 224.6 | 55.28 | - |
| Qwen4 ctx512 pool 512 pages (2 MiB) | 67,987,584 | 214.3 | 52.72 | 0 / 0 / 99 |
| Qwen4 ctx256 baseline BF16 | 71,696,384 | 224.6 | 55.28 | - |
| Qwen4 ctx256 pool 160 pages (0.64 MiB) | 66,534,528 | 218.0 | 49.66 | 2,739 / 2,592 / 99 |
| Qwen4 ctx256 pool 160, `NO_PREFETCH=1` | 66,534,528 | 217.1 | 49.43 | 2,739 / 2,592 / 0 |
| Laguna ctx1024 baseline BF16 | 201,326,592 | 62.27 | 31.79 | - |
| Laguna pool 4096 pages (16 MiB) | 17,174,528 | 60.70 | 28.19 | 0 / 0 / 470 |
| Laguna pool 1024 pages (4 MiB) | 4,591,616 | 49.59 | 25.39 | 31,472 / 28,944 / 470 |
| Laguna pool 1024, `NO_PREFETCH=1` | 4,591,616 | 49.97 | 24.14 | 31,472 / 28,944 / 0 |

- Output IDs are identical to the BF16 baseline for all rows above; Qwen4
  pool160 counters also reported `h2d=11,213,904 B`, `d2h=1,658,880 B`,
  `host_pages=301`, `host_pinned=2 MiB`; Laguna pool1024 reported
  `h2d=138,600,448 B`, `d2h=17,186,816 B`, `host_pages=3,524`,
  `host_pinned=14 MiB`.
- **Memory bounds**: device KV is bounded by the configured pool plus tiny
  page tables (Qwen4 ctx512: ~68.0 MB total vs 77.5 MB; Laguna 16 MiB cap:
  ~17.2 MB vs 201.3 MB; Laguna 4 MiB cap: ~4.6 MB + 14 MiB pinned host).
- **Speed tradeoffs**: the per-page table indirection/LRU/table flush cost is
  visible even without eviction (~4.6% Qwen4 decode, ~11% Laguna decode), and
  forced eviction adds host copy overhead (Qwen4 ~10% decode with 160 pages;
  Laguna ~20% decode with 4 MiB). Async prefetch recovered ~5% Laguna decode
  under heavy eviction (25.39 vs 24.14 no-prefetch) and was neutral-to-small
  on Qwen4 (49.66 vs 49.43, within host variance). Prefill with a 16 MiB
  Laguna pool is within ~2.5% of baseline. This mode is therefore opt-in for
  memory-bound cases; default BF16 contiguous caches are unchanged.
- **Multi-sequence shared paged-KV scheduler**: `PagedKvPool` was extracted to
  `src/rdna2/runtime/paged_kv_pool.h` and extended with a sequence id per table,
  a reusable pinned host-slot free list, and `release_sequence(seq)` (drops a
  sequence's resident pages back to the shared free list, frees its host backing
  slots for reuse, and clears its device page tables). Single-sequence engine
  paths use the same class with sequence 0 and retain their existing
  queue/prefetch behavior. `MultiSeqPagedKvScheduler` in
  `src/rdna2/runtime/multi_seq_kv.h` allocates one device table per
  `(sequence, layer)` from a single shared LRU pool and dispatches paged
  store/attention/prefetch for flat or ring/window caches. It is wired into the
  public engine API: `EngineOptions::max_sequences > 1` (default 1 keeps the
  existing single-sequence path unchanged) initializes the shared scheduler in
  the Laguna and Qwen4 generic runtimes instead of per-layer flat QSA KV caches,
  and `Rdna2Engine::generate_multi_tokens(prompts, options)` runs greedy
  batched prefill/decode with per-sequence tables. Qwen4 uses plain batched
  decode (MTP/lookup drafting is not used in its multi-sequence path); Laguna
  supports batched multi-sequence speculative verification for context lookup
  (`lookup_draft_tokens`) and DFlash (`dflash_model_path`, per-sequence DFlash
  K/V cache slots and softmax-probability gating). `generate_tokens` on a
  multi-sequence engine routes through the same shared paged path for one
  sequence. Qwen4 additionally allocates per-sequence GDN conv/recurrent buffers and PLE
  conv state plus per-sequence PLE token history (the recurrent state is
  inherently per sequence and is not paged). Both architectures batch prefill
  and decode rows across active sequences (dense/MoE weights read once per
  full-model pass; Qwen4 fuses active-sequence one-token GDN prep/recurrence and
  PLE conv into batched multi-state launches, and Laguna aligns 32-token tile
  blocks with single-sequence matmul kernel paths for token-exact results).
  Multi-sequence rows use fused per-row paged KV store/attention and per-row
  host-position RoPE kernels; dense PTQ1 and other architectures throw a clear
  unsupported error (dense has no paged path).
  - Unit/oracle tests (`tests/rdna2/test_paged_multi.cpp`,
    `ninfer_rdna2_test_paged_multi`): 3 sequences x 3 layers x 128 context with
    a 72-page (288 KiB) pool forces cross-sequence eviction and host reload;
    paged outputs match independent contiguous BF16 caches bitwise
    (`max_abs=0`), every resident page address is unique/in-bounds/aligned,
    table seq ids and page indexes match, and sequence release frees host slots
    without sharing live slots and reuses cleanly with new data:
    `multi-seq paged flat: max_abs=0 tables=1 evict=1126 loads=518 pool=294912
    resident<=72 host_pinned=4194304 release=1 PASS`. The ring/window case
    (`multi-seq paged ring/window: max_abs=0 evict=46 loads=2 PASS`) matches
    contiguous BF16 with cache_rows=32/window=24 bitwise as well.
  - End-to-end KV-subsystem benchmark (`ninfer_rdna2_bench_paged_multi`, Qwen4
    QSA geometry 16 Q / 2 KV / D=256, tpp=2, 4 sequences x 10 layers x 512
    context, 480-token prefill + 32 decode steps, layer-major scheduling):
    contiguous BF16 caches total 40 MiB and run at 382-390 tok/s (aggregate
    sequence tokens/s). Shared pool results:

    | Pool | Device pool | Evictions / loads | H2D / D2H bytes | Paged tok/s | vs contiguous |
    |---|---:|---:|---:|---:|---:|
    | 256 pages | 1 MiB (40x saving) | 327,424 / 317,440 | 1,314.4 / 44.6 MB | 84.6 | 0.217x |
    | 512 pages | 2 MiB (20x saving) | 327,168 / 317,440 | 1,314.5 / 44.6 MB | 89.7 | 0.230x |
    | 1024 pages | 4 MiB (10x saving) | 326,656 / 317,440 | 1,314.4 / 44.6 MB | 84.0 | 0.216x |
    | 2560 pages | 10 MiB (4x saving) | 325,120 / 317,440 | 1,314.3 / 44.5 MB | 85.9 | 0.220x |
    | 10240 pages | 40 MiB (1x) | 0 / 0 | 1.97 / 0 MB | 252.9 | 0.662x |

    All sub-working-set pools hold 10,240 logical pages (40 MiB) across the 40
    tables in pinned host backing (10,240 host pages = 40 MiB), and because
    every active sequence/layer is revisited each decode step, each bounded run
    thrashes (about 317k page reloads). Even with zero evictions the per-page
    table/LRU metadata path costs ~34% versus contiguous caches. This
    quantifies the memory-speed tradeoff of shared paged KV for multi-sequence
    workloads; BF16 contiguous remains the default.
  - Full-model engine benchmark (`tests/rdna2/bench_multi_seq_engine.cpp`,
    `ninfer_rdna2_bench_multi_seq_engine`): Laguna-S-2.1-PS-IQ2_XXS, chat
    prompts (~48-52 tokens each), max_context 1024, DOT4/DFlash disabled, warm
    runs (reps=2), 11200 MiB weight cache. The multi-seq path produces
    **bit-identical output token IDs** to the sequential single-sequence
    reference (`tokens_match=1`) for all reported cases.
    - Fused batched per-row paged attention/store (`kv_store_paged_rows_bf16`,
      `attention_gqa_paged_rows_f32`) and per-row host-position RoPE
      (`rope_rows_f32`) are used for both Qwen4 and Laguna multi-sequence rows.
      Kernels pass per-row page-table/position/state-pointer batches by value in
      32-row launch chunks (64 rows for RoPE) and match single-table/single-row
      calls bitwise (`kv_paged_rows flat bitwise max_abs=0 PASS` including a
      35-row chunk-boundary case, `kv_paged_rows ring/window bitwise max_abs=0
      PASS`, `rope_rows vs rope_pos max_abs=0 PASS`, and 35-row cross-boundary
      Qwen4 PLE/GDN batch tests max_abs=0 in `test_gguf_formats`). Scheduler
      range residency/dirty marking is coalesced per contiguous sequence run,
      the shared pool coalesces contiguous host-pin/page-slot H2D runs and dirty
      victim D2H runs into larger copies, flushes dirty page tables once per
      batched ensure pass, and touches all resident pages across a multi-request
      ensure batch before allocating any missing page so one request's loads
      cannot evict another request's resident context. Store+attention share one
      residency pass (attention context ranges already cover the current-row
      store pages).
    - Laguna 3 prompts x 8 new tokens, pool 12288 pages (48 MiB): multi
      4.7251 s / 5.08 tok/s vs sequential 5.4708 s / 4.39 tok/s (**1.16x**);
      device KV 51,515,392 B vs 201,326,592 B contiguous (3.9x smaller); zero
      evictions/copies/pinned backing. Decode time 0.9750 s. 3 prompts x 16 new
      tokens: multi 6.1629 s / 7.79 tok/s vs sequential 6.8637 s / 6.99 tok/s
      (**1.11x**), all 48/48 tokens match, decode time 2.3309 s. 4 prompts x 8
      tokens (pool 16384 pages = 64 MiB, zero evictions): multi 6.3877 s / 5.01
      tok/s vs sequential 7.4602 s / 4.29 tok/s (**1.17x**), 32/32 tokens match,
      KV/state 68,685,824 B vs 201,326,592 B.
    - Laguna 3 prompts x 8 new tokens, pool 1024 pages (4 MiB): multi
      5.2156 s / 4.60 tok/s vs sequential 5.8304 s / 4.12 tok/s in the same
      run (earlier stable pair 5.19 s vs 5.46 s, ~1.05x; absolute timings
      vary with host/GPU state). Device KV 5,378,048 B (4,198,400 pool +
      1,179,648 tables, 37.4x smaller); counters after dynamic hot-page
      retention + page-table traffic fixes: **59,610 evictions (was 65,600),
      52,378 host loads (was 58,368), H2D 215,999,488 B (was 266,403,840,
      -18.9%), D2H 30,466,048 B (was 33,742,848, -9.7%), 7,438 host pages
      (was 8,238), 31.46 MB pinned host backing**. Layer-aware retention pins
      the last 5 layers' pages with a dynamic advisory cap
      (`pool_pages - pages_needed_by_current_batch - pool_pages/16`); temporary
      batch pins protect pages needed by the current ensure batch and fall back
      to evicting persistent hot pins if a range cannot otherwise fit. Evicted
      entries are left stale in the device page table (scheduler ensures every
      page range before a kernel reads it), so victim tables are not flushed;
      allocation table updates are tracked in 128-entry dirty blocks instead of
      copying the whole table. Page-table upload bytes fell from ~26.2 MB to
      ~1.46 MB of the H2D total (page reloads 52,378 x 4 KiB = 214.54 MB).
      Coalesced H2D/D2H copies + combined store/attention residency previously
      cut the 4 MiB path from 5.9919 s / 4.01 tok/s (H2D 288,391,168 B) to
      5.1889 s / 4.63 tok/s; dynamic hot retention and table fixes reduced H2D
      traffic a further 18.9% (throughput flat within run noise). The
      eviction-aware tail policy remains active (whole per-sequence tails when
      pool < active working set; H2D 17.8% below unconditional tail batching).
      A per-sequence single-chunk small-pool prefill experiment was tried and
      rejected: it lost shared 32-row tile weight reuse and regressed the 4 MiB
      case to 6.3979 s / 3.75 tok/s.
    - Laguna multi-sequence speculative verification (`DFLASH_TOKENS=1`,
      `dflash_multi_min_prob=0.49`, `dflash_multi_min_rel_prob=0.75`, pool
      1024 pages, warm reps=3, 11200 MiB cache): each active sequence drafts
      independently through its own DFlash K/V cache slot and a batched DFlash
      draft forward shares the drafter weight pass across sequences; the target
      verifies all sequences' rows in one forward. Only the leading draft prefix
      whose softmax probability is at least 0.49 **and** at least 0.75x the same
      sequence's previous-round leading draft probability enters verification
      (`argmax_rows_with_prob_f32`): the absolute floor rejects low-confidence
      drafts and the relative-drop check catches the round where confidence
      collapses from ~0.9 to ~0.5; that dropped the one rejected verification
      row on the measured run (verified rows 16 -> 14 per run, all 7/7 verified
      drafted tokens accepted). Drafting is skipped when only the final output
      token remains (a K=1 base row already predicts it and the next loop
      iteration appends it without another forward), DFlash caches use a
      `window + block_size` ring (528 rows at window 512/block 16, cutting
      device KV bytes ~2x and target-cache loss by ~41 MiB), the capture row
      bound is the per-round `max_sequences * 32` limit (96 rows here), and
      5/6-token batches use an exact NT=6 decode template instead of padded
      NT=8. Same-run reps=3 results across warm runs: plain multi
      **5.1240-5.1656 s** vs speculative multi **5.1180-5.1256 s / 4.68-4.69
      tok/s** (sequential 5.8386-5.8493 s / 4.10-4.11 tok/s, up to **1.143x
      vs sequential**), all with **tokens_match=1**. Counters per run:
      evictions **59,610 -> 43,736 (-26.6%)**, host loads **52,378 -> 36,504
      (-30.3%)**, H2D **215,999,488 -> 150,635,520 B (-30.3%)**, D2H
      30,466,048 -> 30,494,720 B (+0.1%), host pages 7,438 -> 7,445, pinned
      host unchanged at 31,457,280 B, device `kv_bytes=5,378,048 B`, drafter
      estimate **686 MiB**, target cache budget 10,513 MiB vs 11,200 MiB plain.
      The 48 MiB zero-eviction pool (12288 pages, reps=3) is also faster:
      speculative **4.8359 s** vs plain **4.8660 s** (sequential 5.8572 s,
      tokens_match=1), zero evictions both, H2D 1,622,016 -> 1,277,952 B. At
      3x16 tokens (pool 1024, reps=2): speculative **6.6849 s / 7.18 tok/s** vs
      plain **6.7245 s / 7.14 tok/s** (present-step sequential 7.5735 s / 6.34
      tok/s), evictions 124,442 -> 92,810 (-25.4%), H2D 478,012,416 ->
      347,808,768 B (-27.2%), tokens_match=1. DFlash remains opt-in (explicit
      `dflash_model_path`) and default multi-sequence decoding is unchanged;
      lookup drafting uses the same batched verification loop without a drafter
      and produces plain-decode counters when no n-gram match is available.
    - Laguna prefill uses 32-token aligned tile-block batching (up to the row
      budget in 32-row groups from active prompts). Route scratch was raised from
      1024 to 4096 routes, lifting the prefill row budget from 102 to 128 at
      top_k=10 (enables four 32-row tile groups in one pass). Decode tails
      (rem <= 24) are split on 8-row boundaries matching single-sequence lane=K
      chunking (e.g. 18 -> 8+8+2, 20 -> 8+8+4, 17 -> 8+8+1) and batched up to 24
      rows round-robin **only when the shared pool holds the estimated active
      prompt working set** (`pool_pages >= sum_s ceil(prompt_len_s / tpp) *
      layers`); otherwise per-sequence whole tails avoid extra context-page
      reloads under eviction. Partial tile tails (>24 rows) remain unbatched.
      Warm improvements from tail batching: 3x8 4.84 -> 4.97 tok/s, 3x16 7.59 ->
      7.79, 4x8 4.91 -> 5.02; post-copy-coalescing 3x8 is 5.07 tok/s. An earlier
      unaligned batched prefill ran 6.17 s / 7.78 tok/s on the 3x16 case but
      **failed token match** on 2/3 sequences; it was rejected in favor of the
      aligned scheme.
    - Qwen4-35B-A3B Q4_K_M (chat prompts 31-34 tokens, max_context 1024, warm
      reps=2): batched prefill (up to 128 rows across prompts), batched decode,
      fused batched GDN prep/recurrent_norm/PLE conv kernels (host-array state
      pointers, 32-row launch chunks; bitwise max_abs=0 vs single-row calls in
      `test_gguf_formats`), plus fused per-row QSA attention/store and RoPE.
      Pool 15360 pages (60 MiB, 10 QSA layers x 512 logical pages x 3
      sequences), 3x8 tokens: multi 0.7678 s / 31.26 tok/s vs sequential
      0.9430 s / 25.45 tok/s (**1.23x**), zero evictions, 261,517,312 B total
      KV/state vs 88,997,888 B single-sequence; decode time 0.2841 s. Pool 512
      pages (2 MiB, 3x8 tokens, forced eviction, after dynamic hot retention and
      dirty-block table updates): **1810 evictions (was 2726), 1732 host reloads
      (was 2648), H2D 7,291,904 B (was 12,300,288, -40.7%), D2H 2,220,032 B
      (was 2,568,192), 523 host pages (was 581)**, 4 MB pinned host backing,
      200,699,904 B total KV/state, token-exact. (Timing in the latest run was
      0.8942 s vs sequential 1.2332 s; earlier pre-retention pair was 0.8026 s
      vs 0.9428 s; traffic counters are deterministic.) Scaling: 4 sequences x 8 tokens (pool 20480 pages = 80 MiB,
      zero evictions): two warm runs gave multi 0.9363 s / 34.18 tok/s (1.38x)
      and 0.9709 s / 32.96 tok/s (1.33x) vs sequential ~1.292 s / 24.76 tok/s;
      32/32 tokens match. 3 sequences x 16 tokens: multi 1.0951 s / 43.83 tok/s
      vs sequential 1.5998 s / 30.00 tok/s (**1.46x**), all 48/48 token IDs
      match; decode time 0.6075 s.
    - Qwen4 lossless lazy state-slot allocation (default): per-sequence GDN/PLE
      state slots are allocated on first active use instead of at init for all
      `EngineOptions::max_sequences`; multi-sequence mode also skips the unused
      single-sequence PLE snapshot, MTP verify/history and snapshot workspaces.
      Measured with `max_sequences=8`, 3 active prompts, pool 12288 pages and
      3x8 tokens: `kv_bytes=249,139,200 B` (pool + 8-sequence page tables +
      exactly 3 active state slots), avoiding 5 unused slots x 66,158,592 B =
      330,792,960 B versus eager max-slots allocation; output tokens match the
      sequential reference (`tokens_match=1`), 0.7694 s / 31.19 tok/s vs
      sequential 0.9418 s / 25.48 tok/s (**1.22x**).
    - Qwen4 opt-in state offload (`EngineOptions::offload_multi_sequence_state`,
      default false; benchmark env `NINFER_RDNA2_OFFLOAD_MULTI_STATE`): keeps
      per-sequence GDN conv/recurrent states in pinned host backing
      (`q4_host_state_bytes=197591040` for 3 sequences) and streams one layer
      at a time through double-buffered per-sequence device scratch, preserving
      exact FP32 state bits. A dedicated copy stream pipelines next-layer H2D
      before current-layer D2H with event dependencies so state transfers
      overlap compute. Device `kv_bytes` drops **261,517,312 -> 77,099,008 B**
      (3.39x smaller, still below the 88,997,888 B single-sequence KV/state),
      while external H2D/D2H state traffic is 1,580,728,320 B each way for the
      8-token run and 3,161,456,640 B each way for the 16-token run. Tokens are
      exact (`tokens_match=1`): 3x8 offload 0.8248 s / 29.10 tok/s vs normal
      multi 0.7678 s / 31.26 tok/s and sequential 0.9446 s / 25.41 tok/s
      (**1.145x vs sequential**); 3x16 offload 1.1965 s / 40.12 tok/s vs normal
      multi 1.0951 s / 43.83 tok/s and sequential 1.5929 s / 30.13 tok/s
      (**1.33x vs sequential**). Pipelining improved offload from 0.9573 s /
      25.07 tok/s (3x8) and 1.4654 s / 32.75 tok/s (3x16); it remains an opt-in
      memory-for-bandwidth tradeoff (~7-9% slower than normal multi-seq), not a
      default speed win.
      The per-sequence `decode_seconds`/`prefill_seconds` reported by the
      benchmark include shared batch-step latency (not summed CPU work), so
      aggregate tok/s comes from measured wall time.
      **Unfavorable findings:** Qwen4 default multi-sequence device memory for
      all active sequences is still larger than one contiguous sequence (about
      2.3-3.9x) because the 60 MiB FP32 GDN recurrent state plus conv/PLE state
      must exist per active sequence; lazy allocation removes only unused
      capacity slots and unused multi-mode workspaces. The opt-in pipelined
      offload reduces device KV/state 3.39x but still costs ~7-9% throughput
      versus normal multi-seq (1.58-3.16 GB H2D and D2H state copies per run).
      Laguna's 4 MiB path reduced H2D traffic to 216.0 MB / D2H 30.5 MB and
      59,610 evictions via dynamic hot-layer retention and page-table traffic
      fixes (same-run 1.12x, earlier stable ~1.05x), and opt-in multi-sequence
      DFlash speculation cuts that to 150.6 MB H2D / 43,736 evictions (-30.3% /
      -26.6%), matching or slightly beating plain multi in the measured 3x8
      runs (5.118 s vs 5.124-5.144 s) and 3x16 runs (6.685 s vs 6.725 s) while
      remaining much slower than the 48 MiB pool (4.836 s; DFlash also edges
      plain multi there, 4.836 vs 4.866 s). DFlash still pays a ~57 ms draft
      pass and a 686 MiB drafter VRAM estimate that reduces target expert slots
      from 3,164 to 2,868, so it remains opt-in. Partial tile tails (>24 rows)
      remain unbatched, and fused row kernels still launch in bounded chunks
      (32 rows for paged attention/store and GDN/PLE, 64 rows for RoPE).

### Expanded A8 quality closure

Using the same 5-line prompt file (45 scored positions for Qwen4/dense, 44 for
Laguna), FP32 vs A8:

| Model / mode | top1 | KL mean (nats) | KL bits | NLL delta (A8-FP32) |
|---|---:|---:|---:|---:|
| Qwen4 `DOT4=1` (dense Q8 A8) | 43/45 (95.6%) | 0.00952 | 0.01374 | -0.02038 |
| Dense Qwen3.5 PTQ1 `linear_policy=AllowA8` | 45/45 (100%) | 0.000218 | 0.000314 | +0.00199 |
| Laguna IQ2_XXS `DOT4=1` | 26/44 (59.1%) | 1.7938 | 2.588 | +0.3607 |
| Laguna `DOT4=1` + `NO_MOE_I8=1` (dense A8 only) | 28/44 (63.6%) | 1.6882 | 2.436 | -0.0194 |

The Laguna result is a **severe unfavorable finding**: on raw-text scoring its
A8 dense path shifts logits by mean 1.11 (max 24.0) and disagrees with FP32 on
36% of greedy top-1 tokens; disabling MoE A8 does not remove it
(`NO_MOE_I8` dense-only run above; fused T=1 Q8 disabled gives identical
numbers). `DOT4` therefore stays off by default everywhere.

### Template-aware Laguna closure and the two-term A8 fix

Raw-text prompting misfits Laguna's chat template. Re-running `bench_quality`
with `NINFER_RDNA2_QUALITY_CHAT=1` (5 rendered chat prompts, 251 scored rows,
100,352 vocab) gives:

| Laguna chat-template condition | top1 | KL mean | KL bits | PPL ratio (A8/FP32) |
|---|---:|---:|---:|---:|
| `DOT4=1` single-term A8 | 94.4% | 0.1446 | 0.2086 | 1.0708 |
| `DOT4=1` + `NO_MOE_I8=1` (dense A8 only) | 87.3% | 0.1396 | 0.2015 | 1.0472 |
| `DOT4=1` + `NO_DENSE_A8=1` (MoE A8 only) | 87.6% | 0.1027 | 0.1482 | 0.8876 |
| `DOT4=1` + two-term A8 (default for Laguna) | **98.4%** | **0.0362** | **0.0522** | **1.0027** |

The fix is a **two-term int8 activation decomposition**: `x ~= s0*q0 + s1*q1`
where `q1` encodes the residual of the first rounding (near-int16 activation
precision, weight read once). `quantize_x_i8_x2_f32` produces both planes and
`matmul_q8_0_i8_x2_f32` plus `grouped_moe_gate_up_silu_i8_x2_f32` /
`grouped_moe_down_i8_x2_f32` consume them; dense and grouped kernels were
extended with a compile-time `X2` path. `laguna` enables this automatically
when `DOT4=1` (`NINFER_RDNA2_NO_A8_X2=1` restores single-term A8;
`NINFER_RDNA2_A8_X2=1` enables it for other models).

- Quality: PPL 319.15 (FP32) -> 320.02 (two-term), PPL ratio 1.0027 vs 1.0708
  single-term; KL mean 0.0362 vs 0.1446; top1 247/251 (98.4%) vs 237/251.
- Speed cost (Laguna IQ2_XXS + DFlash n=3, cat prompt, `DOT4=1`, warm run 2):
  prefill 0.810 s / 61.7 tok/s and decode 0.756 s / 31.7 tok/s, versus
  single-term 0.683 s / 73.3 and 0.650 s / 36.9 (~15% slower). Output ids are
  identical to the single-term run, and the unit test checks every supported
  grouped MoE type (`grouped_moe_i8_x2 ... PASS`).

### Template-aware Qwen4 and dense closure

The same 5-prompt chat-template file (`NINFER_RDNA2_QUALITY_CHAT=1`) gives
160 scored positions for Qwen4 (`vocab 248077`) and 105 for dense Qwen3.5
PTQ1:

| Model / mode | top1 | KL mean (nats) | KL bits | PPL ratio |
|---|---:|---:|---:|---:|
| Qwen4 `DOT4=1` dense A8 | 85.6% (137/160) | 0.12758 | 0.18406 | 1.11036 |
| Qwen4 `DOT4=1` + `A8_X2=1` | 95.6% (153/160) | 0.01023 | 0.01476 | 1.03657 |
| Dense Qwen3.5 PTQ1 `linear_policy=AllowA8` | 100% (105/105) | 0.000206 | 0.000298 | 1.00268 |
| Dense Qwen3.5 PTQ1 + `KV_ROT4=1` (rot4) | 94.3% (99/105) | 0.003725 | 0.005374 | 1.00166 |

The Qwen4 chat-template A8 regression is much larger than the short raw-prompt
closure suggested (raw 45 rows: top1 95.6%, KL 0.00952, PPL ratio 1.001), and
two-term dense A8 cuts it sharply but still diverges from the FP32 baseline
token 6 on the cat prompt and costs ~16-17% throughput (warm run 2 prefill
185.9 vs 225.2 tok/s, decode 45.5 vs 53.9-55.2 tok/s). Dense Qwen3.5 PTQ1 A8
remains near-lossless on chat templates. `DOT4` and `A8_X2` stay opt-in.

## 4. ROT4/ROT8, NVFP4, FlagRot (MSE/query-weighted), SAW-INT4, TurboQuant QJL and KVLinC KV caches (opt-in)

`NINFER_RDNA2_KV_ROT_MODE=rot2|rot4|rot8|k4v8|k8v4|nvfp4|flagrot|flagrot-qw|saw-int4|nvfp4-qjl|kvlinc|kvlinc-qjl`
selects a rotated quantized KV cache for the Qwen4 QSA+MTP caches, Laguna main +
DFlash draft caches, Qwen3-MoE caches, and the dense Qwen3.5 PTQ1 engine's
attention layers (`qjl` aliases `nvfp4-qjl`, `flagrotqw` aliases `flagrot-qw`,
`kvlincqjl` aliases `kvlinc-qjl`). `NINFER_RDNA2_KV_ROT4=1` remains a legacy
alias for `rot4`; Qwen4 paged paths use the packed paged ROT layout when a ROT
2/4/8-bit/hybrid mode is also set and BF16 otherwise, paged INT8 is rejected,
and flat order is int8 > rot > BF16. The startup report prints `kv_rot_mode`,
`kv_rot_kbits`, `kv_rot_vbits`
(`kv_rot4=1` only for pure 4/4; internal bit codes 16/32/96/48/64/128/129 denote
NVFP4/FlagRot-MSE/FlagRot-query-weighted/SAW-INT4/QJL/KVLinC/KVLinC-QJL;
`kv_nvfp4`, `kv_flagrot`, `kv_flagrot_qw`, `kv_saw_int4`, `kv_qjl`,
`kv_kvlinc` and `kv_kvlinc_qjl` flags mirror the active pair).

- **Transform**: each `(token, kv_head)` K and V head vector is rotated with a
  normalized Sylvester FWHT (`head_dim = 32*R`, 32..512, R=1..16), then each
  32-element block is quantized symmetrically. `bits=4` stores `[-7, 7]`
  nibbles with one BF16 scale (`amax/7`, 18 bytes/block); `bits=8` stores
  `[-127, 127]` int8 with one FP32 scale (`amax/127`, 36 bytes/block). K and V
  can use different widths. Q is rotated per query head; the accumulated V
  output is inverse-rotated once after the warp merge.
- **Layout**: per buffer `data = align4(rows * kv_heads * head_dim * bits/8)`
  plus `scales = rows * kv_heads * (head_dim/32) * (bits==4 ? 2 : 4)` bytes,
  where `rows = cache_rows > 0 ? cache_rows : max_context`. Relative to BF16
  K+V: `rot4` 28.1%, `k4v8`/`k8v4` 42.2%, `rot8` 56.3% of bytes.
- **Why hybrid protects V**: the attention unit tests show that 4-bit V is the
  dominant error source. With random head_dim 256 inputs (`mag ~1.6-1.7`),
  4/8 (K4, V8) max_abs is 0.0268, 8/8 is 0.0085, while 8/4 (K8, V4) is 0.176,
  essentially the same as 4/4 (0.1489-0.162). Incremental Qwen4-geometry
  (16 Q / 2 KV heads, T=1 stores) gives 0.0348 for ROT4 and 0.0022 for ROT8.
  `k4v8` therefore protects the sensitive V side with 8-bit while leaving K in
  ROT4. Dense 256-dim kernels agree (4/8 0.0352, 8/8 0.0088, 8/4 0.1406).
- **Other unit checks**: `test_kv_rot4_attention` verifies ring-buffer wrap
  matches the flat cache bit-for-bit for ROT4 and exercises head_dim 128/256
  plus all mixed modes; `test_dense_kv_rot4` verifies the dense engine's
  dedicated kernels across all symmetric/mixed/NVFP4/FlagRot/SAW/QJL
  combinations. `test_qsa_sparse_quantized` verifies sparse-QSA attention for
  every flat codec (`rot2`/`rot4`/`k4v8`/`k8v4`/`rot8`, `nvfp4`, `flagrot`,
  `flagrot-qw`, `qjl`, `saw`, `kvlinc`, `kvlinc-qjl`, plus `int8`): full
  selection and contiguous suffix match dense quantized attention with
  `max_abs=0`, partial selection matches the BF16 sparse oracle at quantization
  tolerance, and completed-group KVLinC q128/q129 (+ suffix) match dense with
  `max_abs=0`.
- **Upstream NVFP4 (`nvfp4`) and FlagRot (`flagrot`)**: same 144 B per 256-dim
  head footprint (28.1% of BF16 K+V). After the normalized H_D rotation, each
  16-value group uses E2M1 codes with one UE4M3 scale:
  `scale = E4M3FN_RNE_SATFINITE(clamp(amax/6, 2^-9, 448))`, zero group -> scale
  and codes 0, codes = `E2M1_RNE_SATFINITE(x / decoded_scale)`; code nibbles are
  low = even feature, scales sit after aligned data. `test_kv_nvfp4_codec`
  checks the device bytes against a host transcription of the upstream
  reference (ties, saturation, zero groups, subnormal scales):
  `nvfp4 codec matches upstream byte-exact reference PASS`.
  - `flagrot` applies to K only; V stays fixed H_D NVFP4. For each 32-piece
    the writer compares identity vs normalized H32 (and the whole-head H_D
    candidate) using unweighted block reconstruction MSE, storing piece flags
    in bit 7 of scale byte `2*r` or the whole-head flag in bit 7 of scale byte
    `2*R-1`.
  - `flagrot-qw` (bit code 96/16) uses the same layout, codec and flag bits with
    query-moment selection instead of unweighted MSE: for every candidate
    transform `T` (identity or H32 per piece, H_D whole-head) the writer
    minimizes `e_T^T M e_T = sum_g ((T q_g) . (T k - Q(T k)))^2` over the
    `G = q_heads/kv_heads` same-token GQA query vectors `q_g` of that KV head.
    The query vector is passed to the store kernel (`q`/`q_heads`), which reads
    only the group's queries (no extra state or KV bytes); Qwen4 QSA/MTP draft,
    Laguna main/DFlash draft, Qwen3-MoE and dense Qwen3.5 pass their current
    queries. MTP history append and DFlash injection have no query at store
    time and fall back to `flagrot` MSE selection.
  - Attention unit checks (random 16 Q / 2 KV heads, D=256): fixed `nvfp4`
    max_abs 0.1797, `flagrot` 0.1504 (`mag ~1.6-1.8`), `flagrot-qw` 0.175
    (`mag 1.75`); dense engine kernels `nvfp4` 0.1562, `flagrot` 0.1562,
    `flagrot-qw` 0.1562. A host oracle decodes the stored codes/scales/flags and
    evaluates the same query-moment objective for both buffers:
    `flagrot-qw selection oracle flag_diff=64 obj_mse=110.7 obj_qw=80.11 PASS`
    (28% lower objective, V bytes identical, K buffer sizes identical).
- **SAW-INT4 (`saw-int4`)**: block-diagonal Hadamard rotation over 128-value
  blocks (`H128` normalised by `1/sqrt(128)`, head_dim 128/256/512) plus
  token-wise per-(token, kv_head) asymmetric unsigned 4-bit quantization with
  one FP32 scale and zero per head (`q = round((x-min)*15/span)`, clamp 0..15,
  `x ~= q*(span/15)+min`; span 0 stores scale 0 and zero=min). Layout: 128
  code bytes + 8-byte scale/zero tail per 256-dim head (136 B vs 144 B for
  ROT4; 72 B for 128-dim heads), K and V both rotated. Q rotates on load and
  the accumulated V output is inverse block-rotated once after merge. Unit
  checks: `kv saw-int4 attention max_abs=0.1956 mag=1.609 PASS`,
  dense kernel `48/48 attention max_abs=0.2144 PASS`, and an independent
  decode oracle against a double-precision H128 reference:
  `saw-int4 decode oracle max_err=0.1514 mag=2.302 PASS`.
- **TurboQuant QJL K residual (`nvfp4-qjl`)**: K uses the upstream NVFP4
  data/scales as its MSE base, then stores an unbiased 1-bit residual sketch.
  Residual `r = k_rot - dequant(nvfp4(k_rot))` is multiplied by the
  orthonormal sign-Hadamard `S = H_D * diag(sign_hash(d, kv_head))`; each
  `(token, kv_head)` stores `sign(S r)` as R uint32 lane masks plus one FP32
  `||r||`. Queries compute `q_rot = H_D q` once per head and
  `q_sq = H_D (sign_hash * q_rot)`, then score each key as
  `<q_rot, k_mse> + sqrt(pi/(2D)) * ||r|| * <q_sq, sign(S r)>`; V stays fixed
  H_D NVFP4. Layout per 256-dim K head is NVFP4 128 B data + 16 B scales +
  32 B sign masks + 4 B norm = 180 B (V stays 144 B); 128-dim K heads cost
  90 B. Generic and dense kernels exist for bits 64/16 K/V. Unit checks:
  `kv nvfp4-qjl attention max_abs=0.1831 mag=1.492 PASS`, dense kernel
  `dense kv_rot 64/16 attention max_abs=0.1562 mag=1.523 PASS`, and an
  independent host decode of the stored codes/scales/masks/norm against
  random queries: `qjl estimator unbiased mean_err=-0.003263 rms_true=3.825
  mean_abs base=0.2961 qjl=0.2281 PASS` (23% lower dot-product MAE than the
  NVFP4 base, mean error within 0.1% of true dot RMS).
- **KVLinC (`kvlinc`, bits 128/128)**: 2-bit cache with the KVLinC quantization
  configuration and residual group. K raw keys are quantized channel-wise
  (per `(channel, group of 128 tokens)`, asymmetric unsigned 2-bit with FP16
  scale/zero); V is rotated by normalized H_D then quantized token-wise (per
  `(token, kv_head, group of 128 channels)`, 2-bit asymmetric FP16 scale/zero).
  Codes are packed 16 per uint32 word (`word = 2*r + (lane>=16)`, 2 bits per
  lane coordinate). The current incomplete 128-token group lives in an FP16
  residual tail (K plain, V rotated) and is converted to packed quantized K/V
  by finalize kernels when the group completes; the boundary group is
  finalized at store time before that step's attention. Layout per buffer:
  `data = rows*kv_heads*D/4`, scales at align4(data) (K `ng*kv_heads*D*4`,
  V `rows*kv_heads*(D/128)*4`), tail at `align4(scales_off + max(scale bytes))`
  = `128*kv_heads*D*2` bytes. Requires a flat cache (Laguna SWA ring buffering
  is disabled for `kvlinc`, so its flat max_context cache is allocated and the
  sliding window still bounds attention). The paper's trained additive
  linear-correction adapters (`phi_q`/`phi_k` softmax feature maps with `W1/W2`
  and recurrent `S`/`P` states) are not included: there is no calibration or
  adapter-weight training pipeline for these local artifacts, so this mode
  measures the KVLinC quantization scheme + residual tail only. **KVLinC-QJL
  (`kvlinc-qjl`, bits 129/128)** adds a training-free residual correction on K
  as the next-best equivalent: at group finalize the residual
  `e = K_fp16 - Kq` is sketched with orthonormal sign-Hadamard
  `S = H_D diag(sign_hash(d, kv_head))` as `R` uint32 lane masks plus FP32
  `||e||` per `(token, kv_head)` (36 extra bytes per 256-dim K token-head),
  stored after the KVLinC K layout; the K buffer is larger than V (129 vs 128).
  Attention adds `sqrt(pi/(2D)) * ||e|| * <S q, sign(S e)>` to quantized K
  scores; tail tokens stay exact FP16. Unit/oracle checks:
  `kv kvlinc attention max_abs=0.9075 mag=1.727 PASS` (random 2-bit geometry),
  `kv kvlinc oracle k_err_ratio=0.5001 v_err_ratio=0.5001 layout=167936
  token0_diff=0 token1_diff=1.19e-07 PASS` (independent decode of stored
  codes/scales against the quantizer bounds, FP16 residual tail bit-exact, and
  host attention for tokens 0/1 matching within 1.2e-7),
  `kv kvlinc-qjl attention max_abs=0.9258 mag=1.527 PASS`,
  `kv kvlinc-qjl oracle norm_rel=3.647e-08 sign_rate=0 token1=1.442e-07
  layout=186368 PASS` (stored QJL norm/masks match the host residual exactly
  and host QJL-corrected token-1 attention matches within 1.5e-7), dense
  `dense kvlinc attention max_abs=0.8701 mag=1.461 layout=167936
  token0_diff=0.00391 PASS`, dense `dense kvlinc-qjl attention
  max_abs=0.8701 mag=1.461 layout=186368 PASS`, and dense tail-only
  `dense kv_rot 128/128 attention max_abs=0.003906 mag=1.523 PASS` (plus
  `129/128`).

### Memory and speed (warm run 2)

| Model / mode | KV bytes | prefill tok/s | decode tok/s | Greedy output |
|---|---:|---:|---:|---|
| Qwen4 `DOT4=1` MTP=2 BF16 | 77,463,552 | 224.7 | 55.07 | baseline ids |
| Qwen4 `rot4` | 69,126,144 | 218.6 | 50.39 | diverges token 21 |
| Qwen4 `k4v8` | 70,757,376 | 213.5 | 50.94 | diverges token 21 |
| Qwen4 `rot8` | 72,388,608 | 221.6 | 55.13 | identical 24/24 ids |
| Laguna `DOT4=1` (+x2) DFlash3 BF16 | 201,326,592 | 61.73 | 31.75 | baseline ids |
| Laguna `rot4` | 56,623,104 | 61.66 | 32.00 | identical 24/24 ids |
| Laguna `k4v8` | 84,934,656 | 61.68 | 32.07 | identical 24/24 ids |
| Laguna `rot8` | 113,246,208 | 60.86 | 34.55 | identical 24/24 ids |
| Dense PTQ1 ctx 512 BF16 | 6,291,456 | 1585.9 | 429.0 | baseline ids |
| Dense `rot4` | 1,769,472 | 1569 | 425 | identical 16/16 ids |
| Dense `k4v8` | 2,654,208 | 1566.0 | 422.8 | identical 16/16 ids |
| Dense `rot8` | 3,538,944 | 1588.6 | 424.2 | identical 16/16 ids |
| Qwen4 `nvfp4` | 69,126,144 | 219.7 | 54.49 | diverges token 19 |
| Qwen4 `flagrot` | 69,126,144 | 214.4 | 49.38 | diverges token 19 |
| Laguna `nvfp4` | 56,623,104 | 61.38 | 27.17 | differs from token 9 |
| Laguna `flagrot` | 56,623,104 | 60.46 | 22.60 | differs from token 9 |
| Dense `nvfp4` | 1,769,472 | 1572.7 | 404.7 | identical 16/16 ids |
| Dense `flagrot` | 1,769,472 | 1555.4 | 391.6 | identical 16/16 ids |
| Qwen4 `saw-int4` | 68,944,896 | 208.6 | 40.57 | diverges token 7 |
| Laguna `saw-int4` | 56,623,104 | 62.09 | 30.81 | identical 24/24 ids |
| Dense `saw-int4` | 1,671,168 | 1583.2 | 424.6 | diverges token 10 |
| Qwen4 `nvfp4-qjl` | 69,533,952 | 222.2 | 54.30 | identical 24/24 BF16 ids |
| Laguna `nvfp4-qjl` | 64,487,424 | 61.4-62.2 | 27.59-27.65 | matches NVFP4 ids, differs BF16 token 9 |
| Dense `nvfp4-qjl` | 1,990,656 | 1569.6 | 397.4 | diverges BF16 token 10 |
| Qwen4 `flagrot-qw` | 69,126,144 | 217.8-218.5 | 49.23-49.36 | matches NVFP4 ids, diverges BF16 token 19 |
| Laguna `flagrot-qw` | 56,623,104 | 60.3-61.6 | 33.15-33.21 | identical 24/24 BF16 ids |
| Dense `flagrot-qw` | 1,769,472 | 1540.0-1543.1 | 383.8-385.1 | identical 16/16 BF16 ids |
| Qwen4 `kvlinc` | 70,381,568 | 223.22 | 55.29 | identical 24/24 BF16 ids (cat <128 is tail) |
| Laguna `kvlinc` | 53,477,376 | 61.84 | 35.69 | identical 24/24 BF16 ids; DFlash 18/68/44 |
| Dense `kvlinc` | 2,457,600 | 1587.6 | 426.4 | identical 16/16 BF16 ids (cat <128 is tail) |
| Qwen4 `kvlinc-qjl` | 70,789,376 | 196.5 | 54.37 | cat <128 is tail; prefill outlier vs 190 long; KV +0.41 MB sketch |
| Laguna `kvlinc-qjl` | 61,341,696 | 61.83 | 35.58 | cat <128 is tail; KV +7.86 MB sketch |
| Dense `kvlinc-qjl` | 2,678,784 | 1589.1 | 425.2 | cat <128 is tail; KV +0.22 MB sketch |

Long-prompt speed (first long chat prompt, ~200-223 tokens; a completed
128-token quantized group plus FP16 tail is active; paired warm run 2):

| Model / mode | prefill tok/s | decode tok/s |
|---|---:|---:|
| Qwen4 BF16 (210 tokens) | 190.8-190.7 | 44.92-44.97 |
| Qwen4 `kvlinc` | 189.3-190.0 | 45.73-45.86 |
| Qwen4 `kvlinc-qjl` | 189.9-190.1 | 45.47-45.59 |
| Laguna BF16 (223 tokens) | 61.6-62.4 | 23.30-25.25 |
| Laguna `kvlinc` | 61.7-62.9 | 20.50-21.39 |
| Laguna `kvlinc-qjl` | 62.8-63.0 | 22.68-23.06 |
| Dense BF16 (199 tokens) | 1782-1783 | 404.7-405.9 |
| Dense `kvlinc` | 1757.6-1766.0 | 399.1-402.6 |
| Dense `kvlinc-qjl` | 1750.3-1751.6 | 397.9-399.5 |

The cat-prompt `kvlinc` rows keep all tokens in the FP16 residual tail and
match BF16 outputs exactly; Qwen4's `kv_bytes` figure includes its GDN state
(~65.9 MB), so its KV-only footprint is 11.60 MB -> 4.52 MB (-61%) while
reported total falls 9.1%; Laguna is KV-only (201.3 MB -> 53.5 MB, -73%);
dense has 6 attention layers (6.29 MB -> 2.46 MB, -61%). At 512 context the
128-token FP16 tail makes `kvlinc` larger than 4-bit `flagrot` on Qwen4
(3.26 -> 4.52 MB KV-only) and dense (1.77 -> 2.46 MB), while Laguna is smaller
than `flagrot` (56.6 -> 53.5 MB). The Laguna cat decode gain (31.77 -> 35.69)
comes from DFlash draft acceptance changing with the FP16-tail cache (18 vs 20
verify batches, 68 vs 76 verified, 44 accepted), not from a pure attention
speedup; the long-prompt Laguna decode is 7-13% slower than BF16.

The Laguna `rot8` decode figure came with a lower DFlash verify-batch count
(18 vs 20) because the draft block's own ROT8 cache changed acceptance, so it
is not a pure attention-kernel speedup; prefill and the other rows are within
host run-to-run variance.

### Long-context KVLinC quality (5 chat prompts ~180-235 tokens; last 32 rows each)

Because `kvlinc` keeps the current <128-token group in FP16, short prompts do
not exercise the 2-bit quantizer (dense short-prompt closure: 105 rows, top1
100% (105/105), KL 0.00010349, NLL +0.00175, PPL ratio 1.00175, only FP16-tail
rounding). These longer prompts score positions after a completed 128-token
group:

| Model / mode | Rows | top1 | KL mean (nats) | NLL delta | PPL ratio |
|---|---:|---:|---:|---:|---:|
| Qwen4 BF16 KV baseline | 160 | 100% | 0 | 0 | 1.0000 |
| Qwen4 `kvlinc` | 160 | 82.5% (132) | 0.35374 | -0.1792 | 0.8359 |
| Qwen4 `kvlinc-qjl` | 160 | 81.9% (131) | 0.38618 | -0.2486 | 0.7799 |
| Laguna BF16 KV baseline | 160 | 100% | 0 | 0 | 1.0000 |
| Laguna `kvlinc` | 160 | 80.0% (128) | 0.35380 | +0.1578 | 1.1709 |
| Laguna `kvlinc-qjl` | 160 | 83.75% (134) | 0.28212 | +0.0330 | 1.0336 |
| Dense BF16 KV baseline | 160 | 100% | 0 | 0 | 1.0000 |
| Dense `kvlinc` | 160 | 91.25% (146) | 0.019321 | +0.02829 | 1.02870 |
| Dense `kvlinc-qjl` | 160 | 92.50% (148) | 0.014626 | +0.01335 | 1.01344 |

### Chat-template quality (FP32 weights, 5 prompts)

| Model / KV mode | Rows | top1 | KL mean (nats) | NLL delta | PPL ratio |
|---|---:|---:|---:|---:|---:|
| Qwen4 `rot4` | 160 | 86.9% (139) | 0.15997 | +0.0916 | 1.0959 |
| Qwen4 `k4v8` | 160 | 90.6% (145) | 0.05496 | +0.0259 | 1.0263 |
| Qwen4 `rot8` | 160 | 90.6% (145) | 0.06906 | +0.0529 | 1.0544 |
| Qwen4 int8 per-head (reference) | 160 | 86.3% (138) | 0.06482 | +0.1072 | 1.1131 |
| Laguna `rot4` | 251 | 80.9% (203) | 0.25634 | +0.1359 | 1.1456 |
| Laguna `k4v8` | 251 | 89.6% (225) | 0.16390 | -0.0471 | 0.9540 |
| Laguna `rot8` | 251 | 90.0% (226) | 0.12177 | -0.0309 | 0.9696 |
| Dense `rot4` | 105 | 94.3% (99) | 0.003725 | +0.00166 | 1.00166 |
| Dense `k4v8` | 105 | 100% (105) | 0.000717 | +0.00323 | 1.00324 |
| Dense `rot8` | 105 | 100% (105) | 0.000104 | -0.00126 | 0.99874 |
| Qwen4 `nvfp4` | 160 | 88.1% (141) | 0.10507 | -0.1020 | 0.9031 |
| Qwen4 `flagrot` | 160 | 84.4% (135) | 0.10053 | +0.0155 | 1.0156 |
| Laguna `nvfp4` | 251 | 83.7% (210) | 0.22194 | +0.0069 | 1.0069 |
| Laguna `flagrot` | 251 | 89.6% (225) | 0.26962 | +0.0776 | 1.0807 |
| Dense `nvfp4` | 105 | 98.1% (103) | 0.00276 | +0.00125 | 1.00125 |
| Dense `flagrot` | 105 | 99.0% (104) | 0.00271 | +0.00410 | 1.00411 |
| Qwen4 `saw-int4` | 160 | 81.3% (130) | 0.11311 | +0.1020 | 1.1073 |
| Laguna `saw-int4` | 251 | 90.0% (226) | 0.23333 | +0.0812 | 1.0846 |
| Dense `saw-int4` | 105 | 94.3% (99) | 0.003629 | +0.00707 | 1.00710 |
| Qwen4 `nvfp4-qjl` | 160 | 83.8% (134) | 0.10593 | +0.0246 | 1.0249 |
| Laguna `nvfp4-qjl` | 251 | 84.9% (213) | 0.21742 | +0.0279 | 1.0283 |
| Dense `nvfp4-qjl` | 105 | 97.1% (102) | 0.002981 | +0.00075 | 1.00075 |
| Qwen4 `flagrot-qw` | 160 | 91.9% (147) | 0.08348 | +0.0358 | 1.0365 |
| Laguna `flagrot-qw` | 251 | 84.5% (212) | 0.23267 | -0.0381 | 0.9626 |
| Dense `flagrot-qw` | 105 | 99.0% (104) | 0.002541 | +0.0123 | 1.0124 |

- On Qwen4 chat prompts, `k4v8` cuts ROT4 KL by 66% and PPL regression from
  +9.6% to +2.6% while using 42% of BF16 KV bytes; `rot8` has slightly higher
  KL but restores the 24-token greedy output to the BF16 baseline at parity
  decode speed (55.13 vs 55.07 tok/s). The per-head int8 KV reference shows
  Qwen4 chat quality is inherently sensitive to any KV quantization (KL 0.065,
  PPL +11.3%) rather than a defect in one codec.
- On Laguna, `k4v8`/`rot8` raise top1 from 80.9% to 89.6-90.0% and cut KL from
  0.256 to 0.122-0.164; on 105 dense chat rows `rot8` reaches KL 0.000104 and
  100% top1, with `k4v8` at 100% top1 and KL 0.000717.
- Upstream `nvfp4`/`flagrot` are byte-exact on the codec and keep the same
  memory footprint as `rot4`, but they are **not** quality winners on these
  models: Qwen4 chat KL 0.105/0.101 vs 0.055 for `k4v8`; Laguna chat KL
  0.222/0.270 vs 0.122 for `rot8`; dense chat KL 0.0028/0.0027 vs 0.0001 for
  `rot8`. FlagRot's unweighted selection lowered Qwen4 KL by 4% over fixed
  NVFP4 but raised Laguna KL and top1 was mixed; it also costs more speed
  (Qwen4 decode 49.4 vs 54.5, Laguna 22.6 vs 27.2, dense 391.6 vs 404.7).
- SAW-INT4 (`saw-int4`) is slightly smaller on 256-dim heads (136 vs 144 B)
  and avoids the NVFP4 LUT decode, with Laguna prefill parity and decode -3%,
  dense speed parity/-1%, but its chat quality is ROT4-class rather than a
  win: Qwen4 KL 0.113 and PPL +10.7% (ROT4 0.160 / +9.6%), Laguna KL 0.233
  and PPL +8.5% (ROT4 0.256 / +14.6%), dense KL 0.00363 / +0.7% (ROT4
  0.00373 / +0.2%). On Qwen4 its MTP draft trajectory changed (30 verify
  batches vs 22 baseline), contributing to its 40.6 tok/s cat decode, so that
  end-to-end number is not a pure attention-kernel comparison.
- TurboQuant QJL (`nvfp4-qjl`) is a mixed result: it costs 36 extra bytes per
  256-dim K head (Qwen4 KV 69.53 MB vs 69.13 MB NVFP4; Laguna 64.49 MB vs
  56.62 MB; dense 1.99 MB vs 1.77 MB), with speed parity on Qwen4 (222.2 /
  54.30 vs 219.7 / 54.49) and Laguna (61.4-62.2 / 27.6 vs 61.0-62.1 / 27.1-
  27.6) but a dense decode drop (397.4 vs 404.7, and 429.6 BF16). On chat
  quality the KL change is small and not a clear win: Qwen4 KL 0.1059 vs
  0.1051 NVFP4 (top1 83.8% vs 88.1%) while PPL ratio moves from 0.903 to
  1.025 (NVFP4's NLL happened to sit below the FP32 baseline on this prompt
  set); Laguna KL 0.2174 vs 0.2219, PPL ratio 1.028 vs 1.007; dense KL
  0.00298 vs 0.00276, PPL ratio 1.00075 vs 1.00125. Greedy trajectories are
  similarly mixed: Qwen4 QJL reproduces all 24 BF16 cat-prompt ids (NVFP4
  diverges at token 19), Laguna QJL matches NVFP4's 24 ids (both differ from
  BF16 at token 9), and dense QJL diverges from BF16 at token 10 (NVFP4
  matched all 16). The residual estimator itself is validated (unbiased,
  23% lower dot MAE), but a 1-bit sketch adds variance that offsets its bias
  correction for already-small NVFP4 residuals on these models.
- Query-moment FlagRot (`flagrot-qw`) has the same 144 B/head footprint as
  `flagrot`/`nvfp4` and improves chat KL over MSE `flagrot` on all three
  models: Qwen4 KL 0.10053 -> 0.08348 and top1 84.4% -> 91.9% (still above
  `k4v8` 0.055 / `rot8` 0.069); Laguna KL 0.26962 -> 0.23267 and PPL ratio
  1.0807 -> 0.9626, though top1 drops 89.6% -> 84.5% (still far from `rot8`
  KL 0.122); dense KL 0.00271 -> 0.002541 with 99.0% top1 (vs `rot8` 0.000104
  / 100%). Its chat NLL/PPL ratios are mixed (Qwen4 +3.6%, Laguna -3.7%,
  dense +1.2%) and the oracle confirms a 28% lower query-moment objective
  than MSE flags. Speed: Qwen4 prefill 217.8-218.5 vs 211.8-214.1 (noise /
  profile reuse) and decode parity 49.2-49.4 vs 49.4-49.5 with identical
  24-batch / 70-verified / 44-accepted MTP counts; dense prefill -0.8% and
  decode -1.2% (1543 / 385 vs 1552 / 390). Laguna prefill is at parity
  (60.3-61.6 vs 60.1-60.9) while decode rises 22.5-22.8 -> 33.2 because the
  query-weighted DFlash draft cache changes acceptance (18 verify batches,
  68 verified / 44 accepted vs 26 / 102 / 42), so that end-to-end gain is not
  a pure attention-kernel speedup; its greedy 24 ids match BF16 exactly while
  MSE `flagrot` diverged at token 10. Qwen4 `flagrot-qw` greedy ids match
  NVFP4 (both diverge from BF16 at token 19); dense `flagrot-qw` matches all
  16 BF16 ids.
- KVLinC (`kvlinc`) is implemented as the quantization configuration plus the
  128-token FP16 residual group, **without** the paper's trained linear-
  correction adapters. On long prompts the 2-bit cache is visibly lossy:
  Qwen4 KL 0.354 / top1 82.5% / PPL ratio 0.836, Laguna KL 0.354 / top1 80.0%
  / PPL ratio 1.171, dense KL 0.0193 / top1 91.25% / PPL ratio 1.029, far
  behind 4-bit `k4v8`/`rot8` or query-weighted FlagRot. Speed is near parity
  on Qwen4 and dense (prefill within -1.4%, decode -1.1% to +1.8%) and
  prefill-parity on Laguna, whose long-prompt decode is 7-13% slower; the
  short cat prompt stays entirely in the FP16 tail and matches BF16 ids. The
  tail also makes `kvlinc` larger than 4-bit `flagrot` at 512 context on Qwen4
  and dense despite the 2-bit codes; memory savings only grow at longer
  contexts where the fixed 128-token tail amortizes. Trained `W1/W2`/`S/P`
  adapters or a calibrated linear-correction variant remain open.
- KVLinC-QJL (`kvlinc-qjl`) is the training-free residual-correction
  equivalent: it adds the 1-bit QJL sign-Hadamard sketch of the K quantization
  error (36 B per 256-dim K token-head) to the quantized-score estimate. On the
  long prompt closure it improves Laguna strongly (KL 0.3538 -> 0.2821, top1
  80.0% -> 83.75%, PPL ratio 1.171 -> 1.034) and dense (KL 0.01932 -> 0.01463,
  top1 91.25% -> 92.50%, PPL ratio 1.029 -> 1.013), while Qwen4 is mixed/worse
  on KL (0.3537 -> 0.3862, top1 82.5% -> 81.9%) even though its NLL/PPL
  improves (delta -0.179 -> -0.249, ratio 0.836 -> 0.780); its logit mean
  error is slightly lower (0.672 -> 0.666). Memory rises by the K sketch
  (Qwen4 `kv_bytes` 70.38 -> 70.79 MB, Laguna 53.48 -> 61.34 MB, dense
  2.46 -> 2.68 MB); long-prompt speed is essentially unchanged (Qwen4 decode
  -0.5%, Laguna 22.7-23.1 vs 20.5-21.4 tok/s with slightly different DFlash
  verify counts, dense prefill -0.8%/decode -0.9%). It remains far behind 4-bit
  `k4v8`/`rot8` on absolute KL and is opt-in.
- All modes remain opt-in and off by default; BF16 K/V stays the default. For
  a quality-first lossy setting use `k4v8` (sensitive V side protected) or
  `rot8` (near-lossless on dense, parity on Qwen4/Laguna), and keep `rot4`
  when minimum KV footprint matters most.

## 5. Remaining tradeoffs and open items

- `NINFER_RDNA2_DOT4=1` is still an opt-in lossy A8 path; template-aware
  closure exists for Qwen4/Laguna/dense, but broader corpora are still needed
  before any default change. Default decoding (DOT4 unset) remains lossless
  and preserves the dense Qwen3.5 scores (`-6.73554707 -12.9865961`,
  `next_after_three=0`).
- A cold one-shot run with MTP can be slower than plain on very short outputs
  (extra draft/verify expert streams read from disk/host on first use); warm
  generation wins from the first verify batch.
- The block-40 route profile is learned from previous runs; a fresh install
  starts with no block-40 counts and fewer protected draft experts until the
  profile is saved. Cap 64 and host capacity make this bounded rather than
  thrashing.
- KV paging has two opt-in paths: the earlier lazy 4 KiB shared segment-slab
  pool (Qwen4 QSA/MTP only, speed parity) and the new MFlashKV-style
  host-backed per-page LRU pool (`KV_POOL_PAGES`/`KV_POOL_MIB`) with dirty
  eviction, pinned host backing, and one-slot copy-stream prefetch overlap
  (Qwen4 + Laguna main; DFlash stays contiguous). The evictable path is
  byte-correct and bounds device KV exactly, but the per-page table/CPU
  metadata path costs ~5-11% decode even with zero evictions and more under
  heavy eviction. A multi-sequence shared-pool scheduler with per-(sequence,
  layer) page tables, sequence release/host-slot reuse, bitwise oracle tests is
  wired into `EngineOptions::max_sequences` + `Rdna2Engine::generate_multi_tokens`
  for the Laguna and Qwen4 generic runtimes (full-model benchmarks in the
  paged-KV section) with batched multi-sequence prefill and decode enabled for
  both architectures, eviction-aware 8-row-boundary Laguna decode-tail batching,
  fused batched Qwen4 GDN/PLE state kernels, fused per-row paged attention/store
  and host-position RoPE kernels in 32/64-row launch chunks, a raised Laguna
  route-scratch prefill budget (128 rows), coalesced H2D/D2H paged-pool copies
  with combined store/attention residency, dynamic layer-aware hot-page
  retention in the shared paged pool, lazy default Qwen4 state-slot allocation,
  and opt-in double-buffered/pipelined Qwen4 state offload to pinned host
  memory; dense engines, lossless reduction of active Qwen4 sequence state,
  partial tile-tail batching, further eviction-traffic reduction on the 4 MiB
  pool, per-sequence prefetch, and LDS packed-dot fusion remain open. Rotated
  symmetric ROT4/ROT8, mixed `k4v8`/`k8v4`, upstream `nvfp4`
  (E2M1 + UE4M3 per-16), FlagRot K-only selective `{I,H32}`/H_D flags in both
  unweighted-MSE and same-token query-moment forms, SAW-INT4 block-diagonal
  H128 + token-wise asymmetric 4-bit, TurboQuant QJL 1-bit K residual sketch
  over NVFP4, KVLinC 2-bit channel-wise-K/H-rotated-token-wise-V with a
  128-token FP16 residual group, and its training-free KVLinC-QJL residual
  correction variant are implemented; KVLinC's trained softmax linear-
  correction adapters (`W1/W2`/`S`/`P` from calibration) and offline-calibrated
  query moments remain open. The opt-in per-head int8 KV primitive is slower on
  Qwen4 and also degrades Qwen4 chat quality.
- Laguna two-term A8 fixes PPL but costs ~15% throughput versus single-term;
  Qwen4 dense A8 stays lossy on chat templates (PPL +11.0%, PPL +3.7% with
  two-term) and two-term costs ~16% throughput, so it is not enabled by default.
- Engram/PLE table tiering, DeepSeek4 + DSpark, Qwen3.5-MoE/Inkling/Ornith
  targets, and the remaining speculative methods (GDN/EAGLE/DFlash2/DSpark2)
  remain open capability tracks.

## Current large-context status (late 2026-12-21)

- `max_context` cap is now 1,048,576. Automatic VRAM budgeting estimates
  context-dependent KV/indexer/score state and subtracts its growth over the
  1024-token baseline from the weight cache; at `max_context >= 131072` with
  `prefill_chunk <= 128` the general reserve is 1 GiB. Qwen3.8 at 262,144 loads
  with an automatic 4,727 MiB cache (BF16 KV 6.96 GB) and answers `4`; a
  15,027-token prompt at 65,536 runs at 185.2 tok/s prefill and answers `4`.
- Qwen4 at the declared 1,048,576 context with `NINFER_RDNA2_KV_POOL_MIB=64`
  (host-backed BF16 paged KV) loads with an automatic 9,799 MiB cache and
  answers `4`. The sparse QSA evict path now fetches only selected 4-token block
  pages + tail + written pages (no full-history ensure/prefetch); a 2,238-token
  prompt with a 16 MiB pool recorded 201,140 evictions and 194,026 host loads and
  produced output ids identical to the flat-cache baseline. Automatic host cache
  sizing reserves the full-context BF16 KV host backing (~21.5 GB at 1M);
  explicit `NINFER_RDNA2_HOST_CACHE_MIB` bypasses that guard.
- Qwen4 paged ROT KV (`KV_ROT_MODE=rot2/rot4/rot8/k4v8/k8v4` with
  `KV_POOL_MIB` or `KV_PAGED=1`): `test_qwen4_paged_rot_kv` verifies all five
  ROT pairs, slab/page tables, dense and sparse QSA against flat ROT kernels
  (`max_abs=0`, 20 checks). At declared 1,048,576 with `rot4` + 16 MiB pool:
  exit 0, auto cache 9,876 MiB, `kv_bytes=1,420,045,200`, `kv_paged_rot=1`,
  `kv_tpp=7`, answer `4`; explicit host caches 16,000/30,000/40,000 MiB all
  exit 0 and answer `4` (15,998/19,540/19,540 MiB). A 3,227-token prompt at 1M
  with the 16 MiB pool records 19,167 evictions / 18,643 host loads / 18.0 MiB
  pinned host KV and matches flat ROT4 ids `2064 5686 1040 488` (single runs:
  prefill 22.68 s vs 35.06 s flat; decode 0.1197 s vs 0.1734 s). Lazy slab ROT4
  (`KV_PAGED=1`) at 4,096 on the 557-token prompt matches flat ROT4 ids
  `2 17775 314 279` with `kv_segments_used=50`, `kv_pool_bytes=3,276,800`.
- Qwen4 sparse QSA supports flat INT8 and every flat quantized `KV_ROT_MODE`
  (ROT 2/4/8 + hybrids, NVFP4, FlagRot/FlagRot-QW, QJL, SAW-INT4, KVLinC,
  KVLinC-QJL). At 1,048,576 context all flat modes load/run (exit 0, answer
  `4`, no host KV backing):
  `rot2` cache 6,706 MiB / `kv_bytes=4,763,504,640`; `rot4`/`nvfp4`/`flagrot`/
  `flagrot-qw` 4,149 MiB / 7,447,859,200 (ROT4 = 5.625 GiB K/V + 1.408 GB QSA
  state); `qjl` 3,430 MiB / 8,202,833,920; `saw` 4,469 MiB / 7,112,314,880;
  `kvlinc` 7,026 MiB / 4,430,581,760; `kvlinc-qjl` 6,307 MiB / 5,185,556,480.
  At 4,096 context on the 557-token prompt (pruning on the last chunk), all
  eight new-mode runs exit 0: `rot2`/`flagrot`/`saw`/`kvlinc-qjl` ids
  `2 17775 314 279`, `flagrot-qw` `2 36189 19752 279` (= BF16 baseline),
  `nvfp4` `2 561 69128 13570`, `qjl` `2 561 3212 294`, `kvlinc`
  `2 357 65209 69128`; earlier ROT4 gives `# Analysis of the` and INT8 equals
  BF16 ids (`# Analyzing the`). BF16 remains the default; single sequential
  timings are not a controlled speed comparison.
- Qwen4 MTP default is 0 after the final production sweep (MTP 0/1/2/3/4 warm
  32-token: 48.3/44.1/37.0/37.4/32.2 steps tok/s; identical ids).
- Qwen35-MoE companion MTP head (`qwen35moe-mtp.gguf`) attaches as an opt-in
  drafter (`NINFER_RDNA2_MTP_TOKENS=1..7`; path from `NINFER_RDNA2_MTP_FILE` or
  auto-discovered next to a `qwen35moe` target). Qwen3.5-35B with k=1..4 emits
  bit-identical ids to MTP off on 32- and 128-token stories; 128-token decode
  runs 7.345 s off vs 4.238 s at k=2 (30.21 vs 17.43 tool tok/s; k=1 4.470 s).
  Full 262,144 context with k=1 loads with automatic 5,031 MiB cache
  (`q35m_mtp_vram_mib=1116`) and answers `4`. Ornith/Tiel companion attaches
  also match their no-MTP 8-token ids, but Tiel's own embedded Q8_0 MTP block
  is not loaded and the Qwen3.6 companion head accepts little on Tiel; default
  stays MTP off.
