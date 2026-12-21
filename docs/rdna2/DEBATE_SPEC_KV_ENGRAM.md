# DEBATE_SPEC_KV_ENGRAM — Speculative decode, KV optimization, rollback and DeepSeek-4/Engram

Adversarial internal review for the ROCmInfer RDNA2 engine (`gfx1031`, RX 6700 XT, Windows 11 WDDM,
ROCm 10.x / HIP 7.18). Read-only review: no source file was modified; this document is the only
artifact written.

**Path note.** The task names `C:\Users\rr\Desktop\RocmInfer\infer-latest` and
`...\infer-all-RDNA`. On this machine the directories are `ninfer-latest` (engine) and
`ninfer-all-RDNA` (NInfer reference docs/sources). This report is written to the existing
ninfer-latest tree at `ninfer-latest\docs\rdna2\DEBATE_SPEC_KV_ENGRAM.md`.

**Snapshot note.** Engine source was being edited concurrently while this review ran
(`ggml_ops.hip` 17:30, `ggml_quant.cuh` 17:26, `gguf_runtime.cpp` 17:17, `qwen4_ops.hip` 17:16,
2026-12-20; current time 17:31). All line references are for that snapshot. A sibling review
(`docs/rdna2/DEBATE_KERNEL_PERF.md`, 17:27) already covers kernel throughput, the 1 MiB weight
tile cache, per-layer routing syncs, chunk-size scaling and the 5 s query planner. This document
does not duplicate that work; it cross-references it where the two scopes meet.

Confidence labels:

| Label | Meaning |
|---|---|
| **M** | Measured on this card/host with raw evidence in `profiles/rdna2/` or `docs/rdna2/` (or supplied baseline) |
| **C** | Code-derived / exact arithmetic from GGUF headers and source lines |
| **E** | Estimate or hypothesis with assumptions stated; must be closed by a microbenchmark |

Local models used for the byte census (headers parsed directly; **C**):

| Role | File | Key facts |
|---|---|---|
| Qwen4 target + table | `E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf` + `-00002-of-00002.gguf` | `qwen4exp`, 41 blocks (40 main + MTP block 40), `nextn_predict_layers=1`, hidden 2048, 16 Q / 2 KV heads ×256, 256 experts top-8, Q4_K/Q5_K/Q6_K/Q8_0; MTP block 40 present; shard 2 is the PLE table (`per_layer_token_embd.weight`, 160,003,584 rows ×88 B Q5_0 = 14,080,315,392 B); shard 1 carries a duplicate table payload |
| Qwen4 second geometry (out of scope for "block 40") | `E:\Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf` | `qwen4exp`, `block_count=48`, no `nextn_predict_layers`, hidden 2560, 24 Q / 2 KV ×256, 320 experts top-10, expert width 640, 16 GDN/48 value heads, PLE head_dim 160, 320,001,536-row IQ4_NL table (90 B/row) inside the same file; rejected by current `init_qwen4` geometry check |
| DeepSeek4 target | `E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf` | `deepseek4`, 43 blocks, hidden 4096, 64 heads ×512, q_lora 1024, o_groups 8 / rank 1024, 160 experts top-6, expert FF 2048, `hash_layer_count=3`, ratios `[0,0,4,128,4,128,...,4]` (first 43: 2×0, 21×4, 20×128); down experts Q2_K (type 10) |
| DeepSeek4 MTP/DSpark companion | `E:\DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf` | `deepseek4-dspark`, 1,311,598,048 B, 32 tensors `mtp.0.*`, `stage_count=1`, `n_layers=1`, `block_size=5`, `markov_rank=256`, `noise_token_id=128799`, `target_layer_ids=[40,41,42]`; 179,135,968 B dense + 160×7,077,888 B experts; no `markov_w1/w2/conf_proj/mask_embd` tensors |
| DeepSeek-V4.1 target + table | `C:\models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001..00006-of-00006.gguf` | `deepseek41`, 40 layers, hidden 5120, 64 heads ×512, 192 experts top-6, expert FF 2304, ratios first 40 `[0,0,18×2,20×1]`, `kv_source_layers=[2,8,14,20]`, `indexer.source_layers=[2,8,14,20,24,28,32,36]`, `candidate_source_layer=20`; shard 6 = Engram table 110,595,290,400 B (768,022,850 rows ×144 B IQ4_NL) |
| Dense reference | `E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf` | `qwen35`, 24 layers (18 GDN, 6 full attention), hidden 2048, 2 KV heads ×256; default BF16 K / FP16_RNE V |

---

## 0. Executive verdict

### 0.1 Ranked top findings

| # | Finding | Evidence | Consequence / minimal fix |
|---:|---|---|---|
| 1 | **Qwen4 QSA indexer is completely absent**; `max_context > 2048` throws and `indexer.q_proj/k_proj` + norms are loaded and pinned but never called. `qwen4_forward_chunk` runs dense GQA via `ops::ggml::attention_gqa_f32` (no GQA sharing, per query-head block). | `gguf_runtime.cpp:1595-1597`, `1717-1720`, `1858-1859`, `2035-2072`; `ggml_ops.hip:680-760`, `1195`; model math in `qwen4-exp-model.md` §1.6, `tools/reference/qwen4_exp.py:255-298` | Blocks every Qwen4 use beyond 2K context **and the MTP block 40** (its own indexer + KV). Must land the block indexer (raw key tail ≤3, pooled keys every 4 tokens, top-512 blocks = ≤2051 cells, tail always selected) before MTP or long-context KV work. |
| 2 | **Qwen4 MTP block 40 is in the GGUF and ignored.** `c.layers = block_count - nextn` drops it; no tensors of `blk.40.*` are bound; no MTP pass, no MTP KV/indexer cache. | `gguf_runtime.cpp:1537-1541`, `1667-1739`; GGUF `blk.40.*` census (Appendix A); formula `qwen4-exp-model.md` §1.5–1.9, `qwen4-drafting.md`, NInfer `executor.cpp:11574-11740` (`mtp_enter/mtp_leave/mtp_pass`) | MTP block is a full QSA+MoE layer: 59,530,240 B dense + 855,638,016 B (256 Q8_0 experts ×3,342,336 B) and its own KV/indexer state. Each draft step also runs the shared 540,344,320 B output head — the dominant draft cost on RDNA2. |
| 3 | **No speculative loop exists. `lookup_draft_tokens` is declared in `engine.h` but never read**; generic `generate_tokens` is one-token-at-a-time, synchronous D2H logits → host argmax → forward; no sampling, acceptance, rollback or commit. | `include/ninfer/rdna2/engine.h:20-22`; `gguf_runtime.cpp:3808-3889`; `engine.cpp:862-940` | Context-lookup drafting is the cheapest first spec feature: header-only port of NInfer `runtime/contract/lookup_draft.h` (270 lines) + a verify/rollback loop. No new weights. |
| 4 | **State rollback hooks are missing on every stateful path.** Qwen4 GDN conv/recurrent states, PLE conv history, `q4_history`; DS41 compressor tails, window ring, history; QSA KV has no `kv_len` truncation. Kernels mutate state in place. | `gguf_runtime.cpp:1971-1980`, `2005-2009`, `2022-2028`, `2225-2231`, `3045-3078`, `3147-3163`, `3317-3326`; `qwen4_ops.hip:136-159, 173-198, 237-288`; `ds41_ops.hip:442-502, 610-668` | Use ReplaySSM records, not per-draft snapshots: Qwen4-35B-A3B snapshot 61.41 MiB + **0.828 MiB/position** records (T=6 log 4.97 MiB), 74–86× smaller than snapshotting state per draft. Needs a second GDN state buffer (60 MiB) or one checkpoint copy per round, plus PLE history (288 KiB) + 32 KiB/token N record. |
| 5 | **ROT4/nvfp4 KV does not exist**; `KvProfile::Rot4` is an unused enum. Dense `qwen35` uses BF16 K / FP16_RNE V (`qwen35_ops.hip:484-509`); Qwen4 uses BF16 K **and BF16 V** (`ggml_ops.hip:654-679`, `1180`); DS41/DS4 use fixed FP8/FP4 model-contract caches. | `include/ninfer/rdna2/types.h:12-15`; `engine.h` (no `kv_profile` field); `ggml_quant.cuh` has NVFP4 weight decode but no KV rotation/HAV/scale layout | Qwen4-35B KV 20,480 B/token BF16 (+1,280 B/token FP32 indexer keys) = 2.66 GiB at 128K → ROT4 5,760 B/token (+1,280) = 0.86 GiB, saving 1.8 GiB VRAM (~600–900 expert slots). Dense 2B 12,288 → 3,456 B/token. |
| 6 | **Fixed H256 ROT4 is a quality trap on QK-norm models.** FlagRot data: QK-norm keys are flat; whole-head rotation raises NVFP4 K KL by +215% on Qwen3-8B (Table 25/38). Selective per-32 `{I,H32}` (+ whole-head flag) cuts INT4 RTN KL 47%, and the flag fits in the free sign bit of a positive UE4M3 scale → **zero extra bytes** (16 free bits per 256-dim head; need 8 piece + 1 head = 9). | FlagRot arXiv:2611.03992 §2–3, A.2, Table 38; `qwen4-exp-model.md` §1.6.2 (q_norm/k_norm full 256); DS4/DS41 `attn_kv_a_norm` RMSNorm | ROT4 on Qwen4 must default to FlagRot selection (store flags in UE4M3/E8M0/E4M3 scale sign bits) or be explicit `rot4-fixed`; test KLD on real Qwen4 logits, not just FP64 oracle. |
| 7 | **TurboQuant QJL is a codec/accuracy layer, not free bytes.** QJL residual adds 1 bit/value + residual norm on K (32 B sign bits + 4 B γ per 256-dim vector = +36 B/vector; Qwen4 20 K vectors/token = **+720 B/token**, +90 MiB at 128K over ROT4). A distinct 3-bit TQ codec (2-bit polar + 1-bit QJL ≈3.125 b/v) gives Qwen4 4,000 B/token and dense 2B 2,400 B/token, but needs a fused decode kernel on RDNA2. | TurboQuant ICLR 2026 §1.2, Algorithm 2; vLLM PR 38662; arithmetic **C** | Keep as P2 opt-in profile after ROT4 baseline; never alias it with `nvfp4`. QJL on K only (asymmetric estimator: rotate/project q once per head/token) is the cheapest useful form; FLOPs negligible (256×256 per vector), decode packing/flag work is the cost. |
| 8 | **MFlashKV borrowings are absent and mostly P2.** KV is flat `max_context` arrays per layer (all models) with no paging, no shared pool, no eviction, no warming, single sequence only. Async weight/table I/O also absent: `MappedFile::read_at` is synchronous buffered `SetFilePointerEx+ReadFile` under a per-file mutex; `WeightCache::acquire` blocks on it, copies to 1 of 2 pinned 1 MiB bounce buffers and issues async H2D on one stream. | `mapped_file.cpp:78-144, 177-212`; `gguf_runtime.cpp:129-458`; `STREAMING_MODELS.md:154-163` (DS41 trace 90% host staging; kernel sum 0.61 s of 6.41 s) | For single-request short context paging gives ~0 gain. Borrow MFlashKV only as: 4 KiB-aligned KV extents + shared LRU VRAM pool across sequences/layers + prefill-tail page warming + submit/finish split async reads; this matters when Qwen4 128K KV (2.66 GiB BF16 / 0.86 GiB ROT4) must share 12 GB with experts, or for multi-sequence. The largest near-term streaming win is async/overlapped I/O and grouped kernels (sibling report P0.1–P0.4). |
| 9 | **DeepSeek-V4-Flash (`deepseek4`) is not implemented; Q2_K is unsupported.** Dispatch accepts only `qwen3moe`, `deepseek2`, `deepseek41`, `qwen4exp`. `gemm_type_id` and `ggml_quant.cuh` lack Q2_K (type 10), yet every routed `ffn_down_exps` of the local DS4 target is Q2_K. | `gguf_runtime.cpp:76-97`, `874-893`, `3573-3590`; `ggml_quant.cuh:40, 59-88` (no Q2_K BlockBytes / IsBlock256 / decode256 branch, verified at 17:31 snapshot) | Blocker: zero DS4 speed today. DS4 also differs from DS41 in geometry (hidden 4096, 64 indexer heads, 160 experts, 43 layers, ratio 0/4/128 vs 0/2/1), HCA/CSA overlap compressors with APE + indexer compressors, hash routing layers 0–2, and no Engram. DS4 cache ledger: 21.9 MiB @4K, 74.2 MiB @32K, 253.7 MiB @128K, 1.93 GiB @1M. |
| 10 | **DeepSeek4 hash routing needs `tid2eid` support.** Layers 0,1,2 route by `ffn_gate_tid2eid.weight` `[6,129280]` I32 (3,102,720 B per layer, 9.3 MB total); `ffn_gate_inp` F16 still computes sqrt-softplus weights normalized (clamp 6.1e-5) ×1.5, no bias. Current `copy_tensor_f32_to_device` rejects I32 and `ds41::route` always selects top-k by biased score. | GGUF listing; `deepseek4.cpp:1313-1331`; llama-graph.cpp `build_moe_ffn` 2547-2600; `ds41_ops.hip:710-756`; `gguf_runtime.cpp:919-950` | Add raw I32 table upload + a hash-route kernel (`route_hash` taking `selected[6]` from `tid2eid[token_id]`) and a non-hash sqrt-softplus route path; layers 0–2 are 3/43 of expert traffic and deterministic per token (also useful for cache planning). |
| 11 | **DS41 allocates compressed KV for every layer with ratio>0 instead of only the 4 `kv_source` layers** → ~1.20 GiB wasted at 128K, ~7–8 GiB at 1M (OOM). | `gguf_runtime.cpp:2539-2553`; NInfer reference allocates only `p.kv_source` (`executor.cpp:723-750`) | Allocate `latent_cache/key_cache/key_scale_cache` only when `w.kv_source`; non-source layers already read `kv_from` and indexer reads `w.kv_from` (≈ `executor.cpp` source map). At 128K: actual source caches = 94.37 MB latents + 22.28 MB keys + 5.41 MB rings vs current 1.09 GB + 246 MiB + 5.4 MB. |
| 12 | **Indexer selection is host-side with one full-score D2H + sync per index-source layer.** DS41 copies `T×width` FP32 scores D2H, selects on host, uploads top-k and candidate masks H2D, synchronizes twice per layer. | `gguf_runtime.cpp:3079-3145`; `ds41_select.h`; `STREAMING_MODELS.md:213-218` | At 128K decode: 8 index-source layers × (256–512 KB D2H + 2 syncs + host partial_sort over up to 131K positions). At chunk 64: up to 16 MB D2H/layer. Add device top-k/candidate kernels, async ring, and listed-block scoring past 16,384 positions. Required before DS4/Qwen4 long-context verification. |
| 13 | **Engram/PLE table reads go through mmap page faults with no engine cache or RAM mode.** `lookup_rows_dequant` copies rows from `MappedFiles::at()` pointer per row, batches into a 16 MiB row stage, H2D + `stream.synchronize()`. | `gguf_runtime.cpp:1145-1189`, `2953-3008`, `1918-1954`; `mapped_file.cpp:146-151` | DS41 table 103 GiB (48 rows/token, 6,912 B payload, ≤192 KiB cold 4K-page traffic/token), Qwen4 table 14.08 GB (16 rows/token, 1,408 B payload, ≤64 KiB cold traffic). Add bounded 4 KiB page cache (64 MiB Qwen4 / 128–256 MiB DS41) with aligned reads, optional Qwen4 full-RAM residency (14.08 GB), DS41 hot-row mode, and layer-start prefetch. `gguf.cpp:439-468` already redirects Qwen4's duplicate table to shard 2 correctly. |
| 14 | **Qwen4 output head cost dominates MTP drafting.** Each draft token needs logits through the shared `output.weight` (2048×248320 Q8_0 = 540,344,320 B), because this GGUF has no proposal head. Plus MTP block 59.5 MB dense and 26.7 MB routed experts per draft step. | GGUF `output.weight` type 8; NInfer `qwen4-drafting.md` (proposal head 131,072 rows gives 1.4–6.3% drafting gains); `qwen4-exp-model.md:68-73` | 3 drafts = 1.62 GB extra head reads (≈5.4 ms at 300 GB/s ideal, more at measured streaming rates). Cap drafts at 2 on RDNA2 until a proposal head/shortlist or head-batch reuse exists; make draft width adaptive. |
| 15 | **DS41 `init_deepseek41` still hard-requires Engram table in the model's shards** (no separate `--ngram-table` path, no `--no-ngram-table`, no hot profile) and fixes IQ4_NL 144 B rows; Qwen4 fixes Q5_0 88 B rows. | `gguf_runtime.cpp:2401-2415`, `1644-1647` | If Qwen4/DS41 table formats vary (Q8_0/IQ4_NL/BF16 tables exist in NInfer releases) the RDNA2 loader rejects the artifact. Minimal: accept table tensors with the same hash constants/geometry in IQ4_NL/Q8_0/Q5_0/BF16 and decode row-wise. |

### 0.2 Bottom line

The engine currently has **no speculative decoding, no KV compression profile, no state rollback,
and no DeepSeek-V4-Flash path**; Qwen4 runs only as a dense-attention, ≤2K-context, 40-layer model
with crude baseline ~7.4 s prefill / ~0.22 s/token (**M**, supplied; no trace yet). The cheapest
correct sequence that unlocks the requested capabilities is:

1. **S0 (1–2 days):** state/cursor plumbing (`KvStore`, `SequenceState`, truncate/commit), DS41
   source-only cache fix, Q2_K decoder, budget accounting, test harness for Qwen4/DS41/DS4 logits.
2. **S1 (2–4 days):** ngram context-lookup speculative loop + verification for all supported models
   (zero device cost, immediate copy/edit gains, forces rollback design to be right).
3. **S2 (3–5 days):** GDN/PLE/QSA/compressor rollback (ReplaySSM records + indexer
   tail/pooled rebuild); verify bitwise state equality vs plain decode for every accepted length.
4. **S3 (1–2 weeks):** Qwen4 QSA indexer + sparse attention (≤2051 cells), then MTP block 40
   load/catch-up/draft; wire MTP into the round loop; adaptive draft width (start 2).
5. **S4 (3–5 days):** ROT4 (`nvfp4`) KV codec with FlagRot zero-extra-byte selection; encode and
   decode/merge coherence; Qwen4 + dense `qwen35` first; quality gate + `--kv rot4`.
6. **S5 (1–2 weeks):** DeepSeek4 (`deepseek4`) config/loader + Q2_K + window/HCA/CSA overlap
   compressors + indexer + hash routing; then DSpark companion load/forward/verify.
7. **S6 (3–5 days):** Engram/PLE bounded 4 KiB page cache + RAM/hot modes + prefetch; async
   overlapped I/O ring + grouped expert path (with sibling report P0).
8. **S7 (P2 research):** TurboQuant QJL residual (opt-in profile), MFlashKV-style paged KV pool /
   shared LRU / prefill warming / overlapped KV reads; FlagRot for DS4 FP8/FP4 contract caches as a
   separate quality-gated experiment.

---

## 1. Current runtime map (what actually exists)

### 1.1 Public surface (`include/ninfer/rdna2/`)

| Item | State | Note |
|---|---|---|
| `EngineOptions::lookup_draft_tokens` | **declared, unused** | `engine.h:20-22`; no reference anywhere in `src/rdna2` |
| `KvProfile::Rot4` | **declared, unused** | `types.h:12-15`; `EngineOptions` has no `kv_profile` field |
| `LinearPolicy` A16Only / AllowA8 | implemented | dense `qwen35` path |
| `EngineOptions` cache fields | implemented | `vram_weight_cache_mib`, `host_expert_cache_mib`, `query_plan_seconds`, `expert_profile_path` |
| Any `spec`/`mtp`/`dspark`/`ngram` option | **absent** | no sampling options either; generation is greedy/argmax |
| `GenerationResult` | no acceptance/draft stats | only prefill/decode seconds and token ids |
| Trace | implemented, always compiled | `--trace PATH [jsonl|csv]`; eight trap rows emitted (`trace.cpp:653-702`) |

### 1.2 Architectures and main functions

| Arch | Init | Forward | Logits | KV / state today | Spec / rollback | Status |
|---|---|---|---|---|---|---|
| `qwen35` dense 2B | `GgufQwen35Model` (`engine.cpp:138`) | `engine.cpp:441-759` | tied head + argmax device chain | K BF16 / V FP16_RNE V (`qwen35_ops.hip:484-509`), GDN state 18 MiB, conv BF16 | none; GDN chunk recurrence in place (`qwen35_ops.hip:802-910, 1272-1290`) | measured 14.62 ms/24 prefill, 2.549 ms/tok A16; 9.39 / 2.204 A8 |
| `qwen4exp` | `init_qwen4` `gguf_runtime.cpp:1533` | `qwen4_forward_chunk` 1868-2232 | `qwen4_logits` 2234 (full head) | 10 QSA layers: BF16 K/V flat `max_context`; 30 GDN: conv 2.95 MB + recurrent 60 MiB; PLE conv 288 KiB; PLE table mapped | **none**; state mutated in place; `max_context>2048` throws | only Qwen4-35B-A3B geometry; no indexer, no MTP, no sparse attention |
| `deepseek41` | `init_deepseek41` 2241 | `deepseek41_forward_chunk` 2885-3327 | 3329 | ring 5.41 MB; per-layer (over-allocated) latent/key caches; tail kv/score per ratio>1 layer; 103 GiB Engram table mapped | **none**; ring/tail/history overwritten in place; no checkpoints | measured DS41: 271-token prompt 121.5 s + 1.84 s/tok (0.54 tok/s) with 2 GiB cache |
| `deepseek2` | 1313 | 2679 | 3336 | BF16 latent cache `[layer][ctx][576]`; `attn_kv_b` resident Q4_K | none | smoke only |
| `qwen3moe` | 1191 | 3347 | 3530 | BF16 K/BF16 V flat | none | smoke only |
| `deepseek4` | **throws** 890-892 | — | — | — | — | not implemented; Q2_K missing |
| `deepseek4-dspark` | **throws** (arch) | — | — | — | — | no drafter loader |

Source-writing kernel inventory relevant here (all in `src/rdna2/ops`):

- `ggml_ops.hip`: `matmul_f32` 1057 (types 0,1,2,6,8,12,13,14,16,17,20,29,30,39,40; **no 10
  Q2_K**), `dequant_rows_f32` 1083 (same set), `kv_store_kernel` 654 / `kv_store_bf16` 1180
  (BF16 K, BF16 V), `attention_gqa_kernel` 680 / `attention_gqa_f32` 1195 (scalar per-(token,qhead)
  block, 4-warp fixed stride over keys; no GQA sharing, no split-KV merge, no rotation),
  `route_topk_kernel` 763 (softmax top-k only; no sqrt-softplus, no hash).
- `qwen4_ops.hip`: HC (`hc_lo` 58, `hc_read_combine` 72, `hc_post` 96), PLE (`ple_gate` 113,
  `ple_conv` 136, `ple_add` 161), GDN (`gdn_conv_silu` 173, `l2norm_heads` 200, `gdn_controls` 220,
  `gdn_recurrent` 237, `gated_norm_gate` 290), QSA (`qsa_extract_qg` 313, `gate_mul` 330), MoE
  helpers (`shared_gate` 341, `scale_add_rows` 358). All stateful kernels load state once and loop
  over `tokens` in registers, store once at the end — trivially extendable to `(state_in, state_out)`
  read/write separation for rollback.
- `ds41_ops.hip`: `kv_post` 383 (window FP8 E4M3/E8M0 528 B rows), `rotate_heads` 409 (RoPE last 64
  + FP4 E8M0), `compress` 442 (ratio 1 or pair-pool ratio 2 + tail ring), `compress_tail` 486,
  `latent_post` 504 (FP4 E2M1/E4M3 288 B latent + FP4 index key 64 B + 4 B E8M0), `index_scores`
  548 (relu sum over heads), `sparse_attention` 610 (window + top-k compressed, sink logit; one warp
  per (token, head)), `attention_output` 670, `route` 710 (sqrt-softplus + bias top-k), `engram_gate`
  768.
- `qwen35_ops.hip`: `append_kv_default_kernel` 484 (K BF16, V FP16_RNE), `attention_forward_default_kernel`
  510 (per (token,qhead), 8 warps split keys), `gdn_recurrent_decode_alpha` 802,
  `gdn_recurrent_chunk_alpha` 1272, `gdn_conv_silu_split` 1049, fused producers in
  `producer_fused.hip` and `linear_a16fast.hip`/`linear_a8.hip`.

### 1.3 Relevant engine-level facts

- **Single stream, eager, synchronous**: `GenericRuntime` owns one `Stream`; no copy stream, no
  graph capture. `Event::ready()` exists (`device.h:82`) but only `WeightCache` bounce buffers use
  events.
- **Per-layer host sync** in Qwen4 (route ids/weights D2H + `stream.synchronize()` 2112-2116), DS41
  (route 3211-3217, indexer scores 3108-3112 and 3143), Qwen3-MoE (3440-3444), DS2 (2789-2795).
- **Host-side position upload** each `forward_chunk`: allocates a new `PinnedBuffer` per call and
  syncs (`qwen4_forward_chunk:1896-1906`, `ds41` same pattern; `forward` calls it per chunk).
- **Generation loop** (`GenericRuntime::generate_tokens` 3808): prefill chunks → `plan_query_cache`
  (default up to 5 s; wipes all unpinned weight slots first, `drop_streaming_entries` 1039) → head
  on `x_buf[last_row]` → `copy_logits_to_host` (sync) + host argmax → per token `forward({token})` →
  `run_head` (forward + sync + copy + argmax). No device token chain, no spec.
- **Mode dispatch**: `Forward` accepts `T` up to 64 for generic models (`chunk_capacity =
  min(max_context, prefill_chunk)` capped 64 in Qwen4/DS41 init), so the target *can* already run
  T = 1+k rows through attention/GDN/compressor loops; the blockers are indexer, hash routing,
  Q2_K, rollback and host-side accept/commit — not T>1 kernel structure.

---

## 2. Waterfall analysis

### 2.1 Qwen4-35B-A3B — current crude vs target (per token)

Current crude baseline supplied by the parent task: **prefill ~7.4 s / 35 tokens (211 ms/token),
decode ~220 ms/token (≈4.5 tok/s)** — no Qwen4 trace exists under `profiles/rdna2/traces/` yet; this
is why the sibling review marks Qwen4 waterfall numbers **E**. Decomposed from source/bytes:

| Component | T=1 current (E) | Driver (C) |
|---|---:|---|
| Dense weights read per token | 2.54 GB main (incl. 540 MB output head) + MTP 59.5 MB if drafting | GGUF headers; tolerated at 250–300 GB/s = 8.5–10.2 ms if fully resident; pinned in the VRAM pool (`init_qwen4:1836-1865`) |
| Routed experts (all-miss 640 MB; profile top-106/layer covers 99.7% of hits) | 0.64 GB × miss fraction; current 1 MiB tile cache has ~22–26% VRAM coverage per sibling report, host cache default 4 GiB ~13% | expert union formula; 7.9 GiB expert VRAM if dense excluded and reserve respected |
| Per-layer host syncs (40×) + host grouping + per-expert launches (~320 visits, ~1.6–2.4k kernels) | 10–30 ms (sibling report) | `qwen4_forward_chunk:2110-2189` |
| QSA dense attention at ctx ≤2048 | 335 MB KV read/token at 2048 (no GQA share) → ~0.9–1.1 ms at 300–372 GB/s; 42 MB at ctx 256 | `attention_gqa_kernel` one block per (token, query head); at 2048: 10 layers×16 qh×2048×1024 B = 335 MB |
| GDN recurrent + conv + PLE + HC + norms + launches | ~2–5 ms (sibling review estimate; 30 GDN layers at 2 MiB state each) | 30×2 MiB state reads+writes + 30×98 KiB conv + 288 KiB PLE conv |
| PLE table row reads (layer 1, 16 rows/token) | 1,408 B payload; ≤64 KiB page traffic cold; OS page cache after warm | `lookup_rows_dequant` + mapped file |
| **Total current crude** | **~220 ms/token** | dominated by expert/dense streaming and syncs, not by compute |
| **Target after sibling P0 + S0–S4 (E)** | **35–60 ms/token (17–29 tok/s) before spec**, 15–25 ms with CPU-share/profile (sibling report) → **24–60 tok/s** | 2.54 GB dense floor 6.8–10.2 ms; expert traffic reduced by host cache/CPU share; host syncs removed |

### 2.2 Qwen4 MTP draft round waterfall (T = 1 + k target rows, k drafts; E)

| Item | k=2 drafts | k=3 drafts | Notes |
|---|---:|---:|---|
| Target verify pass T=3/4: dense | 2.54 GB (same as T=1) | 2.54 GB | weights read once for T columns (matmul tile kernel decodes weights once for 32 tokens) |
| Target verify pass: routed experts union | uniform Qwen4 `U(3)=256(1-(248/256)^3)=22.7`/layer → 22.7×40×~2.05 MB = 1.86 GB all-miss vs 0.64 GB T=1 | `U(4)=30.5`/layer → 2.50 GB all-miss | extra 1.2–1.9 GB only if misses escape VRAM/host cache; VRAM hits add no weight read |
| Target verify pass: attention/GDN/PLE extras | +T× non-linear ~+5–15 ms | similar | GDN loop T in registers: slower per layer but state read once |
| MTP catch-up (per committed token, attention+router only, no experts) | ~32 MB MTP attn Q8_0 + indexer + router, +HC | same | NInfer: `mtp_pass(..., drafting=false, kv_only=true)` |
| MTP draft step (k×) | 2 × (540.3 MB head + 59.5 MB MTP layer dense + 26.7 MB routed experts + shared expert) ≈ **1.25 GB** | 3 × ≈1.88 GB | **output head 540 MB is 85% of each draft step**; 3 drafts = 1.62 GB head reads alone |
| Rollback/commit | replay records ~0.83 MiB/pos; 0.3–0.5 ms copy/replay | same | see §6 |
| **Round total (E, after S1–S4)** | depends on T=3 pass (1.3–1.8× T=1) + ~3–5 ms | T=4 pass (1.5–2.5× T=1) + ~5–7 ms | if T=1 pass is 35–60 ms: pass 50–150 ms + draft 5–10 ms → 2.3–2.5 tokens / 55–160 ms = **16–45 tok/s** — i.e. spec gain **1.3–1.7× on warm/VRAM-heavy paths, 0.8–1.1× when extra expert union misses to host/disk** |
| Acceptance anchor | Qwen4-35B-A3B MTP on RTX 3090 (NInfer, measured): 2.31–2.45 tokens/round code, 1.79–1.83 prose; decode +66.7%/+51.1% at 512/32K prompt; host experts +41% code / +20% prose (**M**, other GPU) | | our 12 GB card has far less VRAM expert headroom → expect the lower band |

### 2.3 DeepSeek-V4.1 (measured) and DeepSeek-V4 (estimated)

| Model | Dense bytes/token | Expert demand T=1 (all-miss) | Measured/estimated T=1 | Spec (DSpark) impact |
|---|---:|---:|---|---|
| DS41 Coder IQ2_XXS | 5.626 GB (incl. 455 MB head, 216 MB `engram_kv`) | 2.064 GB (40×6×8.60 MB avg) | **M**: 271-token prompt 121.5 s prefill + 1.84 s/tok (0.54 tok/s), 2 GiB cache; 64-tok chunk streams ~57 GB expert bytes (sibling report) | NInfer RTX 4090 with CPU share: DSpark 1.03–1.06×; copy-all-misses 0.75–0.76×; RTX PRO 6000 (11k/15k experts on card): 1.55–1.6×; tokens per target pass 3.00–3.45; full drafter 7.4 GiB vs STQ 3.58 GiB / 2.0 GiB (64 experts) |
| DS4 Flash K160 | 8.767 GB incl. 1.059 GB `token_embd` (disk row), 563 MB head, 1.15 GB shared; dense w/o embedding 7.708 GB | 1.826 GB (43×6×7.078 MB) | **E**: 75–130 ms/token (6–12 tok/s) after tier fixes; dense floor 25.7–39 ms (≤39 tok/s); no runtime today | DSpark drafter: 179 MB dense + 160×7.078 MB experts = 1.3116 GB total; fixed reserve ~405 MB VRAM (dense+top-32 226 MB) + ~1.13 GB host if full pool; target T=6 union ≈22.8 experts/layer = 6.9 GB all-miss vs 1.83 GB at T=1 → +100–200 ms/pass extra streaming; NInfer 4090 CPU-share 1.03–1.06×, PRO 6000 1.55–1.6× likely upper bound on 12 GB |

### 2.4 Dense Qwen3.5-2B (M, short and long context)

| Context | Default KV (BF16 K/FP16 V, 12,288 B/tok) | ROT4 (3,456 B/tok) | Attention KV read/token (per-q-head kernel, 6 layers×8 qh×1 KiB/pos) | ROT4 KV read | Attention time at 300–372 GB/s (default → ROT4) |
|---:|---:|---:|---:|---:|---|
| 256 | 3.0 MiB | 0.8 MiB | 12.6 MB (measured attention 38.96 µs A16, 38.61 A8) | 3.5 MB | launch/latency-bound already |
| 2,048 | 24 MiB | 6.75 MiB | 100.7 MB | 28.3 MB | ~0.27–0.34 ms → ~0.08–0.1 ms (GQA-sharing first cuts default 4× to ~0.07–0.08 ms) |
| 8,192 | 96 MiB | 27 MiB | 402.7 MB | 113.2 MB | **~1.08–1.34 ms → ~0.30–0.38 ms** on top of 2.2–2.55 ms/token (total ~3.3–3.9 → ~2.5–2.8 ms; 1.3–1.5×) |
| 32,768 | 384 MiB (402.7 MB) | 108 MiB (113.2 MB) | 1.61 GB | 452.9 MB | ~4.3–5.4 ms → ~1.2–1.5 ms (**~3–4 ms/token saved**, 2–3× decode if no GQA-sharing) |

`DEEP_TRACE_MAP.md:417` notes "ROT4 KV profile not implemented". The dense route also has no
GQA-shared attention (`attention_forward_default_kernel` re-reads K/V per query head, 8 q heads / 2
KV heads); GQA sharing (O7 in `ARXIV_RDNA2_OPTIMIZATION_PLAN.md`) should be measured alongside ROT4,
since it reduces the default byte traffic 4× before compression.

---

## 3. Speculative decode — what-if, flow and exact missing pieces

### 3.1 Qwen4 MTP block 40

**What the artifact contains** (exact tensors from `DeepSeek...` / Qwen GGUF listing, **C**):

- Metadata: `qwen4exp.block_count=41`, `nextn_predict_layers=1`, `attention.recurrent_layers[40]=False`
  → block 40 is a Qwen Sparse Attention layer with indexer.
- `blk.40.nextn.eh_proj.weight` (2048 in → 4096 out, Q8_0, 8,912,896 B), `nextn.enorm` (2048 F32),
  `nextn.hnorm` (8192 F32, one norm over all 4 streams), `nextn.hc_head_norm` (8192 F32),
  `nextn.hc_head_down` (8192→256 Q8_0 2,228,224 B), `nextn.hc_head_up` (256→8192 Q8_0 2,228,224 B).
- Decoder layer: `attn_q` (2048×8192 Q8_0 17,825,792 B), `attn_k`/`attn_v` (2048×512 Q8_0
  1,114,112 B each), `attn_output` (4096×2048 Q8_0 8,912,896 B), `attn_q_norm`/`attn_k_norm` (256 F32),
  `indexer.q_proj` (2048×512 BF16), `indexer.k_proj` (2048×128 BF16), `indexer.q_norm/k_norm` (128 F32),
  HC attn/ffn matrices (Q8_0 + norms), router `ffn_gate_inp` (2048×256 F32 2,097,152 B),
  `ffn_gate_inp_shexp` (2048 F32), shared expert (3×1,114,112 B), routed experts
  `ffn_{gate,up,down}_exps` Q8_0 256 experts ×3,342,336 B = **855,638,016 B**.
- Dense MTP total 59,530,240 B (**C**, matches `MOE_EXPERT_TIER_RESEARCH.md:538`).

**Exact NInfer math** (`qwen4-exp-model.md` §1.9; `qwen4_exp_gguf.py:850-900`; NInfer
`executor.cpp:11574-11740`):

```
input cell i: R_i (final multi-stream residual [H][4], before final mixer), token x_{i+1}, rope pos i
e  = fc_embedding @ rmsnorm0(embed_tokens[x_{i+1}], enorm)       # eh_proj rows [0:H]
hn = rmsnorm0(flatten(R_i), hnorm)                                # ONE norm over 4*H=8192
h_c = fc_hidden @ hn[c]  (per stream c=0..3)                      # eh_proj rows [H:2H]
R   = h + broadcast(e)                                            # unit inject weight
R   = MTP decoder layer: HC-attn read -> QSA(own KV + own indexer) -> HC write
                         -> HC-ffn read -> MoE(256 top-8 + shared) -> HC write
out = hc_head mixer read(R) -> shared output head (q4.output) -> logits
next draft step: R_i := this step's pre-mixer R, token := this step's draft
```

NInfer operational details that matter for a minimal RDNA2 implementation:

- The block **follows every committed token** (prompt chunks included): "catch-up" runs its QSA
  attention (writes MTP KV + indexer tail/pooled keys) and router (counts expert cache routes) but
  **not** its experts; only a draft step reads the experts (`flash-drafting.md:60-73`,
  `mtp_leave` `drafting` flag). MTP KV cache is the size of one QSA layer (2 KiB/pos BF16 + indexer
  pooled keys) and uses sparse QSA selection like a normal layer.
- Verification: target verifies last sampled token + N drafts in one pass; accepts drafts while they
  equal the target's own draw at each position, commits correction/bonus at first mismatch. Greedy
  uses argmax; sampled uses coupled draws (not in RDNA2 yet; start greedy).
- `--draft-min-p P` / `--adaptive-mtp`: round ends at first draft with absolute probability ≤ P;
  Qwen4-35B-A3B automatic default is up to 3 drafts (6 on some configs) with floor 0.5 (0.9 at six);
  NInfer measured 3090: whole head, floor 0.5, 2 drafts 227.8 tok/s vs 3 drafts 211.8 code; prose
  185.1 vs 176.6 vs none 161.8 (**M**, other card). Our runtime has no logits→probability floor
  path yet; implement floor over full-vocab logits (softmax max) when adding sampling.

**Missing pieces for MTP**:

1. `init_qwen4` currently ignores `nextn` (only subtracts it). Bind all `blk.40.*` tensors with
   geometry validation; allocate MTP dense in the weight cache (pin or stream) and 256 MTP expert
   slices (3,342,336 B each = 4 tiles of 1 MiB; note 1 MiB tile waste — 4 slots hold 4,194,304 B for
   3,342,336 B; sibling review's whole-expert slot proposal also matters for MTP: 0.797 GiB pool
   fits host RAM, top 32–64 slots = 102–204 MiB VRAM).
2. QSA indexer kernel (shared with main layers; see §3.2) and a second KV/indexer cache for block 40:
   2,048 B/token BF16 + 128 B/token indexer pooled keys = 2,176 B/token (128K: 272 MiB BF16; with
   ROT4 576+128=704 B/token → 88 MiB).
3. `mtp_catch_up(tokens, positions)` (KV-only QSA pass + route, no experts) and `mtp_draft(cell)`
   (full block + shared head). Draft chain is sequential: each draft needs one forward through the
   MTP layer + full 540.3 MB output head. Options to cut cost: cap drafts at 2; add an indexed
   proposal head (top-131,072 output rows, as NInfer's `proposal/head`; not present in this GGUF);
   draft steps are inherently sequential for greedy MTP: each step's token is needed as the next
   step's input, so the 540 MB head is read once per draft unless a shortlist/proposal head exists.
4. Rollback of MTP KV/indexer state (truncate `mtp_kv_len` to committed length; rebuild pooled block
   at boundary from raw index keys, or record raw index keys per verified position).
5. Acceptance loop + draft logits readback (host argmax/probability; one D2H per draft = k extra
   syncs unless a device argmax kernel writes the draft token straight into MTP input; NInfer uses
   CUDA graph conditionals on device when floor positive; RDNA2 can use an eager device chain for
   the common greedy no-floor case).

### 3.2 Qwen4 QSA indexer (needed for MTP and >2K context; exact spec)

From `qwen4-exp-model.md` §1.6.2 and `tools/reference/qwen4_exp.py:255-298`:

```
ratio = 4, top = indexer_budget/4 = 512 blocks, idx_heads = 4, idx_dim = 128
per token p: a = block input (mixed hidden, before QSA):
  iq, ik = W_qk @ a -> iq (4,128), ik (128 raw, no norm/rope)
  iq = rope64( rmsnorm0(iq, q_layernorm), p)
  blocks = (p+1)//4
  pooled[b] = rope64( rmsnorm0(mean(ik[4b..4b+3]), k_layernorm), 4b)   # cached per completed block
  if blocks <= 512: chosen = all blocks
  else:
     score_b = sum_h relu(iq_h . pooled[b]) / sqrt(128)
     top-512 blocks by (score desc, block asc) -> chosen sorted ascending
  Sel = positions of chosen blocks + tail positions [4*blocks .. p] (0..3)
  main attention attends only Sel (<= 2051 positions), causal mask still applied, scale 1/sqrt(256);
  per-head output *= sigmoid(gate_h); o_proj.
```

Cache sizes (**C**): raw index keys not cached (only last ≤3 tail needed); pooled indexer keys 128
FP32 per block per layer = 128 B/token/layer; Qwen4-35B 10 QSA layers = 1,280 B/token (128 KiB at
1K, 160 MiB at 128K FP32; 80 MiB BF16 / 40 MiB int8 if compressed later); MTP layer +128 B/token.

Current kernel gaps: no `qsa_pool_index` kernel (raw ik tail + block mean/norm/rope + FP32/FP16
pooled cache), no block-topk kernel, no Qwen4 sparse attention kernel (the generic
`attention_gqa_f32` attends full causal range and per-qhead; for QSA we need block-selected
attention with GQA sharing across 16/24 query heads over 2 KV heads and ≤2051 cells). `ds41_ops`
`sparse_attention` is structurally close (window + top-k rows + sink, FP8/FP4 decode) but has no
gate; a new Qwen4/QSA kernel (or generalized latent/QKV decoder) is needed.

### 3.3 DeepSeek4 DSpark drafter

**Artifact facts (C)**: `E:\DeepSeek-V4-Flash-...-REAP-MTP-...gguf` is 1,311,598,048 B,
architecture `deepseek4-dspark`, 32 tensors `mtp.0.*`:

- dense 179,135,968 B: `e_proj` [4096→4096] Q8_0 (17,825,792 B), `h_proj` [4096→4096] Q8_0
  (17,825,792 B), `attn_q_a`/`q_b`/`kv`/`output_a`/`output_b`, `q_a_norm`, `kv_a_norm`, `attn_norm`,
  `attn_sinks`, `enorm`/`hnorm` (4096 F32 each), `norm` (4096 F32), HC attn/ffn/head matrices,
  shared expert Q8_0 (3 tensors), `ffn_gate_inp` F16, `exp_probs_b.bias` F32 (160);
- routed experts 160 × (IQ2_XXS gate 2,162,688 + IQ2_XXS up 2,162,688 + Q2_K down 2,752,512) =
  1,132,462,080 B (same bytes as target experts).
- metadata: `dspark.block_size=5`, `markov_rank=256`, `noise_token_id=128799`,
  `target_layer_ids=[40,41,42]`, `stage_count=1`, `n_layers=1`.
- **No `markov_w1`/`markov_w2`/`conf_proj`/`mask_embd`/`joint_proj`/`markov_ctx_*` tensors in this
  file**, unlike the DS41 DSpark doc (`deepseek-execution.md:93-130`: 3 blocks, top-3 of 128 experts,
  rank-256 Markov term, confidence head) and the converter `_DSPARK_ROOT_MAP`
  (`conversion_deepseek.py:936-942`). This E: file looks like the DS4 `nextn` block repackaged with
  `e_proj`/`h_proj` split (see `conversion_deepseek.py:588-625` `--mtp` mapping of `mtp.0.e_proj` /
  `h_proj` → `layers.{bid}.nextn.*`) and labelled `deepseek4-dspark`. The llama.cpp `dflash`
  variant implementation is **not** in the temp reference bundle; before implementing, verify the
  loader's expected graph (block_size 5 rows = last accepted token + 4 noise tokens; how `e_proj` and
  `h_proj` combine; whether a Markov/confidence head is absent or derived from the target head).

**DS41 DSpark reference math** (for design; `deepseek-execution.md:93-130`): at every backbone
position tap the mean of 4 streams entering 3 target layers → `fc` [3H→H] + `tap_norm` → project per
drafter block into key/value latent written to a 128-position window ring; round runs last accepted
token + block_size−1 noise tokens through 3 blocks in one pass (each row attends over the ring + all
5 rows; MoE top-3 of 128 + shared); adds rank-256 Markov term of previous token to backbone head
logits; confidence head scores drafts; keeps drafts above floor. Drafter state: rings 0.39 MiB/seq,
tapped streams 7.5 MiB.

**RDNA2 missing pieces for DSpark**: drafter loader/arch; latent-attention window-only QSA layer
(no indexer, sink logits); 5-row draft block forward (T=5 through one layer + MoE top-6 of 160
experts on DS4 or top-3 of 128 on DS41); noise token embedding + e_proj/h_proj; Markov/confidence
heads (if required by the conversion); target feature-tap capture from layers 40–42 (mean of 4 HC
streams at layer input; `deepseek4.cpp` `build_hc_mean`; NInfer `executor.cpp:1147` comment);
ring management with commit seeding (only committed rows enter ring); verify acceptance; VRAM
budget reserve 179 MB dense + 32×7.08 MB = 405 MB (or host experts).

### 3.4 Context-lookup (ngram) drafting for all models

NInfer's implementation (`infer-all-RDNA/src/runtime/contract/lookup_draft.h`, 270 lines) is
header-only host code with no device work:

- `LookupIndex`: after `count >= 16384` tokens and 2 complete misses, builds 16,384 buckets of
  chained 32-bit links; stride 4 for ngram ≥8 (one link per four starts), stride 1 below; 64 KiB
  bucket table + 4 B per start; falls back to backward scan on allocation failure or `count <
  16384`.
- `lookup_draft(ledger, ngram, max_drafts, out, cursor, index)`: prefers the continuing copy
  (`cursor.lag`); after an edit keeps the copy source for 64 tokens and re-acquires within ±64
  positions using last 4 tokens; else newest exact match; returns up to `max_drafts` tokens.
- Measured NInfer behavior (`qwen4-performance.md#context-lookup`, `qwen4-drafting.md`): `--lookup-ngram
  8` copies prompt at **1.86× MTP-alone** on Qwen4-35B (3090: 497.2 tok/s vs 267.5 copy 2K); on
  prose/code it stays within ±0.8%; ngram ≤3 loses up to 13% on long summaries; 31 drafts with
  device-resident experts copy 1.10–1.12× faster than 7. On our 12 GB card with host experts,
  verification width must be limited (start 2–4 drafts; grow on full acceptance like NInfer's
  "first 7 then double" heuristic) because each extra draft adds expert union bytes.
- Verification cost is exactly the target pass at T=1+k; acceptance on copy prompts can be ~100%
  (all drafts correct), so net speedup approaches k+1 over T=1 pass cost ratio:
  `speedup = (1+a)/(1 + extra_pass_cost(k) + rollback_cost)`. For k=4 on a copy prompt, if pass T=5
  costs 1.5× T=1 and rollback costs ~2–4%, speedup ≈ 5/1.55 ≈ 3.2× (E, upper bound with full
  acceptance); on non-repetitive prompts lookup returns 0 drafts → falls back to plain decode (A/B
  must show no regression; keep the scan O(history) bounded and only when enabled).
- Missing in RDNA2: option plumbing (`lookup_ngram`, `lookup_draft_tokens` exits in `EngineOptions`
  but no `lookup_ngram` int; add both), ledger across prompt+generated tokens, verify+accept+commit
  loop, rollback, and per-round stats (`ngram_rounds`, acceptance length) in trace/report.

### 3.5 Flowcharts

#### 3.5.1 Current decode vs proposed speculative round

```mermaid
flowchart TD
    subgraph Current["Current generic decode (one token, synchronous)"]
        A0["prompt chunks forward_chunk(T)"] --> A1["plan_query_cache (<=5 s; wipes unpinned slots)"]
        A1 --> A2["run_head: logits_for_hidden + D2H logits + host argmax"]
        A2 --> A3["forward({token}, pos): state mutated in place (GDN, PLE, KV, compressor)"]
        A3 --> A2
    end

    subgraph Proposed["Proposed speculative round (lossless greedy first)"]
        B0["ledger: prompt + committed tokens"] --> B1{"drafter"}
        B1 -->|"ngram lookup (all)"| B2["k draft ids (0..K)"]
        B1 -->|"MTP block 40 (Qwen4)"| B3["MTP catch-up committed token(s) -> k sequential draft rows + full head"]
        B1 -->|"DSpark (DS4/DS41)"| B4["tap target layers -> ring; 1 block pass of 5 rows -> k drafts + confidence"]
        B2 --> B5["verify: one forward pass T = 1+k rows (anchor + drafts)"]
        B3 --> B5
        B4 --> B5
        B5 --> B6["target logits for T rows -> argmax/draw each row"]
        B6 --> B7{"accept longest matching prefix m; correction/bonus at first miss"}
        B7 --> B8["commit m tokens: ledger += committed; replay GDN m transitions from checkpoint; PLE history = old tail + accepted N; QSA KV len = committed_pos; indexer tail/pooled rebuilt; compressor state restored/advanced; MTP KV follows committed rows"]
        B8 --> B0
    end
    Current -.->|"replace state mutation with transactional pass"| Proposed
```

#### 3.5.2 State transaction for verification

```mermaid
sequenceDiagram
    participant H as Host round loop
    participant G as GPU verify pass (T rows)
    participant S as Committed state (pos P)
    participant R as Replay log / alt buffers
    H->>S: checkpoint pointer (or retain S0; verify writes alt state buffer)
    H->>G: forward(anchor + drafts, pos0=P)
    G->>R: write GDN records (raw K/V BF16, g/beta FP32, raw conv cols), PLE raw N, raw index keys
    G->>G: states advance through T rows (alt GDN state, live conv/history tail ring)
    G-->>H: T logits (or device argmax/accept)
    H->>H: accept longest prefix m (0..T-1); outputs = m+1
    alt full acceptance (m = T-1)
        H->>S: swap GDN alt->committed; KV len += T; keep indexer states
    else partial
        H->>S: replay first m accepted inputs into S from S0 records; truncate KV len to P+m; trim PLE conv history to old tail+accepted N; drop stale indexer tail/pooled; restore compressor snapshot
    end
    H->>H: on next round, anchor = pending correction token not yet entered recurrence
```

#### 3.5.3 Qwen4 QSA indexer + sparse attention

```mermaid
flowchart LR
    X["block input a (mixed hidden)"] --> QK["linear index_qk (4x128 q + 128 raw k)"]
    QK --> IQ["iq: rmsnorm0 + rope64(pos p)"]
    QK --> IK["ik raw"]
    IK --> TAIL["tail buffer (last <=3 raw keys)"]
    IK --> POOL["every 4 tokens: mean -> rmsnorm0(k_norm) -> rope64(block start pos)"]
    POOL --> PC["pooled indexer keys cache (128 FP32 / 4 tokens / layer; MTP layer too)"]
    IQ --> SC["scores: sum_h relu(iq_h . pooled[b]) / sqrt(128)"]
    PC --> SC
    SC --> TOP["top-512 blocks (desc score, asc block) + tail positions 4*nb..p"]
    TOP --> ATT["QSA attention: 24(16) Q heads / 2 KV heads over <=2051 positions; gate*sigmoid; o_proj"]
    KV["K/V cache: BF16 / ROT4+FlagRot"] --> ATT
```

---

## 4. KV optimization — what-if, bytes, and minimal pieces

### 4.1 Baseline cache formats in the tree

| Path | Current storage | Per-token bytes (C) | Source |
|---|---|---:|---|
| `qwen35` dense 2B | BF16 K, FP16_RNE V; `append_kv_default_kernel` | 6 layers×2 KV×256×(2+2)= **12,288 B/token** | `qwen35_ops.hip:484-509`, `engine.cpp:149-153,360` |
| `qwen4exp` QSA (10 layers) | BF16 K + **BF16 V** flat arrays; `kv_store_kernel` | 10×2×256×2×2 = **20,480 B/token** (+1,280 indexer FP32 once indexer exists) | `ggml_ops.hip:654-679,1180`; `gguf_runtime.cpp:1721-1726` |
| `qwen3moe` | BF16 K / BF16 V | 2×layers×kv×D×2 | `gguf_runtime.cpp:1282-1286` |
| `deepseek2` | BF16 latent `[L][ctx][576]` | 576×2×layers | `gguf_runtime.cpp:1436-...`; verified BF16 row_store |
| `deepseek41` | window ring FP8 E4M3+E8M0 528 B/row; compressed FP4 E2M1/E4M3 288 B/row; indexer FP4 64 B + 4 B E8M0/row | 40×256×528=5.41 MB ring fixed; latents 90 MiB @128K; keys 21.25 MiB @128K (**after source-only fix**) | `ds41_ops.hip:383-546`; §7 |
| `deepseek4` | same leaf formats; 43 layers, 2 ratio-0, 21 ratio-4, 20 ratio-128 | see §7; 253.66 MiB @128K incl. 12.2 MB states | derived from `deepseek4.cpp`/`llama-kv-cache-dsv4.cpp` |

### 4.2 ROT4 (`nvfp4`) KV profile

**Definition (upstream contract)**: after per-head QK-norm and RoPE, rotate each 256-dim head
vector with normalized Sylvester Hadamard `H_256` (`H=H^T`, `H H=I`); store E2M1 4-bit codes with
one UE4M3 scale per 16 values (4.5 bits/value, exact zero-group rules, lower feature in low nibble
as in upstream `kv_cache_format.h` / `nvfp4_group16_codec.cuh`). Q rotated with same H256; V rotated
before caching; attention accumulates `P v_rot`; inverse H256 applied exactly once after the full
split/warp merge and before gate multiplication. `Qwen4` QSA, `qwen35` dense, `qwen3moe` all have
head_dim 256; DS4/DS41 latent dim 512 is not a target (their caches are fixed FP8/FP4 contract).

**Memory ledger (C)**:

| Model / context | Default | ROT4 (4.5 b/v) | Saving |
|---|---:|---:|---:|
| Dense 2B, 1 token | 12,288 B | 3,456 B | 3.56× |
| Dense 2B @ 8K | 100.7 MB | 28.3 MB | 72.4 MB |
| Dense 2B @ 32K | 402.7 MB | 113.2 MB | 289.5 MB |
| Dense 2B @ 128K | 1,610.6 MB | 452.9 MB | 1,157.7 MB |
| Qwen4-35B QSA (10 layers), 1 token | 20,480 B (+1,280 idx) | 5,760 B (+1,280 idx) | 14,720 B |
| Qwen4 @ 2K | 40 MiB (+2.5 MiB idx) | 11.25 MiB (+2.5) | 28.75 MiB |
| Qwen4 @ 32K | 640 MiB (+40 MiB idx) | 180 MiB (+40) | 460 MiB |
| Qwen4 @ 128K | 2,560 MiB (+160 MiB idx) | 720 MiB (+160) | **1,840 MiB** |
| Qwen4 @ 256K | 5,120 MiB (+320 MiB idx) | 1,440 MiB (+320) | 3,680 MiB |
| Qwen4 MTP layer @128K | 256 MiB (+16 MiB idx) | 72 MiB (+16) | 184 MiB |

**Speed benefit (E/M mix)**: short dense 2B ctx 256 attention already 39 µs/token; ROT4 helps at
long context (§2.4): ~0.8–1 ms saved at 8K, ~3–4 ms at 32K without GQA-sharing; Qwen4 with QSA
caps attention to ≤2051 cells so per-token KV traffic is flat past 2051 — ROT4 there mainly buys
VRAM (1.84 GiB at 128K freed for ~600–900 expert slots at 1.9–2.3 MB; or 1.8 GiB allows 128K
without evicting experts). With QSA and GQA sharing, sparse attention read is 42 MB/token BF16 →
11.8 MB ROT4; with current per-qhead unshared attention 336 MB → 94 MB (saves ~0.8 ms/token at
300 GB/s). Extra compute: H256 rotation in encode (once per token) + Q rotation per query head +
inverse H256 once per head output; use in-register butterflies + DPP/ds_bpermute, LDS ≤64 KiB.
Unpacked E2M1×UE4M3 values are FP16-exact; widen Q to FP32 and use FP32 FMA (no unchecked BF16→FP16
Q).

**Missing pieces**:
- `EngineOptions::kv_profile` and CLI/`KvProfile::Rot4` wiring; startup/trace metadata; format ID
  in any snapshot.
- Codec kernels: `kv_append_nvfp4_h256` (rotate K/V + quantize + pack codes/scales), `q_rotate_h256`,
  `attention_rot4` (decode + sparse/prompt paths), inverse H256 in epilogue (fuse with gate for
  Qwen4/qwen35; for qwen35 the fused producer expects primal attn then hidden-width rotation).
- Coherence: all writers/readers (prefill T>1, decode T=1, verify masked, split merge, context
  copy) use rotated domain; split partials stored in rotated V; merge applies inverse once.
- Test oracle: byte-for-byte codec + H256 rounding vs upstream reference; FP64 oracle on
  represented stored bytes; KLD/perplexity vs default; quality gate before exposing `--kv rot4`.
- Sequence source: NVFP4 codec reference `tools/convert/qwen4_exp_nvfp4.py`, upstream
  `src/ops/kv_cache/{nvfp4_group16_codec.cuh,hadamard_d256.cuh}` in `infer-all-RDNA`.

### 4.3 FlagRot zero-extra-byte QK-norm rotation

**Why it matters here**: every attention family in scope has QK-norm-like normalization (Qwen4
`q_norm`/`k_norm` over full 256-dim heads; qwen35 and qwen3moe per-head RMSNorm; DS4/DS41 `attn_kv_a_norm`
RMSNorm over the 512-dim latent). FlagRot (arXiv:2611.03992) shows normalized keys are flat
(crest factor near 1), and fixed whole-head Hadamard **increases** low-bit K error on QK-norm
models: NVFP4 K KL +215% (Qwen3-8B), +34% Qwen3-14B, +93% Gemma-3-27B; with QK-norm, E2M1 grid
represents flat groups worse than spiky ones. Selective per-32 piece choice `{I, H32}` (plus
optional whole-head H256 candidate) chosen by query-weighted reconstruction error `e^T M e` lowers
KL: RTN selection −36% to −62% across INT2/3/4; KIVI-FP8 selection −30% at INT4 (1.7→1.2 KL×10³).

**Zero-extra-byte encoding for ROT4**:
- For a 256-dim head, NVFP4 has 256/16 = 16 UE4M3 scale bytes, all non-negative in `[0x00,0x7E]`
  (`0x7F` decodes to zero in GGUF; bit 7 is unused). Bit 7 of each scale byte gives **16 free
  flag bits per K vector per token**.
- FlagRot needs 8 per-piece flags (32-dim pieces) + 1 whole-head flag = 9 bits. Store piece-flag j
  in bit 7 of scale byte (2j) (or any unique 8 of the 16); store whole-head flag in bit 7 of a 9th
  scale byte; clear piece flags when whole-head selected. Decode masks scales with `&0x7F` and
  reads flags from raw byte bits. Page size unchanged.
- For V vectors (per-token values): flags are per (token, head) and fit the 16 scale sign bits the
  same way; values are quantized per token; attention epilogue either (a) keeps V in one fixed basis
  (H256) for simplicity and applies flags only to K — recommended minimum, or (b) selects per-piece
  bases for V and accumulates in both bases then inverse-transforms each basis (paper §3.1); option
  (b) costs more registers and is unnecessary unless KLD shows V error matters.
- Query side per decoding step: for each query head compute `q_plain`, `q_h32[j]` for each 32-piece
  (8 small transforms) and `q_h256`; share across all cached keys and GQA heads. Dot per key:
  dequantize sub-block (already done for NVFP4), pick q operand per piece from flag, FP32 FMA.

**Mapping to DS4/DS41 contract caches (optional research, zero bytes)**:
- window row 512 dims FP8 E4M3 per 32 with 16 E8M0 scales (bytes at offset 512..527): E8M0 MSB is
  free for normal scales < 2^0 (exponents <127); 16 flags for 16 pieces of 32. Fixed H256/32
  selection would change the release's FP8 rounding contract; treat as separate `flagrot` profile
  with quality gates, never silently.
- compressed latent 512 dims FP4 per 16 with 32 E4M3 scales (byte offsets 256..287): 32 sign bits
  free → 16 piece flags + whole-head flag for K (and V if desired).
- indexer key 128 dims FP4 per 32 with 4 E8M0 scales (4 bytes): 4 free sign bits = exactly 4
  per-32 piece flags, no whole-head flag; this is the layer where score ranking is sensitive to
  dot-product error, so a quality gate on top-512 selection recall/KLD is mandatory.

**Expected impact**: no byte change, quality recovery at 4-bit (literature: 14–47% lower KL on
INT4 RTN, 30% on KIVI) relative to fixed H256 ROT4; no direct speedup beyond flag bit extraction
(~1–2 extra instructions per 32-piece on unpack path, to be measured). On RDNA2 it also avoids a
larger risk: a naive ROT4 default on Qwen4 QSA could degrade long-context recall and be blamed on
the engine without KLD evidence.

### 4.4 TurboQuant QJL residual correction

**What it is** (TurboQuant, ICLR 2026): random rotation (or preconditioning) makes coordinates
near-independent Beta/Gaussian; an optimal scalar quantizer (`Q_mse`, b−1 bits) is biased for inner
products; add a 1-bit QJL sketch on the residual `r = x − Q_mse^{-1}(Q_mse(x))`:
`qjl = sign(S r) ∈ {−1,+1}^d` (or dimension m), `γ = ||r||_2`; estimator
`<y,x> ≈ <y, x̃_mse> + (sqrt(π/2)/d) γ <S y, qjl>` is unbiased with distortion
`≤ sqrt(3)π² ||y||²/d · 4^{-b}` (b = total bits). KV-cache evaluation: “quality neutral” at 3.5
bits/channel, marginal at 2.5 bits/channel (paper abstract).

**What it would mean for RDNA2**:
- Option A — **QJL layer on top of ROT4 K** (minimal change, quality play): keep NVFP4 K/V codes
  and scales, add for K only a QJL sketch per head vector: 256 sign bits (32 B) + 4 B FP32 γ
  (residual norm) per 256-dim vector. Extra bytes: 36 B/head-vector. Qwen4 10 layers×2 KV heads =
  20 K vectors/token → **+720 B/token** (128K: +90 MiB; 32K: +22.5 MiB). Dense 2B 12 K vectors/token
  → +432 B/token (8K: +3.4 MiB). For the dot product `q·k̂`, dequantized ROT4 K is `x̃_mse`; the
  correction needs `S q` once per query head (random `S`: 256×256 Gaussian fixed seed per
  layer/head, or structured randomized Hadamard FJLT for O(d log d) with slightly different
  variance). Per key correction is `(sqrt(π/2)/d) γ · dot(Sq, signs)`; sign dot can use XOR/mask
  and FP32 adds; cheap arithmetic (encoding S·r: 65,536 MAC per K vector/token; query S·q: 65,536
  per query head); the cost is integrating it into the fused attention loop without inflating
  registers/LDS. Unbiasedness reduces systematic attention-logit bias from 4-bit K; it cannot fix
  V error and doesn't claim per-vector MSE improvement.
- Option B — **distinct TQ profile** (`tq3`: 2-bit polar/MSE + 1-bit QJL ≈3.125 bits/value incl.
  per-vector norms: Qwen4 4,000 B/token vs ROT4 5,760 vs BF16 20,480; dense 2B 2,400 B/token):
  30% smaller than ROT4, but requires polar transform, codebook tables, QJL projection and
  radial/angle reconstruction inside a fused attention kernel; on RDNA2 with no matrix cores the
  decode instruction count is likely higher than NVFP4 unpack; must be microbenchmarked and
  quality-gated on real logits. Do not alias it with `nvfp4`.
- Recommended: implement ROT4 + FlagRot first; add Option A as opt-in `--kv rot4-qjl` only if
  Qwen4 KLD/perplexity shows measurable bias; keep Option B a separate P2 research profile.

### 4.5 MFlashKV-style 4 KiB pages, shared LRU VRAM pool, prefill warming, async reads

**Verdict (consistent with `LONG_CONTEXT_KV_NOTES.md` §2 and `RDNA2_FIRST_INFERENCE_FLOW.md` §6.4)**:
MFlashKV's transport/kernel-module/lookahead-indexer design is not adoptable on Windows/WDDM/gfx1031
and its sparse-attention model co-design is absent in Qwen4/DS4. But the storage mechanics are
directly borrowable for a future paged KV tier and for multi-sequence sharing:

1. **4 KiB pages**: current caches are flat arrays, so a page layout must be introduced by a
   `KvStore` abstraction (page table per layer/sequence, 4 KiB-aligned extents). Natural page
   contents for our geometries: Qwen4 QSA layer BF16 4-token block = 4×2,048 = 8,192 B (2 pages),
   ROT4 4-token block = 4×576 = 2,304 B (pad to 4 KiB, or pack 7 tokens = 4,032 B; indexer block is
   4 tokens so 4-token logical blocks + 4 KiB I/O extents is cleaner); dense 2B layer ROT4 4-token
   block = 4×576=2,304 B; DS4/DS41 compressed latent rows 288 B → 14 rows per 4 KiB page; indexer
   key rows 68 B. The point of 4 KiB is aligned I/O when KV spills to host RAM/file, not VRAM
   speed.
2. **Shared LRU VRAM pool** (as NInfer `kv_resident_shared`/`kv_stream_shared_map` in
   `qwen4-exp-model.md:368-398`): one pool of N position-blocks per layer (or global) shared across
   sequences with per-sequence residency tables, shared stamps/clock/owner tags; a shared context
   store (`context_capacity` pages) shares prefixes. For RDNA2 single-sequence today this is
   unnecessary; it becomes necessary when `max_context` KV + dense + expert cache > 12 GB
   (Qwen4 128K BF16 = 2.5 GiB KV; with ROT4 720 MiB it may fit, but multi-sequence or 256K/Flash-Next
   REAP needs paging). Implementing paged KV requires all attention/indexer kernels to take a page
   table/indirection instead of flat base pointers — a substantial refactor, so defer until
   concurrency or long-context Qwen4 is an explicit product requirement.
3. **Prefill-tail warming**: after prompt prefill, the immediate decode working set for Qwen4 QSA is
   the most recent tokens' chosen blocks (the tail rule always selects the last ≤3 positions plus
   the top-512 blocks from the last query; those blocks are likely reused by the next few decode
   queries) and the last 128 window positions for DS4/41. Warming = pin/keep those pages in the
   VRAM pool (and issue host/disk reads for the next likely selections) before decode begins.
   Current partial analog: `plan_query_cache` (994-1143) warms expert weights from prompt routing
   counts, but calls `drop_streaming_entries()` first (wipes warm decode slots) and runs inside the
   prefill timer (sibling P0.1). For Engram/PLE, prefill warming means prefetching rows for the
   tokens about to be drafted/decoded into the page cache.
4. **Async overlapped reads (submit/finish split)**: replace synchronous `MappedFile::read_at`
   + bounce pattern for weights/table rows with a dedicated I/O ring:
   - Windows: one overlapped handle per shard (`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING |
     FILE_FLAG_RANDOM_ACCESS`), 4 KiB-aligned extents (head/tail pad ≤4 KiB), IOCP or worker
     threads, pinned staging slots with FREE→ISSUED→READY→CONSUMED states and completion events;
     queue depth 8–16; fallbacks logged when unbuffered fails.
   - Submit reads for all missing experts of a layer as soon as routing for that layer is known
     (in verify T=1+k, all T rows' routes known before expert compute → union reads are independent
     and can all be in flight), coalesce consecutive expert IDs per projection tensor; overlap
     with shared-expert/dense GPU work and CPU share; split submit/finish per MFlashKV `IoBatch`.
   - KV pages: after indexer selection for layer L (or for L+1 if selection can be computed ahead —
     Qwen4 indexer is per-layer, so prefetch within layer after selection, or warm next-token tail
     pages), submit selected block reads while previous layers compute.
   - Engram/PLE rows: all 16/48 row ids for a chunk are known at layer entry (from token ids); issue
     page reads concurrently with earlier layers (Engram layers 1 and 14 in DS41), finish before
     the layer's `engram_kv` linear.
   - Current measured gap: DS41 trace 6.408 s device span vs 0.610 s kernel sum; 17,431 H2D copies
     16.78 GB; 124 syncs (`STREAMING_MODELS.md:154-163`) → most wall time is synchronous host
     staging, so an async ring + grouped expert kernels is the largest single end-to-end lever
     (sibling report P0.1–P0.4; MOE research projects 4–10× decode/prefill).
5. **What not to adopt**: MFlashKV's Linux XIO/RoCEv2/DMA-BUF path, `mflashkv_target.ko` NVMe
   takeover, GPU-driven local NVMe (CUDA-only in that repo), trained lookahead indexer / FP4 index
   pool as a model change, `IoBatch` GPU-driven submission (no equivalent on Windows HIP), and
   sparse-attention-only assumptions.

**Expected impact of borrowed pieces**: paging/LRU pool itself has ~0 speed/low VRAM gain at
short context; at Qwen4 128K ROT4 (720 MiB KV) the pool fits with experts, avoiding spills; if
spilling to host RAM, sparse attention reads ≤11.8 MB/token and async overlap can hide PCIe reads
at 20 GB/s (0.6 ms/token) provided ≥~70% of selected blocks hit the VRAM pool. Prefill warming
saves first-decode-page misses (one-time). Async I/O ring is the big win on DS4/DS41 (see §2.3,
§7).

---

## 5. GDN / PLE / QSA / compressor rollback for verification

### 5.1 Why current state cannot verify

All recurrent state is mutated in place during a forward pass:

- Qwen4 GDN: `w.conv_state` (FP32 3×8192 per layer) updated by `gdn_conv_silu_kernel` (`qwen4_ops.hip:173-198`,
  called `gguf_runtime.cpp:2005-2009`); `w.recurrent_state` (FP32 32×128×128 = 2 MiB/layer)
  read-modify-written by `gdn_recurrent_kernel` (`qwen4_ops.hip:237-288`, called 2022-2028). Both
  loop `t=0..T-1` inside registers and store the final state.
- Qwen4 PLE: `q4_ple_conv_state` 9×8192 FP32 (288 KiB) updated by `ple_conv_kernel`
  (`qwen4_ops.hip:136-159`, called 1971-1980); raw token history `q4_history` updated after the
  whole chunk (2225-2231).
- Qwen4 QSA KV/indexer: flat caches written at absolute positions `pos0..pos0+T-1`
  (`kv_store_kernel`); stale tail entries beyond accepted prefix are harmless only if every reader
  is bounded by `kv_len`, and indexer pooled blocks completed with rejected tokens must be recomputed.
- DS41/DS4: window ring rows overwritten at `pos % ring`; `compress`/`compress_tail` update
  `tail_kv/tail_score` ring slots (16 slots) and emit compressed rows at `pos/ratio`; `latent_post`
  writes latent/index key caches at block index; Engram history updated at chunk end (3317-3326).
  In the llama reference, DS4 rollback uses `n_rs_seq` compressor-state snapshot planes inside the
  graph (`dsv4_build_comp_plan` `state_restore/snapshot`, `llama-kv-cache-dsv4.cpp:675-738`) and
  restricts ubatch splits so trailing tokens stay together.

### 5.2 ReplaySSM design (adopt from NInfer `replayssm-gdn.md` + `ops/gdn_replay.h`)

For each verified position store the **inputs** to each recurrent transition at their original
precision; keep one committed checkpoint; verification must not overwrite it. Reconstruct the
committed state by consuming exactly the first `m` records in order (m = number of outputs retained
/ inputs entering recurrence; with D drafts, A accepted, m = min(A+1, budget) and m=0 keeps
checkpoint):

- **GDN record per position** (BF16 raw K and V at original rounding; FP32 g/beta at original
  boundary; grouped key/query head mapping `floor(h / (Hv/Hq))`; query only needed for output, so
  replay can omit q normalization/output projection):
  - raw K: Hq×K BF16, raw V: Hv×V BF16, gates g,beta: 2×Hv FP32.
  - Qwen4-35B-A3B (L=30, Hq=16, Hv=32, K=V=128, C=8192):
    `one GDN record = 2L(Hq·K + Hv·V) + 8L·Hv = 368,640 + 7,680 = 376,320 B`
  - **conv column record** = raw projected columns (pre-conv, BF16):
    `2L·C = 2·30·8192 = 491,520 B`
  - **per-position record total = 867,840 B = 0.8276 MiB** (matches NInfer table: 0.827637 MiB)
  - verification log T=6: 4.9658 MiB; T=16: 13.242 MiB; **snapshot (recurrent image + conv history)
    = 61.40625 MiB** (60 MiB + 1.406 MiB) + PLE conv history 0.28125 MiB separately.
  - For a hidden-2560 Flash-Next-sized variant (L=36, Hq=16, Hv=48, C=10,240): snapshot 115.5 MiB;
    record/position 1.279 MiB (GDN 589,824 B + gates 13,824 B + columns 737,280 B).
- **Replay math** (must reproduce verification's finite-precision path exactly, per ReplaySSM):
  `k = raw_k / sqrt(sum(raw_k^2)+eps)` (k not scaled; q scaled by 1/sqrt(dk)), `decayed = exp(g)*S`,
  `read = decayed @ k`, `delta = beta*(v - read)`, `S = decayed + outer(delta,k)`, q only output.
  Preserve identical reduction order, FMA contraction, casts and state layout. Commit runs `m`
  sequential transitions per layer; in RDNA2 terms modify `gdn_recurrent_kernel` to accept a
  record stream (`raw K/V BF16, g, beta`) and a checkpoint state pointer, writing the final state;
  one kernel per layer (30 launches or a persistent grid over layers×dv rows) reads 2 MiB + writes
  2 MiB per layer = 120 MiB total ≈ 0.3–0.5 ms (E at 300 GB/s), only on partial acceptance rounds.
- **Avoid per-round checkpoint copies** with a second GDN state buffer: verification reads
  `state_committed` and writes `state_alt` (change kernel signature to `state_in, state_out`;
  trivial since state is loaded once into registers and stored once). On full acceptance swap
  pointers (0 copy). On partial acceptance replay from `state_committed` records into
  `state_committed` (in-place replay kernel) and discard `state_alt`. Extra VRAM = 60 MiB for
  Qwen4-35B (or 108 MiB for a 48-head variant). Alternative: copy checkpoint (60 MiB D2D) every
  verification round ≈ 0.4 ms (E) with no extra VRAM; choose ping-pong if VRAM budget allows.
- **Conv state rollback is pure copy, no replay math**: state after committed prefix is the last
  `W-1=3` raw pre-conv columns of the old history followed by the kept accepted columns (already in
  the column records). Per layer the conv state is 3×8192 FP32 = 96 KiB (or 48 KiB BF16); for 30
  Qwen4 layers that is 2.8 MiB total. Same for PLE conv: history after prefix = last 9 `N` rows of
  old history followed by kept accepted `N` rows; record raw `N` (FP32 8192×4 = 32 KiB/token; T=6 =
  192 KiB), snapshot old history 288 KiB, commit copy 9×8192×4 = 288 KiB. No PLE conv kernel replay
  needed; only PLE hash context = last 2 raw token ids (truncate ledger).
- **QSA KV/indexer rollback**: `kv_len` truncation; stale flat-cache rows beyond kv_len are never
  read because attention masks by `qpos`/`kv_len`; new tokens overwrite same absolute slots. Raw
  indexer keys: keep a ring of last 3 raw keys before the pass; record raw index keys for accepted
  positions (T×128 FP32 = 512 B/token/layer, or BF16 256 B/token/layer; 10 layers → 5 or 2.5
  KiB/token) and on commit recompute only pooled blocks touching accepted positions (at most 1
  boundary block per layer) — or delay pooled key computation to commit time for verification
  positions. MTP KV/indexer follows the same rule for committed tokens.
- **DS4/DS41 compressor rollback**:
  - Window ring needs no rollback (positions overwritten later; readers bounded by `kv_len`; window
    mask uses logical positions).
  - Compressor tail ring (DS41 ratio2: 16 t×512 FP32 kv+score = 64 KiB/layer; DS4 CSA overlap state
    8×1024 F32 kv+score + indexer 8×256 F32 = 80 KiB/layer; DS4 HCA state 128×512 F32 ×2 = 512
    KiB/layer): snapshot per layer before verification (DS41 18 layers ×64 KiB = 1.125 MiB;
    DS4 21×80 KiB + 20×512 KiB = 11.6 MiB) and restore on partial acceptance, or use llama-style
    `n_rs_seq` snapshot planes (memory ×(1+T); DS4 12.2 MiB base → ~73 MiB for T=5) — but simpler:
    one pre-pass snapshot per compressor state (12.2 MiB DS4 copy = 0.08 ms E) and re-run only the
    accepted prefix's compressor contributions from recorded compact inputs `(pos, kv 512 F32, score
    512 F32, indexer kv 256 F32)` per token per compressed layer? Recording full compressor outputs
    per token for 21 CSA layers: 21×T×(512+512+256)×4 B = 21×T×5 KiB ≈ 630 KiB at T=6 —
    tiny! Replay accepted prefix compressor rows from recorded per-token projected kv/score/APE emits
    the same compressed rows; or snapshot+restore and replay compressor only for accepted tokens
    (inexpensive, no model re-run). For HCA ratio 128, only tokens at block boundary matter; the
    compressor state is the last ≤128 rows; record projected kv/score 512+512 F32 per token per HCA
    layer = 20×T×4 KiB = 480 KiB at T=6. So record-and-replay compressor inputs is cheap in bytes
    (≈1.1 MiB for T=6) and avoids T× state planes; verify exactness against full forward.
  - QSA compressed/latent caches are indexed by absolute block index (`pos/ratio`): truncate
    `valid_blocks` and overwrite on next commit; boundary block recomputed from recorded state at
    commit.
- **Rollback verification oracle**: for each T=2..8 and each accepted length m=0..T, run
  plain decode of committed tokens and speculative verify+commit on identical inputs; assert
  bitwise equality of logits and next-token state for all layers (GDN state, conv state, PLE
  history, KV bytes in used range, indexer pools, compressor state); include a round that carries
  partial state into a second round.

---

## 6. DeepSeek4: HCA/CSA compressed caches, hash routing, indexer, Engram

### 6.1 DeepSeek4 vs DeepSeek4.1 architecture differences (C)

| Property | `deepseek4` (V4-Flash, E:) | `deepseek41` (V4.1, C:) |
|---|---|---|
| Layers / hidden | 43 / 4096 | 40 / 5120 |
| Heads / head dim | 64 / 512 (1 KV latent) | 64 / 512 |
| q_lora / o_groups / o_rank | 1024 / 8 / 1024 | 1280 / 8 / 1024 |
| Experts / top-k / expert FF | 160 / 6 / 2048 | 192 / 6 / 2304 |
| Expert formats | gate/up IQ2_XXS, down **Q2_K** (unsupported today) | IQ1_M/IQ2_XXS/IQ2_XS |
| `compress_ratios` | `[0,0,4,128,4,128,...]`: layers 0,1 ratio0; 21 CSA ratio4 (even 2..42); 20 HCA ratio128 (odd 3..41) | `[0,0,18×2,20×1]` (ratio2 then ratio1) |
| Compressed sources | every compressed layer owns its compressor (no cross-layer `kv_source` sharing) | shared: `kv_source_layers=[2,8,14,20]`, indexer sources `[2,8,14,20,24,28,32,36]` |
| CSA compressor | overlap ratio 4: state 2·ratio=8 rows × 2·512=1024 wide, separate kv & score; APE [1024,4] added to score; pools previous 4 + current 4 rows (zero/-inf synthetic prev row for first block); RMSNorm + YaRN RoPE at block start; FP4 E2M1/E4M3 288 B latent | no overlap: ratio2 pair pooling with gate weights + 16-slot tail; ratio1 per-token RMSNorm; 288 B latent |
| HCA compressor | ratio 128: state 128 rows ×512 kv & score, APE [512,128]; pool 128 rows softmax over scores, RMSNorm + compressed RoPE, FP4 288 B | — (ratio1 per-token is HCA-equivalent) |
| Indexer | only on CSA (ratio4) layers: 64 heads×128, `indexer.proj` [4096→64], `indexer.attn_q_b` [1024→8192], own overlap compressor (state 8×256 kv+score, APE [256,4]), FP4 E8M0 query rounding, keys 64 B + 4 B E8M0 per row; top-512 positions over all visible latents (no candidate blocks) | 32 heads×128, indexer only on index-source layers with shared keys from latest kv source, candidate block mask at layer 20 (2048 blocks of 8), top-512 |
| Hash routing | layers 0,1,2: `ffn_gate_tid2eid [6,129280]` I32 selects expert ids by token id; no router bias; weights from gate logits sqrt-softplus normalized ×1.5 | none (`hash_layer_count=0`) |
| Engram/PLE | **none** (no `ple.*`/Engram metadata, no `per_layer_token_embd`) | layers 1 & 14, 48 columns (ngram 4), 144 B IQ4_NL rows, 103 GiB table |
| MTP/drafter | separate `deepseek4-dspark` GGUF (1.31 GB) | separate DSpark component (3 blocks ×128 experts) |
| Nextn layers | target has no `blk.43.nextn.*` (llama treats all 43 as main); E: DSpark file has `mtp.0.*` | target MTP not supported; separate DSpark |

**Memory ledger for DS4** (C; window ring 43×128×528 = 2.906 MB fixed; compressed latent 288 B/row;
indexer key 68 B/row; compressor states 12.206 MB):

| Context | Window ring | Latents (21×ratio4 + 20×ratio128) | Indexer keys (21 layers) | Compressor states | Total |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 2.91 MB | 6.38 MB | 1.46 MB | 12.21 MB | **22.95 MB (21.9 MiB)** |
| 32,768 | 2.91 MB | 51.02 MB | 11.70 MB | 12.21 MB | **77.83 MB (74.2 MiB)** |
| 131,072 | 2.91 MB | 204.08 MB | 46.79 MB | 12.21 MB | **265.98 MB (253.7 MiB)** |
| 1,048,576 | 2.91 MB | 1,632.63 MB | 374.34 MB | 12.21 MB | **2,022.09 MB (1.93 GiB)** |

For spec verification, add rollback planes: naive `n_rs_seq`×(compressor state) at T=5 = 5×12.21
= 61 MB extra, or record-and-replay inputs ≈0.4–1 MB as in §5.2; window/indexer tail records tiny.
Compare Qwen4-35B at 128K: BF16 KV+indexer 2.66 GiB vs DS4 254 MiB — DS4's latent compression is
already excellent; no ROT4 needed there. HCA/CSA storage per layer is 288 B/row vs 512-dim BF16
(1024 B) → already 3.56× smaller, and indexer keys 68 B/row vs 128 FP32 (512 B).

### 6.2 What is missing in `ds41` kernels to become DS4 support

1. **Q2_K decoder/matmul**: add `BlockBytes<kQ2_K>` (256 values = 84 B: `d` FP16 + `dmin` FP16 +
   16 bytes 2-bit scales + 64 bytes 2-bit qs per ggml `block_q2_K`; verify exact layout from
   `ggml-common.h`), `IsBlock256<kQ2_K>`, `decode256<kQ2_K>` in `ggml_quant.cuh`, `gemm_type_id`
   entry, `matmul_f32` / `dequant_rows_f32` switch cases, and test against host FP64 oracle on
   DS4 real shapes. GGUF `dims[0]` is the input width: `ffn_down_exps (2048,4096,160)` has k=2048,
   4096 output rows per expert ×160; gate/up `(4096,2048,160)` have k=4096, 2048×160 rows. Q2_K
   blocks are 256-wide and divide both k values.
2. **Compressor kernel extensions** (in `ds41_ops.hip`):
   - ratio 4 overlapping pool with 8-row state, 2× width outputs (kv/score 1024 per token), APE
     row lookup by `pos % 4`, softmax over 8 scores per dimension, zero/-inf synthetic previous
     window for first block, RMSNorm(512) + YaRN compressed RoPE at block start `pos+1-4`, FP4
     E2M1/E4M3 (per 16) packing; update state ring per token. The existing `compress_kernel` only
     handles ratio 1/2 and 512-wide rows; add `compress_overlap4_kernel` (or generalize).
   - ratio 128 HCA pool: 128-row state, softmax over 128 scores + APE, norm + RoPE, FP4 pack;
     can be implemented as block reduction writing latent row when `(pos+1)%128==0`, updating state
     ring; state buffer 512×128 kv & score F32.
   - indexer overlap compressor: ratio 4, 8×256 state, outputs 2×128 (GGUF
     `indexer_compressor_kv/gate` shapes `(4096,256)` → 2×128 for overlap), APE [256,4], writes
     indexer keys FP4 E2M1/E8M0 64+4 B at block index. Indexer queries: `qr` (1024) →
     `indexer.attn_q_b` [1024→8192 = 64 heads×128] → reshape → RoPE last 64 → FP4 E8M0 rounding
     (llama `build_lid_top_k`: no query RMSNorm, no indexer q/k norm tensors exist in the DS4
     GGUF; keys use `indexer_comp_norm` 128). Indexer head weights: `indexer.proj @ cur` [4096→64]
     scaled by `1/sqrt(indexer_head_size * n_indexer_head) = 1/sqrt(128*64)`; score per row is
     `sum_h relu(q_h · k) * w_h * weight_scale` (weight_scale in the kernel; DS41 uses
     `1/sqrt(128)/sqrt(32)`, DS4 uses `1/sqrt(128)/sqrt(64)`), masked to visible positions and
     selected top-512 (no candidate blocks for DS4).
   - attention: CSA and HCA attention kernels concatenate raw window K/V (128 FP8 rows) with selected
     compressed latents (top-512 for CSA; all visible latents for HCA) and apply sink logits. Current
     `sparse_attention_kernel` reads compressed latent rows by top-k indices only; add a variant
     taking a count `n_comp` for HCA (dense over all visible compressed rows) and supporting 64
     heads with shared latent V=K=512 dim per row (same as DS41; `kLatent=512`). HCA attention
     over all latents at 1M context is 8192 rows ×512×4B = 16 MB per query per layer — needs chunked
     online softmax/split across blocks (current warp-per-head kernel is single warp per (token,head)
     and would be slow at 1M; at 128K HCA rows=1024).
   - hash routing: raw I32 upload (`copy_tensor_i32_to_device`), `route_hash_kernel` reading
     `tid2eid[token]`: `tid2eid.weight` has GGUF dims (6, 129280), size 6×129280×4 = 3,102,720 B,
     i.e. ne0=6 is the row length and ne1=129280 rows (one 6-int row per token id; llama
     `ggml_get_rows(layer.ffn_gate_tid2eid, tokens)`); compute sqrt(softplus(logits[e])) over the 6
     selected experts from gate_inp logits, normalize (sum clamp 6.103515625e-5) × 1.5; no bias.
     Non-hash layers use existing `route` with `router_bias_on_logits=false` (sqrt-softplus on
     probs + bias).
   - DSpark drafter: arch `deepseek4-dspark` loader (tensor names `mtp.0.*` mapping to its layer +
     `e_proj/h_proj/enorm/hnorm/norm/hc_head_*`), latent-attention window-only layer (ratio0, sinks,
     no indexer), 5-slot draft block forward (non-causal over 5 rows + ring), MoE top-6/160, shared
     head; markov/confidence absent in this file — verify against llama.cpp `dflash` graph
     implementation (not in the temp reference bundle) before committing to formula; if no
     confidence head, use fixed draft count/floor unavailable.
   - Engram: none for DS4; DS41 Engram improvements are shared with Qwen4 PLE (see §6.3).
3. **DS4 tokenizer/chat template**: `gguf_tokenizer.cpp:74` supports `deepseek41` dialect; DS4
   GGUF has gpt2 tokenizer + embedded template; `general.architecture=deepseek4` must be accepted by
   `GgufTokenizer` and `engine.cpp` (currently falls into generic path; tokenizer check likely
   rejects arch not listed). Add `deepseek4` alongside `deepseek41`, with its own prompt/thinking
   markers (0731 template).

### 6.3 Engram (DS41) and PLE (Qwen4) table streaming / RAM

**Current implementation (C)**:
- `lookup_rows_dequant` (`gguf_runtime.cpp:1145-1189`): per call computes `per_batch = 16 MiB /
  row_bytes` (Qwen4 88 B → 190,650 rows; DS41 144 B → 116,508 rows), loops rows: `cache->host_ptr(t,
  id*row_bytes, row_bytes)` returns a raw pointer into the read-only memory mapping
  (`MappedFile::at` → `data_ + offset`), `memcpy` into pinned `row_pin`, `hipMemcpyAsync` to
  `row_src`, `dequant_rows_f32`, `stream.synchronize()` after each batch **and** at the end.
  Token counts are small: Qwen4 T=64 → 1,024 rows (90 KiB); DS41 T=64 → 1,536 rows (221 KiB); T=1 →
  16/48 rows (1.4/6.9 KiB).
- Table source: Qwen4 `per_layer_token_embd.weight` Q5_0 88 B/row (160,003,584 rows,
  14,080,315,392 B). The duplicate table in shard 1 of the Qwen4 2-shard export is handled:
  `gguf.cpp:439-468` prefers shard 2 and adds it as a new part; shard 1's copy is never touched.
  DS41 `per_layer_token_embd.weight` IQ4_NL 144 B/row, 768,022,850 rows, 110,595,290,400 B in
  shard 6 (`gguf_runtime.cpp:2403-2415` checks row_bytes==144 exactly).
- Hashing: Qwen4 runtime lines 1920-1953 computes 16 rows/token (8 bigram + 8 trigram) with EOS
  cut; matches `qwen4_exp.py:106-134`; PLE conv dilation 3 history 9 matches `ple_conv_kernel`.
  DS41 lines 2961-2994 computes 24 rows/token per Engram layer (2 layers × 24 = 48 rows/token)
  with ngram 4 and multipliers per layer; history stores compressed ids (token_map) last 3.
  Engram gate: `ds41::engram_gate` computes per-stream gated add `h += sigmoid(sign*sqrt(max(|d|,
  1e-6)))*bf16(value)` where `value` = `engram_kv` row slice for stream 4 (S+1)×H (`engram_kv`
  linear from 24×256=6144 → 5×5120 = 25,600 rows, Q5_K 108 MB per layer pinned in VRAM).
- RAM behavior: entire Qwen4 PLE 14.08 GB and DS41 110.6 GB are `MapViewOfFile`d (virtual mapping,
  no committed RAM), and every row read faults OS page-cache pages. Windows file cache is unbounded
  and can grow into free RAM, competing with the expert host cache (pageable `new uint8_t[]`, 4 GiB
  default / up to 40 GiB recommended) and causing working-set trimming; for DS41 the table (103 GiB)
  can never fit 48 GB RAM, so every long session thrashes. For Qwen4 the table (13.1 GiB) does fit
  48 GB together with the 19.9 GiB full expert host cache + OS floor: 13.1+19.9+6+~1 pinned ≈ 40 GiB
  < 47.8 GB — full table RAM residency is feasible (startup read cost 14.08 GB at ~1.5–3 GB/s =
  5–9 s, optional lazy prefetch/background).

**Proposed minimal table tier** (shared by Qwen4 PLE and DS41 Engram):
1. **Engine page cache** owned by the runtime (not OS page cache): 4 KiB pages keyed by
   `(part, page_index)`; optional 2-way/8-way set-associative with LRU per set; default 64 MiB for
   Qwen4 (16,384 pages; each full page holds floor(4096/88) = 46 Q5_0 rows, with rows crossing a
   boundary touching 2 pages → ~750k rows of capacity), 128–256 MiB for DS41 (~32k–64k pages);
   each row fetch determines 1–2 pages (row can cross a 4 KiB boundary) and returns row bytes from a
   cached page; misses read aligned 4 KiB pages with explicit positional I/O (first
   `MappedFile::read_at` buffered; upgrade to overlapped/unbuffered ring §4.5), never `memcpy`
   from an mmap fault.
2. **Lookup batching**: compute all row ids for the chunk (already done), group page requests,
   issue all misses concurrently on the IO ring before the gather; copy rows into `row_pin`; one
   H2D + dequant; remove per-batch `stream.synchronize()` in favor of the layer's existing stream
   ordering (dequant kernel already ordered after H2D on the same stream; only end-of-chunk sync
   needed when host reuses `row_pin`).
3. **Residency modes**: `--ngram-residency page|ram|ram-hot|direct` (mirroring NInfer):
   - `page` (default): bounded engine page cache; DS41 must default here.
   - `ram`: read full table once into host buffer; auto-selectable for Qwen4 when host budget allows
     (14.08 GB), refuse DS41 (103 GiB > RAM); requires startup budget check and clear report.
   - `ram-hot`: optional hot-row set from a profile (`ngram.resources.hot_profile` in NInfer
     artifact; not present in GGUF — can compute from text/corpus or seed from usage counters);
     top rows pinned in RAM, remainder page cache.
   - `direct`: no cache, aligned reads per token (baseline A/B).
4. **Prefetch**: at layer entry, Engram/PLE row ids for all T tokens of the pass are known from ids
   and history; issue page reads asynchronously while earlier layers compute (Engram layers are 1
   and 14 in DS41; PLE layer 1 in Qwen4). For draft/verify T rows, rows for all rows can be fetched
   ahead of the layer. NInfer `ngram_draft_prefetch.cpp` does exactly this for draft rounds.
5. **Format coverage**: accept IQ4_NL (144 B DS41; 90 B REAP), Q5_0 (88 B Qwen4-35B), Q8_0 (160+2 B
   IE 162 B "fp8_e4m3fn_row_fp16" is a different row format not GGUF), BF16 rows (256/160 wide),
   matching row width; validate against `engram`/`ple` metadata; allow table in separate file/shard.
6. **Bytes/latency expectation**: cold DS41 48 rows × 4 KiB = 192 KiB page traffic/token; at
   random 4K QD8 on NVMe ~0.05–0.5 ms/token (small vs DS41 expert streaming 100+ ms); warm/hot
   profile hits are ~µs. Qwen4 cold 16 rows ×4 KiB=64 KiB/token; full RAM removes disk after load.
   The main benefit is bounded RAM (no OS cache thrash) and removing mmap fault spikes, plus
   enabling A/B of table formats.

**Hash constants for verification**: Qwen4 multipliers `[23703573157769, 20109073645365,
8052911324071]`, head vocab sizes ~10,000,019..10,000,339 (Qwen4-35B) vs ~20,000,003..20,000,171
(Flash-Next hidden 2560) and head offsets are model-specific from GGUF metadata; runtime reads them
from GGUF (lines 1621-1631) and validates lengths — good. DS41 multipliers 8 entries (2 layers×4)
and 48 offsets/vocabs from GGUF; runtime checks sizes (2353-2382). One gap: DS41 runtime hard
requires `engram_layers.size() >= 2` and exactly columns 24/head_dim 256/ngram 4; Qwen4 requires
exactly one PLE layer with head_dim 128 (hidden 2048 geometry) — cannot run Flash-Next/REAP or a
different table geometry; generalize from metadata if REAP-320 (ple head_dim 160, IQ4_NL 90 B)
becomes a target.

### 6.4 DeepSeek4/41 indexer and long-context scaling

- DS41 indexer scores: `index_scores_kernel` computes per (row, key) sum over 32 heads of
  `relu(dot)*w*weight_scale`; current runtime computes width = `(pos0+T)/ratio` and D2H all scores
  every index-source layer. At 128K decode, ratio1 layers have width 131072; ratio2 layers 65536.
  The candidate mask path at >16,384 positions still scores all visible positions then masks on
  host (`STREAMING_MODELS.md:213-215`), while NInfer scores only listed blocks past threshold;
  DS4 has no candidate path (top-512 over all visible latents, 21 CSA layers × scores width
  ctx/4 = 32768 at 128K per row).
- Minimal repair: device top-k kernel (per row select top-512 with score desc/position asc, output
  ascending list + count) writing directly into a device buffer consumed by `sparse_attention`
  (no D2H topk/H2D); for candidate-source layer, device block-max + top-2048 blocks + bitmask; for
  `uses_candidates` layers, restrict `index_scores` to listed block ranges (scoring only), keeping
  mask for attention; verify exact equality with `ds41_select.h` unit tests. This also directly
  serves Qwen4 QSA indexer (top-512 blocks) and DS4.
- DS4 HCA attention over all visible latents: at 128K, 1024 latent rows ×512 dims per query head
  ×64 heads ×20 layers: compute 20×64×1024×512×2 ≈ 1.34 GFLOP/token, memory per query head row
  1024×288 B = 295 KB (shared key=value latent; decode once per latent block shared by all 64 heads
  ideally, current per-head warp rereads; MOE/sibling report attention traffic note). At 1M context
  HCA rows 8192 → ~10.7 GFLOP/token; needs block-tiled shared-latent decode/online softmax.
- Window ring sizing: DS41 uses `ring = round_up(window + chunk, 256)=256`; DS4 with same formula
  `window=128, chunk<=64 → 256` rows per layer; 43 layers ×256×528 = 5.8 MB (vs exact 128 rows
  2.9 MB); fine for chunk≤128 (if chunk grows to 512, ring becomes 768 rows → 17.4 MB; or keep
  ring=window+chunk_ring with sliding store).

---

## 7. Fishbone (Ishikawa) analyses

### 7.1 Speculative decode stuck near baseline or regressing

```mermaid
flowchart LR
    E["Spec decode speedup < 1.0 (or < 1.3)"] 
    E --- C1["Acceptance / draft quality"]
    C1 --- C1a["No drafter loaded (MTP/DSpark absent)"]
    C1 --- C1b["ngram context too short / ngram=3 mismatches"]
    C1 --- C1c["wrong draft formula / markov/confidence missing"]
    C1 --- C1d["MTP full 540 MB head per draft step"]
    E --- C2["Verification pass cost grows"]
    C2 --- C2a["expert union U(T): Qwen4 30.5 vs 8; DS4 22.8 vs 6"]
    C2 --- C2b["extra experts miss to host/disk → H2D/disk bytes ∝ T"]
    C2 --- C2c["host-sync per layer × layers (40/43)"]
    C2 --- C2d["per-expert launches, ungroupped small linear"]
    E --- C3["Rollback / commit overhead"]
    C3 --- C3a["naive full state snapshot per draft (60 MiB×T)"]
    C3 --- C3b["recompute accepted prefix full pass"]
    C3 --- C3c["stale KV/indexer/compressor state corrupts next round"]
    E --- C4["Draft overhead"]
    C4 --- C4a["MTP catch-up reads 32 MB per token"]
    C4 --- C4b["MTP experts 26.7 MB/draft not cached"]
    C4 --- C4c["DSpark 179 MB dense + expert union per draft pass"]
    C4 --- C4d["host D2H per draft token logits"]
    E --- C5["Measurement / gating"]
    C5 --- C5a["fixed width on prose; no adaptive width/floor"]
    C5 --- C5b["no acceptance-length distribution in trace"]
    C5 --- C5c["cache warmed differently between A/B arms"]
```

### 7.2 KV memory / bandwidth wall at long context

```mermaid
flowchart LR
    E["KV memory or attention bandwidth wall"]
    E --- K1["No compression profile"]
    K1 --- K1a["ROT4 enum unused; BF16/BF16 Qwen4, BF16/FP16 dense"]
    K1 --- K1b["no FlagRot selection (fixed H256 hurts QK-norm quality)"]
    K1 --- K1c["TurboQuant QJL/TQ3 absent"]
    E --- K2["Over-allocation / fragmentation"]
    K2 --- K2a["flat max_context arrays per layer"]
    K2 --- K2b["DS41 allocates every ratio>0 layer (1.2 GiB waste @128K)"]
    K2 --- K2c["no paged pool/shared LRU; concurrency=1"]
    E --- K3["Attention read amplification"]
    K3 --- K3a["no GQA K/V sharing in generic attention_gqa (per q head)"]
    K3 --- K3b["Qwen4 QSA indexer missing: dense full-context, >2048 rejected"]
    K3 --- K3c["DS41/DS4 indexer host top-k D2H every layer"]
    E --- K4["Spill I/O (future)"]
    K4 --- K4a["no 4 KiB page layout for KV"]
    K4 --- K4b["no prefill-tail warming / prefetch"]
    K4 --- K4c["sync mmap/ReadFile, no overlapped reads"]
    E --- K5["Quality gate asymmetry"]
    K5 --- K5a["no KLD/perplexity harness on real Qwen4/DS41 logits"]
    K5 --- K5b["quantization error blamed without flag/oracle distinction"]
```

### 7.3 Verification state corruption / rollback bugs

```mermaid
flowchart LR
    E["Spec answers differ or state diverges after a rejected round"]
    E --- R1["GDN state"]
    R1 --- R1a["in-place recurrent_state mutated through all T rows"]
    R1 --- R1b["conv state shifted with rejected raw columns"]
    R1 --- R1c["replay uses different norm/FMA order/rounding"]
    E --- R2["PLE / Engram"]
    R2 --- R2a["9-row conv history advanced by rejected rows"]
    R2 --- R2b["q4_history/engram history updated before acceptance"]
    R2 --- R2c["ngram context not rehashed over committed tokens"]
    E --- R3["QSA MTP"]
    R3 --- R3a["flat K/V written at rejected positions not truncated"]
    R3 --- R3b["pooled indexer block completed by rejected token"]
    R3 --- R3c["indexer tail raw keys stale"]
    E --- R4["DS4/DS41 compressors"]
    R4 --- R4a["tail ring / overlap state advanced by rejected rows"]
    R4 --- R4b["compressed row written at rejected block boundary"]
    R4 --- R4c["HCA state overwritten; needs snapshot or replay"]
    E --- R5["Contract / test gaps"]
    R5 --- R5a["no bitwise verify-vs-plain test for all accepted lengths"]
    R5 --- R5b["no multi-round carry test"]
    R5 --- R5c["Qwen4/DS41 have no unit/e2e oracle tests today"]
```

### 7.4 DeepSeek4 / Engram slow tokens

```mermaid
flowchart LR
    E["DS4/DS41/Engram latency"]
    E --- D1["Runtime gaps"]
    D1 --- D1a["deepseek4 arch unsupported"]
    D1 --- D1b["Q2_K down experts unsupported"]
    D1 --- D1c["hash routing tid2eid I32 unsupported"]
    D1 --- D1d["CSA overlap / HCA / indexer compressors absent"]
    E --- D2["Streaming I/O"]
    D2 --- D2a["sync buffered ReadFile + mutex"]
    D2 --- D2b["1 MiB tile fragmentation + 2-bounce waits"]
    D2 --- D2c["per-layer route D2H sync"]
    D2 --- D2d["chunk cap 64 → 57 GB expert reads/chunk DS41"]
    E --- D3["Engram/PLE table"]
    D3 --- D3a["mmap page-fault reads, unbounded OS cache"]
    D3 --- D3b["103 GiB table > 48 GB RAM thrash"]
    D3 --- D3c["no page cache / ram-hot / prefetch"]
    E --- D4["Indexer / attention"]
    D4 --- D4a["full scores D2H per index layer + host sort"]
    D4 --- D4b["score all positions past candidate threshold"]
    D4 --- D4c["HCA attention over all latents single-warp"]
    E --- D5["Speculation"]
    D5 --- D5a["DSpark drafter absent / unverified markov tensors"]
    D5 --- D5b["scratch-union experts extra bytes under spec"]
    D5 --- D5c["fixed reserve 405 MB VRAM steals ~60 expert slots"]
```

---

## 8. Function mapping (reference → current → gap → minimal change)

### 8.1 Qwen4 MTP / QSA / GDN-PLE

| Reference function / math | Current RDNA2 | Missing piece → minimal change |
|---|---|---|
| `qwen4-exp-model.md` §1.9 MTP cell; `qwen4_exp_gguf.py:850-900`; NInfer `executor.cpp:11574-11740` (`mtp_enter/mtp_leave/mtp_pass`) | none; `init_qwen4:1541` drops `nextn`; `blk.40.*` never referenced | Add `Qwen4MtpWeights` bound in `init_qwen4` from `blk.40.*`; `qwen4_mtp_forward(cells, positions, drafting, kv_only)` reusing QSA/MoE/HC code; allocate MTP KV/indexer cache (`MtpState`). |
| QSA indexer `qwen4_exp.py:255-298`, `qwen4-exp-model.md` §1.6.2 | `init_qwen4:1717-1720` binds/pins `idx_q_proj/idx_k_proj`; `qwen4_forward_chunk:2035-2072` ignores; `max_context>2048` throws 1595-1597 | Add `qsa_index_pool` + `qsa_topk_blocks` kernels and QSA sparse attention (gate*attn) kernel; store pooled keys cache per QSA layer; allow context > 2048. |
| Qwen4 GDN `qwen4_exp.py:218-252`; ReplaySSM `replayssm-gdn.md` | `gdn_conv_silu_f32`/`gdn_recurrent_f32` in place (`qwen4_ops.hip:173-288`); called at `gguf_runtime.cpp:2005-2028` | Change kernels to `(state_in, state_out)` + record outputs (`raw K/V BF16, g, beta, raw columns`); add `gdn_replay_f32(state, records, m)`; ping-pong state buffer 60 MiB. |
| PLE `qwen4_exp.py:166-190` | `ple_conv_f32` in place 136-159; `q4_history` update 2225-2231 | Snapshot 9×8192 history (288 KiB) + record raw `N` (32 KiB/token); commit rebuild history from old tail + accepted N; update history/ledger only on commit. |
| Qwen4 MoE `moe/expert` routing | `route_topk_f32` + host D2H grouping 2101-2189 | For T>1 verify, use device-side grouped launch without per-layer D2H (sibling report P0.3); include MTP expert key namespace (layer 40). |
| `qwen4_ops.hip` header comments / kernels | panel works; `kh = s % k_heads` matches GGUF tiled order (`qwen4_exp_gguf.py:978-1000` `untiled_rows`, `tiled_input_columns`) | Do not change head mapping without verifying against converter; add oracle tests vs GGUF loader first. |

### 8.2 Speculation / sampling loop

| Reference | Current | Missing piece → minimal change |
|---|---|---|
| `runtime/contract/lookup_draft.h` (270 lines) | none; `EngineOptions::lookup_draft_tokens` unused (`engine.h:20-22`) | Add `lookup_ngram` + `lookup_draft_tokens` options; port header; maintain `ledger` across prompt/generation; `LookupIndex` builds after 16,384 tokens. |
| `include/ninfer/ops/mtp_round.h`, `speculative_round.h`; NInfer `executor.cpp` accept/commit | none; `GenericRuntime::generate_tokens:3867-3882` plain loop | Add `SpeculativeRound` driver in `engine.cpp`/`GenericRuntime`: draft k tokens (lookup/MTP/DSpark) → forward(anchor+drafts, pos) → target argmax/sampling per row → accept longest prefix → commit state → update ledger; options: `spec_mode {off,lookup,mtp,dspark}`, `draft_tokens`, `draft_min_p`, `adaptive`. |
| NInfer sampling/floor (`--draft-min-p`, logprobs) | only argmax; full logits D2H (`copy_logits_to_host`) | For greedy first: device argmax per row; for floor: add device logsumexp/softmax probability per draft row (or host over full vocab for drafts only); reuse for Qwen4 MTP floor 0.5. |
| Trace per-op/trap rows | `trace.cpp`; no spec counters | Add trace metadata/rows: round index, draft source, proposed k, accepted m, tokens/round, draft time, verify time, rollback bytes/time, acceptance distribution; keep trace-on/off floor. |

### 8.3 DS4 / DS41

| Reference | Current | Missing piece → minimal change |
|---|---|---|
| `deepseek4.cpp:12-176` hparams/tensors; `llama-kv-cache-dsv4.cpp:1227-1424` caches | only `deepseek41` (`init_deepseek41:2241-2677`); arch dispatch rejects `deepseek4` | Add `init_deepseek4` (43 layers, hidden 4096, 64 heads, ratios 0/4/128, 160 experts, hash_layer_count 3, 64 indexer heads); factor shared HC/attention/FFN code with DS41 where geometry permits. |
| `ggml-quants.c`: Q2_K block | missing in `ggml_quant.cuh` and `ggml_ops.hip` switches | Add `BlockBytes<kQ2_K>` (84 B/block 256), `IsBlock256`, `decode256<kQ2_K>`, `gemm_type_id` case 10, dispatch cases; oracle test from GGUF block bytes vs FP64 dequant + matmul on real DS4 expert slice. |
| `deepseek4.cpp:516-634` HCA/CSA compressors + overlap; `llama-kv-cache-dsv4.cpp:448-759` comp plan | `ds41::compress` ratio 1/2 pair pool + tail ring (`ds41_ops.hip:442-502`); `latent_post` ratio 1/2 | Add `compress_overlap4` (8-row state 2×512 kv/score, APE, 8-row softmax, norm, compressed RoPE, FP4 latent), ratio-128 HCA pool, indexer overlap compressor (8×256, FP4 E8M0 keys); state snapshots/records for rollback. |
| `deepseek4.cpp:636-697,735-794` LID indexer + sparse attention; `llama-kv-cache-dsv4.cpp` plans | `ds41::index_scores`/`sparse_attention` (`ds41_ops.hip:548-668`) geometry 32 heads, shared sources; host top-k `ds41_select.h` | Parameterize indexer heads (64), candidate/top-k, HCA dense latent attention path; device top-k; DS4 ratio4 layer 2 hash-routed + candidate none. |
| `deepseek4.cpp:1313-1331` hash routing; `llama-graph.cpp:2547-2600` weights | no hash support (`ds41::route` 710-756; `copy_tensor_f32_to_device` rejects I32) | Add I32 tensor copy; `route_hash` kernel with `tid2eid` table; per-layer flag `hash_layer` (<3); non-hash route sqrt-softplus+bias. |
| DS41 source-only caches (`executor.cpp:723-750`) | allocates for all ratio>0 layers (`gguf_runtime.cpp:2539-2553`) | Allocate latent/key/scale only when `w.kv_source`; keep non-source layers' pointers to source cache (attention uses `kv_from`; indexer uses `kv_from` key cache). Test memory at 4K/128K/1M. |
| DS41 Engram table / Qwen4 PLE table | `lookup_rows_dequant:1145-1189` mmap + pinned row stage; `ds41` requires table in model shards (`2401-2415`), 144 B fixed; `qwen4` 88 B fixed (`1644-1647`) | Add `TableTier` page cache (4 KiB pages, LRU, aligned reads, `--ngram-residency page|ram|ram-hot|direct`, `--ngram-page-cache-mib`); generic row format from metadata; prefetch at layer entry; optional RAM for Qwen4. |
| DS41 DSpark / DS4 DSpark | absent | See §3.3; add `DsparkDrafter` (DS41 3 blocks, DS4 1 block unverified formula), tap features from target last 3 layers, ring + draft block + Markov/confidence per verified conversion; verify against llama.cpp `dflash` loader. |

### 8.4 KV codecs / paging / I/O

| Reference | Current | Missing piece → minimal change |
|---|---|---|
| `infer-all-RDNA/src/ops/kv_cache/{nvfp4_group16_codec.cuh,hadamard_d256.cuh,row128_rotate.cu}`; `kv_cache_format.h` profiles | no KV codec except default BF16/FP16 kernels; `KvProfile::Rot4` enum only | Add `kv_codec_rot4.cuh` (H256 + E2M1/UE4M3 per 16 + zero rules), encode/decode kernels, attention variants, format metadata; wire `EngineOptions::kv_profile`. |
| FlagRot arXiv:2611.03992 | none | Add flag bits in scale sign positions; encode selection using calibration query moment per head (offline constants or per-key estimate); decode selects rotated q basis per 32 piece; zero bytes. |
| TurboQuant ICLR 2026 Algorithm 2; vLLM PR 38662 | none | Optional P2: QJL residual on ROT4 K (`--kv rot4-qjl`) or separate `tq3` profile; fused decode kernel; quality/latency gates. |
| MFlashKV (arXiv:2612.09588) / NInfer `kv_resident_shared`, `kv_stream_shared_map`, context pages | flat per-layer KV arrays only; single sequence | P2 refactor: `KvStore` page tables, 4 KiB pages, shared LRU VRAM pool, prefill warming; async IOCP ring for KV/weights/table reads. |
| Windows overlapped I/O (MFlashKV `IoBatch` submit/finish adapted, Capacity-Law/LLM-in-a-flash) | `MappedFile::read_at` synchronous buffered under mutex; `WeightCache::upload` sync read + 2 bounce | Add `AsyncReader` (overlapped `ReadFile`, aligned 4 KiB extents, QD 8–16, IOCP/completion thread, pinned ring slots, events), coalesce expert extents per layer, submit all missing reads on route known; overlap with compute/shared expert; prefetch table pages before Engram/PLE layers. |
| `GGUF` split-table dedup | implemented (`gguf.cpp:439-468`, prefers shard2 for Qwen4 2-shard) | Keep; add test asserting table part==shard2 and shard1 table bytes untouched. |

---

## 9. Exact missing-pieces inventory (prioritized, with bytes)

### P0 — Blockers for the requested features

| ID | Missing piece | Files / lines | Acceptance test |
|---|---|---|---|
| P0-1 | Q2_K decoder + matmul + dequant | `ggml_quant.cuh:40-88`, `ggml_ops.hip:1057-1130` | Unit block decode vs ggml-quants FP64; DS4 expert slice matmul vs FP64; test dispatch type 10 |
| P0-2 | `deepseek4` init/forward/loader; tokenizer arch | `gguf_runtime.cpp:874-893, 3573-3590`, `gguf_tokenizer.cpp:74` | Config/geometry checks; forward on E: DS4 with fixed prompt matches llama.cpp/FP64 reference (once oracle built); memory ledger at 4K/128K |
| P0-3 | DS4 CSA ratio4 overlap compressor + HCA ratio128 + indexer compressor + APE + indexer 64 heads | `ds41_ops.hip`, new kernels | FP64 oracle on synthetic/generated rows (first block zero/-inf prev, block positions, RoPE pos=block start); FP4 codec exact; attention selection vs llama reference |
| P0-4 | Hash routing layers 0–2 (`tid2eid` I32 + sqrt-softplus weights) | `gguf_runtime.cpp:919-950` (I32 copy), `ds41_ops.hip` route | Synthetic `tid2eid` oracle; DS4 layers 0–2 logits vs reference; verify no bias added |
| P0-5 | Qwen4 QSA indexer + sparse attention; allow context >2048 | `gguf_runtime.cpp:1595-1597, 2035-2072`; new kernel | Unit selection vs `tools/reference/qwen4_exp.py:qsa` (blocks, tail, tie-break); logits at ctx >2051 vs FP64/dense for ctx≤2051; pooled cache bytes |
| P0-6 | Qwen4 MTP block 40 load + catch-up/draft + MTP KV/indexer state | `gguf_runtime.cpp:1537-1541, 1667-1739`; new functions | MTP pass matches reference formula on tiny fixture/real logits; draft chain acceptance; MTP state truncation; draft head cost measured |
| P0-7 | State rollback: GDN records/replay, PLE conv history, QSA KV/indexer, compressor state, history/ledger | `qwen4_ops.hip`, new replay kernel; `gguf_runtime.cpp` state commit | Every accepted length m=0..T bitwise state/logit equality vs plain decode; multi-round carry; DS41/DS4 compressor equivalence |
| P0-8 | Spec round loop + lookup drafter for all supported models | `engine.h`, `engine.cpp`, `gguf_runtime.cpp:3808-3889`; port `lookup_draft.h` | Greedy answers equal plain decode (with documented fp width caveat); acceptance distribution; lookup copy test; per-op trace fields |
| P0-9 | DS41 source-only compressed KV allocation (fixes 1.2 GiB waste @128K) | `gguf_runtime.cpp:2539-2553` | Memory test at 4K/128K/1M: allocated == source layers and states; identical logits |
| P0-10 | DS41/DS4/Qwen4 device-side top-k / candidate selection (remove host score D2H) | `gguf_runtime.cpp:3079-3145`, `ds41_select.h` | Exact parity with `ds41_select` unit tests on device; trace sync/transfer counts drop; long-context ctx>16384 path |

### P1 — KV optimization and table tier

| ID | Missing piece | Files / lines | Acceptance test |
|---|---|---|---|
| P1-1 | `KvProfile` option + ROT4 nvfp4 codec (H256, E2M1/UE4M3 per 16) + encode/decode/merge kernels for dense `qwen35` and Qwen4 QSA | `types.h`, `engine.h`, `ggml_quant.cuh` (reuse E2M1/UE4M3 helpers), new `kv_rot4` kernels | Byte-for-byte codec vs upstream reference; FP64 oracle on represented bytes; rotation coherence across prefill/decode/verify/context copy; KLD/perplexity vs default; memory ledger |
| P1-2 | FlagRot selective rotation with flags in scale sign bits (`rot4-flag`, default for QK-norm models?) | new encode/decode kernels | Flag/page size equality; selection error oracle; KLD comparison vs fixed H256 and default on Qwen4 real logits; flag extraction correctness |
| P1-3 | Engram/PLE table tier: 4 KiB page cache + aligned reads + RAM/hot modes + prefetch + relaxed row formats | `lookup_rows_dequant:1145-1189`, `init_qwen4:1644-1647`, `init_deepseek41:2401-2415` | Row content oracle (all formats); cold/warm latency & RSS bound; Qwen4 RAM mode memory check; DS41 page cache counters; trace rows |
| P1-4 | Async overlapped I/O ring + coalesced expert requests + route-known union overlap (shared with sibling P0.1/P0.3) | `mapped_file.cpp:177-212`, `WeightCache::acquire/upload:234-419`, runtime layer loops | QD sweep vs sync baseline; trace queue depth/bytes/waits; fault injection short read/truncated file/cancel; parity of tokens |
| P1-5 | DSpark drafter (DS41 3-block reference; DS4 file formula verified first) + target feature taps | new module; target last 3 layer taps | Draft block matches reference formula; ring commit seeding; acceptance/tokens-per-pass stats; confidence floor; memory ledger |

### P2 — Research / post-baseline

| ID | Missing piece | Acceptance test |
|---|---|---|
| P2-1 | TurboQuant QJL residual on ROT4 K (`rot4-qjl`) or separate `tq3` 3.125 b/v profile | Codec oracle, unbiasedness check, KLD, fused decode latency; strict separate profile ID |
| P2-2 | MFlashKV-style 4 KiB KV pages + shared LRU VRAM pool + prefill-tail warming + async KV reads | `KvStore` page-table refactor; multi-sequence or >VRAM context correctness; cache hit/bytes/timing; no regression at short context |
| P2-3 | FlagRot on DS4/DS41 FP8/FP4 contract caches | Separate opt-in profile; top-512 selection recall/KLD vs release rounding |
| P2-4 | Qwen4 proposal head / vocabulary shortlist for MTP drafting (requires artifact support; not in GGUF) | Draft head bytes/step and acceptance comparison |
| P2-5 | MTP multi-token/batched draft reuse, sampling coupled draws, adaptive width controller | Answers match plain decode samples; round-time model; p50/p95 |

---

## 10. Minimal implementation sequence (dependency-ordered)

```mermaid
flowchart LR
    S0["S0 Plumbing + fixes\nKvStore/SequenceState cursor\nDS41 source-only caches\nQ2_K decoder\nlogit/oracle harness"] --> S1["S1 Lookup spec loop\n+ verification driver\n+ trace stats"]
    S0 --> S2["S2 Rollback records\nGDN replay + PLE history\nQSA KV/indexer truncate\nDS41/DS4 compressor snapshot/records"]
    S1 --> S2
    S2 --> S3["S3 Qwen4 QSA indexer\n+ sparse attention\n(max_context > 2048)"]
    S3 --> S4["S4 Qwen4 MTP block 40\ndraft/catch-up <- verify loop\nadaptive width (2..3 drafts)"]
    S2 --> S5["S5 ROT4 nvfp4 KV\n+ FlagRot zero-byte flags\ndense qwen35 + Qwen4 QSA"]
    S0 --> S6["S6 DeepSeek4\ndecode4 loader + hash routing\nHCA/CSA overlap compressors\n+ indexer 64h + device top-k"]
    S6 --> S7["S7 DSpark drafter\nverify on DS4/DS41"]
    S1 --> S8["S8 Engram/PLE 4KiB page cache\nRAM/hot modes + prefetch"]
    S6 --> S8
    S3 --> S9["S9 (P2) TurboQuant QJL\npaged KV pool / shared LRU\nprefill warming / async KV"]
    S5 --> S9
```

| Stage | Work (minimal, no extra scope) | Evidence / gate |
|---|---|---|
| **S0** (1–2 d) | (a) `SequenceState`/`KvStore` view with `valid_len`, `commit(n)`, `truncate(n)`, `reset()`; route Qwen4/DS41/qwen3moe/ds2 caches through it without changing bytes. (b) Fix DS41 source-only cache allocation; subtract KV/state/workspace from VRAM cache budget before pool sizing; report pinned vs streaming dense bytes. (c) Q2_K decoder+matmul tests. (d) Add missing test executables for Qwen4/DS41/DS4 logits: token-smoke plus FP64/logit-report checks; no tests exist today for `qwen4exp`/`deepseek41` (`tests/rdna2/CMakeLists.txt`). | Identity outputs on existing smoke cases (`DeepSeek-V4.1...` -> `4`, Qwen4 baseline ids unchanged); memory ledger printed; unit tests green. |
| **S1** (2–4 d) | Port `lookup_draft.h` into `rdna2/runtime/lookup_draft.h`; add `EngineOptions::{lookup_ngram, lookup_draft_tokens, spec_mode, max_draft_tokens}`; implement verify/accept/commit loop in `engine.cpp` (dense qwen35) and `GenericRuntime` (qwen3moe/ds2/ds41/qwen4); greedy only; ledger; trace rows (proposed/accepted/round/times). For rollback initially use full snapshot for dense qwen35 (18 MiB GDN recurrent + 0.21 MiB BF16 conv state) and Qwen4 (61.7 MiB copy, acceptable until S2), and DS41 window/compressor state snapshot for small T; ensure `valid_len` truncation. | Plain-vs-spec greedy answers equal on copy + random prompts; tokens/s A/B on copy prompts (expect 1.8–3× with k=4–7 and warm cache) and no regression on prose; trace shows draft/verify/rollback split; all accepted lengths m=0..T state equality. |
| **S2** (3–5 d) | Implement ReplaySSM record/replay for Qwen4 GDN (`state_in/out`, record kernel, replay kernel), PLE history/record, Qwen4/QSA KV+indexer truncate (record raw index keys tail/pooled rebuild); DS41/DS4 compressor snapshot/records. Flip S1 snapshot paths to records/ping-pong; size ping-pong buffer 60 MiB Qwen4 (or 115 MiB hidden-2560 variant). | Bitwise rollback matrix (T=2..8 × m=0..T × 2 rounds) for Qwen4; same for DS41 (tail/ring/compressed rows); replay overhead measured (Δms/round <10% of verify). |
| **S3** (1–2 w) | QSA indexer kernels (`qsa_pool_index`, block top-k + tail), QSA sparse attention with gate and GQA sharing; pooled key cache per QSA layer; indexer state transaction rules; allow `max_context > 2048` for Qwen4; device-side selection to avoid host score D2H for Qwen4. | QSA selection parity with `qwen4_exp.py` on real prompts/positions; logits at 2048 vs dense path match policy criterion; long-context memory/bytes; QSA sparse attention time at 2K/32K/128K. |
| **S4** (4–7 d) | Bind `blk.40.*` MTP weights; MTP KV/indexer state; `mtp_catch_up` (KV-only QSA+route) and `mtp_draft` (full block + shared head) per formula; greedy acceptance with device argmax; width 2 default (allow 1–4) + optional floor when logits probability computed; reuse S3 indexer/sparse kernels; integrate with S1 loop. | MTP draft block logits vs FP64 reference on tiny slice; copy + code + prose A/B vs no-drafts; acceptance tokens/round and draft ms/draft statistics; verify rollback of rejected drafts; peak VRAM ledger. |
| **S5** (1–1.5 w) | ROT4 codec + FlagRot flags-in-scale: encode/append kernels, rotated attention (dense + QSA), inverse H256 in epilogue once, split/warp merge coherence, `EngineOptions::kv_profile`, metadata/trace; byte-exact codec tests; FP64 oracle; KLD/perplexity harness on Qwen3.5-2B and Qwen4 prompts; opt-in `--kv rot4` default FlagRot selection (test fixed H256 variant for comparison). | Codec byte-exact; coherence matrix (prefill T>1/decode/verify/context copy/snapshot rejection); memory ledger (Qwen4 128K 0.86 GiB vs 2.66 GiB); measured attention latency/bandwidth at 2K/8K/32K and decode tok/s A/B; quality gate thresholds. |
| **S6** (1.5–2 w) | DS4 config/loader/tensors; Q2_K; window+CSA/HCA compressors and indexer compressors/APE; indexer 64; attention variants (CSA top-512, HCA all-latent); hash routing; device top-k; state/rollback; DS4 memory ledger; keep DS41 behavior unchanged. | DS4 forward parity vs llama.cpp/FP64 reference on prompt (oracle needed); tokens/s + memory; 4K/32K/128K cache bytes equal derived ledger; hash layers parity; long-context candidate path; rollback tests. |
| **S7** (1 w) | DSpark drafter per verified formula (DS4 `mtp.0.*` file + DS41 3-block DSpark if available); tap last 3 target layers; ring commit seeding; draft block T=5; Markov/confidence if present; verify loop reuse from S1/S4; reserve VRAM budget (dense 179 MB + top-N experts or host experts). | Drafter logits vs reference; tokens/pass distribution; A/B decode with/without spec on warm/cold workloads; memory ledger; default-off gating policy. |
| **S8** (3–5 d) | `TableTier` 4 KiB page cache + aligned reads + `--ngram-residency` + format decode (IQ4_NL 90/144, Q5_0 88, Q8_0, BF16) + prefetch at layer entry; optional Qwen4 full RAM table; remove per-batch syncs; trace table bytes/misses/latency. | Row oracle across formats; RSS bounded test (DS41 working set does not grow with table reads); Qwen4 page vs RAM latency; output parity; timing A/B. |
| **S9** (P2) | Async IOCP/overlapped ring + grouped expert kernels (with sibling P0); TurboQuant QJL/TQ3 opt-in; paged KV pool/shared LRU/prefill warming; FlagRot for DS4/FP8-FP4 caches. | Per feature: oracle/quality/KLD, microbench, end-to-end A/B, trace traps, negative results recorded. |

Dependencies: S2 needs S1's verification driver only to test; S3/S4 before ROT4 QSA path; S5
independent of S6; S6 depends on S0(Q2_K); S8 independent after S0; S9 after S5/S3.

---

## 11. Expected acceptance / token-speed impact and memory ledger (summary)

All speed figures below are **E** unless marked **M**; they assume the sibling P0 tier/grouped
kernel work or already-fast dense path, and must be confirmed by `--trace` A/B on this card.

### 11.1 Speculative decode

| Feature | Model | Expected acceptance / tokens per round | Expected speed impact | Extra memory (C/E) | Recommendation |
|---|---|---|---|---|---|
| Ngram lookup (`ngram=8`, k=2–7) | all (`qwen35`, Qwen4, DS41, DS4) | copy/edit prompts: near-100% of drafts; prose: often 0 drafts (fallback) | copy/code-edit 1.8–3× (M NInfer Qwen4 3090: 1.86× vs MTP, 497 vs 267 tok/s copy2K; RTX3090 31 drafts 642 tok/s vs 166 none); prose ±1% if ngram 8; ngram 3–4 loses up to 13% | ledger/index: 64 KiB buckets + 4 B/position after 16,384 tokens; verify state log T×0.83 MiB (Qwen4) + KV/indexer rows; no extra weights | **First spec feature; opt-in, greedy, k=2–4 start; grow on full accept; measure per-round cost.**
| MTP block 40 | Qwen4-35B-A3B | 2.3–2.45 code / 1.79–1.83 prose tokens/round (M NInfer 3090); floor 0.5 | warm/VRAM-heavy: 1.3–1.7×; host-heavy/prose: 0.9–1.1× (draft head 540 MB/draft + expert union); NInfer 3090 whole head: code +30–40%, prose +8–20% | MTP dense 59.53 MB; MTP experts 855.64 MB (host) / 32–64 slots 102–204 MiB VRAM; MTP KV+indexer 2,176 B/token BF16 (272 MiB @128K) / ROT4 704 B/token (88 MiB); replay alt state 60 MiB + log 5 MiB @T=6 | **After S2–S4; default off; cap 2 drafts; width adaptive; never default on host/disk-heavy DS.**
| DSpark | DS4 (E: 1.31 GB) / DS41 | 3.0–3.45 tokens/target pass (M NInfer DS41); DS4 confidence unknown (no conf tensors in file) | RTX 4090 CPU share 1.03–1.06×; copy-all-misses 0.75×; RTX PRO 6000 1.55–1.6×; on 12 GB expect 0.9–1.2× warm/code, <1 cold/host-heavy | DS4 drafter dense 179.1 MB + experts 1,132.5 MB; VRAM reserve ~405 MB (top-32) or host all 1.13 GB; DS41 DSpark 3 blocks×128 experts (external); target feature streams ~6–8 MiB/seq + window ring 68 KB/seq; verify rollback states | **Default off; opt-in only after tier/CPU share; reserve fixed top-32 experts; gate on rolling acceptance × measured round speed.**

### 11.2 KV codecs and paging

| Feature | Scope | Bytes change (C) | Expected speed / effect | Gate |
|---|---|---|---|---|
| ROT4 nvfp4 | dense qwen35, Qwen4 QSA, qwen3moe | 3.56× smaller: 2B 12,288→3,456 B/tok; Qwen4 20,480→5,760 B/tok; Qwen4 128K 2.66 GiB→0.86 GiB | short ctx ~no gain; dense 2B 8K saves ~0.8–1 ms (~1.3–1.5× decode), 32K saves ~3–4 ms; Qwen4 frees 1.8 GiB @128K (~600–900 expert slots); attention bytes 3.56× | Byte-exact codec + H256; FP64 oracle; coherence; KLD/PPL gates; `--kv rot4` explicit |
| FlagRot zero-byte flags | ROT4 K (and optionally V) on QK-norm models; optional DS4/DS41 contract caches | **0 extra bytes** (flags in 9 of 16 free UE4M3 scale sign bits per 256 head; LS4 E8M0/E4M3 sign bits for FP8/FP4) | no direct speedup; recovers K KL (lit. −14% to −47% INT4; fixed H256 was +215% KL on Qwen3-8B NVFP4); avoids silent long-context recall regression | Selection oracle; KLD/perplexity on real Qwen4; separate profile for DS4 contract |
| TurboQuant QJL on ROT4 K | P2 opt-in | +32 B signs +4 B γ per K vector: Qwen4 +720 B/tok (+90 MiB @128K); 2B +432 B/tok | expected small logit bias/KL change at 4-bit; compute overhead of `S q`/sign-dot must be measured; TQ3 distinct codec: Qwen4 4,000 B/tok, 2B 2,400 B/tok | Quality KLD + fused-kernel latency; separate profile |
| MFlashKV 4 KiB pages/shared LRU/warming/async reads | P2 (paging) / P1 (async IO) | pool metadata per page ~16–32 B; 4 KiB pages e.g. Qwen4 ROT4 4-token block 2,304 B padded or packed 7 tokens=4,032 B; DS4 latent 14 rows=4,032 B | paging: no gain short ctx; enables Qwen4 128K + experts / multi-sequence; warming saves first-token misses; async IO ring targets 2.5–4 GB/s disk + overlapped H2D (DS41 trace 90% staging → large E gains) | Page-table correctness; hit/bytes/latency trace; no short-context regression; async ring fault injection |

### 11.3 Rollback memory ledger (C)

| Item | Qwen4-35B-A3B (L=30,Hq=16,Hv=32,C=8192) | Flash-Next 27B-like (L=36,Hq=16,Hv=48,C=10240) |
|---|---:|---:|
| GDN recurrent state (FP32) | 60 MiB | 108 MiB |
| GDN conv history (2 bytes × L×C×3) | 1.406 MiB | 2.109 MiB |
| PLE conv history (9×C×4) | 0.281 MiB | 0.352 MiB |
| **Snapshot total** | **61.406 MiB + 0.281 PLE** | **110.109 MiB + 0.352 PLE** |
| GDN record/position (raw K/V BF16 + g/beta FP32) | 0.359 MiB (376,320 B) | 0.5625 MiB (589,824 B) |
| Conv column record/position (raw pre-conv BF16) | 0.469 MiB (491,520 B) | 0.703 MiB (737,280 B) |
| PLE raw N record/position (FP32) | 0.03125 MiB (32 KiB) | 0.039 MiB (40 KiB) |
| **Total record/position** | **0.828 MiB** | **1.279 MiB** |
| **Verification log T=6** | **4.97 MiB** | **7.67 MiB** |
| Ping-pong state buffer (optional, avoids checkpoint copy) | 60 MiB | 108 MiB |
| DS4 compressor state base / snapshot planes (T=5) | 12.21 MB / ~73 MB | — |
| DS41 compressor tail ring snapshot | 18 ratio-2 layers×16×512×4×2 = 1.125 MiB (ratio-1 layers have no tail ring) | — |

Rollback replay cost (E): read+write 2×60 MiB at ~300 GB/s ≈ 0.4 ms per partial round (Qwen4),
only when a draft is rejected; full-acceptance rounds cost 0 with ping-pong state; Qwen4 conv/PLE
history commit copies ≈ 3.1 MiB total (<0.02 ms).

### 11.4 Engram/PLE table bytes and traffic (C)

| Table | Rows × row bytes | Logical payload/token | Cold 4 KiB page traffic/token | Bounded cache sizing | RAM option |
|---|---:|---:|---:|---|---|
| Qwen4-35B PLE (`Q5_0`, 128 vals) | 160,003,584 ×88 B = 14,080,315,392 B (13.11 GiB) | 16 rows = 1,408 B | ≤16×4096 = 65,536 B | 64 MiB = 16,384 pages (~2.3% of table; ~750k rows capacity) | Full 14.08 GB fits 48 GB RAM with 19.88 GiB experts + 6 GiB OS floor (~40 GB) — optional `ram` mode |
| Qwen4 REAP/Flash-Next table (`IQ4_NL`, 160 vals) | 320,001,536 ×90 B = 28.8 GB | 16 rows = 1,440 B | ≤65,536 B | 64–128 MiB | 28.8 GB + REAP experts > RAM; page cache only |
| DS41 Engram (`IQ4_NL`, 256 vals) | 768,022,850 ×144 B = 110,595,290,400 B (103 GiB) | 48 rows = 6,912 B | ≤48×4096 = 196,608 B | 128–256 MiB = 32,768–65,536 pages (~0.12–0.24% of table) | impossible full; `ram-hot` profile only; page cache default |

---

## 12. Adversarial rejects, failure modes and test/oracle matrix

### 12.1 Rejects (do not ship / do not default)

- **Naive per-draft full state snapshots** (60–110 MiB × k) as hot-path design; use ReplaySSM
  records/ping-pong (§5). SpecLA/Twig cited in `ARXIV_RDNA2_OPTIMIZATION_PLAN.md:230-237`.
- **Default speculative decoding on 12 GB / streaming models**: expert union U(T) grows ~3.8× at
  T=4; DS41 copy-all-misses measured 0.75×; DS4/Qwen4 host misses can make T-pass cost > tokens
  gained. Default off; opt-in with adaptive width and acceptance gating.
- **Using rejected draft rows to update expert heat**: count lookups for stats but weight heat only
  by accepted rows (or 1/T); NInfer/Basalt notes.
- **Fixed whole-head H256 ROT4 as default on QK-norm models** without quality evidence; FlagRot
  selection first (flags in scale sign bits, zero bytes) and test fixed-H256 as variant.
- **Aliasing formats** (nvfp4 vs symmetric int4 vs TQ3 vs k8v4) under one profile ID; each needs its
  own codec/profile and snapshot identity.
- **TurboQuant QJL as a drop-in memory win**: QJL adds bits; only worth it as accuracy recovery or
  inside a smaller distinct codec with fused decode; never claim smaller KV without measured bytes.
- **MFlashKV direct adoption** (Linux XIO/RDMA, kernel NVMe module, trained lookahead indexer, GPU
  NVMe) — only storage mechanics (4 KiB pages/LRU/warming/async submit-finish).
- **DS4 spec/default before Q2_K + tier + rollback**: DSpark 1.31 GB plus 405 MB VRAM reserve
  reduces target expert slots; only enable after warm-cache A/B.
- **Unverified `deepseek4-dspark` formula**: the E: file lacks markov/confidence tensors; confirm
  against llama.cpp `dflash` graph loader before coding; don't assume DS41 DSpark tensor layout.
- **Relying on OS page cache for DS41 Engram/mmap**: 103 GiB table vs 48 GB RAM; unbounded cache
  thrashes host expert cache; bounded engine page cache required.
- **Blocking host top-k selection per layer for long context**: full-score D2H + syncs; move to
  device.
- **Changing Qwen4 GDN head mapping (`kh = s % k_heads`)** without checking GGUF tiled order:
  current code matches the Unsloth/llama.cpp concatenated/tiled layout (`qwen4_exp_gguf.py:978-1000`).

### 12.2 Test / oracle matrix

| Target | Oracle | Key cases |
|---|---|---|
| GDN replay / conv / PLE history | Exact replay vs verification trajectory (bitwise), plus independent FP64 oracle for transition math | T=2..8, m=0..T, multi-round carry, alpha=0/1, zero state, PLE EOS cut, chunk boundaries |
| Qwen4 QSA indexer | `tools/reference/qwen4_exp.py:qsa` (blocks + tail); selection parity | ctx≤2051 identity; >2051 tie-break (higher score then lower block), tail 4nb..p, pooled key RoPE at block start, ctx crossing chunk boundaries |
| Qwen4 MTP | Reference formula §3.1; real logits vs no-draft/correct-draft; tiny slice FP64 | catch-up state (KV/indexer/route), draft chain position i, acceptance grading, MTP KV truncate |
| DS4 compressors/indexer/hash | llama `deepseek4.cpp` / `llama-kv-cache-dsv4.cpp` + independent FP64 reconstruction on synthetic rows | first-block zero/-inf prev row, overlap 2× state, APE `pos%ratio`, HCA 128-row pool, hash layer 0–2 tid2eid, top-512 sparse, sink logits |
| ROT4 / FlagRot / QJL | Upstream byte-for-byte codec text + FP64 on represented bytes; KLD/perplexity vs default | zero/scale edge codes, H256 rounding order, nibble order, flags in scale sign bits, decode/merge inverse once, cross-format restore rejection |
| Lookup drafter | Ported `lookup_draft.h` unit cases (copy, edit re-acquire, multiple versions, ngram 2..16) + greedy plain-vs-spec token equality | copy prompt, edit prompt, prose no-match, ledger reset, index build at 16,384 |
| Table tier | Row content vs direct file read for every format; page boundary-crossing rows; fault injection | cold/warm/miss; RAM mode budget; prefetch; DS41 RAM refusal |
| Async I/O ring | Byte-exact expert extents vs sync path; short read/truncate/cancel recovery | stride alignment mod 4096 (0..3840), QD 1..32, coalesced runs |
| Instrumentation | Trace-on/off floor; per-op/per-kernel rows include new ops (`spec.*`, `mtp.*`, `dspark.*`, `kv.rot4.*`, `table.*`, `io.*`) and traps; acceptance stats; rollback bytes/time | no per-token hidden sync/alloc in dense eager chain; explain any regression |

### 12.3 Open questions / next checks (run on the card before coding further)

1. Trace the current Qwen4-35B-A3B run (`test_e2e gen --tokens 2 --context 1024 --chunk 64`) to
   replace the crude 220 ms/token with a measured waterfall; check whether `qwen4exp` currently
   loads/pins dense without pin failures and whether the Q5_0 PLE norm convention (`1+w`) matches
   the actual GGUF (compare logits against a short NInfer/Python reference).
2. Benchmark current `attention_gqa_f32` at ctx 2K/8K/32K on qwen35 and Qwen4 (time and KV bytes)
   to size ROT4/GQA benefit before implementing.
3. Build a DS4 reference oracle (transformers/FP64 or llama.cpp `deepseek4` output on a short
   prompt) to validate Q2_K, HCA/CSA overlap, hash routing and indexer; verify the E: DSpark
   companion's exact graph contract (markov/confidence absent?).
4. Probe Windows/WDDM: unbuffered overlapped reads on E:/C:, pinned host caps, H2D bandwidth,
   random 4 KiB page read latency (QD1..16), pinned vs pageable host cache, RAM budget check for
   Qwen4 full PLE RAM mode; record anchors for decisions.
5. Decide Qwen4 target geometry: Qwen4-35B-A3B (block 40 MTP, 14 GB table) vs REAP-320 hidden-2560
   (no MTP, 28.8 GB table, separate geometry) — current runtime only supports the former.
6. Measure Qwen4 MTP draft step split (head 540 MB vs block 86 MB) once block 40 runs; evaluate a
   proposal-head shortlist or draft-count cap accordingly.

---

## Appendix A — GGUF tensor/byte census used in this report (C)

### A.1 Qwen4-35B-A3B (`E:\Qwen4...-00001/00002-of-00002.gguf`)

- `qwen4exp.block_count=41`, `nextn_predict_layers=1`, `embedding_length=2048`,
  `attention.head_count=16`, `head_count_kv=2`, `key_length=256`, `rope.dimension_count=64`,
  `freq_base=1e7`, `eps~1e-6`, `expert_count=256`, `expert_used_count=8`,
  `expert_feed_forward_length=512`, `expert_shared_feed_forward_length=512`,
  `ssm.group_count=16`, `time_step_rank=32`, `state_size=128`, `conv_kernel=4`,
  `hyper_connection.count=4`, `low_rank=256`, `indexer.head_count=4`, `key_length=128`,
  `top_k=2048`, `compress_ratios=[0,0,0,4,0,0,0,4,...,4]` (41 entries; 4 at QSA layers 3,7,...,39 and
  block 40), `ple.layers=[1]`, `ngram_size=3`, `heads_per_ngram=8`, `eos_token_id=248044`,
  `embedding_length_per_layer_input=128`, multipliers `[23703573157769,20109073645365,8052911324071]`,
  head offsets/vocab sizes (16 heads ~10M rows each).
- `per_layer_token_embd.weight`: dims (128, 160,003,584), type 6 Q5_0, 88 B/row = 14,080,315,392 B;
  shard2 offset 0; shard1 duplicate at offset 544,833,536 (ignored by `gguf.cpp:439-468`).
- `output.weight`: dims (2048, 248320), type 8 Q8_0 = 540,344,320 B (used for main head and MTP
  draft head). `token_embd.weight` same shape/type = 540,344,320 B (not pinned; row lookup).
- `output_hc_down/up/norm`: Q8_0/Q8_0/F32.
- MTP `blk.40.*`: `attn_q` Q8_0 17,825,792 B; `attn_k`/`attn_v` 1,114,112 B each; `attn_output`
  Q8_0 8,912,896 B; `attn_q_norm`/`attn_k_norm` 256 F32; `indexer.q_proj` (2048,512) BF16
  2,097,152 B; `indexer.k_proj` (2048,128) BF16 524,288 B; `indexer.q_norm/k_norm` 128 F32;
  `ffn_gate_inp` (2048,256) F32 2,097,152 B; `ffn_gate_inp_shexp` 2048 F32; `ffn_{gate,up,down}_shexp`
  Q8_0 1,114,112 B each; `ffn_{gate,up,down}_exps` Q8_0 dims (2048,512,256)/(2048,512,256)/(512,2048,256)
  → 3,342,336 B/expert ×256 = 855,638,016 B; `hc_{attn,ffn}_norm` 8192 F32, `hc_*_up` Q8_0 2,228,224 B,
  `hc_*_down_inject` Q8_0 2,263,040 B; `nextn.eh_proj` Q8_0 8,912,896 B; `nextn.enorm` 2048 F32;
  `nextn.hnorm` 8192 F32; `nextn.hc_head_norm` 8192 F32; `nextn.hc_head_down/up` Q8_0 2,228,224 B each.
- Main expert blobs: layers 3–32 Q4_K gate/up 589,824 B + Q5_K down 720,896 B = 1,900,544 B
  (30 layers); layers 0–2, 33–39 Q5_K gate/up 720,896 B + Q6_K down 860,160 B = 2,301,952 B (10
  layers). Main expert pool 20,489,175,040 B; MTP 855,638,016 B.

### A.2 Qwen4 `recurrent_layers` and QSA layers

`[T,T,T,F,T,T,T,F,T,T,T,F,T,T,T,F,T,T,T,F,T,T,T,F,T,T,T,F,T,T,T,F,T,T,T,F,T,T,T,F, T,T,T,F,F]`
→ main 0..39: 30 GDN, QSA at 3,7,11,15,19,23,27,31,35,39; block 40 QSA.

### A.3 DeepSeek-V4-Flash target (`deepseek4`)

- Metadata (filtered): block_count 43, context_length 1048576, embedding_length 4096,
  head_count 64, head_count_kv 1, rope scaling yarn factor 16 original 65536 beta_fast 32 beta_slow
  1, freq_base 10000, eps ~1e-6, expert_used_count 6, gating_func 4 (sqrt softplus), key/value
  length 512, vocab 129280, rope dim 64, q_lora 1024, o_lora 1024, o_groups 8, compress_ratios
  `[0,0,4,128,...,4,0]` (44 entries; first 43: 2×0, 21×4, 20×128), compress_rope_freq_base 160000,
  expert_ff 2048, expert_count 160, expert_shared_count 1, expert_weights_scale 1.5,
  hash_layer_count 3, expert_weights_norm true, swiglu_clamp_exp 10 (43), sliding_window 128,
  indexer head_count 64, key_length 128, top_k 512, nextn_predict_layers 1, hc count 4, sinkhorn
  iters 20, hc eps 1e-6, reap.enabled true, reap.layout ds4-compact-v1, reap.layer.policy
  `[1,1,1,2,...,2]`, keep_count 160 all layers.
- Tensors: 1328; `ffn_gate_tid2eid.weight` (6,129280) I32 3,102,720 B at offsets 0/3,102,720/6,205,440
  for blk 0/1/2; experts per layer blob 7,077,888 B (IQ2_XXS gate/up 2,162,688 each + Q2_K down
  2,752,512); total expert pool 48,695,869,440 B. Dense per token 8,767,552,860 B incl.
  token_embd F16 1,059,061,760 B (8192 B/row), output Q8_0 562,626,560 B, shared experts
  1,149,763,584 B (26.74 MB/layer), compressor/indexer tensors F16/F32/Q8_0 as listed.
- blk.2 (first compressed layer) has `attn_compressor_ape` (1024,4) F16, `attn_compressor_norm`
  (512) F32, `attn_compressor_gate/kv` (4096,1024) F16, `indexer_compressor_ape` (256,4) F16,
  `indexer_compressor_norm` (128) F32, `indexer_compressor_gate/kv` (4096,256) F16, `indexer.proj`
  (4096,64) F16, `indexer.attn_q_b` (1024,8192) F16. blk.3 (HCA) has `attn_compressor_ape` (512,128)
  F16, gate/kv (4096,512) F16, norm (512) F32, no indexer/compressor indexer. blk.0/1 ratio0: no
  compressor/indexer.

### A.4 DeepSeek-V4-Flash DSpark companion (`deepseek4-dspark`)

- 32 tensors, all `mtp.0.*`: `attn_kv` (4096,512) Q8_0, `attn_kv_a_norm` (512) F32, `attn_norm`
  (4096) F32, `attn_output_a` (4096,8192) Q8_0, `attn_output_b` (8192,4096) Q8_0, `attn_q_a`
  (4096,1024) Q8_0, `attn_q_a_norm` (1024) F32, `attn_q_b` (1024,32768) Q8_0, `attn_sinks` (64)
  F32, `e_proj` (4096,4096) Q8_0, `enorm` (4096) F32, `exp_probs_b.bias` (160) F32,
  `ffn_down_exps` (2048,4096,160) Q2_K, `ffn_down_shexp` (2048,4096) Q8_0, `ffn_gate_exps`
  (4096,2048,160) IQ2_XXS, `ffn_gate_inp` (4096,160) F16, `ffn_gate_shexp` (4096,2048) Q8_0,
  `ffn_norm` (4096) F32, `ffn_up_exps` (4096,2048,160) IQ2_XXS, `ffn_up_shexp` (4096,2048) Q8_0,
  `h_proj` (4096,4096) Q8_0, `hc_attn_base/fn/scale` (24/16384×24/3), `hc_ffn_base/fn/scale`,
  `hc_head_base/fn/scale` (4/16384×4/1), `hnorm` (4096) F32, `norm` (4096) F32.
- `e_proj` (17,825,792 B) + `h_proj` (17,825,792 B) replace fused `eh_proj`; total dense
  179,135,968 B; experts 160×7,077,888 = 1,132,462,080 B; total file 1,311,598,048 B (fits the
  header sum including 32 tensor headers/alignment).

### A.5 DeepSeek-V4.1 (`deepseek41`) table/caches

- `ple.layers=[1,14]`, `ngram_size=4`, `heads_per_ngram=8` → 24 columns/layer, 48 rows/token;
  head_dim 256; IQ4_NL 144 B/row (256/32×18 = 144 B); rows 768,022,850 → 110,595,290,400 B.
- ratios first 40 `[0,0, (2)×18, (1)×20]`; kv_source [2,8,14,20] with ratios [2,2,2,1] → actual
  compressed latent rows per sequence = 3×ceil(ctx/2)+ctx; index key rows (stored on kv sources) same
  rows ×68 B; current runtime allocates for all 38 ratio>0 layers.
- Baseline measured (`STREAMING_MODELS.md:117-126`): prompt "2+2" 21 tokens: prefill 24.0 s, decode
  1.69 s; 271-token prompt 121.5 s prefill + 1.84 s/decode; e2e ids `5 5` identical 512/2048 MiB.

---

*End of report. All source line references are read-only observations at the 2026-12-20 17:31
snapshot; no engine source was modified by this review.*
